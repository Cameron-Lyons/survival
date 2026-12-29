use ndarray::Array2;
use pyo3::prelude::*;
use std::fmt;

use crate::constants::{
    IPCW_SURVIVAL_FLOOR, Z_SCORE_90, Z_SCORE_95, Z_SCORE_99, clamped_normal_ci_bounds, exp_clamped,
    normal_ci_bounds_95, same_time,
};
use crate::internal::matrix::{LuDecomposition, matrix_inverse, matrix_rows};
use crate::internal::statistical::{compute_censoring_km, km_step_prob_at, normal_sf};
use crate::internal::validation::value_error;

#[cfg(feature = "python")]
#[inline]
fn detach_subdist<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let mut f = Some(f);
    match pyo3::Python::try_attach(|py| py.detach(|| (f.take().unwrap())())) {
        Some(result) => result,
        None => (f.take().unwrap())(),
    }
}

#[cfg(not(feature = "python"))]
#[inline]
fn detach_subdist<T>(f: impl FnOnce() -> T) -> T {
    f()
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", str, get_all, from_py_object)]
pub struct FineGrayResult {
    pub coefficients: Vec<f64>,
    pub std_errors: Vec<f64>,
    pub z_scores: Vec<f64>,
    pub p_values: Vec<f64>,
    pub ci_lower: Vec<f64>,
    pub ci_upper: Vec<f64>,
    pub variance_matrix: Vec<Vec<f64>>,
    pub log_likelihood: f64,
    pub log_likelihood_null: f64,
    pub n_events: usize,
    pub n_competing: usize,
    pub n_censored: usize,
    pub n_observations: usize,
    pub event_type: i32,
    pub convergence: bool,
    pub iterations: usize,
}

impl fmt::Display for FineGrayResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "FineGrayResult(coef={:?}, n_events={}, converged={})",
            self.coefficients, self.n_events, self.convergence
        )
    }
}

#[cfg(any(test, feature = "python"))]
#[pymethods]
impl FineGrayResult {
    #[new]
    fn new(
        coefficients: Vec<f64>,
        std_errors: Vec<f64>,
        z_scores: Vec<f64>,
        p_values: Vec<f64>,
        ci_lower: Vec<f64>,
        ci_upper: Vec<f64>,
        variance_matrix: Vec<Vec<f64>>,
        log_likelihood: f64,
        log_likelihood_null: f64,
        n_events: usize,
        n_competing: usize,
        n_censored: usize,
        n_observations: usize,
        event_type: i32,
        convergence: bool,
        iterations: usize,
    ) -> Self {
        Self {
            coefficients,
            std_errors,
            z_scores,
            p_values,
            ci_lower,
            ci_upper,
            variance_matrix,
            log_likelihood,
            log_likelihood_null,
            n_events,
            n_competing,
            n_censored,
            n_observations,
            event_type,
            convergence,
            iterations,
        }
    }

    fn hazard_ratio(&self) -> Vec<f64> {
        self.coefficients
            .iter()
            .map(|&coefficient| exp_clamped(coefficient))
            .collect()
    }

    fn summary(&self) -> String {
        let mut s = String::new();
        s.push_str("Fine-Gray Subdistribution Hazard Model\n");
        s.push_str("======================================\n\n");
        s.push_str(&format!(
            "N={}, Events={}, Competing={}, Censored={}\n",
            self.n_observations, self.n_events, self.n_competing, self.n_censored
        ));
        s.push_str(&format!("Event type: {}\n\n", self.event_type));
        s.push_str("Coefficients:\n");
        s.push_str("  coef      exp(coef)  se(coef)   z        p\n");
        for i in 0..self.coefficients.len() {
            s.push_str(&format!(
                "  {:.4}    {:.4}     {:.4}     {:.3}    {:.4}\n",
                self.coefficients[i],
                exp_clamped(self.coefficients[i]),
                self.std_errors[i],
                self.z_scores[i],
                self.p_values[i]
            ));
        }
        s.push_str(&format!(
            "\nLog-likelihood: {:.4} (null: {:.4})\n",
            self.log_likelihood, self.log_likelihood_null
        ));
        s.push_str(&format!("Converged: {}\n", self.convergence));
        s
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", str, get_all, from_py_object)]
pub struct CompetingRisksCIF {
    pub times: Vec<f64>,
    pub cif: Vec<f64>,
    pub variance: Vec<f64>,
    pub ci_lower: Vec<f64>,
    pub ci_upper: Vec<f64>,
    pub n_risk: Vec<usize>,
    pub n_events: Vec<usize>,
    pub event_type: i32,
}

impl fmt::Display for CompetingRisksCIF {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CompetingRisksCIF(event_type={}, n_times={})",
            self.event_type,
            self.times.len()
        )
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl CompetingRisksCIF {
    #[new]
    fn new(
        times: Vec<f64>,
        cif: Vec<f64>,
        variance: Vec<f64>,
        ci_lower: Vec<f64>,
        ci_upper: Vec<f64>,
        n_risk: Vec<usize>,
        n_events: Vec<usize>,
        event_type: i32,
    ) -> Self {
        Self {
            times,
            cif,
            variance,
            ci_lower,
            ci_upper,
            n_risk,
            n_events,
            event_type,
        }
    }
}

struct FineGrayPrepared {
    n: usize,
    p: usize,
    x_sorted: Vec<f64>,
    is_competing: Vec<bool>,
    block_starts: Vec<usize>,
    block_ends: Vec<usize>,
    g_block: Vec<f64>,
    inv_g_block: Vec<f64>,
    block_to_ev: Vec<usize>,
    ev_block_count: Vec<f64>,
    ev_block_x_sum: Vec<f64>,
    n_ev_blocks: usize,
}

impl FineGrayPrepared {
    fn build(
        time: &[f64],
        status: &[i32],
        covariates: &[Vec<f64>],
        event_type: i32,
        km_times: &[f64],
        km_values: &[f64],
        p: usize,
    ) -> Self {
        let n = time.len();
        let mut indices: Vec<usize> = (0..n).collect();
        indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

        let mut x_sorted = Vec::with_capacity(n * p);
        let mut is_competing = Vec::with_capacity(n);
        for &idx in &indices {
            x_sorted.extend_from_slice(&covariates[idx]);
            let s = status[idx];
            is_competing.push(s != 0 && s != event_type);
        }

        let mut block_starts = Vec::new();
        let mut block_ends = Vec::new();
        let mut g_block = Vec::new();
        let mut inv_g_block = Vec::new();
        let mut block_to_ev = Vec::new();
        let mut ev_block_count = Vec::new();
        let mut ev_block_x_sum = Vec::new();

        let mut r = 0;
        while r < n {
            let t_b = time[indices[r]];
            let start = r;
            let mut d_b = 0usize;
            while r < n && time[indices[r]] == t_b {
                if status[indices[r]] == event_type {
                    d_b += 1;
                }
                r += 1;
            }
            let end = r;
            let g_val = km_step_prob_at(t_b, km_times, km_values).max(IPCW_SURVIVAL_FLOOR);
            block_starts.push(start);
            block_ends.push(end);
            g_block.push(g_val);
            inv_g_block.push(1.0 / g_val);

            if d_b > 0 {
                let eb = ev_block_count.len();
                block_to_ev.push(eb);
                ev_block_count.push(d_b as f64);
                let base = ev_block_x_sum.len();
                ev_block_x_sum.resize(base + p, 0.0);
                for pos in start..end {
                    if status[indices[pos]] == event_type {
                        let row = &x_sorted[pos * p..(pos + 1) * p];
                        for k in 0..p {
                            ev_block_x_sum[base + k] += row[k];
                        }
                    }
                }
            } else {
                block_to_ev.push(usize::MAX);
            }
        }

        let n_ev_blocks = ev_block_count.len();
        Self {
            n,
            p,
            x_sorted,
            is_competing,
            block_starts,
            block_ends,
            g_block,
            inv_g_block,
            block_to_ev,
            ev_block_count,
            ev_block_x_sum,
            n_ev_blocks,
        }
    }
}

struct FineGrayScratch {
    exp_eta: Vec<f64>,
    pre_s0_ev: Vec<f64>,
    pre_s1_ev: Vec<f64>,
    pre_s1_run: Vec<f64>,
    suf_s1_run: Vec<f64>,
    x_bar: Vec<f64>,
    d_inv_s0: Vec<f64>,
    d_g_inv_s0: Vec<f64>,
    row_weights: Vec<f64>,
    gradient: Vec<f64>,
    neg_hessian: Vec<f64>,
}

impl FineGrayScratch {
    fn new(prep: &FineGrayPrepared) -> Self {
        let n = prep.n;
        let p = prep.p;
        let m = prep.block_starts.len();
        let k_ev = prep.n_ev_blocks;
        Self {
            exp_eta: vec![0.0; n],
            pre_s0_ev: vec![0.0; k_ev],
            pre_s1_ev: vec![0.0; k_ev * p],
            pre_s1_run: vec![0.0; p],
            suf_s1_run: vec![0.0; p],
            x_bar: vec![0.0; p],
            d_inv_s0: vec![0.0; m],
            d_g_inv_s0: vec![0.0; m],
            row_weights: vec![0.0; n],
            gradient: vec![0.0; p],
            neg_hessian: vec![0.0; p * p],
        }
    }
}

fn compute_gradient_neg_hessian_fast(
    prep: &FineGrayPrepared,
    beta: &[f64],
    scratch: &mut FineGrayScratch,
) -> f64 {
    let n = prep.n;
    let p = prep.p;
    let m = prep.block_starts.len();

    scratch.gradient.fill(0.0);
    scratch.neg_hessian.fill(0.0);
    if prep.n_ev_blocks == 0 {
        return 0.0;
    }

    let all_zero_beta = beta.iter().all(|&b| b == 0.0);
    if all_zero_beta {
        scratch.exp_eta.fill(1.0);
    } else {
        for (e_dst, x_row) in scratch
            .exp_eta
            .iter_mut()
            .zip(prep.x_sorted.chunks_exact(p))
        {
            let mut eta = 0.0;
            for (&b, &xv) in beta.iter().zip(x_row.iter()) {
                eta += b * xv;
            }
            *e_dst = exp_clamped(eta);
        }
    }

    // Pass 1 (forward over time blocks): competing-event prefix sums strictly before each event block.
    scratch.pre_s1_run.fill(0.0);
    let mut pre_s0 = 0.0;
    for b in 0..m {
        let eb = prep.block_to_ev[b];
        if eb != usize::MAX {
            scratch.pre_s0_ev[eb] = pre_s0;
            scratch.pre_s1_ev[eb * p..(eb + 1) * p].copy_from_slice(&scratch.pre_s1_run);
        }
        let inv_g = prep.inv_g_block[b];
        for r in prep.block_starts[b]..prep.block_ends[b] {
            if prep.is_competing[r] {
                let w = scratch.exp_eta[r] * inv_g;
                pre_s0 += w;
                let row = &prep.x_sorted[r * p..(r + 1) * p];
                for (pre, &x) in scratch.pre_s1_run.iter_mut().zip(row).take(p) {
                    *pre += w * x;
                }
            }
        }
    }

    // Pass 2 (backward over time blocks): suffix sums over t_j >= t_i, combine with G(t_i) * prefix.
    scratch.suf_s1_run.fill(0.0);
    let mut suf_s0 = 0.0;
    let mut ll = 0.0;
    for b in (0..m).rev() {
        for r in prep.block_starts[b]..prep.block_ends[b] {
            let w = scratch.exp_eta[r];
            suf_s0 += w;
            let row = &prep.x_sorted[r * p..(r + 1) * p];
            for (suf, &x) in scratch.suf_s1_run.iter_mut().zip(row).take(p) {
                *suf += w * x;
            }
        }

        let eb = prep.block_to_ev[b];
        if eb != usize::MAX {
            let g_b = prep.g_block[b];
            let d_b = prep.ev_block_count[eb];
            let s0 = suf_s0 + g_b * scratch.pre_s0_ev[eb];
            let inv_s0 = 1.0 / s0;
            let ev_x = &prep.ev_block_x_sum[eb * p..(eb + 1) * p];

            if !all_zero_beta {
                let mut sum_eta = 0.0;
                for k in 0..p {
                    sum_eta += beta[k] * ev_x[k];
                }
                ll += sum_eta;
            }
            ll -= d_b * s0.ln();

            scratch.d_inv_s0[b] = d_b * inv_s0;
            scratch.d_g_inv_s0[b] = d_b * g_b * inv_s0;

            let pre_s1 = &scratch.pre_s1_ev[eb * p..(eb + 1) * p];
            for k in 0..p {
                let xb = (scratch.suf_s1_run[k] + g_b * pre_s1[k]) * inv_s0;
                scratch.x_bar[k] = xb;
                scratch.gradient[k] += ev_x[k] - d_b * xb;
            }

            // Accumulate -d_b * x_bar * x_bar^T into upper triangle of neg_hessian.
            for k in 0..p {
                let d_xk = d_b * scratch.x_bar[k];
                let hrow = &mut scratch.neg_hessian[k * p..(k + 1) * p];
                for (h, &xb_l) in hrow[k..p].iter_mut().zip(&scratch.x_bar[k..p]) {
                    *h -= d_xk * xb_l;
                }
            }
        } else {
            scratch.d_inv_s0[b] = 0.0;
            scratch.d_g_inv_s0[b] = 0.0;
        }
    }

    // Pass 3: swap summation order for sum_b (d_b / S0_b) * S2_b into a single weighted Gram matrix.
    let mut p_acc = 0.0;
    for slot in &mut scratch.d_inv_s0 {
        p_acc += *slot;
        *slot = p_acc;
    }
    let mut q_acc = 0.0;
    for slot in scratch.d_g_inv_s0.iter_mut().rev() {
        let cur = *slot;
        *slot = q_acc;
        q_acc += cur;
    }

    for c in 0..m {
        let pc = scratch.d_inv_s0[c];
        let qc_inv_g = scratch.d_g_inv_s0[c] * prep.inv_g_block[c];
        for r in prep.block_starts[c]..prep.block_ends[c] {
            let e = scratch.exp_eta[r];
            let mut w = e * pc;
            if prep.is_competing[r] {
                w += e * qc_inv_g;
            }
            scratch.row_weights[r] = w;
        }
    }

    for r in 0..n {
        let w = scratch.row_weights[r];
        if w == 0.0 {
            continue;
        }
        let xr = &prep.x_sorted[r * p..(r + 1) * p];
        for k in 0..p {
            let wxk = w * xr[k];
            let hrow = &mut scratch.neg_hessian[k * p..(k + 1) * p];
            for l in k..p {
                hrow[l] += wxk * xr[l];
            }
        }
    }

    for k in 0..p {
        for l in (k + 1)..p {
            scratch.neg_hessian[l * p + k] = scratch.neg_hessian[k * p + l];
        }
    }

    ll
}

pub(crate) fn finegray_regression_core(
    time: &[f64],
    status: &[i32],
    covariates: &[Vec<f64>],
    event_type: i32,
    max_iter: usize,
    eps: f64,
) -> FineGrayResult {
    let n = time.len();
    let p = if n > 0 && !covariates.is_empty() {
        covariates[0].len()
    } else {
        0
    };

    if n == 0 || p == 0 {
        return FineGrayResult {
            coefficients: vec![],
            std_errors: vec![],
            z_scores: vec![],
            p_values: vec![],
            ci_lower: vec![],
            ci_upper: vec![],
            variance_matrix: vec![],
            log_likelihood: 0.0,
            log_likelihood_null: 0.0,
            n_events: 0,
            n_competing: 0,
            n_censored: 0,
            n_observations: 0,
            event_type,
            convergence: false,
            iterations: 0,
        };
    }

    let mut n_events = 0usize;
    let mut n_competing = 0usize;
    let mut n_censored = 0usize;
    for &s in status {
        if s == event_type {
            n_events += 1;
        } else if s == 0 {
            n_censored += 1;
        } else {
            n_competing += 1;
        }
    }

    let (km_times, km_values) = compute_censoring_km(time, status);
    let prep = FineGrayPrepared::build(
        time, status, covariates, event_type, &km_times, &km_values, p,
    );

    let mut scratch = FineGrayScratch::new(&prep);
    let mut beta = vec![0.0; p];
    let mut log_likelihood_null = 0.0;
    let mut converged = false;
    let mut iterations = 0;

    for iter in 0..max_iter {
        iterations = iter + 1;

        let ll = compute_gradient_neg_hessian_fast(&prep, &beta, &mut scratch);
        if iter == 0 {
            log_likelihood_null = ll;
        }

        let neg_hess_mat = Array2::from_shape_vec((p, p), scratch.neg_hessian.clone())
            .expect("neg_hessian dimensions match p * p");
        let Ok(lu) = LuDecomposition::decompose(&neg_hess_mat) else {
            break;
        };
        let Ok(delta) = lu.solve(&scratch.gradient) else {
            break;
        };

        let mut max_delta = 0.0f64;
        for i in 0..p {
            let d = delta[i];
            max_delta = max_delta.max(d.abs());
            beta[i] += d;
        }

        if max_delta < eps {
            converged = true;
            break;
        }
    }

    let log_likelihood = compute_gradient_neg_hessian_fast(&prep, &beta, &mut scratch);
    if iterations == 0 {
        log_likelihood_null = log_likelihood;
    }
    let neg_hess_mat = Array2::from_shape_vec((p, p), scratch.neg_hessian)
        .expect("neg_hessian dimensions match p * p");
    let variance_matrix = matrix_inverse(&neg_hess_mat)
        .map(|inv| matrix_rows(&inv))
        .unwrap_or_else(|| vec![vec![0.0; p]; p]);

    let std_errors: Vec<f64> = (0..p)
        .map(|i| variance_matrix[i][i].max(0.0).sqrt())
        .collect();

    let z_scores: Vec<f64> = beta
        .iter()
        .zip(std_errors.iter())
        .map(|(&b, &se)| {
            if se > crate::constants::DIVISION_FLOOR {
                b / se
            } else {
                0.0
            }
        })
        .collect();

    let p_values: Vec<f64> = z_scores.iter().map(|&z| 2.0 * normal_sf(z.abs())).collect();

    let (ci_lower, ci_upper) = normal_ci_bounds_95(&beta, &std_errors);

    FineGrayResult {
        coefficients: beta,
        std_errors,
        z_scores,
        p_values,
        ci_lower,
        ci_upper,
        variance_matrix,
        log_likelihood,
        log_likelihood_null,
        n_events,
        n_competing,
        n_censored,
        n_observations: n,
        event_type,
        convergence: converged,
        iterations,
    }
}

pub(crate) fn competing_risks_cif_core(
    time: &[f64],
    status: &[i32],
    event_type: i32,
    confidence_level: f64,
) -> CompetingRisksCIF {
    let n = time.len();

    if n == 0 {
        return CompetingRisksCIF {
            times: vec![],
            cif: vec![],
            variance: vec![],
            ci_lower: vec![],
            ci_upper: vec![],
            n_risk: vec![],
            n_events: vec![],
            event_type,
        };
    }

    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

    let mut unique_times = Vec::new();
    let mut cif_values = Vec::new();
    let mut variance_values = Vec::new();
    let mut n_risk_values = Vec::new();
    let mut n_events_values = Vec::new();

    let mut km_surv = 1.0;
    let mut cum_inc = 0.0;
    let mut variance = 0.0;
    let mut at_risk = n;

    let mut i = 0;
    while i < n {
        let current_time = time[indices[i]];
        let mut n_event_type = 0;
        let mut n_other_events = 0;
        let mut total_at_time = 0;

        while i < n && same_time(time[indices[i]], current_time) {
            let s = status[indices[i]];
            if s == event_type {
                n_event_type += 1;
            } else if s != 0 {
                n_other_events += 1;
            }
            total_at_time += 1;
            i += 1;
        }

        if n_event_type > 0 && at_risk > 0 {
            let hazard = n_event_type as f64 / at_risk as f64;
            cum_inc += km_surv * hazard;

            let term1 = if at_risk > n_event_type {
                hazard / (at_risk - n_event_type) as f64
            } else {
                0.0
            };
            variance += km_surv * km_surv * hazard * (1.0 - hazard) / at_risk as f64 + term1;
        }

        let total_events = n_event_type + n_other_events;
        if total_events > 0 && at_risk > 0 {
            km_surv *= 1.0 - total_events as f64 / at_risk as f64;
        }

        unique_times.push(current_time);
        cif_values.push(cum_inc);
        variance_values.push(variance);
        n_risk_values.push(at_risk);
        n_events_values.push(n_event_type);

        at_risk -= total_at_time;
    }

    let z = match confidence_level {
        x if (x - 0.90).abs() < 0.01 => Z_SCORE_90,
        x if (x - 0.95).abs() < 0.01 => Z_SCORE_95,
        x if (x - 0.99).abs() < 0.01 => Z_SCORE_99,
        _ => Z_SCORE_95,
    };

    let cif_se: Vec<f64> = variance_values.iter().map(|&v| v.sqrt()).collect();
    let (ci_lower, ci_upper) = clamped_normal_ci_bounds(&cif_values, &cif_se, z, 0.0, 1.0);

    CompetingRisksCIF {
        times: unique_times,
        cif: cif_values,
        variance: variance_values,
        ci_lower,
        ci_upper,
        n_risk: n_risk_values,
        n_events: n_events_values,
        event_type,
    }
}

#[pyfunction]
#[pyo3(signature = (time, status, covariates, event_type, max_iter=25, eps=1e-9))]
pub fn finegray_regression(
    time: Vec<f64>,
    status: Vec<i32>,
    covariates: Vec<Vec<f64>>,
    event_type: i32,
    max_iter: usize,
    eps: f64,
) -> PyResult<FineGrayResult> {
    validate_finegray_regression_input(&time, &status, &covariates, event_type, max_iter, eps)?;

    Ok(detach_subdist(move || {
        finegray_regression_core(&time, &status, &covariates, event_type, max_iter, eps)
    }))
}

#[pyfunction]
#[pyo3(signature = (time, status, event_type, confidence_level=0.95))]
pub fn competing_risks_cif(
    time: Vec<f64>,
    status: Vec<i32>,
    event_type: i32,
    confidence_level: f64,
) -> PyResult<CompetingRisksCIF> {
    validate_competing_risks_input(&time, &status, event_type, confidence_level)?;

    Ok(detach_subdist(move || {
        competing_risks_cif_core(&time, &status, event_type, confidence_level)
    }))
}

fn validate_survival_outcome(time: &[f64], status: &[i32], event_type: i32) -> PyResult<()> {
    if time.is_empty() {
        return Err(value_error("time must not be empty"));
    }
    if time.len() != status.len() {
        return Err(value_error("time and status must have the same length"));
    }
    if event_type <= 0 {
        return Err(value_error("event_type must be positive"));
    }
    for (idx, &value) in time.iter().enumerate() {
        if !value.is_finite() {
            return Err(value_error(format!(
                "time contains non-finite value at index {}",
                idx
            )));
        }
        if value < 0.0 {
            return Err(value_error(format!(
                "time contains negative value {} at index {}",
                value, idx
            )));
        }
    }
    for (idx, &value) in status.iter().enumerate() {
        if value < 0 {
            return Err(value_error(format!(
                "status contains negative value {} at index {}",
                value, idx
            )));
        }
    }
    Ok(())
}

fn validate_finegray_regression_input(
    time: &[f64],
    status: &[i32],
    covariates: &[Vec<f64>],
    event_type: i32,
    max_iter: usize,
    eps: f64,
) -> PyResult<()> {
    validate_survival_outcome(time, status, event_type)?;
    if time.len() != covariates.len() {
        return Err(value_error("time and covariates must have the same length"));
    }
    if covariates.is_empty() || covariates[0].is_empty() {
        return Err(value_error("covariates must not be empty"));
    }
    let p = covariates[0].len();
    for (row_idx, row) in covariates.iter().enumerate() {
        if row.len() != p {
            return Err(value_error(format!(
                "all covariate rows must have the same length (row {} has {} instead of {})",
                row_idx,
                row.len(),
                p
            )));
        }
        for (col_idx, &value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(value_error(format!(
                    "covariates contains non-finite value at row {}, column {}",
                    row_idx, col_idx
                )));
            }
        }
    }
    if max_iter == 0 {
        return Err(value_error("max_iter must be positive"));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(value_error("eps must be a positive finite value"));
    }
    Ok(())
}

fn validate_competing_risks_input(
    time: &[f64],
    status: &[i32],
    event_type: i32,
    confidence_level: f64,
) -> PyResult<()> {
    validate_survival_outcome(time, status, event_type)?;
    if !confidence_level.is_finite() || !(0.0..1.0).contains(&confidence_level) {
        return Err(value_error(
            "confidence_level must be a finite value between 0 and 1",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_finegray_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let status = vec![1, 2, 1, 0, 2, 1, 0, 1, 2, 1];
        let covariates: Vec<Vec<f64>> = (0..10)
            .map(|i| vec![i as f64 * 0.1, (10 - i) as f64 * 0.1])
            .collect();

        let result = finegray_regression_core(&time, &status, &covariates, 1, 25, 1e-9);

        assert_eq!(result.coefficients.len(), 2);
        assert_eq!(result.std_errors.len(), 2);
        assert!(result.n_events > 0);
        assert!(result.n_competing > 0);
    }

    #[test]
    fn test_finegray_no_competing() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let status = vec![1, 1, 0, 1, 0];
        let covariates: Vec<Vec<f64>> = (0..5).map(|i| vec![i as f64 * 0.2]).collect();

        let result = finegray_regression_core(&time, &status, &covariates, 1, 25, 1e-9);

        assert_eq!(result.n_competing, 0);
        assert!(result.n_events > 0);
    }

    #[test]
    fn test_competing_risks_cif_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let status = vec![1, 2, 1, 0, 2, 1, 0, 1];

        let result = competing_risks_cif_core(&time, &status, 1, 0.95);

        assert!(!result.times.is_empty());
        assert_eq!(result.times.len(), result.cif.len());
        for &c in &result.cif {
            assert!((0.0..=1.0).contains(&c));
        }
        for i in 1..result.cif.len() {
            assert!(result.cif[i] >= result.cif[i - 1] - 1e-10);
        }
    }

    #[test]
    fn test_competing_risks_cif_multiple_types() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let status = vec![1, 2, 1, 2, 0];

        let cif1 = competing_risks_cif_core(&time, &status, 1, 0.95);
        let cif2 = competing_risks_cif_core(&time, &status, 2, 0.95);

        assert!(cif1.cif.last().unwrap_or(&0.0) > &0.0);
        assert!(cif2.cif.last().unwrap_or(&0.0) > &0.0);

        let total_cif = cif1.cif.last().unwrap_or(&0.0) + cif2.cif.last().unwrap_or(&0.0);
        assert!(total_cif <= 1.0 + 1e-10);
    }

    #[test]
    fn test_competing_risks_cif_empty() {
        let result = competing_risks_cif_core(&[], &[], 1, 0.95);
        assert!(result.times.is_empty());
        assert!(result.cif.is_empty());
    }

    #[test]
    fn test_censoring_km() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let status = vec![1, 0, 1, 0, 1];

        let (km_times, km_values) = compute_censoring_km(&time, &status);

        assert!(!km_times.is_empty());
        assert_eq!(km_times.len(), km_values.len());

        for &v in &km_values {
            assert!((0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn test_finegray_public_api_rejects_malformed_inputs() {
        #[cfg(feature = "python")]
        pyo3::Python::initialize();
        assert!(
            finegray_regression(vec![], vec![], vec![], 1, 25, 1e-9)
                .unwrap_err()
                .to_string()
                .contains("time must not be empty")
        );
        assert!(
            finegray_regression(vec![1.0], vec![1], vec![vec![f64::NAN]], 1, 25, 1e-9,)
                .unwrap_err()
                .to_string()
                .contains("covariates contains non-finite")
        );
        assert!(
            finegray_regression(vec![1.0], vec![1], vec![vec![0.0]], 1, 0, 1e-9)
                .unwrap_err()
                .to_string()
                .contains("max_iter must be positive")
        );
        assert!(
            finegray_regression(vec![1.0], vec![1], vec![vec![0.0]], 1, 25, f64::INFINITY)
                .unwrap_err()
                .to_string()
                .contains("eps must be")
        );
    }

    #[test]
    fn test_competing_risks_cif_public_api_rejects_malformed_inputs() {
        #[cfg(feature = "python")]
        pyo3::Python::initialize();
        assert!(
            competing_risks_cif(vec![1.0], vec![], 1, 0.95)
                .unwrap_err()
                .to_string()
                .contains("same length")
        );
        assert!(
            competing_risks_cif(vec![f64::INFINITY], vec![1], 1, 0.95)
                .unwrap_err()
                .to_string()
                .contains("time contains non-finite")
        );
        assert!(
            competing_risks_cif(vec![1.0], vec![-1], 1, 0.95)
                .unwrap_err()
                .to_string()
                .contains("status contains negative")
        );
        assert!(
            competing_risks_cif(vec![1.0], vec![1], 1, 1.0)
                .unwrap_err()
                .to_string()
                .contains("confidence_level")
        );
    }

    #[test]
    fn test_hazard_ratios_are_clamped_for_large_coefficients() {
        let result = FineGrayResult::new(
            vec![1_000.0],
            vec![1.0],
            vec![0.0],
            vec![1.0],
            vec![999.0],
            vec![1001.0],
            vec![vec![1.0]],
            0.0,
            0.0,
            1,
            0,
            0,
            1,
            1,
            true,
            1,
        );

        assert!(result.hazard_ratio()[0].is_finite());
        assert!(result.summary().contains("Fine-Gray"));
    }

    #[test]
    fn test_finegray_regression_ties_and_competing_converges() {
        let mut rng = crate::internal::rng::Rng::with_seed(555);
        let (n, p) = (60, 4);
        let time: Vec<f64> = (0..n).map(|_| (rng.usize(1..=15) as f64) * 0.5).collect();
        let status: Vec<i32> = (0..n).map(|_| rng.usize(0..3) as i32).collect();
        let covariates: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..p).map(|_| rng.f64() * 2.0 - 1.0).collect())
            .collect();

        let result = finegray_regression_core(&time, &status, &covariates, 1, 25, 1e-9);
        assert!(result.convergence);
        assert!(result.log_likelihood >= result.log_likelihood_null - 1e-10);
        assert!(
            result
                .std_errors
                .iter()
                .all(|&se| se.is_finite() && se > 0.0)
        );
        for k in 0..p {
            for l in (k + 1)..p {
                assert!(
                    (result.variance_matrix[k][l] - result.variance_matrix[l][k]).abs() < 1e-12
                );
            }
        }
    }
}
