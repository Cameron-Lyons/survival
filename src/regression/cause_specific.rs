use crate::constants::{exp_ci_bounds_95, same_time};
use crate::internal::matrix::{matrix_inverse, matrix_rows};
use crate::internal::validation::{
    validate_finite, validate_no_nan, validate_non_empty, validate_non_negative,
};
use ndarray::Array2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

#[cfg(feature = "python")]
#[inline]
fn detach_cause_specific<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let mut f = Some(f);
    match pyo3::Python::try_attach(|py| py.detach(|| (f.take().unwrap())())) {
        Some(result) => result,
        None => (f.take().unwrap())(),
    }
}

#[cfg(not(feature = "python"))]
#[inline]
fn detach_cause_specific<T>(f: impl FnOnce() -> T) -> T {
    f()
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum CensoringType {
    Censored,
    Competing,
}

#[cfg(feature = "python")]
#[pymethods]
impl CensoringType {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "censored" => Ok(CensoringType::Censored),
            "competing" => Ok(CensoringType::Competing),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown censoring type. Use 'censored' or 'competing'",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CauseSpecificCoxConfig {
    #[pyo3(get, set)]
    pub cause_of_interest: i32,
    #[pyo3(get, set)]
    pub treat_other_causes_as: CensoringType,
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub tol: f64,
    #[pyo3(get, set)]
    pub ties: String,
}

#[pymethods]
impl CauseSpecificCoxConfig {
    #[new]
    #[pyo3(signature = (
        cause_of_interest=1,
        treat_other_causes_as=CensoringType::Censored,
        max_iter=100,
        tol=1e-9,
        ties="breslow"
    ))]
    pub fn new(
        cause_of_interest: i32,
        treat_other_causes_as: CensoringType,
        max_iter: usize,
        tol: f64,
        ties: &str,
    ) -> PyResult<Self> {
        if cause_of_interest < 1 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "cause_of_interest must be >= 1",
            ));
        }
        if max_iter == 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "max_iter must be positive",
            ));
        }
        let ties_lower = ties.to_lowercase();
        if ties_lower != "breslow" && ties_lower != "efron" {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "ties must be 'breslow' or 'efron'",
            ));
        }

        Ok(CauseSpecificCoxConfig {
            cause_of_interest,
            treat_other_causes_as,
            max_iter,
            tol,
            ties: ties_lower,
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CauseSpecificCoxResult {
    #[pyo3(get)]
    pub coefficients: Vec<f64>,
    #[pyo3(get)]
    pub std_errors: Vec<f64>,
    #[pyo3(get)]
    pub hazard_ratios: Vec<f64>,
    #[pyo3(get)]
    pub hr_ci_lower: Vec<f64>,
    #[pyo3(get)]
    pub hr_ci_upper: Vec<f64>,
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[pyo3(get)]
    pub n_events: usize,
    #[pyo3(get)]
    pub n_at_risk: usize,
    #[pyo3(get)]
    pub n_competing: usize,
    #[pyo3(get)]
    pub n_censored: usize,
    #[pyo3(get)]
    pub n_iter: usize,
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub cause_of_interest: i32,
    #[pyo3(get)]
    pub baseline_hazard_times: Vec<f64>,
    #[pyo3(get)]
    pub baseline_hazard: Vec<f64>,
    #[pyo3(get)]
    pub cumulative_baseline_hazard: Vec<f64>,
}

#[cfg(feature = "python")]
impl CauseSpecificCoxResult {
    #[inline]
    fn row_exp_lp(&self, x: &[f64], i: usize) -> f64 {
        let p = self.coefficients.len();
        x[i * p..(i + 1) * p]
            .iter()
            .zip(self.coefficients.iter())
            .map(|(&xv, &c)| xv * c)
            .sum::<f64>()
            .exp()
    }
}

#[pymethods]
impl CauseSpecificCoxResult {
    fn __repr__(&self) -> String {
        format!(
            "CauseSpecificCoxResult(cause={}, n_events={}, converged={})",
            self.cause_of_interest, self.n_events, self.converged
        )
    }

    #[cfg(feature = "python")]
    fn predict_cumulative_hazard(&self, x: Vec<f64>, n_obs: usize) -> Vec<Vec<f64>> {
        detach_cause_specific(|| {
            (0..n_obs)
                .into_par_iter()
                .map(|i| {
                    let exp_lp = self.row_exp_lp(&x, i);
                    self.cumulative_baseline_hazard
                        .iter()
                        .map(|&h0| h0 * exp_lp)
                        .collect()
                })
                .collect()
        })
    }

    #[cfg(feature = "python")]
    fn predict_survival(&self, x: Vec<f64>, n_obs: usize) -> Vec<Vec<f64>> {
        detach_cause_specific(|| {
            (0..n_obs)
                .into_par_iter()
                .map(|i| {
                    let neg_exp_lp = -self.row_exp_lp(&x, i);
                    self.cumulative_baseline_hazard
                        .iter()
                        .map(|&h0| (h0 * neg_exp_lp).exp())
                        .collect()
                })
                .collect()
        })
    }

    #[cfg(feature = "python")]
    fn predict_cif(&self, x: Vec<f64>, n_obs: usize) -> Vec<Vec<f64>> {
        detach_cause_specific(|| {
            let n_times = self.baseline_hazard.len();
            (0..n_obs)
                .into_par_iter()
                .map(|i| {
                    let exp_lp = self.row_exp_lp(&x, i);
                    let mut cif = Vec::with_capacity(n_times);
                    let mut cum_inc = 0.0;
                    let mut prev_surv = 1.0;

                    for &h0_t in &self.baseline_hazard {
                        let h_t = h0_t * exp_lp;
                        cum_inc += prev_surv * h_t;
                        prev_surv *= (1.0 - h_t).max(0.0);
                        cif.push(cum_inc);
                    }

                    cif
                })
                .collect()
        })
    }
}

fn validate_cause_specific_config(config: &CauseSpecificCoxConfig) -> PyResult<()> {
    if config.cause_of_interest < 1 {
        return Err(PyValueError::new_err("cause_of_interest must be >= 1"));
    }
    if config.max_iter == 0 {
        return Err(PyValueError::new_err("max_iter must be positive"));
    }
    if !config.tol.is_finite() || config.tol <= 0.0 {
        return Err(PyValueError::new_err("tol must be finite and positive"));
    }
    if !config.ties.eq_ignore_ascii_case("breslow") && !config.ties.eq_ignore_ascii_case("efron") {
        return Err(PyValueError::new_err("ties must be 'breslow' or 'efron'"));
    }
    Ok(())
}

fn validate_cause_specific_inputs(
    x: &[f64],
    n_obs: usize,
    n_vars: usize,
    time: &[f64],
    cause: &[i32],
    weights: Option<&[f64]>,
) -> PyResult<()> {
    if n_obs == 0 {
        return Err(PyValueError::new_err("n_obs must be positive"));
    }
    if n_vars == 0 {
        return Err(PyValueError::new_err("n_vars must be positive"));
    }

    let expected_x_len = n_obs.checked_mul(n_vars).ok_or_else(|| {
        PyValueError::new_err("n_obs * n_vars overflowed while validating x length")
    })?;
    if x.len() != expected_x_len {
        return Err(PyValueError::new_err("x length must equal n_obs * n_vars"));
    }
    if time.len() != n_obs || cause.len() != n_obs {
        return Err(PyValueError::new_err(
            "time and cause must have length n_obs",
        ));
    }

    validate_no_nan(x, "x")?;
    validate_finite(x, "x")?;
    validate_no_nan(time, "time")?;
    validate_finite(time, "time")?;
    validate_non_negative(time, "time")?;
    for (idx, &value) in cause.iter().enumerate() {
        if value < 0 {
            return Err(PyValueError::new_err(format!(
                "cause must contain non-negative values; got {value} at index {idx}"
            )));
        }
    }

    if let Some(weights) = weights {
        validate_non_empty(weights, "weights")?;
        if weights.len() != n_obs {
            return Err(PyValueError::new_err("weights must have length n_obs"));
        }
        validate_no_nan(weights, "weights")?;
        validate_finite(weights, "weights")?;
        validate_non_negative(weights, "weights")?;
        if weights.iter().all(|&weight| weight == 0.0) {
            return Err(PyValueError::new_err(
                "weights must include at least one positive value",
            ));
        }
    }

    Ok(())
}

#[inline]
fn observation_weight(weights: Option<&[f64]>, idx: usize) -> f64 {
    weights.map_or(1.0, |values| values[idx])
}

struct CauseSpecificPrepared {
    n: usize,
    p: usize,
    x_desc: Vec<f64>,
    time_desc: Vec<f64>,
    cause_desc: Vec<i32>,
    weights_desc: Option<Vec<f64>>,
}

impl CauseSpecificPrepared {
    fn build(
        x: &[f64],
        n: usize,
        p: usize,
        time: &[f64],
        cause: &[i32],
        weights: Option<&[f64]>,
    ) -> Self {
        let mut sorted_desc: Vec<usize> = (0..n).collect();
        sorted_desc.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

        let mut x_desc = Vec::with_capacity(n * p);
        let mut time_desc = Vec::with_capacity(n);
        let mut cause_desc = Vec::with_capacity(n);
        for &idx in &sorted_desc {
            x_desc.extend_from_slice(&x[idx * p..(idx + 1) * p]);
            time_desc.push(time[idx]);
            cause_desc.push(cause[idx]);
        }
        let weights_desc = weights.map(|w| sorted_desc.iter().map(|&idx| w[idx]).collect());

        Self {
            n,
            p,
            x_desc,
            time_desc,
            cause_desc,
            weights_desc,
        }
    }
}

struct CauseSpecificScratch {
    eta: Vec<f64>,
    exp_eta: Vec<f64>,
    weighted_x: Vec<f64>,
    x_bar: Vec<f64>,
    ev_inv_risk: Vec<f64>,
    row_weight: Vec<f64>,
    gradient: Vec<f64>,
    hessian: Vec<f64>,
    aug: Vec<f64>,
    rhs: Vec<f64>,
    delta: Vec<f64>,
}

impl CauseSpecificScratch {
    fn new(n: usize, p: usize) -> Self {
        Self {
            eta: vec![0.0; n],
            exp_eta: vec![0.0; n],
            weighted_x: vec![0.0; p],
            x_bar: vec![0.0; p],
            ev_inv_risk: vec![0.0; n],
            row_weight: vec![0.0; n],
            gradient: vec![0.0; p],
            hessian: vec![0.0; p * p],
            aug: vec![0.0; p * p],
            rhs: vec![0.0; p],
            delta: vec![0.0; p],
        }
    }
}

#[inline]
fn is_at_risk_cause(c: i32, cause_of_interest: i32, treat_other_as: CensoringType) -> bool {
    match treat_other_as {
        CensoringType::Censored => true,
        CensoringType::Competing => c == 0 || c == cause_of_interest,
    }
}

fn compute_cause_specific_gradient_hessian_fast(
    prep: &CauseSpecificPrepared,
    beta: &[f64],
    cause_of_interest: i32,
    treat_other_as: CensoringType,
    scratch: &mut CauseSpecificScratch,
) -> f64 {
    let n = prep.n;
    let p = prep.p;

    let all_zero_beta = beta.iter().all(|&b| b == 0.0);
    if all_zero_beta {
        scratch.eta.fill(0.0);
        scratch.exp_eta.fill(1.0);
    } else {
        for ((eta_dst, exp_dst), row) in scratch
            .eta
            .iter_mut()
            .zip(scratch.exp_eta.iter_mut())
            .zip(prep.x_desc.chunks_exact(p))
        {
            let mut e = 0.0;
            for (&xv, &b) in row.iter().zip(beta.iter()) {
                e += xv * b;
            }
            let clamped = e.clamp(-700.0, 700.0);
            *eta_dst = clamped;
            *exp_dst = clamped.exp();
        }
    }

    scratch.gradient.fill(0.0);
    scratch.hessian.fill(0.0);
    scratch.weighted_x.fill(0.0);

    let weights = prep.weights_desc.as_deref();
    let mut risk_sum = 0.0;
    let mut loglik = 0.0;

    for r in 0..n {
        let cw = observation_weight(weights, r);
        let c = prep.cause_desc[r];
        let row = &prep.x_desc[r * p..(r + 1) * p];

        if is_at_risk_cause(c, cause_of_interest, treat_other_as) {
            let w = cw * scratch.exp_eta[r];
            risk_sum += w;
            for (wx, &x) in scratch.weighted_x.iter_mut().zip(row).take(p) {
                *wx += w * x;
            }
        }

        if c == cause_of_interest && risk_sum > 0.0 {
            let inv_r = 1.0 / risk_sum;
            loglik += cw * (scratch.eta[r] - risk_sum.ln());
            scratch.ev_inv_risk[r] = cw * inv_r;

            for (j, &x) in row.iter().enumerate().take(p) {
                let xb = scratch.weighted_x[j] * inv_r;
                scratch.x_bar[j] = xb;
                scratch.gradient[j] += cw * (x - xb);
            }

            // hessian += cw * x_bar * x_bar^T (upper triangle)
            for j in 0..p {
                let c_xj = cw * scratch.x_bar[j];
                let hrow = &mut scratch.hessian[j * p..(j + 1) * p];
                for (h, &xb_k) in hrow[j..p].iter_mut().zip(&scratch.x_bar[j..p]) {
                    *h += c_xj * xb_k;
                }
            }
        } else {
            scratch.ev_inv_risk[r] = 0.0;
        }
    }

    // Backward suffix sum of ev_inv_risk to collapse weighted_x_outer into one weighted Gram pass.
    let mut suffix = 0.0;
    for r in (0..n).rev() {
        suffix += scratch.ev_inv_risk[r];
        let c = prep.cause_desc[r];
        if suffix != 0.0 && is_at_risk_cause(c, cause_of_interest, treat_other_as) {
            scratch.row_weight[r] = observation_weight(weights, r) * scratch.exp_eta[r] * suffix;
        } else {
            scratch.row_weight[r] = 0.0;
        }
    }

    for r in 0..n {
        let w = scratch.row_weight[r];
        if w == 0.0 {
            continue;
        }
        let row = &prep.x_desc[r * p..(r + 1) * p];
        for j in 0..p {
            let wxj = w * row[j];
            let hrow = &mut scratch.hessian[j * p..(j + 1) * p];
            for k in j..p {
                hrow[k] -= wxj * row[k];
            }
        }
    }

    for j in 0..p {
        for k in (j + 1)..p {
            scratch.hessian[k * p + j] = scratch.hessian[j * p + k];
        }
    }

    loglik
}

fn solve_linear_system_flat(
    a: &[f64],
    b: &[f64],
    n: usize,
    aug: &mut [f64],
    rhs: &mut [f64],
    x: &mut [f64],
) -> bool {
    aug.copy_from_slice(a);
    rhs.copy_from_slice(b);

    for i in 0..n {
        let mut max_row = i;
        let mut max_val = aug[i * n + i].abs();
        for k in (i + 1)..n {
            let v = aug[k * n + i].abs();
            if v > max_val {
                max_val = v;
                max_row = k;
            }
        }
        if max_row != i {
            for col in i..n {
                aug.swap(i * n + col, max_row * n + col);
            }
            rhs.swap(i, max_row);
        }

        let pivot = aug[i * n + i];
        if pivot.abs() < 1e-12 {
            return false;
        }

        let inv_pivot = 1.0 / pivot;
        let rhs_i = rhs[i];
        let (upper, lower) = aug.split_at_mut((i + 1) * n);
        let pivot_row = &upper[i * n..(i + 1) * n];
        for k in (i + 1)..n {
            let lower_row = &mut lower[(k - i - 1) * n..(k - i) * n];
            let factor = lower_row[i] * inv_pivot;
            rhs[k] -= factor * rhs_i;
            for col in i..n {
                lower_row[col] -= factor * pivot_row[col];
            }
        }
    }

    for i in (0..n).rev() {
        let mut sum = rhs[i];
        let row = &aug[i * n..(i + 1) * n];
        for j in (i + 1)..n {
            sum -= row[j] * x[j];
        }
        x[i] = sum / row[i];
    }

    true
}

fn compute_baseline_hazard_fast(
    prep: &CauseSpecificPrepared,
    exp_eta_desc: &[f64],
    cause_of_interest: i32,
    treat_other_as: CensoringType,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = prep.n;
    let weights = prep.weights_desc.as_deref();

    // `prep.*_desc` is sorted descending by time; ascending position `a` maps to `r = n - 1 - a`.
    // Build suffix_risk[a] = sum_{m >= a, at_risk(m)} w_m * exp_eta_m in one O(n) pass.
    let mut suffix_risk = vec![0.0; n + 1];
    let mut running = 0.0;
    for r in 0..n {
        if is_at_risk_cause(prep.cause_desc[r], cause_of_interest, treat_other_as) {
            running += observation_weight(weights, r) * exp_eta_desc[r];
        }
        suffix_risk[n - 1 - r] = running;
    }

    let mut unique_event_times = Vec::new();
    let mut baseline_hazard = Vec::new();
    let mut cumulative_hazard = Vec::new();

    let mut cum_h0 = 0.0;
    let mut a = 0usize;
    let mut risk_ptr = 0usize;

    while a < n {
        let r = n - 1 - a;
        if prep.cause_desc[r] != cause_of_interest {
            a += 1;
            continue;
        }

        let current_time = prep.time_desc[r];

        while risk_ptr < n && prep.time_desc[n - 1 - risk_ptr] < current_time {
            risk_ptr += 1;
        }
        let risk_sum = suffix_risk[risk_ptr];

        let mut n_events = 0.0;
        while a < n && same_time(prep.time_desc[n - 1 - a], current_time) {
            let r_cur = n - 1 - a;
            if prep.cause_desc[r_cur] == cause_of_interest {
                n_events += observation_weight(weights, r_cur);
            }
            a += 1;
        }

        if risk_sum > 0.0 && n_events > 0.0 {
            let h0 = n_events / risk_sum;
            cum_h0 += h0;

            unique_event_times.push(current_time);
            baseline_hazard.push(h0);
            cumulative_hazard.push(cum_h0);
        }
    }

    (unique_event_times, baseline_hazard, cumulative_hazard)
}

#[pyfunction]
#[pyo3(signature = (x, n_obs, n_vars, time, cause, config, weights=None))]
pub fn cause_specific_cox(
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    time: Vec<f64>,
    cause: Vec<i32>,
    config: &CauseSpecificCoxConfig,
    weights: Option<Vec<f64>>,
) -> PyResult<CauseSpecificCoxResult> {
    validate_cause_specific_inputs(&x, n_obs, n_vars, &time, &cause, weights.as_deref())?;
    validate_cause_specific_config(config)?;

    let config_cloned = config.clone();
    Ok(detach_cause_specific(move || {
        let prep =
            CauseSpecificPrepared::build(&x, n_obs, n_vars, &time, &cause, weights.as_deref());
        cause_specific_cox_fit_prepared(&prep, &config_cloned)
    }))
}

fn cause_specific_cox_fit_prepared(
    prep: &CauseSpecificPrepared,
    config: &CauseSpecificCoxConfig,
) -> CauseSpecificCoxResult {
    let n_obs = prep.n;
    let n_vars = prep.p;

    let mut n_events = 0usize;
    let mut n_competing = 0usize;
    let mut n_censored = 0usize;
    for &c in &prep.cause_desc {
        if c == config.cause_of_interest {
            n_events += 1;
        } else if c == 0 {
            n_censored += 1;
        } else if c > 0 {
            n_competing += 1;
        }
    }

    let mut scratch = CauseSpecificScratch::new(n_obs, n_vars);
    let mut beta = vec![0.0; n_vars];
    let mut converged = false;
    let mut n_iter = 0;
    let mut loglik = 0.0;

    for iter in 0..config.max_iter {
        n_iter = iter + 1;

        loglik = compute_cause_specific_gradient_hessian_fast(
            prep,
            &beta,
            config.cause_of_interest,
            config.treat_other_causes_as,
            &mut scratch,
        );

        if !solve_linear_system_flat(
            &scratch.hessian,
            &scratch.gradient,
            n_vars,
            &mut scratch.aug,
            &mut scratch.rhs,
            &mut scratch.delta,
        ) {
            break;
        }

        let mut max_change = 0.0f64;
        for (b, &d) in beta.iter_mut().zip(&scratch.delta).take(n_vars) {
            max_change = max_change.max(d.abs());
            *b += d;
        }

        if max_change < config.tol {
            converged = true;
            break;
        }
    }

    compute_cause_specific_gradient_hessian_fast(
        prep,
        &beta,
        config.cause_of_interest,
        config.treat_other_causes_as,
        &mut scratch,
    );

    let final_hess_mat = Array2::from_shape_vec((n_vars, n_vars), scratch.hessian.clone())
        .expect("hessian dimensions match n_vars * n_vars");
    let var_cov = matrix_inverse(&final_hess_mat)
        .map(|inv| matrix_rows(&inv))
        .unwrap_or_else(|| vec![vec![0.0; n_vars]; n_vars]);

    let std_errors: Vec<f64> = (0..n_vars)
        .map(|j| {
            var_cov[j][j]
                .abs()
                .sqrt()
                .max(crate::constants::DIVISION_FLOOR)
        })
        .collect();

    let hazard_ratios: Vec<f64> = beta.iter().map(|&b| b.exp()).collect();

    let (hr_ci_lower, hr_ci_upper) = exp_ci_bounds_95(&beta, &std_errors);

    // `scratch.exp_eta` already holds exp(clamped(x_desc * beta)) from the final Hessian evaluation.
    let (baseline_times, baseline_hazard, cum_baseline_hazard) = compute_baseline_hazard_fast(
        prep,
        &scratch.exp_eta,
        config.cause_of_interest,
        config.treat_other_causes_as,
    );

    CauseSpecificCoxResult {
        coefficients: beta,
        std_errors,
        hazard_ratios,
        hr_ci_lower,
        hr_ci_upper,
        log_likelihood: loglik,
        n_events,
        n_at_risk: n_obs,
        n_competing,
        n_censored,
        n_iter,
        converged,
        cause_of_interest: config.cause_of_interest,
        baseline_hazard_times: baseline_times,
        baseline_hazard,
        cumulative_baseline_hazard: cum_baseline_hazard,
    }
}

#[pyfunction]
#[pyo3(signature = (x, n_obs, n_vars, time, cause, max_cause, weights=None, max_iter=100, tol=1e-9))]
pub fn cause_specific_cox_all(
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    time: Vec<f64>,
    cause: Vec<i32>,
    max_cause: i32,
    weights: Option<Vec<f64>>,
    max_iter: usize,
    tol: f64,
) -> PyResult<Vec<CauseSpecificCoxResult>> {
    if max_cause < 1 {
        return Err(PyValueError::new_err("max_cause must be >= 1"));
    }
    if max_iter == 0 {
        return Err(PyValueError::new_err("max_iter must be positive"));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(PyValueError::new_err("tol must be finite and positive"));
    }
    validate_cause_specific_inputs(&x, n_obs, n_vars, &time, &cause, weights.as_deref())?;

    Ok(detach_cause_specific(move || {
        let prep =
            CauseSpecificPrepared::build(&x, n_obs, n_vars, &time, &cause, weights.as_deref());
        let fit_cause = |c| {
            let config = CauseSpecificCoxConfig {
                cause_of_interest: c,
                treat_other_causes_as: CensoringType::Censored,
                max_iter,
                tol,
                ties: String::from("breslow"),
            };
            cause_specific_cox_fit_prepared(&prep, &config)
        };
        if max_cause >= 2 && n_obs * n_vars >= 1024 {
            (1..=max_cause).into_par_iter().map(fit_cause).collect()
        } else {
            (1..=max_cause).map(fit_cause).collect()
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(left: f64, right: f64) {
        if left == right {
            return;
        }

        assert!(
            (left - right).abs() < 1e-12,
            "expected {left} to equal {right}"
        );
    }

    fn assert_vec_close(left: &[f64], right: &[f64]) {
        assert_eq!(left.len(), right.len());
        for (&left_value, &right_value) in left.iter().zip(right) {
            assert_close(left_value, right_value);
        }
    }

    fn assert_result_close(left: &CauseSpecificCoxResult, right: &CauseSpecificCoxResult) {
        assert_vec_close(&left.coefficients, &right.coefficients);
        assert_vec_close(&left.std_errors, &right.std_errors);
        assert_vec_close(&left.hazard_ratios, &right.hazard_ratios);
        assert_vec_close(&left.hr_ci_lower, &right.hr_ci_lower);
        assert_vec_close(&left.hr_ci_upper, &right.hr_ci_upper);
        assert_close(left.log_likelihood, right.log_likelihood);
        assert_eq!(left.n_events, right.n_events);
        assert_eq!(left.n_at_risk, right.n_at_risk);
        assert_eq!(left.n_competing, right.n_competing);
        assert_eq!(left.n_censored, right.n_censored);
        assert_eq!(left.n_iter, right.n_iter);
        assert_eq!(left.converged, right.converged);
        assert_eq!(left.cause_of_interest, right.cause_of_interest);
        assert_vec_close(&left.baseline_hazard_times, &right.baseline_hazard_times);
        assert_vec_close(&left.baseline_hazard, &right.baseline_hazard);
        assert_vec_close(
            &left.cumulative_baseline_hazard,
            &right.cumulative_baseline_hazard,
        );
    }

    #[test]
    fn test_config_validation() {
        assert!(
            CauseSpecificCoxConfig::new(0, CensoringType::Censored, 100, 1e-9, "breslow").is_err()
        );
        assert!(
            CauseSpecificCoxConfig::new(1, CensoringType::Censored, 0, 1e-9, "breslow").is_err()
        );
        assert!(
            CauseSpecificCoxConfig::new(1, CensoringType::Censored, 100, 1e-9, "invalid").is_err()
        );
    }

    #[test]
    fn test_cause_specific_cox_basic() {
        let x = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.5, 0.5];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let cause = vec![1, 2, 0, 1, 2];
        let config =
            CauseSpecificCoxConfig::new(1, CensoringType::Censored, 100, 1e-5, "breslow").unwrap();

        let result = cause_specific_cox(x, 5, 2, time, cause, &config, None).unwrap();
        assert_eq!(result.coefficients.len(), 2);
        assert_eq!(result.n_events, 2);
        assert_eq!(result.n_competing, 2);
        assert_eq!(result.n_censored, 1);
    }

    #[test]
    fn test_cause_specific_cox_unweighted_matches_unit_weights() {
        let x = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.5, 0.5];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let cause = vec![1, 2, 0, 1, 2];
        let config =
            CauseSpecificCoxConfig::new(1, CensoringType::Censored, 100, 1e-5, "breslow").unwrap();

        let unweighted =
            cause_specific_cox(x.clone(), 5, 2, time.clone(), cause.clone(), &config, None)
                .unwrap();
        let unit_weighted =
            cause_specific_cox(x, 5, 2, time, cause, &config, Some(vec![1.0; 5])).unwrap();

        assert_result_close(&unweighted, &unit_weighted);
    }

    #[test]
    fn test_cause_specific_cox_all_keeps_requested_causes() {
        let x = vec![1.0, 0.0, 0.0, 1.0];
        let time = vec![1.0, 2.0];
        let cause = vec![1, 0];

        let results = cause_specific_cox_all(x, 2, 2, time, cause, 3, None, 5, 1e-5).unwrap();

        assert_eq!(results.len(), 3);
        assert_eq!(results[0].n_events, 1);
        assert_eq!(results[1].n_events, 0);
        assert_eq!(results[2].n_events, 0);
    }

    #[test]
    fn test_cause_specific_cox_all_unweighted_matches_unit_weights() {
        let x = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.5, 0.5];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let cause = vec![1, 2, 0, 1, 2];

        let unweighted = cause_specific_cox_all(
            x.clone(),
            5,
            2,
            time.clone(),
            cause.clone(),
            2,
            None,
            100,
            1e-5,
        )
        .unwrap();
        let unit_weighted =
            cause_specific_cox_all(x, 5, 2, time, cause, 2, Some(vec![1.0; 5]), 100, 1e-5).unwrap();

        assert_eq!(unweighted.len(), unit_weighted.len());
        for (left, right) in unweighted.iter().zip(&unit_weighted) {
            assert_result_close(left, right);
        }
    }

    #[test]
    fn test_cause_specific_cox_validates_public_inputs() {
        let config =
            CauseSpecificCoxConfig::new(1, CensoringType::Censored, 100, 1e-5, "breslow").unwrap();

        let err = cause_specific_cox(
            vec![1.0, 2.0],
            2,
            1,
            vec![1.0, 2.0],
            vec![1, -1],
            &config,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("cause must contain non-negative"));

        let err = cause_specific_cox(
            vec![1.0, 2.0],
            2,
            1,
            vec![1.0, f64::INFINITY],
            vec![1, 0],
            &config,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("time contains non-finite"));

        let err = cause_specific_cox(
            vec![1.0, 2.0],
            2,
            1,
            vec![1.0, 2.0],
            vec![1, 0],
            &config,
            Some(vec![1.0]),
        )
        .unwrap_err();
        assert!(err.to_string().contains("weights must have length n_obs"));

        let err = cause_specific_cox_all(
            vec![1.0, 2.0],
            2,
            1,
            vec![1.0, 2.0],
            vec![1, 0],
            0,
            None,
            100,
            1e-5,
        )
        .unwrap_err();
        assert!(err.to_string().contains("max_cause must be >= 1"));
    }

    #[test]
    fn test_competing_censoring_type() {
        let x = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.5, 0.5];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let cause = vec![1, 2, 0, 1, 2];

        let config_censored =
            CauseSpecificCoxConfig::new(1, CensoringType::Censored, 100, 1e-5, "breslow").unwrap();
        let config_competing =
            CauseSpecificCoxConfig::new(1, CensoringType::Competing, 100, 1e-5, "breslow").unwrap();

        let result_censored = cause_specific_cox(
            x.clone(),
            5,
            2,
            time.clone(),
            cause.clone(),
            &config_censored,
            None,
        )
        .unwrap();
        let result_competing =
            cause_specific_cox(x, 5, 2, time, cause, &config_competing, None).unwrap();

        assert_eq!(result_censored.n_events, result_competing.n_events);
    }
}
