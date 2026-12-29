use pyo3::prelude::*;
use rayon::prelude::*;

use crate::constants::{DIVISION_FLOOR, Z_SCORE_95, normal_ci_95, same_time};

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct IPCWInput {
    #[pyo3(get)]
    pub time: Vec<f64>,
    #[pyo3(get)]
    pub status: Vec<i32>,
    #[pyo3(get)]
    pub x_censoring: Vec<f64>,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub n_vars: usize,
}

#[pymethods]
impl IPCWInput {
    #[new]
    #[pyo3(signature = (time, status, x_censoring, n_obs, n_vars))]
    pub fn new(
        time: Vec<f64>,
        status: Vec<i32>,
        x_censoring: Vec<f64>,
        n_obs: usize,
        n_vars: usize,
    ) -> PyResult<Self> {
        let input = Self {
            time,
            status,
            x_censoring,
            n_obs,
            n_vars,
        };
        input.validate()?;
        Ok(input)
    }
}

impl IPCWInput {
    fn validate(&self) -> PyResult<()> {
        if self.time.len() != self.n_obs || self.status.len() != self.n_obs {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "time and status must have length n_obs",
            ));
        }
        if self.x_censoring.len() != self.n_obs * self.n_vars {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "x_censoring dimensions mismatch",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct IPCWConfig {
    #[pyo3(get, set)]
    pub stabilized: bool,
    #[pyo3(get, set)]
    pub trim: Option<f64>,
}

#[pymethods]
impl IPCWConfig {
    #[new]
    #[pyo3(signature = (stabilized=true, trim=None))]
    pub fn new(stabilized: bool, trim: Option<f64>) -> Self {
        Self { stabilized, trim }
    }
}

impl Default for IPCWConfig {
    fn default() -> Self {
        Self {
            stabilized: true,
            trim: Some(0.01),
        }
    }
}

#[derive(Debug, Clone)]
pub struct IPCWTreatmentInput {
    pub ipcw: IPCWInput,
    pub treatment: Vec<i32>,
    pub outcome: Vec<f64>,
    pub tau: Option<f64>,
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct IPCWResult {
    #[pyo3(get)]
    pub weights: Vec<f64>,
    #[pyo3(get)]
    pub censoring_probs: Vec<f64>,
    #[pyo3(get)]
    pub treatment_effect: f64,
    #[pyo3(get)]
    pub std_error: f64,
    #[pyo3(get)]
    pub ci_lower: f64,
    #[pyo3(get)]
    pub ci_upper: f64,
    #[pyo3(get)]
    pub n_effective: f64,
}

fn fit_logistic_and_update_sorted(
    x_sorted: &[f64],
    status_sorted: &[i32],
    risk_start: usize,
    band_end: usize,
    n_obs: usize,
    p: usize,
    max_iter: usize,
    beta: &mut [f64],
    gradient: &mut [f64],
    hessian_diag: &mut [f64],
    censoring_probs_sorted: &mut [f64],
) {
    beta.fill(0.0);

    for _ in 0..max_iter {
        gradient.fill(0.0);
        hessian_diag.fill(0.0);

        for k in risk_start..n_obs {
            let row = &x_sorted[k * p..(k + 1) * p];
            let mut eta = 0.0;
            for j in 0..p {
                eta += row[j] * beta[j];
            }
            let prob = 1.0 / (1.0 + (-eta.clamp(-700.0, 700.0)).exp());
            let y_k = if k < band_end && status_sorted[k] == 0 {
                1.0
            } else {
                0.0
            };
            let residual = y_k - prob;
            let w_p = prob * (1.0 - prob);

            for j in 0..p {
                let xij = row[j];
                gradient[j] += xij * residual;
                hessian_diag[j] += xij * xij * w_p;
            }
        }

        let mut max_change: f64 = 0.0;
        for j in 0..p {
            if hessian_diag[j].abs() > DIVISION_FLOOR {
                let update = gradient[j] / hessian_diag[j];
                beta[j] += update;
                max_change = max_change.max(update.abs());
            }
        }

        if max_change < 1e-6 {
            break;
        }
    }

    for k in risk_start..n_obs {
        let row = &x_sorted[k * p..(k + 1) * p];
        let mut eta = 0.0;
        for j in 0..p {
            eta += row[j] * beta[j];
        }
        let prob = 1.0 / (1.0 + (-eta.clamp(-700.0, 700.0)).exp());
        censoring_probs_sorted[k] *= 1.0 - prob;
    }
}

fn compute_ipcw_weights_core(
    time: &[f64],
    status: &[i32],
    x_censoring: &[f64],
    n_obs: usize,
    n_vars: usize,
    stabilized: bool,
    trim: Option<f64>,
) -> IPCWResult {
    let mut sorted_indices: Vec<usize> = (0..n_obs).collect();
    sorted_indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

    let mut time_sorted = Vec::with_capacity(n_obs);
    let mut status_sorted = Vec::with_capacity(n_obs);
    let mut x_sorted = Vec::with_capacity(n_obs * n_vars);
    for &idx in &sorted_indices {
        time_sorted.push(time[idx]);
        status_sorted.push(status[idx]);
        x_sorted.extend_from_slice(&x_censoring[idx * n_vars..(idx + 1) * n_vars]);
    }

    // Collect only unique times that actually have at least one censored observation.
    let mut tasks: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos < n_obs {
        let t = time_sorted[pos];
        let risk_start = pos;
        while pos < n_obs && time_sorted[pos] == t {
            pos += 1;
        }
        let mut band_end = pos;
        while band_end < n_obs && (time_sorted[band_end] - t).abs() < DIVISION_FLOOR {
            band_end += 1;
        }
        if status_sorted[risk_start..band_end].contains(&0) {
            tasks.push((risk_start, band_end));
        }
    }

    let censoring_probs_sorted = if tasks.len() >= 4 && tasks.len() * n_obs * n_vars.max(1) >= 4096
    {
        tasks
            .par_iter()
            .fold(
                || {
                    (
                        vec![1.0; n_obs],
                        vec![0.0; n_vars],
                        vec![0.0; n_vars],
                        vec![0.0; n_vars],
                    )
                },
                |(mut probs, mut beta, mut grad, mut hess), &(risk_start, band_end)| {
                    fit_logistic_and_update_sorted(
                        &x_sorted,
                        &status_sorted,
                        risk_start,
                        band_end,
                        n_obs,
                        n_vars,
                        50,
                        &mut beta,
                        &mut grad,
                        &mut hess,
                        &mut probs,
                    );
                    (probs, beta, grad, hess)
                },
            )
            .map(|(probs, _, _, _)| probs)
            .reduce(
                || vec![1.0; n_obs],
                |mut a, b| {
                    for k in 0..n_obs {
                        a[k] *= b[k];
                    }
                    a
                },
            )
    } else {
        let mut probs = vec![1.0; n_obs];
        let mut beta = vec![0.0; n_vars];
        let mut grad = vec![0.0; n_vars];
        let mut hess = vec![0.0; n_vars];
        for &(risk_start, band_end) in &tasks {
            fit_logistic_and_update_sorted(
                &x_sorted,
                &status_sorted,
                risk_start,
                band_end,
                n_obs,
                n_vars,
                50,
                &mut beta,
                &mut grad,
                &mut hess,
                &mut probs,
            );
        }
        probs
    };

    let trim_threshold = trim.unwrap_or(0.01);
    let mut censoring_probs = vec![1.0; n_obs];
    let mut weights = vec![0.0; n_obs];
    for (k, &idx) in sorted_indices.iter().enumerate() {
        let p = censoring_probs_sorted[k].max(trim_threshold);
        censoring_probs[idx] = p;
        weights[idx] = 1.0 / p;
    }

    if stabilized {
        let mut cum_surv = 1.0;
        let mut at_risk = n_obs;
        let mut i = 0;
        while i < n_obs {
            let current_time = time_sorted[i];
            let mut censored_count = 0usize;
            let start_i = i;
            while i < n_obs && same_time(time_sorted[i], current_time) {
                if status_sorted[i] == 0 {
                    censored_count += 1;
                }
                i += 1;
            }
            if censored_count > 0 && at_risk > 0 {
                cum_surv *= 1.0 - censored_count as f64 / at_risk as f64;
            }
            for &idx in &sorted_indices[start_i..i] {
                weights[idx] *= cum_surv;
            }
            at_risk -= i - start_i;
        }
    }

    let sum_w: f64 = weights.iter().sum();
    let sum_w2: f64 = weights.iter().map(|&w| w * w).sum();
    let n_effective = (sum_w * sum_w) / sum_w2;

    IPCWResult {
        weights,
        censoring_probs,
        treatment_effect: 0.0,
        std_error: 0.0,
        ci_lower: 0.0,
        ci_upper: 0.0,
        n_effective,
    }
}

fn compute_ipcw_weights_typed(input: &IPCWInput, config: &IPCWConfig) -> PyResult<IPCWResult> {
    input.validate()?;
    Ok(compute_ipcw_weights_core(
        &input.time,
        &input.status,
        &input.x_censoring,
        input.n_obs,
        input.n_vars,
        config.stabilized,
        config.trim,
    ))
}

#[pyfunction]
#[pyo3(signature = (time, status, x_censoring, n_obs, n_vars, stabilized=true, trim=None))]
pub fn compute_ipcw_weights(
    time: Vec<f64>,
    status: Vec<i32>,
    x_censoring: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    stabilized: bool,
    trim: Option<f64>,
) -> PyResult<IPCWResult> {
    let input = IPCWInput::new(time, status, x_censoring, n_obs, n_vars)?;
    let config = IPCWConfig::new(stabilized, trim);
    Ok(crate::causal::detach_gil(move || {
        compute_ipcw_weights_core(
            &input.time,
            &input.status,
            &input.x_censoring,
            input.n_obs,
            input.n_vars,
            config.stabilized,
            config.trim,
        )
    }))
}

#[cfg(test)]
fn compute_km_censoring(time: &[f64], status: &[i32], n: usize) -> Vec<f64> {
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

    let mut km_surv = vec![1.0; n];
    let mut cum_surv = 1.0;
    let mut at_risk = n;

    let mut i = 0;
    while i < n {
        let current_time = time[indices[i]];
        let mut censored_count = 0;

        let start_i = i;
        while i < n && same_time(time[indices[i]], current_time) {
            if status[indices[i]] == 0 {
                censored_count += 1;
            }
            i += 1;
        }

        if censored_count > 0 && at_risk > 0 {
            cum_surv *= 1.0 - censored_count as f64 / at_risk as f64;
        }

        for j in start_i..i {
            km_surv[indices[j]] = cum_surv;
        }

        at_risk -= i - start_i;
    }

    km_surv
}

fn ipcw_treatment_effect_typed(input: IPCWTreatmentInput) -> PyResult<IPCWResult> {
    input.ipcw.validate()?;
    if input.treatment.len() != input.ipcw.n_obs || input.outcome.len() != input.ipcw.n_obs {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "treatment and outcome must have length n_obs",
        ));
    }

    let ipcw = compute_ipcw_weights_typed(&input.ipcw, &IPCWConfig::default())?;

    let time = &input.ipcw.time;
    let status = &input.ipcw.status;
    let n_obs = input.ipcw.n_obs;
    let tau_val = input
        .tau
        .unwrap_or_else(|| time.iter().copied().fold(f64::NEG_INFINITY, f64::max));

    let mut sum_treated = 0.0;
    let mut sum_control = 0.0;
    let mut n_treated = 0.0;
    let mut n_control = 0.0;

    for i in 0..n_obs {
        let contrib = if (time[i] <= tau_val && status[i] == 1) || time[i] > tau_val {
            input.outcome[i] * ipcw.weights[i]
        } else {
            continue;
        };

        if input.treatment[i] == 1 {
            sum_treated += contrib;
            n_treated += ipcw.weights[i];
        } else {
            sum_control += contrib;
            n_control += ipcw.weights[i];
        }
    }

    let mean_treated = if n_treated > 0.0 {
        sum_treated / n_treated
    } else {
        0.0
    };
    let mean_control = if n_control > 0.0 {
        sum_control / n_control
    } else {
        0.0
    };
    let treatment_effect = mean_treated - mean_control;

    let mut var_sum = 0.0;
    for i in 0..n_obs {
        if time[i] <= tau_val || status[i] == 1 {
            let resid = if input.treatment[i] == 1 {
                input.outcome[i] - mean_treated
            } else {
                input.outcome[i] - mean_control
            };
            var_sum += ipcw.weights[i] * ipcw.weights[i] * resid * resid;
        }
    }

    let std_error = (var_sum / (n_treated + n_control).powi(2)).sqrt();
    let (ci_lower, ci_upper) = normal_ci_95(treatment_effect, std_error);

    Ok(IPCWResult {
        weights: ipcw.weights,
        censoring_probs: ipcw.censoring_probs,
        treatment_effect,
        std_error,
        ci_lower,
        ci_upper,
        n_effective: ipcw.n_effective,
    })
}

#[pyfunction]
#[pyo3(signature = (time, status, treatment, outcome, x_confounders, n_obs, n_vars, tau=None))]
pub fn ipcw_treatment_effect(
    time: Vec<f64>,
    status: Vec<i32>,
    treatment: Vec<i32>,
    outcome: Vec<f64>,
    x_confounders: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    tau: Option<f64>,
) -> PyResult<IPCWResult> {
    let ipcw = IPCWInput::new(time, status, x_confounders, n_obs, n_vars)?;
    if treatment.len() != n_obs || outcome.len() != n_obs {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "treatment and outcome must have length n_obs",
        ));
    }
    let input = IPCWTreatmentInput {
        ipcw,
        treatment,
        outcome,
        tau,
    };
    crate::causal::detach_gil(move || ipcw_treatment_effect_typed(input))
}

#[pyfunction]
#[pyo3(signature = (time, status, x_censoring, n_obs, n_vars, time_points))]
pub fn ipcw_kaplan_meier(
    time: Vec<f64>,
    status: Vec<i32>,
    x_censoring: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    time_points: Vec<f64>,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let ipcw_input = IPCWInput::new(time, status, x_censoring, n_obs, n_vars)?;

    Ok(crate::causal::detach_gil(move || {
        let ipcw = compute_ipcw_weights_core(
            &ipcw_input.time,
            &ipcw_input.status,
            &ipcw_input.x_censoring,
            ipcw_input.n_obs,
            ipcw_input.n_vars,
            true,
            Some(0.01),
        );

        let denom: f64 = ipcw.weights.iter().sum();

        // Sort events by time ascending and build prefix sums for O(log n) queries per time point.
        let mut events: Vec<(f64, f64, f64)> = Vec::new();
        for i in 0..n_obs {
            if ipcw_input.status[i] == 1 {
                let w = ipcw.weights[i];
                events.push((ipcw_input.time[i], w, w * w));
            }
        }
        events.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        let mut cum_w = 0.0;
        let mut cum_w2 = 0.0;
        for ev in &mut events {
            cum_w += ev.1;
            cum_w2 += ev.2;
            ev.1 = cum_w;
            ev.2 = cum_w2;
        }

        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        let inv_denom_sq = inv_denom * inv_denom;
        let mut survival = Vec::with_capacity(time_points.len());
        let mut ci_width = Vec::with_capacity(time_points.len());

        for &t in &time_points {
            let pos = events.partition_point(|&(ti, _, _)| ti <= t);
            let (numer, var_sum) = if pos > 0 {
                (events[pos - 1].1, events[pos - 1].2)
            } else {
                (0.0, 0.0)
            };

            let surv = if denom > 0.0 {
                1.0 - numer * inv_denom
            } else {
                1.0
            };
            let var = if denom > 0.0 {
                var_sum * inv_denom_sq
            } else {
                0.0
            };

            survival.push(surv);
            ci_width.push(Z_SCORE_95 * var.sqrt());
        }

        (time_points, survival, ci_width)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ipcw_weights() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let status = vec![1, 0, 1, 0, 1];
        let x = vec![1.0, 0.5, 0.0, 1.0, 0.5];

        let result = compute_ipcw_weights(time, status, x, 5, 1, true, Some(0.01)).unwrap();
        assert_eq!(result.weights.len(), 5);
        assert!(result.weights.iter().all(|&w| w >= 0.0));
    }

    #[test]
    fn test_km_censoring() {
        let time = vec![1.0, 2.0, 3.0, 4.0];
        let status = vec![1, 0, 1, 0];
        let km = compute_km_censoring(&time, &status, 4);
        assert_eq!(km.len(), 4);
        assert!(km.iter().all(|&s| (0.0..=1.0).contains(&s)));
    }

    #[test]
    fn test_ipcw_weights_dimension_mismatch() {
        let time = vec![1.0, 2.0, 3.0];
        let status = vec![1, 0];
        let x = vec![1.0, 0.5, 0.0];
        let result = compute_ipcw_weights(time, status, x, 3, 1, true, Some(0.01));
        assert!(result.is_err());
    }

    #[test]
    fn test_ipcw_weights_x_dimension_mismatch() {
        let time = vec![1.0, 2.0, 3.0];
        let status = vec![1, 0, 1];
        let x = vec![1.0, 0.5];
        let result = compute_ipcw_weights(time, status, x, 3, 1, true, Some(0.01));
        assert!(result.is_err());
    }

    #[test]
    fn test_ipcw_weights_all_events() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let status = vec![1, 1, 1, 1, 1];
        let x = vec![1.0, 0.5, 0.0, 1.0, 0.5];

        let result = compute_ipcw_weights(time, status, x, 5, 1, true, Some(0.01)).unwrap();
        assert_eq!(result.weights.len(), 5);
        assert!(result.weights.iter().all(|&w| w > 0.0));
        assert!(result.n_effective > 0.0);
    }

    #[test]
    fn test_ipcw_weights_unstabilized() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let status = vec![1, 0, 1, 0, 1];
        let x = vec![1.0, 0.5, 0.0, 1.0, 0.5];

        let stabilized = compute_ipcw_weights(
            time.clone(),
            status.clone(),
            x.clone(),
            5,
            1,
            true,
            Some(0.01),
        )
        .unwrap();
        let unstabilized = compute_ipcw_weights(time, status, x, 5, 1, false, Some(0.01)).unwrap();

        assert_eq!(stabilized.weights.len(), unstabilized.weights.len());
    }

    #[test]
    fn test_ipcw_treatment_effect_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let status = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let treatment = vec![1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
        let outcome = vec![2.0, 1.0, 2.5, 1.5, 3.0, 0.5, 2.2, 1.3, 2.8, 0.8];
        let x = vec![1.0, 0.5, 0.0, 1.0, 0.5, 0.3, 0.7, 0.2, 0.8, 0.4];

        let result = ipcw_treatment_effect_typed(IPCWTreatmentInput {
            ipcw: IPCWInput::new(time, status, x, 10, 1).unwrap(),
            treatment,
            outcome,
            tau: None,
        })
        .unwrap();

        assert_eq!(result.weights.len(), 10);
        assert_eq!(result.censoring_probs.len(), 10);
        assert!(result.treatment_effect.is_finite());
        assert!(result.std_error >= 0.0);
        assert!(result.ci_lower <= result.ci_upper);
    }

    #[test]
    fn test_ipcw_kaplan_meier_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let status = vec![1, 0, 1, 1, 0, 1, 0, 1];
        let x = vec![1.0, 0.5, 0.0, 1.0, 0.5, 0.3, 0.7, 0.2];
        let time_points = vec![2.0, 4.0, 6.0, 8.0];

        let (tp, survival, ci_width) =
            ipcw_kaplan_meier(time, status, x, 8, 1, time_points).unwrap();

        assert_eq!(tp.len(), 4);
        assert_eq!(survival.len(), 4);
        assert_eq!(ci_width.len(), 4);
        assert!(survival.iter().all(|&s| (0.0..=1.0).contains(&s)));
        assert!(ci_width.iter().all(|&c| c >= 0.0));
    }

    #[test]
    fn test_km_censoring_all_censored() {
        let time = vec![1.0, 2.0, 3.0, 4.0];
        let status = vec![0, 0, 0, 0];
        let km = compute_km_censoring(&time, &status, 4);
        assert_eq!(km.len(), 4);
        assert!(km.iter().all(|&s| s <= 1.0));
    }
}
