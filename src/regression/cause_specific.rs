use crate::constants::{exp_ci_bounds_95, same_time};
use crate::internal::matrix::invert_matrix;
use crate::internal::validation::{
    validate_finite, validate_no_nan, validate_non_empty, validate_non_negative,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
#[cfg(feature = "python")]
use rayon::prelude::*;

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
        let n_vars = self.coefficients.len();

        (0..n_obs)
            .into_par_iter()
            .map(|i| {
                let mut linear_pred = 0.0;
                for j in 0..n_vars {
                    linear_pred += x[i * n_vars + j] * self.coefficients[j];
                }
                let exp_lp = linear_pred.exp();

                self.cumulative_baseline_hazard
                    .iter()
                    .map(|&h0| h0 * exp_lp)
                    .collect()
            })
            .collect()
    }

    #[cfg(feature = "python")]
    fn predict_survival(&self, x: Vec<f64>, n_obs: usize) -> Vec<Vec<f64>> {
        let cum_haz = self.predict_cumulative_hazard(x, n_obs);
        cum_haz
            .into_par_iter()
            .map(|h| h.iter().map(|&ch| (-ch).exp()).collect())
            .collect()
    }

    #[cfg(feature = "python")]
    fn predict_cif(&self, x: Vec<f64>, n_obs: usize) -> Vec<Vec<f64>> {
        let n_vars = self.coefficients.len();
        let n_times = self.baseline_hazard_times.len();

        (0..n_obs)
            .into_par_iter()
            .map(|i| {
                let mut linear_pred = 0.0;
                for j in 0..n_vars {
                    linear_pred += x[i * n_vars + j] * self.coefficients[j];
                }
                let exp_lp = linear_pred.exp();

                let mut cif = Vec::with_capacity(n_times);
                let mut cum_inc = 0.0;
                let mut prev_surv = 1.0;

                for t in 0..n_times {
                    let h0_t = self.baseline_hazard[t];
                    let h_t = h0_t * exp_lp;
                    cum_inc += prev_surv * h_t;
                    prev_surv *= (1.0 - h_t).max(0.0);
                    cif.push(cum_inc);
                }

                cif
            })
            .collect()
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

#[allow(clippy::too_many_arguments)]
fn compute_cause_specific_gradient_hessian(
    x: &[f64],
    n: usize,
    p: usize,
    time: &[f64],
    cause: &[i32],
    weights: Option<&[f64]>,
    beta: &[f64],
    cause_of_interest: i32,
    treat_other_as: CensoringType,
    _ties: &str,
) -> (Vec<f64>, Vec<Vec<f64>>, f64) {
    let eta: Vec<f64> = (0..n)
        .map(|i| {
            let mut e = 0.0;
            for j in 0..p {
                e += x[i * p + j] * beta[j];
            }
            e.clamp(-700.0, 700.0)
        })
        .collect();

    let exp_eta: Vec<f64> = eta.iter().map(|&e| e.exp()).collect();

    let mut sorted_indices: Vec<usize> = (0..n).collect();
    sorted_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let is_at_risk = |idx: usize| -> bool {
        match treat_other_as {
            CensoringType::Censored => true,
            CensoringType::Competing => cause[idx] == 0 || cause[idx] == cause_of_interest,
        }
    };

    let mut gradient = vec![0.0; p];
    let mut hessian = vec![vec![0.0; p]; p];
    let mut loglik = 0.0;

    let mut risk_sum = 0.0;
    let mut weighted_x = vec![0.0; p];
    let mut weighted_x_outer = vec![vec![0.0; p]; p];

    for &idx in &sorted_indices {
        let case_weight = observation_weight(weights, idx);
        if is_at_risk(idx) {
            let w = case_weight * exp_eta[idx];
            risk_sum += w;

            for j in 0..p {
                let xij = x[idx * p + j];
                weighted_x[j] += w * xij;

                for k in 0..p {
                    let xik = x[idx * p + k];
                    weighted_x_outer[j][k] += w * xij * xik;
                }
            }
        }

        if cause[idx] == cause_of_interest && risk_sum > 0.0 {
            loglik += case_weight * (eta[idx] - risk_sum.ln());

            for j in 0..p {
                let xij = x[idx * p + j];
                let x_bar = weighted_x[j] / risk_sum;
                gradient[j] += case_weight * (xij - x_bar);

                for k in 0..p {
                    let x_bar_k = weighted_x[k] / risk_sum;
                    let x_outer_bar = weighted_x_outer[j][k] / risk_sum;
                    hessian[j][k] -= case_weight * (x_outer_bar - x_bar * x_bar_k);
                }
            }
        }
    }

    (gradient, hessian, loglik)
}

fn solve_linear_system(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut aug: Vec<Vec<f64>> = a.to_vec();
    let mut rhs = b.to_vec();

    for i in 0..n {
        let mut max_row = i;
        for k in (i + 1)..n {
            if aug[k][i].abs() > aug[max_row][i].abs() {
                max_row = k;
            }
        }
        aug.swap(i, max_row);
        rhs.swap(i, max_row);

        if aug[i][i].abs() < 1e-12 {
            return None;
        }

        let (pivot_rows, lower_rows) = aug.split_at_mut(i + 1);
        let pivot_tail = &pivot_rows[i][i..n];
        for k in (i + 1)..n {
            let lower_row = &mut lower_rows[k - i - 1];
            let factor = lower_row[i] / pivot_rows[i][i];
            rhs[k] -= factor * rhs[i];
            for (aug_kj, &aug_ij) in lower_row[i..n].iter_mut().zip(pivot_tail) {
                *aug_kj -= factor * aug_ij;
            }
        }
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        x[i] = rhs[i];
        for j in (i + 1)..n {
            x[i] -= aug[i][j] * x[j];
        }
        x[i] /= aug[i][i];
    }

    Some(x)
}

fn compute_baseline_hazard(
    n: usize,
    time: &[f64],
    cause: &[i32],
    weights: Option<&[f64]>,
    exp_eta: &[f64],
    cause_of_interest: i32,
    treat_other_as: CensoringType,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut sorted_indices: Vec<usize> = (0..n).collect();
    sorted_indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

    let is_at_risk = |idx: usize| -> bool {
        match treat_other_as {
            CensoringType::Censored => true,
            CensoringType::Competing => cause[idx] == 0 || cause[idx] == cause_of_interest,
        }
    };

    let mut unique_event_times = Vec::new();
    let mut baseline_hazard = Vec::new();
    let mut cumulative_hazard = Vec::new();

    let mut cum_h0 = 0.0;
    let mut i = 0;

    while i < n {
        let idx = sorted_indices[i];
        if cause[idx] != cause_of_interest {
            i += 1;
            continue;
        }

        let current_time = time[idx];

        let mut n_events = 0.0;
        while i < n && same_time(time[sorted_indices[i]], current_time) {
            if cause[sorted_indices[i]] == cause_of_interest {
                n_events += observation_weight(weights, sorted_indices[i]);
            }
            i += 1;
        }

        let mut risk_sum = 0.0;
        for &j in &sorted_indices {
            if time[j] >= current_time && is_at_risk(j) {
                risk_sum += observation_weight(weights, j) * exp_eta[j];
            }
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

    cause_specific_cox_fit(&x, n_obs, n_vars, &time, &cause, config, weights.as_deref())
}

#[allow(clippy::too_many_arguments)]
fn cause_specific_cox_fit(
    x: &[f64],
    n_obs: usize,
    n_vars: usize,
    time: &[f64],
    cause: &[i32],
    config: &CauseSpecificCoxConfig,
    weights: Option<&[f64]>,
) -> PyResult<CauseSpecificCoxResult> {
    debug_assert_eq!(x.len(), n_obs * n_vars);
    debug_assert_eq!(time.len(), n_obs);
    debug_assert_eq!(cause.len(), n_obs);
    debug_assert!(weights.is_none_or(|values| values.len() == n_obs));

    let n_events = cause
        .iter()
        .filter(|&&c| c == config.cause_of_interest)
        .count();
    let n_competing = cause
        .iter()
        .filter(|&&c| c > 0 && c != config.cause_of_interest)
        .count();
    let n_censored = cause.iter().filter(|&&c| c == 0).count();

    let mut beta = vec![0.0; n_vars];
    let mut converged = false;
    let mut n_iter = 0;
    let mut loglik = 0.0;

    for iter in 0..config.max_iter {
        n_iter = iter + 1;

        let (gradient, hessian, ll) = compute_cause_specific_gradient_hessian(
            x,
            n_obs,
            n_vars,
            time,
            cause,
            weights,
            &beta,
            config.cause_of_interest,
            config.treat_other_causes_as,
            &config.ties,
        );
        loglik = ll;

        let neg_hessian: Vec<Vec<f64>> = hessian.to_vec();

        let delta = match solve_linear_system(&neg_hessian, &gradient) {
            Some(d) => d,
            None => break,
        };

        let max_change: f64 = delta.iter().map(|d| d.abs()).fold(0.0, f64::max);

        for j in 0..n_vars {
            beta[j] += delta[j];
        }

        if max_change < config.tol {
            converged = true;
            break;
        }
    }

    let (_, final_hessian, _) = compute_cause_specific_gradient_hessian(
        x,
        n_obs,
        n_vars,
        time,
        cause,
        weights,
        &beta,
        config.cause_of_interest,
        config.treat_other_causes_as,
        &config.ties,
    );

    let neg_hessian: Vec<Vec<f64>> = final_hessian.to_vec();

    let var_cov = invert_matrix(&neg_hessian).unwrap_or_else(|| vec![vec![0.0; n_vars]; n_vars]);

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

    let exp_eta: Vec<f64> = (0..n_obs)
        .map(|i| {
            let mut e = 0.0;
            for j in 0..n_vars {
                e += x[i * n_vars + j] * beta[j];
            }
            e.clamp(-700.0, 700.0).exp()
        })
        .collect();

    let (baseline_times, baseline_hazard, cum_baseline_hazard) = compute_baseline_hazard(
        n_obs,
        time,
        cause,
        weights,
        &exp_eta,
        config.cause_of_interest,
        config.treat_other_causes_as,
    );

    Ok(CauseSpecificCoxResult {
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
    })
}

#[pyfunction]
#[pyo3(signature = (x, n_obs, n_vars, time, cause, max_cause, weights=None, max_iter=100, tol=1e-9))]
#[allow(clippy::too_many_arguments)]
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

    let mut results = Vec::with_capacity(max_cause as usize);
    let weights = weights.as_deref();

    for c in 1..=max_cause {
        let config =
            CauseSpecificCoxConfig::new(c, CensoringType::Censored, max_iter, tol, "breslow")?;

        let result = cause_specific_cox_fit(&x, n_obs, n_vars, &time, &cause, &config, weights)?;

        results.push(result);
    }

    Ok(results)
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
    fn test_config() {
        let config =
            CauseSpecificCoxConfig::new(1, CensoringType::Censored, 100, 1e-9, "breslow").unwrap();
        assert_eq!(config.cause_of_interest, 1);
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
    fn test_solve_linear_system_pivots_without_singular_matrix() {
        let solution = solve_linear_system(&[vec![0.0, 2.0], vec![1.0, 1.0]], &[4.0, 3.0]).unwrap();

        assert!((solution[0] - 1.0).abs() < 1e-12);
        assert!((solution[1] - 2.0).abs() < 1e-12);
        assert!(solve_linear_system(&[vec![0.0, 0.0], vec![0.0, 1.0]], &[1.0, 2.0]).is_none());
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
