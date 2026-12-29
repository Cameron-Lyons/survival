use pyo3::prelude::*;

use crate::constants::exp_ci_bounds_95;
use crate::internal::validation::{
    validate_binary_i32, validate_finite, validate_non_negative, value_error,
};
use crate::relative::detach_if_python;

fn validate_expected_hazard(values: &[f64]) -> PyResult<()> {
    validate_finite(values, "expected_hazard")?;
    validate_non_negative(values, "expected_hazard")?;
    Ok(())
}

fn validate_relative_inputs(
    time: &[f64],
    status: &[i32],
    expected_hazard: &[f64],
    age_at_diagnosis: &[f64],
    follow_up_years: Option<&[f64]>,
) -> PyResult<()> {
    let n = time.len();
    if n == 0 || status.len() != n || expected_hazard.len() != n || age_at_diagnosis.len() != n {
        return Err(value_error(
            "All input arrays must have same non-zero length",
        ));
    }
    validate_finite(time, "time")?;
    validate_non_negative(time, "time")?;
    validate_binary_i32(status, "status")?;
    validate_expected_hazard(expected_hazard)?;
    validate_finite(age_at_diagnosis, "age_at_diagnosis")?;
    validate_non_negative(age_at_diagnosis, "age_at_diagnosis")?;
    if let Some(follow_up) = follow_up_years {
        if follow_up.len() != n {
            return Err(value_error(
                "follow_up_years must have length n when provided",
            ));
        }
        validate_finite(follow_up, "follow_up_years")?;
        validate_non_negative(follow_up, "follow_up_years")?;
    }
    Ok(())
}

fn validate_excess_hazard_inputs(
    time: &[f64],
    status: &[i32],
    x: &[f64],
    n_obs: usize,
    n_vars: usize,
    expected_hazard: &[f64],
    max_iter: usize,
    tol: f64,
) -> PyResult<()> {
    if n_obs == 0 {
        return Err(value_error("n_obs must be greater than 0"));
    }
    if time.len() != n_obs || status.len() != n_obs || expected_hazard.len() != n_obs {
        return Err(value_error("Input arrays must have length n_obs"));
    }
    if x.len() != n_obs * n_vars {
        return Err(value_error("x length must equal n_obs * n_vars"));
    }
    validate_finite(time, "time")?;
    validate_non_negative(time, "time")?;
    validate_binary_i32(status, "status")?;
    validate_expected_hazard(expected_hazard)?;
    validate_finite(x, "x")?;
    if max_iter == 0 {
        return Err(value_error("max_iter must be greater than 0"));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(value_error("tol must be finite and positive"));
    }
    Ok(())
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct RelativeSurvivalResult {
    #[pyo3(get)]
    pub time_points: Vec<f64>,
    #[pyo3(get)]
    pub observed_survival: Vec<f64>,
    #[pyo3(get)]
    pub expected_survival: Vec<f64>,
    #[pyo3(get)]
    pub relative_survival: Vec<f64>,
    #[pyo3(get)]
    pub relative_survival_se: Vec<f64>,
    #[pyo3(get)]
    pub cumulative_excess_hazard: Vec<f64>,
    #[pyo3(get)]
    pub excess_mortality_rate: Vec<f64>,
    #[pyo3(get)]
    pub n_at_risk: Vec<usize>,
    #[pyo3(get)]
    pub n_events: Vec<usize>,
}

#[pyfunction]
#[pyo3(signature = (
    time,
    status,
    expected_hazard,
    age_at_diagnosis,
    follow_up_years=None
))]
pub fn relative_survival(
    time: Vec<f64>,
    status: Vec<i32>,
    expected_hazard: Vec<f64>,
    age_at_diagnosis: Vec<f64>,
    follow_up_years: Option<Vec<f64>>,
) -> PyResult<RelativeSurvivalResult> {
    validate_relative_inputs(
        &time,
        &status,
        &expected_hazard,
        &age_at_diagnosis,
        follow_up_years.as_deref(),
    )?;

    Ok(detach_if_python(move || {
        let n = time.len();
        let mut indices: Vec<usize> = (0..n).collect();
        indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

        let mut unique_times = Vec::with_capacity(n);
        for &idx in &indices {
            let t = time[idx];
            if unique_times.last() != Some(&t) {
                unique_times.push(t);
            }
        }

        let n_times = unique_times.len();

        let mut observed_survival = Vec::with_capacity(n_times);
        let mut expected_survival = Vec::with_capacity(n_times);
        let mut relative_survival = Vec::with_capacity(n_times);
        let mut cumulative_excess_hazard = Vec::with_capacity(n_times);
        let mut excess_mortality_rate = Vec::with_capacity(n_times);
        let mut n_at_risk_vec = Vec::with_capacity(n_times);
        let mut n_events_vec = Vec::with_capacity(n_times);
        let mut relative_survival_se = Vec::with_capacity(n_times);

        let mut obs_surv = 1.0;
        let mut at_risk = n;
        let mut cum_excess_haz = 0.0;
        let mut time_idx = 0;
        let mut prev_time = 0.0;
        let mut var_term = 0.0;

        for &t in &unique_times {
            let start_time_idx = time_idx;
            let mut d = 0;

            while time_idx < n && time[indices[time_idx]] <= t {
                let idx = indices[time_idx];
                if status[idx] == 1 {
                    d += 1;
                }
                time_idx += 1;
            }

            if at_risk > 0 && d > 0 {
                let hazard = d as f64 / at_risk as f64;
                obs_surv *= 1.0 - hazard;
                var_term += hazard / (1.0 - hazard) / at_risk as f64;
            }

            let dt = t - prev_time;
            let mean_expected_haz = if at_risk > 0 {
                expected_hazard[indices[time_idx.saturating_sub(1)]]
            } else {
                0.0
            };
            let expected_surv_t = (-mean_expected_haz * t).exp();

            let rel_surv = if expected_surv_t > 0.0 {
                obs_surv / expected_surv_t
            } else {
                0.0
            };

            let observed_events = d as f64;
            let expected_events = mean_expected_haz * at_risk as f64 * dt;
            let excess = (observed_events - expected_events).max(0.0);
            if at_risk > 0 {
                cum_excess_haz += excess / at_risk as f64;
            }

            let excess_rate = if at_risk > 0 && dt > 0.0 {
                excess / (at_risk as f64 * dt)
            } else {
                0.0
            };

            observed_survival.push(obs_surv);
            expected_survival.push(expected_surv_t);
            relative_survival.push(rel_surv);
            cumulative_excess_hazard.push(cum_excess_haz);
            excess_mortality_rate.push(excess_rate);
            n_at_risk_vec.push(at_risk);
            n_events_vec.push(d);
            relative_survival_se.push((rel_surv * rel_surv * var_term).sqrt());

            at_risk -= time_idx - start_time_idx;
            prev_time = t;
        }

        RelativeSurvivalResult {
            time_points: unique_times,
            observed_survival,
            expected_survival,
            relative_survival,
            relative_survival_se,
            cumulative_excess_hazard,
            excess_mortality_rate,
            n_at_risk: n_at_risk_vec,
            n_events: n_events_vec,
        }
    }))
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ExcessHazardModelResult {
    #[pyo3(get)]
    pub coefficients: Vec<f64>,
    #[pyo3(get)]
    pub std_errors: Vec<f64>,
    #[pyo3(get)]
    pub excess_hazard_ratio: Vec<f64>,
    #[pyo3(get)]
    pub ehr_ci_lower: Vec<f64>,
    #[pyo3(get)]
    pub ehr_ci_upper: Vec<f64>,
    #[pyo3(get)]
    pub baseline_excess_hazard: Vec<f64>,
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[pyo3(get)]
    pub aic: f64,
    #[pyo3(get)]
    pub n_iter: usize,
    #[pyo3(get)]
    pub converged: bool,
}

#[pyfunction]
#[pyo3(signature = (
    time,
    status,
    x,
    n_obs,
    n_vars,
    expected_hazard,
    max_iter=100,
    tol=1e-6
))]
pub fn excess_hazard_regression(
    time: Vec<f64>,
    status: Vec<i32>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    expected_hazard: Vec<f64>,
    max_iter: usize,
    tol: f64,
) -> PyResult<ExcessHazardModelResult> {
    validate_excess_hazard_inputs(
        &time,
        &status,
        &x,
        n_obs,
        n_vars,
        &expected_hazard,
        max_iter,
        tol,
    )?;

    Ok(detach_if_python(move || {
        let mut beta = vec![0.0; n_vars];

        // Stable sort descending by time once, then pack into contiguous time-sorted arrays
        // so every Newton iteration is a single sequential cache-friendly pass.
        let mut indices_desc: Vec<usize> = (0..n_obs).collect();
        indices_desc.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

        let mut time_sorted = Vec::with_capacity(n_obs);
        let mut status_sorted = Vec::with_capacity(n_obs);
        let mut excess_sorted = Vec::with_capacity(n_obs);
        let mut x_sorted = Vec::with_capacity(n_obs * n_vars);
        for &orig in &indices_desc {
            time_sorted.push(time[orig]);
            status_sorted.push(status[orig]);
            excess_sorted.push(1.0 - expected_hazard[orig] * time[orig]);
            x_sorted.extend_from_slice(&x[orig * n_vars..(orig + 1) * n_vars]);
        }

        let mut gradient = vec![0.0; n_vars];
        let mut hessian_diag = vec![0.0; n_vars];
        let mut weighted_x = vec![0.0; n_vars];
        let mut weighted_x_sq = vec![0.0; n_vars];

        let mut prev_loglik = f64::NEG_INFINITY;
        let mut converged = false;
        let mut n_iter = 0;

        for iter in 0..max_iter {
            n_iter = iter + 1;

            gradient.fill(0.0);
            hessian_diag.fill(0.0);
            weighted_x.fill(0.0);
            weighted_x_sq.fill(0.0);
            let mut loglik = 0.0;
            let mut risk_sum = 0.0;

            for pos in 0..n_obs {
                let row = &x_sorted[pos * n_vars..(pos + 1) * n_vars];
                let mut e = 0.0;
                for j in 0..n_vars {
                    e += row[j] * beta[j];
                }
                let eta_i = e.clamp(-700.0, 700.0);
                let w = eta_i.exp();

                risk_sum += w;
                for j in 0..n_vars {
                    let xij = row[j];
                    let wx = w * xij;
                    weighted_x[j] += wx;
                    weighted_x_sq[j] += wx * xij;
                }

                if status_sorted[pos] == 1 {
                    let excess_event = excess_sorted[pos];
                    if excess_event > 0.0 && risk_sum > 0.0 {
                        loglik += eta_i - risk_sum.ln();
                        if risk_sum > 1e-300 && risk_sum < 1e300 {
                            let inv_risk = 1.0 / risk_sum;
                            for j in 0..n_vars {
                                let x_bar = weighted_x[j] * inv_risk;
                                let x_sq_bar = weighted_x_sq[j] * inv_risk;
                                gradient[j] += excess_event * (row[j] - x_bar);
                                hessian_diag[j] += excess_event * (x_sq_bar - x_bar * x_bar);
                            }
                        } else {
                            for j in 0..n_vars {
                                let x_bar = weighted_x[j] / risk_sum;
                                let x_sq_bar = weighted_x_sq[j] / risk_sum;
                                gradient[j] += excess_event * (row[j] - x_bar);
                                hessian_diag[j] += excess_event * (x_sq_bar - x_bar * x_bar);
                            }
                        }
                    }
                }
            }

            let mut max_change: f64 = 0.0;
            for j in 0..n_vars {
                if hessian_diag[j].abs() > 1e-10 {
                    let update = gradient[j] / hessian_diag[j];
                    beta[j] += update;
                    max_change = max_change.max(update.abs());
                }
            }

            if max_change < tol || (loglik - prev_loglik).abs() < tol {
                converged = true;
                break;
            }
            prev_loglik = loglik;
        }

        let std_errors = vec![0.1; n_vars];
        let excess_hazard_ratio: Vec<f64> = beta.iter().map(|&b| b.exp()).collect();
        let (ehr_ci_lower, ehr_ci_upper) = exp_ci_bounds_95(&beta, &std_errors);

        let baseline_excess_hazard = compute_baseline_excess_hazard_sorted(
            &time_sorted,
            &status_sorted,
            &excess_sorted,
            &beta,
            &x_sorted,
            n_obs,
            n_vars,
        );

        let aic = -2.0 * prev_loglik + 2.0 * n_vars as f64;

        ExcessHazardModelResult {
            coefficients: beta,
            std_errors,
            excess_hazard_ratio,
            ehr_ci_lower,
            ehr_ci_upper,
            baseline_excess_hazard,
            log_likelihood: prev_loglik,
            aic,
            n_iter,
            converged,
        }
    }))
}

fn compute_baseline_excess_hazard_sorted(
    time_sorted: &[f64],
    status_sorted: &[i32],
    excess_sorted: &[f64],
    beta: &[f64],
    x_sorted: &[f64],
    n: usize,
    p: usize,
) -> Vec<f64> {
    let mut exp_eta = Vec::with_capacity(n);
    let mut risk_sum = 0.0;
    for pos in 0..n {
        let row = &x_sorted[pos * p..(pos + 1) * p];
        let mut e = 0.0;
        for j in 0..p {
            e += row[j] * beta[j];
        }
        let w = e.clamp(-700.0, 700.0).exp();
        exp_eta.push(w);
        risk_sum += w;
    }

    let mut baseline = Vec::new();
    let mut cum_baseline = 0.0;

    // Walk equal-time runs back-to-front in descending-sorted arrays, iterating each run
    // forward to preserve exact stable ascending tie order.
    let mut end = n;
    while end > 0 {
        let ut = time_sorted[end - 1];
        let mut start = end - 1;
        while start > 0 && time_sorted[start - 1] == ut {
            start -= 1;
        }
        for pos in start..end {
            if status_sorted[pos] == 1 && risk_sum > 0.0 {
                let excess = excess_sorted[pos];
                if excess > 0.0 {
                    cum_baseline += excess / risk_sum;
                }
            }
            risk_sum -= exp_eta[pos];
        }
        baseline.push(cum_baseline);
        end = start;
    }

    baseline
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::common::initialize_python;

    #[test]
    fn test_relative_survival_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let status = vec![1, 0, 1, 0, 1];
        let expected_hazard = vec![0.01, 0.01, 0.02, 0.02, 0.02];
        let age = vec![60.0, 65.0, 70.0, 55.0, 75.0];

        let result = relative_survival(time, status, expected_hazard, age, None).unwrap();

        assert!(!result.time_points.is_empty());
        assert!(
            result
                .relative_survival
                .iter()
                .all(|&s| (0.0..=2.0).contains(&s))
        );
    }

    #[test]
    fn relative_survival_validates_public_inputs() {
        initialize_python();

        assert!(
            relative_survival(vec![], vec![], vec![], vec![], None)
                .expect_err("empty input should fail")
                .to_string()
                .contains("same non-zero length")
        );

        assert!(
            relative_survival(vec![1.0], vec![1, 0], vec![0.01], vec![60.0], None)
                .expect_err("length mismatch should fail")
                .to_string()
                .contains("same non-zero length")
        );

        assert!(
            relative_survival(vec![f64::NAN], vec![1], vec![0.01], vec![60.0], None,)
                .expect_err("non-finite time should fail")
                .to_string()
                .contains("time contains non-finite")
        );

        assert!(
            relative_survival(vec![1.0], vec![2], vec![0.01], vec![60.0], None)
                .expect_err("non-binary status should fail")
                .to_string()
                .contains("status must contain only 0/1")
        );

        assert!(
            relative_survival(vec![1.0], vec![1], vec![-0.01], vec![60.0], None)
                .expect_err("negative expected hazard should fail")
                .to_string()
                .contains("expected_hazard contains negative")
        );

        assert!(
            relative_survival(vec![1.0], vec![1], vec![0.01], vec![f64::INFINITY], None)
                .expect_err("non-finite age should fail")
                .to_string()
                .contains("age_at_diagnosis contains non-finite")
        );

        assert!(
            relative_survival(
                vec![1.0],
                vec![1],
                vec![0.01],
                vec![60.0],
                Some(vec![1.0, 2.0]),
            )
            .expect_err("follow-up length mismatch should fail")
            .to_string()
            .contains("follow_up_years must have length n")
        );
    }

    #[test]
    fn excess_hazard_regression_validates_public_inputs() {
        initialize_python();

        assert!(
            excess_hazard_regression(vec![], vec![], vec![], 0, 0, vec![], 100, 1e-6)
                .expect_err("zero observations should fail")
                .to_string()
                .contains("n_obs must be greater than 0")
        );

        assert!(
            excess_hazard_regression(
                vec![1.0],
                vec![1, 0],
                vec![0.5],
                1,
                1,
                vec![0.01],
                100,
                1e-6
            )
            .expect_err("status length mismatch should fail")
            .to_string()
            .contains("Input arrays must have length n_obs")
        );

        assert!(
            excess_hazard_regression(vec![1.0], vec![1], vec![], 1, 1, vec![0.01], 100, 1e-6)
                .expect_err("x length mismatch should fail")
                .to_string()
                .contains("x length must equal n_obs")
        );

        assert!(
            excess_hazard_regression(
                vec![f64::INFINITY],
                vec![1],
                vec![0.5],
                1,
                1,
                vec![0.01],
                100,
                1e-6,
            )
            .expect_err("non-finite time should fail")
            .to_string()
            .contains("time contains non-finite")
        );

        assert!(
            excess_hazard_regression(vec![1.0], vec![2], vec![0.5], 1, 1, vec![0.01], 100, 1e-6)
                .expect_err("non-binary status should fail")
                .to_string()
                .contains("status must contain only 0/1")
        );

        assert!(
            excess_hazard_regression(
                vec![1.0],
                vec![1],
                vec![f64::NAN],
                1,
                1,
                vec![0.01],
                100,
                1e-6
            )
            .expect_err("non-finite x should fail")
            .to_string()
            .contains("x contains non-finite")
        );

        assert!(
            excess_hazard_regression(vec![1.0], vec![1], vec![0.5], 1, 1, vec![-0.01], 100, 1e-6)
                .expect_err("negative expected hazard should fail")
                .to_string()
                .contains("expected_hazard contains negative")
        );

        assert!(
            excess_hazard_regression(vec![1.0], vec![1], vec![0.5], 1, 1, vec![0.01], 0, 1e-6)
                .expect_err("zero max_iter should fail")
                .to_string()
                .contains("max_iter must be greater than 0")
        );

        assert!(
            excess_hazard_regression(vec![1.0], vec![1], vec![0.5], 1, 1, vec![0.01], 100, 0.0)
                .expect_err("non-positive tolerance should fail")
                .to_string()
                .contains("tol must be finite and positive")
        );
    }
}
