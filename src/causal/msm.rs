use pyo3::prelude::*;
use rayon::prelude::*;

use crate::constants::exp_ci_bounds_95;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct MSMResult {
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
    pub weights: Vec<f64>,
    #[pyo3(get)]
    pub effective_n: f64,
    #[pyo3(get)]
    pub log_likelihood: f64,
}

fn fit_propensity_model(treatment: &[i32], x: &[f64], n: usize, p: usize) -> Vec<f64> {
    let mut beta = vec![0.0; p];
    let mut gradient = vec![0.0; p];
    let mut hessian_diag = vec![0.0; p];

    for _ in 0..100 {
        gradient.fill(0.0);
        hessian_diag.fill(0.0);

        for i in 0..n {
            let row = &x[i * p..(i + 1) * p];
            let mut eta = 0.0;
            for j in 0..p {
                eta += row[j] * beta[j];
            }
            let prob = 1.0 / (1.0 + (-eta.clamp(-700.0, 700.0)).exp());
            let residual = treatment[i] as f64 - prob;
            let w_p = prob * (1.0 - prob);

            for j in 0..p {
                let xij = row[j];
                gradient[j] += xij * residual;
                hessian_diag[j] += xij * xij * w_p;
            }
        }

        let mut max_change = 0.0_f64;
        for j in 0..p {
            if hessian_diag[j].abs() > crate::constants::DIVISION_FLOOR {
                let step = gradient[j] / hessian_diag[j];
                beta[j] += step;
                max_change = max_change.max(step.abs());
            }
        }

        if max_change < 1e-10 {
            break;
        }
    }

    beta
}

fn compute_propensity_scores(x: &[f64], beta: &[f64], n: usize, p: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let row = &x[i * p..(i + 1) * p];
            let mut eta = 0.0;
            for j in 0..p {
                eta += row[j] * beta[j];
            }
            1.0 / (1.0 + (-eta.clamp(-700.0, 700.0)).exp())
        })
        .collect()
}

fn compute_iptw_weights(
    treatment: &[i32],
    propensity: &[f64],
    stabilized: bool,
    trim: f64,
) -> Vec<f64> {
    let n = treatment.len();
    let prop_treated = if stabilized {
        treatment.iter().map(|&t| t as f64).sum::<f64>() / n as f64
    } else {
        0.0
    };

    (0..n)
        .map(|i| {
            let ps = propensity[i].clamp(trim, 1.0 - trim);
            if treatment[i] == 1 {
                let w = 1.0 / ps;
                if stabilized { w * prop_treated } else { w }
            } else {
                let w = 1.0 / (1.0 - ps);
                if stabilized {
                    w * (1.0 - prop_treated)
                } else {
                    w
                }
            }
        })
        .collect()
}

fn weighted_cox_fit(
    time: &[f64],
    status: &[i32],
    x: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
) -> (Vec<f64>, Vec<f64>, f64) {
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let mut last_event = 0usize;
    let mut any_event = false;
    for (pos, &idx) in indices.iter().enumerate() {
        if status[idx] == 1 {
            last_event = pos;
            any_event = true;
        }
    }
    let n_active = if any_event { last_event + 1 } else { 0 };

    let mut x_sorted = Vec::with_capacity(n_active * p);
    let mut status_sorted = Vec::with_capacity(n_active);
    let mut weights_sorted = Vec::with_capacity(n_active);
    for &idx in &indices[..n_active] {
        x_sorted.extend_from_slice(&x[idx * p..(idx + 1) * p]);
        status_sorted.push(status[idx]);
        weights_sorted.push(weights[idx]);
    }

    let mut beta = vec![0.0; p];
    let mut loglik = f64::NEG_INFINITY;
    let mut gradient = vec![0.0; p];
    let mut hessian_diag = vec![0.0; p];
    let mut weighted_x = vec![0.0; p];
    let mut weighted_x_sq = vec![0.0; p];

    for _ in 0..100 {
        gradient.fill(0.0);
        hessian_diag.fill(0.0);
        weighted_x.fill(0.0);
        weighted_x_sq.fill(0.0);

        let mut risk_sum = 0.0;
        let mut ll = 0.0;

        for pos in 0..n_active {
            let row = &x_sorted[pos * p..(pos + 1) * p];
            let mut e = 0.0;
            for j in 0..p {
                e += row[j] * beta[j];
            }
            let eta_i = e.clamp(-700.0, 700.0);
            let w_i = weights_sorted[pos];
            let w = w_i * eta_i.exp();
            risk_sum += w;

            for j in 0..p {
                let xj = row[j];
                let wx = w * xj;
                weighted_x[j] += wx;
                weighted_x_sq[j] += wx * xj;
            }

            if status_sorted[pos] == 1 && risk_sum > 0.0 {
                ll += w_i * (eta_i - risk_sum.ln());
                let inv_risk = 1.0 / risk_sum;

                for j in 0..p {
                    let x_bar = weighted_x[j] * inv_risk;
                    let x_sq_bar = weighted_x_sq[j] * inv_risk;

                    gradient[j] += w_i * (row[j] - x_bar);
                    hessian_diag[j] += w_i * (x_sq_bar - x_bar * x_bar);
                }
            }
        }

        loglik = ll;

        let mut max_change: f64 = 0.0;
        for j in 0..p {
            if hessian_diag[j].abs() > crate::constants::DIVISION_FLOOR {
                let update = gradient[j] / hessian_diag[j];
                beta[j] += update;
                max_change = max_change.max(update.abs());
            }
        }

        if max_change < 1e-6 {
            break;
        }
    }

    // Compute final Fisher information using already-sorted contiguous buffers.
    weighted_x.fill(0.0);
    weighted_x_sq.fill(0.0);
    let mut info = vec![0.0; p];
    let mut risk_sum = 0.0;

    for pos in 0..n_active {
        let row = &x_sorted[pos * p..(pos + 1) * p];
        let mut e = 0.0;
        for j in 0..p {
            e += row[j] * beta[j];
        }
        let w_i = weights_sorted[pos];
        let w = w_i * e.clamp(-700.0, 700.0).exp();
        risk_sum += w;

        for j in 0..p {
            let xj = row[j];
            let wx = w * xj;
            weighted_x[j] += wx;
            weighted_x_sq[j] += wx * xj;
        }

        if status_sorted[pos] == 1 && risk_sum > 0.0 {
            let inv_risk = 1.0 / risk_sum;
            for j in 0..p {
                let x_bar = weighted_x[j] * inv_risk;
                let x_sq_bar = weighted_x_sq[j] * inv_risk;
                info[j] += w_i * (x_sq_bar - x_bar * x_bar);
            }
        }
    }

    let std_errors: Vec<f64> = info
        .iter()
        .map(|&inf| {
            if inf > crate::constants::DIVISION_FLOOR {
                (1.0 / inf).sqrt()
            } else {
                f64::INFINITY
            }
        })
        .collect();

    (beta, std_errors, loglik)
}

#[pyfunction]
#[pyo3(signature = (time, status, treatment, x_outcome, x_propensity, n_obs, n_outcome_vars, n_propensity_vars, stabilized=true, trim=None))]
pub fn marginal_structural_model(
    time: Vec<f64>,
    status: Vec<i32>,
    treatment: Vec<i32>,
    x_outcome: Vec<f64>,
    x_propensity: Vec<f64>,
    n_obs: usize,
    n_outcome_vars: usize,
    n_propensity_vars: usize,
    stabilized: bool,
    trim: Option<f64>,
) -> PyResult<MSMResult> {
    if time.len() != n_obs || status.len() != n_obs || treatment.len() != n_obs {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Input arrays must have length n_obs",
        ));
    }

    Ok(crate::causal::detach_gil(move || {
        let trim_val = trim.unwrap_or(0.01);

        let ps_beta = fit_propensity_model(&treatment, &x_propensity, n_obs, n_propensity_vars);
        let propensity =
            compute_propensity_scores(&x_propensity, &ps_beta, n_obs, n_propensity_vars);

        let weights = compute_iptw_weights(&treatment, &propensity, stabilized, trim_val);

        let sum_w: f64 = weights.iter().sum();
        let sum_w2: f64 = weights.iter().map(|&w| w * w).sum();
        let effective_n = (sum_w * sum_w) / sum_w2;

        let p = n_outcome_vars + 1;
        let mut x_full = Vec::with_capacity(n_obs * p);
        for i in 0..n_obs {
            x_full.push(treatment[i] as f64);
            x_full.extend_from_slice(&x_outcome[i * n_outcome_vars..(i + 1) * n_outcome_vars]);
        }

        let (coefficients, std_errors, log_likelihood) =
            weighted_cox_fit(&time, &status, &x_full, &weights, n_obs, p);

        let hazard_ratios: Vec<f64> = coefficients.iter().map(|&b| b.exp()).collect();

        let (hr_ci_lower, hr_ci_upper) = exp_ci_bounds_95(&coefficients, &std_errors);

        MSMResult {
            coefficients,
            std_errors,
            hazard_ratios,
            hr_ci_lower,
            hr_ci_upper,
            weights,
            effective_n,
            log_likelihood,
        }
    }))
}

#[pyfunction]
#[pyo3(signature = (treatment_history, x_time_varying, n_obs, n_times, n_vars, stabilized=true, trim=None))]
pub fn compute_longitudinal_iptw(
    treatment_history: Vec<i32>,
    x_time_varying: Vec<f64>,
    n_obs: usize,
    n_times: usize,
    n_vars: usize,
    stabilized: bool,
    trim: Option<f64>,
) -> PyResult<Vec<f64>> {
    if treatment_history.len() != n_obs * n_times {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "treatment_history length mismatch",
        ));
    }
    if x_time_varying.len() != n_obs * n_times * n_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x_time_varying dimensions mismatch",
        ));
    }

    Ok(crate::causal::detach_gil(move || {
        let trim_val = trim.unwrap_or(0.01);

        let step_time =
            |acc_w: &mut [f64], treatment_t: &mut Vec<i32>, x_t: &mut Vec<f64>, t: usize| {
                treatment_t.clear();
                x_t.clear();
                for i in 0..n_obs {
                    treatment_t.push(treatment_history[i * n_times + t]);
                    let base = i * n_times * n_vars + t * n_vars;
                    x_t.extend_from_slice(&x_time_varying[base..base + n_vars]);
                }

                let ps_beta = fit_propensity_model(treatment_t, x_t, n_obs, n_vars);
                for i in 0..n_obs {
                    let row = &x_t[i * n_vars..(i + 1) * n_vars];
                    let mut eta = 0.0;
                    for j in 0..n_vars {
                        eta += row[j] * ps_beta[j];
                    }
                    let ps = (1.0 / (1.0 + (-eta.clamp(-700.0, 700.0)).exp()))
                        .clamp(trim_val, 1.0 - trim_val);
                    let weight = if treatment_t[i] == 1 {
                        1.0 / ps
                    } else {
                        1.0 / (1.0 - ps)
                    };
                    acc_w[i] *= weight;
                }
            };

        let mut cumulative_weights = if n_times >= 4 && n_obs * n_times * n_vars.max(1) >= 2048 {
            (0..n_times)
                .into_par_iter()
                .fold(
                    || {
                        (
                            vec![1.0; n_obs],
                            Vec::with_capacity(n_obs),
                            Vec::with_capacity(n_obs * n_vars),
                        )
                    },
                    |(mut acc_w, mut treatment_t, mut x_t), t| {
                        step_time(&mut acc_w, &mut treatment_t, &mut x_t, t);
                        (acc_w, treatment_t, x_t)
                    },
                )
                .map(|(acc_w, _, _)| acc_w)
                .reduce(
                    || vec![1.0; n_obs],
                    |mut a, b| {
                        for i in 0..n_obs {
                            a[i] *= b[i];
                        }
                        a
                    },
                )
        } else {
            let mut acc_w = vec![1.0; n_obs];
            let mut treatment_t = Vec::with_capacity(n_obs);
            let mut x_t = Vec::with_capacity(n_obs * n_vars);
            for t in 0..n_times {
                step_time(&mut acc_w, &mut treatment_t, &mut x_t, t);
            }
            acc_w
        };

        if stabilized && n_obs > 0 {
            let mean_weight = cumulative_weights.iter().sum::<f64>() / n_obs as f64;
            let inv_mean = 1.0 / mean_weight;
            for w in &mut cumulative_weights {
                *w *= inv_mean;
            }
        }

        cumulative_weights
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_propensity_model() {
        let treatment = vec![1, 0, 1, 0, 1, 0];
        let x = vec![0.5, 0.3, 0.7, 0.2, 0.8, 0.4];
        let beta = fit_propensity_model(&treatment, &x, 6, 1);
        assert_eq!(beta.len(), 1);
    }

    #[test]
    fn test_iptw_weights() {
        let treatment = vec![1, 0, 1, 0];
        let propensity = vec![0.6, 0.4, 0.7, 0.3];
        let weights = compute_iptw_weights(&treatment, &propensity, true, 0.01);
        assert_eq!(weights.len(), 4);
        assert!(weights.iter().all(|&w| w > 0.0));
    }

    #[test]
    fn test_msm_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let status = vec![1, 1, 0, 1, 0, 1];
        let treatment = vec![1, 0, 1, 0, 1, 0];
        let x_outcome = vec![0.5, 0.3, 0.7, 0.2, 0.8, 0.4];
        let x_propensity = vec![1.0, 0.5, 1.0, 0.3, 1.0, 0.7, 1.0, 0.2, 1.0, 0.8, 1.0, 0.4];

        let result = marginal_structural_model(
            time,
            status,
            treatment,
            x_outcome,
            x_propensity,
            6,
            1,
            2,
            true,
            Some(0.05),
        )
        .unwrap();

        assert!(!result.coefficients.is_empty());
        assert!(!result.hazard_ratios.is_empty());
    }

    #[test]
    fn test_msm_dimension_mismatch() {
        let time = vec![1.0, 2.0, 3.0];
        let status = vec![1, 0, 1, 1];
        let treatment = vec![1, 0, 1];
        let x_outcome = vec![0.5, 0.3, 0.7];
        let x_propensity = vec![1.0, 0.5, 1.0];

        let result = marginal_structural_model(
            time,
            status,
            treatment,
            x_outcome,
            x_propensity,
            3,
            1,
            1,
            true,
            None,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_msm_output_properties() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let status = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let treatment = vec![1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
        let x_outcome: Vec<f64> = vec![0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.1, 0.9, 0.35];
        let x_propensity: Vec<f64> = x_outcome.clone();

        let result = marginal_structural_model(
            time,
            status,
            treatment,
            x_outcome,
            x_propensity,
            10,
            1,
            1,
            true,
            Some(0.05),
        )
        .unwrap();

        assert_eq!(result.coefficients.len(), 2);
        assert_eq!(result.std_errors.len(), 2);
        assert_eq!(result.hazard_ratios.len(), 2);
        assert_eq!(result.hr_ci_lower.len(), 2);
        assert_eq!(result.hr_ci_upper.len(), 2);
        assert!(result.hazard_ratios.iter().all(|&hr| hr > 0.0));
        for i in 0..2 {
            assert!(result.hr_ci_lower[i] <= result.hazard_ratios[i]);
            assert!(result.hr_ci_upper[i] >= result.hazard_ratios[i]);
        }
        assert!(result.effective_n > 0.0);
        assert_eq!(result.weights.len(), 10);
    }

    #[test]
    fn test_msm_unstabilized_weights() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let status = vec![1, 1, 0, 1, 0, 1];
        let treatment = vec![1, 0, 1, 0, 1, 0];
        let x_outcome = vec![0.5, 0.3, 0.7, 0.2, 0.8, 0.4];
        let x_propensity = vec![0.5, 0.3, 0.7, 0.2, 0.8, 0.4];

        let result = marginal_structural_model(
            time,
            status,
            treatment,
            x_outcome,
            x_propensity,
            6,
            1,
            1,
            false,
            Some(0.05),
        )
        .unwrap();

        assert!(result.weights.iter().all(|&w| w > 0.0));
    }

    #[test]
    fn test_longitudinal_iptw_basic() {
        let n_obs = 6;
        let n_times = 3;
        let n_vars = 1;

        let treatment_history = vec![0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0];
        let x_time_varying: Vec<f64> = (0..n_obs * n_times * n_vars)
            .map(|i| 0.1 * i as f64)
            .collect();

        let result = compute_longitudinal_iptw(
            treatment_history,
            x_time_varying,
            n_obs,
            n_times,
            n_vars,
            true,
            Some(0.05),
        )
        .unwrap();

        assert_eq!(result.len(), n_obs);
        assert!(result.iter().all(|&w| w > 0.0 && w.is_finite()));
    }

    #[test]
    fn test_longitudinal_iptw_dimension_mismatch() {
        let result =
            compute_longitudinal_iptw(vec![0, 1, 0], vec![0.5, 0.3, 0.7], 3, 2, 1, true, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_iptw_weights_extreme_propensity() {
        let treatment = vec![1, 0, 1, 0];
        let propensity = vec![0.99, 0.01, 0.95, 0.05];
        let weights = compute_iptw_weights(&treatment, &propensity, false, 0.01);
        assert_eq!(weights.len(), 4);
        assert!(weights.iter().all(|&w| w > 0.0 && w.is_finite()));
    }
}
