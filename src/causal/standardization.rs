use pyo3::prelude::*;
use rayon::prelude::*;

use crate::constants::normal_ci_95;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct GComputationResult {
    #[pyo3(get)]
    pub ate: f64,
    #[pyo3(get)]
    pub ate_se: f64,
    #[pyo3(get)]
    pub ate_ci_lower: f64,
    #[pyo3(get)]
    pub ate_ci_upper: f64,
    #[pyo3(get)]
    pub potential_outcome_treated: f64,
    #[pyo3(get)]
    pub potential_outcome_control: f64,
    #[pyo3(get)]
    pub survival_treated: Vec<f64>,
    #[pyo3(get)]
    pub survival_control: Vec<f64>,
    #[pyo3(get)]
    pub time_points: Vec<f64>,
    #[pyo3(get)]
    pub rmst_treated: f64,
    #[pyo3(get)]
    pub rmst_control: f64,
    #[pyo3(get)]
    pub rmst_difference: f64,
}

#[derive(Debug, Clone)]
struct OutcomeModel {
    beta: Vec<f64>,
    scale: f64,
    shape: f64,
}

fn fit_outcome_model_with_log_times(
    time: &[f64],
    log_time_clamped: &[f64],
    status: &[i32],
    x: &[f64],
    n: usize,
    p: usize,
) -> OutcomeModel {
    let mut beta = vec![0.0; p];

    let mean_time = time.iter().sum::<f64>() / n as f64;
    let scale = mean_time.max(0.01);
    let log_scale = scale.ln();

    let mut pos_count = 0usize;
    let mut sum_log = 0.0;
    for i in 0..n {
        if time[i] > 0.0 {
            sum_log += log_time_clamped[i];
            pos_count += 1;
        }
    }
    let shape = if pos_count > 1 {
        let mean_log = sum_log / pos_count as f64;
        let mut sum_sq = 0.0;
        for i in 0..n {
            if time[i] > 0.0 {
                let d = log_time_clamped[i] - mean_log;
                sum_sq += d * d;
            }
        }
        let var_log = sum_sq / pos_count as f64;
        (std::f64::consts::PI / (6.0_f64.sqrt() * var_log.sqrt().max(0.1))).max(0.1)
    } else {
        1.0
    };

    // Precompute constant shifted log times and constant diagonal Hessian.
    let log_t_shifted: Vec<f64> = log_time_clamped.iter().map(|&lt| lt - log_scale).collect();
    let shape_sq = shape * shape;
    let mut inv_hessian_diag = vec![0.0; p];
    for i in 0..n {
        let row = &x[i * p..(i + 1) * p];
        for j in 0..p {
            inv_hessian_diag[j] += row[j] * row[j] * shape_sq;
        }
    }
    for h in &mut inv_hessian_diag {
        *h = if h.abs() > crate::constants::DIVISION_FLOOR {
            1.0 / (*h + 0.01)
        } else {
            0.0
        };
    }

    let mut gradient = vec![0.0; p];

    for _ in 0..100 {
        gradient.fill(0.0);

        for i in 0..n {
            let row = &x[i * p..(i + 1) * p];
            let mut eta = 0.0;
            for j in 0..p {
                eta += row[j] * beta[j];
            }
            let z = (log_t_shifted[i] - eta) * shape;
            let emz = (-z).exp();

            let residual = if status[i] == 1 {
                shape * (1.0 - emz.exp())
            } else {
                -shape * emz
            };

            for j in 0..p {
                gradient[j] += row[j] * residual;
            }
        }

        let mut max_step = 0.0_f64;
        for j in 0..p {
            let inv_h = inv_hessian_diag[j];
            if inv_h != 0.0 {
                let step = gradient[j] * inv_h;
                beta[j] += step;
                let abs_step = step.abs();
                if abs_step > max_step || abs_step.is_nan() {
                    max_step = abs_step;
                }
            }
        }

        if max_step < 1e-12 || beta.iter().all(|b| b.is_nan()) {
            break;
        }
    }

    OutcomeModel { beta, scale, shape }
}

#[inline]
fn precompute_t_pow(model: &OutcomeModel, time_points: &[f64]) -> Vec<f64> {
    let inv_scale = 1.0 / model.scale;
    time_points
        .iter()
        .map(|&t| {
            if t <= 0.0 {
                0.0
            } else {
                (t * inv_scale).powf(model.shape)
            }
        })
        .collect()
}

fn build_x_full(treatment: &[i32], x_confounders: &[f64], n_obs: usize, n_vars: usize) -> Vec<f64> {
    let p = n_vars + 1;
    let mut x_full = Vec::with_capacity(n_obs * p);
    for i in 0..n_obs {
        x_full.push(treatment[i] as f64);
        x_full.extend_from_slice(&x_confounders[i * n_vars..(i + 1) * n_vars]);
    }
    x_full
}

#[inline]
fn eval_weibull_surv(t: f64, tp: f64, scale_fac: f64, eta: f64, model: &OutcomeModel) -> f64 {
    if t <= 0.0 {
        return 1.0;
    }
    let prod = tp * scale_fac;
    if prod.is_finite() {
        (-prod).exp()
    } else {
        let z = t / (model.scale * eta.exp());
        (-z.powf(model.shape)).exp()
    }
}

fn predict_marginal_curves(
    model: &OutcomeModel,
    x_confounders: &[f64],
    n_obs: usize,
    n_vars: usize,
    time_points: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n_times = time_points.len();
    let t_pow = precompute_t_pow(model, time_points);
    let beta0 = model.beta.first().copied().unwrap_or(0.0);
    let beta_cov = if model.beta.len() > 1 {
        &model.beta[1..]
    } else {
        &[]
    };
    let neg_shape = -model.shape;

    let accumulate_one = |acc_t: &mut [f64], acc_c: &mut [f64], i: usize| {
        let row = &x_confounders[i * n_vars..(i + 1) * n_vars];
        let mut eta_c = 0.0;
        for (x_j, &b_j) in row.iter().zip(beta_cov.iter()) {
            eta_c += x_j * b_j;
        }
        let eta_t = eta_c + beta0;
        let scale_c = (neg_shape * eta_c).exp();
        let scale_t = (neg_shape * eta_t).exp();

        for k in 0..n_times {
            let t = time_points[k];
            let tp = t_pow[k];
            acc_t[k] += eval_weibull_surv(t, tp, scale_t, eta_t, model);
            acc_c[k] += eval_weibull_surv(t, tp, scale_c, eta_c, model);
        }
    };

    let (mut survival_treated, mut survival_control) = if n_obs * n_times >= 4096 {
        (0..n_obs)
            .into_par_iter()
            .fold(
                || (vec![0.0; n_times], vec![0.0; n_times]),
                |(mut acc_t, mut acc_c), i| {
                    accumulate_one(&mut acc_t, &mut acc_c, i);
                    (acc_t, acc_c)
                },
            )
            .reduce(
                || (vec![0.0; n_times], vec![0.0; n_times]),
                |(mut a_t, mut a_c), (b_t, b_c)| {
                    for k in 0..n_times {
                        a_t[k] += b_t[k];
                        a_c[k] += b_c[k];
                    }
                    (a_t, a_c)
                },
            )
    } else {
        let mut acc_t = vec![0.0; n_times];
        let mut acc_c = vec![0.0; n_times];
        for i in 0..n_obs {
            accumulate_one(&mut acc_t, &mut acc_c, i);
        }
        (acc_t, acc_c)
    };

    let inv_n = 1.0 / n_obs as f64;
    for k in 0..n_times {
        survival_treated[k] *= inv_n;
        survival_control[k] *= inv_n;
    }

    (survival_treated, survival_control)
}

#[pyfunction]
#[pyo3(signature = (time, status, treatment, x_confounders, n_obs, n_vars, tau=None, n_bootstrap=None))]
pub fn g_computation(
    time: Vec<f64>,
    status: Vec<i32>,
    treatment: Vec<i32>,
    x_confounders: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    tau: Option<f64>,
    n_bootstrap: Option<usize>,
) -> PyResult<GComputationResult> {
    if time.len() != n_obs || status.len() != n_obs || treatment.len() != n_obs {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Input arrays must have length n_obs",
        ));
    }
    if x_confounders.len() != n_obs * n_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x_confounders dimensions mismatch",
        ));
    }

    Ok(crate::causal::detach_gil(move || {
        let p = n_vars + 1;
        let x_full = build_x_full(&treatment, &x_confounders, n_obs, n_vars);
        let log_time_orig: Vec<f64> = time
            .iter()
            .map(|&t| t.max(crate::constants::DIVISION_FLOOR).ln())
            .collect();

        let model =
            fit_outcome_model_with_log_times(&time, &log_time_orig, &status, &x_full, n_obs, p);

        let tau_val = tau.unwrap_or_else(|| time.iter().copied().fold(f64::NEG_INFINITY, f64::max));

        let time_points: Vec<f64> = {
            let mut tp: Vec<f64> = time.iter().copied().filter(|&t| t <= tau_val).collect();
            tp.sort_unstable_by(f64::total_cmp);
            tp.dedup();
            tp
        };

        let (survival_treated, survival_control) =
            predict_marginal_curves(&model, &x_confounders, n_obs, n_vars, &time_points);

        let rmst_treated = compute_rmst(&time_points, &survival_treated, tau_val);
        let rmst_control = compute_rmst(&time_points, &survival_control, tau_val);
        let rmst_difference = rmst_treated - rmst_control;

        let potential_outcome_treated = rmst_treated;
        let potential_outcome_control = rmst_control;
        let ate = rmst_difference;

        let n_boot = n_bootstrap.unwrap_or(200);
        let ate_se = bootstrap_se(
            &time,
            &log_time_orig,
            &status,
            &treatment,
            &x_confounders,
            n_obs,
            n_vars,
            tau_val,
            n_boot,
        );

        let (ate_ci_lower, ate_ci_upper) = normal_ci_95(ate, ate_se);

        GComputationResult {
            ate,
            ate_se,
            ate_ci_lower,
            ate_ci_upper,
            potential_outcome_treated,
            potential_outcome_control,
            survival_treated,
            survival_control,
            time_points,
            rmst_treated,
            rmst_control,
            rmst_difference,
        }
    }))
}

fn compute_rmst(time_points: &[f64], survival: &[f64], tau: f64) -> f64 {
    if time_points.is_empty() || survival.is_empty() {
        return 0.0;
    }

    let mut rmst = 0.0;
    let mut prev_time = 0.0;
    let mut prev_surv = 1.0;

    for (&t, &s) in time_points.iter().zip(survival.iter()) {
        if t > tau {
            rmst += prev_surv * (tau - prev_time);
            break;
        }
        rmst += prev_surv * (t - prev_time);
        prev_time = t;
        prev_surv = s;
    }

    if time_points.last().map(|&t| t <= tau).unwrap_or(false) {
        rmst += prev_surv * (tau - prev_time);
    }

    rmst
}

fn bootstrap_se(
    time: &[f64],
    log_time_orig: &[f64],
    status: &[i32],
    treatment: &[i32],
    x_confounders: &[f64],
    n_obs: usize,
    n_vars: usize,
    tau: f64,
    n_bootstrap: usize,
) -> f64 {
    let p = n_vars + 1;

    let run_boot = |b: usize| -> Option<f64> {
        let mut rng = crate::internal::rng::Rng::with_seed(b as u64 + 12345);
        let mut counts = vec![0u32; n_obs];
        let mut boot_time = Vec::with_capacity(n_obs);
        let mut boot_log_time = Vec::with_capacity(n_obs);
        let mut boot_status = Vec::with_capacity(n_obs);
        let mut x_full = Vec::with_capacity(n_obs * p);

        for _ in 0..n_obs {
            let i = rng.usize(0..n_obs);
            counts[i] += 1;
            boot_time.push(time[i]);
            boot_log_time.push(log_time_orig[i]);
            boot_status.push(status[i]);
            x_full.push(treatment[i] as f64);
            x_full.extend_from_slice(&x_confounders[i * n_vars..(i + 1) * n_vars]);
        }

        let model = fit_outcome_model_with_log_times(
            &boot_time,
            &boot_log_time,
            &boot_status,
            &x_full,
            n_obs,
            p,
        );

        let mut time_points: Vec<f64> = boot_time.iter().copied().filter(|&t| t <= tau).collect();
        time_points.sort_unstable_by(f64::total_cmp);
        time_points.dedup();

        if time_points.is_empty() {
            return Some(0.0);
        }

        let m = time_points.len();
        let t_pow = precompute_t_pow(&model, &time_points);
        let mut dt_weights = Vec::with_capacity(m);
        for k in 0..(m - 1) {
            dt_weights.push(time_points[k + 1] - time_points[k]);
        }
        dt_weights.push(tau - time_points[m - 1]);

        let beta0 = model.beta[0];
        let beta_cov = &model.beta[1..];
        let neg_shape = -model.shape;

        // Evaluate each distinct sampled subject once and weight by bootstrap multiplicity (~37% fewer exp calls).
        let mut rmst_diff_sum = 0.0;
        for (idx, &cnt) in counts.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let row = &x_confounders[idx * n_vars..(idx + 1) * n_vars];
            let mut eta_c = 0.0;
            for (x_j, &b_j) in row.iter().zip(beta_cov.iter()) {
                eta_c += x_j * b_j;
            }
            let eta_t = eta_c + beta0;
            let scale_c = (neg_shape * eta_c).exp();
            let scale_t = (neg_shape * eta_t).exp();

            let mut diff_i = 0.0;
            for k in 0..m {
                let t = time_points[k];
                if t > 0.0 {
                    let tp = t_pow[k];
                    let st = eval_weibull_surv(t, tp, scale_t, eta_t, &model);
                    let sc = eval_weibull_surv(t, tp, scale_c, eta_c, &model);
                    diff_i += dt_weights[k] * (st - sc);
                }
            }
            rmst_diff_sum += cnt as f64 * diff_i;
        }

        Some(rmst_diff_sum / n_obs as f64)
    };

    let ates: Vec<f64> = if n_bootstrap >= 8 && n_bootstrap * n_obs >= 2048 {
        (0..n_bootstrap)
            .into_par_iter()
            .filter_map(run_boot)
            .collect()
    } else {
        (0..n_bootstrap).filter_map(run_boot).collect()
    };

    if ates.len() < 2 {
        return 0.0;
    }

    let mean = ates.iter().sum::<f64>() / ates.len() as f64;
    let var = ates.iter().map(|&a| (a - mean).powi(2)).sum::<f64>() / (ates.len() - 1) as f64;
    var.sqrt()
}

#[pyfunction]
#[pyo3(signature = (time, status, treatment, x_confounders, n_obs, n_vars, time_points))]
pub fn g_computation_survival_curves(
    time: Vec<f64>,
    status: Vec<i32>,
    treatment: Vec<i32>,
    x_confounders: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    time_points: Vec<f64>,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    Ok(crate::causal::detach_gil(move || {
        let p = n_vars + 1;
        let x_full = build_x_full(&treatment, &x_confounders, n_obs, n_vars);
        let log_time_orig: Vec<f64> = time
            .iter()
            .map(|&t| t.max(crate::constants::DIVISION_FLOOR).ln())
            .collect();

        let model =
            fit_outcome_model_with_log_times(&time, &log_time_orig, &status, &x_full, n_obs, p);

        let (survival_treated, survival_control) =
            predict_marginal_curves(&model, &x_confounders, n_obs, n_vars, &time_points);

        (time_points, survival_treated, survival_control)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rmst() {
        let time_points = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let survival = vec![0.9, 0.8, 0.7, 0.6, 0.5];
        let rmst = compute_rmst(&time_points, &survival, 5.0);
        assert!(rmst > 0.0);
    }

    #[test]
    fn test_g_computation_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let status = vec![1, 1, 0, 1, 0, 1];
        let treatment = vec![1, 0, 1, 0, 1, 0];
        let x = vec![0.5, 0.3, 0.7, 0.2, 0.8, 0.4];

        let result = g_computation(time, status, treatment, x, 6, 1, Some(5.0), Some(10)).unwrap();

        assert!(!result.survival_treated.is_empty());
        assert!(!result.survival_control.is_empty());
    }

    #[test]
    fn test_g_computation_dimension_mismatch() {
        let time = vec![1.0, 2.0, 3.0];
        let status = vec![1, 1, 0, 1];
        let treatment = vec![1, 0, 1];
        let x = vec![0.5, 0.3, 0.7];
        let result = g_computation(time, status, treatment, x, 3, 1, None, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_g_computation_x_dimension_mismatch() {
        let time = vec![1.0, 2.0, 3.0];
        let status = vec![1, 1, 0];
        let treatment = vec![1, 0, 1];
        let x = vec![0.5, 0.3];
        let result = g_computation(time, status, treatment, x, 3, 1, None, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_g_computation_output_properties() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let status = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let treatment = vec![1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
        let x = vec![0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.1, 0.9, 0.35];

        let result = g_computation(time, status, treatment, x, 10, 1, Some(8.0), Some(10)).unwrap();

        assert_eq!(result.survival_treated.len(), result.survival_control.len());
        assert_eq!(result.survival_treated.len(), result.time_points.len());
        assert!(result.ate.is_finite());
        assert!(result.ate_se >= 0.0);
        assert!(result.ate_ci_lower <= result.ate);
        assert!(result.ate_ci_upper >= result.ate);
        assert!(result.rmst_treated >= 0.0);
        assert!(result.rmst_control >= 0.0);
        assert!(result.rmst_difference.is_finite());
    }

    #[test]
    fn test_g_computation_survival_curves() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let status = vec![1, 1, 0, 1, 0, 1];
        let treatment = vec![1, 0, 1, 0, 1, 0];
        let x = vec![0.5, 0.3, 0.7, 0.2, 0.8, 0.4];
        let time_points = vec![1.0, 2.0, 3.0, 4.0, 5.0];

        let (tp, surv_t, surv_c) =
            g_computation_survival_curves(time, status, treatment, x, 6, 1, time_points).unwrap();

        assert_eq!(tp.len(), 5);
        assert_eq!(surv_t.len(), 5);
        assert_eq!(surv_c.len(), 5);
    }

    #[test]
    fn test_rmst_empty() {
        let rmst = compute_rmst(&[], &[], 5.0);
        assert_eq!(rmst, 0.0);
    }

    #[test]
    fn test_rmst_constant_survival() {
        let time_points = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let survival = vec![1.0, 1.0, 1.0, 1.0, 1.0];
        let rmst = compute_rmst(&time_points, &survival, 5.0);
        assert!((rmst - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_eval_weibull_surv_and_marginal_curves_extreme_overflow() {
        let model = OutcomeModel {
            beta: vec![520.0, 1.0],
            scale: 1.0,
            shape: 4.0,
        };
        let x_conf = vec![-260.0, 260.0];
        let time_points = vec![0.0, 1e-110, 1.0, 1e113];
        let (surv_t, surv_c) = predict_marginal_curves(&model, &x_conf, 2, 1, &time_points);
        let direct = |eta: f64, t: f64| {
            if t <= 0.0 {
                1.0
            } else {
                (-(t / (model.scale * eta.exp())).powf(model.shape)).exp()
            }
        };
        for (k, &t) in time_points.iter().enumerate() {
            let exp_t = 0.5 * (direct(260.0, t) + direct(780.0, t));
            let exp_c = 0.5 * (direct(-260.0, t) + direct(260.0, t));
            assert!((surv_t[k] - exp_t).abs() < 1e-12 && (surv_c[k] - exp_c).abs() < 1e-12);
        }
    }
}
