use pyo3::prelude::*;

use crate::constants::{exp_ci_bounds_95, exp_clamped};
use crate::recurrent::detach_if_python;
use crate::recurrent::validation::{
    compact_subject_ids, validate_counting_process_design, validate_event_time_design,
    validate_solver_controls,
};

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum MarginalMethod {
    WeiLinWeissfeld,
    AndersenGill,
}

#[cfg(feature = "python")]
#[pymethods]
impl MarginalMethod {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "wlw" | "wei_lin_weissfeld" | "weissfeld" => Ok(MarginalMethod::WeiLinWeissfeld),
            "ag" | "andersen_gill" => Ok(MarginalMethod::AndersenGill),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown marginal method",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct MarginalModelResult {
    #[pyo3(get)]
    pub coefficients: Vec<f64>,
    #[pyo3(get)]
    pub robust_se: Vec<f64>,
    #[pyo3(get)]
    pub naive_se: Vec<f64>,
    #[pyo3(get)]
    pub hazard_ratios: Vec<f64>,
    #[pyo3(get)]
    pub hr_ci_lower: Vec<f64>,
    #[pyo3(get)]
    pub hr_ci_upper: Vec<f64>,
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[pyo3(get)]
    pub score_test: f64,
    #[pyo3(get)]
    pub wald_test: f64,
    #[pyo3(get)]
    pub n_events: usize,
    #[pyo3(get)]
    pub n_subjects: usize,
    #[pyo3(get)]
    pub mean_events_per_subject: f64,
}

#[pyfunction]
#[pyo3(signature = (
    subject_id,
    start_time,
    stop_time,
    event_status,
    x,
    n_obs,
    n_vars,
    method,
    max_iter=100,
    tol=1e-6
))]
pub fn marginal_recurrent_model(
    subject_id: Vec<usize>,
    start_time: Vec<f64>,
    stop_time: Vec<f64>,
    event_status: Vec<i32>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    method: &MarginalMethod,
    max_iter: usize,
    tol: f64,
) -> PyResult<MarginalModelResult> {
    validate_counting_process_design(
        &subject_id,
        &start_time,
        &stop_time,
        &event_status,
        &x,
        n_obs,
        n_vars,
    )?;
    validate_solver_controls(max_iter, tol)?;

    let method = *method;
    detach_if_python(move || {
        marginal_recurrent_model_impl(
            &subject_id,
            Some(&start_time),
            &stop_time,
            &event_status,
            &x,
            n_obs,
            n_vars,
            &method,
            max_iter,
            tol,
        )
    })
}

fn marginal_recurrent_model_impl(
    subject_id: &[usize],
    start_time: Option<&[f64]>,
    stop_time: &[f64],
    event_status: &[i32],
    x: &[f64],
    n_obs: usize,
    n_vars: usize,
    method: &MarginalMethod,
    max_iter: usize,
    tol: f64,
) -> PyResult<MarginalModelResult> {
    let n_events = event_status.iter().filter(|&&s| s == 1).count();
    let (compact_subj, n_subjects) = compact_subject_ids(subject_id);
    let mean_events = n_events as f64 / n_subjects.max(1) as f64;

    let mut beta = vec![0.0; n_vars];

    let time = stop_time;
    let mut indices: Vec<usize> = (0..n_obs).collect();
    indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let check_wlw_start = matches!(method, MarginalMethod::WeiLinWeissfeld) && start_time.is_some();

    // Pack into descending time order once so every Newton iteration and the fused SE pass
    // scan sequential memory with zero indirect gathers or eta/exp_eta scratch arrays.
    let mut status_sorted = Vec::with_capacity(n_obs);
    let mut subj_sorted = Vec::with_capacity(n_obs);
    let mut include_sorted = if check_wlw_start {
        Vec::with_capacity(n_obs)
    } else {
        Vec::new()
    };
    let mut x_sorted = Vec::with_capacity(n_obs * n_vars);
    for &orig in &indices {
        status_sorted.push(event_status[orig]);
        subj_sorted.push(compact_subj[orig]);
        if check_wlw_start {
            include_sorted.push(time[orig] >= start_time.unwrap()[orig]);
        }
        x_sorted.extend_from_slice(&x[orig * n_vars..(orig + 1) * n_vars]);
    }

    let mut gradient = vec![0.0; n_vars];
    let mut hessian_diag = vec![0.0; n_vars];
    let mut weighted_x = vec![0.0; n_vars];
    let mut weighted_x_sq = vec![0.0; n_vars];

    let mut prev_loglik = f64::NEG_INFINITY;
    for _iter in 0..max_iter {
        gradient.fill(0.0);
        hessian_diag.fill(0.0);
        weighted_x.fill(0.0);
        weighted_x_sq.fill(0.0);
        let mut risk_sum = 0.0;
        let mut loglik = 0.0;

        for pos in 0..n_obs {
            let row = &x_sorted[pos * n_vars..(pos + 1) * n_vars];
            let mut e = 0.0;
            for j in 0..n_vars {
                e += row[j] * beta[j];
            }
            let eta_i = e.clamp(-700.0, 700.0);
            if !check_wlw_start || include_sorted[pos] {
                let w = eta_i.exp();
                risk_sum += w;
                for j in 0..n_vars {
                    let xij = row[j];
                    let wx = w * xij;
                    weighted_x[j] += wx;
                    weighted_x_sq[j] += wx * xij;
                }
            }

            if status_sorted[pos] == 1 && risk_sum > 0.0 {
                loglik += eta_i - risk_sum.ln();
                if risk_sum > 1e-300 && risk_sum < 1e300 {
                    let inv_risk = 1.0 / risk_sum;
                    for j in 0..n_vars {
                        let x_bar = weighted_x[j] * inv_risk;
                        let x_sq_bar = weighted_x_sq[j] * inv_risk;
                        gradient[j] += row[j] - x_bar;
                        hessian_diag[j] += x_sq_bar - x_bar * x_bar;
                    }
                } else {
                    for j in 0..n_vars {
                        let x_bar = weighted_x[j] / risk_sum;
                        let x_sq_bar = weighted_x_sq[j] / risk_sum;
                        gradient[j] += row[j] - x_bar;
                        hessian_diag[j] += x_sq_bar - x_bar * x_bar;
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
            prev_loglik = loglik;
            break;
        }
        prev_loglik = loglik;
    }

    // Fused single sequential pass for both naive_se and robust_se.
    weighted_x.fill(0.0);
    weighted_x_sq.fill(0.0);
    let mut info = vec![0.0; n_vars];
    let mut subject_scores = vec![0.0; n_subjects * n_vars];
    let mut risk_sum = 0.0;

    for pos in 0..n_obs {
        let row = &x_sorted[pos * n_vars..(pos + 1) * n_vars];
        let mut e = 0.0;
        for j in 0..n_vars {
            e += row[j] * beta[j];
        }
        let w = e.clamp(-700.0, 700.0).exp();
        risk_sum += w;
        for j in 0..n_vars {
            let xij = row[j];
            let wx = w * xij;
            weighted_x[j] += wx;
            weighted_x_sq[j] += wx * xij;
        }

        if status_sorted[pos] == 1 && risk_sum > 0.0 {
            let subj_offset = subj_sorted[pos] * n_vars;
            if risk_sum > 1e-300 && risk_sum < 1e300 {
                let inv_risk = 1.0 / risk_sum;
                for j in 0..n_vars {
                    let x_bar = weighted_x[j] * inv_risk;
                    let x_sq_bar = weighted_x_sq[j] * inv_risk;
                    info[j] += x_sq_bar - x_bar * x_bar;
                    subject_scores[subj_offset + j] += row[j] - x_bar;
                }
            } else {
                for j in 0..n_vars {
                    let x_bar = weighted_x[j] / risk_sum;
                    let x_sq_bar = weighted_x_sq[j] / risk_sum;
                    info[j] += x_sq_bar - x_bar * x_bar;
                    subject_scores[subj_offset + j] += row[j] - x_bar;
                }
            }
        }
    }

    let naive_se: Vec<f64> = info
        .iter()
        .map(|&inf| {
            if inf > 1e-10 {
                (1.0 / inf).sqrt()
            } else {
                f64::INFINITY
            }
        })
        .collect();

    let mut meat = vec![0.0; n_vars];
    for subj in 0..n_subjects {
        let scores = &subject_scores[subj * n_vars..(subj + 1) * n_vars];
        for j in 0..n_vars {
            meat[j] += scores[j] * scores[j];
        }
    }

    let robust_se: Vec<f64> = (0..n_vars)
        .map(|j| {
            if info[j] > 1e-10 && meat[j] > 0.0 {
                (meat[j] / (info[j] * info[j])).sqrt()
            } else {
                f64::INFINITY
            }
        })
        .collect();

    let hazard_ratios: Vec<f64> = beta.iter().map(|&b| exp_clamped(b)).collect();
    let (hr_ci_lower, hr_ci_upper) = exp_ci_bounds_95(&beta, &robust_se);

    let score_test: f64 = beta
        .iter()
        .zip(robust_se.iter())
        .map(|(&b, &se)| if se > 0.0 { (b / se).powi(2) } else { 0.0 })
        .sum();

    let wald_test = score_test;

    Ok(MarginalModelResult {
        coefficients: beta,
        robust_se,
        naive_se,
        hazard_ratios,
        hr_ci_lower,
        hr_ci_upper,
        log_likelihood: prev_loglik,
        score_test,
        wald_test,
        n_events,
        n_subjects,
        mean_events_per_subject: mean_events,
    })
}

#[pyfunction]
pub fn andersen_gill(
    subject_id: Vec<usize>,
    start_time: Vec<f64>,
    stop_time: Vec<f64>,
    event_status: Vec<i32>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
) -> PyResult<MarginalModelResult> {
    marginal_recurrent_model(
        subject_id,
        start_time,
        stop_time,
        event_status,
        x,
        n_obs,
        n_vars,
        &MarginalMethod::AndersenGill,
        100,
        1e-6,
    )
}

#[pyfunction]
pub fn wei_lin_weissfeld(
    subject_id: Vec<usize>,
    event_time: Vec<f64>,
    event_status: Vec<i32>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
) -> PyResult<MarginalModelResult> {
    validate_event_time_design(&subject_id, &event_time, &event_status, &x, n_obs, n_vars)?;
    detach_if_python(move || {
        marginal_recurrent_model_impl(
            &subject_id,
            None,
            &event_time,
            &event_status,
            &x,
            n_obs,
            n_vars,
            &MarginalMethod::WeiLinWeissfeld,
            100,
            1e-6,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_andersen_gill_basic() {
        let subject_id = vec![0, 0, 1, 1, 2];
        let start_time = vec![0.0, 5.0, 0.0, 3.0, 0.0];
        let stop_time = vec![5.0, 10.0, 3.0, 8.0, 7.0];
        let event_status = vec![1, 1, 1, 0, 1];
        let x = vec![1.0, 0.5, 1.0, 0.3, 0.0];

        let result =
            andersen_gill(subject_id, start_time, stop_time, event_status, x, 5, 1).unwrap();

        assert_eq!(result.coefficients.len(), 1);
        assert_eq!(result.n_events, 4);
        assert!(result.robust_se[0].is_finite());
    }

    #[test]
    fn wei_lin_weissfeld_matches_explicit_zero_start_times() {
        let subject_id = vec![0, 0, 1, 1, 2];
        let event_time = vec![5.0, 10.0, 3.0, 8.0, 7.0];
        let event_status = vec![1, 1, 1, 0, 1];
        let x = vec![1.0, 0.5, 1.0, 0.3, 0.0];

        let wrapper = wei_lin_weissfeld(
            subject_id.clone(),
            event_time.clone(),
            event_status.clone(),
            x.clone(),
            5,
            1,
        )
        .unwrap();
        let explicit_zero = marginal_recurrent_model(
            subject_id,
            vec![0.0; event_time.len()],
            event_time,
            event_status,
            x,
            5,
            1,
            &MarginalMethod::WeiLinWeissfeld,
            100,
            1e-6,
        )
        .unwrap();

        assert_eq!(wrapper.coefficients, explicit_zero.coefficients);
        assert_eq!(wrapper.robust_se, explicit_zero.robust_se);
        assert_eq!(wrapper.naive_se, explicit_zero.naive_se);
        assert_eq!(wrapper.hazard_ratios, explicit_zero.hazard_ratios);
        assert_eq!(wrapper.hr_ci_lower, explicit_zero.hr_ci_lower);
        assert_eq!(wrapper.hr_ci_upper, explicit_zero.hr_ci_upper);
        assert_eq!(wrapper.log_likelihood, explicit_zero.log_likelihood);
        assert_eq!(wrapper.score_test, explicit_zero.score_test);
        assert_eq!(wrapper.wald_test, explicit_zero.wald_test);
        assert_eq!(wrapper.n_events, explicit_zero.n_events);
        assert_eq!(wrapper.n_subjects, explicit_zero.n_subjects);
        assert_eq!(
            wrapper.mean_events_per_subject,
            explicit_zero.mean_events_per_subject
        );
    }

    #[test]
    fn marginal_models_validate_public_inputs() {
        assert!(
            marginal_recurrent_model(
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
                0,
                1,
                &MarginalMethod::AndersenGill,
                50,
                1e-4,
            )
            .is_err()
        );
        assert!(
            marginal_recurrent_model(
                vec![0, 1],
                vec![0.0, 0.0],
                vec![1.0, 1.0],
                vec![1, 0],
                vec![0.5],
                2,
                1,
                &MarginalMethod::AndersenGill,
                50,
                1e-4,
            )
            .is_err()
        );
        assert!(
            marginal_recurrent_model(
                vec![0],
                vec![0.0],
                vec![0.0],
                vec![1],
                vec![0.5],
                1,
                1,
                &MarginalMethod::AndersenGill,
                50,
                1e-4,
            )
            .is_err()
        );
        assert!(
            marginal_recurrent_model(
                vec![0],
                vec![0.0],
                vec![1.0],
                vec![2],
                vec![0.5],
                1,
                1,
                &MarginalMethod::AndersenGill,
                50,
                1e-4,
            )
            .is_err()
        );
        assert!(
            marginal_recurrent_model(
                vec![0],
                vec![0.0],
                vec![1.0],
                vec![1],
                vec![f64::NAN],
                1,
                1,
                &MarginalMethod::AndersenGill,
                50,
                1e-4,
            )
            .is_err()
        );
        assert!(
            marginal_recurrent_model(
                vec![0],
                vec![0.0],
                vec![1.0],
                vec![1],
                vec![0.5],
                1,
                1,
                &MarginalMethod::AndersenGill,
                0,
                1e-4,
            )
            .is_err()
        );
        assert!(wei_lin_weissfeld(vec![0], vec![1.0], vec![2], vec![0.5], 1, 1).is_err());
    }

    #[test]
    fn marginal_model_handles_sparse_subject_ids() {
        let result = marginal_recurrent_model(
            vec![10, 10, 42],
            vec![0.0, 2.0, 0.0],
            vec![2.0, 5.0, 3.0],
            vec![1, 0, 1],
            vec![1.0, 0.5, 0.0],
            3,
            1,
            &MarginalMethod::AndersenGill,
            20,
            1e-4,
        )
        .unwrap();

        assert_eq!(result.n_subjects, 2);
        assert_eq!(result.n_events, 2);
        assert_eq!(result.robust_se.len(), 1);
    }
}
