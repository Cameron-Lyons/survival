use pyo3::prelude::*;

use crate::constants::{exp_ci_bounds_95, exp_clamped};
use crate::recurrent::validation::{
    compact_subject_index, unique_subject_count, validate_counting_process_design,
    validate_event_time_design, validate_solver_controls,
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
#[allow(clippy::too_many_arguments)]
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

    marginal_recurrent_model_impl(
        &subject_id,
        Some(&start_time),
        &stop_time,
        &event_status,
        &x,
        n_obs,
        n_vars,
        method,
        max_iter,
        tol,
    )
}

#[allow(clippy::too_many_arguments)]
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
    let n_subjects = unique_subject_count(subject_id);
    let mean_events = n_events as f64 / n_subjects.max(1) as f64;

    let mut beta = vec![0.0; n_vars];

    let time = stop_time;
    let mut indices: Vec<usize> = (0..n_obs).collect();
    indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let mut prev_loglik = f64::NEG_INFINITY;
    for _iter in 0..max_iter {
        let mut gradient = vec![0.0; n_vars];
        let mut hessian_diag = vec![0.0; n_vars];

        let eta: Vec<f64> = (0..n_obs)
            .map(|i| {
                let mut e = 0.0;
                for j in 0..n_vars {
                    e += x[i * n_vars + j] * beta[j];
                }
                e.clamp(-700.0, 700.0)
            })
            .collect();

        let exp_eta: Vec<f64> = eta.iter().map(|&e| e.exp()).collect();

        let mut risk_sum = 0.0;
        let mut weighted_x = vec![0.0; n_vars];
        let mut weighted_x_sq = vec![0.0; n_vars];
        let mut loglik = 0.0;

        for &i in &indices {
            match method {
                MarginalMethod::AndersenGill => {
                    risk_sum += exp_eta[i];
                    for j in 0..n_vars {
                        weighted_x[j] += exp_eta[i] * x[i * n_vars + j];
                        weighted_x_sq[j] += exp_eta[i] * x[i * n_vars + j] * x[i * n_vars + j];
                    }
                }
                MarginalMethod::WeiLinWeissfeld => {
                    let start = start_time.map_or(0.0, |values| values[i]);
                    if time[i] >= start {
                        risk_sum += exp_eta[i];
                        for j in 0..n_vars {
                            weighted_x[j] += exp_eta[i] * x[i * n_vars + j];
                            weighted_x_sq[j] += exp_eta[i] * x[i * n_vars + j] * x[i * n_vars + j];
                        }
                    }
                }
            }

            if event_status[i] == 1 && risk_sum > 0.0 {
                loglik += eta[i] - risk_sum.ln();

                for j in 0..n_vars {
                    let x_bar = weighted_x[j] / risk_sum;
                    let x_sq_bar = weighted_x_sq[j] / risk_sum;
                    gradient[j] += x[i * n_vars + j] - x_bar;
                    hessian_diag[j] += x_sq_bar - x_bar * x_bar;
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

    let (naive_se, info_matrix) = compute_naive_se(time, event_status, &beta, x, n_obs, n_vars);

    let robust_se = compute_robust_se(
        subject_id,
        time,
        event_status,
        &beta,
        x,
        n_obs,
        n_vars,
        &info_matrix,
    );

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

fn compute_naive_se(
    time: &[f64],
    status: &[i32],
    beta: &[f64],
    x: &[f64],
    n: usize,
    p: usize,
) -> (Vec<f64>, Vec<f64>) {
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

    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let mut risk_sum = 0.0;
    let mut weighted_x = vec![0.0; p];
    let mut weighted_x_sq = vec![0.0; p];
    let mut info = vec![0.0; p];

    for &i in &indices {
        risk_sum += exp_eta[i];
        for j in 0..p {
            weighted_x[j] += exp_eta[i] * x[i * p + j];
            weighted_x_sq[j] += exp_eta[i] * x[i * p + j] * x[i * p + j];
        }

        if status[i] == 1 && risk_sum > 0.0 {
            for j in 0..p {
                let x_bar = weighted_x[j] / risk_sum;
                let x_sq_bar = weighted_x_sq[j] / risk_sum;
                info[j] += x_sq_bar - x_bar * x_bar;
            }
        }
    }

    let se: Vec<f64> = info
        .iter()
        .map(|&i| {
            if i > 1e-10 {
                (1.0 / i).sqrt()
            } else {
                f64::INFINITY
            }
        })
        .collect();

    (se, info)
}

#[allow(clippy::too_many_arguments)]
fn compute_robust_se(
    subject_id: &[usize],
    time: &[f64],
    status: &[i32],
    beta: &[f64],
    x: &[f64],
    n: usize,
    p: usize,
    info_matrix: &[f64],
) -> Vec<f64> {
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

    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let subject_index = compact_subject_index(subject_id);

    let mut subject_scores: Vec<Vec<f64>> = vec![vec![0.0; p]; subject_index.len()];

    let mut risk_sum = 0.0;
    let mut weighted_x = vec![0.0; p];

    for &i in &indices {
        risk_sum += exp_eta[i];
        for j in 0..p {
            weighted_x[j] += exp_eta[i] * x[i * p + j];
        }

        if status[i] == 1 && risk_sum > 0.0 {
            let subj = subject_index[&subject_id[i]];
            for j in 0..p {
                let x_bar = weighted_x[j] / risk_sum;
                subject_scores[subj][j] += x[i * p + j] - x_bar;
            }
        }
    }

    let mut meat = vec![0.0; p];
    for scores in &subject_scores {
        for j in 0..p {
            meat[j] += scores[j].powi(2);
        }
    }

    let robust_se: Vec<f64> = (0..p)
        .map(|j| {
            if info_matrix[j] > 1e-10 && meat[j] > 0.0 {
                (meat[j] / (info_matrix[j] * info_matrix[j])).sqrt()
            } else {
                f64::INFINITY
            }
        })
        .collect();

    robust_se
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
