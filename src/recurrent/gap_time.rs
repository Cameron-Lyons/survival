use pyo3::prelude::*;

use crate::constants::{exp_ci_bounds_95, exp_clamped};
use crate::recurrent::detach_if_python;
use crate::recurrent::validation::{
    unique_subject_count, validate_counting_process_design, validate_event_time_design,
    validate_solver_controls,
};

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct GapTimeResult {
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
    pub aic: f64,
    #[pyo3(get)]
    pub bic: f64,
    #[pyo3(get)]
    pub n_events: usize,
    #[pyo3(get)]
    pub n_subjects: usize,
    #[pyo3(get)]
    pub baseline_hazard: Vec<f64>,
    #[pyo3(get)]
    pub baseline_times: Vec<f64>,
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
    max_iter=100,
    tol=1e-6
))]
pub fn gap_time_model(
    subject_id: Vec<usize>,
    start_time: Vec<f64>,
    stop_time: Vec<f64>,
    event_status: Vec<i32>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    max_iter: usize,
    tol: f64,
) -> PyResult<GapTimeResult> {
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

    Ok(detach_if_python(move || {
        gap_time_model_impl(
            &subject_id,
            &start_time,
            &stop_time,
            &event_status,
            &x,
            n_obs,
            n_vars,
            max_iter,
            tol,
        )
    }))
}

fn gap_time_model_impl(
    subject_id: &[usize],
    start_time: &[f64],
    stop_time: &[f64],
    event_status: &[i32],
    x: &[f64],
    n_obs: usize,
    n_vars: usize,
    max_iter: usize,
    tol: f64,
) -> GapTimeResult {
    let gap_times: Vec<f64> = stop_time
        .iter()
        .zip(start_time.iter())
        .map(|(&stop, &start)| (stop - start).max(0.001))
        .collect();

    let n_events = event_status.iter().filter(|&&s| s == 1).count();
    let n_subjects = unique_subject_count(subject_id);

    let mut beta = vec![0.0; n_vars];
    let mut indices: Vec<usize> = (0..n_obs).collect();
    indices.sort_by(|&a, &b| gap_times[b].total_cmp(&gap_times[a]));

    // Pack into descending gap_time order once so every Newton iteration and the post-fit
    // SE/baseline passes scan contiguous memory with zero indirect gathers.
    let mut gap_sorted = Vec::with_capacity(n_obs);
    let mut status_sorted = Vec::with_capacity(n_obs);
    let mut x_sorted = Vec::with_capacity(n_obs * n_vars);
    for &orig in &indices {
        gap_sorted.push(gap_times[orig]);
        status_sorted.push(event_status[orig]);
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
            let w = eta_i.exp();
            risk_sum += w;
            for j in 0..n_vars {
                let xij = row[j];
                let wx = w * xij;
                weighted_x[j] += wx;
                weighted_x_sq[j] += wx * xij;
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

    // Evaluate exp_eta ONCE in sorted order while simultaneously accumulating std_errors.
    let mut exp_eta_sorted = Vec::with_capacity(n_obs);
    weighted_x.fill(0.0);
    weighted_x_sq.fill(0.0);
    hessian_diag.fill(0.0);
    let mut risk_sum = 0.0;

    for pos in 0..n_obs {
        let row = &x_sorted[pos * n_vars..(pos + 1) * n_vars];
        let mut e = 0.0;
        for j in 0..n_vars {
            e += row[j] * beta[j];
        }
        let w = e.clamp(-700.0, 700.0).exp();
        exp_eta_sorted.push(w);
        risk_sum += w;
        for j in 0..n_vars {
            let xij = row[j];
            let wx = w * xij;
            weighted_x[j] += wx;
            weighted_x_sq[j] += wx * xij;
        }

        if status_sorted[pos] == 1 && risk_sum > 0.0 {
            if risk_sum > 1e-300 && risk_sum < 1e300 {
                let inv_risk = 1.0 / risk_sum;
                for j in 0..n_vars {
                    let x_bar = weighted_x[j] * inv_risk;
                    let x_sq_bar = weighted_x_sq[j] * inv_risk;
                    hessian_diag[j] += x_sq_bar - x_bar * x_bar;
                }
            } else {
                for j in 0..n_vars {
                    let x_bar = weighted_x[j] / risk_sum;
                    let x_sq_bar = weighted_x_sq[j] / risk_sum;
                    hessian_diag[j] += x_sq_bar - x_bar * x_bar;
                }
            }
        }
    }

    let std_errors: Vec<f64> = hessian_diag
        .iter()
        .map(|&info| {
            if info > 1e-10 {
                (1.0 / info).sqrt()
            } else {
                f64::INFINITY
            }
        })
        .collect();

    let hazard_ratios: Vec<f64> = beta.iter().map(|&b| exp_clamped(b)).collect();
    let (hr_ci_lower, hr_ci_upper) = exp_ci_bounds_95(&beta, &std_errors);

    // Compute unique_times & baseline_hazard in one pass from sorted arrays by walking tied
    // runs back-to-front (iterating each tied run forward to match stable ascending tie order).
    let mut unique_times = Vec::new();
    let mut baseline_hazard = Vec::new();
    let mut cum_haz = 0.0;
    let mut rem_risk = risk_sum;
    let mut end = n_obs;
    while end > 0 {
        let ut = gap_sorted[end - 1];
        let mut start = end - 1;
        while start > 0 && gap_sorted[start - 1] == ut {
            start -= 1;
        }
        for pos in start..end {
            if status_sorted[pos] == 1 && rem_risk > 0.0 {
                cum_haz += 1.0 / rem_risk;
            }
            rem_risk -= exp_eta_sorted[pos];
        }
        unique_times.push(ut);
        baseline_hazard.push(cum_haz);
        end = start;
    }

    let aic = -2.0 * prev_loglik + 2.0 * n_vars as f64;
    let bic = -2.0 * prev_loglik + (n_vars as f64) * (n_obs as f64).ln();

    GapTimeResult {
        coefficients: beta,
        std_errors,
        hazard_ratios,
        hr_ci_lower,
        hr_ci_upper,
        log_likelihood: prev_loglik,
        aic,
        bic,
        n_events,
        n_subjects,
        baseline_hazard,
        baseline_times: unique_times,
    }
}

#[pyfunction]
#[pyo3(signature = (
    subject_id,
    event_time,
    event_status,
    x,
    n_obs,
    n_vars,
    stratify_by_event_number=false
))]
pub fn pwp_gap_time(
    subject_id: Vec<usize>,
    event_time: Vec<f64>,
    event_status: Vec<i32>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    stratify_by_event_number: bool,
) -> PyResult<GapTimeResult> {
    validate_event_time_design(&subject_id, &event_time, &event_status, &x, n_obs, n_vars)?;

    let mut sorted_indices: Vec<usize> = (0..n_obs).collect();
    sorted_indices.sort_by(|&a, &b| {
        subject_id[a].cmp(&subject_id[b]).then_with(|| {
            event_time[a].total_cmp(&event_time[b]).then_with(|| {
                if stratify_by_event_number {
                    event_status[b].cmp(&event_status[a])
                } else {
                    std::cmp::Ordering::Equal
                }
            })
        })
    });

    // sorted_indices is grouped by subject_id: track previous event time with two scalars
    // instead of a HashMap lookup per observation.
    let mut gap_starts = vec![0.0; n_obs];
    let mut current_subj: Option<usize> = None;
    let mut prev_event_time = 0.0;

    for &i in &sorted_indices {
        let subj = subject_id[i];
        if current_subj != Some(subj) {
            current_subj = Some(subj);
            prev_event_time = 0.0;
        }
        gap_starts[i] = prev_event_time;
        if event_status[i] == 1 {
            prev_event_time = event_time[i];
        }
    }

    validate_counting_process_design(
        &subject_id,
        &gap_starts,
        &event_time,
        &event_status,
        &x,
        n_obs,
        n_vars,
    )?;

    Ok(detach_if_python(move || {
        gap_time_model_impl(
            &subject_id,
            &gap_starts,
            &event_time,
            &event_status,
            &x,
            n_obs,
            n_vars,
            100,
            1e-6,
        )
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gap_time_basic() {
        let subject_id = vec![0, 0, 1, 1, 2];
        let start_time = vec![0.0, 5.0, 0.0, 3.0, 0.0];
        let stop_time = vec![5.0, 10.0, 3.0, 8.0, 7.0];
        let event_status = vec![1, 1, 1, 0, 1];
        let x = vec![1.0, 0.5, 1.0, 0.3, 0.0];

        let result = gap_time_model(
            subject_id,
            start_time,
            stop_time,
            event_status,
            x,
            5,
            1,
            50,
            1e-4,
        )
        .unwrap();

        assert_eq!(result.coefficients.len(), 1);
        assert_eq!(result.n_events, 4);
    }

    #[test]
    fn gap_time_validates_public_inputs() {
        assert!(gap_time_model(vec![], vec![], vec![], vec![], vec![], 0, 1, 50, 1e-4).is_err());
        assert!(
            gap_time_model(
                vec![0, 1],
                vec![0.0, 0.0],
                vec![1.0, 1.0],
                vec![1, 0],
                vec![0.5],
                2,
                1,
                50,
                1e-4,
            )
            .is_err()
        );
        assert!(
            gap_time_model(
                vec![0],
                vec![1.0],
                vec![1.0],
                vec![1],
                vec![0.5],
                1,
                1,
                50,
                1e-4,
            )
            .is_err()
        );
        assert!(
            gap_time_model(
                vec![0],
                vec![0.0],
                vec![1.0],
                vec![2],
                vec![0.5],
                1,
                1,
                50,
                1e-4,
            )
            .is_err()
        );
        assert!(
            gap_time_model(
                vec![0],
                vec![0.0],
                vec![1.0],
                vec![1],
                vec![f64::NAN],
                1,
                1,
                50,
                1e-4,
            )
            .is_err()
        );
        assert!(
            gap_time_model(
                vec![0],
                vec![0.0],
                vec![1.0],
                vec![1],
                vec![0.5],
                1,
                1,
                0,
                1e-4,
            )
            .is_err()
        );
        assert!(pwp_gap_time(vec![0], vec![1.0], vec![1], vec![], 2, 0, false).is_err());
    }

    #[test]
    fn gap_time_counts_sparse_subject_ids_as_observed_subjects() {
        let result = gap_time_model(
            vec![10, 10, 42],
            vec![0.0, 2.0, 0.0],
            vec![2.0, 5.0, 3.0],
            vec![1, 0, 1],
            vec![1.0, 0.5, 0.0],
            3,
            1,
            20,
            1e-4,
        )
        .unwrap();

        assert_eq!(result.n_subjects, 2);
    }
}
