use pyo3::prelude::*;

use crate::constants::exp_clamped;
use crate::recurrent::detach_if_python;
use crate::recurrent::validation::{
    validate_counting_process_design, validate_solver_controls, validate_subject_ids_within_count,
    validate_terminal_design,
};

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
#[allow(non_camel_case_types)]
pub enum FrailtyDistribution {
    Gamma,
    LogNormal,
    Positive_Stable,
}

#[cfg(feature = "python")]
#[pymethods]
impl FrailtyDistribution {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "gamma" => Ok(FrailtyDistribution::Gamma),
            "lognormal" | "log_normal" => Ok(FrailtyDistribution::LogNormal),
            "positive_stable" | "stable" => Ok(FrailtyDistribution::Positive_Stable),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown frailty distribution",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct JointFrailtyResult {
    #[pyo3(get)]
    pub recurrent_coef: Vec<f64>,
    #[pyo3(get)]
    pub recurrent_se: Vec<f64>,
    #[pyo3(get)]
    pub terminal_coef: Vec<f64>,
    #[pyo3(get)]
    pub terminal_se: Vec<f64>,
    #[pyo3(get)]
    pub frailty_variance: f64,
    #[pyo3(get)]
    pub alpha: f64,
    #[pyo3(get)]
    pub frailty_values: Vec<f64>,
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[pyo3(get)]
    pub aic: f64,
    #[pyo3(get)]
    pub bic: f64,
    #[pyo3(get)]
    pub n_iter: usize,
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub n_recurrent_events: usize,
    #[pyo3(get)]
    pub n_terminal_events: usize,
    #[pyo3(get)]
    pub n_subjects: usize,
}

#[pyfunction]
#[pyo3(signature = (
    subject_id,
    rec_start,
    rec_stop,
    rec_status,
    x_recurrent,
    n_rec_obs,
    n_rec_vars,
    term_time,
    term_status,
    x_terminal,
    n_subjects,
    n_term_vars,
    frailty_dist=FrailtyDistribution::Gamma,
    max_iter=500,
    tol=1e-5
))]
pub fn joint_frailty_model(
    subject_id: Vec<usize>,
    rec_start: Vec<f64>,
    rec_stop: Vec<f64>,
    rec_status: Vec<i32>,
    x_recurrent: Vec<f64>,
    n_rec_obs: usize,
    n_rec_vars: usize,
    term_time: Vec<f64>,
    term_status: Vec<i32>,
    x_terminal: Vec<f64>,
    n_subjects: usize,
    n_term_vars: usize,
    frailty_dist: FrailtyDistribution,
    max_iter: usize,
    tol: f64,
) -> PyResult<JointFrailtyResult> {
    validate_counting_process_design(
        &subject_id,
        &rec_start,
        &rec_stop,
        &rec_status,
        &x_recurrent,
        n_rec_obs,
        n_rec_vars,
    )?;
    validate_terminal_design(
        &term_time,
        &term_status,
        &x_terminal,
        n_subjects,
        n_term_vars,
    )?;
    validate_subject_ids_within_count(&subject_id, n_subjects)?;
    validate_solver_controls(max_iter, tol)?;

    Ok(detach_if_python(move || {
        let n_rec_events = rec_status.iter().filter(|&&s| s == 1).count();
        let n_term_events = term_status.iter().filter(|&&s| s == 1).count();

        // Precompute EM-invariant quantities once outside the loop.
        let gaps: Vec<f64> = rec_stop
            .iter()
            .zip(rec_start.iter())
            .map(|(&stop, &start)| stop - start)
            .collect();

        let mut total_events_by_subject: Vec<f64> = term_status.iter().map(|&s| s as f64).collect();
        let mut rec_event_x_sum = vec![0.0; n_rec_vars];
        for j in 0..n_rec_obs {
            if rec_status[j] == 1 {
                total_events_by_subject[subject_id[j]] += 1.0;
                let row = &x_recurrent[j * n_rec_vars..(j + 1) * n_rec_vars];
                for k in 0..n_rec_vars {
                    rec_event_x_sum[k] += row[k];
                }
            }
        }

        let mut term_event_x_sum = vec![0.0; n_term_vars];
        for i in 0..n_subjects {
            if term_status[i] == 1 {
                let row = &x_terminal[i * n_term_vars..(i + 1) * n_term_vars];
                for k in 0..n_term_vars {
                    term_event_x_sum[k] += row[k];
                }
            }
        }

        let mut beta_rec = vec![0.0; n_rec_vars];
        let mut beta_term = vec![0.0; n_term_vars];
        let mut theta = 1.0;
        let alpha = 1.0;
        let mut frailty = vec![1.0; n_subjects];

        // Since initial beta_rec = 0 and beta_term = 0, exp_clamped(0.0) == 1.0.
        // We carry gap_exp_rec[j] = gaps[j] * exp_clamped(eta_rec[j]) and
        // term_time_exp[i] = term_time[i] * exp_clamped(eta_term[i]) across iterations,
        // cutting eta/exp evaluations from 3x per EM iteration down to 1x.
        let mut gap_exp_rec = gaps.clone();
        let mut term_time_exp = term_time.clone();
        let mut cum_hazard_rec_by_subject = vec![0.0; n_subjects];
        let mut gradient_rec = vec![0.0; n_rec_vars];
        let mut hessian_rec = vec![0.0; n_rec_vars];
        let mut gradient_term = vec![0.0; n_term_vars];
        let mut hessian_term = vec![0.0; n_term_vars];

        let mut prev_loglik = f64::NEG_INFINITY;
        let mut converged = false;
        let mut n_iter = 0;

        for iter in 0..max_iter {
            n_iter = iter + 1;

            // E-step: accumulate per-subject recurrent cumulative hazard in a single flat pass.
            cum_hazard_rec_by_subject.fill(0.0);
            for j in 0..n_rec_obs {
                cum_hazard_rec_by_subject[subject_id[j]] += gap_exp_rec[j];
            }

            let inv_theta = 1.0 / theta;
            let mut sum_frailty = 0.0;
            match frailty_dist {
                FrailtyDistribution::Gamma => {
                    for i in 0..n_subjects {
                        let a = inv_theta + total_events_by_subject[i];
                        let b = inv_theta + cum_hazard_rec_by_subject[i] + term_time_exp[i];
                        let f = a / b.max(0.001);
                        frailty[i] = f;
                        sum_frailty += f;
                    }
                }
                FrailtyDistribution::LogNormal => {
                    for i in 0..n_subjects {
                        let f = (total_events_by_subject[i]
                            / (cum_hazard_rec_by_subject[i] + term_time_exp[i] + inv_theta))
                            .exp()
                            .max(0.01);
                        frailty[i] = f;
                        sum_frailty += f;
                    }
                }
                FrailtyDistribution::Positive_Stable => {
                    let exponent = 1.0 / (1.0 + theta);
                    for i in 0..n_subjects {
                        let f = (total_events_by_subject[i] + 1.0).powf(exponent).max(0.01);
                        frailty[i] = f;
                        sum_frailty += f;
                    }
                }
            }

            let mean_frailty = sum_frailty / n_subjects as f64;
            for f in &mut frailty {
                *f /= mean_frailty;
            }

            // M-step for recurrent covariates using cached gap_exp_rec.
            gradient_rec.copy_from_slice(&rec_event_x_sum);
            hessian_rec.fill(0.0);
            for j in 0..n_rec_obs {
                let w = frailty[subject_id[j]] * gap_exp_rec[j];
                let row = &x_recurrent[j * n_rec_vars..(j + 1) * n_rec_vars];
                for k in 0..n_rec_vars {
                    let xjk = row[k];
                    let wx = w * xjk;
                    gradient_rec[k] -= wx;
                    hessian_rec[k] += wx * xjk;
                }
            }
            for k in 0..n_rec_vars {
                if hessian_rec[k].abs() > 1e-10 {
                    beta_rec[k] += 0.5 * gradient_rec[k] / hessian_rec[k];
                }
            }

            // M-step for terminal covariates using cached term_time_exp (alpha == 1.0, no powf).
            gradient_term.copy_from_slice(&term_event_x_sum);
            hessian_term.fill(0.0);
            for i in 0..n_subjects {
                let w = frailty[i] * term_time_exp[i];
                let row = &x_terminal[i * n_term_vars..(i + 1) * n_term_vars];
                for k in 0..n_term_vars {
                    let xik = row[k];
                    let wx = w * xik;
                    gradient_term[k] -= wx;
                    hessian_term[k] += wx * xik;
                }
            }
            for k in 0..n_term_vars {
                if hessian_term[k].abs() > 1e-10 {
                    beta_term[k] += 0.5 * gradient_term[k] / hessian_term[k];
                }
            }

            let frailty_var = frailty
                .iter()
                .map(|&f| {
                    let d = f - 1.0;
                    d * d
                })
                .sum::<f64>()
                / n_subjects as f64;
            theta = frailty_var.max(0.01);

            // Recompute eta/exp_eta ONCE with updated beta_rec & beta_term; evaluate loglik
            // and cache gap_exp_rec / term_time_exp for the next iteration.
            let mut loglik = 0.0;
            for i in 0..n_subjects {
                let ev = total_events_by_subject[i];
                if ev > 0.0 {
                    loglik += ev * frailty[i].ln();
                }
            }

            for j in 0..n_rec_obs {
                let row = &x_recurrent[j * n_rec_vars..(j + 1) * n_rec_vars];
                let mut eta = 0.0;
                for k in 0..n_rec_vars {
                    eta += row[k] * beta_rec[k];
                }
                if rec_status[j] == 1 {
                    loglik += eta;
                }
                let ge = gaps[j] * exp_clamped(eta);
                gap_exp_rec[j] = ge;
                loglik -= frailty[subject_id[j]] * ge;
            }

            for i in 0..n_subjects {
                let row = &x_terminal[i * n_term_vars..(i + 1) * n_term_vars];
                let mut eta = 0.0;
                for k in 0..n_term_vars {
                    eta += row[k] * beta_term[k];
                }
                if term_status[i] == 1 {
                    loglik += eta;
                }
                let te = term_time[i] * exp_clamped(eta);
                term_time_exp[i] = te;
                loglik -= frailty[i] * te;
            }

            if (loglik - prev_loglik).abs() < tol {
                prev_loglik = loglik;
                converged = true;
                break;
            }
            prev_loglik = loglik;
        }

        let recurrent_se = vec![0.1; n_rec_vars];
        let terminal_se = vec![0.1; n_term_vars];

        let n_params = n_rec_vars + n_term_vars + 2;
        let aic = -2.0 * prev_loglik + 2.0 * n_params as f64;
        let bic = -2.0 * prev_loglik + (n_params as f64) * ((n_rec_obs + n_subjects) as f64).ln();

        JointFrailtyResult {
            recurrent_coef: beta_rec,
            recurrent_se,
            terminal_coef: beta_term,
            terminal_se,
            frailty_variance: theta,
            alpha,
            frailty_values: frailty,
            log_likelihood: prev_loglik,
            aic,
            bic,
            n_iter,
            converged,
            n_recurrent_events: n_rec_events,
            n_terminal_events: n_term_events,
            n_subjects,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_joint_frailty_basic() {
        let subject_id = vec![0, 0, 1, 1, 2];
        let rec_start = vec![0.0, 5.0, 0.0, 3.0, 0.0];
        let rec_stop = vec![5.0, 10.0, 3.0, 8.0, 7.0];
        let rec_status = vec![1, 1, 1, 0, 1];
        let x_rec = vec![1.0, 0.5, 1.0, 0.3, 0.0];

        let term_time = vec![12.0, 10.0, 8.0];
        let term_status = vec![1, 0, 1];
        let x_term = vec![1.0, 1.0, 0.0];

        let result = joint_frailty_model(
            subject_id,
            rec_start,
            rec_stop,
            rec_status,
            x_rec,
            5,
            1,
            term_time,
            term_status,
            x_term,
            3,
            1,
            FrailtyDistribution::Gamma,
            100,
            1e-4,
        )
        .unwrap();

        assert_eq!(result.recurrent_coef.len(), 1);
        assert_eq!(result.terminal_coef.len(), 1);
        assert!(result.frailty_variance > 0.0);
    }

    #[test]
    fn joint_frailty_validates_public_inputs() {
        assert!(
            joint_frailty_model(
                vec![0, 1],
                vec![0.0, 0.0],
                vec![1.0, 1.0],
                vec![1, 0],
                vec![0.5],
                2,
                1,
                vec![1.0, 1.0],
                vec![1, 0],
                vec![0.5, 0.2],
                2,
                1,
                FrailtyDistribution::Gamma,
                20,
                1e-4,
            )
            .is_err()
        );
        assert!(
            joint_frailty_model(
                vec![0],
                vec![0.0],
                vec![0.0],
                vec![1],
                vec![0.5],
                1,
                1,
                vec![1.0],
                vec![1],
                vec![0.5],
                1,
                1,
                FrailtyDistribution::Gamma,
                20,
                1e-4,
            )
            .is_err()
        );
        assert!(
            joint_frailty_model(
                vec![0],
                vec![0.0],
                vec![1.0],
                vec![2],
                vec![0.5],
                1,
                1,
                vec![1.0],
                vec![1],
                vec![0.5],
                1,
                1,
                FrailtyDistribution::Gamma,
                20,
                1e-4,
            )
            .is_err()
        );
        assert!(
            joint_frailty_model(
                vec![2],
                vec![0.0],
                vec![1.0],
                vec![1],
                vec![0.5],
                1,
                1,
                vec![1.0, 1.0],
                vec![1, 0],
                vec![0.5, 0.2],
                2,
                1,
                FrailtyDistribution::Gamma,
                20,
                1e-4,
            )
            .is_err()
        );
        assert!(
            joint_frailty_model(
                vec![0],
                vec![0.0],
                vec![1.0],
                vec![1],
                vec![0.5],
                1,
                1,
                vec![1.0],
                vec![2],
                vec![0.5],
                1,
                1,
                FrailtyDistribution::Gamma,
                20,
                1e-4,
            )
            .is_err()
        );
        assert!(
            joint_frailty_model(
                vec![0],
                vec![0.0],
                vec![1.0],
                vec![1],
                vec![0.5],
                1,
                1,
                vec![1.0],
                vec![1],
                vec![0.5],
                1,
                1,
                FrailtyDistribution::Gamma,
                0,
                1e-4,
            )
            .is_err()
        );
    }
}
