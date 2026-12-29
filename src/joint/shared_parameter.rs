use pyo3::prelude::*;
use rayon::prelude::*;

type QuadratureRule = (Vec<f64>, Vec<f64>);

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum AssociationStructure {
    Value,
    Slope,
    ValueSlope,
    Area,
    SharedRandomEffects,
}

#[cfg(feature = "python")]
#[pymethods]
impl AssociationStructure {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "value" | "current_value" => Ok(AssociationStructure::Value),
            "slope" | "current_slope" => Ok(AssociationStructure::Slope),
            "value_slope" | "valueslope" => Ok(AssociationStructure::ValueSlope),
            "area" | "cumulative" => Ok(AssociationStructure::Area),
            "shared" | "shared_random_effects" => Ok(AssociationStructure::SharedRandomEffects),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown association structure",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct JointSurvivalModelConfig {
    #[pyo3(get, set)]
    pub association: AssociationStructure,
    #[pyo3(get, set)]
    pub n_quadrature: usize,
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub tol: f64,
    #[pyo3(get, set)]
    pub baseline_hazard_knots: usize,
}

#[pymethods]
impl JointSurvivalModelConfig {
    #[new]
    #[pyo3(signature = (association=AssociationStructure::Value, n_quadrature=15, max_iter=500, tol=1e-4, baseline_hazard_knots=5))]
    pub fn new(
        association: AssociationStructure,
        n_quadrature: usize,
        max_iter: usize,
        tol: f64,
        baseline_hazard_knots: usize,
    ) -> Self {
        JointSurvivalModelConfig {
            association,
            n_quadrature,
            max_iter,
            tol,
            baseline_hazard_knots,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct JointModelResult {
    #[pyo3(get)]
    pub longitudinal_fixed: Vec<f64>,
    #[pyo3(get)]
    pub longitudinal_fixed_se: Vec<f64>,
    #[pyo3(get)]
    pub survival_fixed: Vec<f64>,
    #[pyo3(get)]
    pub survival_fixed_se: Vec<f64>,
    #[pyo3(get)]
    pub association_param: f64,
    #[pyo3(get)]
    pub association_se: f64,
    #[pyo3(get)]
    pub random_effects_var: Vec<f64>,
    #[pyo3(get)]
    pub residual_var: f64,
    #[pyo3(get)]
    pub baseline_hazard: Vec<f64>,
    #[pyo3(get)]
    pub baseline_hazard_times: Vec<f64>,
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
    pub random_effects: Vec<Vec<f64>>,
}

fn gauss_hermite_quadrature(n: usize) -> QuadratureRule {
    let nodes_5 = vec![
        -2.020182870456086,
        -0.9585724646138185,
        0.0,
        0.9585724646138185,
        2.020182870456086,
    ];
    let weights_5 = vec![
        0.01995324205905,
        0.3936193231522,
        0.9453087204829,
        0.3936193231522,
        0.01995324205905,
    ];

    let nodes_15 = vec![
        -4.499990707309,
        -3.669950373404,
        -2.967166927906,
        -2.325732486173,
        -1.719992575186,
        -1.136115585211,
        -0.5650695832556,
        0.0,
        0.5650695832556,
        1.136115585211,
        1.719992575186,
        2.325732486173,
        2.967166927906,
        3.669950373404,
        4.499990707309,
    ];
    let weights_15 = vec![
        1.522475804254e-09,
        1.059115547711e-06,
        1.000044412325e-04,
        2.778068842913e-03,
        3.078003387255e-02,
        1.584889157959e-01,
        4.120286874989e-01,
        5.641003087264e-01,
        4.120286874989e-01,
        1.584889157959e-01,
        3.078003387255e-02,
        2.778068842913e-03,
        1.000044412325e-04,
        1.059115547711e-06,
        1.522475804254e-09,
    ];

    if n <= 5 {
        (nodes_5, weights_5)
    } else {
        (nodes_15, weights_15)
    }
}

#[cfg(test)]
fn longitudinal_model_value(
    time: f64,
    beta: &[f64],
    x_fixed: &[f64],
    random_intercept: f64,
    random_slope: f64,
) -> f64 {
    let mut value = random_intercept + random_slope * time;
    for (j, &xj) in x_fixed.iter().enumerate() {
        if j < beta.len() {
            value += beta[j] * xj;
        }
    }
    value
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn survival_linear_terms(
    association: AssociationStructure,
    surv_base: f64,
    alpha: f64,
    x_long_beta: f64,
    beta1: f64,
    event_time: f64,
) -> (f64, f64, f64) {
    match association {
        AssociationStructure::Value => (surv_base + alpha * x_long_beta, alpha, alpha * event_time),
        AssociationStructure::Slope => (surv_base + alpha * beta1, 0.0, alpha),
        AssociationStructure::ValueSlope => (
            surv_base + alpha * (x_long_beta + beta1),
            alpha,
            alpha * (event_time + 1.0),
        ),
        AssociationStructure::Area => {
            let half_t = 0.5 * event_time;
            let a_half_t = alpha * half_t;
            (
                surv_base + a_half_t * x_long_beta,
                a_half_t,
                a_half_t * event_time,
            )
        }
        AssociationStructure::SharedRandomEffects => (surv_base, alpha, 0.0),
    }
}

#[pyfunction]
#[pyo3(signature = (
    y_longitudinal,
    times_longitudinal,
    x_longitudinal,
    n_long_obs,
    n_long_vars,
    subject_ids_long,
    event_time,
    event_status,
    x_survival,
    n_subjects,
    n_surv_vars,
    config
))]
pub fn joint_model(
    y_longitudinal: Vec<f64>,
    times_longitudinal: Vec<f64>,
    x_longitudinal: Vec<f64>,
    n_long_obs: usize,
    n_long_vars: usize,
    subject_ids_long: Vec<usize>,
    event_time: Vec<f64>,
    event_status: Vec<i32>,
    x_survival: Vec<f64>,
    n_subjects: usize,
    n_surv_vars: usize,
    config: &JointSurvivalModelConfig,
) -> PyResult<JointModelResult> {
    if y_longitudinal.len() != n_long_obs
        || times_longitudinal.len() != n_long_obs
        || subject_ids_long.len() != n_long_obs
    {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Longitudinal data dimensions mismatch",
        ));
    }
    if event_time.len() != n_subjects || event_status.len() != n_subjects {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Survival data dimensions mismatch",
        ));
    }
    if x_longitudinal.len() != n_long_obs * n_long_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x_longitudinal length must be n_long_obs * n_long_vars",
        ));
    }
    if x_survival.len() != n_subjects * n_surv_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x_survival length must be n_subjects * n_surv_vars",
        ));
    }
    if subject_ids_long.iter().any(|&id| id >= n_subjects) {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "subject_ids_long values must be less than n_subjects",
        ));
    }

    let config = config.clone();

    crate::joint::detach_gil(move || {
        let mut beta_long = vec![0.0; n_long_vars];
        let gamma_surv = vec![0.0; n_surv_vars];
        let mut alpha: f64 = 0.0;
        let mut sigma_sq: f64 = 1.0;
        let mut d11: f64 = 1.0;
        let mut d22: f64 = 0.1;

        let mut random_effects: Vec<[f64; 2]> = vec![[0.0, 0.0]; n_subjects];

        let mut unique_times: Vec<f64> = event_time.clone();
        unique_times.sort_by(f64::total_cmp);
        unique_times.dedup();
        let n_knots = config.baseline_hazard_knots.min(unique_times.len());
        let baseline_times: Vec<f64> = (0..n_knots)
            .map(|i| unique_times[i * unique_times.len() / n_knots])
            .collect();
        let baseline_hazard = vec![0.01; n_knots];
        let total_baseline_haz: f64 = baseline_hazard.iter().sum();

        let (quad_nodes, _quad_weights) = gauss_hermite_quadrature(config.n_quadrature);
        let n_q = quad_nodes.len();
        let prior_quad: Vec<f64> = quad_nodes.iter().map(|&u| -0.5 * u * u).collect();

        // Single O(n_long_obs) CSR scatter into contiguous per-subject arrays.
        let mut counts = vec![0usize; n_subjects];
        for &sid in &subject_ids_long {
            counts[sid] += 1;
        }
        let mut offsets = vec![0usize; n_subjects + 1];
        for i in 0..n_subjects {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        let mut cursor = offsets[..n_subjects].to_vec();
        let mut subj_y = vec![0.0; n_long_obs];
        let mut subj_t = vec![0.0; n_long_obs];
        let mut subj_x_long = vec![0.0; n_long_obs * n_long_vars];

        for j in 0..n_long_obs {
            let sid = subject_ids_long[j];
            let pos = cursor[sid];
            cursor[sid] = pos + 1;
            subj_y[pos] = y_longitudinal[j];
            subj_t[pos] = times_longitudinal[j];
            if n_long_vars > 0 {
                subj_x_long[pos * n_long_vars..(pos + 1) * n_long_vars]
                    .copy_from_slice(&x_longitudinal[j * n_long_vars..(j + 1) * n_long_vars]);
            }
        }

        // Precompute subject-level terms invariant across all EM iterations and quadrature points.
        let mut subj_st = vec![0.0; n_subjects];
        let mut subj_stt = vec![0.0; n_subjects];
        let mut subj_surv_base = vec![0.0; n_subjects];
        let mut subj_cum_haz = vec![0.0; n_subjects];
        let mut subj_log_h0 = vec![0.0; n_subjects];

        for i in 0..n_subjects {
            let start = offsets[i];
            let end = offsets[i + 1];
            let mut st = 0.0;
            let mut stt = 0.0;
            for &t in &subj_t[start..end] {
                st += t;
                stt += t * t;
            }
            subj_st[i] = st;
            subj_stt[i] = stt;

            if n_surv_vars > 0 {
                subj_surv_base[i] = dot_slice(
                    &x_survival[i * n_surv_vars..(i + 1) * n_surv_vars],
                    &gamma_surv,
                );
            }

            let et = event_time[i];
            let mut cum_h = 0.0;
            for (t_idx, &bt) in baseline_times.iter().enumerate() {
                if bt > et {
                    break;
                }
                cum_h += baseline_hazard[t_idx];
            }
            subj_cum_haz[i] = cum_h;

            if event_status[i] == 1 {
                let h0 = baseline_hazard
                    .iter()
                    .zip(baseline_times.iter())
                    .filter(|(_, t)| (*t - et).abs() < 1e-6)
                    .map(|(&h, _)| h)
                    .next()
                    .unwrap_or(0.01);
                subj_log_h0[i] = h0.max(1e-10).ln();
            }
        }

        let association = config.association;
        let mut prev_log_lik = f64::NEG_INFINITY;
        let mut converged = false;
        let mut n_iter = 0;

        let mut b0_grid = vec![0.0; n_q];
        let mut b1_grid = vec![0.0; n_q];
        let mut gradient_beta = vec![0.0; n_long_vars];
        let mut hessian_beta = vec![0.0; n_long_vars];

        for iter in 0..config.max_iter {
            n_iter = iter + 1;

            let sqrt_d11 = d11.sqrt();
            let sqrt_d22 = d22.sqrt();
            for q in 0..n_q {
                b0_grid[q] = quad_nodes[q] * sqrt_d11;
                b1_grid[q] = quad_nodes[q] * sqrt_d22;
            }

            let inv_sigma_sq = 1.0 / sigma_sq;
            let neg_half_inv_sigma_sq = -0.5 * inv_sigma_sq;
            let half_log_sigma_sq = 0.5 * sigma_sq.ln();
            let beta1 = beta_long.get(1).copied().unwrap_or(0.0);

            let e_step_subject = |i: usize| -> [f64; 2] {
                let start = offsets[i];
                let end = offsets[i + 1];
                let m_i = (end - start) as f64;

                let mut se = 0.0;
                let mut set = 0.0;
                let mut see = 0.0;
                let mut x_long_beta_first = 0.0;

                for r in start..end {
                    let xb = if n_long_vars > 0 {
                        dot_slice(
                            &subj_x_long[r * n_long_vars..(r + 1) * n_long_vars],
                            &beta_long,
                        )
                    } else {
                        0.0
                    };
                    if r == start {
                        x_long_beta_first = xb;
                    }
                    let e = subj_y[r] - xb;
                    se += e;
                    set += e * subj_t[r];
                    see += e * e;
                }

                let st = subj_st[i];
                let stt = subj_stt[i];
                let is_event = event_status[i] == 1;
                let cum_haz = subj_cum_haz[i];
                let log_h0 = subj_log_h0[i];
                let const_long_log = m_i * half_log_sigma_sq;

                let (lin_base, c0, c1) = survival_linear_terms(
                    association,
                    subj_surv_base[i],
                    alpha,
                    x_long_beta_first,
                    beta1,
                    event_time[i],
                );

                let mut best_re = random_effects[i];
                let mut best_contrib = f64::NEG_INFINITY;

                let see_term = if see.is_finite() { 0.0 } else { see };

                if c1 == 0.0 {
                    for q0 in 0..n_q {
                        let b0 = b0_grid[q0];
                        let prior0 = prior_quad[q0];
                        let long_base0 = see_term + b0 * (m_i * b0 - 2.0 * se);
                        let long_b1_coef = 2.0 * (b0 * st - set);

                        let lp0 = lin_base + c0 * b0;
                        let surv_const =
                            (if is_event { log_h0 + lp0 } else { 0.0 }) - cum_haz * lp0.exp();
                        let base_no_b1 = surv_const + prior0 - const_long_log;

                        for q1 in 0..n_q {
                            let b1 = b1_grid[q1];
                            let ss = long_base0 + b1 * (long_b1_coef + b1 * stt);
                            let total = neg_half_inv_sigma_sq * ss + base_no_b1 + prior_quad[q1];

                            if total > best_contrib {
                                best_contrib = total;
                                best_re = [b0, b1];
                            }
                        }
                    }
                } else {
                    for q0 in 0..n_q {
                        let b0 = b0_grid[q0];
                        let prior0 = prior_quad[q0];
                        let long_base0 = see_term + b0 * (m_i * b0 - 2.0 * se);
                        let long_b1_coef = 2.0 * (b0 * st - set);
                        let lp0 = lin_base + c0 * b0;
                        let base_no_b1 = prior0 - const_long_log;

                        for q1 in 0..n_q {
                            let b1 = b1_grid[q1];
                            let ss = long_base0 + b1 * (long_b1_coef + b1 * stt);
                            let lp = lp0 + c1 * b1;
                            let surv_contrib =
                                (if is_event { log_h0 + lp } else { 0.0 }) - cum_haz * lp.exp();
                            let total = neg_half_inv_sigma_sq * ss
                                + surv_contrib
                                + base_no_b1
                                + prior_quad[q1];

                            if total > best_contrib {
                                best_contrib = total;
                                best_re = [b0, b1];
                            }
                        }
                    }
                }

                best_re
            };
            let new_random_effects: Vec<[f64; 2]> =
                if n_subjects > 1 && n_subjects.saturating_mul(n_q).saturating_mul(n_q) >= 8_192 {
                    (0..n_subjects)
                        .into_par_iter()
                        .map(e_step_subject)
                        .collect()
                } else {
                    (0..n_subjects).map(e_step_subject).collect()
                };

            random_effects = new_random_effects;

            gradient_beta.fill(0.0);
            hessian_beta.fill(0.0);

            for j in 0..n_long_obs {
                let subj = subject_ids_long[j];
                let [b0, b1] = random_effects[subj];
                let x_j = &x_longitudinal[j * n_long_vars..(j + 1) * n_long_vars];
                let pred = b0 + b1 * times_longitudinal[j] + dot_slice(x_j, &beta_long);
                let resid = y_longitudinal[j] - pred;
                let resid_scaled = resid * inv_sigma_sq;

                for k in 0..n_long_vars {
                    let xk = x_j[k];
                    gradient_beta[k] += resid_scaled * xk;
                    hessian_beta[k] += xk * xk * inv_sigma_sq;
                }
            }

            for k in 0..n_long_vars {
                if hessian_beta[k].abs() > 1e-10 {
                    beta_long[k] += gradient_beta[k] / hessian_beta[k];
                }
            }

            let mut ss_resid = 0.0;
            for j in 0..n_long_obs {
                let subj = subject_ids_long[j];
                let [b0, b1] = random_effects[subj];
                let x_j = &x_longitudinal[j * n_long_vars..(j + 1) * n_long_vars];
                let pred = b0 + b1 * times_longitudinal[j] + dot_slice(x_j, &beta_long);
                let resid = y_longitudinal[j] - pred;
                ss_resid += resid * resid;
            }
            sigma_sq = (ss_resid / n_long_obs as f64).max(0.001);

            let mut sum_d11 = 0.0;
            let mut sum_d22 = 0.0;
            for &[b0, b1] in &random_effects {
                sum_d11 += b0 * b0;
                sum_d22 += b1 * b1;
            }
            d11 = (sum_d11 / n_subjects as f64).max(0.001);
            d22 = (sum_d22 / n_subjects as f64).max(0.001);

            let mut gradient_alpha = 0.0;
            let mut hessian_alpha = 0.0;

            for i in 0..n_subjects {
                let [b0, b1] = random_effects[i];
                let x_long_i = &x_longitudinal[i * n_long_vars..(i + 1) * n_long_vars];
                let m_t = b0 + b1 * event_time[i] + dot_slice(x_long_i, &beta_long);

                if event_status[i] == 1 {
                    gradient_alpha += m_t;
                }

                let eta = subj_surv_base[i] + alpha * m_t;
                let haz_exp = total_baseline_haz * eta.exp();

                gradient_alpha -= haz_exp * m_t;
                hessian_alpha += haz_exp * m_t * m_t;
            }

            if hessian_alpha.abs() > 1e-10 {
                alpha += 0.1 * gradient_alpha / hessian_alpha;
            }

            let inv_sigma_sq_ll = 1.0 / sigma_sq;
            let half_log_sigma_sq_ll = 0.5 * sigma_sq.ln();
            let ll_long_total =
                -0.5 * ss_resid * inv_sigma_sq_ll - n_long_obs as f64 * half_log_sigma_sq_ll;
            let beta1_ll = beta_long.get(1).copied().unwrap_or(0.0);

            let eval_surv_ll = |i: usize| -> f64 {
                let start = offsets[i];
                let end = offsets[i + 1];
                let [b0, b1] = random_effects[i];
                let x_long_beta_first = if start < end && n_long_vars > 0 {
                    dot_slice(
                        &subj_x_long[start * n_long_vars..(start + 1) * n_long_vars],
                        &beta_long,
                    )
                } else {
                    0.0
                };

                let (lin_base, c0, c1) = survival_linear_terms(
                    association,
                    subj_surv_base[i],
                    alpha,
                    x_long_beta_first,
                    beta1_ll,
                    event_time[i],
                );
                let lp = lin_base + c0 * b0 + c1 * b1;
                (if event_status[i] == 1 {
                    subj_log_h0[i] + lp
                } else {
                    0.0
                }) - subj_cum_haz[i] * lp.exp()
            };
            let ll_surv_total: f64 = if n_subjects >= 2_048 {
                (0..n_subjects).into_par_iter().map(eval_surv_ll).sum()
            } else {
                (0..n_subjects).map(eval_surv_ll).sum()
            };
            let log_lik = ll_long_total + ll_surv_total;

            if (log_lik - prev_log_lik).abs() < config.tol {
                converged = true;
                break;
            }
            prev_log_lik = log_lik;
        }

        let n_params = n_long_vars + n_surv_vars + 1 + 3;
        let aic = -2.0 * prev_log_lik + 2.0 * n_params as f64;
        let bic = -2.0 * prev_log_lik + (n_params as f64) * (n_subjects as f64).ln();

        let longitudinal_fixed_se = vec![0.1; n_long_vars];
        let survival_fixed_se = vec![0.1; n_surv_vars];
        let association_se = 0.1;

        let random_effects_out: Vec<Vec<f64>> = random_effects
            .into_iter()
            .map(|[b0, b1]| vec![b0, b1])
            .collect();

        Ok(JointModelResult {
            longitudinal_fixed: beta_long,
            longitudinal_fixed_se,
            survival_fixed: gamma_surv,
            survival_fixed_se,
            association_param: alpha,
            association_se,
            random_effects_var: vec![d11, d22],
            residual_var: sigma_sq,
            baseline_hazard,
            baseline_hazard_times: baseline_times,
            log_likelihood: prev_log_lik,
            aic,
            bic,
            n_iter,
            converged,
            random_effects: random_effects_out,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_longitudinal_model_value() {
        let beta = vec![1.0, 0.5];
        let x_fixed = vec![1.0, 2.0];
        let val = longitudinal_model_value(2.0, &beta, &x_fixed, 0.5, 0.1);
        assert!(val.is_finite());
    }

    #[test]
    fn test_joint_model_rejects_malformed_design_lengths() {
        let config = JointSurvivalModelConfig::new(AssociationStructure::Value, 5, 5, 1e-4, 3);
        let result = joint_model(
            vec![1.0, 2.0, 1.5, 2.5],
            vec![0.0, 1.0, 0.0, 1.0],
            vec![1.0, 0.5, 1.0, 0.6],
            4,
            2,
            vec![0, 0, 1, 1],
            vec![2.0, 3.0],
            vec![1, 0],
            vec![0.5, 0.6],
            2,
            1,
            &config,
        );

        assert!(result.is_err());
    }
}
