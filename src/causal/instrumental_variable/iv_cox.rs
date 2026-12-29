#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]

pub struct IVCoxConfig {
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub tol: f64,
    #[pyo3(get, set)]
    pub two_stage: bool,
    #[pyo3(get, set)]
    pub robust_variance: bool,
}

#[pymethods]
impl IVCoxConfig {
    #[new]
    #[pyo3(signature = (max_iter=100, tol=1e-6, two_stage=true, robust_variance=true))]
    pub fn new(max_iter: usize, tol: f64, two_stage: bool, robust_variance: bool) -> Self {
        IVCoxConfig {
            max_iter,
            tol,
            two_stage,
            robust_variance,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct IVCoxResult {
    #[pyo3(get)]
    pub treatment_coef: f64,
    #[pyo3(get)]
    pub treatment_se: f64,
    #[pyo3(get)]
    pub treatment_z: f64,
    #[pyo3(get)]
    pub treatment_pvalue: f64,
    #[pyo3(get)]
    pub covariate_coef: Vec<f64>,
    #[pyo3(get)]
    pub covariate_se: Vec<f64>,
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[pyo3(get)]
    pub first_stage_f: f64,
    #[pyo3(get)]
    pub first_stage_r2: f64,
    #[pyo3(get)]
    pub weak_instrument_test: f64,
    #[pyo3(get)]
    pub sargan_test: f64,
    #[pyo3(get)]
    pub sargan_pvalue: f64,
    #[pyo3(get)]
    pub n_iter: usize,
    #[pyo3(get)]
    pub converged: bool,
}

#[pyfunction]
#[pyo3(signature = (time, event, treatment, instruments, covariates, config))]
pub fn iv_cox(
    time: Vec<f64>,
    event: Vec<i32>,
    treatment: Vec<f64>,
    instruments: Vec<f64>,
    covariates: Vec<f64>,
    config: &IVCoxConfig,
) -> PyResult<IVCoxResult> {
    let n = time.len();
    if event.len() != n || treatment.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All input vectors must have the same length",
        ));
    }

    let n_instruments = if instruments.is_empty() {
        0
    } else {
        instruments.len() / n
    };

    let p_cov = if covariates.is_empty() {
        0
    } else {
        covariates.len() / n
    };

    if n_instruments == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "At least one instrument is required",
        ));
    }

    let config = config.clone();

    Ok(crate::causal::detach_gil(move || {
        let inv_n = 1.0 / n as f64;
        let treatment_sum: f64 = treatment.iter().sum();
        let treatment_mean = treatment_sum * inv_n;
        let treatment_var: f64 = treatment
            .iter()
            .map(|&t| (t - treatment_mean).powi(2))
            .sum::<f64>()
            * inv_n;

        // First-stage diagonal normal equations computed in a single O(n * (n_inst + p_cov)) pass.
        let n_first = n_instruments + p_cov + 1;
        let mut xtx_diag = vec![0.0; n_first];
        let mut xty = vec![0.0; n_first];
        xtx_diag[0] = n as f64;
        xty[0] = treatment_sum;

        for i in 0..n {
            let ti = treatment[i];
            let inst_row = &instruments[i * n_instruments..(i + 1) * n_instruments];
            for k in 0..n_instruments {
                let z = inst_row[k];
                xtx_diag[1 + k] += z * z;
                xty[1 + k] += z * ti;
            }
            if p_cov > 0 {
                let cov_row = &covariates[i * p_cov..(i + 1) * p_cov];
                for k in 0..p_cov {
                    let c = cov_row[k];
                    xtx_diag[1 + n_instruments + k] += c * c;
                    xty[1 + n_instruments + k] += c * ti;
                }
            }
        }

        let mut first_stage_coef = vec![0.0; n_first];
        for j in 0..n_first {
            if xtx_diag[j].abs() > crate::constants::DIVISION_FLOOR {
                first_stage_coef[j] = xty[j] / xtx_diag[j];
            }
        }

        let inst_coefs = &first_stage_coef[1..1 + n_instruments];
        let cov_coefs = &first_stage_coef[1 + n_instruments..];
        let intercept = first_stage_coef[0];

        let mut fitted_treatment = Vec::with_capacity(n);
        let mut fitted_sum = 0.0;
        let mut residual_sq_sum = 0.0;
        for i in 0..n {
            let mut pred = intercept;
            let inst_row = &instruments[i * n_instruments..(i + 1) * n_instruments];
            for k in 0..n_instruments {
                pred += inst_coefs[k] * inst_row[k];
            }
            if p_cov > 0 {
                let cov_row = &covariates[i * p_cov..(i + 1) * p_cov];
                for k in 0..p_cov {
                    pred += cov_coefs[k] * cov_row[k];
                }
            }
            fitted_treatment.push(pred);
            fitted_sum += pred;
            let r = treatment[i] - pred;
            residual_sq_sum += r * r;
        }

        let fitted_mean = fitted_sum * inv_n;
        let fitted_var: f64 = fitted_treatment
            .iter()
            .map(|&f| (f - fitted_mean).powi(2))
            .sum::<f64>()
            * inv_n;
        let residual_var = residual_sq_sum * inv_n;

        let first_stage_r2 = if treatment_var > crate::constants::DIVISION_FLOOR {
            (1.0 - residual_var / treatment_var).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let first_stage_f = if residual_var > crate::constants::DIVISION_FLOOR {
            (fitted_var / residual_var) * (n - n_instruments - p_cov - 1) as f64
                / n_instruments as f64
        } else {
            0.0
        };

        let treatment_for_cox: &[f64] = if config.two_stage {
            &fitted_treatment
        } else {
            &treatment
        };

        let mut sorted_indices: Vec<usize> = (0..n).collect();
        sorted_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

        let mut last_event = 0usize;
        let mut any_event = false;
        for (pos, &idx) in sorted_indices.iter().enumerate() {
            if event[idx] == 1 {
                last_event = pos;
                any_event = true;
            }
        }
        let n_active = if any_event { last_event + 1 } else { 0 };

        let mut treat_sorted = Vec::with_capacity(n_active);
        let mut event_sorted = Vec::with_capacity(n_active);
        let mut cov_sorted = Vec::with_capacity(n_active * p_cov);
        for &idx in &sorted_indices[..n_active] {
            treat_sorted.push(treatment_for_cox[idx]);
            event_sorted.push(event[idx]);
            if p_cov > 0 {
                cov_sorted.extend_from_slice(&covariates[idx * p_cov..(idx + 1) * p_cov]);
            }
        }

        let mut beta_treatment = 0.0;
        let mut beta_cov = vec![0.0; p_cov];
        let mut converged = false;
        let mut n_iter = 0;
        let mut final_hessian_treatment: f64 = 0.0;
        let mut final_hessian_cov: Vec<f64> = vec![0.0; p_cov];

        let mut gradient_cov = vec![0.0; p_cov];
        let mut hessian_cov = vec![0.0; p_cov];
        let mut weighted_cov = vec![0.0; p_cov];
        let mut weighted_cov_sq = vec![0.0; p_cov];

        for iter in 0..config.max_iter {
            n_iter = iter + 1;

            let mut gradient_treatment = 0.0;
            let mut hessian_treatment: f64 = 0.0;
            gradient_cov.fill(0.0);
            hessian_cov.fill(0.0);

            let mut risk_sum = 0.0;
            let mut weighted_treatment = 0.0;
            let mut weighted_treatment_sq = 0.0;
            weighted_cov.fill(0.0);
            weighted_cov_sq.fill(0.0);

            for pos in 0..n_active {
                let ti = treat_sorted[pos];
                let mut e = beta_treatment * ti;
                if p_cov > 0 {
                    let row = &cov_sorted[pos * p_cov..(pos + 1) * p_cov];
                    for k in 0..p_cov {
                        e += beta_cov[k] * row[k];
                    }
                }
                let exp_e = e.clamp(-700.0, 700.0).exp();
                risk_sum += exp_e;
                let wt = exp_e * ti;
                weighted_treatment += wt;
                weighted_treatment_sq += wt * ti;

                if p_cov > 0 {
                    let row = &cov_sorted[pos * p_cov..(pos + 1) * p_cov];
                    for k in 0..p_cov {
                        let ck = row[k];
                        let wc = exp_e * ck;
                        weighted_cov[k] += wc;
                        weighted_cov_sq[k] += wc * ck;
                    }
                }

                if event_sorted[pos] == 1 && risk_sum > 0.0 {
                    let inv_risk = 1.0 / risk_sum;
                    let treatment_bar = weighted_treatment * inv_risk;
                    let treatment_sq_bar = weighted_treatment_sq * inv_risk;

                    gradient_treatment += ti - treatment_bar;
                    hessian_treatment += treatment_sq_bar - treatment_bar * treatment_bar;

                    if p_cov > 0 {
                        let row = &cov_sorted[pos * p_cov..(pos + 1) * p_cov];
                        for k in 0..p_cov {
                            let cov_bar = weighted_cov[k] * inv_risk;
                            let cov_sq_bar = weighted_cov_sq[k] * inv_risk;
                            gradient_cov[k] += row[k] - cov_bar;
                            hessian_cov[k] += cov_sq_bar - cov_bar * cov_bar;
                        }
                    }
                }
            }

            let old_beta = beta_treatment;

            if hessian_treatment.abs() > crate::constants::DIVISION_FLOOR {
                beta_treatment += gradient_treatment / hessian_treatment;
                beta_treatment = beta_treatment.clamp(-10.0, 10.0);
            }

            for k in 0..p_cov {
                if hessian_cov[k].abs() > crate::constants::DIVISION_FLOOR {
                    beta_cov[k] += gradient_cov[k] / hessian_cov[k];
                    beta_cov[k] = beta_cov[k].clamp(-10.0, 10.0);
                }
            }

            final_hessian_treatment = hessian_treatment;
            final_hessian_cov.copy_from_slice(&hessian_cov);

            if (beta_treatment - old_beta).abs() < config.tol {
                converged = true;
                break;
            }
        }

        let treatment_se = if final_hessian_treatment > crate::constants::DIVISION_FLOOR {
            (1.0 / final_hessian_treatment).sqrt()
        } else {
            f64::INFINITY
        };

        let treatment_z =
            if treatment_se > crate::constants::DIVISION_FLOOR && treatment_se.is_finite() {
                beta_treatment / treatment_se
            } else {
                0.0
            };

        let treatment_pvalue = 2.0 * normal_sf(treatment_z.abs());

        let covariate_se: Vec<f64> = final_hessian_cov
            .iter()
            .map(|&h| {
                if h > crate::constants::DIVISION_FLOOR {
                    (1.0 / h).sqrt()
                } else {
                    f64::INFINITY
                }
            })
            .collect();

        let mut log_likelihood = 0.0;
        let mut risk_sum = 0.0;
        for pos in 0..n_active {
            let mut e = beta_treatment * treat_sorted[pos];
            if p_cov > 0 {
                let row = &cov_sorted[pos * p_cov..(pos + 1) * p_cov];
                for k in 0..p_cov {
                    e += beta_cov[k] * row[k];
                }
            }
            risk_sum += e.exp();
            if event_sorted[pos] == 1 && risk_sum > 0.0 {
                log_likelihood += e - risk_sum.ln();
            }
        }

        let weak_instrument_test = first_stage_f;

        let sargan_test = if n_instruments > 1 {
            let mut r_sum_sq = 0.0;
            for i in 0..n {
                let r = treatment[i] - fitted_treatment[i];
                let r2 = r * r;
                let inst_row = &instruments[i * n_instruments..(i + 1) * n_instruments];
                for &z in inst_row {
                    r_sum_sq += r2 * z * z;
                }
            }

            let sigma_sq = residual_var;
            if sigma_sq > crate::constants::DIVISION_FLOOR {
                r_sum_sq / sigma_sq
            } else {
                0.0
            }
        } else {
            0.0
        };

        let sargan_pvalue = if n_instruments > 1 {
            1.0 - chi2_cdf(sargan_test, (n_instruments - 1) as f64)
        } else {
            1.0
        };

        IVCoxResult {
            treatment_coef: beta_treatment,
            treatment_se,
            treatment_z,
            treatment_pvalue,
            covariate_coef: beta_cov,
            covariate_se,
            log_likelihood,
            first_stage_f,
            first_stage_r2,
            weak_instrument_test,
            sargan_test,
            sargan_pvalue,
            n_iter,
            converged,
        }
    }))
}
