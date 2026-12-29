#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct GEstimationConfig {
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub tol: f64,
    #[pyo3(get, set)]
    pub model_type: String,
}

#[pymethods]
impl GEstimationConfig {
    #[new]
    #[pyo3(signature = (max_iter=100, tol=1e-6, model_type="aft"))]
    pub fn new(max_iter: usize, tol: f64, model_type: &str) -> Self {
        GEstimationConfig {
            max_iter,
            tol,
            model_type: model_type.to_string(),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct GEstimationResult {
    #[pyo3(get)]
    pub psi: Vec<f64>,
    #[pyo3(get)]
    pub se: Vec<f64>,
    #[pyo3(get)]
    pub z_scores: Vec<f64>,
    #[pyo3(get)]
    pub p_values: Vec<f64>,
    #[pyo3(get)]
    pub counterfactual_times: Vec<f64>,
    #[pyo3(get)]
    pub treatment_effect_ratio: f64,
    #[pyo3(get)]
    pub n_iter: usize,
    #[pyo3(get)]
    pub converged: bool,
}

#[pyfunction]
#[pyo3(signature = (time, event, treatment, covariates, config))]
pub fn g_estimation_aft(
    time: Vec<f64>,
    event: Vec<i32>,
    treatment: Vec<f64>,
    covariates: Vec<f64>,
    config: &GEstimationConfig,
) -> PyResult<GEstimationResult> {
    let n = time.len();
    if event.len() != n || treatment.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All input vectors must have the same length",
        ));
    }

    let config = config.clone();

    Ok(crate::causal::detach_gil(move || {
        let p_cov = if covariates.is_empty() {
            0
        } else {
            covariates.len() / n
        };

        let n_params = 1 + p_cov;
        let mut psi = vec![0.0; n_params];

        // Precompute treatment[i] * covariates[i, k] once.
        let mut tc = Vec::with_capacity(n * p_cov);
        if p_cov > 0 {
            for i in 0..n {
                let ti = treatment[i];
                let row = &covariates[i * p_cov..(i + 1) * p_cov];
                for &c in row {
                    tc.push(ti * c);
                }
            }
        }

        let mut converged = false;
        let mut n_iter = 0;

        let mut counterfactual_times = vec![0.0; n];
        let mut sorted_indices: Vec<usize> = (0..n).collect();
        let mut gradient = vec![0.0; n_params];
        let mut hessian_diag = vec![0.0; n_params];
        let mut weighted_a = vec![0.0; n_params];
        let mut weighted_aa = vec![0.0; n_params];

        for iter in 0..config.max_iter {
            n_iter = iter + 1;

            for i in 0..n {
                let mut effect = psi[0] * treatment[i];
                if p_cov > 0 {
                    let row = &tc[i * p_cov..(i + 1) * p_cov];
                    for k in 0..p_cov {
                        effect += psi[1 + k] * row[k];
                    }
                }
                counterfactual_times[i] = time[i] * (-effect).exp();
            }

            for (pos, idx) in sorted_indices.iter_mut().enumerate() {
                *idx = pos;
            }
            sorted_indices
                .sort_by(|&a, &b| counterfactual_times[b].total_cmp(&counterfactual_times[a]));

            gradient.fill(0.0);
            hessian_diag.fill(0.0);
            weighted_a.fill(0.0);
            weighted_aa.fill(0.0);

            let mut risk_sum = 0.0;

            for &i in &sorted_indices {
                risk_sum += 1.0;

                let ti = treatment[i];
                weighted_a[0] += ti;
                weighted_aa[0] += ti * ti;

                if p_cov > 0 {
                    let row = &tc[i * p_cov..(i + 1) * p_cov];
                    for k in 0..p_cov {
                        let term = row[k];
                        weighted_a[1 + k] += term;
                        weighted_aa[1 + k] += term * term;
                    }
                }

                if event[i] == 1 && risk_sum > 0.0 {
                    let inv_risk = 1.0 / risk_sum;
                    let a0_bar = weighted_a[0] * inv_risk;
                    gradient[0] += ti - a0_bar;
                    hessian_diag[0] += weighted_aa[0] * inv_risk - a0_bar * a0_bar;

                    if p_cov > 0 {
                        let row = &tc[i * p_cov..(i + 1) * p_cov];
                        for k in 0..p_cov {
                            let term = row[k];
                            let term_bar = weighted_a[1 + k] * inv_risk;
                            let term_sq_bar = weighted_aa[1 + k] * inv_risk;
                            gradient[1 + k] += term - term_bar;
                            hessian_diag[1 + k] += term_sq_bar - term_bar * term_bar;
                        }
                    }
                }
            }

            let mut max_change = 0.0_f64;
            for j in 0..n_params {
                if hessian_diag[j].abs() > crate::constants::DIVISION_FLOOR {
                    let old_p = psi[j];
                    psi[j] = (old_p + gradient[j] / hessian_diag[j]).clamp(-10.0, 10.0);
                    max_change = max_change.max((psi[j] - old_p).abs());
                }
            }

            if max_change < config.tol {
                converged = true;
                break;
            }
        }

        let se: Vec<f64> = vec![0.1; n_params];

        let z_scores: Vec<f64> = psi
            .iter()
            .zip(se.iter())
            .map(|(&p, &s)| {
                if s > crate::constants::DIVISION_FLOOR {
                    p / s
                } else {
                    0.0
                }
            })
            .collect();

        let p_values: Vec<f64> = z_scores.iter().map(|&z| 2.0 * normal_sf(z.abs())).collect();

        for i in 0..n {
            let mut effect = psi[0] * treatment[i];
            if p_cov > 0 {
                let row = &tc[i * p_cov..(i + 1) * p_cov];
                for k in 0..p_cov {
                    effect += psi[1 + k] * row[k];
                }
            }
            counterfactual_times[i] = time[i] * (-effect).exp();
        }

        let treatment_effect_ratio = psi[0].exp();

        GEstimationResult {
            psi,
            se,
            z_scores,
            p_values,
            counterfactual_times,
            treatment_effect_ratio,
            n_iter,
            converged,
        }
    }))
}
