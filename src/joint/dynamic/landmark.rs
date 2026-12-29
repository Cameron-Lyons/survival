#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SuperLandmarkResult {
    #[pyo3(get)]
    pub landmark_times: Vec<f64>,
    #[pyo3(get)]
    pub coefficients: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub std_errors: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub c_indices: Vec<f64>,
    #[pyo3(get)]
    pub brier_scores: Vec<f64>,
    #[pyo3(get)]
    pub n_at_risk: Vec<usize>,
    #[pyo3(get)]
    pub n_events: Vec<usize>,
    #[pyo3(get)]
    pub pooled_coef: Vec<f64>,
    #[pyo3(get)]
    pub pooled_se: Vec<f64>,
}

#[pyfunction]
#[pyo3(signature = (event_time, event_status, covariates, n_vars, landmark_times, horizon, max_iter=50))]
pub fn super_landmark_model(
    event_time: Vec<f64>,
    event_status: Vec<i32>,
    covariates: Vec<f64>,
    n_vars: usize,
    landmark_times: Vec<f64>,
    horizon: f64,
    max_iter: usize,
) -> PyResult<SuperLandmarkResult> {
    crate::joint::detach_gil(move || {
        let n_subjects = event_time.len();
        let n_landmarks = landmark_times.len();

        type LandmarkFitOutput = (Vec<f64>, Vec<f64>, f64, f64, usize, usize);
        let fit_one = |&lm: &f64| -> LandmarkFitOutput {
            let mut eligible: Vec<usize> =
                (0..n_subjects).filter(|&i| event_time[i] > lm).collect();
            let n_eligible = eligible.len();

            if n_eligible < 20 {
                return (
                    vec![0.0; n_vars],
                    vec![f64::INFINITY; n_vars],
                    0.5,
                    0.25,
                    n_eligible,
                    0,
                );
            }

            let cap = horizon - lm;
            eligible.sort_by(|&a, &b| {
                let ta = (event_time[a] - lm).min(cap);
                let tb = (event_time[b] - lm).min(cap);
                tb.total_cmp(&ta)
            });

            let mut lm_time = Vec::with_capacity(n_eligible);
            let mut lm_status = Vec::with_capacity(n_eligible);
            let mut lm_x = Vec::with_capacity(n_eligible * n_vars);
            let mut n_events_lm = 0usize;

            for &i in &eligible {
                lm_time.push((event_time[i] - lm).min(cap));
                let st = if event_time[i] <= horizon && event_status[i] == 1 {
                    n_events_lm += 1;
                    1
                } else {
                    0
                };
                lm_status.push(st);
                lm_x.extend_from_slice(&covariates[i * n_vars..(i + 1) * n_vars]);
            }

            let mut beta = vec![0.0; n_vars];
            let mut info_diag = vec![0.0; n_vars];
            let mut gradient = vec![0.0; n_vars];
            let mut hessian_diag = vec![0.0; n_vars];
            let mut weighted_x = vec![0.0; n_vars];
            let mut weighted_x_sq = vec![0.0; n_vars];

            for _ in 0..max_iter {
                gradient.fill(0.0);
                hessian_diag.fill(0.0);
                weighted_x.fill(0.0);
                weighted_x_sq.fill(0.0);

                let mut risk_sum = 0.0;

                for i in 0..n_eligible {
                    let row = &lm_x[i * n_vars..(i + 1) * n_vars];
                    let mut e = 0.0;
                    for j in 0..n_vars {
                        e += row[j] * beta[j];
                    }
                    let exp_e = e.clamp(-700.0, 700.0).exp();

                    risk_sum += exp_e;
                    for j in 0..n_vars {
                        let xij = row[j];
                        let wx = exp_e * xij;
                        weighted_x[j] += wx;
                        weighted_x_sq[j] += wx * xij;
                    }

                    if lm_status[i] == 1 && risk_sum > 0.0 {
                        let inv_risk = 1.0 / risk_sum;
                        for j in 0..n_vars {
                            let x_bar = weighted_x[j] * inv_risk;
                            let x_sq_bar = weighted_x_sq[j] * inv_risk;
                            gradient[j] += row[j] - x_bar;
                            hessian_diag[j] += x_sq_bar - x_bar * x_bar;
                        }
                    }
                }

                let mut max_delta = 0.0f64;
                for j in 0..n_vars {
                    if hessian_diag[j].abs() > 1e-10 {
                        let old = beta[j];
                        beta[j] = (old + gradient[j] / hessian_diag[j]).clamp(-10.0, 10.0);
                        max_delta = max_delta.max((beta[j] - old).abs());
                    }
                    info_diag[j] = hessian_diag[j];
                }

                if max_delta < 1e-12 {
                    break;
                }
            }

            let std_errs: Vec<f64> = info_diag
                .iter()
                .map(|&info| {
                    if info > 1e-10 {
                        (1.0 / info).sqrt()
                    } else {
                        f64::INFINITY
                    }
                })
                .collect();

            let mut risk_scores = Vec::with_capacity(n_eligible);
            let mut brier = 0.0;
            for i in 0..n_eligible {
                let row = &lm_x[i * n_vars..(i + 1) * n_vars];
                let mut eta = 0.0;
                for j in 0..n_vars {
                    eta += row[j] * beta[j];
                }
                risk_scores.push(eta);
                let pred_surv = (-eta.exp() * 0.1).exp();
                let outcome = if lm_status[i] == 1 { 0.0 } else { 1.0 };
                let diff = pred_surv - outcome;
                brier += diff * diff;
            }

            let c_idx = concordance_index_with_horizon(&risk_scores, &lm_time, &lm_status, None);
            let brier_score = if n_eligible > 0 {
                brier / n_eligible as f64
            } else {
                0.25
            };

            (beta, std_errs, c_idx, brier_score, n_eligible, n_events_lm)
        };
        let lm_work = n_landmarks
            .saturating_mul(n_subjects)
            .saturating_mul(n_vars.max(1));
        let per_lm: Vec<LandmarkFitOutput> = if n_landmarks > 1 && lm_work >= 4_096 {
            landmark_times.par_iter().map(fit_one).collect()
        } else {
            landmark_times.iter().map(fit_one).collect()
        };

        let mut all_coefs = Vec::with_capacity(n_landmarks);
        let mut all_ses = Vec::with_capacity(n_landmarks);
        let mut c_indices = Vec::with_capacity(n_landmarks);
        let mut brier_scores = Vec::with_capacity(n_landmarks);
        let mut n_at_risk_vec = Vec::with_capacity(n_landmarks);
        let mut n_events_vec = Vec::with_capacity(n_landmarks);

        for (beta, ses, c_idx, brier, n_at_risk, n_events) in per_lm {
            all_coefs.push(beta);
            all_ses.push(ses);
            c_indices.push(c_idx);
            brier_scores.push(brier);
            n_at_risk_vec.push(n_at_risk);
            n_events_vec.push(n_events);
        }

        let mut pooled_coef = vec![0.0; n_vars];
        let mut pooled_weights = vec![0.0; n_vars];

        for lm_idx in 0..n_landmarks {
            for j in 0..n_vars {
                let se = all_ses[lm_idx][j];
                if se.is_finite() && se > 1e-10 {
                    let weight = 1.0 / (se * se);
                    pooled_coef[j] += weight * all_coefs[lm_idx][j];
                    pooled_weights[j] += weight;
                }
            }
        }

        for j in 0..n_vars {
            if pooled_weights[j] > 0.0 {
                pooled_coef[j] /= pooled_weights[j];
            }
        }

        let pooled_se: Vec<f64> = pooled_weights
            .iter()
            .map(|&w| {
                if w > 0.0 {
                    (1.0 / w).sqrt()
                } else {
                    f64::INFINITY
                }
            })
            .collect();

        Ok(SuperLandmarkResult {
            landmark_times,
            coefficients: all_coefs,
            std_errors: all_ses,
            c_indices,
            brier_scores,
            n_at_risk: n_at_risk_vec,
            n_events: n_events_vec,
            pooled_coef,
            pooled_se,
        })
    })
}
