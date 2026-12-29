#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct BayesianModelAveragingConfig {
    #[pyo3(get, set)]
    pub n_iter: usize,
    #[pyo3(get, set)]
    pub burnin: usize,
    #[pyo3(get, set)]
    pub prior_inclusion_prob: f64,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl BayesianModelAveragingConfig {
    #[new]
    #[pyo3(signature = (n_iter=2000, burnin=1000, prior_inclusion_prob=0.5, seed=None))]
    pub fn new(n_iter: usize, burnin: usize, prior_inclusion_prob: f64, seed: Option<u64>) -> Self {
        BayesianModelAveragingConfig {
            n_iter,
            burnin,
            prior_inclusion_prob,
            seed,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct BayesianModelAveragingResult {
    #[pyo3(get)]
    pub posterior_inclusion_prob: Vec<f64>,
    #[pyo3(get)]
    pub posterior_mean_coef: Vec<f64>,
    #[pyo3(get)]
    pub posterior_sd_coef: Vec<f64>,
    #[pyo3(get)]
    pub model_posterior_probs: Vec<f64>,
    #[pyo3(get)]
    pub best_model_indices: Vec<usize>,
    #[pyo3(get)]
    pub bayes_factor_vs_null: Vec<f64>,
    #[pyo3(get)]
    pub n_models_visited: usize,
    #[pyo3(get)]
    pub n_vars: usize,
}

#[pyfunction]
#[pyo3(signature = (time, event, covariates, n_covariates, config))]
pub fn bayesian_model_averaging_cox(
    time: Vec<f64>,
    event: Vec<i32>,
    covariates: Vec<f64>,
    n_covariates: usize,
    config: &BayesianModelAveragingConfig,
) -> PyResult<BayesianModelAveragingResult> {
    let n = time.len();
    if event.len() != n || covariates.len() != n * n_covariates {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Input dimensions mismatch",
        ));
    }

    let config = config.clone();

    Ok(crate::bayesian::detach_gil(move || {
        let mut rng = match config.seed {
            Some(s) => crate::internal::rng::Rng::with_seed(s),
            None => crate::internal::rng::Rng::new(),
        };

        let data = SortedCoxData::new(&time, &event, &covariates, n_covariates);
        let n_active = data.n_active;
        let mut eta_full = vec![0.0; n_active];
        let mut exp_eta_full = vec![1.0; n_active];
        let mut eta_inc = vec![0.0; n_active];

        let mut included = vec![true; n_covariates];
        let mut beta = vec![0.0; n_covariates];

        let mut inclusion_counts = vec![0usize; n_covariates];
        let mut beta_sum = vec![0.0; n_covariates];
        let mut beta_sq_sum = vec![0.0; n_covariates];
        let mut model_counts: std::collections::HashMap<Vec<bool>, usize> =
            std::collections::HashMap::new();

        let log_prior_add =
            (config.prior_inclusion_prob / (1.0 - config.prior_inclusion_prob)).ln();
        let log_prior_drop =
            ((1.0 - config.prior_inclusion_prob) / config.prior_inclusion_prob).ln();

        let mut current_loglik = data.loglik_from_eta_and_exp(&eta_full, &exp_eta_full);

        for iter in 0..config.n_iter {
            if iter > 0 && iter % 256 == 0 {
                data.recompute_eta(&beta, &mut eta_full, &mut exp_eta_full);
                current_loglik = data.loglik_from_eta_and_exp(&eta_full, &exp_eta_full);
            }

            // At the start of each iteration, every `!included[j]` has `beta[j] == 0.0`,
            // so `eta_inc == eta_full` and `current_loglik` is already up to date.
            eta_inc.copy_from_slice(&eta_full);

            for j in 0..n_covariates {
                let proposed = !included[j];
                let bj = beta[j];
                let delta = if bj == 0.0 {
                    0.0
                } else if proposed {
                    bj
                } else {
                    -bj
                };

                let proposed_loglik = if delta == 0.0 {
                    current_loglik
                } else {
                    data.loglik_with_delta(&eta_inc, j, delta)
                };

                let log_prior_ratio = if proposed {
                    log_prior_add
                } else {
                    log_prior_drop
                };
                let log_accept = proposed_loglik - current_loglik + log_prior_ratio;

                if log_accept > 0.0 || rng.f64() < log_accept.exp() {
                    included[j] = proposed;
                    if delta != 0.0 {
                        let x_j = data.col(j);
                        for pos in 0..n_active {
                            eta_inc[pos] += delta * x_j[pos];
                        }
                        current_loglik = proposed_loglik;
                    }
                }
            }

            // Update active coefficients using full `beta` (matching original semantics where
            // newly excluded variables are zeroed after the active-variable update loop).
            for j in 0..n_covariates {
                if !included[j] {
                    continue;
                }
                let (grad, hess) = data.grad_hess_single(&exp_eta_full, j);
                if hess.abs() > 1e-10 {
                    let prior_var = 10.0;
                    let posterior_var = 1.0 / (hess.abs() + 1.0 / prior_var);
                    let b_j = beta[j];
                    let posterior_mean = posterior_var * (hess * b_j + grad);

                    let new_b = posterior_mean + sample_normal(&mut rng) * posterior_var.sqrt();
                    beta[j] = new_b;
                    data.update_eta(&mut eta_full, &mut exp_eta_full, j, new_b - b_j);
                }
            }

            // Zero out coefficients for excluded variables in batch, calling `exp` at most once.
            let mut any_zeroed = false;
            for j in 0..n_covariates {
                if !included[j] && beta[j] != 0.0 {
                    let old_b = beta[j];
                    beta[j] = 0.0;
                    let x_j = data.col(j);
                    for pos in 0..n_active {
                        eta_full[pos] -= old_b * x_j[pos];
                    }
                    any_zeroed = true;
                }
            }
            if any_zeroed {
                for pos in 0..n_active {
                    exp_eta_full[pos] = eta_full[pos].clamp(-500.0, 500.0).exp();
                }
            }

            current_loglik = data.loglik_from_eta_and_exp(&eta_full, &exp_eta_full);

            if iter >= config.burnin {
                for j in 0..n_covariates {
                    if included[j] {
                        inclusion_counts[j] += 1;
                    }
                    let bj = beta[j];
                    beta_sum[j] += bj;
                    beta_sq_sum[j] += bj * bj;
                }
                if let Some(cnt) = model_counts.get_mut(&included) {
                    *cnt += 1;
                } else {
                    model_counts.insert(included.clone(), 1);
                }
            }
        }

        let n_post = (config.n_iter - config.burnin) as f64;
        let inv_n_post = 1.0 / n_post;

        let posterior_inclusion_prob: Vec<f64> = inclusion_counts
            .iter()
            .map(|&c| c as f64 * inv_n_post)
            .collect();

        let posterior_mean_coef: Vec<f64> = beta_sum.iter().map(|&s| s * inv_n_post).collect();

        let posterior_sd_coef: Vec<f64> = (0..n_covariates)
            .map(|j| {
                let mean = posterior_mean_coef[j];
                (beta_sq_sum[j] * inv_n_post - mean * mean).max(0.0).sqrt()
            })
            .collect();

        let total_model_counts: usize = model_counts.values().sum();
        let inv_total_models = 1.0 / total_model_counts as f64;
        let mut model_probs: Vec<(Vec<bool>, f64)> = model_counts
            .iter()
            .map(|(m, &c)| (m.clone(), c as f64 * inv_total_models))
            .collect();
        model_probs.sort_by(|a, b| b.1.total_cmp(&a.1));

        let best_model = if !model_probs.is_empty() {
            model_probs[0].0.clone()
        } else {
            vec![false; n_covariates]
        };

        let best_model_indices: Vec<usize> = (0..n_covariates).filter(|&j| best_model[j]).collect();

        let model_posterior_probs: Vec<f64> =
            model_probs.iter().take(10).map(|(_, p)| *p).collect();

        let prior_odds = config.prior_inclusion_prob / (1.0 - config.prior_inclusion_prob);
        let bayes_factor_vs_null: Vec<f64> = (0..n_covariates)
            .map(|j| {
                let pip = posterior_inclusion_prob[j];
                let posterior_odds = pip / (1.0 - pip + 1e-10);
                posterior_odds / prior_odds
            })
            .collect();

        BayesianModelAveragingResult {
            posterior_inclusion_prob,
            posterior_mean_coef,
            posterior_sd_coef,
            model_posterior_probs,
            best_model_indices,
            bayes_factor_vs_null,
            n_models_visited: model_counts.len(),
            n_vars: n_covariates,
        }
    }))
}
