#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SpikeSlabConfig {
    #[pyo3(get, set)]
    pub spike_var: f64,
    #[pyo3(get, set)]
    pub slab_var: f64,
    #[pyo3(get, set)]
    pub prior_inclusion: f64,
    #[pyo3(get, set)]
    pub n_iter: usize,
    #[pyo3(get, set)]
    pub burnin: usize,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl SpikeSlabConfig {
    #[new]
    #[pyo3(signature = (spike_var=0.001, slab_var=10.0, prior_inclusion=0.5, n_iter=2000, burnin=1000, seed=None))]
    pub fn new(
        spike_var: f64,
        slab_var: f64,
        prior_inclusion: f64,
        n_iter: usize,
        burnin: usize,
        seed: Option<u64>,
    ) -> Self {
        SpikeSlabConfig {
            spike_var,
            slab_var,
            prior_inclusion,
            n_iter,
            burnin,
            seed,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SpikeSlabResult {
    #[pyo3(get)]
    pub posterior_inclusion_prob: Vec<f64>,
    #[pyo3(get)]
    pub posterior_mean: Vec<f64>,
    #[pyo3(get)]
    pub posterior_sd: Vec<f64>,
    #[pyo3(get)]
    pub credible_lower: Vec<f64>,
    #[pyo3(get)]
    pub credible_upper: Vec<f64>,
    #[pyo3(get)]
    pub selected_variables: Vec<usize>,
    #[pyo3(get)]
    pub n_selected: usize,
    #[pyo3(get)]
    pub log_marginal_likelihood: f64,
}

#[pyfunction]
#[pyo3(signature = (time, event, covariates, n_covariates, config))]
pub fn spike_slab_cox(
    time: Vec<f64>,
    event: Vec<i32>,
    covariates: Vec<f64>,
    n_covariates: usize,
    config: &SpikeSlabConfig,
) -> PyResult<SpikeSlabResult> {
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
        let mut eta_raw = vec![0.0; n_active];
        let mut exp_eta = vec![1.0; n_active];
        let mut scratch_eta = vec![0.0; n_active];

        let mut gamma = vec![false; n_covariates];
        let mut beta = vec![0.0; n_covariates];

        let n_post_cap = config.n_iter.saturating_sub(config.burnin);
        let mut inclusion_counts = vec![0usize; n_covariates];
        // Column-major sample storage for cache-friendly posterior summary computation.
        let mut beta_samples_col = vec![Vec::with_capacity(n_post_cap); n_covariates];
        let mut log_marg_lik_sum = 0.0;
        let mut n_marg_samples = 0;

        let inv_spike = 1.0 / config.spike_var;
        let inv_slab = 1.0 / config.slab_var;
        let half_log_spike = 0.5 * config.spike_var.ln();
        let half_log_slab = 0.5 * config.slab_var.ln();
        let log_prior_ratio = (config.prior_inclusion / (1.0 - config.prior_inclusion)).ln();

        for iter in 0..config.n_iter {
            if iter > 0 && iter % 256 == 0 {
                data.recompute_eta(&beta, &mut eta_raw, &mut exp_eta);
            }

            for j in 0..n_covariates {
                let (grad, hess) = data.grad_hess_single(&exp_eta, j);

                let b_j = beta[j];
                let b_sq = b_j * b_j;
                let log_lik_spike = -0.5 * b_sq * inv_spike - half_log_spike;
                let log_lik_slab = -0.5 * b_sq * inv_slab - half_log_slab;
                let log_bf = log_lik_slab - log_lik_spike;

                let prob_gamma_1 = 1.0 / (1.0 + (-log_prior_ratio - log_bf).exp());
                gamma[j] = rng.f64() < prob_gamma_1;

                let inv_prior_var = if gamma[j] { inv_slab } else { inv_spike };
                let posterior_var = 1.0 / (hess.abs() + inv_prior_var);
                let posterior_mean = posterior_var * (hess * b_j + grad);

                let new_b = posterior_mean + sample_normal(&mut rng) * posterior_var.sqrt();
                beta[j] = new_b;
                data.update_eta(&mut eta_raw, &mut exp_eta, j, new_b - b_j);
            }

            if iter >= config.burnin {
                for j in 0..n_covariates {
                    if gamma[j] {
                        inclusion_counts[j] += 1;
                    }
                    beta_samples_col[j].push(beta[j]);
                }

                let log_lik = data.loglik_masked(&beta, &gamma, &mut scratch_eta);
                log_marg_lik_sum += log_lik;
                n_marg_samples += 1;
            }
        }

        let n_post = (config.n_iter - config.burnin) as f64;
        let inv_n_post = 1.0 / n_post;
        let lower_idx = (0.025 * n_post) as usize;
        let upper_idx = (0.975 * n_post) as usize;

        let posterior_inclusion_prob: Vec<f64> = inclusion_counts
            .iter()
            .map(|&c| c as f64 * inv_n_post)
            .collect();

        let mut posterior_mean = Vec::with_capacity(n_covariates);
        let mut posterior_sd = Vec::with_capacity(n_covariates);
        let mut credible_lower = Vec::with_capacity(n_covariates);
        let mut credible_upper = Vec::with_capacity(n_covariates);

        for vals in &mut beta_samples_col {
            let mean = vals.iter().sum::<f64>() * inv_n_post;
            let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() * inv_n_post;
            let (lo, hi) = quantiles_two(vals, lower_idx, upper_idx);
            posterior_mean.push(mean);
            posterior_sd.push(var.sqrt());
            credible_lower.push(lo);
            credible_upper.push(hi);
        }

        let selected_variables: Vec<usize> = (0..n_covariates)
            .filter(|&j| posterior_inclusion_prob[j] > 0.5)
            .collect();

        let log_marginal_likelihood = if n_marg_samples > 0 {
            log_marg_lik_sum / n_marg_samples as f64
        } else {
            0.0
        };

        let n_selected = selected_variables.len();
        SpikeSlabResult {
            posterior_inclusion_prob,
            posterior_mean,
            posterior_sd,
            credible_lower,
            credible_upper,
            selected_variables,
            n_selected,
            log_marginal_likelihood,
        }
    }))
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct HorseshoeConfig {
    #[pyo3(get, set)]
    pub tau_global: f64,
    #[pyo3(get, set)]
    pub n_iter: usize,
    #[pyo3(get, set)]
    pub burnin: usize,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl HorseshoeConfig {
    #[new]
    #[pyo3(signature = (tau_global=1.0, n_iter=2000, burnin=1000, seed=None))]
    pub fn new(tau_global: f64, n_iter: usize, burnin: usize, seed: Option<u64>) -> Self {
        HorseshoeConfig {
            tau_global,
            n_iter,
            burnin,
            seed,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct HorseshoeResult {
    #[pyo3(get)]
    pub posterior_mean: Vec<f64>,
    #[pyo3(get)]
    pub posterior_sd: Vec<f64>,
    #[pyo3(get)]
    pub credible_lower: Vec<f64>,
    #[pyo3(get)]
    pub credible_upper: Vec<f64>,
    #[pyo3(get)]
    pub shrinkage_factors: Vec<f64>,
    #[pyo3(get)]
    pub local_scales: Vec<f64>,
    #[pyo3(get)]
    pub global_scale: f64,
    #[pyo3(get)]
    pub effective_df: f64,
}

#[pyfunction]
#[pyo3(signature = (time, event, covariates, n_covariates, config))]
pub fn horseshoe_cox(
    time: Vec<f64>,
    event: Vec<i32>,
    covariates: Vec<f64>,
    n_covariates: usize,
    config: &HorseshoeConfig,
) -> PyResult<HorseshoeResult> {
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
        let mut eta_raw = vec![0.0; n_active];
        let mut exp_eta = vec![1.0; n_active];

        let mut beta: Vec<f64> = vec![0.0; n_covariates];
        let mut lambda: Vec<f64> = vec![1.0; n_covariates];
        let mut nu: Vec<f64> = vec![1.0; n_covariates];
        let mut tau: f64 = config.tau_global;
        let mut xi: f64 = 1.0;

        let n_post_cap = config.n_iter.saturating_sub(config.burnin);
        let mut beta_samples_col = vec![Vec::with_capacity(n_post_cap); n_covariates];
        let mut tau_sum = 0.0;
        let mut lambda_sums = vec![0.0; n_covariates];
        let mut shrinkage_sums = vec![0.0; n_covariates];
        let mut n_post_count = 0usize;

        for iter in 0..config.n_iter {
            if iter > 0 && iter % 256 == 0 {
                data.recompute_eta(&beta, &mut eta_raw, &mut exp_eta);
            }

            let tau_sq = tau * tau;
            for j in 0..n_covariates {
                let (grad, hess) = data.grad_hess_single(&exp_eta, j);

                let prior_var = tau_sq * lambda[j] * lambda[j];
                let posterior_var = 1.0 / (hess.abs() + 1.0 / prior_var);
                let b_j = beta[j];
                let posterior_mean = posterior_var * (hess * b_j + grad);

                let new_b = posterior_mean + sample_normal(&mut rng) * posterior_var.sqrt();
                beta[j] = new_b;
                data.update_eta(&mut eta_raw, &mut exp_eta, j, new_b - b_j);
            }

            let two_tau_sq = 2.0 * tau_sq;
            let mut sum_b2_l2 = 0.0;
            for j in 0..n_covariates {
                let b_sq = beta[j] * beta[j];
                let rate = 1.0 / nu[j] + b_sq / two_tau_sq;
                let lambda_sq_inv = sample_gamma(&mut rng, 1.0, 1.0 / rate);
                let lam = (1.0 / lambda_sq_inv).sqrt().max(1e-10);
                lambda[j] = lam;

                let lam_sq = lam * lam;
                let rate_nu = 1.0 + 1.0 / lam_sq;
                nu[j] = 1.0 / sample_gamma(&mut rng, 1.0, 1.0 / rate_nu).max(1e-10);
                sum_b2_l2 += b_sq / lam_sq;
            }

            let rate_tau = 1.0 / xi + sum_b2_l2 * 0.5;
            let tau_sq_inv =
                sample_gamma(&mut rng, (n_covariates as f64 + 1.0) * 0.5, 1.0 / rate_tau);
            tau = (1.0 / tau_sq_inv).sqrt().max(1e-10);

            let rate_xi = 1.0 + 1.0 / (tau * tau);
            xi = 1.0 / sample_gamma(&mut rng, 1.0, 1.0 / rate_xi).max(1e-10);

            if iter >= config.burnin {
                n_post_count += 1;
                tau_sum += tau;
                let t2 = tau * tau;
                for j in 0..n_covariates {
                    beta_samples_col[j].push(beta[j]);
                    lambda_sums[j] += lambda[j];
                    let s = t2 * (lambda[j] * lambda[j]);
                    shrinkage_sums[j] += if s.is_infinite() { 1.0 } else { s / (1.0 + s) };
                }
            }
        }

        let n_post = n_post_count as f64;
        let inv_n_post = 1.0 / n_post;
        let lower_idx = (0.025 * n_post) as usize;
        let upper_idx = (0.975 * n_post) as usize;

        let mut posterior_mean = Vec::with_capacity(n_covariates);
        let mut posterior_sd = Vec::with_capacity(n_covariates);
        let mut credible_lower = Vec::with_capacity(n_covariates);
        let mut credible_upper = Vec::with_capacity(n_covariates);

        for vals in &mut beta_samples_col {
            let mean = vals.iter().sum::<f64>() * inv_n_post;
            let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() * inv_n_post;
            let (lo, hi) = quantiles_two(vals, lower_idx, upper_idx);
            posterior_mean.push(mean);
            posterior_sd.push(var.sqrt());
            credible_lower.push(lo);
            credible_upper.push(hi);
        }

        let global_scale = tau_sum * inv_n_post;
        let local_scales: Vec<f64> = lambda_sums.iter().map(|&s| s * inv_n_post).collect();
        let shrinkage_factors: Vec<f64> = shrinkage_sums.iter().map(|&s| s * inv_n_post).collect();
        let effective_df: f64 = shrinkage_factors.iter().sum();

        HorseshoeResult {
            posterior_mean,
            posterior_sd,
            credible_lower,
            credible_upper,
            shrinkage_factors,
            local_scales,
            global_scale,
            effective_df,
        }
    }))
}
