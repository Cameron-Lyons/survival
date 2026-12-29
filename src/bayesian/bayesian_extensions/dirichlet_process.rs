fn sample_gamma(rng: &mut crate::internal::rng::Rng, shape: f64, scale: f64) -> f64 {
    if shape < 1.0 {
        let u = rng.f64();
        return sample_gamma(rng, shape + 1.0, scale) * u.powf(1.0 / shape);
    }

    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();

    loop {
        let x = sample_normal(rng);
        let v = (1.0 + c * x).powi(3);

        if v > 0.0 {
            let u = rng.f64();
            if u < 1.0 - 0.0331 * x.powi(4) {
                return d * v * scale;
            }
            if u.ln() < 0.5 * x.powi(2) + d * (1.0 - v + v.ln()) {
                return d * v * scale;
            }
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct DirichletProcessConfig {
    #[pyo3(get, set)]
    pub concentration: f64,
    #[pyo3(get, set)]
    pub n_components: usize,
    #[pyo3(get, set)]
    pub n_iter: usize,
    #[pyo3(get, set)]
    pub burnin: usize,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl DirichletProcessConfig {
    #[new]
    #[pyo3(signature = (concentration=1.0, n_components=10, n_iter=1000, burnin=500, seed=None))]
    pub fn new(
        concentration: f64,
        n_components: usize,
        n_iter: usize,
        burnin: usize,
        seed: Option<u64>,
    ) -> Self {
        DirichletProcessConfig {
            concentration,
            n_components,
            n_iter,
            burnin,
            seed,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct DirichletProcessResult {
    #[pyo3(get)]
    pub cluster_assignments: Vec<usize>,
    #[pyo3(get)]
    pub cluster_sizes: Vec<usize>,
    #[pyo3(get)]
    pub cluster_survival: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub eval_times: Vec<f64>,
    #[pyo3(get)]
    pub posterior_mean_survival: Vec<f64>,
    #[pyo3(get)]
    pub posterior_lower: Vec<f64>,
    #[pyo3(get)]
    pub posterior_upper: Vec<f64>,
    #[pyo3(get)]
    pub n_clusters: usize,
    #[pyo3(get)]
    pub concentration_posterior: f64,
}

#[pyfunction]
#[pyo3(signature = (time, event, covariates, n_covariates, config))]
pub fn dirichlet_process_survival(
    time: Vec<f64>,
    event: Vec<i32>,
    covariates: Vec<f64>,
    n_covariates: usize,
    config: &DirichletProcessConfig,
) -> PyResult<DirichletProcessResult> {
    let n = time.len();
    if event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and event must have same length",
        ));
    }
    if covariates.len() != n * n_covariates {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates length must equal n_obs * n_covariates",
        ));
    }

    let config = config.clone();

    Ok(crate::bayesian::detach_gil(move || {
        let mut rng = match config.seed {
            Some(s) => crate::internal::rng::Rng::with_seed(s),
            None => crate::internal::rng::Rng::new(),
        };

        let max_time = time.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let n_grid = 50usize;
        let eval_times: Vec<f64> = (0..n_grid)
            .map(|i| (i as f64 + 1.0) / n_grid as f64 * max_time)
            .collect();
        let log_eval_times: Vec<f64> = eval_times
            .iter()
            .map(|&t| if t > 0.0 { t.ln() } else { f64::NEG_INFINITY })
            .collect();

        let k_base = config.n_components;
        let mut cluster_assignments = vec![0usize; n];
        let mut cluster_counts = vec![0usize; k_base + 1];
        for assignment in cluster_assignments.iter_mut().take(n) {
            let c = rng.usize(0..k_base);
            *assignment = c;
            cluster_counts[c] += 1;
        }

        let mut cluster_params: Vec<(f64, f64)> = (0..k_base).map(|_| (1.0, 1.0)).collect();

        // Precompute invariants outside MCMC iterations.
        let log_time_clamped: Vec<f64> = time.iter().map(|&t| t.max(1e-10).ln()).collect();
        let log_time_exact: Vec<f64> = time
            .iter()
            .map(|&t| if t > 0.0 { t.ln() } else { f64::NEG_INFINITY })
            .collect();
        let prior_log_lik: Vec<f64> = (0..n)
            .map(|i| compute_weibull_loglik(time[i], event[i], 1.0, 1.0))
            .collect();
        let ln_counts: Vec<f64> = (0..=n)
            .map(|c| {
                if c > 0 {
                    (c as f64).ln()
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let harmonic_n = harmonic(n);

        let mut concentration = config.concentration;
        let n_post_cap = config.n_iter.saturating_sub(config.burnin);
        // Column-major storage: survival_samples_col[t] holds posterior draws at eval_times[t].
        let mut survival_samples_col: Vec<Vec<f64>> = (0..n_grid)
            .map(|_| Vec::with_capacity(n_post_cap))
            .collect();

        // Reusable per-iteration scratch buffers (zero allocations inside inner loops).
        let mut probs = vec![0.0_f64; k_base + 1];
        let mut comp_shape = vec![1.0_f64; k_base];
        let mut comp_shape_m1 = vec![0.0_f64; k_base];
        let mut comp_log_rate = vec![0.0_f64; k_base];
        let mut comp_event_const = vec![0.0_f64; k_base];
        let mut sum_events = vec![0.0_f64; k_base + 1];
        let mut sum_t_shape = vec![0.0_f64; k_base + 1];
        let mut surv_iter = vec![0.0_f64; n_grid];

        for iter in 0..config.n_iter {
            // Precompute per-component Weibull log-likelihood constants once per iteration.
            for k in 0..k_base {
                let (shape, rate) = cluster_params[k];
                let lr = rate.ln();
                comp_shape[k] = shape;
                comp_shape_m1[k] = shape - 1.0;
                comp_log_rate[k] = lr;
                comp_event_const[k] = shape.ln() + shape * lr;
            }
            let log_conc = concentration.ln();

            for i in 0..n {
                let old_c = cluster_assignments[i];
                cluster_counts[old_c] -= 1;

                let ti = time[i];
                let ev_i = event[i];
                let lt_clamped = log_time_clamped[i];
                let lt_exact = log_time_exact[i];

                let mut max_log = f64::NEG_INFINITY;
                for k in 0..k_base {
                    let n_k = cluster_counts[k];
                    if n_k > 0 {
                        let shape = comp_shape[k];
                        let log_surv = if ti > 0.0 {
                            -(shape * (lt_exact + comp_log_rate[k])).exp()
                        } else {
                            0.0
                        };
                        let ll = if ev_i == 1 {
                            comp_event_const[k] + comp_shape_m1[k] * lt_clamped + log_surv
                        } else {
                            log_surv
                        };
                        let p = ln_counts[n_k] + ll;
                        probs[k] = p;
                        if p > max_log {
                            max_log = p;
                        }
                    } else {
                        probs[k] = f64::NEG_INFINITY;
                    }
                }

                let p_new = log_conc + prior_log_lik[i];
                probs[k_base] = p_new;
                if p_new > max_log {
                    max_log = p_new;
                }

                let mut sum_exp = 0.0;
                for p in &mut probs {
                    let e = (*p - max_log).exp();
                    *p = e;
                    sum_exp += e;
                }

                let target = rng.f64() * sum_exp;
                let mut cumsum = 0.0;
                let mut new_cluster = k_base;
                for (k, &e) in probs.iter().enumerate() {
                    cumsum += e;
                    if target <= cumsum {
                        new_cluster = k;
                        break;
                    }
                }

                if new_cluster == k_base && k_base < 50 {
                    cluster_params.push((1.0, 1.0));
                }

                let assigned = new_cluster.min(cluster_params.len() - 1);
                cluster_assignments[i] = assigned;
                cluster_counts[assigned] += 1;
            }

            // Only indices `0..=k_base` can ever have `cluster_counts[k] > 0` because `new_cluster <= k_base`.
            let max_assigned = cluster_params.len().min(k_base + 1);
            sum_events[..max_assigned].fill(0.0);
            sum_t_shape[..max_assigned].fill(0.0);

            for i in 0..n {
                let c = cluster_assignments[i];
                let shape = cluster_params[c].0;
                sum_events[c] += event[i] as f64;
                sum_t_shape[c] += if time[i] > 0.0 {
                    (shape * log_time_exact[i]).exp()
                } else {
                    time[i].powf(shape)
                };
            }

            for k in 0..max_assigned {
                if cluster_counts[k] > 0 {
                    let shape = cluster_params[k].0;
                    let new_rate_shape = 1.0 + sum_events[k];
                    let new_rate_rate = 1.0 + sum_t_shape[k];
                    let new_rate =
                        sample_gamma(&mut rng, new_rate_shape, 1.0 / new_rate_rate).max(0.01);
                    let new_shape = (shape + sample_normal(&mut rng) * 0.1).clamp(0.1, 10.0);
                    cluster_params[k] = (new_shape, new_rate);
                }
            }

            let a_alpha = 1.0;
            let b_alpha = 1.0;
            let n_clusters_used = cluster_params.len();
            concentration = sample_gamma(
                &mut rng,
                a_alpha + n_clusters_used as f64,
                1.0 / (b_alpha + harmonic_n),
            )
            .max(0.1);

            if iter >= config.burnin {
                surv_iter.fill(0.0);
                let mut total_w = 0.0;
                for k in 0..max_assigned {
                    let n_k = cluster_counts[k];
                    if n_k == 0 {
                        continue;
                    }
                    let w = n_k as f64;
                    total_w += w;
                    let (shape, rate) = cluster_params[k];
                    let lr = rate.ln();
                    for t_idx in 0..n_grid {
                        let t = eval_times[t_idx];
                        let surv_k = if t > 0.0 {
                            (-(shape * (log_eval_times[t_idx] + lr)).exp()).exp()
                        } else {
                            1.0
                        };
                        surv_iter[t_idx] += w * surv_k;
                    }
                }
                if total_w > 0.0 {
                    let inv_total = 1.0 / total_w;
                    for t_idx in 0..n_grid {
                        survival_samples_col[t_idx].push(surv_iter[t_idx] * inv_total);
                    }
                } else {
                    for col in &mut survival_samples_col {
                        col.push(1.0);
                    }
                }
            }
        }

        let n_samples = survival_samples_col[0].len();
        let inv_n_samples = 1.0 / n_samples as f64;
        let lower_idx = (0.025 * n_samples as f64) as usize;
        let upper_idx = (0.975 * n_samples as f64) as usize;

        let mut posterior_mean_survival = Vec::with_capacity(n_grid);
        let mut posterior_lower = Vec::with_capacity(n_grid);
        let mut posterior_upper = Vec::with_capacity(n_grid);

        for vals in &mut survival_samples_col {
            let mean = vals.iter().sum::<f64>() * inv_n_samples;
            let (lo, hi) = quantiles_two(vals, lower_idx, upper_idx);
            posterior_mean_survival.push(mean);
            posterior_lower.push(lo);
            posterior_upper.push(hi);
        }

        let mut cluster_sizes = vec![0usize; cluster_params.len()];
        let copy_len = cluster_counts.len().min(cluster_sizes.len());
        cluster_sizes[..copy_len].copy_from_slice(&cluster_counts[..copy_len]);
        let n_clusters = cluster_sizes.iter().filter(|&&s| s > 0).count();

        // Precompute default (1.0, 1.0) curve once to avoid redundant work if many unused components exist.
        let default_curve: Vec<f64> = eval_times.iter().map(|&t| (-t).exp()).collect();
        let cluster_survival: Vec<Vec<f64>> = cluster_params
            .iter()
            .map(|&(shape, rate)| {
                if shape == 1.0 && rate == 1.0 {
                    default_curve.clone()
                } else {
                    let lr = rate.ln();
                    (0..n_grid)
                        .map(|t_idx| {
                            if eval_times[t_idx] > 0.0 {
                                (-(shape * (log_eval_times[t_idx] + lr)).exp()).exp()
                            } else {
                                1.0
                            }
                        })
                        .collect()
                }
            })
            .collect();

        DirichletProcessResult {
            cluster_assignments,
            cluster_sizes,
            cluster_survival,
            eval_times,
            posterior_mean_survival,
            posterior_lower,
            posterior_upper,
            n_clusters,
            concentration_posterior: concentration,
        }
    }))
}

fn compute_weibull_loglik(t: f64, event: i32, shape: f64, rate: f64) -> f64 {
    let log_surv = -(t * rate).powf(shape);
    if event == 1 {
        shape.ln() + (shape - 1.0) * t.max(1e-10).ln() + shape * rate.ln() + log_surv
    } else {
        log_surv
    }
}

fn harmonic(n: usize) -> f64 {
    (1..=n).map(|i| 1.0 / i as f64).sum()
}
