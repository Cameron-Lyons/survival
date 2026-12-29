#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct MediationSurvivalConfig {
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub tol: f64,
    #[pyo3(get, set)]
    pub n_bootstrap: usize,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl MediationSurvivalConfig {
    #[new]
    #[pyo3(signature = (max_iter=100, tol=1e-6, n_bootstrap=500, seed=None))]
    pub fn new(max_iter: usize, tol: f64, n_bootstrap: usize, seed: Option<u64>) -> Self {
        MediationSurvivalConfig {
            max_iter,
            tol,
            n_bootstrap,
            seed,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct MediationSurvivalResult {
    #[pyo3(get)]
    pub total_effect: f64,
    #[pyo3(get)]
    pub direct_effect: f64,
    #[pyo3(get)]
    pub indirect_effect: f64,
    #[pyo3(get)]
    pub proportion_mediated: f64,
    #[pyo3(get)]
    pub total_se: f64,
    #[pyo3(get)]
    pub direct_se: f64,
    #[pyo3(get)]
    pub indirect_se: f64,
    #[pyo3(get)]
    pub total_pvalue: f64,
    #[pyo3(get)]
    pub direct_pvalue: f64,
    #[pyo3(get)]
    pub indirect_pvalue: f64,
    #[pyo3(get)]
    pub treatment_to_mediator: f64,
    #[pyo3(get)]
    pub mediator_to_outcome: f64,
}

#[pyfunction]
#[pyo3(signature = (time, event, treatment, mediator, covariates, config))]
pub fn mediation_survival(
    time: Vec<f64>,
    event: Vec<i32>,
    treatment: Vec<f64>,
    mediator: Vec<f64>,
    covariates: Vec<f64>,
    config: &MediationSurvivalConfig,
) -> PyResult<MediationSurvivalResult> {
    let n = time.len();
    if event.len() != n || treatment.len() != n || mediator.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All input vectors must have the same length",
        ));
    }

    let _ = &covariates;
    let config = config.clone();

    Ok(crate::causal::detach_gil(move || {
        let mut sorted_indices: Vec<usize> = (0..n).collect();
        sorted_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

        let event_sorted: Vec<i32> = sorted_indices.iter().map(|&i| event[i]).collect();
        let treat_sorted: Vec<f64> = sorted_indices.iter().map(|&i| treatment[i]).collect();
        let med_sorted: Vec<f64> = sorted_indices.iter().map(|&i| mediator[i]).collect();

        let is_binary_treat = treat_sorted.iter().all(|&t| t == 0.0 || t == 1.0);
        let unit_counts = vec![1u32; n];
        let alpha = fit_mediator_alpha_weighted(&treat_sorted, &med_sorted, &unit_counts, n);
        let beta_total = if is_binary_treat {
            fit_outcome_binary_weighted(&event_sorted, &treat_sorted, &unit_counts, config.max_iter)
        } else {
            fit_outcome_weighted(&event_sorted, &treat_sorted, &unit_counts, config.max_iter)
        };
        let (beta_direct, gamma) = fit_outcome_with_mediator_weighted(
            &event_sorted,
            &treat_sorted,
            &med_sorted,
            &unit_counts,
            config.max_iter,
        );

        let total_effect = beta_total;
        let direct_effect = beta_direct;
        let indirect_effect = alpha * gamma;

        let proportion_mediated = if total_effect.abs() > crate::constants::DIVISION_FLOOR {
            (indirect_effect / total_effect).clamp(-1.0, 2.0)
        } else {
            0.0
        };

        let base_seed = config
            .seed
            .unwrap_or_else(|| crate::internal::rng::Rng::new().usize(..) as u64);

        // Pre-sort subjects once so each bootstrap uses O(n) frequency counts directly
        // without sorting or expanding duplicated rows!
        let run_boot = |b: usize| {
            let b_seed = base_seed.wrapping_add((b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut rng = crate::internal::rng::Rng::with_seed(b_seed);
            let mut counts = vec![0u32; n];
            for _ in 0..n {
                counts[rng.usize(0..n)] += 1;
            }

            let boot_alpha = fit_mediator_alpha_weighted(&treat_sorted, &med_sorted, &counts, n);
            let boot_total = if is_binary_treat {
                fit_outcome_binary_weighted(&event_sorted, &treat_sorted, &counts, 50)
            } else {
                fit_outcome_weighted(&event_sorted, &treat_sorted, &counts, 50)
            };
            let (boot_direct, boot_gamma) = fit_outcome_with_mediator_weighted(
                &event_sorted,
                &treat_sorted,
                &med_sorted,
                &counts,
                50,
            );

            (boot_total, boot_direct, boot_alpha * boot_gamma)
        };
        let boot_results: Vec<(f64, f64, f64)> =
            if config.n_bootstrap >= 8 && config.n_bootstrap * n >= 2048 {
                (0..config.n_bootstrap)
                    .into_par_iter()
                    .map(run_boot)
                    .collect()
            } else {
                (0..config.n_bootstrap).map(run_boot).collect()
            };

        let mut total_effects = Vec::with_capacity(boot_results.len());
        let mut direct_effects = Vec::with_capacity(boot_results.len());
        let mut indirect_effects = Vec::with_capacity(boot_results.len());
        for (t, d, ind) in boot_results {
            total_effects.push(t);
            direct_effects.push(d);
            indirect_effects.push(ind);
        }

        let total_se = std_dev(&total_effects);
        let direct_se = std_dev(&direct_effects);
        let indirect_se = std_dev(&indirect_effects);

        let total_z = if total_se > crate::constants::DIVISION_FLOOR {
            total_effect / total_se
        } else {
            0.0
        };
        let direct_z = if direct_se > crate::constants::DIVISION_FLOOR {
            direct_effect / direct_se
        } else {
            0.0
        };
        let indirect_z = if indirect_se > crate::constants::DIVISION_FLOOR {
            indirect_effect / indirect_se
        } else {
            0.0
        };

        let total_pvalue = 2.0 * normal_sf(total_z.abs());
        let direct_pvalue = 2.0 * normal_sf(direct_z.abs());
        let indirect_pvalue = 2.0 * normal_sf(indirect_z.abs());

        MediationSurvivalResult {
            total_effect,
            direct_effect,
            indirect_effect,
            proportion_mediated,
            total_se,
            direct_se,
            indirect_se,
            total_pvalue,
            direct_pvalue,
            indirect_pvalue,
            treatment_to_mediator: alpha,
            mediator_to_outcome: gamma,
        }
    }))
}

fn std_dev(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let var: f64 = values.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
    var.sqrt()
}

fn fit_mediator_alpha_weighted(
    treatment: &[f64],
    mediator: &[f64],
    counts: &[u32],
    total_n: usize,
) -> f64 {
    if total_n == 0 {
        return 0.0;
    }
    let inv_n = 1.0 / total_n as f64;
    let mut sum_t = 0.0;
    let mut sum_m = 0.0;
    for pos in 0..counts.len() {
        let c = counts[pos];
        if c == 0 {
            continue;
        }
        let cf = c as f64;
        sum_t += cf * treatment[pos];
        sum_m += cf * mediator[pos];
    }
    let mean_t = sum_t * inv_n;
    let mean_m = sum_m * inv_n;

    let mut cov_tm = 0.0;
    let mut var_t = 0.0;
    for pos in 0..counts.len() {
        let c = counts[pos];
        if c == 0 {
            continue;
        }
        let cf = c as f64;
        let tc = treatment[pos] - mean_t;
        let mc = mediator[pos] - mean_m;
        cov_tm += cf * tc * mc;
        var_t += cf * tc * tc;
    }

    if var_t > crate::constants::DIVISION_FLOOR {
        cov_tm / var_t
    } else {
        0.0
    }
}

fn fit_outcome_binary_weighted(
    event_sorted: &[i32],
    treatment_sorted: &[f64],
    counts: &[u32],
    max_iter: usize,
) -> f64 {
    // Precompute event-only cumulative treated/control counts so each Newton step uses 1 scalar `exp`.
    let mut event_terms: Vec<(f64, f64, f64)> = Vec::new();
    let mut r1 = 0.0;
    let mut r0 = 0.0;
    for pos in 0..counts.len() {
        let c = counts[pos];
        if c == 0 {
            continue;
        }
        let is_t = treatment_sorted[pos] == 1.0;
        if event_sorted[pos] == 1 {
            let ti = treatment_sorted[pos];
            for _ in 0..c {
                if is_t {
                    r1 += 1.0;
                } else {
                    r0 += 1.0;
                }
                event_terms.push((r1, r0, ti));
            }
        } else if is_t {
            r1 += c as f64;
        } else {
            r0 += c as f64;
        }
    }
    if event_terms.is_empty() {
        return 0.0;
    }

    let mut beta = 0.0_f64;
    for _ in 0..max_iter {
        let exp_beta = beta.clamp(-700.0, 700.0).exp();
        let mut gradient = 0.0;
        let mut hessian = 0.0;
        for &(er1, er0, ti) in &event_terms {
            let w1 = exp_beta * er1;
            let risk_sum = w1 + er0;
            if risk_sum > 0.0 {
                let t_bar = w1 / risk_sum;
                gradient += ti - t_bar;
                hessian += t_bar * (1.0 - t_bar);
            }
        }
        if hessian.abs() > crate::constants::DIVISION_FLOOR {
            let new_beta = (beta + gradient / hessian).clamp(-10.0, 10.0);
            let change = (new_beta - beta).abs();
            beta = new_beta;
            if change < 1e-10 {
                break;
            }
        } else {
            break;
        }
    }
    beta
}

fn fit_outcome_weighted(
    event_sorted: &[i32],
    treatment_sorted: &[f64],
    counts: &[u32],
    max_iter: usize,
) -> f64 {
    let mut last_event = 0usize;
    let mut any_event = false;
    for (pos, (&ev, &c)) in event_sorted.iter().zip(counts.iter()).enumerate() {
        if ev == 1 && c > 0 {
            last_event = pos;
            any_event = true;
        }
    }
    if !any_event {
        return 0.0;
    }
    let n_active = last_event + 1;
    let mut beta = 0.0_f64;

    for _ in 0..max_iter {
        let mut gradient = 0.0;
        let mut hessian = 0.0;
        let mut risk_sum = 0.0;
        let mut weighted_t = 0.0;
        let mut weighted_tt = 0.0;

        for pos in 0..n_active {
            let c = counts[pos];
            if c == 0 {
                continue;
            }
            let ti = treatment_sorted[pos];
            let exp_e = (beta * ti).clamp(-700.0, 700.0).exp();
            let wt = exp_e * ti;
            let wtt = wt * ti;

            if event_sorted[pos] == 1 {
                for _ in 0..c {
                    risk_sum += exp_e;
                    weighted_t += wt;
                    weighted_tt += wtt;
                    if risk_sum > 0.0 {
                        let inv_risk = 1.0 / risk_sum;
                        let t_bar = weighted_t * inv_risk;
                        let tt_bar = weighted_tt * inv_risk;
                        gradient += ti - t_bar;
                        hessian += tt_bar - t_bar * t_bar;
                    }
                }
            } else {
                let cf = c as f64;
                risk_sum += cf * exp_e;
                weighted_t += cf * wt;
                weighted_tt += cf * wtt;
            }
        }

        if hessian.abs() > crate::constants::DIVISION_FLOOR {
            let new_beta = (beta + gradient / hessian).clamp(-10.0, 10.0);
            let change = (new_beta - beta).abs();
            beta = new_beta;
            if change < 1e-10 {
                break;
            }
        } else {
            break;
        }
    }

    beta
}

fn fit_outcome_with_mediator_weighted(
    event_sorted: &[i32],
    treatment_sorted: &[f64],
    mediator_sorted: &[f64],
    counts: &[u32],
    max_iter: usize,
) -> (f64, f64) {
    let mut last_event = 0usize;
    let mut any_event = false;
    for (pos, (&ev, &c)) in event_sorted.iter().zip(counts.iter()).enumerate() {
        if ev == 1 && c > 0 {
            last_event = pos;
            any_event = true;
        }
    }
    if !any_event {
        return (0.0, 0.0);
    }
    let n_active = last_event + 1;
    let mut beta = 0.0_f64;
    let mut gamma = 0.0_f64;

    for _ in 0..max_iter {
        let mut grad_beta = 0.0;
        let mut grad_gamma = 0.0;
        let mut hess_beta = 0.0;
        let mut hess_gamma = 0.0;

        let mut risk_sum = 0.0;
        let mut weighted_t = 0.0;
        let mut weighted_m = 0.0;
        let mut weighted_tt = 0.0;
        let mut weighted_mm = 0.0;

        for pos in 0..n_active {
            let c = counts[pos];
            if c == 0 {
                continue;
            }
            let ti = treatment_sorted[pos];
            let mi = mediator_sorted[pos];
            let exp_e = (beta * ti + gamma * mi).clamp(-700.0, 700.0).exp();
            let wt = exp_e * ti;
            let wm = exp_e * mi;
            let wtt = wt * ti;
            let wmm = wm * mi;

            if event_sorted[pos] == 1 {
                for _ in 0..c {
                    risk_sum += exp_e;
                    weighted_t += wt;
                    weighted_m += wm;
                    weighted_tt += wtt;
                    weighted_mm += wmm;
                    if risk_sum > 0.0 {
                        let inv_risk = 1.0 / risk_sum;
                        let t_bar = weighted_t * inv_risk;
                        let m_bar = weighted_m * inv_risk;
                        let tt_bar = weighted_tt * inv_risk;
                        let mm_bar = weighted_mm * inv_risk;

                        grad_beta += ti - t_bar;
                        grad_gamma += mi - m_bar;
                        hess_beta += tt_bar - t_bar * t_bar;
                        hess_gamma += mm_bar - m_bar * m_bar;
                    }
                }
            } else {
                let cf = c as f64;
                risk_sum += cf * exp_e;
                weighted_t += cf * wt;
                weighted_m += cf * wm;
                weighted_tt += cf * wtt;
                weighted_mm += cf * wmm;
            }
        }

        let old_beta = beta;
        let old_gamma = gamma;
        if hess_beta.abs() > crate::constants::DIVISION_FLOOR {
            beta = (beta + grad_beta / hess_beta).clamp(-10.0, 10.0);
        }
        if hess_gamma.abs() > crate::constants::DIVISION_FLOOR {
            gamma = (gamma + grad_gamma / hess_gamma).clamp(-10.0, 10.0);
        }

        if (beta - old_beta).abs().max((gamma - old_gamma).abs()) < 1e-10 {
            break;
        }
    }

    (beta, gamma)
}
