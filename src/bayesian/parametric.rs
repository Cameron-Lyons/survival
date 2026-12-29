use crate::bayesian::{exp_survival_curve_summary, quantiles_two};
use crate::internal::statistical::{normal_sf, sample_normal};
use pyo3::prelude::*;
use rayon::prelude::*;

type ChainSamples = (Vec<Vec<f64>>, Vec<f64>, Vec<f64>);
type SurvivalCurveMatrix = Vec<Vec<f64>>;
type SurvivalCurveSummary = (
    SurvivalCurveMatrix,
    SurvivalCurveMatrix,
    SurvivalCurveMatrix,
);

#[inline]
fn eval_ratio_pow(tp: f64, scale_pow: f64, t: f64, lt: f64, eta: f64, shape: f64) -> f64 {
    let prod = tp * scale_pow;
    if prod.is_finite() {
        prod
    } else if t > 0.0 {
        ((lt - eta) * shape).exp()
    } else {
        (t / eta.exp()).powf(shape)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum BayesianDistribution {
    Weibull,
    LogNormal,
    LogLogistic,
    Exponential,
}

#[cfg(any(test, feature = "python"))]
#[pymethods]
impl BayesianDistribution {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "weibull" => Ok(BayesianDistribution::Weibull),
            "lognormal" | "log_normal" => Ok(BayesianDistribution::LogNormal),
            "loglogistic" | "log_logistic" => Ok(BayesianDistribution::LogLogistic),
            "exponential" | "exp" => Ok(BayesianDistribution::Exponential),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown distribution",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct BayesianParametricConfig {
    #[pyo3(get, set)]
    pub distribution: BayesianDistribution,
    #[pyo3(get, set)]
    pub beta_prior_scale: f64,
    #[pyo3(get, set)]
    pub shape_prior_mean: f64,
    #[pyo3(get, set)]
    pub shape_prior_sd: f64,
    #[pyo3(get, set)]
    pub n_samples: usize,
    #[pyo3(get, set)]
    pub n_warmup: usize,
    #[pyo3(get, set)]
    pub n_chains: usize,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl BayesianParametricConfig {
    #[new]
    #[pyo3(signature = (distribution=BayesianDistribution::Weibull, beta_prior_scale=2.5, shape_prior_mean=1.0, shape_prior_sd=1.0, n_samples=2000, n_warmup=1000, n_chains=4, seed=None))]
    pub fn new(
        distribution: BayesianDistribution,
        beta_prior_scale: f64,
        shape_prior_mean: f64,
        shape_prior_sd: f64,
        n_samples: usize,
        n_warmup: usize,
        n_chains: usize,
        seed: Option<u64>,
    ) -> Self {
        BayesianParametricConfig {
            distribution,
            beta_prior_scale,
            shape_prior_mean,
            shape_prior_sd,
            n_samples,
            n_warmup,
            n_chains,
            seed,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct BayesianParametricResult {
    #[pyo3(get)]
    pub beta_mean: Vec<f64>,
    #[pyo3(get)]
    pub beta_sd: Vec<f64>,
    #[pyo3(get)]
    pub beta_lower: Vec<f64>,
    #[pyo3(get)]
    pub beta_upper: Vec<f64>,
    #[pyo3(get)]
    pub shape_mean: f64,
    #[pyo3(get)]
    pub shape_sd: f64,
    #[pyo3(get)]
    pub shape_lower: f64,
    #[pyo3(get)]
    pub shape_upper: f64,
    #[pyo3(get)]
    pub acceleration_factor_mean: Vec<f64>,
    #[pyo3(get)]
    pub acceleration_factor_lower: Vec<f64>,
    #[pyo3(get)]
    pub acceleration_factor_upper: Vec<f64>,
    #[pyo3(get)]
    pub beta_samples: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub shape_samples: Vec<f64>,
    #[pyo3(get)]
    pub log_posterior: Vec<f64>,
    #[pyo3(get)]
    pub dic: f64,
    #[pyo3(get)]
    pub waic: f64,
}

#[cfg(test)]
fn weibull_log_lik(time: f64, status: i32, scale: f64, shape: f64) -> f64 {
    if time <= 0.0 || scale <= 0.0 || shape <= 0.0 {
        return f64::NEG_INFINITY;
    }

    let log_t = time.ln();
    let log_scale = scale.ln();
    let z = (log_t - log_scale) * shape;

    if status == 1 {
        shape.ln() - log_scale + (shape - 1.0) * (log_t - log_scale) - z.exp()
    } else {
        -z.exp()
    }
}

#[cfg(test)]
fn lognormal_log_lik(time: f64, status: i32, mu: f64, sigma: f64) -> f64 {
    if time <= 0.0 || sigma <= 0.0 {
        return f64::NEG_INFINITY;
    }

    let log_t = time.ln();
    let z = (log_t - mu) / sigma;

    if status == 1 {
        -0.5 * z * z - log_t - sigma.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()
    } else {
        normal_sf(z).max(1e-300).ln()
    }
}

#[cfg(test)]
fn loglogistic_log_lik(time: f64, status: i32, scale: f64, shape: f64) -> f64 {
    if time <= 0.0 || scale <= 0.0 || shape <= 0.0 {
        return f64::NEG_INFINITY;
    }

    let z = (time / scale).powf(shape);

    if status == 1 {
        shape.ln() - scale.ln() + (shape - 1.0) * (time / scale).ln() - 2.0 * (1.0 + z).ln()
    } else {
        -(1.0 + z).ln()
    }
}

#[cfg(test)]
fn exponential_log_lik(time: f64, status: i32, rate: f64) -> f64 {
    if time <= 0.0 || rate <= 0.0 {
        return f64::NEG_INFINITY;
    }

    if status == 1 {
        rate.ln() - rate * time
    } else {
        -rate * time
    }
}

#[inline]
fn log_likelihood_precomputed(
    time: &[f64],
    log_time: &[f64],
    has_nonpositive_time: bool,
    status: &[i32],
    x: &[f64],
    n: usize,
    p: usize,
    beta: &[f64],
    shape: f64,
    dist: &BayesianDistribution,
) -> f64 {
    if has_nonpositive_time {
        return f64::NEG_INFINITY;
    }
    match dist {
        BayesianDistribution::Weibull => {
            if shape <= 0.0 {
                return f64::NEG_INFINITY;
            }
            let log_shape = shape.ln();
            let shape_m1 = shape - 1.0;
            let mut sum = 0.0;
            for i in 0..n {
                let row = &x[i * p..(i + 1) * p];
                let mut eta = 0.0;
                for j in 0..p {
                    eta += row[j] * beta[j];
                }
                if eta < -745.0 {
                    return f64::NEG_INFINITY;
                }
                let diff = log_time[i] - eta;
                let ez = (diff * shape).exp();
                if status[i] == 1 {
                    sum += log_shape - eta + shape_m1 * diff - ez;
                } else {
                    sum -= ez;
                }
            }
            sum
        }
        BayesianDistribution::LogNormal => {
            if shape <= 0.0 {
                return f64::NEG_INFINITY;
            }
            let inv_sigma = 1.0 / shape;
            let event_const = -shape.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln();
            let mut sum = 0.0;
            for i in 0..n {
                let row = &x[i * p..(i + 1) * p];
                let mut eta = 0.0;
                for j in 0..p {
                    eta += row[j] * beta[j];
                }
                let lt = log_time[i];
                let z = (lt - eta) * inv_sigma;
                if status[i] == 1 {
                    sum += -0.5 * z * z - lt + event_const;
                } else {
                    sum += normal_sf(z).max(1e-300).ln();
                }
            }
            sum
        }
        BayesianDistribution::LogLogistic => {
            if shape <= 0.0 {
                return f64::NEG_INFINITY;
            }
            let log_shape = shape.ln();
            let shape_m1 = shape - 1.0;
            let mut sum = 0.0;
            for i in 0..n {
                let row = &x[i * p..(i + 1) * p];
                let mut eta = 0.0;
                for j in 0..p {
                    eta += row[j] * beta[j];
                }
                if eta < -745.0 {
                    return f64::NEG_INFINITY;
                }
                let diff = log_time[i] - eta;
                let z = (diff * shape).exp();
                let log_1pz = z.ln_1p();
                if status[i] == 1 {
                    sum += log_shape - eta + shape_m1 * diff - 2.0 * log_1pz;
                } else {
                    sum -= log_1pz;
                }
            }
            sum
        }
        BayesianDistribution::Exponential => {
            let mut sum = 0.0;
            for i in 0..n {
                let row = &x[i * p..(i + 1) * p];
                let mut eta = 0.0;
                for j in 0..p {
                    eta += row[j] * beta[j];
                }
                let rate = (-eta).exp();
                if rate <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                if status[i] == 1 {
                    sum += -eta - rate * time[i];
                } else {
                    sum -= rate * time[i];
                }
            }
            sum
        }
    }
}

#[inline]
fn log_prior_fast(
    beta: &[f64],
    shape: f64,
    inv_beta_var: f64,
    log_shape_mean: f64,
    inv_shape_sd: f64,
) -> f64 {
    let mut beta_sq = 0.0;
    for &b in beta {
        beta_sq += b * b;
    }
    let beta_prior = -0.5 * beta_sq * inv_beta_var;

    let shape_prior = if shape > 0.0 {
        let log_s = shape.ln();
        let z = (log_s - log_shape_mean) * inv_shape_sd;
        -0.5 * z * z - log_s
    } else {
        f64::NEG_INFINITY
    };

    beta_prior + shape_prior
}

fn run_chain(
    time: &[f64],
    log_time: &[f64],
    has_nonpositive_time: bool,
    status: &[i32],
    x: &[f64],
    n: usize,
    p: usize,
    config: &BayesianParametricConfig,
    chain_id: usize,
) -> ChainSamples {
    let seed =
        config.seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED) + chain_id as u64 * 1000;
    let mut rng = crate::internal::rng::Rng::with_seed(seed);

    let inv_beta_var = 1.0 / (config.beta_prior_scale * config.beta_prior_scale);
    let log_shape_mean = config.shape_prior_mean.ln();
    let inv_shape_sd = 1.0 / config.shape_prior_sd;

    let mut beta = vec![0.0; p];
    let mut proposed_beta = vec![0.0; p];
    let mut shape = config.shape_prior_mean;

    let mut proposal_sd = vec![0.1; p];
    let mut shape_proposal_sd = 0.1;

    let mut beta_samples: Vec<Vec<f64>> = Vec::with_capacity(config.n_samples);
    let mut shape_samples: Vec<f64> = Vec::with_capacity(config.n_samples);
    let mut log_posteriors: Vec<f64> = Vec::with_capacity(config.n_samples);

    let mut current_log_post =
        log_likelihood_precomputed(
            time,
            log_time,
            has_nonpositive_time,
            status,
            x,
            n,
            p,
            &beta,
            shape,
            &config.distribution,
        ) + log_prior_fast(&beta, shape, inv_beta_var, log_shape_mean, inv_shape_sd);

    let mut n_accepted = 0;

    for i in 0..(config.n_warmup + config.n_samples) {
        for j in 0..p {
            proposed_beta[j] = beta[j] + proposal_sd[j] * sample_normal(&mut rng);
        }
        let new_shape = (shape + shape_proposal_sd * sample_normal(&mut rng)).max(0.01);

        let new_log_post = log_likelihood_precomputed(
            time,
            log_time,
            has_nonpositive_time,
            status,
            x,
            n,
            p,
            &proposed_beta,
            new_shape,
            &config.distribution,
        ) + log_prior_fast(
            &proposed_beta,
            new_shape,
            inv_beta_var,
            log_shape_mean,
            inv_shape_sd,
        );

        let log_accept = new_log_post - current_log_post;
        if rng.f64().ln() < log_accept {
            std::mem::swap(&mut beta, &mut proposed_beta);
            shape = new_shape;
            current_log_post = new_log_post;
            n_accepted += 1;
        }

        if i < config.n_warmup && (i + 1) % 100 == 0 {
            let accept_rate = n_accepted as f64 / 100.0;
            let adjustment = if accept_rate < 0.2 {
                0.8
            } else if accept_rate > 0.4 {
                1.2
            } else {
                1.0
            };

            for sd in &mut proposal_sd {
                *sd *= adjustment;
            }
            shape_proposal_sd *= adjustment;
            n_accepted = 0;
        }

        if i >= config.n_warmup {
            beta_samples.push(beta.clone());
            shape_samples.push(shape);
            log_posteriors.push(current_log_post);
        }
    }

    (beta_samples, shape_samples, log_posteriors)
}

#[pyfunction]
#[pyo3(signature = (time, status, x, n_obs, n_vars, config))]
pub fn bayesian_parametric(
    time: Vec<f64>,
    status: Vec<i32>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    config: &BayesianParametricConfig,
) -> PyResult<BayesianParametricResult> {
    if x.len() != n_obs * n_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x length must equal n_obs * n_vars",
        ));
    }

    let config = config.clone();

    Ok(crate::bayesian::detach_gil(move || {
        let has_nonpositive_time = time.iter().any(|&t| t <= 0.0);
        let log_time: Vec<f64> = time
            .iter()
            .map(|&t| if t > 0.0 { t.ln() } else { f64::NEG_INFINITY })
            .collect();

        let run_one_chain = |chain_id: usize| {
            run_chain(
                &time,
                &log_time,
                has_nonpositive_time,
                &status,
                &x,
                n_obs,
                n_vars,
                &config,
                chain_id,
            )
        };
        let chains: Vec<ChainSamples> = if config.n_chains > 1 {
            (0..config.n_chains)
                .into_par_iter()
                .map(run_one_chain)
                .collect()
        } else {
            (0..config.n_chains).map(run_one_chain).collect()
        };

        let total_cap: usize = chains.iter().map(|(b, _, _)| b.len()).sum();
        let mut all_beta = Vec::with_capacity(total_cap);
        let mut all_shape = Vec::with_capacity(total_cap);
        let mut all_log_post = Vec::with_capacity(total_cap);
        for (b, s, lp) in chains {
            all_beta.extend(b);
            all_shape.extend(s);
            all_log_post.extend(lp);
        }

        let n_total = all_beta.len();
        let lower_idx = (n_total as f64 * 0.025) as usize;
        let upper_idx = (n_total as f64 * 0.975) as usize;

        let compute_beta_stat = |j: usize| {
            let mut vals: Vec<f64> = all_beta.iter().map(|b| b[j]).collect();
            let mean = vals.iter().sum::<f64>() / n_total as f64;
            let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_total - 1) as f64;
            let (lo, hi) = quantiles_two(&mut vals, lower_idx, upper_idx);
            (mean, var.sqrt(), lo, hi)
        };
        let beta_stats: Vec<(f64, f64, f64, f64)> = if n_vars > 1 && n_vars * n_total >= 4096 {
            (0..n_vars).into_par_iter().map(compute_beta_stat).collect()
        } else {
            (0..n_vars).map(compute_beta_stat).collect()
        };

        let mut beta_mean = Vec::with_capacity(n_vars);
        let mut beta_sd = Vec::with_capacity(n_vars);
        let mut beta_lower = Vec::with_capacity(n_vars);
        let mut beta_upper = Vec::with_capacity(n_vars);
        for (mean, sd, lo, hi) in beta_stats {
            beta_mean.push(mean);
            beta_sd.push(sd);
            beta_lower.push(lo);
            beta_upper.push(hi);
        }

        let shape_mean = all_shape.iter().sum::<f64>() / n_total as f64;
        let shape_sd = (all_shape
            .iter()
            .map(|&s| (s - shape_mean).powi(2))
            .sum::<f64>()
            / (n_total - 1) as f64)
            .sqrt();

        let mut shape_buf = all_shape.clone();
        let (shape_lower, shape_upper) = quantiles_two(&mut shape_buf, lower_idx, upper_idx);

        let acceleration_factor_mean: Vec<f64> = beta_mean.iter().map(|&b| b.exp()).collect();
        let acceleration_factor_lower: Vec<f64> = beta_lower.iter().map(|&b| b.exp()).collect();
        let acceleration_factor_upper: Vec<f64> = beta_upper.iter().map(|&b| b.exp()).collect();

        let mean_log_post = all_log_post.iter().sum::<f64>() / n_total as f64;
        let var_log_post = all_log_post
            .iter()
            .map(|&lp| (lp - mean_log_post).powi(2))
            .sum::<f64>()
            / n_total as f64;
        let waic = -2.0 * mean_log_post + 2.0 * var_log_post;
        let dic = -2.0 * mean_log_post + var_log_post;

        BayesianParametricResult {
            beta_mean,
            beta_sd,
            beta_lower,
            beta_upper,
            shape_mean,
            shape_sd,
            shape_lower,
            shape_upper,
            acceleration_factor_mean,
            acceleration_factor_lower,
            acceleration_factor_upper,
            beta_samples: all_beta,
            shape_samples: all_shape,
            log_posterior: all_log_post,
            dic,
            waic,
        }
    }))
}

#[pyfunction]
pub fn bayesian_parametric_predict(
    result: &BayesianParametricResult,
    x_new: Vec<f64>,
    n_new: usize,
    n_vars: usize,
    time_points: Vec<f64>,
    distribution: &BayesianDistribution,
) -> PyResult<SurvivalCurveSummary> {
    let n_times = time_points.len();
    let n_samples = result.beta_samples.len().min(500);
    let beta_samples = &result.beta_samples;
    let shape_samples = &result.shape_samples;
    let dist = *distribution;

    Ok(crate::bayesian::detach_gil(|| {
        let step = beta_samples.len() / n_samples;
        let lower_idx = (n_samples as f64 * 0.025) as usize;
        let upper_idx = (n_samples as f64 * 0.975) as usize;
        let inv_n_samples = 1.0 / n_samples as f64;

        let p_eff = beta_samples
            .first()
            .map(|b| b.len().min(n_vars))
            .unwrap_or(0);
        let mut beta_sub = Vec::with_capacity(n_samples * p_eff);
        let mut shape_sub = Vec::with_capacity(n_samples);
        for s in 0..n_samples {
            let idx = s * step;
            beta_sub.extend_from_slice(&beta_samples[idx][..p_eff]);
            shape_sub.push(shape_samples[idx]);
        }

        let log_time_points: Vec<f64> = time_points.iter().map(|&t| t.ln()).collect();
        let inv_shape_sub: Vec<f64> = if dist == BayesianDistribution::LogNormal {
            shape_sub.iter().map(|&s| 1.0 / s).collect()
        } else {
            Vec::new()
        };
        // Precompute `t^shape_s` once across `(t, s)` for Weibull and LogLogistic,
        // eliminating `n_new * n_times * n_samples` inner `exp` calls.
        let t_pow_shape: Vec<f64> = if matches!(
            dist,
            BayesianDistribution::Weibull | BayesianDistribution::LogLogistic
        ) {
            let mut tbl = Vec::with_capacity(n_times * n_samples);
            for &lt in &log_time_points {
                for &sh in &shape_sub {
                    tbl.push((lt * sh).exp());
                }
            }
            tbl
        } else {
            Vec::new()
        };

        let any_neg_time = time_points.iter().any(|&t| t < 0.0);

        let eval_subject = |i: usize| {
            let x_row = &x_new[i * n_vars..(i + 1) * n_vars];
            let mut etas = Vec::with_capacity(n_samples);
            for s in 0..n_samples {
                let b = &beta_sub[s * p_eff..(s + 1) * p_eff];
                let mut eta = 0.0;
                for j in 0..p_eff {
                    eta += x_row[j] * b[j];
                }
                etas.push(eta);
            }

            if dist == BayesianDistribution::Exponential {
                let mut inv_scales: Vec<f64> = etas.iter().map(|&e| (-e).exp()).collect();
                return exp_survival_curve_summary(
                    &mut inv_scales,
                    &time_points,
                    lower_idx,
                    upper_idx,
                    any_neg_time,
                );
            }

            let scale_pow: Vec<f64> = if matches!(
                dist,
                BayesianDistribution::Weibull | BayesianDistribution::LogLogistic
            ) {
                (0..n_samples)
                    .map(|s| (-etas[s] * shape_sub[s]).exp())
                    .collect()
            } else {
                Vec::new()
            };

            let mut vals = vec![0.0; n_samples];
            let mut mean_curve = Vec::with_capacity(n_times);
            let mut lower_curve = Vec::with_capacity(n_times);
            let mut upper_curve = Vec::with_capacity(n_times);

            for t_idx in 0..n_times {
                let mut sum = 0.0;
                let t = time_points[t_idx];
                let lt = log_time_points[t_idx];
                match dist {
                    BayesianDistribution::Weibull => {
                        let tp_row = &t_pow_shape[t_idx * n_samples..(t_idx + 1) * n_samples];
                        for s in 0..n_samples {
                            let rp = eval_ratio_pow(
                                tp_row[s],
                                scale_pow[s],
                                t,
                                lt,
                                etas[s],
                                shape_sub[s],
                            );
                            let v = (-rp).exp();
                            vals[s] = v;
                            sum += v;
                        }
                    }
                    BayesianDistribution::LogNormal => {
                        for s in 0..n_samples {
                            let v = normal_sf((lt - etas[s]) * inv_shape_sub[s]);
                            vals[s] = v;
                            sum += v;
                        }
                    }
                    BayesianDistribution::LogLogistic => {
                        let tp_row = &t_pow_shape[t_idx * n_samples..(t_idx + 1) * n_samples];
                        for s in 0..n_samples {
                            let rp = eval_ratio_pow(
                                tp_row[s],
                                scale_pow[s],
                                t,
                                lt,
                                etas[s],
                                shape_sub[s],
                            );
                            let v = 1.0 / (1.0 + rp);
                            vals[s] = v;
                            sum += v;
                        }
                    }
                    BayesianDistribution::Exponential => unreachable!(),
                }

                mean_curve.push(sum * inv_n_samples);
                let (lo, hi) = quantiles_two(&mut vals, lower_idx, upper_idx);
                lower_curve.push(lo);
                upper_curve.push(hi);
            }

            (mean_curve, lower_curve, upper_curve)
        };

        let per_subject: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> =
            if n_new > 1 && n_new * n_samples * n_times.max(1) >= 16384 {
                (0..n_new).into_par_iter().map(eval_subject).collect()
            } else {
                (0..n_new).map(eval_subject).collect()
            };

        let mut survival_mean = Vec::with_capacity(n_new);
        let mut survival_lower = Vec::with_capacity(n_new);
        let mut survival_upper = Vec::with_capacity(n_new);
        for (m, l, u) in per_subject {
            survival_mean.push(m);
            survival_lower.push(l);
            survival_upper.push(u);
        }

        (survival_mean, survival_lower, survival_upper)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_weibull_log_lik() {
        let ll = weibull_log_lik(5.0, 1, 3.0, 1.5);
        assert!(ll.is_finite());
    }

    #[test]
    fn test_bayesian_parametric_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let status = vec![1, 1, 0, 1, 0];
        let x = vec![1.0, 0.5, 0.0, 1.0, 0.5];

        let config = BayesianParametricConfig::new(
            BayesianDistribution::Weibull,
            2.5,
            1.0,
            1.0,
            100,
            50,
            2,
            Some(42),
        );

        let result = bayesian_parametric(time, status, x, 5, 1, &config).unwrap();
        assert_eq!(result.beta_mean.len(), 1);
        assert!(result.shape_mean > 0.0);
    }

    #[test]
    fn test_lognormal_log_lik() {
        let ll_event = lognormal_log_lik(5.0, 1, 1.0, 0.5);
        assert!(ll_event.is_finite());

        let ll_censored = lognormal_log_lik(5.0, 0, 1.0, 0.5);
        assert!(ll_censored.is_finite());
        assert!(ll_censored <= 0.0);

        let ll_invalid = lognormal_log_lik(-1.0, 1, 1.0, 0.5);
        assert_eq!(ll_invalid, f64::NEG_INFINITY);

        let ll_bad_sigma = lognormal_log_lik(5.0, 1, 1.0, -0.5);
        assert_eq!(ll_bad_sigma, f64::NEG_INFINITY);
    }

    #[test]
    fn test_loglogistic_log_lik() {
        let ll_event = loglogistic_log_lik(5.0, 1, 3.0, 1.5);
        assert!(ll_event.is_finite());

        let ll_censored = loglogistic_log_lik(5.0, 0, 3.0, 1.5);
        assert!(ll_censored.is_finite());
        assert!(ll_censored <= 0.0);

        let ll_invalid = loglogistic_log_lik(-1.0, 1, 3.0, 1.5);
        assert_eq!(ll_invalid, f64::NEG_INFINITY);
    }

    #[test]
    fn test_exponential_log_lik() {
        let ll_event = exponential_log_lik(5.0, 1, 0.5);
        assert!(ll_event.is_finite());

        let ll_censored = exponential_log_lik(5.0, 0, 0.5);
        assert!(ll_censored.is_finite());
        assert!((ll_censored - (-0.5 * 5.0)).abs() < 1e-10);

        let ll_invalid_time = exponential_log_lik(-1.0, 1, 0.5);
        assert_eq!(ll_invalid_time, f64::NEG_INFINITY);

        let ll_invalid_rate = exponential_log_lik(5.0, 1, -0.5);
        assert_eq!(ll_invalid_rate, f64::NEG_INFINITY);
    }

    #[test]
    fn test_weibull_log_lik_edge_cases() {
        let ll_zero_time = weibull_log_lik(0.0, 1, 3.0, 1.5);
        assert_eq!(ll_zero_time, f64::NEG_INFINITY);

        let ll_zero_scale = weibull_log_lik(5.0, 1, 0.0, 1.5);
        assert_eq!(ll_zero_scale, f64::NEG_INFINITY);

        let ll_zero_shape = weibull_log_lik(5.0, 1, 3.0, 0.0);
        assert_eq!(ll_zero_shape, f64::NEG_INFINITY);

        let ll_censored = weibull_log_lik(5.0, 0, 3.0, 1.5);
        assert!(ll_censored.is_finite());
        assert!(ll_censored <= 0.0);
    }

    #[test]
    fn test_bayesian_parametric_lognormal() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let status = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let x = vec![1.0, 0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0];

        let config = BayesianParametricConfig::new(
            BayesianDistribution::LogNormal,
            2.5,
            1.0,
            1.0,
            200,
            100,
            2,
            Some(42),
        );

        let result = bayesian_parametric(time, status, x, 10, 1, &config).unwrap();
        assert_eq!(result.beta_mean.len(), 1);
        assert!(result.shape_mean > 0.0);
        assert!(result.shape_sd > 0.0);
        assert!(result.dic.is_finite());
        assert!(result.waic.is_finite());
    }

    #[test]
    fn test_bayesian_parametric_loglogistic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let status = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let x = vec![1.0, 0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0];

        let config = BayesianParametricConfig::new(
            BayesianDistribution::LogLogistic,
            2.5,
            1.0,
            1.0,
            200,
            100,
            2,
            Some(42),
        );

        let result = bayesian_parametric(time, status, x, 10, 1, &config).unwrap();
        assert_eq!(result.beta_mean.len(), 1);
        assert!(result.shape_mean > 0.0);
        assert_eq!(result.acceleration_factor_mean.len(), 1);
        assert!(result.acceleration_factor_mean[0] > 0.0);
    }

    #[test]
    fn test_bayesian_parametric_exponential() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let status = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let x = vec![1.0, 0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0];

        let config = BayesianParametricConfig::new(
            BayesianDistribution::Exponential,
            2.5,
            1.0,
            1.0,
            200,
            100,
            2,
            Some(42),
        );

        let result = bayesian_parametric(time, status, x, 10, 1, &config).unwrap();
        assert_eq!(result.beta_mean.len(), 1);
        assert!(result.shape_mean > 0.0);
    }

    #[test]
    fn test_bayesian_parametric_output_dimensions_multi_covariate() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let status = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let x = vec![
            1.0, 0.2, 0.5, 0.8, 0.0, 0.5, 1.0, 0.3, 0.5, 0.9, 0.0, 0.7, 1.0, 0.1, 0.5, 0.6, 0.0,
            0.4, 0.0, 0.8,
        ];
        let n_vars = 2;
        let n_samples = 200;
        let n_chains = 2;

        let config = BayesianParametricConfig::new(
            BayesianDistribution::Weibull,
            2.5,
            1.0,
            1.0,
            n_samples,
            100,
            n_chains,
            Some(42),
        );

        let result = bayesian_parametric(time, status, x, 10, n_vars, &config).unwrap();
        assert_eq!(result.beta_mean.len(), n_vars);
        assert_eq!(result.beta_sd.len(), n_vars);
        assert_eq!(result.beta_lower.len(), n_vars);
        assert_eq!(result.beta_upper.len(), n_vars);
        assert_eq!(result.acceleration_factor_mean.len(), n_vars);
        assert_eq!(result.acceleration_factor_lower.len(), n_vars);
        assert_eq!(result.acceleration_factor_upper.len(), n_vars);
        assert_eq!(result.beta_samples.len(), n_samples * n_chains);
        assert_eq!(result.shape_samples.len(), n_samples * n_chains);
        assert_eq!(result.log_posterior.len(), n_samples * n_chains);

        for j in 0..n_vars {
            assert!(result.beta_sd[j] >= 0.0);
            assert!(result.beta_lower[j] <= result.beta_upper[j]);
            assert!(result.acceleration_factor_mean[j] > 0.0);
            assert!(result.acceleration_factor_lower[j] > 0.0);
            assert!(result.acceleration_factor_upper[j] > 0.0);
            assert!(result.acceleration_factor_lower[j] <= result.acceleration_factor_upper[j]);
        }

        assert!(result.shape_sd >= 0.0);
        assert!(result.shape_lower <= result.shape_upper);
        assert!(result.shape_lower > 0.0);
    }

    #[test]
    fn test_bayesian_parametric_invalid_x_length() {
        let time = vec![1.0, 2.0, 3.0];
        let status = vec![1, 0, 1];
        let x = vec![1.0, 2.0];

        let config = BayesianParametricConfig::new(
            BayesianDistribution::Weibull,
            2.5,
            1.0,
            1.0,
            100,
            50,
            2,
            Some(42),
        );

        let result = bayesian_parametric(time, status, x, 3, 1, &config);
        assert!(result.is_err());
    }

    #[test]
    fn test_bayesian_parametric_credible_intervals_bracket_mean() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let status = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let x = vec![1.0, 0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0];

        let config = BayesianParametricConfig::new(
            BayesianDistribution::Weibull,
            2.5,
            1.0,
            1.0,
            500,
            250,
            2,
            Some(42),
        );

        let result = bayesian_parametric(time, status, x, 10, 1, &config).unwrap();

        assert!(
            result.beta_lower[0] <= result.beta_mean[0],
            "beta_lower={} > beta_mean={}",
            result.beta_lower[0],
            result.beta_mean[0]
        );
        assert!(
            result.beta_upper[0] >= result.beta_mean[0],
            "beta_upper={} < beta_mean={}",
            result.beta_upper[0],
            result.beta_mean[0]
        );
        assert!(
            result.shape_lower <= result.shape_mean,
            "shape_lower={} > shape_mean={}",
            result.shape_lower,
            result.shape_mean
        );
        assert!(
            result.shape_upper >= result.shape_mean,
            "shape_upper={} < shape_mean={}",
            result.shape_upper,
            result.shape_mean
        );
    }

    #[test]
    fn test_bayesian_parametric_predict_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let status = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let x = vec![1.0, 0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0];

        let config = BayesianParametricConfig::new(
            BayesianDistribution::Weibull,
            2.5,
            1.0,
            1.0,
            200,
            100,
            2,
            Some(42),
        );

        let result = bayesian_parametric(time, status, x, 10, 1, &config).unwrap();

        let x_new = vec![0.5, 1.0];
        let time_points = vec![1.0, 3.0, 5.0, 7.0, 10.0];

        let (surv_mean, surv_lower, surv_upper) = bayesian_parametric_predict(
            &result,
            x_new,
            2,
            1,
            time_points,
            &BayesianDistribution::Weibull,
        )
        .unwrap();

        assert_eq!(surv_mean.len(), 2);
        assert_eq!(surv_lower.len(), 2);
        assert_eq!(surv_upper.len(), 2);
        assert_eq!(surv_mean[0].len(), 5);

        for i in 0..2 {
            for t in 0..5 {
                assert!(
                    surv_mean[i][t] >= 0.0 && surv_mean[i][t] <= 1.0,
                    "survival out of [0,1]: {}",
                    surv_mean[i][t]
                );
                assert!(surv_lower[i][t] <= surv_upper[i][t]);
            }
        }
    }

    #[test]
    fn test_bayesian_distribution_parsing() {
        assert_eq!(
            BayesianDistribution::new("weibull").unwrap(),
            BayesianDistribution::Weibull
        );
        assert_eq!(
            BayesianDistribution::new("lognormal").unwrap(),
            BayesianDistribution::LogNormal
        );
        assert_eq!(
            BayesianDistribution::new("log_normal").unwrap(),
            BayesianDistribution::LogNormal
        );
        assert_eq!(
            BayesianDistribution::new("loglogistic").unwrap(),
            BayesianDistribution::LogLogistic
        );
        assert_eq!(
            BayesianDistribution::new("log_logistic").unwrap(),
            BayesianDistribution::LogLogistic
        );
        assert_eq!(
            BayesianDistribution::new("exponential").unwrap(),
            BayesianDistribution::Exponential
        );
        assert_eq!(
            BayesianDistribution::new("exp").unwrap(),
            BayesianDistribution::Exponential
        );
        assert!(BayesianDistribution::new("unknown").is_err());
    }

    fn dummy_parametric_result(
        beta_samples: Vec<Vec<f64>>,
        shape_samples: Vec<f64>,
    ) -> BayesianParametricResult {
        let p = beta_samples[0].len();
        let n = beta_samples.len();
        BayesianParametricResult {
            beta_mean: vec![0.0; p],
            beta_sd: vec![1.0; p],
            beta_lower: vec![-1.0; p],
            beta_upper: vec![1.0; p],
            shape_mean: 1.0,
            shape_sd: 0.1,
            shape_lower: 1.0,
            shape_upper: 1.0,
            acceleration_factor_mean: vec![1.0; p],
            acceleration_factor_lower: vec![0.5; p],
            acceleration_factor_upper: vec![2.0; p],
            beta_samples,
            shape_samples,
            log_posterior: vec![0.0; n],
            dic: 0.0,
            waic: 0.0,
        }
    }

    #[test]
    fn test_bayesian_parametric_predict_factored_power_overflow() {
        let n = 16usize;
        let beta_samples: Vec<Vec<f64>> = (0..n).map(|s| vec![1.0 + 0.01 * s as f64]).collect();
        let shape_samples: Vec<f64> = (0..n).map(|s| 3.5 + 0.05 * s as f64).collect();
        let dummy = dummy_parametric_result(beta_samples.clone(), shape_samples.clone());
        let x_new = vec![-260.0, 260.0];
        let time_points = vec![0.0, 1e-110, 1.0, 1e113];
        let (lo_i, hi_i) = ((n as f64 * 0.025) as usize, (n as f64 * 0.975) as usize);

        for dist in [
            BayesianDistribution::Weibull,
            BayesianDistribution::LogLogistic,
        ] {
            let (m, l, u) = bayesian_parametric_predict(
                &dummy,
                x_new.clone(),
                2,
                1,
                time_points.clone(),
                &dist,
            )
            .unwrap();
            for (i, &xv) in x_new.iter().enumerate() {
                assert_eq!((m[i][0], l[i][0], u[i][0]), (1.0, 1.0, 1.0));
                for (ti, &t) in time_points.iter().enumerate() {
                    let mut vals: Vec<f64> = (0..n)
                        .map(|s| {
                            let (eta, sh) = (xv * beta_samples[s][0], shape_samples[s]);
                            let rp = if t > 0.0 {
                                ((t.ln() - eta) * sh).exp()
                            } else {
                                (t / eta.exp()).powf(sh)
                            };
                            if dist == BayesianDistribution::Weibull {
                                (-rp).exp()
                            } else {
                                1.0 / (1.0 + rp)
                            }
                        })
                        .collect();
                    let em = vals.iter().sum::<f64>() / n as f64;
                    vals.sort_by(f64::total_cmp);
                    assert!(
                        (m[i][ti] - em).abs() < 1e-12
                            && (l[i][ti] - vals[lo_i]).abs() < 1e-12
                            && (u[i][ti] - vals[hi_i.min(n - 1)]).abs() < 1e-12
                    );
                }
            }
        }
    }

    #[test]
    fn test_bayesian_parametric_predict_exponential_negative_time_quantiles() {
        let n = 40usize;
        let beta_samples: Vec<Vec<f64>> = (0..n)
            .map(|s| vec![-0.9 + 0.05 * s as f64, 0.25 - 0.015 * s as f64])
            .collect();
        let dummy = dummy_parametric_result(beta_samples.clone(), vec![1.0; n]);
        let x_new = vec![0.8, -0.3, -0.6, 1.1];
        let time_points = vec![-1.5, -0.25, 0.0, 0.25, 1.5];
        let (m, l, u) = bayesian_parametric_predict(
            &dummy,
            x_new.clone(),
            2,
            2,
            time_points.clone(),
            &BayesianDistribution::Exponential,
        )
        .unwrap();
        let (lo_i, hi_i) = ((n as f64 * 0.025) as usize, (n as f64 * 0.975) as usize);
        for i in 0..2 {
            for (ti, &t) in time_points.iter().enumerate() {
                let mut vals: Vec<f64> = beta_samples
                    .iter()
                    .map(|b| (-t / (x_new[i * 2] * b[0] + x_new[i * 2 + 1] * b[1]).exp()).exp())
                    .collect();
                let em = vals.iter().sum::<f64>() / n as f64;
                vals.sort_by(f64::total_cmp);
                assert!(
                    (m[i][ti] - em).abs() < 1e-12
                        && (l[i][ti] - vals[lo_i]).abs() < 1e-12
                        && (u[i][ti] - vals[hi_i.min(n - 1)]).abs() < 1e-12
                );
            }
        }
    }
}
