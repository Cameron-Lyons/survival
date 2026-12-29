use crate::internal::statistical::sample_normal;
use pyo3::prelude::*;
use rayon::prelude::*;

type SurvivalCurveMatrix = Vec<Vec<f64>>;
type SurvivalCurveSummary = (
    SurvivalCurveMatrix,
    SurvivalCurveMatrix,
    SurvivalCurveMatrix,
);

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum PriorType {
    Normal,
    Laplace,
    Cauchy,
    Horseshoe,
    Flat,
}

#[cfg(feature = "python")]
#[pymethods]
impl PriorType {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "normal" | "gaussian" => Ok(PriorType::Normal),
            "laplace" | "double_exponential" => Ok(PriorType::Laplace),
            "cauchy" => Ok(PriorType::Cauchy),
            "horseshoe" => Ok(PriorType::Horseshoe),
            "flat" | "improper" => Ok(PriorType::Flat),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown prior type",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct BayesianCoxConfig {
    #[pyo3(get, set)]
    pub prior_type: PriorType,
    #[pyo3(get, set)]
    pub prior_scale: f64,
    #[pyo3(get, set)]
    pub n_samples: usize,
    #[pyo3(get, set)]
    pub n_warmup: usize,
    #[pyo3(get, set)]
    pub n_chains: usize,
    #[pyo3(get, set)]
    pub target_accept: f64,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl BayesianCoxConfig {
    #[new]
    #[pyo3(signature = (prior_type=PriorType::Normal, prior_scale=2.5, n_samples=2000, n_warmup=1000, n_chains=4, target_accept=0.8, seed=None))]
    pub fn new(
        prior_type: PriorType,
        prior_scale: f64,
        n_samples: usize,
        n_warmup: usize,
        n_chains: usize,
        target_accept: f64,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if prior_scale <= 0.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "prior_scale must be positive",
            ));
        }
        Ok(BayesianCoxConfig {
            prior_type,
            prior_scale,
            n_samples,
            n_warmup,
            n_chains,
            target_accept,
            seed,
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct BayesianCoxResult {
    #[pyo3(get)]
    pub posterior_mean: Vec<f64>,
    #[pyo3(get)]
    pub posterior_sd: Vec<f64>,
    #[pyo3(get)]
    pub credible_lower: Vec<f64>,
    #[pyo3(get)]
    pub credible_upper: Vec<f64>,
    #[pyo3(get)]
    pub hazard_ratio_mean: Vec<f64>,
    #[pyo3(get)]
    pub hazard_ratio_lower: Vec<f64>,
    #[pyo3(get)]
    pub hazard_ratio_upper: Vec<f64>,
    #[pyo3(get)]
    pub samples: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub log_posterior: Vec<f64>,
    #[pyo3(get)]
    pub waic: f64,
    #[pyo3(get)]
    pub loo: f64,
    #[pyo3(get)]
    pub rhat: Vec<f64>,
    #[pyo3(get)]
    pub n_eff: Vec<f64>,
}

fn log_prior(beta: &[f64], prior_type: &PriorType, scale: f64) -> f64 {
    match prior_type {
        PriorType::Normal => -0.5 * beta.iter().map(|&b| (b / scale).powi(2)).sum::<f64>(),
        PriorType::Laplace => -beta.iter().map(|&b| b.abs() / scale).sum::<f64>(),
        PriorType::Cauchy => -beta
            .iter()
            .map(|&b| (1.0 + (b / scale).powi(2)).ln())
            .sum::<f64>(),
        PriorType::Horseshoe => -beta
            .iter()
            .map(|&b| (1.0 + (b / scale).powi(2)).ln())
            .sum::<f64>(),
        PriorType::Flat => 0.0,
    }
}

use crate::bayesian::{exp_survival_curve_summary, quantiles_two};

#[inline]
fn add_log_prior_gradient(beta: &[f64], prior_type: &PriorType, scale: f64, grad: &mut [f64]) {
    let inv_scale = 1.0 / scale;
    let scale_sq = scale * scale;
    match prior_type {
        PriorType::Normal => {
            let inv_scale_sq = 1.0 / scale_sq;
            for j in 0..beta.len() {
                grad[j] -= beta[j] * inv_scale_sq;
            }
        }
        PriorType::Laplace => {
            for j in 0..beta.len() {
                grad[j] -= beta[j].signum() * inv_scale;
            }
        }
        PriorType::Cauchy | PriorType::Horseshoe => {
            for j in 0..beta.len() {
                let b = beta[j];
                grad[j] -= 2.0 * b / (scale_sq + b * b);
            }
        }
        PriorType::Flat => {}
    }
}

#[cfg(test)]
fn log_prior_gradient(beta: &[f64], prior_type: &PriorType, scale: f64) -> Vec<f64> {
    let mut grad = vec![0.0; beta.len()];
    add_log_prior_gradient(beta, prior_type, scale, &mut grad);
    grad
}

#[cfg(test)]
fn log_likelihood(
    x: &[f64],
    n: usize,
    p: usize,
    time: &[f64],
    status: &[i32],
    beta: &[f64],
) -> f64 {
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let mut loglik = 0.0;
    let mut risk_sum = 0.0;

    for &i in &indices {
        let row = &x[i * p..(i + 1) * p];
        let mut e = 0.0;
        for j in 0..p {
            e += row[j] * beta[j];
        }
        let eta_i = e.clamp(-700.0, 700.0);
        risk_sum += eta_i.exp();
        if status[i] == 1 && risk_sum > 0.0 {
            loglik += eta_i - risk_sum.ln();
        }
    }

    loglik
}

#[cfg(test)]
fn log_likelihood_gradient(
    x: &[f64],
    n: usize,
    p: usize,
    time: &[f64],
    status: &[i32],
    beta: &[f64],
) -> Vec<f64> {
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let mut x_sorted = Vec::with_capacity(n * p);
    let mut status_sorted = Vec::with_capacity(n);
    for &i in &indices {
        x_sorted.extend_from_slice(&x[i * p..(i + 1) * p]);
        status_sorted.push(status[i]);
    }

    let mut event_x_sum = vec![0.0; p];
    for pos in 0..n {
        if status_sorted[pos] == 1 {
            let row = &x_sorted[pos * p..(pos + 1) * p];
            for j in 0..p {
                event_x_sum[j] += row[j];
            }
        }
    }

    let mut weighted_x = vec![0.0; p];
    let mut grad = vec![0.0; p];
    log_post_and_grad_sorted(
        &x_sorted,
        &status_sorted,
        n,
        p,
        &event_x_sum,
        beta,
        &PriorType::Flat,
        1.0,
        &mut weighted_x,
        &mut grad,
        false,
    );
    grad
}

/// Fixed-width register-resident specialization of `log_post_and_grad_sorted` for small `P`.
#[inline]
fn log_post_and_grad_fixed<const P: usize>(
    x_sorted: &[f64],
    status_sorted: &[i32],
    n_active: usize,
    event_x_sum: &[f64],
    beta: &[f64],
    prior_type: &PriorType,
    prior_scale: f64,
    grad_out: &mut [f64],
    compute_log_post: bool,
) -> f64 {
    let mut b = [0.0_f64; P];
    b.copy_from_slice(&beta[..P]);
    let mut wx = [0.0_f64; P];
    let mut g = [0.0_f64; P];
    g.copy_from_slice(&event_x_sum[..P]);

    let mut risk_sum = 0.0_f64;
    let mut loglik = 0.0_f64;

    for pos in 0..n_active {
        let row = &x_sorted[pos * P..(pos + 1) * P];
        let mut e = 0.0;
        for j in 0..P {
            e += row[j] * b[j];
        }
        let eta_i = e.clamp(-700.0, 700.0);
        let exp_e = eta_i.exp();
        risk_sum += exp_e;
        for j in 0..P {
            wx[j] += exp_e * row[j];
        }
        if status_sorted[pos] == 1 && risk_sum > 0.0 {
            if compute_log_post {
                loglik += eta_i - risk_sum.ln();
            }
            let inv_risk = 1.0 / risk_sum;
            for j in 0..P {
                g[j] -= wx[j] * inv_risk;
            }
        }
    }

    grad_out[..P].copy_from_slice(&g);
    add_log_prior_gradient(beta, prior_type, prior_scale, grad_out);

    if compute_log_post {
        loglik + log_prior(beta, prior_type, prior_scale)
    } else {
        0.0
    }
}

/// Fused Cox partial log-posterior and gradient on observations pre-sorted descending by time.
/// Zero heap allocations; computes log-posterior only when `compute_log_post` is true.
#[inline]
fn log_post_and_grad_sorted(
    x_sorted: &[f64],
    status_sorted: &[i32],
    n_active: usize,
    p: usize,
    event_x_sum: &[f64],
    beta: &[f64],
    prior_type: &PriorType,
    prior_scale: f64,
    weighted_x: &mut [f64],
    grad_out: &mut [f64],
    compute_log_post: bool,
) -> f64 {
    macro_rules! dispatch_p {
        ($($k:literal),+) => {
            match p {
                $($k => {
                    return log_post_and_grad_fixed::<$k>(
                        x_sorted,
                        status_sorted,
                        n_active,
                        event_x_sum,
                        beta,
                        prior_type,
                        prior_scale,
                        grad_out,
                        compute_log_post,
                    );
                })+
                _ => {}
            }
        };
    }
    dispatch_p!(1, 2, 3, 4, 5, 6, 7, 8);

    weighted_x.fill(0.0);
    grad_out.copy_from_slice(event_x_sum);

    let mut risk_sum = 0.0;
    let mut loglik = 0.0;

    for pos in 0..n_active {
        let row = &x_sorted[pos * p..(pos + 1) * p];
        let mut e = 0.0;
        for j in 0..p {
            e += row[j] * beta[j];
        }
        let eta_i = e.clamp(-700.0, 700.0);
        let exp_e = eta_i.exp();
        risk_sum += exp_e;

        for j in 0..p {
            weighted_x[j] += exp_e * row[j];
        }

        if status_sorted[pos] == 1 && risk_sum > 0.0 {
            if compute_log_post {
                loglik += eta_i - risk_sum.ln();
            }
            let inv_risk = 1.0 / risk_sum;
            for j in 0..p {
                grad_out[j] -= weighted_x[j] * inv_risk;
            }
        }
    }

    add_log_prior_gradient(beta, prior_type, prior_scale, grad_out);

    if compute_log_post {
        loglik + log_prior(beta, prior_type, prior_scale)
    } else {
        0.0
    }
}

fn run_chain_sorted(
    x_sorted: &[f64],
    status_sorted: &[i32],
    event_x_sum: &[f64],
    n_active: usize,
    p: usize,
    config: &BayesianCoxConfig,
    chain_id: usize,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let seed =
        config.seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED) + chain_id as u64 * 1000;
    let mut rng = crate::internal::rng::Rng::with_seed(seed);

    let mut beta = vec![0.0; p];
    let mut q = vec![0.0; p];
    let mut momentum = vec![0.0; p];
    let mut current_grad = vec![0.0; p];
    let mut proposed_grad = vec![0.0; p];
    let mut weighted_x = vec![0.0; p];

    let mut samples: Vec<Vec<f64>> = Vec::with_capacity(config.n_samples);
    let mut log_posteriors: Vec<f64> = Vec::with_capacity(config.n_samples);

    let mut step_size = 0.1;
    let n_leapfrog = 10usize;

    let mut current_log_post = log_post_and_grad_sorted(
        x_sorted,
        status_sorted,
        n_active,
        p,
        event_x_sum,
        &beta,
        &config.prior_type,
        config.prior_scale,
        &mut weighted_x,
        &mut current_grad,
        true,
    );

    let mut n_accepted = 0;
    for i in 0..(config.n_warmup + config.n_samples) {
        q.copy_from_slice(&beta);
        let mut kin_init = 0.0;
        for m_slot in momentum.iter_mut().take(p) {
            let m = sample_normal(&mut rng);
            *m_slot = m;
            kin_init += m * m;
        }
        let initial_h = -current_log_post + 0.5 * kin_init;

        let half_step = 0.5 * step_size;
        for j in 0..p {
            momentum[j] += half_step * current_grad[j];
        }

        let mut proposed_log_post = 0.0;
        for step in 0..n_leapfrog {
            for j in 0..p {
                q[j] += step_size * momentum[j];
            }

            let is_last = step + 1 == n_leapfrog;
            proposed_log_post = log_post_and_grad_sorted(
                x_sorted,
                status_sorted,
                n_active,
                p,
                event_x_sum,
                &q,
                &config.prior_type,
                config.prior_scale,
                &mut weighted_x,
                &mut proposed_grad,
                is_last,
            );

            for j in 0..p {
                momentum[j] += step_size * proposed_grad[j];
            }
        }

        let mut kin_final = 0.0;
        for j in 0..p {
            momentum[j] -= half_step * proposed_grad[j];
            kin_final += momentum[j] * momentum[j];
        }

        let final_h = -proposed_log_post + 0.5 * kin_final;
        let log_accept = initial_h - final_h;
        let accepted = rng.f64().ln() < log_accept;

        if accepted {
            std::mem::swap(&mut beta, &mut q);
            std::mem::swap(&mut current_grad, &mut proposed_grad);
            current_log_post = proposed_log_post;
            n_accepted += 1;
        }

        if i < config.n_warmup && (i + 1) % 50 == 0 {
            let accept_rate = n_accepted as f64 / 50.0;
            if accept_rate < config.target_accept - 0.1 {
                step_size *= 0.8;
            } else if accept_rate > config.target_accept + 0.1 {
                step_size *= 1.2;
            }
            n_accepted = 0;
        }

        if i >= config.n_warmup {
            samples.push(beta.clone());
            log_posteriors.push(current_log_post);
        }
    }

    (samples, log_posteriors)
}

fn compute_rhat_and_neff(chains: &[(Vec<Vec<f64>>, Vec<f64>)], p: usize) -> (Vec<f64>, Vec<f64>) {
    let n_chains = chains.len();
    let n_samples = chains[0].0.len();
    let total_samples = n_chains * n_samples;
    let inv_n_samples = 1.0 / n_samples as f64;
    let inv_n_chains = 1.0 / n_chains as f64;

    let compute_var = |j: usize| {
        let mut chain_means = Vec::with_capacity(n_chains);
        let mut all_samples = Vec::with_capacity(total_samples);
        for (chain, _) in chains {
            let mut sum = 0.0;
            for s in chain {
                let v = s[j];
                sum += v;
                all_samples.push(v);
            }
            chain_means.push(sum * inv_n_samples);
        }

        let overall_mean = chain_means.iter().sum::<f64>() * inv_n_chains;

        let b = n_samples as f64
            * chain_means
                .iter()
                .map(|&m| (m - overall_mean).powi(2))
                .sum::<f64>()
            / (n_chains - 1) as f64;

        let w: f64 = chains
            .iter()
            .zip(chain_means.iter())
            .map(|((chain, _), &mean)| {
                chain.iter().map(|s| (s[j] - mean).powi(2)).sum::<f64>() / (n_samples - 1) as f64
            })
            .sum::<f64>()
            * inv_n_chains;

        let var_plus = (n_samples as f64 - 1.0) * inv_n_samples * w + b * inv_n_samples;
        let rhat = if w > 0.0 { (var_plus / w).sqrt() } else { 1.0 };

        let var = all_samples
            .iter()
            .map(|&s| (s - overall_mean).powi(2))
            .sum::<f64>()
            / (total_samples - 1) as f64;

        let n_eff = if var < 1e-10 {
            total_samples as f64
        } else {
            let max_lag = (total_samples / 2).min(100);
            let mut rho_sum = 0.0;
            for lag in 1..max_lag {
                let mut autocorr = 0.0;
                let len = total_samples - lag;
                for i in 0..len {
                    autocorr +=
                        (all_samples[i] - overall_mean) * (all_samples[i + lag] - overall_mean);
                }
                autocorr /= len as f64 * var;
                if autocorr < 0.05 {
                    break;
                }
                rho_sum += autocorr;
            }
            let tau = 1.0 + 2.0 * rho_sum;
            (total_samples as f64 / tau).max(1.0)
        };

        (rhat, n_eff)
    };

    if p > 1 && p * total_samples >= 4096 {
        (0..p).into_par_iter().map(compute_var).unzip()
    } else {
        (0..p).map(compute_var).unzip()
    }
}

#[pyfunction]
#[pyo3(signature = (x, n_obs, n_vars, time, status, config))]
pub fn bayesian_cox(
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    time: Vec<f64>,
    status: Vec<i32>,
    config: &BayesianCoxConfig,
) -> PyResult<BayesianCoxResult> {
    if x.len() != n_obs * n_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x length must equal n_obs * n_vars",
        ));
    }

    let config = config.clone();

    Ok(crate::bayesian::detach_gil(move || {
        // Pre-sort observations once descending by time and truncate trailing censored rows.
        let mut indices: Vec<usize> = (0..n_obs).collect();
        indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

        let mut last_event = 0usize;
        let mut any_event = false;
        for (pos, &idx) in indices.iter().enumerate() {
            if status[idx] == 1 {
                last_event = pos;
                any_event = true;
            }
        }
        let n_active = if any_event { last_event + 1 } else { 0 };

        let mut x_sorted = Vec::with_capacity(n_active * n_vars);
        let mut status_sorted = Vec::with_capacity(n_active);
        let mut event_x_sum = vec![0.0; n_vars];
        for &idx in &indices[..n_active] {
            let row = &x[idx * n_vars..(idx + 1) * n_vars];
            x_sorted.extend_from_slice(row);
            let st = status[idx];
            status_sorted.push(st);
            if st == 1 {
                for j in 0..n_vars {
                    event_x_sum[j] += row[j];
                }
            }
        }

        let run_one_chain = |chain_id: usize| {
            run_chain_sorted(
                &x_sorted,
                &status_sorted,
                &event_x_sum,
                n_active,
                n_vars,
                &config,
                chain_id,
            )
        };
        let chains: Vec<(Vec<Vec<f64>>, Vec<f64>)> = if config.n_chains > 1 {
            (0..config.n_chains)
                .into_par_iter()
                .map(run_one_chain)
                .collect()
        } else {
            (0..config.n_chains).map(run_one_chain).collect()
        };

        let (rhat, n_eff) = compute_rhat_and_neff(&chains, n_vars);

        let total_cap: usize = chains.iter().map(|(s, _)| s.len()).sum();
        let mut all_samples = Vec::with_capacity(total_cap);
        let mut all_log_post = Vec::with_capacity(total_cap);
        for (s, lp) in chains {
            all_samples.extend(s);
            all_log_post.extend(lp);
        }

        let n_total = all_samples.len();
        let lower_idx = (n_total as f64 * 0.025) as usize;
        let upper_idx = (n_total as f64 * 0.975) as usize;

        let compute_stat = |j: usize| {
            let mut vals: Vec<f64> = all_samples.iter().map(|s| s[j]).collect();
            let mean = vals.iter().sum::<f64>() / n_total as f64;
            let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_total - 1) as f64;
            let (lo, hi) = quantiles_two(&mut vals, lower_idx, upper_idx);
            (mean, var.sqrt(), lo, hi)
        };
        let stats: Vec<(f64, f64, f64, f64)> = if n_vars > 1 && n_vars * n_total >= 4096 {
            (0..n_vars).into_par_iter().map(compute_stat).collect()
        } else {
            (0..n_vars).map(compute_stat).collect()
        };

        let mut posterior_mean = Vec::with_capacity(n_vars);
        let mut posterior_sd = Vec::with_capacity(n_vars);
        let mut credible_lower = Vec::with_capacity(n_vars);
        let mut credible_upper = Vec::with_capacity(n_vars);
        for (mean, sd, lo, hi) in stats {
            posterior_mean.push(mean);
            posterior_sd.push(sd);
            credible_lower.push(lo);
            credible_upper.push(hi);
        }

        let hazard_ratio_mean: Vec<f64> = posterior_mean.iter().map(|&b| b.exp()).collect();
        let hazard_ratio_lower: Vec<f64> = credible_lower.iter().map(|&b| b.exp()).collect();
        let hazard_ratio_upper: Vec<f64> = credible_upper.iter().map(|&b| b.exp()).collect();

        let mean_log_post = all_log_post.iter().sum::<f64>() / n_total as f64;
        let var_log_post = all_log_post
            .iter()
            .map(|&lp| (lp - mean_log_post).powi(2))
            .sum::<f64>()
            / n_total as f64;
        let waic = -2.0 * mean_log_post + 2.0 * var_log_post;
        let loo = waic;

        BayesianCoxResult {
            posterior_mean,
            posterior_sd,
            credible_lower,
            credible_upper,
            hazard_ratio_mean,
            hazard_ratio_lower,
            hazard_ratio_upper,
            samples: all_samples,
            log_posterior: all_log_post,
            waic,
            loo,
            rhat,
            n_eff,
        }
    }))
}

#[pyfunction]
pub fn bayesian_cox_predict_survival(
    result: &BayesianCoxResult,
    x_new: Vec<f64>,
    n_new: usize,
    n_vars: usize,
    baseline_hazard: Vec<f64>,
    time_points: Vec<f64>,
) -> PyResult<SurvivalCurveSummary> {
    let n_times = time_points.len();
    let n_samples = result.samples.len().min(500);
    let samples = &result.samples;

    Ok(crate::bayesian::detach_gil(|| {
        let step = samples.len() / n_samples;
        let lower_idx = (n_samples as f64 * 0.025) as usize;
        let upper_idx = (n_samples as f64 * 0.975) as usize;

        // Flatten subsampled beta matrix for cache-friendly inner loop.
        let p_eff = samples.first().map(|b| b.len().min(n_vars)).unwrap_or(0);
        let mut beta_sub = Vec::with_capacity(n_samples * p_eff);
        for s in 0..n_samples {
            beta_sub.extend_from_slice(&samples[s * step][..p_eff]);
        }

        // Since S(t) = exp(-H_0(t) * risk) is monotone decreasing in risk for H_0(t) >= 0
        // (and monotone increasing for H_0(t) < 0), survival quantiles map directly to order
        // statistics of `risk`.
        let bh = &baseline_hazard[..n_times];
        let any_neg_h = bh.iter().any(|&h| h < 0.0);

        let eval_subject = |i: usize| {
            let x_row = &x_new[i * n_vars..(i + 1) * n_vars];
            let mut risks = Vec::with_capacity(n_samples);
            for s in 0..n_samples {
                let b = &beta_sub[s * p_eff..(s + 1) * p_eff];
                let mut eta = 0.0;
                for j in 0..p_eff {
                    eta += x_row[j] * b[j];
                }
                risks.push(eta.exp());
            }
            exp_survival_curve_summary(&mut risks, bh, lower_idx, upper_idx, any_neg_h)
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
    fn test_log_prior_normal() {
        let beta = vec![0.5, -0.3, 0.2];
        let lp = log_prior(&beta, &PriorType::Normal, 2.5);
        assert!(lp < 0.0);
    }

    #[test]
    fn test_bayesian_cox_basic() {
        let x = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        let time = vec![1.0, 2.0, 3.0, 4.0];
        let status = vec![1, 1, 0, 1];

        let config =
            BayesianCoxConfig::new(PriorType::Normal, 2.5, 100, 50, 2, 0.8, Some(42)).unwrap();

        let result = bayesian_cox(x, 4, 2, time, status, &config).unwrap();
        assert_eq!(result.posterior_mean.len(), 2);
        assert_eq!(result.hazard_ratio_mean.len(), 2);
    }

    #[test]
    fn test_log_prior_all_types() {
        let beta = vec![0.5, -0.3, 0.2];
        let scale = 2.5;

        let lp_normal = log_prior(&beta, &PriorType::Normal, scale);
        assert!(lp_normal < 0.0);

        let lp_laplace = log_prior(&beta, &PriorType::Laplace, scale);
        assert!(lp_laplace < 0.0);

        let lp_cauchy = log_prior(&beta, &PriorType::Cauchy, scale);
        assert!(lp_cauchy < 0.0);

        let lp_horseshoe = log_prior(&beta, &PriorType::Horseshoe, scale);
        assert!(lp_horseshoe < 0.0);

        let lp_flat = log_prior(&beta, &PriorType::Flat, scale);
        assert!((lp_flat - 0.0).abs() < 1e-10);

        let zero_beta = vec![0.0, 0.0, 0.0];
        let lp_zero = log_prior(&zero_beta, &PriorType::Normal, scale);
        assert!((lp_zero - 0.0).abs() < 1e-10);
        assert!(lp_zero >= lp_normal);
    }

    #[test]
    fn test_log_prior_gradient_all_types() {
        let beta = vec![0.5, -0.3];
        let scale = 2.5;

        let grad_normal = log_prior_gradient(&beta, &PriorType::Normal, scale);
        assert_eq!(grad_normal.len(), 2);
        assert!(grad_normal[0] < 0.0);
        assert!(grad_normal[1] > 0.0);

        let grad_laplace = log_prior_gradient(&beta, &PriorType::Laplace, scale);
        assert_eq!(grad_laplace.len(), 2);
        assert!(grad_laplace[0] < 0.0);
        assert!(grad_laplace[1] > 0.0);

        let grad_cauchy = log_prior_gradient(&beta, &PriorType::Cauchy, scale);
        assert_eq!(grad_cauchy.len(), 2);

        let grad_horseshoe = log_prior_gradient(&beta, &PriorType::Horseshoe, scale);
        assert_eq!(grad_horseshoe.len(), 2);
        for i in 0..2 {
            assert!((grad_cauchy[i] - grad_horseshoe[i]).abs() < 1e-10);
        }

        let grad_flat = log_prior_gradient(&beta, &PriorType::Flat, scale);
        assert!(grad_flat.iter().all(|&g| g.abs() < 1e-10));
    }

    #[test]
    fn test_bayesian_cox_laplace_prior() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let event = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let covariates = vec![1.0, 0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0];

        let config =
            BayesianCoxConfig::new(PriorType::Laplace, 1.0, 200, 100, 2, 0.8, Some(42)).unwrap();

        let result = bayesian_cox(covariates, 10, 1, time, event, &config).unwrap();
        assert_eq!(result.posterior_mean.len(), 1);
        assert_eq!(result.posterior_sd.len(), 1);
        assert!(result.posterior_sd[0] > 0.0);
        assert_eq!(result.credible_lower.len(), 1);
        assert_eq!(result.credible_upper.len(), 1);
        assert!(result.credible_lower[0] <= result.posterior_mean[0]);
        assert!(result.credible_upper[0] >= result.posterior_mean[0]);
    }

    #[test]
    fn test_bayesian_cox_flat_prior() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let event = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let covariates = vec![1.0, 0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0];

        let config =
            BayesianCoxConfig::new(PriorType::Flat, 2.5, 200, 100, 2, 0.8, Some(42)).unwrap();

        let result = bayesian_cox(covariates, 10, 1, time, event, &config).unwrap();
        assert_eq!(result.posterior_mean.len(), 1);
        assert!(result.hazard_ratio_mean[0] > 0.0);
        assert!(result.hazard_ratio_lower[0] > 0.0);
        assert!(result.hazard_ratio_upper[0] > 0.0);
        assert!(result.hazard_ratio_lower[0] <= result.hazard_ratio_mean[0]);
        assert!(result.hazard_ratio_upper[0] >= result.hazard_ratio_mean[0]);
    }

    #[test]
    fn test_bayesian_cox_output_dimensions_multi_covariate() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let event = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let covariates = vec![
            1.0, 0.2, 0.5, 0.5, 0.8, 0.3, 0.0, 0.5, 1.0, 1.0, 0.9, 0.1, 0.5, 0.3, 0.7, 0.5, 1.0,
            0.6, 1.0, 0.4, 0.0, 0.7, 0.0, 0.2, 0.0, 0.9, 0.5, 0.8, 0.0, 0.0,
        ];
        let n_vars = 3;

        let config =
            BayesianCoxConfig::new(PriorType::Normal, 2.5, 200, 100, 2, 0.8, Some(42)).unwrap();

        let result = bayesian_cox(covariates, 10, n_vars, time, event, &config).unwrap();
        assert_eq!(result.posterior_mean.len(), n_vars);
        assert_eq!(result.posterior_sd.len(), n_vars);
        assert_eq!(result.credible_lower.len(), n_vars);
        assert_eq!(result.credible_upper.len(), n_vars);
        assert_eq!(result.hazard_ratio_mean.len(), n_vars);
        assert_eq!(result.hazard_ratio_lower.len(), n_vars);
        assert_eq!(result.hazard_ratio_upper.len(), n_vars);
        assert_eq!(result.rhat.len(), n_vars);
        assert_eq!(result.n_eff.len(), n_vars);
        assert_eq!(result.samples.len(), 200 * 2);

        for j in 0..n_vars {
            assert!(result.posterior_sd[j] >= 0.0);
            assert!(result.credible_lower[j] <= result.credible_upper[j]);
            assert!(result.rhat[j] > 0.0);
            assert!(result.n_eff[j] > 0.0);
        }
    }

    #[test]
    fn test_bayesian_cox_invalid_x_length() {
        let time = vec![1.0, 2.0, 3.0];
        let status = vec![1, 0, 1];
        let x = vec![1.0, 2.0];

        let config =
            BayesianCoxConfig::new(PriorType::Normal, 2.5, 100, 50, 2, 0.8, Some(42)).unwrap();

        let result = bayesian_cox(x, 3, 1, time, status, &config);
        assert!(result.is_err());
    }

    #[test]
    fn test_bayesian_cox_config_invalid_prior_scale() {
        let result = BayesianCoxConfig::new(PriorType::Normal, 0.0, 100, 50, 2, 0.8, Some(42));
        assert!(result.is_err());

        let result = BayesianCoxConfig::new(PriorType::Normal, -1.0, 100, 50, 2, 0.8, Some(42));
        assert!(result.is_err());
    }

    #[test]
    fn test_bayesian_cox_predict_survival_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let event = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let covariates = vec![1.0, 0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0];

        let config =
            BayesianCoxConfig::new(PriorType::Normal, 2.5, 200, 100, 2, 0.8, Some(42)).unwrap();

        let result = bayesian_cox(covariates, 10, 1, time, event, &config).unwrap();

        let x_new = vec![0.5, 1.0];
        let baseline_hazard = vec![0.01, 0.02, 0.03, 0.05, 0.08];
        let time_points = vec![1.0, 3.0, 5.0, 7.0, 10.0];

        let (surv_mean, surv_lower, surv_upper) =
            bayesian_cox_predict_survival(&result, x_new, 2, 1, baseline_hazard, time_points)
                .unwrap();

        assert_eq!(surv_mean.len(), 2);
        assert_eq!(surv_lower.len(), 2);
        assert_eq!(surv_upper.len(), 2);
        assert_eq!(surv_mean[0].len(), 5);

        for i in 0..2 {
            for t in 0..5 {
                assert!(surv_mean[i][t] >= 0.0 && surv_mean[i][t] <= 1.0);
                assert!(surv_lower[i][t] <= surv_upper[i][t]);
            }
        }
    }

    #[test]
    fn test_log_likelihood_basic() {
        let x = vec![1.0, 0.0, 1.0, 0.0];
        let time = vec![1.0, 2.0, 3.0, 4.0];
        let status = vec![1, 1, 0, 1];
        let beta = vec![0.0];

        let ll = log_likelihood(&x, 4, 1, &time, &status, &beta);
        assert!(ll.is_finite());
        assert!(ll <= 0.0);
    }

    #[test]
    fn test_log_likelihood_gradient_finite() {
        let x = vec![1.0, 0.0, 1.0, 0.0];
        let time = vec![1.0, 2.0, 3.0, 4.0];
        let status = vec![1, 1, 0, 1];
        let beta = vec![0.5];

        let grad = log_likelihood_gradient(&x, 4, 1, &time, &status, &beta);
        assert_eq!(grad.len(), 1);
        assert!(grad[0].is_finite());
    }

    #[test]
    fn test_bayesian_cox_horseshoe_prior() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let event = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let covariates = vec![1.0, 0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0];

        let config =
            BayesianCoxConfig::new(PriorType::Horseshoe, 1.0, 200, 100, 2, 0.8, Some(42)).unwrap();

        let result = bayesian_cox(covariates, 10, 1, time, event, &config).unwrap();
        assert_eq!(result.posterior_mean.len(), 1);
        assert!(result.waic.is_finite());
        assert!(result.loo.is_finite());
        assert!((result.waic - result.loo).abs() < 1e-10);
    }

    #[test]
    fn test_bayesian_cox_predict_negative_baseline_hazard_quantiles() {
        let n = 40usize;
        let samples: Vec<Vec<f64>> = (0..n)
            .map(|s| vec![-0.8 + 0.045 * s as f64, 0.3 - 0.02 * s as f64])
            .collect();
        let dummy = BayesianCoxResult {
            posterior_mean: vec![0.0; 2],
            posterior_sd: vec![1.0; 2],
            credible_lower: vec![-1.0; 2],
            credible_upper: vec![1.0; 2],
            hazard_ratio_mean: vec![1.0; 2],
            hazard_ratio_lower: vec![0.5; 2],
            hazard_ratio_upper: vec![2.0; 2],
            samples: samples.clone(),
            log_posterior: vec![0.0; n],
            waic: 0.0,
            loo: 0.0,
            rhat: vec![1.0; 2],
            n_eff: vec![40.0; 2],
        };
        let x_new = vec![0.7, -0.4, -1.1, 0.9];
        let bh = vec![-0.25, -0.05, 0.0, 0.05, 0.25];
        let (m, l, u) = bayesian_cox_predict_survival(
            &dummy,
            x_new.clone(),
            2,
            2,
            bh.clone(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
        )
        .unwrap();
        let (lo_i, hi_i) = ((n as f64 * 0.025) as usize, (n as f64 * 0.975) as usize);
        for i in 0..2 {
            for (t, &h) in bh.iter().enumerate() {
                let mut vals: Vec<f64> = samples
                    .iter()
                    .map(|b| (-h * (x_new[i * 2] * b[0] + x_new[i * 2 + 1] * b[1]).exp()).exp())
                    .collect();
                let em = vals.iter().sum::<f64>() / n as f64;
                vals.sort_by(f64::total_cmp);
                assert!(
                    (m[i][t] - em).abs() < 1e-12
                        && (l[i][t] - vals[lo_i]).abs() < 1e-12
                        && (u[i][t] - vals[hi_i.min(n - 1)]).abs() < 1e-12
                );
            }
        }
    }
}
