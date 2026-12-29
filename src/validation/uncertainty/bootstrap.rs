#[pyfunction]
#[pyo3(signature = (
    cal_time,
    cal_event,
    cal_predictions,
    test_predictions,
    config
))]
pub fn conformal_survival(
    cal_time: Vec<f64>,
    cal_event: Vec<i32>,
    cal_predictions: Vec<f64>,
    test_predictions: Vec<f64>,
    config: ConformalSurvivalConfig,
) -> PyResult<ConformalSurvivalResult> {
    let n_cal = cal_time.len();
    let n_test = test_predictions.len();

    if n_cal == 0 || n_test == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Calibration and test sets must be non-empty",
        ));
    }
    crate::internal::validation::validate_length(n_cal, cal_event.len(), "cal_event")?;
    crate::internal::validation::validate_length(n_cal, cal_predictions.len(), "cal_predictions")?;
    crate::internal::validation::validate_finite(&cal_time, "cal_time")?;
    crate::internal::validation::validate_non_negative(&cal_time, "cal_time")?;
    crate::internal::validation::validate_binary_i32(&cal_event, "cal_event")?;
    validate_finite_vector(&cal_predictions, "cal_predictions")?;
    validate_finite_vector(&test_predictions, "test_predictions")?;
    validate_probability_open(config.alpha, "alpha")?;
    validate_conformal_method(&config.method)?;

    if config.n_bootstrap == 0 {
        return Err(uncertainty_value_error("n_bootstrap must be positive"));
    }
    if config.method == "censoring_adjusted" && !cal_time.iter().any(|&time| time > 0.0) {
        return Err(uncertainty_value_error(
            "cal_time must contain a positive value for censoring_adjusted method",
        ));
    }

    let scores = compute_conformity_scores(&cal_time, &cal_event, &cal_predictions, &config.method);

    let quantile_idx = ((n_cal as f64 + 1.0) * (1.0 - config.alpha)).ceil() as usize;
    let quantile_idx = quantile_idx.min(scores.len()).saturating_sub(1);

    let mut sorted_scores = scores.clone();
    sorted_scores.sort_by(f64::total_cmp);
    let q = sorted_scores[quantile_idx];

    let mut lower_bounds = Vec::with_capacity(n_test);
    let mut upper_bounds = Vec::with_capacity(n_test);
    let mut interval_widths = Vec::with_capacity(n_test);

    for pred in &test_predictions {
        let lower = (pred - q).max(0.0);
        let upper = pred + q;

        interval_widths.push(upper - lower);
        lower_bounds.push(lower);
        upper_bounds.push(upper);
    }

    let coverage = compute_coverage(&lower_bounds, &upper_bounds, &cal_time);

    Ok(ConformalSurvivalResult {
        lower_bounds,
        upper_bounds,
        point_predictions: test_predictions,
        coverage,
        interval_widths,
        calibration_scores: scores,
    })
}

fn generate_dirichlet_weights(n: usize, rng: &mut crate::internal::rng::Rng) -> Vec<f64> {
    let mut weights: Vec<f64> = (0..n)
        .map(|_| {
            let u: f64 = rng.f64().max(1e-10);
            -u.ln()
        })
        .collect();

    let sum: f64 = weights.iter().sum();
    for w in &mut weights {
        *w /= sum;
    }

    weights
}

struct PresortedWeightedKm {
    sorted_indices: Vec<usize>,
    time_groups: Vec<(f64, usize, usize)>,
    eval_order: Vec<usize>,
}

impl PresortedWeightedKm {
    fn new(time: &[f64], eval_times: &[f64]) -> Self {
        let mut sorted_indices: Vec<usize> = (0..time.len()).collect();
        sorted_indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

        let mut time_groups = Vec::new();
        let mut group_start = 0usize;
        while group_start < sorted_indices.len() {
            let current_time = time[sorted_indices[group_start]];
            let mut group_end = group_start + 1;
            while group_end < sorted_indices.len()
                && crate::constants::same_time(time[sorted_indices[group_end]], current_time)
            {
                group_end += 1;
            }
            time_groups.push((current_time, group_start, group_end));
            group_start = group_end;
        }

        let mut eval_order: Vec<usize> = (0..eval_times.len()).collect();
        eval_order.sort_by(|&a, &b| eval_times[a].total_cmp(&eval_times[b]));

        Self {
            sorted_indices,
            time_groups,
            eval_order,
        }
    }

    fn evaluate(&self, event: &[i32], weights: &[f64], eval_times: &[f64]) -> Vec<f64> {
        let mut survival = vec![1.0; eval_times.len()];
        let mut surv_prob = 1.0;
        let mut at_risk_weight: f64 = weights.iter().sum();
        let mut eval_cursor = 0usize;

        for &(current_time, group_start, group_end) in &self.time_groups {
            while eval_cursor < self.eval_order.len() {
                let eval_idx = self.eval_order[eval_cursor];
                let eval_t = eval_times[eval_idx];
                if eval_t < current_time && !crate::constants::same_time(eval_t, current_time) {
                    survival[eval_idx] = surv_prob;
                    eval_cursor += 1;
                } else {
                    break;
                }
            }

            let mut event_weight = 0.0;
            let mut group_weight = 0.0;
            for &idx in &self.sorted_indices[group_start..group_end] {
                let w = weights[idx];
                group_weight += w;
                if event[idx] == 1 {
                    event_weight += w;
                }
            }

            if at_risk_weight > 0.0 && event_weight > 0.0 {
                surv_prob *= 1.0 - (event_weight / at_risk_weight).min(1.0);
            }

            while eval_cursor < self.eval_order.len() {
                let eval_idx = self.eval_order[eval_cursor];
                if crate::constants::same_time(eval_times[eval_idx], current_time) {
                    survival[eval_idx] = surv_prob;
                    eval_cursor += 1;
                } else {
                    break;
                }
            }

            at_risk_weight = (at_risk_weight - group_weight).max(0.0);
        }

        for &eval_idx in &self.eval_order[eval_cursor..] {
            survival[eval_idx] = surv_prob;
        }

        survival
    }
}

#[cfg(test)]
fn weighted_kaplan_meier(
    time: &[f64],
    event: &[i32],
    weights: &[f64],
    eval_times: &[f64],
) -> Vec<f64> {
    PresortedWeightedKm::new(time, eval_times).evaluate(event, weights, eval_times)
}

fn validate_bayesian_bootstrap_inputs(
    time: &[f64],
    event: &[i32],
    eval_times: &[f64],
    config: &BayesianBootstrapConfig,
) -> PyResult<()> {
    crate::internal::validation::validate_non_empty(time, "time")?;
    crate::internal::validation::validate_length(time.len(), event.len(), "event")?;
    crate::internal::validation::validate_non_empty(eval_times, "eval_times")?;
    crate::internal::validation::validate_finite(time, "time")?;
    crate::internal::validation::validate_non_negative(time, "time")?;
    crate::internal::validation::validate_finite(eval_times, "eval_times")?;
    crate::internal::validation::validate_non_negative(eval_times, "eval_times")?;
    crate::internal::validation::validate_binary_i32(event, "event")?;
    crate::internal::validation::validate_confidence_level(config.confidence_level)?;

    if config.n_bootstrap == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "n_bootstrap must be positive",
        ));
    }

    Ok(())
}

#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    eval_times,
    config
))]
pub fn bayesian_bootstrap_survival(
    time: Vec<f64>,
    event: Vec<i32>,
    eval_times: Vec<f64>,
    config: BayesianBootstrapConfig,
) -> PyResult<BayesianBootstrapResult> {
    validate_bayesian_bootstrap_inputs(&time, &event, &eval_times, &config)?;

    let mut rng = if let Some(seed) = config.seed {
        crate::internal::rng::Rng::with_seed(seed)
    } else {
        crate::internal::rng::Rng::new()
    };

    let n_times = eval_times.len();
    let n_boot = config.n_bootstrap;
    let presorted = PresortedWeightedKm::new(&time, &eval_times);

    let weights_batch: Vec<Vec<f64>> = (0..n_boot)
        .map(|_| generate_dirichlet_weights(time.len(), &mut rng))
        .collect();

    let posterior_samples: Vec<Vec<f64>> = if n_boot * time.len() >= 16_384 {
        weights_batch
            .par_iter()
            .map(|weights| presorted.evaluate(&event, weights, &eval_times))
            .collect()
    } else {
        weights_batch
            .iter()
            .map(|weights| presorted.evaluate(&event, weights, &eval_times))
            .collect()
    };

    let alpha = 1.0 - config.confidence_level;
    let max_idx = n_boot - 1;
    let lower_idx = ((n_boot as f64 * (alpha / 2.0)).floor() as usize).min(max_idx);
    let upper_idx = ((n_boot as f64 * (1.0 - alpha / 2.0)).ceil() as usize).min(max_idx);
    let q05_idx = ((n_boot as f64 * 0.05).floor() as usize).min(max_idx);
    let q25_idx = ((n_boot as f64 * 0.25).floor() as usize).min(max_idx);
    let q75_idx = ((n_boot as f64 * 0.75).floor() as usize).min(max_idx);
    let q95_idx = ((n_boot as f64 * 0.95).floor() as usize).min(max_idx);
    let inv_boot = 1.0 / n_boot as f64;

    let summarize_time = |t: usize, values: &mut Vec<f64>| -> [f64; 7] {
        values.clear();
        let mut sum = 0.0;
        for s in &posterior_samples {
            let v = s[t];
            sum += v;
            values.push(v);
        }
        values.sort_unstable_by(f64::total_cmp);
        [
            sum * inv_boot,
            values[lower_idx],
            values[upper_idx],
            values[q25_idx],
            values[q75_idx],
            values[q05_idx],
            values[q95_idx],
        ]
    };

    let summaries: Vec<[f64; 7]> = if n_times * n_boot >= 8192 {
        (0..n_times)
            .into_par_iter()
            .map_init(
                || Vec::with_capacity(n_boot),
                |buf, t| summarize_time(t, buf),
            )
            .collect()
    } else {
        let mut buf = Vec::with_capacity(n_boot);
        (0..n_times).map(|t| summarize_time(t, &mut buf)).collect()
    };

    let mut mean_survival = Vec::with_capacity(n_times);
    let mut lower_ci = Vec::with_capacity(n_times);
    let mut upper_ci = Vec::with_capacity(n_times);
    let mut b50_lo = Vec::with_capacity(n_times);
    let mut b50_hi = Vec::with_capacity(n_times);
    let mut b90_lo = Vec::with_capacity(n_times);
    let mut b90_hi = Vec::with_capacity(n_times);
    for row in summaries {
        mean_survival.push(row[0]);
        lower_ci.push(row[1]);
        upper_ci.push(row[2]);
        b50_lo.push(row[3]);
        b50_hi.push(row[4]);
        b90_lo.push(row[5]);
        b90_hi.push(row[6]);
    }

    let mut credible_bands = HashMap::with_capacity(4);
    credible_bands.insert("50%_lower".to_string(), b50_lo);
    credible_bands.insert("50%_upper".to_string(), b50_hi);
    credible_bands.insert("90%_lower".to_string(), b90_lo);
    credible_bands.insert("90%_upper".to_string(), b90_hi);

    Ok(BayesianBootstrapResult {
        mean_survival,
        lower_ci,
        upper_ci,
        time_points: eval_times,
        posterior_samples,
        credible_bands,
    })
}

fn simple_cox_predictions_presorted(
    time: &[f64],
    event: &[i32],
    covariates: &[Vec<f64>],
    sorted_indices: &[usize],
    skip_idx: Option<usize>,
) -> Vec<f64> {
    let n_active = time.len() - usize::from(skip_idx.is_some());
    if n_active == 0 {
        return vec![];
    }

    let p = covariates.first().map_or(0, Vec::len);
    if p == 0 {
        let mut sum_time = 0.0;
        for (i, &t) in time.iter().enumerate() {
            if skip_idx != Some(i) {
                sum_time += t;
            }
        }
        return vec![sum_time / n_active as f64; n_active];
    }

    let beta = estimate_cox_coefficients_presorted(event, covariates, sorted_indices, skip_idx);

    let mut linear_pred = Vec::with_capacity(n_active);
    let mut lp_sum = 0.0;
    let mut event_time_sum = 0.0;
    let mut event_count = 0usize;
    for i in 0..time.len() {
        if skip_idx == Some(i) {
            continue;
        }
        let cov = &covariates[i];
        let mut lp = 0.0;
        for k in 0..p {
            lp += cov[k] * beta[k];
        }
        lp_sum += lp;
        linear_pred.push(lp);
        if event[i] == 1 {
            event_time_sum += time[i];
            event_count += 1;
        }
    }

    let mean_lp = lp_sum / n_active as f64;
    let baseline_mean = event_time_sum / event_count.max(1) as f64;

    for lp in &mut linear_pred {
        *lp = baseline_mean * (mean_lp - *lp).exp();
    }
    linear_pred
}

fn estimate_cox_coefficients_presorted(
    event: &[i32],
    covariates: &[Vec<f64>],
    sorted_indices: &[usize],
    skip_idx: Option<usize>,
) -> Vec<f64> {
    let p = covariates[0].len();
    let mut beta: Vec<f64> = vec![0.0; p];
    let mut gradient: Vec<f64> = vec![0.0; p];
    let mut weighted_cov_sum: Vec<f64> = vec![0.0; p];

    let learning_rate = 0.01;
    let max_iter = 100;

    for _ in 0..max_iter {
        gradient.fill(0.0);
        weighted_cov_sum.fill(0.0);
        let mut risk_sum = 0.0;

        for &i in sorted_indices {
            if skip_idx == Some(i) {
                continue;
            }
            let cov = &covariates[i];
            let mut lp = 0.0;
            for k in 0..p {
                lp += cov[k] * beta[k];
            }
            let exp_lp = lp.exp();
            risk_sum += exp_lp;
            for k in 0..p {
                weighted_cov_sum[k] += cov[k] * exp_lp;
            }

            if event[i] == 1 {
                let inv_risk = 1.0 / risk_sum;
                for k in 0..p {
                    gradient[k] += cov[k] - weighted_cov_sum[k] * inv_risk;
                }
            }
        }

        for k in 0..p {
            beta[k] += learning_rate * gradient[k];
        }
    }

    beta
}

#[inline]
fn compute_kernel_weight(target: &[f64], reference: &[f64]) -> f64 {
    let bandwidth = 1.0;
    let dist_sq: f64 = target
        .iter()
        .zip(reference.iter())
        .map(|(t, r)| (t - r).powi(2))
        .sum();
    (-dist_sq / (2.0 * bandwidth * bandwidth)).exp()
}

fn kernel_weighted_prediction_skip(
    target: &[f64],
    reference: &[Vec<f64>],
    predictions: &[f64],
    skip_idx: usize,
) -> f64 {
    let mut weighted_sum = 0.0;
    let mut weight_sum = 0.0;
    let mut pred_idx = 0usize;

    for (src, ref_cov) in reference.iter().enumerate() {
        if src == skip_idx {
            continue;
        }
        let weight = compute_kernel_weight(target, ref_cov);
        weighted_sum += predictions[pred_idx] * weight;
        weight_sum += weight;
        pred_idx += 1;
    }

    if weight_sum > 0.0 {
        weighted_sum / weight_sum
    } else {
        predictions.first().copied().unwrap_or(0.0)
    }
}
