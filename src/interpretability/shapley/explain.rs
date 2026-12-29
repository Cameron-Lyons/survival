fn compute_shap_inner_nonfinite(
    predictions_explain: &[f64],
    predictions_background: &[f64],
    n_explain: usize,
    n_background: usize,
    n_features: usize,
    n_times: usize,
    n_coalitions: usize,
    seed: u64,
) -> ShapComputation {
    let base_value = compute_base_value(predictions_background, n_background, n_times);
    if n_explain == 0 || n_features == 0 || n_times == 0 {
        return (
            vec![vec![vec![0.0; n_times]; n_features]; n_explain],
            base_value,
        );
    }

    let weight_table = shapley_kernel_weight_table(n_features);
    let (coalitions, coalition_sizes) = sample_coalitions(n_features, n_coalitions, seed);

    let n_coal = coalitions.len();
    let mut xtwx_base = vec![0.0; n_features * n_features];
    for (c_idx, coalition) in coalitions.iter().enumerate() {
        let w = weight_table[coalition_sizes[c_idx]];
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        for j in 0..n_features {
            if !coalition[j] {
                continue;
            }
            for k in 0..n_features {
                if coalition[k] {
                    xtwx_base[j * n_features + k] += w;
                }
            }
        }
    }
    for j in 0..n_features {
        xtwx_base[j * n_features + j] += 1e-8;
    }

    let mut shap_values = vec![vec![vec![0.0; n_times]; n_features]; n_explain];
    let total_f = n_features as f64;

    for sample_idx in 0..n_explain {
        for t in 0..n_times {
            let pred_exp = predictions_explain[sample_idx * n_times + t];
            let bv = base_value[t];
            let mut xtwy = vec![0.0; n_features];

            for c_idx in 0..n_coal {
                let k = coalition_sizes[c_idx];
                let w = weight_table[k];
                if !w.is_finite() || w <= 0.0 {
                    continue;
                }
                let mut coal_pred = 0.0;
                let w_exp = k as f64 / total_f;
                let w_bg = (n_features - k) as f64 / total_f;
                for bg_idx in 0..n_background {
                    let pred_bg = predictions_background[bg_idx * n_times + t];
                    let pred = w_exp * pred_exp + w_bg * pred_bg;
                    coal_pred += pred / n_background as f64;
                }
                let y_c = coal_pred - bv;
                let wy = w * y_c;
                for f_idx in 0..n_features {
                    if coalitions[c_idx][f_idx] {
                        xtwy[f_idx] += wy;
                    }
                }
            }

            let mut xtwx = xtwx_base.clone();
            let shap_t = solve_positive_definite(&mut xtwx, &xtwy, n_features);
            for (f_idx, &val) in shap_t.iter().enumerate() {
                shap_values[sample_idx][f_idx][t] = val;
            }
        }
    }

    (shap_values, base_value)
}

fn compute_shap_inner(
    _x_explain: &[f64],
    _x_background: &[f64],
    predictions_explain: &[f64],
    predictions_background: &[f64],
    time_points: &[f64],
    n_explain: usize,
    n_background: usize,
    n_features: usize,
    n_coalitions: usize,
    seed: u64,
    parallel: bool,
) -> ShapComputation {
    let n_times = time_points.len();
    if !predictions_explain.iter().all(|x| x.is_finite())
        || !predictions_background.iter().all(|x| x.is_finite())
    {
        return compute_shap_inner_nonfinite(
            predictions_explain,
            predictions_background,
            n_explain,
            n_background,
            n_features,
            n_times,
            n_coalitions,
            seed,
        );
    }

    let base_value = compute_base_value(predictions_background, n_background, n_times);

    if n_explain == 0 || n_features == 0 || n_times == 0 {
        return (
            vec![vec![vec![0.0; n_times]; n_features]; n_explain],
            base_value,
        );
    }

    let Some(base_weights) = compute_shap_linear_weights(n_features, n_coalitions, seed) else {
        return (
            vec![vec![vec![0.0; n_times]; n_features]; n_explain],
            base_value,
        );
    };

    let build_sample = |sample_idx: usize| -> Vec<Vec<f64>> {
        let pred_row = &predictions_explain[sample_idx * n_times..(sample_idx + 1) * n_times];
        let deltas: Vec<f64> = pred_row
            .iter()
            .zip(base_value.iter())
            .map(|(&p, &b)| p - b)
            .collect();
        base_weights
            .iter()
            .map(|&bw| deltas.iter().map(|&d| bw * d).collect())
            .collect()
    };

    let shap_values = if parallel
        && n_explain >= 4
        && n_explain.saturating_mul(n_features).saturating_mul(n_times) >= 16_384
    {
        (0..n_explain).into_par_iter().map(build_sample).collect()
    } else {
        (0..n_explain).map(build_sample).collect()
    };

    (shap_values, base_value)
}

#[pyfunction]
#[pyo3(signature = (
    x_explain,
    x_background,
    predictions_explain,
    predictions_background,
    time_points,
    n_explain,
    n_background,
    n_features,
    config=None,
    aggregation_method=None
))]
pub fn survshap(
    x_explain: Vec<f64>,
    x_background: Vec<f64>,
    predictions_explain: Vec<f64>,
    predictions_background: Vec<f64>,
    time_points: Vec<f64>,
    n_explain: usize,
    n_background: usize,
    n_features: usize,
    config: Option<&SurvShapConfig>,
    aggregation_method: Option<AggregationMethod>,
) -> PyResult<SurvShapResult> {
    let n_times = time_points.len();

    if x_explain.len() != n_explain * n_features {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x_explain length must equal n_explain * n_features",
        ));
    }
    if x_background.len() != n_background * n_features {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x_background length must equal n_background * n_features",
        ));
    }
    if predictions_explain.len() != n_explain * n_times {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "predictions_explain length must equal n_explain * n_times",
        ));
    }
    if predictions_background.len() != n_background * n_times {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "predictions_background length must equal n_background * n_times",
        ));
    }

    let default_config = SurvShapConfig::new(2048, 100, None, true)?;
    let cfg = config.unwrap_or(&default_config).clone();

    let seed = cfg.seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED);

    crate::interpretability::detach_gil(move || {
        let (shap_values, base_value) = compute_shap_inner(
            &x_explain,
            &x_background,
            &predictions_explain,
            &predictions_background,
            &time_points,
            n_explain,
            n_background,
            n_features,
            cfg.n_coalitions,
            seed,
            cfg.parallel,
        );

        let aggregated_importance = aggregation_method.map(|method| {
            aggregate_shap_values(&shap_values, &time_points, method, n_features, n_times)
        });

        Ok(SurvShapResult {
            shap_values,
            base_value,
            time_points,
            aggregated_importance,
        })
    })
}

#[pyfunction]
#[pyo3(signature = (
    x_explain,
    x_background,
    predictions_explain,
    predictions_background,
    time_points,
    n_explain,
    n_background,
    n_features,
    n_bootstrap=100,
    confidence_level=0.95,
    config=None
))]
pub fn survshap_bootstrap(
    x_explain: Vec<f64>,
    x_background: Vec<f64>,
    predictions_explain: Vec<f64>,
    predictions_background: Vec<f64>,
    time_points: Vec<f64>,
    n_explain: usize,
    n_background: usize,
    n_features: usize,
    n_bootstrap: usize,
    confidence_level: f64,
    config: Option<&SurvShapConfig>,
) -> PyResult<BootstrapSurvShapResult> {
    let n_times = time_points.len();

    if x_explain.len() != n_explain * n_features {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x_explain length must equal n_explain * n_features",
        ));
    }
    if x_background.len() != n_background * n_features {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x_background length must equal n_background * n_features",
        ));
    }
    if predictions_explain.len() != n_explain * n_times {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "predictions_explain length must equal n_explain * n_times",
        ));
    }
    if predictions_background.len() != n_background * n_times {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "predictions_background length must equal n_background * n_times",
        ));
    }
    if !(0.0..1.0).contains(&confidence_level) {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "confidence_level must be between 0 and 1",
        ));
    }

    let default_config = SurvShapConfig::new(2048, 100, None, true)?;
    let cfg = config.unwrap_or(&default_config).clone();
    let base_seed = cfg.seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED);

    crate::interpretability::detach_gil(move || {
        let base_value = compute_base_value(&predictions_background, n_background, n_times);

        if n_bootstrap == 0 || n_explain == 0 || n_features == 0 || n_times == 0 {
            return Ok(BootstrapSurvShapResult {
                shap_values_mean: vec![vec![vec![0.0; n_times]; n_features]; n_explain],
                shap_values_std: vec![vec![vec![0.0; n_times]; n_features]; n_explain],
                shap_values_lower: vec![vec![vec![0.0; n_times]; n_features]; n_explain],
                shap_values_upper: vec![vec![vec![0.0; n_times]; n_features]; n_explain],
                base_value,
                time_points,
                n_bootstrap,
                confidence_level,
            });
        }

        let preds_bg_ref = &predictions_background;
        let preds_exp_ref = &predictions_explain;

        let run_boot = |b: usize| {
            let seed = base_seed.wrapping_add(b as u64);
            let mut rng = crate::internal::rng::Rng::with_seed(seed);

            let mut boot_base = vec![0.0; n_times];
            for _ in 0..n_background {
                let idx = rng.usize(0..n_background);
                let row = &preds_bg_ref[idx * n_times..(idx + 1) * n_times];
                for t in 0..n_times {
                    boot_base[t] += row[t];
                }
            }
            let denom = n_background as f64;
            for v in &mut boot_base {
                *v /= denom;
            }

            let weights = compute_shap_linear_weights(n_features, cfg.n_coalitions, seed);
            (weights, boot_base)
        };
        let boot_work = n_bootstrap.saturating_mul(
            n_background
                .saturating_mul(n_times)
                .saturating_add(cfg.n_coalitions.saturating_mul(n_features)),
        );
        let boot_params: Vec<(Option<Vec<f64>>, Vec<f64>)> =
            if n_bootstrap > 1 && boot_work >= 32_768 {
                (0..n_bootstrap).into_par_iter().map(run_boot).collect()
            } else {
                (0..n_bootstrap).map(run_boot).collect()
            };

        let alpha = 1.0 - confidence_level;
        let lower_idx =
            (((alpha / 2.0) * n_bootstrap as f64).floor() as usize).min(n_bootstrap - 1);
        let upper_idx =
            (((1.0 - alpha / 2.0) * n_bootstrap as f64).ceil() as usize).min(n_bootstrap - 1);
        let inv_n_boot = 1.0 / n_bootstrap as f64;

        type SampleBootStats = (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>);
        let agg_sample = |i: usize| -> SampleBootStats {
            let mut mean_i = vec![vec![0.0; n_times]; n_features];
            let mut std_i = vec![vec![0.0; n_times]; n_features];
            let mut lower_i = vec![vec![0.0; n_times]; n_features];
            let mut upper_i = vec![vec![0.0; n_times]; n_features];

            let pred_row = &preds_exp_ref[i * n_times..(i + 1) * n_times];
            let mut deltas = vec![0.0; n_bootstrap];
            let mut values_buffer = vec![0.0; n_bootstrap];

            for t in 0..n_times {
                let pred_it = pred_row[t];
                for (b, (_, boot_base)) in boot_params.iter().enumerate() {
                    let bt = boot_base[t];
                    deltas[b] = if !bt.is_finite() {
                        f64::NAN
                    } else {
                        pred_it - bt
                    };
                }

                for f in 0..n_features {
                    let mut sum = 0.0;
                    for (b, (weights_opt, _)) in boot_params.iter().enumerate() {
                        let val = match weights_opt {
                            Some(w) => w[f] * deltas[b],
                            None => 0.0,
                        };
                        values_buffer[b] = val;
                        sum += val;
                    }

                    let mean = sum * inv_n_boot;
                    let mut sq_diff = 0.0;
                    for &v in &values_buffer {
                        let d = v - mean;
                        sq_diff += d * d;
                    }

                    let upper = *values_buffer
                        .select_nth_unstable_by(upper_idx, f64::total_cmp)
                        .1;
                    let lower = if lower_idx == upper_idx {
                        upper
                    } else {
                        *values_buffer[..=upper_idx]
                            .select_nth_unstable_by(lower_idx, f64::total_cmp)
                            .1
                    };

                    mean_i[f][t] = mean;
                    std_i[f][t] = (sq_diff * inv_n_boot).sqrt();
                    lower_i[f][t] = lower;
                    upper_i[f][t] = upper;
                }
            }

            (mean_i, std_i, lower_i, upper_i)
        };
        let agg_work = n_explain
            .saturating_mul(n_features)
            .saturating_mul(n_times)
            .saturating_mul(n_bootstrap);
        let per_sample: Vec<SampleBootStats> = if n_explain > 1 && agg_work >= 65_536 {
            (0..n_explain).into_par_iter().map(agg_sample).collect()
        } else {
            (0..n_explain).map(agg_sample).collect()
        };

        let mut shap_values_mean = Vec::with_capacity(n_explain);
        let mut shap_values_std = Vec::with_capacity(n_explain);
        let mut shap_values_lower = Vec::with_capacity(n_explain);
        let mut shap_values_upper = Vec::with_capacity(n_explain);
        for (m, s, l, u) in per_sample {
            shap_values_mean.push(m);
            shap_values_std.push(s);
            shap_values_lower.push(l);
            shap_values_upper.push(u);
        }

        Ok(BootstrapSurvShapResult {
            shap_values_mean,
            shap_values_std,
            shap_values_lower,
            shap_values_upper,
            base_value,
            time_points,
            n_bootstrap,
            confidence_level,
        })
    })
}

struct FenwickTree {
    tree: Vec<u32>,
}

impl FenwickTree {
    fn new(size: usize) -> Self {
        Self {
            tree: vec![0; size + 1],
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.tree.fill(0);
    }

    #[inline]
    fn add(&mut self, mut idx: usize, delta: u32) {
        let n = self.tree.len();
        while idx < n {
            self.tree[idx] += delta;
            idx += idx & idx.wrapping_neg();
        }
    }

    #[inline]
    fn sum(&self, mut idx: usize) -> u32 {
        let mut s = 0u32;
        while idx > 0 {
            s += self.tree[idx];
            idx &= idx - 1;
        }
        s
    }
}

struct ConcordancePrepared {
    orig_ranks: Vec<usize>,
    n_unique: usize,
    time_order: Vec<usize>,
    group_bounds: Vec<(usize, usize)>,
}

impl ConcordancePrepared {
    fn try_new(risk_scores: &[f64], times: &[f64]) -> Option<Self> {
        let n = risk_scores.len();
        if risk_scores.iter().any(|x| x.is_nan()) || times.iter().any(|x| x.is_nan()) {
            return None;
        }

        let mut score_order: Vec<usize> = (0..n).collect();
        score_order.sort_unstable_by(|&a, &b| risk_scores[a].total_cmp(&risk_scores[b]));

        let mut orig_ranks = vec![0usize; n];
        let mut rank = 0usize;
        let mut prev_val = 0.0f64;
        for (pos, &idx) in score_order.iter().enumerate() {
            let val = risk_scores[idx];
            if pos == 0 || val != prev_val {
                rank += 1;
                prev_val = val;
            }
            orig_ranks[idx] = rank;
        }

        let mut time_order: Vec<usize> = (0..n).collect();
        time_order.sort_unstable_by(|&a, &b| times[b].total_cmp(&times[a]));

        let mut group_bounds = Vec::new();
        let mut start = 0;
        while start < n {
            let t_val = times[time_order[start]];
            let mut end = start + 1;
            while end < n && times[time_order[end]] == t_val {
                end += 1;
            }
            group_bounds.push((start, end));
            start = end;
        }

        Some(Self {
            orig_ranks,
            n_unique: rank,
            time_order,
            group_bounds,
        })
    }

    fn eval_with(
        &self,
        events: &[i32],
        bit: &mut FenwickTree,
        rank_of: impl Fn(usize) -> usize,
    ) -> f64 {
        bit.clear();
        let mut total_in_tree = 0u32;
        let mut concordant_2x = 0u64;
        let mut total_pairs = 0u64;

        for &(start, end) in &self.group_bounds {
            for &idx in &self.time_order[start..end] {
                bit.add(rank_of(idx), 1);
                total_in_tree += 1;
            }
            for &idx in &self.time_order[start..end] {
                if events[idx] == 0 {
                    continue;
                }
                let r = rank_of(idx);
                let less = bit.sum(r - 1);
                let le = bit.sum(r);
                let eq_other = le - less - 1;
                let greater = total_in_tree - le;
                concordant_2x += 2 * u64::from(greater) + u64::from(eq_other);
                total_pairs += u64::from(total_in_tree - 1);
            }
        }

        if total_pairs > 0 {
            concordant_2x as f64 / (2.0 * total_pairs as f64)
        } else {
            0.5
        }
    }

    fn eval_identity(&self, events: &[i32], bit: &mut FenwickTree) -> f64 {
        self.eval_with(events, bit, |idx| self.orig_ranks[idx])
    }

    fn eval_permuted(&self, perm_indices: &[usize], events: &[i32], bit: &mut FenwickTree) -> f64 {
        self.eval_with(events, bit, |idx| self.orig_ranks[perm_indices[idx]])
    }
}

fn compute_concordance_from_scores_fallback(
    risk_scores: &[f64],
    times: &[f64],
    events: &[i32],
) -> f64 {
    let n_samples = risk_scores.len();
    let mut concordant = 0.0;
    let mut discordant = 0.0;

    for i in 0..n_samples {
        if events[i] == 0 {
            continue;
        }
        let ti = times[i];
        let ri = risk_scores[i];
        for j in 0..n_samples {
            if i == j || times[j] < ti {
                continue;
            }
            if ri < risk_scores[j] {
                concordant += 1.0;
            } else if ri > risk_scores[j] {
                discordant += 1.0;
            } else {
                concordant += 0.5;
                discordant += 0.5;
            }
        }
    }

    let total = concordant + discordant;
    if total > 0.0 { concordant / total } else { 0.5 }
}

fn compute_risk_scores(predictions: &[f64], n_samples: usize, n_times: usize) -> Vec<f64> {
    let denom = n_times as f64;
    (0..n_samples)
        .map(|i| {
            predictions[i * n_times..(i + 1) * n_times]
                .iter()
                .sum::<f64>()
                / denom
        })
        .collect()
}

#[pyfunction]
#[pyo3(signature = (
    predictions,
    time_points,
    times,
    events,
    n_samples,
    n_features,
    n_repeats=10,
    seed=None,
    parallel=true
))]
pub fn permutation_importance(
    predictions: Vec<f64>,
    time_points: Vec<f64>,
    times: Vec<f64>,
    events: Vec<i32>,
    n_samples: usize,
    n_features: usize,
    n_repeats: usize,
    seed: Option<u64>,
    parallel: bool,
) -> PyResult<PermutationImportanceResult> {
    let n_times = time_points.len();

    if predictions.len() != n_samples * n_times {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "predictions length must equal n_samples * n_times",
        ));
    }
    if times.len() != n_samples || events.len() != n_samples {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "times and events must have length n_samples",
        ));
    }

    let base_seed = seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED);

    crate::interpretability::detach_gil(move || {
        let risk_scores = compute_risk_scores(&predictions, n_samples, n_times);
        let prepared = ConcordancePrepared::try_new(&risk_scores, &times);

        let baseline_score = match &prepared {
            Some(prep) => {
                let mut bit = FenwickTree::new(prep.n_unique);
                prep.eval_identity(&events, &mut bit)
            }
            None => compute_concordance_from_scores_fallback(&risk_scores, &times, &events),
        };

        let compute_feature_importance = |feature_idx: usize| -> (f64, f64) {
            if n_repeats == 0 {
                return (0.0, 0.0);
            }
            let mut scores = Vec::with_capacity(n_repeats);
            let mut perm_indices: Vec<usize> = vec![0; n_samples];
            let mut bit = prepared.as_ref().map(|p| FenwickTree::new(p.n_unique));
            let mut perm_scores = if prepared.is_none() {
                vec![0.0; n_samples]
            } else {
                Vec::new()
            };

            for r in 0..n_repeats {
                let mut rng = crate::internal::rng::Rng::with_seed(
                    base_seed + feature_idx as u64 * 1000 + r as u64,
                );

                for (i, slot) in perm_indices.iter_mut().enumerate() {
                    *slot = i;
                }
                for i in (1..n_samples).rev() {
                    let j = rng.usize(0..=i);
                    perm_indices.swap(i, j);
                }

                let score = match (&prepared, &mut bit) {
                    (Some(prep), Some(b)) => prep.eval_permuted(&perm_indices, &events, b),
                    _ => {
                        for (new_idx, &orig_idx) in perm_indices.iter().enumerate() {
                            perm_scores[new_idx] = risk_scores[orig_idx];
                        }
                        compute_concordance_from_scores_fallback(&perm_scores, &times, &events)
                    }
                };

                scores.push(baseline_score - score);
            }

            let mean = scores.iter().sum::<f64>() / n_repeats as f64;
            let variance =
                scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / n_repeats as f64;
            (mean, variance.sqrt())
        };

        let results: Vec<(f64, f64)> = if parallel
            && n_features > 1
            && n_features
                .saturating_mul(n_repeats)
                .saturating_mul(n_samples)
                >= 16_384
        {
            (0..n_features)
                .into_par_iter()
                .map(compute_feature_importance)
                .collect()
        } else {
            (0..n_features).map(compute_feature_importance).collect()
        };

        let importance: Vec<f64> = results.iter().map(|(m, _)| *m).collect();
        let importance_std: Vec<f64> = results.iter().map(|(_, s)| *s).collect();

        Ok(PermutationImportanceResult {
            importance,
            importance_std,
            baseline_score,
            n_repeats,
        })
    })
}

#[cfg(test)]
fn compute_concordance_index(
    predictions: &[f64],
    times: &[f64],
    events: &[i32],
    n_samples: usize,
    n_times: usize,
) -> f64 {
    let risk_scores = compute_risk_scores(predictions, n_samples, n_times);
    match ConcordancePrepared::try_new(&risk_scores, times) {
        Some(prep) => {
            let mut bit = FenwickTree::new(prep.n_unique);
            prep.eval_identity(events, &mut bit)
        }
        None => compute_concordance_from_scores_fallback(&risk_scores, times, events),
    }
}

#[pyfunction]
#[pyo3(signature = (
    shap_values,
    time_points,
    n_features,
    aggregation_method=None
))]
pub fn compute_shap_interactions(
    shap_values: Vec<Vec<Vec<f64>>>,
    time_points: Vec<f64>,
    n_features: usize,
    aggregation_method: Option<AggregationMethod>,
) -> PyResult<ShapInteractionResult> {
    let n_samples = shap_values.len();
    let n_times = time_points.len();

    if n_samples == 0 || n_features == 0 || n_times == 0 {
        return Ok(ShapInteractionResult {
            interaction_values: vec![vec![vec![0.0; n_times]; n_features]; n_features],
            time_points,
            aggregated_interactions: None,
        });
    }

    crate::interpretability::detach_gil(move || {
        let inv_n_samples = 1.0 / n_samples as f64;

        let compute_cov_t = |t: usize| {
            let mut centered = vec![0.0; n_features * n_samples];
            for f in 0..n_features {
                let row = &mut centered[f * n_samples..(f + 1) * n_samples];
                let mut sum = 0.0;
                for s in 0..n_samples {
                    let v = shap_values[s][f][t];
                    row[s] = v;
                    sum += v;
                }
                let mean = sum * inv_n_samples;
                for v in row.iter_mut() {
                    *v -= mean;
                }
            }

            let mut cov_mat = vec![0.0; n_features * n_features];
            for i in 0..n_features {
                let row_i = &centered[i * n_samples..(i + 1) * n_samples];
                for j in i..n_features {
                    let row_j = &centered[j * n_samples..(j + 1) * n_samples];
                    let cov = row_i
                        .iter()
                        .zip(row_j.iter())
                        .map(|(&a, &b)| a * b)
                        .sum::<f64>()
                        * inv_n_samples;
                    cov_mat[i * n_features + j] = cov;
                    cov_mat[j * n_features + i] = cov;
                }
            }
            cov_mat
        };
        let cov_work = n_times
            .saturating_mul(n_features)
            .saturating_mul(n_features)
            .saturating_mul(n_samples);
        let per_time_cov: Vec<Vec<f64>> = if n_times > 1 && cov_work >= 32_768 {
            (0..n_times).into_par_iter().map(compute_cov_t).collect()
        } else {
            (0..n_times).map(compute_cov_t).collect()
        };

        let mut interaction_values = vec![vec![vec![0.0; n_times]; n_features]; n_features];
        for (i, row) in interaction_values.iter_mut().enumerate().take(n_features) {
            for (j, dst) in row.iter_mut().enumerate().take(n_features) {
                let offset = i * n_features + j;
                for (t, cov_t) in per_time_cov.iter().enumerate().take(n_times) {
                    dst[t] = cov_t[offset];
                }
            }
        }

        let aggregated_interactions = aggregation_method.map(|method| {
            let agg_helper = TimeAggregator::new(&time_points, method);
            interaction_values
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|values| agg_helper.aggregate_series(values))
                        .collect()
                })
                .collect()
        });

        Ok(ShapInteractionResult {
            interaction_values,
            time_points,
            aggregated_interactions,
        })
    })
}
