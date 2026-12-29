use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum ViewRecommendation {
    UseGlobal,
    UseLocal,
    UseBoth,
}

#[pymethods]
impl ViewRecommendation {
    #[cfg(feature = "python")]
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "global" | "useglobal" => Ok(ViewRecommendation::UseGlobal),
            "local" | "uselocal" => Ok(ViewRecommendation::UseLocal),
            "both" | "useboth" => Ok(ViewRecommendation::UseBoth),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown recommendation. Use 'global', 'local', or 'both'",
            )),
        }
    }

    fn __repr__(&self) -> String {
        match self {
            ViewRecommendation::UseGlobal => "UseGlobal".to_string(),
            ViewRecommendation::UseLocal => "UseLocal".to_string(),
            ViewRecommendation::UseBoth => "UseBoth".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct LocalGlobalConfig {
    #[pyo3(get, set)]
    pub heterogeneity_threshold: f64,
    #[pyo3(get, set)]
    pub monotonicity_threshold: f64,
    #[pyo3(get, set)]
    pub interaction_threshold: f64,
    #[pyo3(get, set)]
    pub n_bootstrap: usize,
    #[pyo3(get, set)]
    pub confidence_level: f64,
}

#[pymethods]
impl LocalGlobalConfig {
    #[new]
    #[pyo3(signature = (
        heterogeneity_threshold=0.3,
        monotonicity_threshold=0.8,
        interaction_threshold=0.2,
        n_bootstrap=100,
        confidence_level=0.95
    ))]
    pub fn new(
        heterogeneity_threshold: f64,
        monotonicity_threshold: f64,
        interaction_threshold: f64,
        n_bootstrap: usize,
        confidence_level: f64,
    ) -> PyResult<Self> {
        if !(0.0..=1.0).contains(&heterogeneity_threshold) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "heterogeneity_threshold must be between 0 and 1",
            ));
        }
        if !(0.0..=1.0).contains(&monotonicity_threshold) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "monotonicity_threshold must be between 0 and 1",
            ));
        }

        Ok(LocalGlobalConfig {
            heterogeneity_threshold,
            monotonicity_threshold,
            interaction_threshold,
            n_bootstrap,
            confidence_level,
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct FeatureViewAnalysis {
    #[pyo3(get)]
    pub feature_idx: usize,
    #[pyo3(get)]
    pub recommendation: ViewRecommendation,
    #[pyo3(get)]
    pub heterogeneity_score: f64,
    #[pyo3(get)]
    pub monotonicity_score: f64,
    #[pyo3(get)]
    pub interaction_score: f64,
    #[pyo3(get)]
    pub global_mean_importance: f64,
    #[pyo3(get)]
    pub local_importance_std: f64,
    #[pyo3(get)]
    pub confidence_interval_width: f64,
    #[pyo3(get)]
    pub explanation: String,
}

#[pymethods]
impl FeatureViewAnalysis {
    fn __repr__(&self) -> String {
        format!(
            "FeatureViewAnalysis(feature={}, rec={:?}, het={:.3})",
            self.feature_idx, self.recommendation, self.heterogeneity_score
        )
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct LocalGlobalResult {
    #[pyo3(get)]
    pub analyses: Vec<FeatureViewAnalysis>,
    #[pyo3(get)]
    pub global_features: Vec<usize>,
    #[pyo3(get)]
    pub local_features: Vec<usize>,
    #[pyo3(get)]
    pub both_features: Vec<usize>,
    #[pyo3(get)]
    pub summary_statistics: LocalGlobalSummary,
}

#[pymethods]
impl LocalGlobalResult {
    fn __repr__(&self) -> String {
        format!(
            "LocalGlobalResult(global={}, local={}, both={})",
            self.global_features.len(),
            self.local_features.len(),
            self.both_features.len()
        )
    }

    #[cfg(feature = "python")]
    fn get_feature_analysis(&self, feature_idx: usize) -> Option<FeatureViewAnalysis> {
        self.analyses
            .iter()
            .find(|a| a.feature_idx == feature_idx)
            .cloned()
    }

    #[cfg(feature = "python")]
    fn features_by_recommendation(&self, rec: ViewRecommendation) -> Vec<usize> {
        self.analyses
            .iter()
            .filter(|a| a.recommendation == rec)
            .map(|a| a.feature_idx)
            .collect()
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct LocalGlobalSummary {
    #[pyo3(get)]
    pub mean_heterogeneity: f64,
    #[pyo3(get)]
    pub mean_monotonicity: f64,
    #[pyo3(get)]
    pub mean_interaction: f64,
    #[pyo3(get)]
    pub n_features: usize,
    #[pyo3(get)]
    pub proportion_global: f64,
    #[pyo3(get)]
    pub proportion_local: f64,
    #[pyo3(get)]
    pub proportion_both: f64,
}

#[cfg(test)]
fn compute_heterogeneity(shap_values: &[f64]) -> f64 {
    if shap_values.is_empty() {
        return 0.0;
    }

    let n = shap_values.len() as f64;
    let mean = shap_values.iter().sum::<f64>() / n;

    if mean.abs() < 1e-12 {
        return 0.0;
    }

    let variance = shap_values.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
    let cv = variance.sqrt() / mean.abs();

    (cv / (1.0 + cv)).clamp(0.0, 1.0)
}

fn compute_monotonicity(feature_values: &[f64], shap_values: &[f64]) -> f64 {
    if feature_values.len() < 2 || feature_values.len() != shap_values.len() {
        return 1.0;
    }

    let mut indices: Vec<usize> = (0..feature_values.len()).collect();
    indices.sort_by(|&a, &b| feature_values[a].total_cmp(&feature_values[b]));

    let mut increasing = 0;
    let mut decreasing = 0;
    let mut total = 0;

    let mut prev = shap_values[indices[0]];
    for &idx in &indices[1..] {
        let cur = shap_values[idx];
        let diff = cur - prev;
        if diff > 1e-10 {
            increasing += 1;
        } else if diff < -1e-10 {
            decreasing += 1;
        }
        total += 1;
        prev = cur;
    }

    if total == 0 {
        return 1.0;
    }

    let max_direction = increasing.max(decreasing) as f64;
    max_direction / total as f64
}

fn compute_all_interaction_scores(
    shap_values: &[Vec<Vec<f64>>],
    n_samples: usize,
    n_features: usize,
    n_times: usize,
) -> Vec<f64> {
    if n_samples == 0 || n_features == 0 || n_times == 0 {
        return vec![0.0; n_features];
    }

    let len = n_samples * n_times;
    let inv_len = 1.0 / len as f64;

    let build_centered = |f: usize| -> (Vec<f64>, f64) {
        let mut flat = Vec::with_capacity(len);
        let mut sum = 0.0;
        for sample in shap_values.iter().take(n_samples) {
            for &v in &sample[f] {
                flat.push(v);
                sum += v;
            }
        }
        let mean = sum * inv_len;
        let mut var = 0.0;
        for v in &mut flat {
            let d = *v - mean;
            *v = d;
            var += d * d;
        }
        let norm = if var < 1e-12 { 0.0 } else { var.sqrt() };
        (flat, norm)
    };

    let centered_and_norms: Vec<(Vec<f64>, f64)> =
        if n_features > 1 && n_features.saturating_mul(len) >= 16_384 {
            (0..n_features)
                .into_par_iter()
                .map(build_centered)
                .collect()
        } else {
            (0..n_features).map(build_centered).collect()
        };

    let compute_pair_row = |i: usize| -> Vec<Option<f64>> {
        let (ref fi, norm_i) = centered_and_norms[i];
        if norm_i == 0.0 {
            return Vec::new();
        }
        let mut row = Vec::with_capacity(n_features - i - 1);
        for (fj, norm_j) in centered_and_norms.iter().take(n_features).skip(i + 1) {
            if *norm_j == 0.0 {
                row.push(None);
            } else {
                let covar: f64 = fi.iter().zip(fj.iter()).map(|(&a, &b)| a * b).sum();
                row.push(Some((covar / (norm_i * *norm_j)).abs()));
            }
        }
        row
    };

    let pair_corrs: Vec<Vec<Option<f64>>> =
        if n_features > 1 && n_features.saturating_mul(n_features).saturating_mul(len) >= 65_536 {
            (0..n_features)
                .into_par_iter()
                .map(compute_pair_row)
                .collect()
        } else {
            (0..n_features).map(compute_pair_row).collect()
        };

    let mut totals = vec![0.0; n_features];
    let mut counts = vec![0usize; n_features];

    for (i, row) in pair_corrs.iter().enumerate() {
        if row.is_empty() {
            continue;
        }
        for (offset, opt_corr) in row.iter().enumerate() {
            if let Some(abs_corr) = *opt_corr {
                let j = i + 1 + offset;
                totals[i] += abs_corr;
                counts[i] += 1;
                totals[j] += abs_corr;
                counts[j] += 1;
            }
        }
    }

    (0..n_features)
        .map(|f| {
            if counts[f] == 0 {
                0.0
            } else {
                totals[f] / counts[f] as f64
            }
        })
        .collect()
}

fn compute_confidence_interval_width(
    shap_values: &[f64],
    n_bootstrap: usize,
    confidence_level: f64,
    seed: u64,
) -> f64 {
    if shap_values.is_empty() || n_bootstrap == 0 {
        return 0.0;
    }

    let n = shap_values.len();
    let inv_n = 1.0 / n as f64;
    let mut rng = crate::internal::rng::Rng::with_seed(seed);

    let mut bootstrap_means: Vec<f64> = (0..n_bootstrap)
        .map(|_| {
            let mut sum = 0.0;
            for _ in 0..n {
                sum += shap_values[rng.usize(0..n)];
            }
            sum * inv_n
        })
        .collect();

    let alpha = 1.0 - confidence_level;
    let lower_idx = (((alpha / 2.0) * n_bootstrap as f64).floor() as usize).min(n_bootstrap - 1);
    let upper_idx =
        (((1.0 - alpha / 2.0) * n_bootstrap as f64).ceil() as usize).min(n_bootstrap - 1);

    let upper = *bootstrap_means
        .select_nth_unstable_by(upper_idx, f64::total_cmp)
        .1;
    let lower = if lower_idx == upper_idx {
        upper
    } else {
        *bootstrap_means[..=upper_idx]
            .select_nth_unstable_by(lower_idx, f64::total_cmp)
            .1
    };

    upper - lower
}

fn generate_explanation(
    heterogeneity: f64,
    monotonicity: f64,
    interaction: f64,
    recommendation: ViewRecommendation,
    config: &LocalGlobalConfig,
) -> String {
    let mut reasons = Vec::new();

    match recommendation {
        ViewRecommendation::UseGlobal => {
            reasons.push("Feature has consistent effects across samples".to_string());
            if monotonicity >= config.monotonicity_threshold {
                reasons.push(format!(
                    "monotonic relationship (score: {:.2})",
                    monotonicity
                ));
            }
            if heterogeneity < config.heterogeneity_threshold {
                reasons.push(format!("low heterogeneity (score: {:.2})", heterogeneity));
            }
        }
        ViewRecommendation::UseLocal => {
            reasons.push("Feature effects vary significantly across samples".to_string());
            if heterogeneity >= config.heterogeneity_threshold {
                reasons.push(format!("high heterogeneity (score: {:.2})", heterogeneity));
            }
            if interaction >= config.interaction_threshold {
                reasons.push(format!(
                    "significant interactions (score: {:.2})",
                    interaction
                ));
            }
        }
        ViewRecommendation::UseBoth => {
            reasons.push("Feature shows mixed behavior".to_string());
            reasons
                .push("global view for overall trend, local for individual variation".to_string());
        }
    }

    reasons.join("; ")
}

fn determine_recommendation(
    heterogeneity: f64,
    monotonicity: f64,
    interaction: f64,
    config: &LocalGlobalConfig,
) -> ViewRecommendation {
    let is_heterogeneous = heterogeneity >= config.heterogeneity_threshold;
    let is_monotonic = monotonicity >= config.monotonicity_threshold;
    let has_interactions = interaction >= config.interaction_threshold;

    if !is_heterogeneous && is_monotonic && !has_interactions {
        ViewRecommendation::UseGlobal
    } else if is_heterogeneous || has_interactions {
        if is_monotonic {
            ViewRecommendation::UseBoth
        } else {
            ViewRecommendation::UseLocal
        }
    } else {
        ViewRecommendation::UseBoth
    }
}

#[pyfunction]
#[pyo3(signature = (
    shap_values,
    feature_values,
    n_samples,
    n_features,
    n_times,
    config,
    seed=None
))]
pub fn analyze_local_global(
    shap_values: Vec<Vec<Vec<f64>>>,
    feature_values: Vec<f64>,
    n_samples: usize,
    n_features: usize,
    n_times: usize,
    config: &LocalGlobalConfig,
    seed: Option<u64>,
) -> PyResult<LocalGlobalResult> {
    if shap_values.len() != n_samples {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "shap_values first dimension must match n_samples",
        ));
    }
    if feature_values.len() != n_samples * n_features {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "feature_values length must match n_samples * n_features",
        ));
    }

    let config = config.clone();
    let base_seed = seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED);

    crate::interpretability::detach_gil(move || {
        let interaction_scores =
            compute_all_interaction_scores(&shap_values, n_samples, n_features, n_times);

        let inv_n_times = 1.0 / n_times as f64;
        let inv_n_samples = 1.0 / n_samples as f64;

        let analyze_feature = |f: usize| {
            let aggregated_shap: Vec<f64> = (0..n_samples)
                .map(|s| shap_values[s][f].iter().map(|v| v.abs()).sum::<f64>() * inv_n_times)
                .collect();

            let feature_vals: Vec<f64> = (0..n_samples)
                .map(|s| feature_values[s * n_features + f])
                .collect();

            let global_mean = aggregated_shap.iter().sum::<f64>() * inv_n_samples;
            let variance = aggregated_shap
                .iter()
                .map(|&x| {
                    let d = x - global_mean;
                    d * d
                })
                .sum::<f64>()
                * inv_n_samples;
            let local_std = variance.sqrt();

            let heterogeneity = if aggregated_shap.is_empty() || global_mean.abs() < 1e-12 {
                0.0
            } else {
                let cv = local_std / global_mean.abs();
                (cv / (1.0 + cv)).clamp(0.0, 1.0)
            };

            let monotonicity = compute_monotonicity(&feature_vals, &aggregated_shap);
            let interaction = interaction_scores[f];

            let recommendation =
                determine_recommendation(heterogeneity, monotonicity, interaction, &config);

            let ci_width = compute_confidence_interval_width(
                &aggregated_shap,
                config.n_bootstrap,
                config.confidence_level,
                base_seed + f as u64,
            );

            let explanation = generate_explanation(
                heterogeneity,
                monotonicity,
                interaction,
                recommendation,
                &config,
            );

            FeatureViewAnalysis {
                feature_idx: f,
                recommendation,
                heterogeneity_score: heterogeneity,
                monotonicity_score: monotonicity,
                interaction_score: interaction,
                global_mean_importance: global_mean,
                local_importance_std: local_std,
                confidence_interval_width: ci_width,
                explanation,
            }
        };

        let analyses: Vec<FeatureViewAnalysis> = if n_features > 1
            && n_features
                .saturating_mul(n_samples)
                .saturating_mul(n_times.saturating_add(config.n_bootstrap))
                >= 32_768
        {
            (0..n_features)
                .into_par_iter()
                .map(analyze_feature)
                .collect()
        } else {
            (0..n_features).map(analyze_feature).collect()
        };

        let global_features: Vec<usize> = analyses
            .iter()
            .filter(|a| a.recommendation == ViewRecommendation::UseGlobal)
            .map(|a| a.feature_idx)
            .collect();

        let local_features: Vec<usize> = analyses
            .iter()
            .filter(|a| a.recommendation == ViewRecommendation::UseLocal)
            .map(|a| a.feature_idx)
            .collect();

        let both_features: Vec<usize> = analyses
            .iter()
            .filter(|a| a.recommendation == ViewRecommendation::UseBoth)
            .map(|a| a.feature_idx)
            .collect();

        let mean_heterogeneity =
            analyses.iter().map(|a| a.heterogeneity_score).sum::<f64>() / n_features as f64;
        let mean_monotonicity =
            analyses.iter().map(|a| a.monotonicity_score).sum::<f64>() / n_features as f64;
        let mean_interaction =
            analyses.iter().map(|a| a.interaction_score).sum::<f64>() / n_features as f64;

        let summary = LocalGlobalSummary {
            mean_heterogeneity,
            mean_monotonicity,
            mean_interaction,
            n_features,
            proportion_global: global_features.len() as f64 / n_features as f64,
            proportion_local: local_features.len() as f64 / n_features as f64,
            proportion_both: both_features.len() as f64 / n_features as f64,
        };

        Ok(LocalGlobalResult {
            analyses,
            global_features,
            local_features,
            both_features,
            summary_statistics: summary,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_heterogeneity_uniform() {
        let values = vec![1.0, 1.0, 1.0, 1.0, 1.0];
        let het = compute_heterogeneity(&values);
        assert!(het < 0.1);
    }

    #[test]
    fn test_heterogeneity_varied() {
        let values = vec![0.1, 5.0, 0.2, 4.5, 0.3];
        let het = compute_heterogeneity(&values);
        assert!(het > 0.3);
    }

    #[test]
    fn test_monotonicity_perfect() {
        let features = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let shap = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let mono = compute_monotonicity(&features, &shap);
        assert!(mono > 0.9);
    }

    #[test]
    fn test_monotonicity_random() {
        let features = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let shap = vec![0.5, 0.1, 0.4, 0.2, 0.3];
        let mono = compute_monotonicity(&features, &shap);
        assert!(mono < 0.8);
    }

    #[test]
    fn test_recommendation_global() {
        let rec = determine_recommendation(
            0.1,
            0.9,
            0.1,
            &LocalGlobalConfig::new(0.3, 0.8, 0.2, 100, 0.95).unwrap(),
        );
        assert_eq!(rec, ViewRecommendation::UseGlobal);
    }

    #[test]
    fn test_recommendation_local() {
        let rec = determine_recommendation(
            0.5,
            0.5,
            0.3,
            &LocalGlobalConfig::new(0.3, 0.8, 0.2, 100, 0.95).unwrap(),
        );
        assert_eq!(rec, ViewRecommendation::UseLocal);
    }

    #[test]
    fn test_analyze_local_global() {
        let n_samples = 10;
        let n_features = 3;
        let n_times = 5;

        let shap_values: Vec<Vec<Vec<f64>>> = (0..n_samples)
            .map(|s| {
                (0..n_features)
                    .map(|f| (0..n_times).map(|t| (s * f * t) as f64 * 0.01).collect())
                    .collect()
            })
            .collect();

        let feature_values: Vec<f64> = (0..n_samples * n_features)
            .map(|i| i as f64 * 0.1)
            .collect();

        let config = LocalGlobalConfig::new(0.3, 0.8, 0.2, 50, 0.95).unwrap();

        let result = analyze_local_global(
            shap_values,
            feature_values,
            n_samples,
            n_features,
            n_times,
            &config,
            Some(42),
        )
        .unwrap();

        assert_eq!(result.analyses.len(), n_features);
        assert_eq!(
            result.global_features.len() + result.local_features.len() + result.both_features.len(),
            n_features
        );
    }

    #[test]
    fn test_local_global_nan_propagation() {
        let mut rng = crate::internal::rng::Rng::with_seed(4242);
        let (n_samples, n_features, n_times) = (10, 4, 5);
        let mut shap: Vec<Vec<Vec<f64>>> = (0..n_samples)
            .map(|_| {
                (0..n_features)
                    .map(|f| {
                        (0..n_times)
                            .map(|_| if f == 3 { 0.5 } else { rng.f64() - 0.5 })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        shap[0][1][0] = f64::NAN;
        let scores = compute_all_interaction_scores(&shap, n_samples, n_features, n_times);
        assert!(scores[0].is_nan() && scores[1].is_nan() && scores[2].is_nan());
        assert_eq!(scores[3], 0.0);
    }
}
