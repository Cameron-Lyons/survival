use pyo3::prelude::*;
use rayon::prelude::*;

use super::utils::detach_gil;
use crate::internal::dist::qnorm;
use crate::internal::statistical::{normal_cdf, normal_inverse_cdf, two_sided_normal_quantile};
use crate::internal::validation::value_error;

fn validate_open_probability(name: &str, value: f64) -> PyResult<()> {
    if !value.is_finite() || value <= 0.0 || value >= 1.0 {
        return Err(value_error(format!("{name} must be between 0 and 1")));
    }
    Ok(())
}

fn validate_closed_probability(name: &str, value: f64) -> PyResult<()> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(value_error(format!("{name} must be between 0 and 1")));
    }
    Ok(())
}

fn validate_positive_probability(name: &str, value: f64) -> PyResult<()> {
    if !value.is_finite() || value <= 0.0 || value > 1.0 {
        return Err(value_error(format!("{name} must be between 0 and 1")));
    }
    Ok(())
}

fn validate_positive_finite(name: &str, value: f64) -> PyResult<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(value_error(format!("{name} must be positive")));
    }
    Ok(())
}

fn validate_nonnegative_finite(name: &str, value: f64) -> PyResult<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(value_error(format!("{name} must be non-negative")));
    }
    Ok(())
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ActiveLearningConfig {
    #[pyo3(get, set)]
    pub strategy: String,
    #[pyo3(get, set)]
    pub batch_size: usize,
    #[pyo3(get, set)]
    pub uncertainty_threshold: f64,
    #[pyo3(get, set)]
    pub diversity_weight: f64,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl ActiveLearningConfig {
    #[new]
    #[pyo3(signature = (
        strategy="uncertainty",
        batch_size=10,
        uncertainty_threshold=0.5,
        diversity_weight=0.3,
        seed=None
    ))]
    pub fn new(
        strategy: &str,
        batch_size: usize,
        uncertainty_threshold: f64,
        diversity_weight: f64,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if batch_size == 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "batch_size must be positive",
            ));
        }
        Ok(Self {
            strategy: strategy.to_string(),
            batch_size,
            uncertainty_threshold,
            diversity_weight,
            seed,
        })
    }
}

fn compute_uncertainty_sampling(predictions: &[Vec<f64>]) -> Vec<f64> {
    predictions
        .par_iter()
        .map(|pred| {
            if pred.is_empty() {
                return 0.0;
            }
            let mean: f64 = pred.iter().sum::<f64>() / pred.len() as f64;
            let variance: f64 =
                pred.iter().map(|&p| (p - mean).powi(2)).sum::<f64>() / pred.len() as f64;
            variance.sqrt()
        })
        .collect()
}

#[inline]
fn squared_euclidean_distance(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len().min(b.len());
    let chunks = len / 4;
    let rem = chunks * 4;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    for c in 0..chunks {
        let k = c * 4;
        let d0 = a[k] - b[k];
        let d1 = a[k + 1] - b[k + 1];
        let d2 = a[k + 2] - b[k + 2];
        let d3 = a[k + 3] - b[k + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for k in rem..len {
        let d = a[k] - b[k];
        sum += d * d;
    }
    sum
}

fn compute_qbc_disagreement(ensemble_predictions: &[Vec<Vec<f64>>]) -> Vec<f64> {
    let n_samples = if ensemble_predictions.is_empty() {
        0
    } else {
        ensemble_predictions[0].len()
    };

    (0..n_samples)
        .into_par_iter()
        .map(|i| {
            let predictions: Vec<f64> = ensemble_predictions
                .iter()
                .filter_map(|model_preds| model_preds.get(i))
                .map(|pred| pred.iter().sum::<f64>() / pred.len().max(1) as f64)
                .collect();

            if predictions.len() < 2 {
                return 0.0;
            }

            let mean: f64 = predictions.iter().sum::<f64>() / predictions.len() as f64;
            predictions
                .iter()
                .map(|&p| (p - mean).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .collect()
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ActiveLearningResult {
    #[pyo3(get)]
    pub selected_indices: Vec<usize>,
    #[pyo3(get)]
    pub uncertainty_scores: Vec<f64>,
    #[pyo3(get)]
    pub diversity_scores: Vec<f64>,
    #[pyo3(get)]
    pub combined_scores: Vec<f64>,
}

#[pymethods]
impl ActiveLearningResult {
    fn __repr__(&self) -> String {
        format!(
            "ActiveLearningResult(selected={}, max_uncertainty={:.4})",
            self.selected_indices.len(),
            self.uncertainty_scores
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max)
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    predictions,
    labeled_indices,
    config
))]
pub fn active_learning_selection(
    covariates: Vec<Vec<f64>>,
    predictions: Vec<Vec<f64>>,
    labeled_indices: Vec<usize>,
    config: ActiveLearningConfig,
) -> PyResult<ActiveLearningResult> {
    let n = covariates.len();
    if n == 0 || predictions.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates and predictions must have same non-zero length",
        ));
    }

    let (selected_indices, uncertainty_scores, diversity_scores, combined_scores) =
        detach_gil(|| {
            let uncertainty_scores = compute_uncertainty_sampling(&predictions);

            let p = covariates.first().map_or(0, Vec::len);
            let uniform_cols = covariates.iter().all(|row| row.len() == p);
            let flat_cov: Vec<f64> = if uniform_cols && p > 0 {
                let mut buf = Vec::with_capacity(n * p);
                for row in &covariates {
                    buf.extend_from_slice(row);
                }
                buf
            } else {
                Vec::new()
            };

            let mut excluded = vec![false; n];
            for &idx in &labeled_indices {
                if idx < n {
                    excluded[idx] = true;
                }
            }
            let mut is_selected = vec![false; n];
            let mut selected_indices: Vec<usize> = Vec::with_capacity(config.batch_size.min(n));
            let mut min_dist_sq = vec![f64::INFINITY; n];
            let mut min_dist = vec![f64::INFINITY; n];
            let mut diversity_scores = vec![0.0; n];
            let mut combined_scores = vec![0.0; n];
            let unc_weight = 1.0 - config.diversity_weight;
            let div_weight = config.diversity_weight;
            let use_par_dist = n * p >= 65_536;

            let mut remaining_finite = (0..n)
                .filter(|&i| !excluded[i] && uncertainty_scores[i].is_finite())
                .count();

            let mut last_pushed_step: Option<usize> = None;

            for step in 0..config.batch_size {
                if remaining_finite == 0 {
                    combined_scores.fill(f64::NEG_INFINITY);
                    break;
                }

                if step > 0 {
                    let last_sel = *selected_indices.last().unwrap();
                    let update_dist = |(i, (sq_slot, d_slot)): (usize, (&mut f64, &mut f64))| {
                        if is_selected[i] {
                            *sq_slot = 0.0;
                            *d_slot = 0.0;
                        } else {
                            let d2 = if uniform_cols && p > 0 {
                                squared_euclidean_distance(
                                    &flat_cov[i * p..(i + 1) * p],
                                    &flat_cov[last_sel * p..(last_sel + 1) * p],
                                )
                            } else {
                                squared_euclidean_distance(&covariates[i], &covariates[last_sel])
                            };
                            if d2 < *sq_slot {
                                *sq_slot = d2;
                                *d_slot = d2.sqrt();
                            }
                        }
                    };
                    if uniform_cols && p > 0 && use_par_dist {
                        min_dist_sq
                            .par_iter_mut()
                            .zip(min_dist.par_iter_mut())
                            .enumerate()
                            .for_each(update_dist);
                    } else {
                        min_dist_sq
                            .iter_mut()
                            .zip(min_dist.iter_mut())
                            .enumerate()
                            .for_each(update_dist);
                    }
                }

                let mut best_idx: Option<usize> = None;
                let mut best_score = f64::NEG_INFINITY;
                for i in 0..n {
                    if excluded[i] {
                        combined_scores[i] = f64::NEG_INFINITY;
                    } else {
                        let div = if step == 0 { 1.0 } else { min_dist[i] };
                        let s = unc_weight * uncertainty_scores[i] + div_weight * div;
                        combined_scores[i] = s;
                        if s.is_finite() && (best_idx.is_none() || s.total_cmp(&best_score).is_ge())
                        {
                            best_score = s;
                            best_idx = Some(i);
                        }
                    }
                }

                if let Some(best) = best_idx {
                    selected_indices.push(best);
                    excluded[best] = true;
                    is_selected[best] = true;
                    remaining_finite -= 1;
                    last_pushed_step = Some(step);
                } else {
                    break;
                }
            }

            match last_pushed_step {
                Some(0) => diversity_scores.fill(1.0),
                Some(_) => diversity_scores = min_dist,
                None => {}
            }

            (
                selected_indices,
                uncertainty_scores,
                diversity_scores,
                combined_scores,
            )
        });

    Ok(ActiveLearningResult {
        selected_indices,
        uncertainty_scores,
        diversity_scores,
        combined_scores,
    })
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct QBCResult {
    #[pyo3(get)]
    pub selected_indices: Vec<usize>,
    #[pyo3(get)]
    pub disagreement_scores: Vec<f64>,
}

#[pymethods]
impl QBCResult {
    fn __repr__(&self) -> String {
        format!(
            "QBCResult(selected={}, max_disagreement={:.4})",
            self.selected_indices.len(),
            self.disagreement_scores
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max)
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    ensemble_predictions,
    labeled_indices,
    batch_size
))]
pub fn query_by_committee(
    ensemble_predictions: Vec<Vec<Vec<f64>>>,
    labeled_indices: Vec<usize>,
    batch_size: usize,
) -> PyResult<QBCResult> {
    if ensemble_predictions.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Must have at least one model in ensemble",
        ));
    }

    let (selected_indices, disagreement_scores) = detach_gil(|| {
        let disagreement_scores = compute_qbc_disagreement(&ensemble_predictions);
        let n = disagreement_scores.len();
        let mut is_labeled = vec![false; n];
        for &idx in &labeled_indices {
            if idx < n {
                is_labeled[idx] = true;
            }
        }

        let mut scored_indices: Vec<(usize, f64)> = disagreement_scores
            .iter()
            .enumerate()
            .filter(|&(i, _)| !is_labeled[i])
            .map(|(i, &s)| (i, s))
            .collect();

        scored_indices.sort_by(|(_, a), (_, b)| b.total_cmp(a));

        let selected_indices: Vec<usize> = scored_indices
            .iter()
            .take(batch_size)
            .map(|(i, _)| *i)
            .collect();

        (selected_indices, disagreement_scores)
    });

    Ok(QBCResult {
        selected_indices,
        disagreement_scores,
    })
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct LogrankSampleSizeResult {
    #[pyo3(get)]
    pub required_events: usize,
    #[pyo3(get)]
    pub required_sample_size: usize,
    #[pyo3(get)]
    pub power: f64,
    #[pyo3(get)]
    pub alpha: f64,
    #[pyo3(get)]
    pub hazard_ratio: f64,
    #[pyo3(get)]
    pub allocation_ratio: f64,
}

#[pymethods]
impl LogrankSampleSizeResult {
    fn __repr__(&self) -> String {
        format!(
            "LogrankSampleSizeResult(n={}, events={}, power={:.2}%)",
            self.required_sample_size,
            self.required_events,
            self.power * 100.0
        )
    }
}

fn standard_normal_quantile(p: f64) -> f64 {
    if p <= 0.0 || p >= 1.0 {
        f64::NAN
    } else {
        normal_inverse_cdf(p)
    }
}

#[pyfunction]
#[pyo3(signature = (
    hazard_ratio,
    power=0.8,
    alpha=0.05,
    allocation_ratio=1.0,
    event_rate=None,
    dropout_rate=0.0,
    accrual_time=None,
    follow_up_time=None
))]
pub fn sample_size_logrank(
    hazard_ratio: f64,
    power: f64,
    alpha: f64,
    allocation_ratio: f64,
    event_rate: Option<f64>,
    dropout_rate: f64,
    accrual_time: Option<f64>,
    follow_up_time: Option<f64>,
) -> PyResult<LogrankSampleSizeResult> {
    if !hazard_ratio.is_finite() || hazard_ratio <= 0.0 || hazard_ratio == 1.0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "hazard_ratio must be positive and not equal to 1",
        ));
    }
    validate_open_probability("power", power)?;
    validate_open_probability("alpha", alpha)?;
    validate_positive_finite("allocation_ratio", allocation_ratio)?;
    if let Some(rate) = event_rate {
        validate_positive_probability("event_rate", rate)?;
    }
    validate_closed_probability("dropout_rate", dropout_rate)?;
    if dropout_rate >= 1.0 {
        return Err(value_error("dropout_rate must be less than 1"));
    }
    if let Some(accrual) = accrual_time {
        validate_nonnegative_finite("accrual_time", accrual)?;
    }
    if let Some(follow_up) = follow_up_time {
        validate_nonnegative_finite("follow_up_time", follow_up)?;
    }

    let z_alpha = two_sided_normal_quantile(alpha).unwrap_or(f64::NAN);
    let z_beta = standard_normal_quantile(power);

    let ln_hr = hazard_ratio.ln();
    let r = allocation_ratio;

    let required_events =
        ((z_alpha + z_beta).powi(2) * (1.0 + r).powi(2) / (r * ln_hr.powi(2))).ceil() as usize;

    let overall_event_rate = if let Some(rate) = event_rate {
        rate
    } else if let (Some(accrual), Some(follow_up)) = (accrual_time, follow_up_time) {
        let hazard = 0.1;
        1.0 - (-hazard * (accrual / 2.0 + follow_up)).exp()
    } else {
        0.5
    };

    let adjusted_rate = overall_event_rate * (1.0 - dropout_rate);
    let required_sample_size = (required_events as f64 / adjusted_rate).ceil() as usize;

    Ok(LogrankSampleSizeResult {
        required_events,
        required_sample_size,
        power,
        alpha,
        hazard_ratio,
        allocation_ratio,
    })
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct LogrankPowerResult {
    #[pyo3(get)]
    pub power: f64,
    #[pyo3(get)]
    pub sample_size: usize,
    #[pyo3(get)]
    pub n_events: usize,
    #[pyo3(get)]
    pub hazard_ratio: f64,
    #[pyo3(get)]
    pub alpha: f64,
}

#[pymethods]
impl LogrankPowerResult {
    fn __repr__(&self) -> String {
        format!(
            "LogrankPowerResult(power={:.2}%, n={}, HR={:.3})",
            self.power * 100.0,
            self.sample_size,
            self.hazard_ratio
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    sample_size,
    hazard_ratio,
    alpha=0.05,
    allocation_ratio=1.0,
    event_rate=0.5
))]
pub fn power_logrank(
    sample_size: usize,
    hazard_ratio: f64,
    alpha: f64,
    allocation_ratio: f64,
    event_rate: f64,
) -> PyResult<LogrankPowerResult> {
    if sample_size == 0 {
        return Err(value_error("sample_size must be positive"));
    }
    if !hazard_ratio.is_finite() || hazard_ratio <= 0.0 || hazard_ratio == 1.0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "hazard_ratio must be positive and not equal to 1",
        ));
    }
    validate_open_probability("alpha", alpha)?;
    validate_positive_finite("allocation_ratio", allocation_ratio)?;
    validate_positive_probability("event_rate", event_rate)?;

    let n_events = (sample_size as f64 * event_rate).ceil() as usize;

    let z_alpha = two_sided_normal_quantile(alpha).unwrap_or(f64::NAN);

    let r = allocation_ratio;
    let ln_hr = hazard_ratio.ln();

    let se = ((1.0 + r).powi(2) / (r * n_events as f64)).sqrt();
    let z_stat = ln_hr.abs() / se;

    let power = normal_cdf(z_stat - z_alpha);

    Ok(LogrankPowerResult {
        power,
        sample_size,
        n_events,
        hazard_ratio,
        alpha,
    })
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct AdaptiveDesignResult {
    #[pyo3(get)]
    pub stage: usize,
    #[pyo3(get)]
    pub continue_trial: bool,
    #[pyo3(get)]
    pub efficacy_boundary: f64,
    #[pyo3(get)]
    pub futility_boundary: f64,
    #[pyo3(get)]
    pub current_z_stat: f64,
    #[pyo3(get)]
    pub information_fraction: f64,
    #[pyo3(get)]
    pub conditional_power: f64,
}

#[pymethods]
impl AdaptiveDesignResult {
    fn __repr__(&self) -> String {
        let decision = if self.continue_trial {
            "continue"
        } else {
            "stop"
        };
        format!(
            "AdaptiveDesignResult(stage={}, decision={}, CP={:.2}%)",
            self.stage,
            decision,
            self.conditional_power * 100.0
        )
    }
}

fn obf_boundary(alpha: f64, info_fraction: f64) -> f64 {
    let z_alpha = two_sided_normal_quantile(alpha).unwrap_or(f64::NAN);
    z_alpha / info_fraction.sqrt()
}

fn pocock_boundary(alpha: f64, _info_fraction: f64, n_looks: usize) -> f64 {
    let n_looks = n_looks as f64;
    let log_probability = alpha.ln() - std::f64::consts::LN_2 - 0.5 * n_looks.ln();
    qnorm(log_probability, false, true)
}

#[pyfunction]
#[pyo3(signature = (
    current_events,
    total_events,
    current_z_stat,
    stage,
    n_stages,
    alpha=0.05,
    futility_bound=0.0,
    boundary_type="obf"
))]
pub fn group_sequential_analysis(
    current_events: usize,
    total_events: usize,
    current_z_stat: f64,
    stage: usize,
    n_stages: usize,
    alpha: f64,
    futility_bound: f64,
    boundary_type: &str,
) -> PyResult<AdaptiveDesignResult> {
    if n_stages == 0 {
        return Err(value_error("n_stages must be positive"));
    }
    if stage == 0 || stage > n_stages {
        return Err(value_error("stage must be between 1 and n_stages"));
    }
    if total_events == 0 {
        return Err(value_error("total_events must be positive"));
    }
    if current_events == 0 || current_events > total_events {
        return Err(value_error(
            "current_events must be between 1 and total_events",
        ));
    }
    if !current_z_stat.is_finite() {
        return Err(value_error("current_z_stat must be finite"));
    }
    validate_open_probability("alpha", alpha)?;
    if !futility_bound.is_finite() {
        return Err(value_error("futility_bound must be finite"));
    }

    let info_fraction = current_events as f64 / total_events as f64;
    let boundary_name = boundary_type.trim().to_ascii_lowercase().replace('-', "_");

    let efficacy_boundary = match boundary_name.as_str() {
        "obf" | "obrien_fleming" | "o_brien_fleming" | "o'brien_fleming" => {
            obf_boundary(alpha, info_fraction)
        }
        "pocock" => pocock_boundary(alpha, info_fraction, n_stages),
        _ => return Err(value_error("boundary_type must be 'obf' or 'pocock'")),
    };

    let futility_boundary = futility_bound;

    let remaining_info = 1.0 - info_fraction;
    let conditional_power = if remaining_info > 0.0 && current_z_stat > 0.0 {
        let drift = current_z_stat / info_fraction.sqrt();
        let projected_z = drift * remaining_info.sqrt() + current_z_stat;
        let z_alpha = two_sided_normal_quantile(alpha).unwrap_or(f64::NAN);
        normal_cdf(projected_z - z_alpha)
    } else {
        0.0
    };

    let continue_trial =
        current_z_stat.abs() < efficacy_boundary && current_z_stat > futility_boundary;

    Ok(AdaptiveDesignResult {
        stage,
        continue_trial,
        efficacy_boundary,
        futility_boundary,
        current_z_stat,
        information_fraction: info_fraction,
        conditional_power,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_active_learning_selection() {
        let covariates = vec![
            vec![0.1, 0.2],
            vec![0.3, 0.4],
            vec![0.5, 0.6],
            vec![0.7, 0.8],
            vec![0.9, 1.0],
        ];
        let predictions = vec![
            vec![0.1, 0.2, 0.3],
            vec![0.4, 0.5, 0.6],
            vec![0.5, 0.5, 0.5],
            vec![0.1, 0.9, 0.5],
            vec![0.2, 0.3, 0.25],
        ];
        let labeled = vec![0];
        let config = ActiveLearningConfig::new("uncertainty", 2, 0.5, 0.3, Some(42)).unwrap();

        let result = active_learning_selection(covariates, predictions, labeled, config).unwrap();
        assert_eq!(result.selected_indices.len(), 2);
        assert!(!result.selected_indices.contains(&0));
    }

    #[test]
    fn test_query_by_committee() {
        let ensemble = vec![
            vec![vec![0.1], vec![0.5], vec![0.9]],
            vec![vec![0.2], vec![0.4], vec![0.8]],
            vec![vec![0.15], vec![0.6], vec![0.85]],
        ];

        let result = query_by_committee(ensemble, vec![], 2).unwrap();
        assert_eq!(result.selected_indices.len(), 2);
    }

    #[test]
    fn test_sample_size_logrank() {
        let result = sample_size_logrank(0.7, 0.8, 0.05, 1.0, Some(0.5), 0.0, None, None).unwrap();
        assert!(result.required_events > 0);
        assert!(result.required_sample_size >= result.required_events);
    }

    #[test]
    fn logrank_design_supports_subnormal_alpha() {
        let alpha = f64::from_bits(1);
        let result = sample_size_logrank(0.7, 0.8, alpha, 1.0, Some(1.0), 0.0, None, None).unwrap();
        assert_eq!(result.required_events, 48_630);
        let power = power_logrank(result.required_events, 0.7, alpha, 1.0, 1.0).unwrap();
        assert!((power.power - 0.800_091_153_668_757_4).abs() < 2e-13);
        let sequential = group_sequential_analysis(50, 200, 1.5, 1, 4, alpha, 0.0, "obf").unwrap();
        assert!((sequential.efficacy_boundary - 76.970_816_671_134_67).abs() < 2e-12);
        for (n_looks, expected) in [
            (1, 38.485_408_335_567_335),
            (4, 38.503_402_647_931_395),
            (10, 38.515_291_632_945_45),
        ] {
            let pocock =
                group_sequential_analysis(50, 200, 1.5, 1, n_looks, alpha, 0.0, "pocock").unwrap();
            assert!((pocock.efficacy_boundary - expected).abs() < 2e-12);
        }
    }

    #[test]
    fn test_power_logrank() {
        let result = power_logrank(200, 0.7, 0.05, 1.0, 0.5).unwrap();
        assert!(result.power >= 0.0 && result.power <= 1.0);
    }

    #[test]
    fn test_group_sequential_analysis() {
        let result = group_sequential_analysis(50, 200, 1.5, 1, 4, 0.05, 0.0, "obf").unwrap();
        assert!(result.information_fraction > 0.0);
        assert!(result.efficacy_boundary > 0.0);
    }

    #[test]
    fn test_group_sequential_obrien_fleming_alias() {
        let result =
            group_sequential_analysis(50, 200, 1.5, 1, 4, 0.05, 0.0, "obrien-fleming").unwrap();
        assert!(result.efficacy_boundary > 0.0);
    }

    #[test]
    fn test_active_learning_config_zero_batch_size() {
        let result = ActiveLearningConfig::new("uncertainty", 0, 0.5, 0.3, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_active_learning_empty_input() {
        let config = ActiveLearningConfig::new("uncertainty", 2, 0.5, 0.3, None).unwrap();
        let result = active_learning_selection(vec![], vec![], vec![], config);
        assert!(result.is_err());
    }

    #[test]
    fn test_active_learning_excludes_labeled() {
        let covariates = vec![
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            vec![2.0, 2.0],
            vec![3.0, 3.0],
            vec![4.0, 4.0],
            vec![5.0, 5.0],
        ];
        let predictions = vec![
            vec![0.1, 0.9],
            vec![0.4, 0.6],
            vec![0.2, 0.8],
            vec![0.5, 0.5],
            vec![0.3, 0.7],
            vec![0.6, 0.4],
        ];
        let labeled = vec![0, 1, 2];
        let config = ActiveLearningConfig::new("uncertainty", 3, 0.5, 0.3, Some(42)).unwrap();

        let result =
            active_learning_selection(covariates, predictions, labeled.clone(), config).unwrap();
        for idx in &result.selected_indices {
            assert!(!labeled.contains(idx));
        }
    }

    #[test]
    fn test_query_by_committee_empty_ensemble() {
        let result = query_by_committee(vec![], vec![], 2);
        assert!(result.is_err());
    }

    #[test]
    fn test_query_by_committee_excludes_labeled() {
        let ensemble = vec![
            vec![vec![0.1], vec![0.5], vec![0.9], vec![0.2]],
            vec![vec![0.8], vec![0.4], vec![0.3], vec![0.7]],
        ];
        let labeled = vec![0, 2];

        let result = query_by_committee(ensemble, labeled.clone(), 2).unwrap();
        for idx in &result.selected_indices {
            assert!(!labeled.contains(idx));
        }
        assert_eq!(result.selected_indices.len(), 2);
    }

    #[test]
    fn test_sample_size_logrank_invalid_hr() {
        let result = sample_size_logrank(1.0, 0.8, 0.05, 1.0, Some(0.5), 0.0, None, None);
        assert!(result.is_err());

        let result = sample_size_logrank(-0.5, 0.8, 0.05, 1.0, Some(0.5), 0.0, None, None);
        assert!(result.is_err());

        let result = sample_size_logrank(f64::NAN, 0.8, 0.05, 1.0, Some(0.5), 0.0, None, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_sample_size_logrank_rejects_nonfinite_design_inputs() {
        let result = sample_size_logrank(0.7, f64::NAN, 0.05, 1.0, Some(0.5), 0.0, None, None);
        assert!(result.is_err());

        let result = sample_size_logrank(0.7, 0.8, f64::INFINITY, 1.0, Some(0.5), 0.0, None, None);
        assert!(result.is_err());

        let result = sample_size_logrank(0.7, 0.8, 0.05, f64::NAN, Some(0.5), 0.0, None, None);
        assert!(result.is_err());

        let result = sample_size_logrank(0.7, 0.8, 0.05, 1.0, Some(f64::NAN), 0.0, None, None);
        assert!(result.is_err());

        let result = sample_size_logrank(0.7, 0.8, 0.05, 1.0, Some(0.0), 0.0, None, None);
        assert!(result.is_err());

        let result = sample_size_logrank(0.7, 0.8, 0.05, 1.0, Some(0.5), f64::NAN, None, None);
        assert!(result.is_err());

        let result = sample_size_logrank(0.7, 0.8, 0.05, 1.0, Some(0.5), 1.0, None, None);
        assert!(result.is_err());

        let result = sample_size_logrank(0.7, 0.8, 0.05, 1.0, None, 0.0, Some(f64::NAN), Some(1.0));
        assert!(result.is_err());

        let result = sample_size_logrank(0.7, 0.8, 0.05, 1.0, None, 0.0, Some(1.0), Some(-1.0));
        assert!(result.is_err());
    }

    #[test]
    fn test_power_logrank_invalid_hr() {
        let result = power_logrank(0, 0.7, 0.05, 1.0, 0.5);
        assert!(result.is_err());

        let result = power_logrank(200, 1.0, 0.05, 1.0, 0.5);
        assert!(result.is_err());

        let result = power_logrank(200, f64::NAN, 0.05, 1.0, 0.5);
        assert!(result.is_err());
    }

    #[test]
    fn test_power_logrank_rejects_nonfinite_design_inputs() {
        let result = power_logrank(200, 0.7, f64::NAN, 1.0, 0.5);
        assert!(result.is_err());

        let result = power_logrank(200, 0.7, 0.05, f64::INFINITY, 0.5);
        assert!(result.is_err());

        let result = power_logrank(200, 0.7, 0.05, 1.0, f64::NAN);
        assert!(result.is_err());

        let result = power_logrank(200, 0.7, 0.05, 1.0, 0.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_group_sequential_invalid_stage() {
        let result = group_sequential_analysis(50, 200, 1.5, 0, 4, 0.05, 0.0, "obf");
        assert!(result.is_err());

        let result = group_sequential_analysis(50, 200, 1.5, 5, 4, 0.05, 0.0, "obf");
        assert!(result.is_err());
    }

    #[test]
    fn test_group_sequential_rejects_invalid_design_inputs() {
        let invalid_cases = [
            group_sequential_analysis(0, 200, 1.5, 1, 4, 0.05, 0.0, "obf"),
            group_sequential_analysis(50, 0, 1.5, 1, 4, 0.05, 0.0, "obf"),
            group_sequential_analysis(250, 200, 1.5, 1, 4, 0.05, 0.0, "obf"),
            group_sequential_analysis(50, 200, f64::NAN, 1, 4, 0.05, 0.0, "obf"),
            group_sequential_analysis(50, 200, 1.5, 1, 0, 0.05, 0.0, "obf"),
            group_sequential_analysis(50, 200, 1.5, 1, 4, f64::NAN, 0.0, "obf"),
            group_sequential_analysis(50, 200, 1.5, 1, 4, 0.05, f64::NAN, "obf"),
            group_sequential_analysis(50, 200, 1.5, 1, 4, 0.05, 0.0, "unknown"),
        ];

        for result in invalid_cases {
            assert!(result.is_err());
        }
    }

    #[test]
    fn test_group_sequential_pocock_boundary() {
        let result = group_sequential_analysis(100, 200, 2.0, 2, 4, 0.05, 0.0, "pocock").unwrap();
        assert!(result.efficacy_boundary > 0.0);
        assert_eq!(result.stage, 2);
    }

    #[test]
    fn test_sample_size_with_dropout() {
        let without = sample_size_logrank(0.7, 0.8, 0.05, 1.0, Some(0.5), 0.0, None, None).unwrap();
        let with_dropout =
            sample_size_logrank(0.7, 0.8, 0.05, 1.0, Some(0.5), 0.2, None, None).unwrap();
        assert!(with_dropout.required_sample_size > without.required_sample_size);
    }
}
