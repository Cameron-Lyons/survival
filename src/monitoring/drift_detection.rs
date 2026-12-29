use std::collections::BTreeMap;

use crate::internal::statistical::concordance_index_with_horizon;
use crate::monitoring::detach_if_python;
use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct DriftConfig {
    #[pyo3(get, set)]
    pub window_size: usize,
    #[pyo3(get, set)]
    pub threshold_psi: f64,
    #[pyo3(get, set)]
    pub threshold_ks: f64,
    #[pyo3(get, set)]
    pub n_bins: usize,
}

#[pymethods]
impl DriftConfig {
    #[new]
    #[pyo3(signature = (
        window_size=1000,
        threshold_psi=0.2,
        threshold_ks=0.05,
        n_bins=10
    ))]
    pub fn new(window_size: usize, threshold_psi: f64, threshold_ks: f64, n_bins: usize) -> Self {
        Self {
            window_size,
            threshold_psi,
            threshold_ks,
            n_bins,
        }
    }
}

fn bin_counts_single_pass(
    values: &[f64],
    min_val: f64,
    bin_width: f64,
    n_bins: usize,
) -> Vec<usize> {
    let mut counts = vec![0usize; n_bins];
    if n_bins == 0 {
        return counts;
    }

    let inv_width = 1.0 / bin_width;
    if bin_width.is_finite() && bin_width > 0.0 && min_val.is_finite() && inv_width.is_finite() {
        for &x in values {
            if !x.is_finite() || x < min_val {
                // Note: upper bound of the last bin is +INFINITY, so +INFINITY is excluded
                // and -INFINITY < finite min_val is excluded; NaN is excluded.
                continue;
            }
            let raw = (x - min_val) * inv_width;
            let mut b = if !raw.is_finite() || raw >= (n_bins - 1) as f64 {
                n_bins - 1
            } else {
                raw as usize
            };
            while b > 0 && x < min_val + b as f64 * bin_width {
                b -= 1;
            }
            while b + 1 < n_bins && x >= min_val + (b + 1) as f64 * bin_width {
                b += 1;
            }
            let lower = min_val + b as f64 * bin_width;
            let upper = if b == n_bins - 1 {
                f64::INFINITY
            } else {
                min_val + (b + 1) as f64 * bin_width
            };
            if x >= lower && x < upper {
                counts[b] += 1;
            }
        }
    } else {
        for (b, count) in counts.iter_mut().enumerate() {
            let lower = min_val + b as f64 * bin_width;
            let upper = if b == n_bins - 1 {
                f64::INFINITY
            } else {
                min_val + (b + 1) as f64 * bin_width
            };
            *count = values.iter().filter(|&&x| x >= lower && x < upper).count();
        }
    }

    counts
}

fn compute_psi_with_bounds(
    reference: &[f64],
    current: &[f64],
    n_bins: usize,
    min_val: f64,
    max_val: f64,
) -> f64 {
    if reference.is_empty() || current.is_empty() || n_bins == 0 {
        return 0.0;
    }

    if (max_val - min_val).abs() < 1e-10 {
        return 0.0;
    }

    let bin_width = (max_val - min_val) / n_bins as f64;
    let ref_counts = bin_counts_single_pass(reference, min_val, bin_width, n_bins);
    let cur_counts = bin_counts_single_pass(current, min_val, bin_width, n_bins);

    let ref_total = reference.len() as f64;
    let cur_total = current.len() as f64;
    let ref_denom = ref_total + 0.001 * n_bins as f64;
    let cur_denom = cur_total + 0.001 * n_bins as f64;

    let mut psi = 0.0;
    for b in 0..n_bins {
        let ref_pct = (ref_counts[b] as f64 + 0.001) / ref_denom;
        let cur_pct = (cur_counts[b] as f64 + 0.001) / cur_denom;
        psi += (cur_pct - ref_pct) * (cur_pct / ref_pct).ln();
    }

    psi
}

fn compute_psi(reference: &[f64], current: &[f64], n_bins: usize) -> f64 {
    if reference.is_empty() || current.is_empty() || n_bins == 0 {
        return 0.0;
    }

    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    for &x in reference.iter().chain(current.iter()) {
        min_val = min_val.min(x);
        max_val = max_val.max(x);
    }

    compute_psi_with_bounds(reference, current, n_bins, min_val, max_val)
}

fn compute_ks_from_sorted_non_nan(
    ref_sorted: &[f64],
    cur_sorted: &[f64],
    n1: f64,
    n2: f64,
) -> (f64, f64) {
    let r_len = ref_sorted.len();
    let c_len = cur_sorted.len();
    let mut i = 0usize;
    let mut j = 0usize;
    let mut max_diff = 0.0f64;

    while i < r_len || j < c_len {
        let x = match (ref_sorted.get(i), cur_sorted.get(j)) {
            (Some(&a), Some(&b)) => {
                if a <= b {
                    a
                } else {
                    b
                }
            }
            (Some(&a), None) => a,
            (None, Some(&b)) => b,
            (None, None) => break,
        };
        while i < r_len && ref_sorted[i] <= x {
            i += 1;
        }
        while j < c_len && cur_sorted[j] <= x {
            j += 1;
        }
        let ref_cdf = i as f64 / n1;
        let cur_cdf = j as f64 / n2;
        max_diff = max_diff.max((ref_cdf - cur_cdf).abs());
    }

    let en = (n1 * n2 / (n1 + n2)).sqrt();
    let lambda = (en + 0.12 + 0.11 / en) * max_diff;
    let pvalue = 2.0 * (-2.0 * lambda * lambda).exp();

    (max_diff, pvalue.clamp(0.0, 1.0))
}

#[cfg(test)]
fn compute_ks_statistic(reference: &[f64], current: &[f64]) -> (f64, f64) {
    if reference.is_empty() || current.is_empty() {
        return (0.0, 1.0);
    }

    // NaN values never satisfy `v <= x` in original; filter them out before sorting/sweeping.
    let mut ref_sorted: Vec<f64> = reference.iter().copied().filter(|v| !v.is_nan()).collect();
    ref_sorted.sort_unstable_by(f64::total_cmp);

    let mut cur_sorted: Vec<f64> = current.iter().copied().filter(|v| !v.is_nan()).collect();
    cur_sorted.sort_unstable_by(f64::total_cmp);

    compute_ks_from_sorted_non_nan(
        &ref_sorted,
        &cur_sorted,
        reference.len() as f64,
        current.len() as f64,
    )
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct FeatureDriftResult {
    #[pyo3(get)]
    pub feature_name: String,
    #[pyo3(get)]
    pub psi: f64,
    #[pyo3(get)]
    pub ks_statistic: f64,
    #[pyo3(get)]
    pub ks_pvalue: f64,
    #[pyo3(get)]
    pub has_drift: bool,
    #[pyo3(get)]
    pub drift_severity: String,
}

#[pymethods]
impl FeatureDriftResult {
    fn __repr__(&self) -> String {
        format!(
            "FeatureDriftResult({}, PSI={:.3}, drift={})",
            self.feature_name, self.psi, self.has_drift
        )
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct DriftReport {
    #[pyo3(get)]
    pub feature_results: Vec<FeatureDriftResult>,
    #[pyo3(get)]
    pub overall_drift_detected: bool,
    #[pyo3(get)]
    pub n_features_drifted: usize,
    #[pyo3(get)]
    pub prediction_drift_psi: f64,
    #[pyo3(get)]
    pub prediction_drift_detected: bool,
}

#[pymethods]
impl DriftReport {
    fn __repr__(&self) -> String {
        format!(
            "DriftReport(features_drifted={}/{}, pred_drift={})",
            self.n_features_drifted,
            self.feature_results.len(),
            self.prediction_drift_detected
        )
    }

    #[cfg(feature = "python")]
    fn to_summary(&self) -> String {
        let mut s = String::new();
        s.push_str("=== Drift Detection Report ===\n\n");

        s.push_str(&format!(
            "Overall Drift: {}\n",
            if self.overall_drift_detected {
                "DETECTED"
            } else {
                "None"
            }
        ));
        s.push_str(&format!(
            "Features with drift: {}/{}\n",
            self.n_features_drifted,
            self.feature_results.len()
        ));
        s.push_str(&format!(
            "Prediction drift PSI: {:.4}\n\n",
            self.prediction_drift_psi
        ));

        if !self.feature_results.is_empty() {
            s.push_str("Feature Details:\n");
            s.push_str("| Feature | PSI | KS | Drift |\n");
            s.push_str("|---------|-----|----|---------|\n");

            for f in &self.feature_results {
                s.push_str(&format!(
                    "| {} | {:.4} | {:.4} | {} |\n",
                    f.feature_name, f.psi, f.ks_statistic, f.drift_severity
                ));
            }
        }

        s
    }
}

#[pyfunction]
#[pyo3(signature = (
    reference_features,
    current_features,
    feature_names,
    reference_predictions=None,
    current_predictions=None,
    config=None
))]
pub fn detect_drift(
    reference_features: Vec<Vec<f64>>,
    current_features: Vec<Vec<f64>>,
    feature_names: Vec<String>,
    reference_predictions: Option<Vec<f64>>,
    current_predictions: Option<Vec<f64>>,
    config: Option<DriftConfig>,
) -> PyResult<DriftReport> {
    let config = config.unwrap_or_else(|| DriftConfig::new(1000, 0.2, 0.05, 10));

    if reference_features.is_empty() || current_features.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Reference and current features must not be empty",
        ));
    }

    let n_features = reference_features[0].len();
    if feature_names.len() != n_features {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "feature_names must match number of features",
        ));
    }

    Ok(detach_if_python(move || {
        let n_ref = reference_features.len();
        let n_cur = current_features.len();
        let compute_feature = |f: usize| -> FeatureDriftResult {
            let mut ref_sorted = Vec::with_capacity(n_ref);
            for r in &reference_features {
                let v = r[f];
                if !v.is_nan() {
                    ref_sorted.push(v);
                }
            }
            ref_sorted.sort_unstable_by(f64::total_cmp);

            let mut cur_sorted = Vec::with_capacity(n_cur);
            for c in &current_features {
                let v = c[f];
                if !v.is_nan() {
                    cur_sorted.push(v);
                }
            }
            cur_sorted.sort_unstable_by(f64::total_cmp);

            let min_val = match (ref_sorted.first(), cur_sorted.first()) {
                (Some(&a), Some(&b)) => a.min(b),
                (Some(&a), None) => a,
                (None, Some(&b)) => b,
                (None, None) => f64::INFINITY,
            };
            let max_val = match (ref_sorted.last(), cur_sorted.last()) {
                (Some(&a), Some(&b)) => a.max(b),
                (Some(&a), None) => a,
                (None, Some(&b)) => b,
                (None, None) => f64::NEG_INFINITY,
            };

            let psi = if ref_sorted.len() == n_ref && cur_sorted.len() == n_cur {
                compute_psi_with_bounds(&ref_sorted, &cur_sorted, config.n_bins, min_val, max_val)
            } else {
                let ref_vals: Vec<f64> = reference_features.iter().map(|r| r[f]).collect();
                let cur_vals: Vec<f64> = current_features.iter().map(|c| c[f]).collect();
                compute_psi_with_bounds(&ref_vals, &cur_vals, config.n_bins, min_val, max_val)
            };

            let (ks_stat, ks_pvalue) = compute_ks_from_sorted_non_nan(
                &ref_sorted,
                &cur_sorted,
                n_ref as f64,
                n_cur as f64,
            );

            let has_drift = psi > config.threshold_psi || ks_pvalue < config.threshold_ks;
            let drift_severity = if psi < 0.1 {
                "None".to_string()
            } else if psi < 0.2 {
                "Minor".to_string()
            } else if psi < 0.3 {
                "Moderate".to_string()
            } else {
                "Severe".to_string()
            };

            FeatureDriftResult {
                feature_name: feature_names[f].clone(),
                psi,
                ks_statistic: ks_stat,
                ks_pvalue,
                has_drift,
                drift_severity,
            }
        };

        let feature_results: Vec<FeatureDriftResult> =
            if n_features > 1 && n_features * (n_ref + n_cur) >= 8_192 {
                (0..n_features)
                    .into_par_iter()
                    .map(compute_feature)
                    .collect()
            } else {
                (0..n_features).map(compute_feature).collect()
            };

        let n_features_drifted = feature_results.iter().filter(|r| r.has_drift).count();

        let prediction_drift_psi = match (&reference_predictions, &current_predictions) {
            (Some(ref_pred), Some(cur_pred)) => compute_psi(ref_pred, cur_pred, config.n_bins),
            _ => 0.0,
        };

        let prediction_drift_detected = prediction_drift_psi > config.threshold_psi;
        let overall_drift_detected = n_features_drifted > 0 || prediction_drift_detected;

        DriftReport {
            feature_results,
            overall_drift_detected,
            n_features_drifted,
            prediction_drift_psi,
            prediction_drift_detected,
        }
    }))
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct PerformanceDriftResult {
    #[pyo3(get)]
    pub time_periods: Vec<String>,
    #[pyo3(get)]
    pub c_indices: Vec<f64>,
    #[pyo3(get)]
    pub calibration_slopes: Vec<f64>,
    #[pyo3(get)]
    pub drift_detected: bool,
    #[pyo3(get)]
    pub c_index_change: f64,
    #[pyo3(get)]
    pub recommendation: String,
}

#[pymethods]
impl PerformanceDriftResult {
    fn __repr__(&self) -> String {
        format!(
            "PerformanceDriftResult(periods={}, drift={})",
            self.time_periods.len(),
            self.drift_detected
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    predictions,
    time,
    event,
    period_labels,
    c_index_threshold=0.05
))]
pub fn monitor_performance(
    predictions: Vec<f64>,
    time: Vec<f64>,
    event: Vec<i32>,
    period_labels: Vec<String>,
    c_index_threshold: f64,
) -> PyResult<PerformanceDriftResult> {
    let n = predictions.len();
    if n == 0 || time.len() != n || event.len() != n || period_labels.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All inputs must have the same non-zero length",
        ));
    }

    Ok(detach_if_python(move || {
        let mut period_buckets: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (i, p) in period_labels.iter().enumerate() {
            period_buckets.entry(p.as_str()).or_default().push(i);
        }

        let eligible: Vec<(&str, Vec<usize>)> = period_buckets
            .into_iter()
            .filter(|(_, idx)| idx.len() >= 20)
            .collect();

        let eval_period = |(period, indices): &(&str, Vec<usize>)| -> (String, f64, f64) {
            let period_pred: Vec<f64> = indices.iter().map(|&i| predictions[i]).collect();
            let period_time: Vec<f64> = indices.iter().map(|&i| time[i]).collect();
            let period_event: Vec<i32> = indices.iter().map(|&i| event[i]).collect();

            let c_index = compute_c_index_internal(&period_pred, &period_time, &period_event);
            let cal_slope = compute_calibration_slope(&period_pred, &period_time, &period_event);
            ((*period).to_string(), c_index, cal_slope)
        };

        let metrics: Vec<(String, f64, f64)> = if eligible.len() > 1 && n >= 500 {
            eligible.par_iter().map(eval_period).collect()
        } else {
            eligible.iter().map(eval_period).collect()
        };

        let mut time_periods = Vec::with_capacity(metrics.len());
        let mut c_indices = Vec::with_capacity(metrics.len());
        let mut calibration_slopes = Vec::with_capacity(metrics.len());
        for (p, c, s) in metrics {
            time_periods.push(p);
            c_indices.push(c);
            calibration_slopes.push(s);
        }

        let c_index_change = if c_indices.len() >= 2 {
            c_indices[c_indices.len() - 1] - c_indices[0]
        } else {
            0.0
        };

        let drift_detected = c_index_change.abs() > c_index_threshold;

        let recommendation = if drift_detected {
            if c_index_change < 0.0 {
                "Performance degradation detected. Consider model retraining.".to_string()
            } else {
                "Performance improvement detected. Verify data quality.".to_string()
            }
        } else {
            "Model performance stable. Continue monitoring.".to_string()
        };

        PerformanceDriftResult {
            time_periods,
            c_indices,
            calibration_slopes,
            drift_detected,
            c_index_change,
            recommendation,
        }
    }))
}

fn compute_c_index_internal(predictions: &[f64], time: &[f64], event: &[i32]) -> f64 {
    concordance_index_with_horizon(predictions, time, event, None)
}

fn compute_calibration_slope(predictions: &[f64], _time: &[f64], _event: &[i32]) -> f64 {
    let n = predictions.len();
    if n == 0 {
        return 1.0;
    }

    1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_psi_identical() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let psi = compute_psi(&data, &data, 5);
        assert!(psi < 0.1);
    }

    #[test]
    fn test_ks_identical() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let (ks, pvalue) = compute_ks_statistic(&data, &data);
        assert!(ks < 0.01);
        assert!(pvalue > 0.5);
    }

    #[test]
    fn test_drift_detection() {
        let reference: Vec<Vec<f64>> = (0..100)
            .map(|i| vec![i as f64 / 100.0, (i as f64 / 100.0) + 1.0])
            .collect();
        let current: Vec<Vec<f64>> = (0..100)
            .map(|i| vec![(i as f64 / 100.0) + 0.01, (i as f64 / 100.0) + 1.01])
            .collect();
        let names = vec!["f1".to_string(), "f2".to_string()];

        let result = detect_drift(reference, current, names, None, None, None).unwrap();
        assert_eq!(result.feature_results.len(), 2);
    }
}
