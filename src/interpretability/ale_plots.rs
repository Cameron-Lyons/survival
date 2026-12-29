use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ALEResult {
    #[pyo3(get)]
    pub feature_values: Vec<f64>,
    #[pyo3(get)]
    pub ale_values: Vec<f64>,
    #[pyo3(get)]
    pub feature_index: usize,
    #[pyo3(get)]
    pub num_intervals: usize,
}

#[pymethods]
impl ALEResult {
    fn __repr__(&self) -> String {
        format!(
            "ALEResult(feature_index={}, num_intervals={})",
            self.feature_index, self.num_intervals
        )
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ALE2DResult {
    #[pyo3(get)]
    pub feature1_values: Vec<f64>,
    #[pyo3(get)]
    pub feature2_values: Vec<f64>,
    #[pyo3(get)]
    pub ale_values: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub feature1_index: usize,
    #[pyo3(get)]
    pub feature2_index: usize,
}

#[pymethods]
impl ALE2DResult {
    fn __repr__(&self) -> String {
        format!(
            "ALE2DResult(feature1={}, feature2={})",
            self.feature1_index, self.feature2_index
        )
    }
}

fn compute_quantile_bins(values: &[f64], num_intervals: usize) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);

    let n = sorted.len();
    let mut bins = Vec::with_capacity(num_intervals + 1);

    for i in 0..=num_intervals {
        let idx = (i * (n - 1)) / num_intervals;
        bins.push(sorted[idx]);
    }

    bins.dedup_by(|a, b| (*a - *b).abs() < 1e-10);
    bins
}

#[inline]
fn find_interval(value: f64, bins: &[f64]) -> usize {
    if bins.len() < 2 || !(value >= bins[0] && value < bins[bins.len() - 1]) {
        return bins.len().saturating_sub(2);
    }
    bins.partition_point(|&b| b <= value).saturating_sub(1)
}

fn fold_binned_sums_counts<F>(
    n: usize,
    n_bins: usize,
    parallel: bool,
    step: F,
) -> (Vec<f64>, Vec<usize>)
where
    F: Fn(&mut [f64], &mut [usize], usize) + Sync,
{
    if parallel {
        (0..n)
            .into_par_iter()
            .fold(
                || (vec![0.0; n_bins], vec![0usize; n_bins]),
                |(mut s, mut c), idx| {
                    step(&mut s, &mut c, idx);
                    (s, c)
                },
            )
            .reduce(
                || (vec![0.0; n_bins], vec![0usize; n_bins]),
                |(mut s1, mut c1), (s2, c2)| {
                    for i in 0..n_bins {
                        s1[i] += s2[i];
                        c1[i] += c2[i];
                    }
                    (s1, c1)
                },
            )
    } else {
        let mut s = vec![0.0; n_bins];
        let mut c = vec![0usize; n_bins];
        for idx in 0..n {
            step(&mut s, &mut c, idx);
        }
        (s, c)
    }
}

fn finalize_ale_curve(
    interval_sums: &[f64],
    interval_counts: &[usize],
    actual_intervals: usize,
) -> Vec<f64> {
    let mut ale_values = vec![0.0; actual_intervals + 1];
    let mut cumsum = 0.0;

    for i in 0..actual_intervals {
        let avg_diff = if interval_counts[i] > 0 {
            interval_sums[i] / interval_counts[i] as f64
        } else {
            0.0
        };
        cumsum += avg_diff;
        ale_values[i + 1] = cumsum;
    }

    let mean_ale: f64 = ale_values.iter().sum::<f64>() / ale_values.len() as f64;
    for v in &mut ale_values {
        *v -= mean_ale;
    }
    ale_values
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    predictions,
    feature_index,
    num_intervals=20
))]
pub fn compute_ale(
    covariates: Vec<Vec<f64>>,
    predictions: Vec<f64>,
    feature_index: usize,
    num_intervals: usize,
) -> PyResult<ALEResult> {
    if covariates.is_empty() || predictions.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates and predictions must not be empty",
        ));
    }

    if covariates.len() != predictions.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates and predictions must have the same length",
        ));
    }

    if feature_index >= covariates[0].len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "feature_index out of bounds",
        ));
    }

    crate::interpretability::detach_gil(move || {
        let feature_values: Vec<f64> = covariates.iter().map(|c| c[feature_index]).collect();
        let bins = compute_quantile_bins(&feature_values, num_intervals);
        let actual_intervals = bins.len().saturating_sub(1);

        let valid_interval: Vec<bool> = (0..actual_intervals)
            .map(|i| (bins[i + 1] - bins[i]) > 1e-10)
            .collect();

        let (interval_sums, interval_counts) = fold_binned_sums_counts(
            feature_values.len(),
            actual_intervals,
            feature_values.len() >= 4096,
            |sums, counts, idx| {
                let interval = find_interval(feature_values[idx], &bins);
                if interval < actual_intervals && valid_interval[interval] {
                    sums[interval] += predictions[idx];
                    counts[interval] += 1;
                }
            },
        );

        let ale_values = finalize_ale_curve(&interval_sums, &interval_counts, actual_intervals);

        Ok(ALEResult {
            feature_values: bins,
            ale_values,
            feature_index,
            num_intervals: actual_intervals,
        })
    })
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    predictions,
    feature1_index,
    feature2_index,
    num_intervals=10
))]
pub fn compute_ale_2d(
    covariates: Vec<Vec<f64>>,
    predictions: Vec<f64>,
    feature1_index: usize,
    feature2_index: usize,
    num_intervals: usize,
) -> PyResult<ALE2DResult> {
    if covariates.is_empty() || predictions.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates and predictions must not be empty",
        ));
    }

    let n_features = covariates[0].len();
    if feature1_index >= n_features || feature2_index >= n_features {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "feature indices out of bounds",
        ));
    }

    crate::interpretability::detach_gil(move || {
        let feature1_values: Vec<f64> = covariates.iter().map(|c| c[feature1_index]).collect();
        let feature2_values: Vec<f64> = covariates.iter().map(|c| c[feature2_index]).collect();

        let bins1 = compute_quantile_bins(&feature1_values, num_intervals);
        let bins2 = compute_quantile_bins(&feature2_values, num_intervals);

        let n1 = bins1.len().saturating_sub(1);
        let n2 = bins2.len().saturating_sub(1);
        let total_cells = n1 * n2;

        let (cell_sums, cell_counts) = fold_binned_sums_counts(
            predictions.len(),
            total_cells,
            predictions.len() >= 4096,
            |sums, counts, idx| {
                let i1 = find_interval(feature1_values[idx], &bins1);
                let i2 = find_interval(feature2_values[idx], &bins2);
                if i1 < n1 && i2 < n2 {
                    let cell = i1 * n2 + i2;
                    sums[cell] += predictions[idx];
                    counts[cell] += 1;
                }
            },
        );

        let mut ale_grid = vec![vec![0.0; n2 + 1]; n1 + 1];
        for i in 0..n1 {
            for j in 0..n2 {
                let cell = i * n2 + j;
                let avg = if cell_counts[cell] > 0 {
                    cell_sums[cell] / cell_counts[cell] as f64
                } else {
                    0.0
                };
                ale_grid[i + 1][j + 1] = avg;
            }
        }

        for i in 1..=n1 {
            for j in 1..=n2 {
                ale_grid[i][j] += ale_grid[i - 1][j] + ale_grid[i][j - 1] - ale_grid[i - 1][j - 1];
            }
        }

        let total: f64 = ale_grid.iter().flat_map(|row| row.iter()).sum();
        let count = ((n1 + 1) * (n2 + 1)) as f64;
        let mean = total / count;

        for row in &mut ale_grid {
            for v in row {
                *v -= mean;
            }
        }

        Ok(ALE2DResult {
            feature1_values: bins1,
            feature2_values: bins2,
            ale_values: ale_grid,
            feature1_index,
            feature2_index,
        })
    })
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    predictions,
    time_points,
    feature_index,
    num_intervals=20
))]
pub fn compute_time_varying_ale(
    covariates: Vec<Vec<f64>>,
    predictions: Vec<Vec<f64>>,
    time_points: Vec<f64>,
    feature_index: usize,
    num_intervals: usize,
) -> PyResult<Vec<ALEResult>> {
    if covariates.is_empty() || predictions.is_empty() || time_points.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "inputs must not be empty",
        ));
    }

    if covariates.len() != predictions.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates and predictions must have the same length",
        ));
    }

    if feature_index >= covariates[0].len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "feature_index out of bounds",
        ));
    }

    let n_times = time_points.len();
    if predictions[0].len() != n_times {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "predictions must have same number of time points",
        ));
    }

    crate::interpretability::detach_gil(move || {
        let n = covariates.len();
        let feature_values: Vec<f64> = covariates.iter().map(|c| c[feature_index]).collect();
        let bins = compute_quantile_bins(&feature_values, num_intervals);
        let actual_intervals = bins.len().saturating_sub(1);

        let valid_interval: Vec<bool> = (0..actual_intervals)
            .map(|i| (bins[i + 1] - bins[i]) > 1e-10)
            .collect();

        let mut sample_interval = vec![usize::MAX; n];
        let mut interval_counts = vec![0usize; actual_intervals];
        for (i, &fv) in feature_values.iter().enumerate() {
            let interval = find_interval(fv, &bins);
            if interval < actual_intervals && valid_interval[interval] {
                sample_interval[i] = interval;
                interval_counts[interval] += 1;
            }
        }

        let buf_len = actual_intervals * n_times;
        let accum = |sums: &mut [f64], i: usize| {
            let interval = sample_interval[i];
            if interval != usize::MAX {
                let dst = &mut sums[interval * n_times..(interval + 1) * n_times];
                let pred_row = &predictions[i];
                for t in 0..n_times {
                    dst[t] += pred_row[t];
                }
            }
        };
        let sums_flat: Vec<f64> = if n * n_times >= 8192 {
            (0..n)
                .into_par_iter()
                .fold(
                    || vec![0.0; buf_len],
                    |mut sums, i| {
                        accum(&mut sums, i);
                        sums
                    },
                )
                .reduce(
                    || vec![0.0; buf_len],
                    |mut s1, s2| {
                        for i in 0..buf_len {
                            s1[i] += s2[i];
                        }
                        s1
                    },
                )
        } else {
            let mut sums = vec![0.0; buf_len];
            for i in 0..n {
                accum(&mut sums, i);
            }
            sums
        };

        let results: Vec<ALEResult> = (0..n_times)
            .map(|t| {
                let interval_sums: Vec<f64> = (0..actual_intervals)
                    .map(|i| sums_flat[i * n_times + t])
                    .collect();
                ALEResult {
                    feature_values: bins.clone(),
                    ale_values: finalize_ale_curve(
                        &interval_sums,
                        &interval_counts,
                        actual_intervals,
                    ),
                    feature_index,
                    num_intervals: actual_intervals,
                }
            })
            .collect();

        Ok(results)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantile_bins() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let bins = compute_quantile_bins(&values, 4);
        assert!(bins.len() >= 2);
        assert!((bins[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_find_interval() {
        let bins = vec![0.0, 1.0, 2.0, 3.0];
        assert_eq!(find_interval(0.5, &bins), 0);
        assert_eq!(find_interval(1.5, &bins), 1);
        assert_eq!(find_interval(2.5, &bins), 2);
    }

    #[test]
    fn test_ale_computation() {
        let covariates = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
        let predictions = vec![0.0, 1.0, 2.0, 3.0];
        let result = compute_ale(covariates, predictions, 0, 2).unwrap();
        assert!(!result.ale_values.is_empty());
    }
}
