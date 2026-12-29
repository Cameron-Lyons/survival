use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ICEResult {
    #[pyo3(get)]
    pub grid_values: Vec<f64>,
    #[pyo3(get)]
    pub ice_curves: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub pdp_curve: Vec<f64>,
    #[pyo3(get)]
    pub feature_index: usize,
    #[pyo3(get)]
    pub centered: bool,
}

#[pymethods]
impl ICEResult {
    fn __repr__(&self) -> String {
        format!(
            "ICEResult(feature={}, n_curves={}, centered={})",
            self.feature_index,
            self.ice_curves.len(),
            self.centered
        )
    }

    #[cfg(feature = "python")]
    fn get_curve(&self, index: usize) -> PyResult<Vec<f64>> {
        self.ice_curves.get(index).cloned().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyIndexError, _>("curve index out of bounds")
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct DICEResult {
    #[pyo3(get)]
    pub grid_values: Vec<f64>,
    #[pyo3(get)]
    pub derivative_curves: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub mean_derivative: Vec<f64>,
    #[pyo3(get)]
    pub feature_index: usize,
}

#[pymethods]
impl DICEResult {
    fn __repr__(&self) -> String {
        format!(
            "DICEResult(feature={}, n_curves={})",
            self.feature_index,
            self.derivative_curves.len()
        )
    }
}

fn select_sample_indices(n: usize, sample_size: Option<usize>) -> Vec<usize> {
    if let Some(size) = sample_size
        && size < n
    {
        let step = n / size;
        (0..size).map(|i| i * step).collect()
    } else {
        (0..n).collect()
    }
}

fn compute_grid(values: &[f64], n_points: usize) -> Vec<f64> {
    let mut min_val = values[0];
    let mut max_val = values[0];
    for &v in &values[1..] {
        if v.total_cmp(&min_val) == std::cmp::Ordering::Less {
            min_val = v;
        }
        if v.total_cmp(&max_val) == std::cmp::Ordering::Greater {
            max_val = v;
        }
    }

    let denom = (n_points - 1).max(1) as f64;
    let span = max_val - min_val;
    (0..n_points)
        .map(|i| min_val + span * i as f64 / denom)
        .collect()
}

fn compute_column_means_and_vars(
    covariates: &[Vec<f64>],
    n_features: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = covariates.len() as f64;
    let mut means = vec![0.0; n_features];
    for row in covariates {
        for f in 0..n_features {
            means[f] += row[f];
        }
    }
    for m in &mut means {
        *m /= n;
    }

    let mut vars = vec![0.0; n_features];
    for row in covariates {
        for f in 0..n_features {
            let d = row[f] - means[f];
            vars[f] += d * d;
        }
    }
    (means, vars)
}

fn compute_ice_with_stats(
    covariates: &[Vec<f64>],
    predictions: &[f64],
    col_means: &[f64],
    col_vars: &[f64],
    sample_indices: &[usize],
    grid_values: &[f64],
    feature_index: usize,
    centered: bool,
    parallel_samples: bool,
) -> ICEResult {
    let n_features = col_means.len();
    let n_grid = grid_values.len();
    let pred_mean: f64 = predictions.iter().sum::<f64>() / predictions.len() as f64;

    let mut covs = vec![0.0; n_features];
    for (row, &p) in covariates.iter().zip(predictions.iter()) {
        let dp = p - pred_mean;
        for f in 0..n_features {
            covs[f] += (row[f] - col_means[f]) * dp;
        }
    }

    let weights: Vec<f64> = (0..n_features)
        .map(|f| {
            if col_vars[f] > 1e-10 {
                covs[f] / col_vars[f]
            } else {
                0.0
            }
        })
        .collect();

    let w_feat = weights[feature_index];
    let grid_terms: Vec<f64> = grid_values.iter().map(|&g| g * w_feat).collect();

    let build_curve = |&idx: &usize| -> Vec<f64> {
        let original_cov = &covariates[idx];
        let mut base_dot = 0.0;
        for f in 0..n_features {
            if f != feature_index {
                base_dot += original_cov[f] * weights[f];
            }
        }
        let mut curve = Vec::with_capacity(n_grid);
        if centered {
            let first = if n_grid > 0 {
                (base_dot + grid_terms[0]).tanh()
            } else {
                0.0
            };
            for &gt in &grid_terms {
                curve.push((base_dot + gt).tanh() - first);
            }
        } else {
            for &gt in &grid_terms {
                curve.push((base_dot + gt).tanh());
            }
        }
        curve
    };

    let ice_curves: Vec<Vec<f64>> = if parallel_samples
        && sample_indices.len() > 1
        && sample_indices.len().saturating_mul(n_grid) >= 4_096
    {
        sample_indices.par_iter().map(build_curve).collect()
    } else {
        sample_indices.iter().map(build_curve).collect()
    };

    let n_curves = ice_curves.len();
    let mut pdp_curve = vec![0.0; n_grid];
    for curve in &ice_curves {
        for j in 0..n_grid {
            pdp_curve[j] += curve[j];
        }
    }
    let inv_n_curves = 1.0 / n_curves as f64;
    for v in &mut pdp_curve {
        *v *= inv_n_curves;
    }

    ICEResult {
        grid_values: grid_values.to_vec(),
        ice_curves,
        pdp_curve,
        feature_index,
        centered,
    }
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    predictions,
    feature_index,
    n_grid=50,
    centered=false,
    sample_size=None
))]
pub fn compute_ice(
    covariates: Vec<Vec<f64>>,
    predictions: Vec<f64>,
    feature_index: usize,
    n_grid: usize,
    centered: bool,
    sample_size: Option<usize>,
) -> PyResult<ICEResult> {
    if covariates.is_empty() || predictions.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "inputs must not be empty",
        ));
    }

    if covariates.len() != predictions.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates and predictions must have same length",
        ));
    }

    let n_features = covariates[0].len();
    if feature_index >= n_features {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "feature_index out of bounds",
        ));
    }

    crate::interpretability::detach_gil(move || {
        let sample_indices = select_sample_indices(covariates.len(), sample_size);
        let feature_values: Vec<f64> = covariates.iter().map(|c| c[feature_index]).collect();
        let grid_values = compute_grid(&feature_values, n_grid);
        let (col_means, col_vars) = compute_column_means_and_vars(&covariates, n_features);

        Ok(compute_ice_with_stats(
            &covariates,
            &predictions,
            &col_means,
            &col_vars,
            &sample_indices,
            &grid_values,
            feature_index,
            centered,
            true,
        ))
    })
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    predictions,
    feature_index,
    n_grid=50,
    sample_size=None
))]
pub fn compute_dice(
    covariates: Vec<Vec<f64>>,
    predictions: Vec<f64>,
    feature_index: usize,
    n_grid: usize,
    sample_size: Option<usize>,
) -> PyResult<DICEResult> {
    let ice = compute_ice(
        covariates,
        predictions,
        feature_index,
        n_grid,
        false,
        sample_size,
    )?;

    crate::interpretability::detach_gil(move || {
        let grid_values = ice.grid_values;
        let deriv_one = |curve: &Vec<f64>| {
            let mut deriv = vec![0.0; curve.len()];
            for i in 0..curve.len() {
                if i == 0 {
                    deriv[i] = (curve[1] - curve[0]) / (grid_values[1] - grid_values[0]).max(1e-10);
                } else if i == curve.len() - 1 {
                    deriv[i] = (curve[i] - curve[i - 1])
                        / (grid_values[i] - grid_values[i - 1]).max(1e-10);
                } else {
                    deriv[i] = (curve[i + 1] - curve[i - 1])
                        / (grid_values[i + 1] - grid_values[i - 1]).max(1e-10);
                }
            }
            deriv
        };
        let derivative_curves: Vec<Vec<f64>> =
            if ice.ice_curves.len() > 1 && ice.ice_curves.len().saturating_mul(n_grid) >= 16_384 {
                ice.ice_curves.par_iter().map(deriv_one).collect()
            } else {
                ice.ice_curves.iter().map(deriv_one).collect()
            };

        let n_curves = derivative_curves.len();
        let mut mean_derivative = vec![0.0; n_grid];
        for curve in &derivative_curves {
            for j in 0..n_grid {
                mean_derivative[j] += curve[j];
            }
        }
        let inv_n_curves = 1.0 / n_curves as f64;
        for v in &mut mean_derivative {
            *v *= inv_n_curves;
        }

        Ok(DICEResult {
            grid_values,
            derivative_curves,
            mean_derivative,
            feature_index,
        })
    })
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    survival_predictions,
    time_points,
    feature_index,
    n_grid=50,
    sample_size=None
))]
pub fn compute_survival_ice(
    covariates: Vec<Vec<f64>>,
    survival_predictions: Vec<Vec<f64>>,
    time_points: Vec<f64>,
    feature_index: usize,
    n_grid: usize,
    sample_size: Option<usize>,
) -> PyResult<Vec<ICEResult>> {
    if covariates.is_empty() || survival_predictions.is_empty() || time_points.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "inputs must not be empty",
        ));
    }

    if covariates.len() != survival_predictions.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates and predictions must have same length",
        ));
    }

    let n_features = covariates[0].len();
    if feature_index >= n_features {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "feature_index out of bounds",
        ));
    }

    let n_times = time_points.len();
    if survival_predictions[0].len() != n_times {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "survival_predictions must have same number of time points",
        ));
    }

    crate::interpretability::detach_gil(move || {
        let sample_indices = select_sample_indices(covariates.len(), sample_size);
        let feature_values: Vec<f64> = covariates.iter().map(|c| c[feature_index]).collect();
        let grid_values = compute_grid(&feature_values, n_grid);
        let (col_means, col_vars) = compute_column_means_and_vars(&covariates, n_features);

        let eval_t = |t: usize| {
            let preds_at_t: Vec<f64> = survival_predictions.iter().map(|p| p[t]).collect();
            compute_ice_with_stats(
                &covariates,
                &preds_at_t,
                &col_means,
                &col_vars,
                &sample_indices,
                &grid_values,
                feature_index,
                false,
                false,
            )
        };
        let results: Vec<ICEResult> = if n_times > 1
            && n_times
                .saturating_mul(sample_indices.len())
                .saturating_mul(n_grid)
                >= 16_384
        {
            (0..n_times).into_par_iter().map(eval_t).collect()
        } else {
            (0..n_times).map(eval_t).collect()
        };

        Ok(results)
    })
}

#[pyfunction]
#[pyo3(signature = (
    ice_result,
    threshold=0.1
))]
pub fn detect_heterogeneity(ice_result: &ICEResult, threshold: f64) -> PyResult<Vec<usize>> {
    let ice_curves = &ice_result.ice_curves;
    let pdp_curve = &ice_result.pdp_curve;
    let n_curves = ice_curves.len();
    let n_grid = ice_result.grid_values.len();

    crate::interpretability::detach_gil(|| {
        let curve_dev = |curve: &Vec<f64>| {
            let mse: f64 = curve
                .iter()
                .zip(pdp_curve.iter())
                .map(|(&c, &p)| (c - p).powi(2))
                .sum();
            (mse / n_grid as f64).sqrt()
        };
        let deviations: Vec<f64> = if n_curves > 1 && n_curves.saturating_mul(n_grid) >= 16_384 {
            ice_curves.par_iter().map(curve_dev).collect()
        } else {
            ice_curves.iter().map(curve_dev).collect()
        };

        let mean_dev: f64 = deviations.iter().sum::<f64>() / n_curves as f64;
        let std_dev: f64 = (deviations
            .iter()
            .map(|&d| (d - mean_dev).powi(2))
            .sum::<f64>()
            / n_curves as f64)
            .sqrt();

        let heterogeneous_indices: Vec<usize> = deviations
            .iter()
            .enumerate()
            .filter(|(_, d)| **d > mean_dev + threshold * std_dev)
            .map(|(i, _)| i)
            .collect();

        Ok(heterogeneous_indices)
    })
}

#[pyfunction]
#[pyo3(signature = (
    ice_result,
    n_clusters=3
))]
pub fn cluster_ice_curves(ice_result: &ICEResult, n_clusters: usize) -> PyResult<Vec<usize>> {
    let ice_curves = &ice_result.ice_curves;
    let n_curves = ice_curves.len();

    if n_clusters >= n_curves {
        return Ok((0..n_curves).collect());
    }

    crate::interpretability::detach_gil(|| {
        let mut assignments = vec![0usize; n_curves];
        for (i, curve) in ice_curves.iter().enumerate() {
            let sum: f64 = curve.iter().sum();
            let bucket = ((sum * n_clusters as f64).abs() as usize) % n_clusters;
            assignments[i] = bucket;
        }

        Ok(assignments)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_grid_computation() {
        let values = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let grid = compute_grid(&values, 5);
        assert_eq!(grid.len(), 5);
        assert!((grid[0] - 0.0).abs() < 1e-6);
        assert!((grid[4] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn test_ice_computation() {
        let covariates = vec![
            vec![0.0, 1.0],
            vec![1.0, 2.0],
            vec![2.0, 3.0],
            vec![3.0, 4.0],
        ];
        let predictions = vec![0.0, 0.5, 0.7, 1.0];
        let result = compute_ice(covariates, predictions, 0, 5, false, None).unwrap();
        assert_eq!(result.ice_curves.len(), 4);
        assert_eq!(result.grid_values.len(), 5);
    }

    #[test]
    fn test_centered_ice() {
        let covariates = vec![vec![0.0], vec![1.0], vec![2.0]];
        let predictions = vec![0.0, 0.5, 1.0];
        let result = compute_ice(covariates, predictions, 0, 3, true, None).unwrap();
        for curve in &result.ice_curves {
            assert!(curve[0].abs() < 1e-6);
        }
    }
}
