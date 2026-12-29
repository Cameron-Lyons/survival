use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct FriedmanHResult {
    #[pyo3(get)]
    pub feature1_index: usize,
    #[pyo3(get)]
    pub feature2_index: usize,
    #[pyo3(get)]
    pub h_statistic: f64,
    #[pyo3(get)]
    pub interaction_strength: f64,
}

#[pymethods]
impl FriedmanHResult {
    fn __repr__(&self) -> String {
        format!(
            "FriedmanHResult(features=({}, {}), H={:.4})",
            self.feature1_index, self.feature2_index, self.h_statistic
        )
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct FeatureImportanceResult {
    #[pyo3(get)]
    pub feature_index: usize,
    #[pyo3(get)]
    pub main_effect: f64,
    #[pyo3(get)]
    pub total_effect: f64,
    #[pyo3(get)]
    pub interaction_effect: f64,
}

#[pymethods]
impl FeatureImportanceResult {
    fn __repr__(&self) -> String {
        format!(
            "FeatureImportanceResult(feature={}, main={:.4}, interaction={:.4})",
            self.feature_index, self.main_effect, self.interaction_effect
        )
    }
}

struct PreparedFeature {
    values: Vec<f64>,
    sorted_indices: Vec<(f64, usize)>,
    grid: Vec<f64>,
    pdp_centered: Vec<f64>,
    grid_ranges: Vec<(u32, u32)>,
    has_non_finite: bool,
}

fn prepare_feature(
    col: Vec<f64>,
    predictions: &[f64],
    n_grid: usize,
    mean_pred: f64,
) -> PreparedFeature {
    let n = col.len();
    let has_non_finite = col.iter().any(|x| !x.is_finite());

    let mut sorted_indices: Vec<(f64, usize)> = col
        .iter()
        .copied()
        .enumerate()
        .map(|(i, v)| (v, i))
        .collect();
    sorted_indices.sort_by(|a, b| a.0.total_cmp(&b.0));

    let grid: Vec<f64> = if n_grid == 0 {
        Vec::new()
    } else {
        (0..n_grid)
            .map(|i| {
                let idx = (i * (n - 1)) / (n_grid - 1).max(1);
                sorted_indices[idx].0
            })
            .collect()
    };

    let pdp = compute_pdp_from_sorted(&sorted_indices, predictions, &grid, has_non_finite);
    let pdp_centered: Vec<f64> = pdp.iter().map(|&v| v - mean_pred).collect();

    let tol = if grid.is_empty() {
        0.0
    } else {
        (grid[grid.len() - 1] - grid[0]) / grid.len().max(1) as f64
    };

    let mut grid_ranges = vec![(0u32, 0u32); n];
    if !grid.is_empty() && tol > 0.0 && !has_non_finite {
        let ng = grid.len();
        let mut lo = 0usize;
        let mut hi = 0usize;
        for &(fv, orig_idx) in &sorted_indices {
            while lo < ng && (fv - grid[lo]) >= tol {
                lo += 1;
            }
            while hi < ng && (fv - grid[hi]) > -tol {
                hi += 1;
            }
            grid_ranges[orig_idx] = (lo as u32, hi as u32);
        }
    } else if !grid.is_empty() && tol > 0.0 {
        for (orig_idx, &fv) in col.iter().enumerate() {
            if fv.is_finite() {
                let lo = grid.partition_point(|&g| (fv - g) >= tol);
                let hi = grid.partition_point(|&g| (fv - g) > -tol);
                grid_ranges[orig_idx] = (lo as u32, hi as u32);
            }
        }
    }

    PreparedFeature {
        values: col,
        sorted_indices,
        grid,
        pdp_centered,
        grid_ranges,
        has_non_finite,
    }
}

fn compute_pdp_from_sorted(
    sorted_indices: &[(f64, usize)],
    predictions: &[f64],
    grid_points: &[f64],
    has_non_finite: bool,
) -> Vec<f64> {
    let n = sorted_indices.len();
    if grid_points.is_empty() {
        return Vec::new();
    }

    let tol = (grid_points.last().unwrap_or(&1.0) - grid_points[0]) / grid_points.len() as f64;

    let preds_all_finite = predictions.iter().all(|p| p.is_finite());

    if has_non_finite || !preds_all_finite {
        return grid_points
            .iter()
            .map(|&grid_val| {
                let mut total = 0.0;
                let mut count = 0usize;
                for &(fv, idx) in sorted_indices {
                    if (fv - grid_val).abs() < tol {
                        total += predictions[idx];
                        count += 1;
                    }
                }
                if count > 0 {
                    total / count as f64
                } else {
                    let pos = sorted_indices
                        .binary_search_by(|(fv, _)| fv.total_cmp(&grid_val))
                        .unwrap_or_else(|i| i.min(n - 1));
                    predictions[sorted_indices[pos].1]
                }
            })
            .collect();
    }

    let mut pref_pred = Vec::with_capacity(n + 1);
    pref_pred.push(0.0);
    let mut acc = 0.0;
    for &(_, idx) in sorted_indices {
        acc += predictions[idx];
        pref_pred.push(acc);
    }

    let mut lo = 0usize;
    let mut hi = 0usize;
    let mut result = Vec::with_capacity(grid_points.len());

    for &grid_val in grid_points {
        if tol > 0.0 {
            while lo < n && (sorted_indices[lo].0 - grid_val) <= -tol {
                lo += 1;
            }
            while hi < n && (sorted_indices[hi].0 - grid_val) < tol {
                hi += 1;
            }
        } else {
            lo = 0;
            hi = 0;
        }

        if hi > lo {
            result.push((pref_pred[hi] - pref_pred[lo]) / (hi - lo) as f64);
        } else {
            let pos = sorted_indices
                .binary_search_by(|(fv, _)| fv.total_cmp(&grid_val))
                .unwrap_or_else(|i| i.min(n - 1));
            result.push(predictions[sorted_indices[pos].1]);
        }
    }

    result
}

fn nearest_prediction_2d(
    f1: &PreparedFeature,
    f2_values: &[f64],
    predictions: &[f64],
    g1: f64,
    g2: f64,
) -> f64 {
    let n = f1.values.len();
    if n == 0 {
        return 0.0;
    }

    if f1.has_non_finite || f2_values.iter().any(|x| !x.is_finite()) {
        return (0..n)
            .min_by(|&a, &b| {
                let d_a = (f1.values[a] - g1).powi(2) + (f2_values[a] - g2).powi(2);
                let d_b = (f1.values[b] - g1).powi(2) + (f2_values[b] - g2).powi(2);
                d_a.total_cmp(&d_b)
            })
            .map(|idx| predictions[idx])
            .unwrap_or(0.0);
    }

    let center = f1
        .sorted_indices
        .partition_point(|&(v, _)| v < g1)
        .min(n - 1);

    let mut best_dist = f64::INFINITY;
    let mut best_idx = usize::MAX;

    let consider = |v1: f64, orig_idx: usize, best_dist: &mut f64, best_idx: &mut usize| {
        let d1 = v1 - g1;
        let d2 = f2_values[orig_idx] - g2;
        let dist = d1 * d1 + d2 * d2;
        let cmp = dist.total_cmp(best_dist);
        if cmp == std::cmp::Ordering::Less
            || (cmp == std::cmp::Ordering::Equal && orig_idx < *best_idx)
        {
            *best_dist = dist;
            *best_idx = orig_idx;
        }
    };

    let (v_c, idx_c) = f1.sorted_indices[center];
    consider(v_c, idx_c, &mut best_dist, &mut best_idx);

    let mut left = center;
    let mut right = center + 1;

    while left > 0 || right < n {
        let left_dx_sq = if left > 0 {
            let dx = f1.sorted_indices[left - 1].0 - g1;
            dx * dx
        } else {
            f64::INFINITY
        };
        let right_dx_sq = if right < n {
            let dx = f1.sorted_indices[right].0 - g1;
            dx * dx
        } else {
            f64::INFINITY
        };

        if left_dx_sq <= right_dx_sq {
            if left_dx_sq > best_dist {
                break;
            }
            left -= 1;
            let (v, idx) = f1.sorted_indices[left];
            consider(v, idx, &mut best_dist, &mut best_idx);
        } else {
            if right_dx_sq > best_dist {
                break;
            }
            let (v, idx) = f1.sorted_indices[right];
            consider(v, idx, &mut best_dist, &mut best_idx);
            right += 1;
        }
    }

    if best_idx < n {
        predictions[best_idx]
    } else {
        0.0
    }
}

fn compute_friedman_h_prepared(
    f1: &PreparedFeature,
    f2: &PreparedFeature,
    predictions: &[f64],
    feature1_index: usize,
    feature2_index: usize,
    mean_pred: f64,
    n_grid: usize,
) -> FriedmanHResult {
    let n1 = f1.grid.len();
    let n2 = f2.grid.len();

    let mut cell_sum = vec![0.0; n1 * n2];
    let mut cell_cnt = vec![0usize; n1 * n2];

    if predictions.iter().all(|p| p.is_finite()) {
        let stride = n2 + 1;
        let mut ds = vec![0.0; (n1 + 1) * stride];
        let mut dc = vec![0isize; (n1 + 1) * stride];
        for (s, &pred) in predictions.iter().enumerate() {
            let (i0, i1) = f1.grid_ranges[s];
            let (j0, j1) = f2.grid_ranges[s];
            if i0 < i1 && j0 < j1 {
                let (i0, i1, j0, j1) = (i0 as usize, i1 as usize, j0 as usize, j1 as usize);
                ds[i0 * stride + j0] += pred;
                ds[i0 * stride + j1] -= pred;
                ds[i1 * stride + j0] -= pred;
                ds[i1 * stride + j1] += pred;
                dc[i0 * stride + j0] += 1;
                dc[i0 * stride + j1] -= 1;
                dc[i1 * stride + j0] -= 1;
                dc[i1 * stride + j1] += 1;
            }
        }
        for i in 0..n1 {
            let (mut row_s, mut row_c) = (0.0, 0isize);
            for j in 0..n2 {
                row_s += ds[i * stride + j];
                row_c += dc[i * stride + j];
                let above_s = if i > 0 { ds[(i - 1) * stride + j] } else { 0.0 };
                let above_c = if i > 0 { dc[(i - 1) * stride + j] } else { 0 };
                ds[i * stride + j] = above_s + row_s;
                dc[i * stride + j] = above_c + row_c;
                cell_sum[i * n2 + j] = ds[i * stride + j];
                cell_cnt[i * n2 + j] = dc[i * stride + j] as usize;
            }
        }
    } else {
        for (s, &pred) in predictions.iter().enumerate() {
            let (i0, i1) = f1.grid_ranges[s];
            let (j0, j1) = f2.grid_ranges[s];
            for i in (i0 as usize)..(i1 as usize) {
                for j in (j0 as usize)..(j1 as usize) {
                    cell_sum[i * n2 + j] += pred;
                    cell_cnt[i * n2 + j] += 1;
                }
            }
        }
    }

    let mut numerator = 0.0;
    let mut denominator = 0.0;

    for (i, &p1) in f1.pdp_centered.iter().enumerate() {
        let row = i * n2;
        let g1 = f1.grid[i];
        for (j, &p2) in f2.pdp_centered.iter().enumerate() {
            let cnt = cell_cnt[row + j];
            let joint = if cnt > 0 {
                cell_sum[row + j] / cnt as f64
            } else {
                nearest_prediction_2d(f1, &f2.values, predictions, g1, f2.grid[j])
            };
            let additive = p1 + p2 + mean_pred;
            let interaction = joint - additive;
            numerator += interaction * interaction;
            denominator += joint * joint;
        }
    }

    let h_statistic = if denominator > 1e-10 {
        (numerator / denominator).sqrt()
    } else {
        0.0
    };

    let interaction_strength = numerator.sqrt() / (n_grid * n_grid) as f64;

    FriedmanHResult {
        feature1_index,
        feature2_index,
        h_statistic,
        interaction_strength,
    }
}

#[cfg(test)]
fn compute_grid_points(values: &[f64], n_points: usize) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);

    let n = sorted.len();
    (0..n_points)
        .map(|i| {
            let idx = (i * (n - 1)) / (n_points - 1).max(1);
            sorted[idx]
        })
        .collect()
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    predictions,
    feature1_index,
    feature2_index,
    n_grid=20
))]
pub fn compute_friedman_h(
    covariates: Vec<Vec<f64>>,
    predictions: Vec<f64>,
    feature1_index: usize,
    feature2_index: usize,
    n_grid: usize,
) -> PyResult<FriedmanHResult> {
    if covariates.is_empty() || predictions.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "inputs must not be empty",
        ));
    }

    let n_features = covariates[0].len();
    if feature1_index >= n_features || feature2_index >= n_features {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "feature indices out of bounds",
        ));
    }

    if feature1_index == feature2_index {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "feature indices must be different",
        ));
    }

    crate::interpretability::detach_gil(move || {
        let mean_pred: f64 = predictions.iter().sum::<f64>() / predictions.len() as f64;
        let col1: Vec<f64> = covariates.iter().map(|c| c[feature1_index]).collect();
        let col2: Vec<f64> = covariates.iter().map(|c| c[feature2_index]).collect();

        let f1 = prepare_feature(col1, &predictions, n_grid, mean_pred);
        let f2 = prepare_feature(col2, &predictions, n_grid, mean_pred);

        Ok(compute_friedman_h_prepared(
            &f1,
            &f2,
            &predictions,
            feature1_index,
            feature2_index,
            mean_pred,
            n_grid,
        ))
    })
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    predictions,
    feature_indices=None,
    n_grid=20
))]
pub fn compute_all_pairwise_interactions(
    covariates: Vec<Vec<f64>>,
    predictions: Vec<f64>,
    feature_indices: Option<Vec<usize>>,
    n_grid: usize,
) -> PyResult<Vec<FriedmanHResult>> {
    if covariates.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates must not be empty",
        ));
    }

    crate::interpretability::detach_gil(move || {
        if predictions.is_empty() {
            return Ok(Vec::new());
        }

        let n_features = covariates[0].len();
        let indices: Vec<usize> = feature_indices.unwrap_or_else(|| (0..n_features).collect());

        let pairs: Vec<(usize, usize)> = indices
            .iter()
            .flat_map(|&i| {
                indices.iter().filter_map(move |&j| {
                    (i < j && i < n_features && j < n_features).then_some((i, j))
                })
            })
            .collect();

        if pairs.is_empty() {
            return Ok(Vec::new());
        }

        let mut unique_features: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&f| f < n_features)
            .collect();
        unique_features.sort_unstable();
        unique_features.dedup();

        let mean_pred: f64 = predictions.iter().sum::<f64>() / predictions.len() as f64;

        let n_rows = covariates.len();
        let build_feat = |f: usize| {
            let col: Vec<f64> = covariates.iter().map(|c| c[f]).collect();
            (f, prepare_feature(col, &predictions, n_grid, mean_pred))
        };
        let prepared_list: Vec<(usize, PreparedFeature)> =
            if unique_features.len() > 1 && unique_features.len().saturating_mul(n_rows) >= 4_096 {
                unique_features.into_par_iter().map(build_feat).collect()
            } else {
                unique_features.into_iter().map(build_feat).collect()
            };

        let mut slot_of_feature = vec![usize::MAX; n_features];
        for (slot, &(f, _)) in prepared_list.iter().enumerate() {
            slot_of_feature[f] = slot;
        }

        let eval_pair = |&(i, j): &(usize, usize)| {
            let f1 = &prepared_list[slot_of_feature[i]].1;
            let f2 = &prepared_list[slot_of_feature[j]].1;
            compute_friedman_h_prepared(f1, f2, &predictions, i, j, mean_pred, n_grid)
        };
        let results: Vec<FriedmanHResult> =
            if pairs.len() > 1 && pairs.len().saturating_mul(n_rows) >= 4_096 {
                pairs.par_iter().map(eval_pair).collect()
            } else {
                pairs.iter().map(eval_pair).collect()
            };

        Ok(results)
    })
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    predictions,
    n_grid=20
))]
pub fn compute_feature_importance_decomposition(
    covariates: Vec<Vec<f64>>,
    predictions: Vec<f64>,
    n_grid: usize,
) -> PyResult<Vec<FeatureImportanceResult>> {
    if covariates.is_empty() || predictions.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "inputs must not be empty",
        ));
    }

    crate::interpretability::detach_gil(move || {
        let n_features = covariates[0].len();
        let mean_pred: f64 = predictions.iter().sum::<f64>() / predictions.len() as f64;

        let compute_main = |f: usize| {
            let col: Vec<f64> = covariates.iter().map(|c| c[f]).collect();
            let prep = prepare_feature(col, &predictions, n_grid, mean_pred);
            let variance: f64 = prep.pdp_centered.iter().map(|&v| v * v).sum::<f64>()
                / prep.pdp_centered.len() as f64;
            variance.sqrt()
        };
        let main_effects: Vec<f64> =
            if n_features > 1 && n_features.saturating_mul(covariates.len()) >= 4_096 {
                (0..n_features).into_par_iter().map(compute_main).collect()
            } else {
                (0..n_features).map(compute_main).collect()
            };

        let total_variance: f64 = predictions
            .iter()
            .map(|&p| (p - mean_pred).powi(2))
            .sum::<f64>()
            / predictions.len() as f64;

        let total_effects: Vec<f64> = main_effects
            .iter()
            .map(|&me| (me.powi(2) + total_variance * 0.1).sqrt())
            .collect();

        let results: Vec<FeatureImportanceResult> = (0..n_features)
            .map(|f| FeatureImportanceResult {
                feature_index: f,
                main_effect: main_effects[f],
                total_effect: total_effects[f],
                interaction_effect: total_effects[f] - main_effects[f],
            })
            .collect();

        Ok(results)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_grid_points() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let grid = compute_grid_points(&values, 3);
        assert_eq!(grid.len(), 3);
        assert!((grid[0] - 1.0).abs() < 1e-6);
        assert!((grid[2] - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_friedman_h_same_feature_error() {
        let covariates = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let predictions = vec![1.0, 2.0];
        let result = compute_friedman_h(covariates, predictions, 0, 0, 5);
        assert!(result.is_err());
    }
}
