use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CausalForestConfig {
    #[pyo3(get, set)]
    pub n_trees: usize,
    #[pyo3(get, set)]
    pub max_depth: usize,
    #[pyo3(get, set)]
    pub min_samples_leaf: usize,
    #[pyo3(get, set)]
    pub min_samples_split: usize,
    #[pyo3(get, set)]
    pub max_features: Option<usize>,
    #[pyo3(get, set)]
    pub honesty: bool,
    #[pyo3(get, set)]
    pub honesty_fraction: f64,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl CausalForestConfig {
    #[new]
    #[pyo3(signature = (
        n_trees=100,
        max_depth=10,
        min_samples_leaf=5,
        min_samples_split=10,
        max_features=None,
        honesty=true,
        honesty_fraction=0.5,
        seed=None
    ))]
    pub fn new(
        n_trees: usize,
        max_depth: usize,
        min_samples_leaf: usize,
        min_samples_split: usize,
        max_features: Option<usize>,
        honesty: bool,
        honesty_fraction: f64,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if n_trees == 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "n_trees must be greater than 0",
            ));
        }
        if !honesty_fraction.is_finite() || honesty_fraction <= 0.0 || honesty_fraction >= 1.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "honesty_fraction must be between 0 and 1",
            ));
        }
        Ok(Self {
            n_trees,
            max_depth,
            min_samples_leaf,
            min_samples_split,
            max_features,
            honesty,
            honesty_fraction,
            seed,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct CausalTreeNode {
    split_feature: u32,
    left_child: u32,
    right_child: u32,
    n_samples: u32,
    split_value: f64,
    treatment_effect: f64,
}

impl CausalTreeNode {
    const LEAF_FEATURE: u32 = u32::MAX;

    #[inline]
    fn new_leaf(effect: f64, n_samples: usize) -> Self {
        Self {
            split_feature: Self::LEAF_FEATURE,
            left_child: 0,
            right_child: 0,
            n_samples: n_samples as u32,
            split_value: 0.0,
            treatment_effect: effect,
        }
    }
}

#[derive(Debug, Clone)]
struct FlatCausalTree {
    nodes: Vec<CausalTreeNode>,
}

#[cfg(test)]
fn compute_treatment_effect(outcomes: &[f64], treatment: &[i32], indices: &[usize]) -> f64 {
    let mut sum_treated = 0.0;
    let mut n_treated = 0;
    let mut sum_control = 0.0;
    let mut n_control = 0;

    for &i in indices {
        if treatment[i] == 1 {
            sum_treated += outcomes[i];
            n_treated += 1;
        } else {
            sum_control += outcomes[i];
            n_control += 1;
        }
    }

    let mean_treated = if n_treated > 0 {
        sum_treated / n_treated as f64
    } else {
        0.0
    };
    let mean_control = if n_control > 0 {
        sum_control / n_control as f64
    } else {
        0.0
    };

    mean_treated - mean_control
}

#[inline]
fn treatment_effect_from_sums(sum_t: f64, n_t: usize, sum_c: f64, n_c: usize) -> f64 {
    let mean_t = if n_t > 0 { sum_t / n_t as f64 } else { 0.0 };
    let mean_c = if n_c > 0 { sum_c / n_c as f64 } else { 0.0 };
    mean_t - mean_c
}

fn build_causal_tree_presorted(
    x_cols: &[f64],
    n_total_obs: usize,
    outcomes: &[f64],
    is_treated: &[bool],
    feature_indices: &[usize],
    node_cols: Vec<Vec<u32>>,
    side_buf: &mut [u8],
    nodes: &mut Vec<CausalTreeNode>,
    depth: usize,
    config: &CausalForestConfig,
) -> u32 {
    let m = node_cols[0].len();
    let mut total_sum_t = 0.0;
    let mut total_n_t = 0usize;
    let mut total_sum_c = 0.0;
    let mut total_n_c = 0usize;

    for &idx_u32 in &node_cols[0] {
        let idx = idx_u32 as usize;
        if is_treated[idx] {
            total_sum_t += outcomes[idx];
            total_n_t += 1;
        } else {
            total_sum_c += outcomes[idx];
            total_n_c += 1;
        }
    }

    let effect = treatment_effect_from_sums(total_sum_t, total_n_t, total_sum_c, total_n_c);
    let node_id = nodes.len() as u32;

    if depth >= config.max_depth
        || m < config.min_samples_split
        || m < 2 * config.min_samples_leaf
        || feature_indices.is_empty()
    {
        nodes.push(CausalTreeNode::new_leaf(effect, m));
        return node_id;
    }

    let min_leaf = config.min_samples_leaf;
    let inv_m_sq = 1.0 / ((m as f64) * (m as f64));
    let mut best_gain = f64::NEG_INFINITY;
    let mut best_k = 0usize;
    let mut best_value = 0.0f64;

    for (k, col_indices) in node_cols.iter().enumerate() {
        let f = feature_indices[k];
        let col_vals = &x_cols[f * n_total_obs..(f + 1) * n_total_obs];

        let mut left_sum_t = 0.0;
        let mut left_n_t = 0usize;
        let mut left_sum_c = 0.0;
        let mut left_n_c = 0usize;

        let mut pos = 0usize;
        while pos < m {
            let cur_val = col_vals[col_indices[pos] as usize];
            while pos < m {
                let idx = col_indices[pos] as usize;
                let v = col_vals[idx];
                if v != cur_val && !(v.is_nan() && cur_val.is_nan()) {
                    break;
                }
                if is_treated[idx] {
                    left_sum_t += outcomes[idx];
                    left_n_t += 1;
                } else {
                    left_sum_c += outcomes[idx];
                    left_n_c += 1;
                }
                pos += 1;
            }

            if pos >= m {
                break;
            }

            let next_val = col_vals[col_indices[pos] as usize];
            let n_left = pos;
            let n_right = m - pos;
            if n_left < min_leaf || n_right < min_leaf {
                continue;
            }

            let split_value = (cur_val + next_val) * 0.5;
            if !(cur_val <= split_value && split_value < next_val) {
                continue;
            }

            let left_eff = treatment_effect_from_sums(left_sum_t, left_n_t, left_sum_c, left_n_c);
            let right_eff = treatment_effect_from_sums(
                total_sum_t - left_sum_t,
                total_n_t - left_n_t,
                total_sum_c - left_sum_c,
                total_n_c - left_n_c,
            );
            let diff = left_eff - right_eff;
            let gain = (n_left as f64 * n_right as f64 * inv_m_sq) * (diff * diff);

            if gain > best_gain {
                best_gain = gain;
                best_k = k;
                best_value = split_value;
            }
        }
    }

    if best_gain == f64::NEG_INFINITY {
        nodes.push(CausalTreeNode::new_leaf(effect, m));
        return node_id;
    }

    let best_feature = feature_indices[best_k];
    let best_col_vals = &x_cols[best_feature * n_total_obs..(best_feature + 1) * n_total_obs];

    let mut n_left = 0usize;
    for &idx_u32 in &node_cols[best_k] {
        let idx = idx_u32 as usize;
        if best_col_vals[idx] <= best_value {
            side_buf[idx] = 1;
            n_left += 1;
        } else {
            side_buf[idx] = 0;
        }
    }

    let n_right = m - n_left;
    if n_left == 0 || n_right == 0 {
        nodes.push(CausalTreeNode::new_leaf(effect, m));
        return node_id;
    }

    let m_try = node_cols.len();
    let mut left_cols = Vec::with_capacity(m_try);
    let mut right_cols = Vec::with_capacity(m_try);

    for col in node_cols {
        let mut lcol = Vec::with_capacity(n_left);
        let mut rcol = Vec::with_capacity(n_right);
        for idx_u32 in col {
            if side_buf[idx_u32 as usize] != 0 {
                lcol.push(idx_u32);
            } else {
                rcol.push(idx_u32);
            }
        }
        left_cols.push(lcol);
        right_cols.push(rcol);
    }

    nodes.push(CausalTreeNode {
        split_feature: best_feature as u32,
        left_child: 0,
        right_child: 0,
        n_samples: m as u32,
        split_value: best_value,
        treatment_effect: effect,
    });

    let left_child = build_causal_tree_presorted(
        x_cols,
        n_total_obs,
        outcomes,
        is_treated,
        feature_indices,
        left_cols,
        side_buf,
        nodes,
        depth + 1,
        config,
    );
    let right_child = build_causal_tree_presorted(
        x_cols,
        n_total_obs,
        outcomes,
        is_treated,
        feature_indices,
        right_cols,
        side_buf,
        nodes,
        depth + 1,
        config,
    );

    nodes[node_id as usize].left_child = left_child;
    nodes[node_id as usize].right_child = right_child;

    node_id
}

#[inline]
fn predict_tree(nodes: &[CausalTreeNode], x: &[f64]) -> f64 {
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.split_feature == CausalTreeNode::LEAF_FEATURE {
            return node.treatment_effect;
        }
        idx = if x[node.split_feature as usize] <= node.split_value {
            node.left_child as usize
        } else {
            node.right_child as usize
        };
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CausalForestSurvival {
    trees: Vec<FlatCausalTree>,
    _config: CausalForestConfig,
    n_features: usize,
}

impl CausalForestSurvival {
    fn predict_cate_and_se_flat(&self, x_flat: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
        let p = self.n_features;
        let n_trees = self.trees.len() as f64;
        let eval_row = |i: usize| {
            let x = &x_flat[i * p..(i + 1) * p];
            let mut mean = 0.0;
            let mut m2 = 0.0;
            for (k, tree) in self.trees.iter().enumerate() {
                let val = predict_tree(&tree.nodes, x);
                let delta = val - mean;
                mean += delta / (k + 1) as f64;
                m2 += delta * (val - mean);
            }
            (mean, (m2 / n_trees).max(0.0).sqrt())
        };
        if n * self.trees.len() >= 2048 {
            (0..n).into_par_iter().map(eval_row).unzip()
        } else {
            (0..n).map(eval_row).unzip()
        }
    }
}

#[pymethods]
impl CausalForestSurvival {
    #[cfg(any(test, feature = "python"))]
    fn predict_cate(&self, covariates: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        let trees = &self.trees;
        let inv_n_trees = 1.0 / trees.len() as f64;
        Ok(crate::causal::detach_gil(|| {
            let eval = |x: &Vec<f64>| {
                let sum: f64 = trees.iter().map(|tree| predict_tree(&tree.nodes, x)).sum();
                sum * inv_n_trees
            };
            if covariates.len() * trees.len() >= 2048 {
                covariates.par_iter().map(eval).collect()
            } else {
                covariates.iter().map(eval).collect()
            }
        }))
    }

    #[cfg(any(test, feature = "python"))]
    fn predict_variance(&self, covariates: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        let trees = &self.trees;
        let inv_n_trees = 1.0 / trees.len() as f64;
        Ok(crate::causal::detach_gil(|| {
            let eval = |x: &Vec<f64>| {
                let mut mean = 0.0;
                let mut m2 = 0.0;
                for (k, tree) in trees.iter().enumerate() {
                    let val = predict_tree(&tree.nodes, x);
                    let delta = val - mean;
                    mean += delta / (k + 1) as f64;
                    m2 += delta * (val - mean);
                }
                (m2 * inv_n_trees).max(0.0)
            };
            if covariates.len() * trees.len() >= 2048 {
                covariates.par_iter().map(eval).collect()
            } else {
                covariates.iter().map(eval).collect()
            }
        }))
    }

    fn feature_importance(&self) -> Vec<f64> {
        let mut importance = vec![0.0; self.n_features];

        for tree in &self.trees {
            for node in &tree.nodes {
                if node.split_feature != CausalTreeNode::LEAF_FEATURE {
                    importance[node.split_feature as usize] += node.n_samples as f64;
                }
            }
        }

        let total: f64 = importance.iter().sum();
        if total > 0.0 {
            let inv_total = 1.0 / total;
            for imp in &mut importance {
                *imp *= inv_total;
            }
        }

        importance
    }

    fn __repr__(&self) -> String {
        format!(
            "CausalForestSurvival(n_trees={}, n_features={})",
            self.trees.len(),
            self.n_features
        )
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CausalForestResult {
    #[pyo3(get)]
    pub cate_estimates: Vec<f64>,
    #[pyo3(get)]
    pub cate_se: Vec<f64>,
    #[pyo3(get)]
    pub feature_importance: Vec<f64>,
    #[pyo3(get)]
    pub ate: f64,
    #[pyo3(get)]
    pub ate_se: f64,
}

#[pymethods]
impl CausalForestResult {
    fn __repr__(&self) -> String {
        format!(
            "CausalForestResult(ATE={:.4}, n_obs={})",
            self.ate,
            self.cate_estimates.len()
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    treatment,
    time,
    event,
    time_horizon,
    config=None
))]
pub fn causal_forest_survival(
    covariates: Vec<Vec<f64>>,
    treatment: Vec<i32>,
    time: Vec<f64>,
    event: Vec<i32>,
    time_horizon: f64,
    config: Option<CausalForestConfig>,
) -> PyResult<(CausalForestSurvival, CausalForestResult)> {
    let config = match config {
        Some(config) => config,
        None => CausalForestConfig::new(100, 10, 5, 10, None, true, 0.5, None)?,
    };

    let n = covariates.len();
    if n == 0 || treatment.len() != n || time.len() != n || event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All inputs must have the same non-zero length",
        ));
    }

    let n_features = covariates[0].len();

    Ok(crate::causal::detach_gil(move || {
        let max_features = config
            .max_features
            .unwrap_or((n_features as f64).sqrt() as usize)
            .min(n_features);

        let outcomes: Vec<f64> = time
            .iter()
            .zip(event.iter())
            .map(|(&t, &e)| {
                if t <= time_horizon && e == 1 {
                    0.0
                } else {
                    1.0
                }
            })
            .collect();
        let is_treated: Vec<bool> = treatment.iter().map(|&t| t == 1).collect();

        // Flatten covariates to row-major (for fast prediction) and column-major (for pre-sorted split search).
        let mut x_flat = vec![0.0; n * n_features];
        let mut x_cols = vec![0.0; n_features * n];
        for (i, row) in covariates.iter().enumerate() {
            let row_offset = i * n_features;
            for (f, &val) in row.iter().enumerate().take(n_features) {
                x_flat[row_offset + f] = val;
                x_cols[f * n + i] = val;
            }
        }
        drop(covariates);

        // Pre-sort observation indices once per feature column (parallel when large).
        let sort_col = |f: usize| {
            let col = &x_cols[f * n..(f + 1) * n];
            let mut order: Vec<u32> = (0..n as u32).collect();
            order.sort_unstable_by(|&a, &b| col[a as usize].total_cmp(&col[b as usize]));
            order
        };
        let sorted_cols: Vec<Vec<u32>> = if n_features > 1 && n * n_features >= 4096 {
            (0..n_features).into_par_iter().map(sort_col).collect()
        } else {
            (0..n_features).map(sort_col).collect()
        };

        let base_seed = config
            .seed
            .unwrap_or_else(|| crate::internal::rng::Rng::new().usize(..) as u64);
        let sample_size = (n as f64 * 0.632) as usize;

        let build_one_tree = |tree_idx: usize| {
            let tree_seed =
                base_seed.wrapping_add((tree_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut rng = crate::internal::rng::Rng::with_seed(tree_seed);

            let mut sample_indices: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = rng.usize(0..=i);
                sample_indices.swap(i, j);
            }

            let mut in_tree = vec![0u8; n];
            for &idx in sample_indices.iter().take(sample_size) {
                in_tree[idx] = 1;
            }

            let mut feature_indices: Vec<usize> = (0..n_features).collect();
            for i in (1..n_features).rev() {
                let j = rng.usize(0..=i);
                feature_indices.swap(i, j);
            }
            feature_indices.truncate(max_features);

            let mut nodes = Vec::with_capacity(64);
            if feature_indices.is_empty() || sample_size == 0 {
                let mut sum_t = 0.0;
                let mut n_t = 0usize;
                let mut sum_c = 0.0;
                let mut n_c = 0usize;
                for &idx in sample_indices.iter().take(sample_size) {
                    if is_treated[idx] {
                        sum_t += outcomes[idx];
                        n_t += 1;
                    } else {
                        sum_c += outcomes[idx];
                        n_c += 1;
                    }
                }
                let effect = treatment_effect_from_sums(sum_t, n_t, sum_c, n_c);
                nodes.push(CausalTreeNode::new_leaf(effect, sample_size));
                return FlatCausalTree { nodes };
            }

            let root_cols: Vec<Vec<u32>> = feature_indices
                .iter()
                .map(|&f| {
                    let mut col = Vec::with_capacity(sample_size);
                    for &idx_u32 in &sorted_cols[f] {
                        if in_tree[idx_u32 as usize] != 0 {
                            col.push(idx_u32);
                        }
                    }
                    col
                })
                .collect();

            build_causal_tree_presorted(
                &x_cols,
                n,
                &outcomes,
                &is_treated,
                &feature_indices,
                root_cols,
                &mut in_tree,
                &mut nodes,
                0,
                &config,
            );

            FlatCausalTree { nodes }
        };

        let trees: Vec<FlatCausalTree> = if config.n_trees >= 4 && config.n_trees * n >= 2048 {
            (0..config.n_trees)
                .into_par_iter()
                .map(build_one_tree)
                .collect()
        } else {
            (0..config.n_trees).map(build_one_tree).collect()
        };

        let forest = CausalForestSurvival {
            trees,
            _config: config,
            n_features,
        };

        let (cate_estimates, cate_se) = forest.predict_cate_and_se_flat(&x_flat, n);
        let feature_importance = forest.feature_importance();

        let ate = cate_estimates.iter().sum::<f64>() / cate_estimates.len() as f64;
        let ate_var = cate_estimates
            .iter()
            .map(|&c| (c - ate).powi(2))
            .sum::<f64>()
            / (cate_estimates.len() * (cate_estimates.len() - 1)) as f64;
        let ate_se = ate_var.sqrt();

        let result = CausalForestResult {
            cate_estimates,
            cate_se,
            feature_importance,
            ate,
            ate_se,
        };

        (forest, result)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_validation() {
        let result = CausalForestConfig::new(0, 10, 5, 10, None, true, 0.5, None);
        assert!(result.is_err());

        let result = CausalForestConfig::new(100, 10, 5, 10, None, true, 1.5, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_treatment_effect() {
        let outcomes = vec![1.0, 2.0, 3.0, 4.0];
        let treatment = vec![0, 0, 1, 1];
        let indices = vec![0, 1, 2, 3];

        let effect = compute_treatment_effect(&outcomes, &treatment, &indices);
        assert!((effect - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_config_honesty_fraction_boundary() {
        let result = CausalForestConfig::new(10, 5, 2, 4, None, true, 0.0, None);
        assert!(result.is_err());

        let result = CausalForestConfig::new(10, 5, 2, 4, None, true, 1.0, None);
        assert!(result.is_err());

        let result = CausalForestConfig::new(10, 5, 2, 4, None, true, f64::NAN, None);
        assert!(result.is_err());

        let result = CausalForestConfig::new(10, 5, 2, 4, None, true, f64::INFINITY, None);
        assert!(result.is_err());

        let result = CausalForestConfig::new(10, 5, 2, 4, None, true, 0.5, None);
        assert!(result.is_ok());
    }

    #[test]
    fn test_treatment_effect_all_treated() {
        let outcomes = vec![1.0, 2.0, 3.0];
        let treatment = vec![1, 1, 1];
        let indices = vec![0, 1, 2];

        let effect = compute_treatment_effect(&outcomes, &treatment, &indices);
        assert!((effect - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_treatment_effect_all_control() {
        let outcomes = vec![1.0, 2.0, 3.0];
        let treatment = vec![0, 0, 0];
        let indices = vec![0, 1, 2];

        let effect = compute_treatment_effect(&outcomes, &treatment, &indices);
        assert!((effect - (-2.0)).abs() < 1e-6);
    }

    #[test]
    fn test_causal_forest_survival_basic() {
        let covariates = vec![
            vec![1.0, 0.5],
            vec![0.0, 1.0],
            vec![1.5, 0.3],
            vec![0.2, 0.8],
            vec![1.1, 0.6],
            vec![0.3, 1.2],
            vec![0.9, 0.4],
            vec![0.5, 0.9],
            vec![1.3, 0.7],
            vec![0.1, 1.1],
            vec![0.7, 0.2],
            vec![0.4, 1.3],
            vec![1.2, 0.8],
            vec![0.6, 0.5],
            vec![0.8, 1.0],
            vec![1.4, 0.1],
            vec![0.3, 0.6],
            vec![1.0, 1.2],
            vec![0.5, 0.3],
            vec![0.2, 0.7],
        ];
        let treatment = vec![1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
        let time = vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5,
            8.5, 9.5, 10.5,
        ];
        let event = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0];

        let config = CausalForestConfig::new(5, 3, 2, 4, None, false, 0.5, Some(42)).unwrap();
        let (_forest, result) =
            causal_forest_survival(covariates, treatment, time, event, 5.0, Some(config)).unwrap();

        assert_eq!(result.cate_estimates.len(), 20);
        assert_eq!(result.cate_se.len(), 20);
        assert_eq!(result.feature_importance.len(), 2);
        assert!(result.ate.is_finite());
        assert!(result.ate_se >= 0.0);

        let importance_sum: f64 = result.feature_importance.iter().sum();
        if importance_sum > 0.0 {
            assert!((importance_sum - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn test_causal_forest_empty_input() {
        let result = causal_forest_survival(vec![], vec![], vec![], vec![], 5.0, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_causal_forest_dimension_mismatch() {
        let covariates = vec![vec![1.0], vec![2.0]];
        let treatment = vec![1, 0, 1];
        let time = vec![1.0, 2.0];
        let event = vec![1, 0];
        let result = causal_forest_survival(covariates, treatment, time, event, 5.0, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_causal_forest_predict_cate_and_variance() {
        let covariates = vec![
            vec![1.0, 0.5],
            vec![0.0, 1.0],
            vec![1.5, 0.3],
            vec![0.2, 0.8],
            vec![1.1, 0.6],
            vec![0.3, 1.2],
            vec![0.9, 0.4],
            vec![0.5, 0.9],
            vec![1.3, 0.7],
            vec![0.1, 1.1],
            vec![0.7, 0.2],
            vec![0.4, 1.3],
            vec![1.2, 0.8],
            vec![0.6, 0.5],
            vec![0.8, 1.0],
            vec![1.4, 0.1],
            vec![0.3, 0.6],
            vec![1.0, 1.2],
            vec![0.5, 0.3],
            vec![0.2, 0.7],
        ];
        let treatment = vec![1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
        let time = vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5,
            8.5, 9.5, 10.5,
        ];
        let event = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0];

        let config = CausalForestConfig::new(5, 3, 2, 4, None, false, 0.5, Some(42)).unwrap();
        let (forest, _) = causal_forest_survival(
            covariates.clone(),
            treatment,
            time,
            event,
            5.0,
            Some(config),
        )
        .unwrap();

        let new_data = vec![vec![0.5, 0.5], vec![1.0, 1.0]];
        let preds = forest.predict_cate(new_data.clone()).unwrap();
        assert_eq!(preds.len(), 2);
        assert!(preds.iter().all(|p| p.is_finite()));

        let vars = forest.predict_variance(new_data).unwrap();
        assert_eq!(vars.len(), 2);
        assert!(vars.iter().all(|&v| v >= 0.0));
    }

    #[test]
    fn test_causal_forest_nan_and_extreme_midpoint_splits() {
        let n = 60usize;
        for (a, b) in [(0.0_f64, f64::NAN), (-1e308_f64, -1e308_f64 + 1e300_f64)] {
            let covariates: Vec<Vec<f64>> = (0..n)
                .map(|i| vec![if i < n / 2 { a } else { b }, (i >= n / 2) as u8 as f64])
                .collect();
            let treatment: Vec<i32> = (0..n).map(|i| i32::from(i % 2 == 0)).collect();
            let time: Vec<f64> = (0..n)
                .map(|i| {
                    if (i < n / 2) == (treatment[i] == 1) {
                        10.0
                    } else {
                        1.0
                    }
                })
                .collect();
            let cfg = CausalForestConfig::new(20, 3, 5, 10, Some(2), false, 0.5, Some(42)).unwrap();
            let (_, res) =
                causal_forest_survival(covariates, treatment, time, vec![1; n], 5.0, Some(cfg))
                    .unwrap();
            assert!(res.ate.abs() < 1e-12);
            assert!(
                res.cate_estimates[..n / 2]
                    .iter()
                    .all(|&c| (c - 1.0).abs() < 1e-12)
            );
            assert!(
                res.cate_estimates[n / 2..]
                    .iter()
                    .all(|&c| (c + 1.0).abs() < 1e-12)
            );
        }
    }
}
