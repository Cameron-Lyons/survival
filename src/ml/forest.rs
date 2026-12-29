use pyo3::prelude::*;
use rayon::prelude::*;

use super::config_validation::{
    ensure_positive_unit_interval, ensure_positive_usize, ensure_vec_capacity,
};
use super::input_validation::{
    validate_prediction_input, validate_training_shape, validate_training_values,
};
use super::utils::detach_gil;

type TreeWithOob = (TreeNode, Vec<usize>);

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SurvivalForestInput {
    #[pyo3(get)]
    pub x: Vec<f64>,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub n_vars: usize,
    #[pyo3(get)]
    pub time: Vec<f64>,
    #[pyo3(get)]
    pub status: Vec<i32>,
}

#[pymethods]
impl SurvivalForestInput {
    #[new]
    #[pyo3(signature = (x, n_obs, n_vars, time, status))]
    pub fn new(
        x: Vec<f64>,
        n_obs: usize,
        n_vars: usize,
        time: Vec<f64>,
        status: Vec<i32>,
    ) -> PyResult<Self> {
        let input = Self {
            x,
            n_obs,
            n_vars,
            time,
            status,
        };
        input.validate()?;
        Ok(input)
    }
}

impl SurvivalForestInput {
    fn validate(&self) -> PyResult<()> {
        validate_training_shape(
            self.x.len(),
            self.n_obs,
            self.n_vars,
            self.time.len(),
            self.status.len(),
        )?;
        validate_training_values(&self.x, &self.time, &self.status)
    }
}

#[derive(Clone, Copy)]
struct SurvivalForestData<'a> {
    x: &'a [f64],
    n_obs: usize,
    n_vars: usize,
    time: &'a [f64],
    status: &'a [i32],
}

impl<'a> From<&'a SurvivalForestInput> for SurvivalForestData<'a> {
    fn from(input: &'a SurvivalForestInput) -> Self {
        Self {
            x: &input.x,
            n_obs: input.n_obs,
            n_vars: input.n_vars,
            time: &input.time,
            status: &input.status,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum SplitRule {
    LogRank,
    LogRankScore,
    Conservation,
    Hellinger,
}

#[cfg(feature = "python")]
#[pymethods]
impl SplitRule {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "logrank" | "log_rank" => Ok(SplitRule::LogRank),
            "logrankscore" | "log_rank_score" => Ok(SplitRule::LogRankScore),
            "conservation" | "cons" => Ok(SplitRule::Conservation),
            "hellinger" => Ok(SplitRule::Hellinger),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown split rule",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SurvivalForestConfig {
    #[pyo3(get, set)]
    pub n_trees: usize,
    #[pyo3(get, set)]
    pub max_depth: Option<usize>,
    #[pyo3(get, set)]
    pub min_node_size: usize,
    #[pyo3(get, set)]
    pub mtry: Option<usize>,
    #[pyo3(get, set)]
    pub sample_fraction: f64,
    #[pyo3(get, set)]
    pub split_rule: SplitRule,
    #[pyo3(get, set)]
    pub n_random_splits: usize,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
    #[pyo3(get, set)]
    pub oob_error: bool,
}

#[pymethods]
impl SurvivalForestConfig {
    #[new]
    #[pyo3(signature = (
        n_trees=500,
        max_depth=None,
        min_node_size=15,
        mtry=None,
        sample_fraction=0.632,
        split_rule=SplitRule::LogRank,
        n_random_splits=10,
        seed=None,
        oob_error=true
    ))]
    pub fn new(
        n_trees: usize,
        max_depth: Option<usize>,
        min_node_size: usize,
        mtry: Option<usize>,
        sample_fraction: f64,
        split_rule: SplitRule,
        n_random_splits: usize,
        seed: Option<u64>,
        oob_error: bool,
    ) -> PyResult<Self> {
        let config = Self {
            n_trees,
            max_depth,
            min_node_size,
            mtry,
            sample_fraction,
            split_rule,
            n_random_splits,
            seed,
            oob_error,
        };
        config.validate()?;
        Ok(config)
    }
}

impl Default for SurvivalForestConfig {
    fn default() -> Self {
        Self {
            n_trees: 500,
            max_depth: None,
            min_node_size: 15,
            mtry: None,
            sample_fraction: 0.632,
            split_rule: SplitRule::LogRank,
            n_random_splits: 10,
            seed: None,
            oob_error: true,
        }
    }
}

impl SurvivalForestConfig {
    fn validate(&self) -> PyResult<()> {
        validate_survival_forest_config(self.n_trees, self.sample_fraction, self.n_random_splits)?;
        ensure_vec_capacity::<TreeWithOob>("n_trees", self.n_trees)
    }
}

fn validate_survival_forest_config(
    n_trees: usize,
    sample_fraction: f64,
    n_random_splits: usize,
) -> PyResult<()> {
    ensure_positive_usize("n_trees", n_trees)?;
    ensure_positive_unit_interval("sample_fraction", sample_fraction)?;
    ensure_positive_usize("n_random_splits", n_random_splits)?;
    Ok(())
}

#[derive(Debug, Clone)]
struct TreeNode {
    split_var: Option<usize>,
    split_value: Option<f64>,
    left: Option<Box<TreeNode>>,
    right: Option<Box<TreeNode>>,
    chf: Vec<f64>,
    leaf_risk: f64,
}

#[derive(Default)]
struct TreeScratch {
    candidate_vars: Vec<usize>,
    pairs: Vec<(f64, i32)>,
    unique_vals: Vec<f64>,
    prefix_count: Vec<usize>,
    prefix_deaths: Vec<i64>,
    leaf_events: Vec<(i64, u8)>,
}

impl TreeNode {
    fn new_leaf_from_indices(
        data: &SurvivalForestData<'_>,
        indices: &[usize],
        all_time_keys: &[i64],
        leaf_events: &mut Vec<(i64, u8)>,
    ) -> Self {
        let chf = compute_nelson_aalen_from_indices(
            data.time,
            data.status,
            indices,
            all_time_keys,
            leaf_events,
        );
        let leaf_risk = chf.last().copied().unwrap_or(0.0);
        TreeNode {
            split_var: None,
            split_value: None,
            left: None,
            right: None,
            chf,
            leaf_risk,
        }
    }
}

fn compute_nelson_aalen_from_events(
    leaf_events: &mut [(i64, u8)],
    all_time_keys: &[i64],
) -> Vec<f64> {
    if leaf_events.is_empty() {
        return vec![0.0; all_time_keys.len()];
    }

    leaf_events.sort_unstable_by_key(|&(k, _)| k);

    let mut chf = Vec::with_capacity(all_time_keys.len());
    let mut cum_haz = 0.0;
    let mut at_risk = leaf_events.len() as f64;
    let mut pos = 0usize;
    let len = leaf_events.len();

    for &t_key in all_time_keys {
        while pos < len && leaf_events[pos].0 <= t_key {
            let key = leaf_events[pos].0;
            let mut d = 0usize;
            let mut n_i = 0usize;
            while pos < len && leaf_events[pos].0 == key {
                d += leaf_events[pos].1 as usize;
                n_i += 1;
                pos += 1;
            }
            if at_risk > 0.0 {
                cum_haz += d as f64 / at_risk;
            }
            at_risk -= n_i as f64;
        }
        chf.push(cum_haz);
    }

    chf
}

fn compute_nelson_aalen_from_indices(
    times: &[f64],
    status: &[i32],
    indices: &[usize],
    all_time_keys: &[i64],
    leaf_events: &mut Vec<(i64, u8)>,
) -> Vec<f64> {
    if indices.is_empty() {
        return vec![0.0; all_time_keys.len()];
    }
    leaf_events.clear();
    leaf_events.reserve(indices.len());
    for &i in indices {
        leaf_events.push(((times[i] * 1e6) as i64, u8::from(status[i] == 1)));
    }
    compute_nelson_aalen_from_events(leaf_events, all_time_keys)
}

#[cfg(test)]
fn compute_nelson_aalen(times: &[f64], status: &[i32], all_times: &[f64]) -> Vec<f64> {
    if times.is_empty() {
        return vec![0.0; all_times.len()];
    }
    let all_time_keys: Vec<i64> = all_times.iter().map(|&t| (t * 1e6) as i64).collect();
    let mut leaf_events: Vec<(i64, u8)> = times
        .iter()
        .zip(status.iter())
        .map(|(&t, &s)| ((t * 1e6) as i64, u8::from(s == 1)))
        .collect();
    compute_nelson_aalen_from_events(&mut leaf_events, &all_time_keys)
}

#[inline]
fn log_rank_split_score_counts(n_left: usize, d_left: i64, n_right: usize, d_right: i64) -> f64 {
    if n_left == 0 || n_right == 0 {
        return f64::NEG_INFINITY;
    }

    let n_left = n_left as f64;
    let n_right = n_right as f64;
    let n_total = n_left + n_right;

    let d_left = d_left as f64;
    let d_right = d_right as f64;
    let d_total = d_left + d_right;

    if d_total == 0.0 {
        return f64::NEG_INFINITY;
    }

    let expected_left = d_total * n_left / n_total;

    let variance = d_total * (n_left / n_total) * (n_right / n_total) * (n_total - d_total)
        / (n_total - 1.0).max(1.0);

    if variance <= 0.0 {
        return f64::NEG_INFINITY;
    }

    (d_left - expected_left).powi(2) / variance
}

#[inline]
fn partition_indices_in_place(
    indices: &mut [usize],
    x: &[f64],
    n_vars: usize,
    var: usize,
    split_val: f64,
) -> usize {
    let mut write = 0usize;
    for read in 0..indices.len() {
        let obs = indices[read];
        if x[obs * n_vars + var] <= split_val {
            indices.swap(write, read);
            write += 1;
        }
    }
    write
}

fn find_best_split(
    data: &SurvivalForestData<'_>,
    indices: &[usize],
    mtry: usize,
    min_node_size: usize,
    n_random_splits: usize,
    rng: &mut crate::internal::rng::Rng,
    _split_rule: &SplitRule,
    scratch: &mut TreeScratch,
) -> Option<(usize, f64)> {
    let n_total = indices.len();
    if n_total / 2 < min_node_size || data.n_vars == 0 {
        return None;
    }

    scratch.candidate_vars.clear();
    scratch.candidate_vars.extend(0..data.n_vars);
    for i in (1..scratch.candidate_vars.len()).rev() {
        let j = rng.usize(0..=i);
        scratch.candidate_vars.swap(i, j);
    }
    scratch.candidate_vars.truncate(mtry);

    let mut best_score = f64::NEG_INFINITY;
    let mut best_split: Option<(usize, f64)> = None;
    let n_candidates = scratch.candidate_vars.len();

    for c_idx in 0..n_candidates {
        let var = scratch.candidate_vars[c_idx];

        scratch.pairs.clear();
        scratch.pairs.reserve(n_total);
        for &i in indices {
            scratch
                .pairs
                .push((data.x[i * data.n_vars + var], data.status[i]));
        }
        scratch.pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        scratch.unique_vals.clear();
        scratch.prefix_count.clear();
        scratch.prefix_deaths.clear();

        let mut running_count = 0usize;
        let mut running_deaths = 0i64;
        for &(val, st) in &scratch.pairs {
            running_count += 1;
            running_deaths += st as i64;
            if let Some(&last_val) = scratch.unique_vals.last()
                && last_val == val
            {
                *scratch.prefix_count.last_mut().unwrap() = running_count;
                *scratch.prefix_deaths.last_mut().unwrap() = running_deaths;
            } else {
                scratch.unique_vals.push(val);
                scratch.prefix_count.push(running_count);
                scratch.prefix_deaths.push(running_deaths);
            }
        }

        let n_unique = scratch.unique_vals.len();
        if n_unique < 2 {
            continue;
        }
        let d_total = running_deaths;

        let eval_candidate =
            |idx: usize, best_score: &mut f64, best_split: &mut Option<(usize, f64)>| {
                let v_lo = scratch.unique_vals[idx];
                let v_hi = scratch.unique_vals[idx + 1];
                let split_value = (v_lo + v_hi) / 2.0;

                let (n_left, d_left) = if v_lo <= split_value && split_value < v_hi {
                    (scratch.prefix_count[idx], scratch.prefix_deaths[idx])
                } else {
                    let k = scratch.unique_vals.partition_point(|&v| v <= split_value);
                    if k == 0 {
                        (0, 0)
                    } else {
                        (scratch.prefix_count[k - 1], scratch.prefix_deaths[k - 1])
                    }
                };

                let n_right = n_total - n_left;
                if n_left < min_node_size || n_right < min_node_size {
                    return;
                }

                let d_right = d_total - d_left;
                let score = log_rank_split_score_counts(n_left, d_left, n_right, d_right);

                if score > *best_score {
                    *best_score = score;
                    *best_split = Some((var, split_value));
                }
            };

        if n_unique <= n_random_splits {
            for idx in 0..n_unique - 1 {
                eval_candidate(idx, &mut best_score, &mut best_split);
            }
        } else {
            for _ in 0..n_random_splits {
                let idx = rng.usize(0..n_unique - 1);
                eval_candidate(idx, &mut best_score, &mut best_split);
            }
        }
    }

    best_split
}

fn build_tree(
    data: &SurvivalForestData<'_>,
    indices: &mut [usize],
    all_time_keys: &[i64],
    config: &SurvivalForestConfig,
    depth: usize,
    rng: &mut crate::internal::rng::Rng,
    scratch: &mut TreeScratch,
) -> TreeNode {
    if indices.len() / 2 < config.min_node_size {
        return TreeNode::new_leaf_from_indices(
            data,
            indices,
            all_time_keys,
            &mut scratch.leaf_events,
        );
    }

    if let Some(max_d) = config.max_depth
        && depth >= max_d
    {
        return TreeNode::new_leaf_from_indices(
            data,
            indices,
            all_time_keys,
            &mut scratch.leaf_events,
        );
    }

    let mtry = config
        .mtry
        .unwrap_or((data.n_vars as f64).sqrt().ceil() as usize)
        .max(1);

    let best_split = find_best_split(
        data,
        indices,
        mtry,
        config.min_node_size,
        config.n_random_splits,
        rng,
        &config.split_rule,
        scratch,
    );

    match best_split {
        Some((split_var, split_value)) => {
            let split_pos =
                partition_indices_in_place(indices, data.x, data.n_vars, split_var, split_value);
            let (left_idx, right_idx) = indices.split_at_mut(split_pos);
            let left_child = build_tree(
                data,
                left_idx,
                all_time_keys,
                config,
                depth + 1,
                rng,
                scratch,
            );
            let right_child = build_tree(
                data,
                right_idx,
                all_time_keys,
                config,
                depth + 1,
                rng,
                scratch,
            );

            TreeNode {
                split_var: Some(split_var),
                split_value: Some(split_value),
                left: Some(Box::new(left_child)),
                right: Some(Box::new(right_child)),
                chf: Vec::new(),
                leaf_risk: 0.0,
            }
        }
        None => {
            TreeNode::new_leaf_from_indices(data, indices, all_time_keys, &mut scratch.leaf_events)
        }
    }
}

#[inline]
fn predict_tree_leaf<'a>(mut node: &'a TreeNode, x_row: &[f64]) -> &'a TreeNode {
    while let (Some(var), Some(val)) = (node.split_var, node.split_value) {
        if x_row[var] <= val {
            if let Some(ref left) = node.left {
                node = left;
                continue;
            }
        } else if let Some(ref right) = node.right {
            node = right;
            continue;
        }
        break;
    }
    node
}

#[inline]
fn predict_tree<'a>(node: &'a TreeNode, x_row: &[f64]) -> &'a [f64] {
    &predict_tree_leaf(node, x_row).chf
}

#[inline]
fn predict_tree_risk(node: &TreeNode, x_row: &[f64]) -> f64 {
    predict_tree_leaf(node, x_row).leaf_risk
}

#[inline]
fn predict_tree_risk_permuted(
    mut node: &TreeNode,
    x: &[f64],
    row_offset: usize,
    perm_row_offset: usize,
    perm_var: usize,
) -> f64 {
    while let (Some(var), Some(val)) = (node.split_var, node.split_value) {
        let feat_val = if var == perm_var {
            x[perm_row_offset + var]
        } else {
            x[row_offset + var]
        };
        if feat_val <= val {
            if let Some(ref left) = node.left {
                node = left;
                continue;
            }
        } else if let Some(ref right) = node.right {
            node = right;
            continue;
        }
        break;
    }
    node.leaf_risk
}

fn fit_survival_forest_inner(
    data: &SurvivalForestData<'_>,
    config: &SurvivalForestConfig,
) -> SurvivalForest {
    let mut unique_times: Vec<f64> = data.time.to_vec();
    unique_times.sort_by(f64::total_cmp);
    unique_times.dedup();
    let all_time_keys: Vec<i64> = unique_times.iter().map(|&t| (t * 1e6) as i64).collect();

    let sample_size = (data.n_obs as f64 * config.sample_fraction).ceil() as usize;

    let base_seed = config.seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED);

    let results: Vec<TreeWithOob> = (0..config.n_trees)
        .into_par_iter()
        .map_init(TreeScratch::default, |scratch, tree_idx| {
            let mut rng =
                crate::internal::rng::Rng::with_seed(base_seed.wrapping_add(tree_idx as u64));

            let mut bootstrap_indices: Vec<usize> = Vec::with_capacity(sample_size);
            let mut in_bag = vec![false; data.n_obs];

            for _ in 0..sample_size {
                let idx = rng.usize(0..data.n_obs);
                bootstrap_indices.push(idx);
                in_bag[idx] = true;
            }

            let oob: Vec<usize> = (0..data.n_obs).filter(|&i| !in_bag[i]).collect();

            let tree = build_tree(
                data,
                &mut bootstrap_indices,
                &all_time_keys,
                config,
                0,
                &mut rng,
                scratch,
            );

            (tree, oob)
        })
        .collect();

    let (trees, oob_indices): (Vec<TreeNode>, Vec<Vec<usize>>) = results.into_iter().unzip();

    let mut time_order_desc: Vec<usize> = (0..data.n_obs).collect();
    time_order_desc.sort_unstable_by(|&a, &b| data.time[b].total_cmp(&data.time[a]));

    let base_oob_error = compute_oob_error_with_order(&trees, &oob_indices, data, &time_order_desc);
    let oob_error = config.oob_error.then_some(base_oob_error);

    let variable_importance =
        compute_variable_importance(&trees, &oob_indices, data, &time_order_desc, base_oob_error);

    SurvivalForest {
        trees,
        unique_times,
        oob_error,
        variable_importance,
        n_vars: data.n_vars,
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SurvivalForest {
    trees: Vec<TreeNode>,
    unique_times: Vec<f64>,
    #[pyo3(get)]
    pub oob_error: Option<f64>,
    #[pyo3(get)]
    pub variable_importance: Vec<f64>,
    n_vars: usize,
}

impl SurvivalForest {
    fn fit_validated(
        py: Python<'_>,
        input: SurvivalForestInput,
        config: SurvivalForestConfig,
    ) -> Self {
        py.detach(move || {
            let data = SurvivalForestData::from(&input);
            fit_survival_forest_inner(&data, &config)
        })
    }

    #[inline]
    fn accumulate_tree_chf(&self, x_row: &[f64], dst: &mut [f64]) {
        dst.fill(0.0);
        for tree in &self.trees {
            for (slot, &val) in dst.iter_mut().zip(predict_tree(tree, x_row).iter()) {
                *slot += val;
            }
        }
    }
}

#[pymethods]
impl SurvivalForest {
    #[staticmethod]
    #[pyo3(signature = (input, config))]
    pub fn fit_typed(
        py: Python<'_>,
        input: &SurvivalForestInput,
        config: &SurvivalForestConfig,
    ) -> PyResult<Self> {
        input.validate()?;
        config.validate()?;
        Ok(Self::fit_validated(py, input.clone(), config.clone()))
    }

    #[staticmethod]
    #[pyo3(signature = (x, n_obs, n_vars, time, status, config))]
    pub fn fit(
        py: Python<'_>,
        x: Vec<f64>,
        n_obs: usize,
        n_vars: usize,
        time: Vec<f64>,
        status: Vec<i32>,
        config: &SurvivalForestConfig,
    ) -> PyResult<Self> {
        let input = SurvivalForestInput::new(x, n_obs, n_vars, time, status)?;
        config.validate()?;
        Ok(Self::fit_validated(py, input, config.clone()))
    }

    #[pyo3(signature = (x_new, n_new))]
    pub fn predict_cumulative_hazard(
        &self,
        x_new: Vec<f64>,
        n_new: usize,
    ) -> PyResult<Vec<Vec<f64>>> {
        validate_prediction_input(&x_new, n_new, self.n_vars)?;
        let n_times = self.unique_times.len();
        let inv_n_trees = 1.0 / self.trees.len() as f64;
        Ok(detach_gil(|| {
            (0..n_new)
                .into_par_iter()
                .map(|i| {
                    let mut avg_chf = vec![0.0; n_times];
                    self.accumulate_tree_chf(
                        &x_new[i * self.n_vars..(i + 1) * self.n_vars],
                        &mut avg_chf,
                    );
                    for val in &mut avg_chf {
                        *val *= inv_n_trees;
                    }
                    avg_chf
                })
                .collect()
        }))
    }

    #[pyo3(signature = (x_new, n_new))]
    pub fn predict_survival(&self, x_new: Vec<f64>, n_new: usize) -> PyResult<Vec<Vec<f64>>> {
        validate_prediction_input(&x_new, n_new, self.n_vars)?;
        let n_times = self.unique_times.len();
        let inv_n_trees = 1.0 / self.trees.len() as f64;
        Ok(detach_gil(|| {
            (0..n_new)
                .into_par_iter()
                .map(|i| {
                    let mut curve = vec![0.0; n_times];
                    self.accumulate_tree_chf(
                        &x_new[i * self.n_vars..(i + 1) * self.n_vars],
                        &mut curve,
                    );
                    for val in &mut curve {
                        *val = (-(*val * inv_n_trees)).exp();
                    }
                    curve
                })
                .collect()
        }))
    }

    #[pyo3(signature = (x_new, n_new))]
    pub fn predict_risk(&self, x_new: Vec<f64>, n_new: usize) -> PyResult<Vec<f64>> {
        validate_prediction_input(&x_new, n_new, self.n_vars)?;
        let inv_n_trees = 1.0 / self.trees.len() as f64;
        Ok(detach_gil(|| {
            (0..n_new)
                .into_par_iter()
                .map(|i| {
                    let x_row = &x_new[i * self.n_vars..(i + 1) * self.n_vars];
                    self.trees
                        .iter()
                        .map(|tree| predict_tree_risk(tree, x_row))
                        .sum::<f64>()
                        * inv_n_trees
                })
                .collect()
        }))
    }

    #[getter]
    pub fn get_unique_times(&self) -> Vec<f64> {
        self.unique_times.clone()
    }

    #[getter]
    pub fn get_n_trees(&self) -> usize {
        self.trees.len()
    }

    #[pyo3(signature = (x_new, n_new, percentile=0.5))]
    pub fn predict_survival_time(
        &self,
        x_new: Vec<f64>,
        n_new: usize,
        percentile: f64,
    ) -> PyResult<Vec<Option<f64>>> {
        if !(0.0..=1.0).contains(&percentile) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "percentile must be between 0 and 1",
            ));
        }
        validate_prediction_input(&x_new, n_new, self.n_vars)?;

        let n_times = self.unique_times.len();
        let inv_n_trees = 1.0 / self.trees.len() as f64;

        Ok(detach_gil(|| {
            (0..n_new)
                .into_par_iter()
                .map_init(
                    || vec![0.0f64; n_times],
                    |avg_chf, i| {
                        self.accumulate_tree_chf(
                            &x_new[i * self.n_vars..(i + 1) * self.n_vars],
                            avg_chf,
                        );
                        avg_chf
                            .iter()
                            .enumerate()
                            .find(|&(_, &h_sum)| (-(h_sum * inv_n_trees)).exp() <= percentile)
                            .map(|(t_idx, _)| self.unique_times[t_idx])
                    },
                )
                .collect()
        }))
    }

    #[pyo3(signature = (x_new, n_new))]
    pub fn predict_median_survival_time(
        &self,
        x_new: Vec<f64>,
        n_new: usize,
    ) -> PyResult<Vec<Option<f64>>> {
        self.predict_survival_time(x_new, n_new, 0.5)
    }
}

#[inline]
fn fenwick_add(bit: &mut [u32], mut idx: usize, delta: u32) {
    let n = bit.len();
    while idx < n {
        bit[idx] += delta;
        idx += idx & idx.wrapping_neg();
    }
}

#[inline]
fn fenwick_sum(bit: &[u32], mut idx: usize) -> u32 {
    let mut sum = 0u32;
    while idx > 0 {
        sum += bit[idx];
        idx &= idx - 1;
    }
    sum
}

fn concordance_error_fenwick(
    time: &[f64],
    status: &[i32],
    risk_scores: &[f64],
    oob_count: &[usize],
    time_order_desc: &[usize],
) -> f64 {
    let mut unique_risks: Vec<f64> = risk_scores
        .iter()
        .zip(oob_count.iter())
        .filter_map(|(&r, &c)| (c > 0).then_some(r))
        .collect();
    if unique_risks.len() < 2 {
        return 0.5;
    }
    unique_risks.sort_unstable_by(f64::total_cmp);
    unique_risks.dedup();

    let mut bit = vec![0u32; unique_risks.len() + 1];
    let mut total_later = 0u64;
    let mut concordant = 0.0f64;
    let mut comparable = 0.0f64;

    let n = time_order_desc.len();
    let mut pos = 0usize;
    while pos < n {
        let t = time[time_order_desc[pos]];
        let group_start = pos;
        while pos < n && time[time_order_desc[pos]] == t {
            pos += 1;
        }
        let group = &time_order_desc[group_start..pos];

        if total_later > 0 {
            for &i in group {
                if oob_count[i] > 0 && status[i] == 1 {
                    let risk_i = risk_scores[i];
                    comparable += total_later as f64;
                    let rank_lt = unique_risks.partition_point(|&r| r < risk_i);
                    let cnt_lt = fenwick_sum(&bit, rank_lt);
                    let rank_tie_end =
                        unique_risks.partition_point(|&r| r <= risk_i || (r - risk_i) < 1e-10);
                    let cnt_tie = fenwick_sum(&bit, rank_tie_end) - cnt_lt;
                    concordant += cnt_lt as f64 + 0.5 * cnt_tie as f64;
                }
            }
        }

        for &i in group {
            if oob_count[i] > 0 {
                let rank = unique_risks.partition_point(|&r| r < risk_scores[i]);
                fenwick_add(&mut bit, rank + 1, 1);
                total_later += 1;
            }
        }
    }

    if comparable > 0.0 {
        1.0 - concordant / comparable
    } else {
        0.5
    }
}

fn compute_oob_error_with_order(
    trees: &[TreeNode],
    oob_indices: &[Vec<usize>],
    data: &SurvivalForestData<'_>,
    time_order_desc: &[usize],
) -> f64 {
    let n_obs = data.n_obs;
    let n_vars = data.n_vars;

    let (mut oob_risk, oob_count) = trees
        .par_iter()
        .zip(oob_indices.par_iter())
        .fold(
            || (vec![0.0f64; n_obs], vec![0usize; n_obs]),
            |(mut risk_acc, mut count_acc), (tree, oob)| {
                for &i in oob {
                    let x_row = &data.x[i * n_vars..(i + 1) * n_vars];
                    risk_acc[i] += predict_tree_risk(tree, x_row);
                    count_acc[i] += 1;
                }
                (risk_acc, count_acc)
            },
        )
        .reduce(
            || (vec![0.0f64; n_obs], vec![0usize; n_obs]),
            |(mut risk_a, mut count_a), (risk_b, count_b)| {
                for i in 0..n_obs {
                    risk_a[i] += risk_b[i];
                    count_a[i] += count_b[i];
                }
                (risk_a, count_a)
            },
        );

    for i in 0..n_obs {
        if oob_count[i] > 0 {
            oob_risk[i] /= oob_count[i] as f64;
        }
    }

    concordance_error_fenwick(
        data.time,
        data.status,
        &oob_risk,
        &oob_count,
        time_order_desc,
    )
}

fn compute_variable_importance(
    trees: &[TreeNode],
    oob_indices: &[Vec<usize>],
    data: &SurvivalForestData<'_>,
    time_order_desc: &[usize],
    base_error: f64,
) -> Vec<f64> {
    let n_obs = data.n_obs;
    let n_vars = data.n_vars;

    let importance: Vec<f64> = (0..n_vars)
        .into_par_iter()
        .map_init(
            || {
                (
                    vec![0usize; n_obs],
                    vec![0.0f64; n_obs],
                    vec![0usize; n_obs],
                )
            },
            |(perm, oob_risk, oob_count), var| {
                for (i, slot) in perm.iter_mut().enumerate() {
                    *slot = i;
                }
                let mut rng = crate::internal::rng::Rng::with_seed(var as u64);
                for i in (1..n_obs).rev() {
                    let j = rng.usize(0..=i);
                    perm.swap(i, j);
                }

                oob_risk.fill(0.0);
                oob_count.fill(0);

                for (tree, oob) in trees.iter().zip(oob_indices.iter()) {
                    for &i in oob {
                        let pred = predict_tree_risk_permuted(
                            tree,
                            data.x,
                            i * n_vars,
                            perm[i] * n_vars,
                            var,
                        );
                        oob_risk[i] += pred;
                        oob_count[i] += 1;
                    }
                }

                for i in 0..n_obs {
                    if oob_count[i] > 0 {
                        oob_risk[i] /= oob_count[i] as f64;
                    }
                }

                let permuted_error = concordance_error_fenwick(
                    data.time,
                    data.status,
                    oob_risk,
                    oob_count,
                    time_order_desc,
                );

                permuted_error - base_error
            },
        )
        .collect();

    importance
}

#[pyfunction]
#[pyo3(signature = (x, n_obs, n_vars, time, status, config=None))]
pub fn survival_forest(
    py: Python<'_>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    time: Vec<f64>,
    status: Vec<i32>,
    config: Option<&SurvivalForestConfig>,
) -> PyResult<SurvivalForest> {
    let cfg = config.cloned().unwrap_or_default();

    SurvivalForest::fit(py, x, n_obs, n_vars, time, status, &cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nelson_aalen() {
        let times = vec![1.0, 2.0, 3.0, 4.0];
        let status = vec![1, 1, 0, 1];
        let all_times = vec![1.0, 2.0, 3.0, 4.0];

        let chf = compute_nelson_aalen(&times, &status, &all_times);
        assert_eq!(all_times.len(), chf.len());
        assert!(chf.iter().all(|&h| h >= 0.0));
    }

    #[test]
    fn test_survival_forest_basic() {
        let x = vec![1.0, 0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0, 1.5, 0.5];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let status = vec![1, 1, 0, 1, 0, 1];

        let config = SurvivalForestConfig {
            n_trees: 10,
            max_depth: Some(3),
            min_node_size: 2,
            mtry: None,
            sample_fraction: 0.8,
            split_rule: SplitRule::LogRank,
            n_random_splits: 5,
            seed: Some(42),
            oob_error: false,
        };

        let data = SurvivalForestData {
            x: &x,
            n_obs: 6,
            n_vars: 2,
            time: &time,
            status: &status,
        };
        let forest = fit_survival_forest_inner(&data, &config);
        assert_eq!(forest.get_n_trees(), 10);
    }

    #[test]
    fn test_concordance_error_fenwick_matches_naive_including_ties_and_large_risks() {
        let time: Vec<f64> = vec![1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 1.0, 7.0];
        let status = vec![1, 1, 0, 1, 1, 1, 0, 1, 1, 0];
        let risk = vec![
            1e10,
            1e10,
            5.0,
            5.0 + 5e-11,
            5.0 + 2e-10,
            5.0 - 5e-11,
            1.0,
            0.5,
            2.0,
            0.0,
        ];
        let oob_count = vec![3, 2, 1, 4, 0, 2, 1, 5, 3, 2];

        let mut time_order_desc: Vec<usize> = (0..time.len()).collect();
        time_order_desc.sort_unstable_by(|&a, &b| time[b].total_cmp(&time[a]));

        let fast = concordance_error_fenwick(&time, &status, &risk, &oob_count, &time_order_desc);

        let mut conc = 0.0;
        let mut comp = 0.0;
        for i in 0..time.len() {
            if oob_count[i] == 0 || status[i] != 1 {
                continue;
            }
            for j in 0..time.len() {
                if i == j || oob_count[j] == 0 {
                    continue;
                }
                if time[i] < time[j] {
                    comp += 1.0;
                    if risk[i] > risk[j] {
                        conc += 1.0;
                    } else if (risk[i] - risk[j]).abs() < 1e-10 {
                        conc += 0.5;
                    }
                }
            }
        }
        let naive = if comp > 0.0 { 1.0 - conc / comp } else { 0.5 };
        assert!((fast - naive).abs() < 1e-12, "fast={fast} vs naive={naive}");
    }
}
