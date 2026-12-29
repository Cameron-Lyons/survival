use pyo3::prelude::*;
use rayon::prelude::*;

use super::config_validation::{
    ensure_positive_unit_interval, ensure_positive_usize, ensure_vec_capacity,
};
use super::input_validation::{
    validate_prediction_input, validate_training_shape, validate_training_values,
};
use super::utils::detach_gil;

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum GBSurvLoss {
    CoxPH,
    AFT,
    SquaredError,
    Huber,
}

#[cfg(feature = "python")]
#[pymethods]
impl GBSurvLoss {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "coxph" | "cox" | "cox_ph" => Ok(GBSurvLoss::CoxPH),
            "aft" => Ok(GBSurvLoss::AFT),
            "squared" | "squared_error" | "mse" => Ok(GBSurvLoss::SquaredError),
            "huber" => Ok(GBSurvLoss::Huber),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown loss function",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct GradientBoostSurvivalConfig {
    #[pyo3(get, set)]
    pub n_estimators: usize,
    #[pyo3(get, set)]
    pub learning_rate: f64,
    #[pyo3(get, set)]
    pub max_depth: usize,
    #[pyo3(get, set)]
    pub min_samples_split: usize,
    #[pyo3(get, set)]
    pub min_samples_leaf: usize,
    #[pyo3(get, set)]
    pub subsample: f64,
    #[pyo3(get, set)]
    pub max_features: Option<usize>,
    #[pyo3(get, set)]
    pub loss: GBSurvLoss,
    #[pyo3(get, set)]
    pub dropout_rate: f64,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl GradientBoostSurvivalConfig {
    #[new]
    #[pyo3(signature = (
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        min_samples_split=10,
        min_samples_leaf=5,
        subsample=1.0,
        max_features=None,
        loss=GBSurvLoss::CoxPH,
        dropout_rate=0.0,
        seed=None
    ))]
    pub fn new(
        n_estimators: usize,
        learning_rate: f64,
        max_depth: usize,
        min_samples_split: usize,
        min_samples_leaf: usize,
        subsample: f64,
        max_features: Option<usize>,
        loss: GBSurvLoss,
        dropout_rate: f64,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        let config = Self {
            n_estimators,
            learning_rate,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            subsample,
            max_features,
            loss,
            dropout_rate,
            seed,
        };
        config.validate()?;
        Ok(config)
    }
}

impl GradientBoostSurvivalConfig {
    fn validate(&self) -> PyResult<()> {
        ensure_positive_usize("n_estimators", self.n_estimators)?;
        ensure_vec_capacity::<RegressionTreeNode>("n_estimators", self.n_estimators)?;
        ensure_positive_unit_interval("learning_rate", self.learning_rate)?;
        ensure_positive_unit_interval("subsample", self.subsample)?;
        ensure_positive_usize("min_samples_leaf", self.min_samples_leaf)?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct RegressionTreeNode {
    split_var: Option<usize>,
    split_value: Option<f64>,
    left: Option<Box<RegressionTreeNode>>,
    right: Option<Box<RegressionTreeNode>>,
    prediction: f64,
    n_samples: usize,
}

impl RegressionTreeNode {
    fn new_leaf(prediction: f64, n_samples: usize) -> Self {
        RegressionTreeNode {
            split_var: None,
            split_value: None,
            left: None,
            right: None,
            prediction,
            n_samples,
        }
    }
}

fn compute_cox_gradient_hessian_into(
    status: &[i32],
    predictions: &[f64],
    time_order_desc: &[usize],
    indices: &[usize],
    is_full_sample: bool,
    mult: &mut [u32],
    gradient: &mut [f64],
    hessian: &mut [f64],
) {
    let n = indices.len();
    if n == 0 {
        return;
    }

    let mut risk_sum = 0.0;

    if is_full_sample {
        for &idx in time_order_desc {
            let exp_pred = predictions[idx].clamp(-700.0, 700.0).exp();
            risk_sum += exp_pred;
            let ratio = exp_pred / risk_sum.max(1e-10);
            gradient[idx] = if status[idx] == 1 {
                1.0 - ratio
            } else {
                -ratio
            };
            hessian[idx] = ratio * (1.0 - ratio);
        }
    } else {
        mult.fill(0);
        for &idx in indices {
            mult[idx] += 1;
        }
        for &idx in time_order_desc {
            let count = mult[idx];
            if count == 0 {
                continue;
            }
            let exp_pred = predictions[idx].clamp(-700.0, 700.0).exp();
            risk_sum += (count as f64) * exp_pred;
            let ratio = exp_pred / risk_sum.max(1e-10);
            gradient[idx] = if status[idx] == 1 {
                1.0 - ratio
            } else {
                -ratio
            };
            hessian[idx] = ratio * (1.0 - ratio);
        }
    }
}

struct PreparedGBFeatures {
    x_cols: Vec<Vec<f64>>,
    sorted_cols: Vec<Vec<(f64, usize)>>,
    n_obs: usize,
    n_vars: usize,
}

impl PreparedGBFeatures {
    fn new(x: &[f64], n_obs: usize, n_vars: usize) -> Self {
        let (x_cols, sorted_cols) = (0..n_vars)
            .into_par_iter()
            .map(|var| {
                let mut col = Vec::with_capacity(n_obs);
                let mut sorted = Vec::with_capacity(n_obs);
                for i in 0..n_obs {
                    let v = x[i * n_vars + var];
                    col.push(v);
                    sorted.push((v, i));
                }
                sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                (col, sorted)
            })
            .unzip();

        Self {
            x_cols,
            sorted_cols,
            n_obs,
            n_vars,
        }
    }
}

const GB_LEAF_REG_LAMBDA: f64 = 1.0;

#[inline]
fn eval_feature_presorted(
    sorted_col: &[(f64, usize)],
    node_mult: &[u32],
    gradient: &[f64],
    hessian: &[f64],
    n_node: usize,
    total_grad: f64,
    total_hess: f64,
    total_term: f64,
    min_samples_leaf: usize,
) -> Option<(f64, f64)> {
    let mut best_gain = f64::NEG_INFINITY;
    let mut best_split_val = 0.0;

    let mut left_count = 0usize;
    let mut left_grad = 0.0;
    let mut left_hess = 0.0;
    let mut prev_val = f64::NAN;
    let mut has_prev = false;
    let max_left = n_node - min_samples_leaf;

    for &(val, obs) in sorted_col {
        let m = node_mult[obs] as usize;
        if m == 0 {
            continue;
        }

        if has_prev && val > prev_val && left_count >= min_samples_leaf && left_count <= max_left {
            let right_hess = total_hess - left_hess;
            if left_hess >= 1e-10 && right_hess >= 1e-10 {
                let split_value = (prev_val + val) * 0.5;
                if prev_val <= split_value && split_value < val {
                    let right_grad = total_grad - left_grad;
                    let gain = 0.5
                        * (left_grad * left_grad / (left_hess + GB_LEAF_REG_LAMBDA)
                            + right_grad * right_grad / (right_hess + GB_LEAF_REG_LAMBDA)
                            - total_term);
                    if gain > best_gain {
                        best_gain = gain;
                        best_split_val = split_value;
                    }
                }
            }
        }

        let mf = m as f64;
        left_count += m;
        left_grad += mf * gradient[obs];
        left_hess += mf * hessian[obs];
        prev_val = val;
        has_prev = true;

        if left_count == n_node {
            break;
        }
    }

    if best_gain > f64::NEG_INFINITY {
        Some((best_gain, best_split_val))
    } else {
        None
    }
}

#[inline]
fn eval_feature_local_sort(
    col: &[f64],
    indices: &[usize],
    gradient: &[f64],
    hessian: &[f64],
    total_grad: f64,
    total_hess: f64,
    total_term: f64,
    min_samples_leaf: usize,
) -> Option<(f64, f64)> {
    let n_node = indices.len();
    let mut pairs: Vec<(f64, usize)> = Vec::with_capacity(n_node);
    for &i in indices {
        pairs.push((col[i], i));
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut best_gain = f64::NEG_INFINITY;
    let mut best_split_val = 0.0;
    let mut left_grad = 0.0;
    let mut left_hess = 0.0;
    let limit = n_node - min_samples_leaf;

    for i in 0..limit {
        let (val, idx) = pairs[i];
        left_grad += gradient[idx];
        left_hess += hessian[idx];

        if i + 1 < min_samples_leaf {
            continue;
        }

        let next_val = pairs[i + 1].0;
        if val >= next_val {
            continue;
        }

        let right_hess = total_hess - left_hess;
        if left_hess < 1e-10 || right_hess < 1e-10 {
            continue;
        }

        let split_value = (val + next_val) * 0.5;
        if !(val <= split_value && split_value < next_val) {
            continue;
        }

        let right_grad = total_grad - left_grad;
        let gain = 0.5
            * (left_grad * left_grad / (left_hess + GB_LEAF_REG_LAMBDA)
                + right_grad * right_grad / (right_hess + GB_LEAF_REG_LAMBDA)
                - total_term);
        if gain > best_gain {
            best_gain = gain;
            best_split_val = split_value;
        }
    }

    if best_gain > f64::NEG_INFINITY {
        Some((best_gain, best_split_val))
    } else {
        None
    }
}

#[inline]
fn select_best_candidate_var(
    candidate_vars: &[usize],
    use_par: bool,
    eval: impl Fn(usize) -> Option<(f64, f64)> + Sync + Send,
) -> Option<(usize, f64)> {
    let best = if use_par {
        candidate_vars
            .par_iter()
            .enumerate()
            .filter_map(|(pos, &var)| {
                eval(var).map(|(gain, split_val)| (gain, pos, var, split_val))
            })
            .reduce_with(|a, b| {
                if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) {
                    b
                } else {
                    a
                }
            })
    } else {
        let mut acc: Option<(f64, usize, usize, f64)> = None;
        for (pos, &var) in candidate_vars.iter().enumerate() {
            if let Some((gain, split_val)) = eval(var)
                && acc.is_none_or(|cur| gain > cur.0)
            {
                acc = Some((gain, pos, var, split_val));
            }
        }
        acc
    };
    best.map(|(_, _, var, split_val)| (var, split_val))
}

fn find_best_split_regression(
    features: &PreparedGBFeatures,
    gradient: &[f64],
    hessian: &[f64],
    indices: &[usize],
    total_grad: f64,
    total_hess: f64,
    max_features: usize,
    min_samples_leaf: usize,
    rng: &mut crate::internal::rng::Rng,
    node_mult: &mut [u32],
) -> Option<(usize, f64)> {
    let n_node = indices.len();
    if n_node / 2 < min_samples_leaf || features.n_vars == 0 {
        return None;
    }

    let mut candidate_vars: Vec<usize> = (0..features.n_vars).collect();
    for i in (1..candidate_vars.len()).rev() {
        let j = rng.usize(0..=i);
        candidate_vars.swap(i, j);
    }
    candidate_vars.truncate(max_features);

    let total_term = total_grad * total_grad / (total_hess + GB_LEAF_REG_LAMBDA);
    let use_presorted = n_node * 8 >= features.n_obs;
    let use_par = candidate_vars.len() > 1 && n_node >= 128;

    if use_presorted {
        node_mult.fill(0);
        for &idx in indices {
            node_mult[idx] += 1;
        }
        let mult_ref: &[u32] = node_mult;
        select_best_candidate_var(&candidate_vars, use_par, |var| {
            eval_feature_presorted(
                &features.sorted_cols[var],
                mult_ref,
                gradient,
                hessian,
                n_node,
                total_grad,
                total_hess,
                total_term,
                min_samples_leaf,
            )
        })
    } else {
        select_best_candidate_var(&candidate_vars, use_par, |var| {
            eval_feature_local_sort(
                &features.x_cols[var],
                indices,
                gradient,
                hessian,
                total_grad,
                total_hess,
                total_term,
                min_samples_leaf,
            )
        })
    }
}

#[inline]
fn partition_gb_in_place(indices: &mut [usize], col: &[f64], split_val: f64) -> usize {
    let mut write = 0usize;
    for read in 0..indices.len() {
        let obs = indices[read];
        if col[obs] <= split_val {
            indices.swap(write, read);
            write += 1;
        }
    }
    write
}

fn build_regression_tree(
    features: &PreparedGBFeatures,
    gradient: &[f64],
    hessian: &[f64],
    indices: &mut [usize],
    config: &GradientBoostSurvivalConfig,
    depth: usize,
    rng: &mut crate::internal::rng::Rng,
    node_mult: &mut [u32],
) -> RegressionTreeNode {
    let mut sum_grad = 0.0;
    let mut sum_hess = 0.0;
    for &i in indices.iter() {
        sum_grad += gradient[i];
        sum_hess += hessian[i];
    }
    let leaf_value = if sum_hess.abs() > 1e-10 {
        -sum_grad / (sum_hess + GB_LEAF_REG_LAMBDA)
    } else {
        0.0
    };

    if depth >= config.max_depth || indices.len() < config.min_samples_split {
        return RegressionTreeNode::new_leaf(leaf_value, indices.len());
    }

    let max_features = config.max_features.unwrap_or(features.n_vars);

    let best_split = find_best_split_regression(
        features,
        gradient,
        hessian,
        indices,
        sum_grad,
        sum_hess,
        max_features,
        config.min_samples_leaf,
        rng,
        node_mult,
    );

    match best_split {
        Some((split_var, split_value)) => {
            let split_pos =
                partition_gb_in_place(indices, &features.x_cols[split_var], split_value);
            if split_pos < config.min_samples_leaf
                || indices.len() - split_pos < config.min_samples_leaf
            {
                return RegressionTreeNode::new_leaf(leaf_value, indices.len());
            }
            let (left_idx, right_idx) = indices.split_at_mut(split_pos);
            let left_child = build_regression_tree(
                features,
                gradient,
                hessian,
                left_idx,
                config,
                depth + 1,
                rng,
                node_mult,
            );
            let right_child = build_regression_tree(
                features,
                gradient,
                hessian,
                right_idx,
                config,
                depth + 1,
                rng,
                node_mult,
            );

            RegressionTreeNode {
                split_var: Some(split_var),
                split_value: Some(split_value),
                left: Some(Box::new(left_child)),
                right: Some(Box::new(right_child)),
                prediction: leaf_value,
                n_samples: indices.len(),
            }
        }
        None => RegressionTreeNode::new_leaf(leaf_value, indices.len()),
    }
}

fn fit_gradient_boost_inner(
    x: &[f64],
    n_obs: usize,
    n_vars: usize,
    time: &[f64],
    status: &[i32],
    config: &GradientBoostSurvivalConfig,
) -> GradientBoostSurvival {
    let mut time_order_asc: Vec<usize> = (0..n_obs).collect();
    time_order_asc.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

    let mut unique_times: Vec<f64> = Vec::with_capacity(n_obs);
    for &i in &time_order_asc {
        let t = time[i];
        if unique_times.last().copied() != Some(t) {
            unique_times.push(t);
        }
    }

    let mut time_order_desc: Vec<usize> = (0..n_obs).collect();
    time_order_desc.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let features = PreparedGBFeatures::new(x, n_obs, n_vars);

    let mut predictions = vec![0.0; n_obs];
    let mut trees = Vec::with_capacity(config.n_estimators);
    let mut train_loss = Vec::with_capacity(config.n_estimators);
    let mut feature_importance = vec![0.0; n_vars];

    let mut gradient = vec![0.0; n_obs];
    let mut hessian = vec![0.0; n_obs];
    let mut mult = vec![0u32; n_obs];
    let mut node_mult = vec![0u32; n_obs];

    let base_seed = config.seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED);
    let sample_size = (n_obs as f64 * config.subsample).ceil() as usize;
    let is_full_sample = config.subsample >= 1.0;
    let mut indices = vec![0usize; if is_full_sample { n_obs } else { sample_size }];

    for iter in 0..config.n_estimators {
        let mut rng = crate::internal::rng::Rng::with_seed(base_seed.wrapping_add(iter as u64));

        if is_full_sample {
            for (i, slot) in indices.iter_mut().enumerate() {
                *slot = i;
            }
        } else {
            for slot in &mut indices {
                *slot = rng.usize(0..n_obs);
            }
        }

        compute_cox_gradient_hessian_into(
            status,
            &predictions,
            &time_order_desc,
            &indices,
            is_full_sample,
            &mut mult,
            &mut gradient,
            &mut hessian,
        );

        let tree = build_regression_tree(
            &features,
            &gradient,
            &hessian,
            &mut indices,
            config,
            0,
            &mut rng,
            &mut node_mult,
        );

        update_feature_importance(&tree, &mut feature_importance);

        let lr = config.learning_rate;
        let update_pred = |(i, pred): (usize, &mut f64)| {
            *pred += lr * predict_regression_tree(&tree, &x[i * n_vars..(i + 1) * n_vars]);
        };
        if n_obs >= 256 {
            predictions.par_iter_mut().enumerate().for_each(update_pred);
        } else {
            predictions.iter_mut().enumerate().for_each(update_pred);
        }

        let loss = compute_cox_loss_sorted(status, &predictions, &time_order_desc);
        train_loss.push(loss);

        trees.push(tree);
    }

    let total_importance: f64 = feature_importance.iter().sum();
    if total_importance > 0.0 {
        for imp in &mut feature_importance {
            *imp /= total_importance;
        }
    }

    let baseline_hazard =
        compute_baseline_hazard_sorted(time, status, &predictions, &unique_times, &time_order_asc);

    GradientBoostSurvival {
        trees,
        learning_rate: config.learning_rate,
        baseline_hazard,
        unique_times,
        feature_importance,
        train_loss,
        n_vars,
    }
}

#[inline]
fn predict_regression_tree(mut node: &RegressionTreeNode, x_row: &[f64]) -> f64 {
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
    node.prediction
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct GradientBoostSurvival {
    trees: Vec<RegressionTreeNode>,
    #[pyo3(get)]
    pub learning_rate: f64,
    #[pyo3(get)]
    pub baseline_hazard: Vec<f64>,
    #[pyo3(get)]
    pub unique_times: Vec<f64>,
    #[pyo3(get)]
    pub feature_importance: Vec<f64>,
    #[pyo3(get)]
    pub train_loss: Vec<f64>,
    n_vars: usize,
}

impl GradientBoostSurvival {
    #[inline]
    fn predict_row_risk(&self, x_new: &[f64], i: usize) -> f64 {
        let x_row = &x_new[i * self.n_vars..(i + 1) * self.n_vars];
        let mut risk = 0.0;
        for tree in &self.trees {
            risk += self.learning_rate * predict_regression_tree(tree, x_row);
        }
        risk
    }
}

#[pymethods]
impl GradientBoostSurvival {
    #[staticmethod]
    #[pyo3(signature = (x, n_obs, n_vars, time, status, config))]
    pub fn fit(
        py: Python<'_>,
        x: Vec<f64>,
        n_obs: usize,
        n_vars: usize,
        time: Vec<f64>,
        status: Vec<i32>,
        config: &GradientBoostSurvivalConfig,
    ) -> PyResult<Self> {
        validate_training_shape(x.len(), n_obs, n_vars, time.len(), status.len())?;
        config.validate()?;

        validate_training_values(&x, &time, &status)?;
        let config = config.clone();
        Ok(py.detach(move || fit_gradient_boost_inner(&x, n_obs, n_vars, &time, &status, &config)))
    }

    #[pyo3(signature = (x_new, n_new))]
    pub fn predict_risk(&self, x_new: Vec<f64>, n_new: usize) -> PyResult<Vec<f64>> {
        validate_prediction_input(&x_new, n_new, self.n_vars)?;
        Ok(detach_gil(|| {
            (0..n_new)
                .into_par_iter()
                .map(|i| self.predict_row_risk(&x_new, i))
                .collect()
        }))
    }

    #[pyo3(signature = (x_new, n_new))]
    pub fn predict_survival(&self, x_new: Vec<f64>, n_new: usize) -> PyResult<Vec<Vec<f64>>> {
        validate_prediction_input(&x_new, n_new, self.n_vars)?;
        Ok(detach_gil(|| {
            (0..n_new)
                .into_par_iter()
                .map(|i| {
                    let neg_exp_risk = -self.predict_row_risk(&x_new, i).clamp(-700.0, 700.0).exp();
                    self.baseline_hazard
                        .iter()
                        .map(|&h| (h * neg_exp_risk).exp())
                        .collect()
                })
                .collect()
        }))
    }

    #[pyo3(signature = (x_new, n_new))]
    pub fn predict_cumulative_hazard(
        &self,
        x_new: Vec<f64>,
        n_new: usize,
    ) -> PyResult<Vec<Vec<f64>>> {
        validate_prediction_input(&x_new, n_new, self.n_vars)?;
        Ok(detach_gil(|| {
            (0..n_new)
                .into_par_iter()
                .map(|i| {
                    let exp_risk = self.predict_row_risk(&x_new, i).clamp(-700.0, 700.0).exp();
                    self.baseline_hazard.iter().map(|&h| h * exp_risk).collect()
                })
                .collect()
        }))
    }

    #[getter]
    pub fn get_n_estimators(&self) -> usize {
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

        let n_times = self.baseline_hazard.len().min(self.unique_times.len());
        Ok(detach_gil(|| {
            (0..n_new)
                .into_par_iter()
                .map(|i| {
                    let neg_exp_risk = -self.predict_row_risk(&x_new, i).clamp(-700.0, 700.0).exp();
                    (0..n_times)
                        .find(|&t_idx| {
                            (self.baseline_hazard[t_idx] * neg_exp_risk).exp() <= percentile
                        })
                        .map(|t_idx| self.unique_times[t_idx])
                })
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

fn update_feature_importance(node: &RegressionTreeNode, importance: &mut [f64]) {
    if let Some(var) = node.split_var
        && var < importance.len()
    {
        importance[var] += node.n_samples as f64;
    }

    if let Some(ref left) = node.left {
        update_feature_importance(left, importance);
    }
    if let Some(ref right) = node.right {
        update_feature_importance(right, importance);
    }
}

fn compute_cox_loss_sorted(status: &[i32], predictions: &[f64], time_order_desc: &[usize]) -> f64 {
    let mut loglik = 0.0;
    let mut risk_sum = 0.0;

    for &i in time_order_desc {
        let pred = predictions[i];
        let exp_pred = pred.clamp(-700.0, 700.0).exp();
        risk_sum += exp_pred;

        if status[i] == 1 {
            loglik += pred - risk_sum.ln();
        }
    }

    -loglik
}

fn compute_baseline_hazard_sorted(
    time: &[f64],
    status: &[i32],
    predictions: &[f64],
    unique_times: &[f64],
    time_order_asc: &[usize],
) -> Vec<f64> {
    let n = time.len();

    let exp_preds: Vec<f64> = predictions
        .iter()
        .map(|&p| p.clamp(-700.0, 700.0).exp())
        .collect();

    let mut risk_sum = exp_preds.iter().sum::<f64>();
    let mut baseline_hazard = Vec::with_capacity(unique_times.len());
    let mut cum_haz = 0.0;

    let mut time_idx = 0;

    for &ut in unique_times {
        while time_idx < n && time[time_order_asc[time_idx]] <= ut {
            let idx = time_order_asc[time_idx];
            if status[idx] == 1 && risk_sum > 0.0 {
                cum_haz += 1.0 / risk_sum;
            }
            risk_sum -= exp_preds[idx];
            time_idx += 1;
        }
        baseline_hazard.push(cum_haz);
    }

    baseline_hazard
}

#[pyfunction]
#[pyo3(signature = (x, n_obs, n_vars, time, status, config=None))]
pub fn gradient_boost_survival(
    py: Python<'_>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    time: Vec<f64>,
    status: Vec<i32>,
    config: Option<&GradientBoostSurvivalConfig>,
) -> PyResult<GradientBoostSurvival> {
    let cfg = match config.cloned() {
        Some(cfg) => cfg,
        None => GradientBoostSurvivalConfig::new(
            100,
            0.1,
            3,
            10,
            5,
            1.0,
            None,
            GBSurvLoss::CoxPH,
            0.0,
            None,
        )?,
    };

    GradientBoostSurvival::fit(py, x, n_obs, n_vars, time, status, &cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gradient_boost_basic() {
        let x = vec![1.0, 0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0, 1.5, 0.5];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let status = vec![1, 1, 0, 1, 0, 1];

        let config = GradientBoostSurvivalConfig {
            n_estimators: 5,
            learning_rate: 0.1,
            max_depth: 2,
            min_samples_split: 2,
            min_samples_leaf: 1,
            subsample: 1.0,
            max_features: None,
            loss: GBSurvLoss::CoxPH,
            dropout_rate: 0.0,
            seed: Some(42),
        };

        let model = fit_gradient_boost_inner(&x, 6, 2, &time, &status, &config);
        assert_eq!(model.get_n_estimators(), 5);
    }
}
