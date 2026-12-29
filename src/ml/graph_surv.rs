use pyo3::prelude::*;
#[cfg(feature = "python")]
use rayon::prelude::*;

use super::utils::detach_gil;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct GraphSurvConfig {
    #[pyo3(get, set)]
    pub hidden_dim: usize,
    #[pyo3(get, set)]
    pub num_layers: usize,
    #[pyo3(get, set)]
    pub num_heads: usize,
    #[pyo3(get, set)]
    pub num_time_bins: usize,
    #[pyo3(get, set)]
    pub dropout_rate: f64,
    #[pyo3(get, set)]
    pub aggregation: String,
    #[pyo3(get, set)]
    pub learning_rate: f64,
    #[pyo3(get, set)]
    pub batch_size: usize,
    #[pyo3(get, set)]
    pub n_epochs: usize,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl GraphSurvConfig {
    #[new]
    #[pyo3(signature = (
        hidden_dim=64,
        num_layers=3,
        num_heads=4,
        num_time_bins=20,
        dropout_rate=0.1,
        aggregation=None,
        learning_rate=0.001,
        batch_size=64,
        n_epochs=100,
        seed=None
    ))]
    pub fn new(
        hidden_dim: usize,
        num_layers: usize,
        num_heads: usize,
        num_time_bins: usize,
        dropout_rate: f64,
        aggregation: Option<String>,
        learning_rate: f64,
        batch_size: usize,
        n_epochs: usize,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        let aggregation = aggregation.unwrap_or_else(|| "mean".to_string());
        if !["mean", "max", "sum", "attention"].contains(&aggregation.as_str()) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "aggregation must be one of: mean, max, sum, attention",
            ));
        }
        Ok(Self {
            hidden_dim,
            num_layers,
            num_heads,
            num_time_bins,
            dropout_rate,
            aggregation,
            learning_rate,
            batch_size,
            n_epochs,
            seed,
        })
    }
}

#[cfg(any(test, feature = "python"))]
fn message_passing(
    node_features: &[Vec<f64>],
    adjacency: &[Vec<f64>],
    weights: &[Vec<f64>],
    biases: &[f64],
) -> Vec<Vec<f64>> {
    let n_nodes = node_features.len();
    if n_nodes == 0 {
        return Vec::new();
    }
    let in_dim = node_features[0].len();
    let hidden_dim = weights.len();

    let mut output = vec![vec![0.0; hidden_dim]; n_nodes];
    let mut aggregated = vec![0.0; in_dim];

    for i in 0..n_nodes {
        aggregated.fill(0.0);
        let mut neighbor_count = 0.0;
        let adj_i = &adjacency[i];

        for (j, &a_ij) in adj_i.iter().enumerate().take(n_nodes) {
            if a_ij > 0.0 {
                let nf_j = &node_features[j];
                for (dst, &f) in aggregated.iter_mut().zip(nf_j.iter()) {
                    *dst += a_ij * f;
                }
                neighbor_count += a_ij;
            }
        }

        if neighbor_count > 0.0 {
            let inv_nc = 1.0 / neighbor_count;
            for a in &mut aggregated {
                *a *= inv_nc;
            }
        }

        for (a, &self_f) in aggregated.iter_mut().zip(node_features[i].iter()) {
            *a += self_f;
        }

        for (h, (w, &b)) in output[i].iter_mut().zip(weights.iter().zip(biases.iter())) {
            let sum: f64 = aggregated
                .iter()
                .zip(w.iter())
                .map(|(&a, &wi)| a * wi)
                .sum();
            *h = (sum + b).max(0.0);
        }
    }

    output
}

#[cfg(any(test, feature = "python"))]
fn project_nodes_flat(node_features: &[Vec<f64>], weights: &[Vec<f64>]) -> (Vec<f64>, usize) {
    let n_nodes = node_features.len();
    let out_dim = weights.len();
    let mut projected = Vec::with_capacity(n_nodes * out_dim);
    for nf in node_features {
        for w in weights {
            let dot: f64 = nf.iter().zip(w.iter()).map(|(&f, &wi)| f * wi).sum();
            projected.push(dot);
        }
    }
    (projected, out_dim)
}

#[cfg(any(test, feature = "python"))]
fn graph_attention(
    node_features: &[Vec<f64>],
    adjacency: &[Vec<f64>],
    query_weights: &[Vec<f64>],
    key_weights: &[Vec<f64>],
    value_weights: &[Vec<f64>],
    num_heads: usize,
) -> Vec<Vec<f64>> {
    let n_nodes = node_features.len();
    if n_nodes == 0 {
        return Vec::new();
    }
    let d_model = node_features[0].len();
    let d_head = d_model / num_heads.max(1);
    let inv_sqrt_d_head = 1.0 / (d_head as f64).sqrt();

    // Precompute Q, K, V projections once in O(n * d^2) instead of O(n^2 * d^2).
    let (queries, q_dim) = project_nodes_flat(node_features, query_weights);
    let (keys, k_dim) = project_nodes_flat(node_features, key_weights);
    let (values, v_dim) = project_nodes_flat(node_features, value_weights);
    let qk_dim = q_dim.min(k_dim);
    let out_dim = d_model.min(v_dim);

    let mut output = vec![vec![0.0; d_model]; n_nodes];
    let mut attention_weights: Vec<(usize, f64)> = Vec::with_capacity(n_nodes);

    for i in 0..n_nodes {
        let q_i = &queries[i * q_dim..i * q_dim + qk_dim];
        let adj_i = &adjacency[i];

        attention_weights.clear();
        let mut max_score = f64::NEG_INFINITY;

        for (j, &a_ij) in adj_i.iter().enumerate().take(n_nodes) {
            if a_ij > 0.0 || i == j {
                let k_j = &keys[j * k_dim..j * k_dim + qk_dim];
                let score = q_i
                    .iter()
                    .zip(k_j.iter())
                    .map(|(&q, &k)| q * k)
                    .sum::<f64>()
                    * inv_sqrt_d_head;
                if score > max_score {
                    max_score = score;
                }
                attention_weights.push((j, score));
            }
        }

        if !attention_weights.is_empty() {
            let mut exp_sum = 0.0;
            for &mut (_, ref mut score) in &mut attention_weights {
                let e = (*score - max_score).exp();
                *score = e;
                exp_sum += e;
            }
            let inv_exp_sum = 1.0 / exp_sum;
            let out_i = &mut output[i][..out_dim];
            for &(j, exp_s) in &attention_weights {
                let att = exp_s * inv_exp_sum;
                let v_j = &values[j * v_dim..j * v_dim + out_dim];
                for (dst, &v) in out_i.iter_mut().zip(v_j.iter()) {
                    *dst += att * v;
                }
            }
        }
    }

    output
}

#[cfg(any(test, feature = "python"))]
fn global_pooling(node_features: &[Vec<f64>], method: &str) -> Vec<f64> {
    if node_features.is_empty() {
        return Vec::new();
    }

    let dim = node_features[0].len();
    let n_nodes = node_features.len();

    match method {
        "max" => (0..dim)
            .map(|d| {
                node_features
                    .iter()
                    .map(|n| n[d])
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .collect(),
        "sum" => (0..dim)
            .map(|d| node_features.iter().map(|n| n[d]).sum())
            .collect(),
        _ => (0..dim)
            .map(|d| node_features.iter().map(|n| n[d]).sum::<f64>() / n_nodes as f64)
            .collect(),
    }
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct GraphSurvModel {
    layer_weights: Vec<Vec<Vec<f64>>>,
    layer_biases: Vec<Vec<f64>>,
    query_weights: Vec<Vec<f64>>,
    key_weights: Vec<Vec<f64>>,
    value_weights: Vec<Vec<f64>>,
    output_weights: Vec<Vec<f64>>,
    output_biases: Vec<f64>,
    time_bins: Vec<f64>,
    config: GraphSurvConfig,
    _n_node_features: usize,
}

#[cfg(feature = "python")]
impl GraphSurvModel {
    fn forward_layers(&self, mut hidden: Vec<Vec<f64>>, adj: &[Vec<f64>]) -> Vec<Vec<f64>> {
        for layer in 0..self.config.num_layers {
            hidden = if self.config.aggregation == "attention" {
                graph_attention(
                    &hidden,
                    adj,
                    &self.query_weights,
                    &self.key_weights,
                    &self.value_weights,
                    self.config.num_heads,
                )
            } else {
                message_passing(
                    &hidden,
                    adj,
                    &self.layer_weights[layer],
                    &self.layer_biases[layer],
                )
            };
        }
        hidden
    }
}

#[pymethods]
impl GraphSurvModel {
    #[cfg(feature = "python")]
    fn predict_survival(
        &self,
        node_features: Vec<Vec<Vec<f64>>>,
        adjacency_matrices: Vec<Vec<Vec<f64>>>,
    ) -> PyResult<Vec<Vec<f64>>> {
        if node_features.is_empty() {
            return Ok(Vec::new());
        }

        let survival: Vec<Vec<f64>> = detach_gil(|| {
            node_features
                .par_iter()
                .zip(adjacency_matrices.par_iter())
                .map(|(nodes, adj)| {
                    let hidden = self.forward_layers(nodes.clone(), adj);
                    let graph_repr = global_pooling(&hidden, &self.config.aggregation);

                    let n_bins = self.output_weights.len();
                    let mut surv = Vec::with_capacity(n_bins);
                    let mut max_logit = f64::NEG_INFINITY;
                    for (w, &b) in self.output_weights.iter().zip(self.output_biases.iter()) {
                        let sum: f64 = graph_repr
                            .iter()
                            .zip(w.iter())
                            .map(|(&g, &wi)| g * wi)
                            .sum::<f64>()
                            + b;
                        if sum > max_logit {
                            max_logit = sum;
                        }
                        surv.push(sum);
                    }

                    let mut sum_exp = 0.0;
                    for v in &mut surv {
                        let e = (*v - max_logit).exp();
                        *v = e;
                        sum_exp += e;
                    }
                    let inv_sum_exp = 1.0 / sum_exp;
                    let mut cumsum = 0.0;
                    for v in surv.iter_mut().rev() {
                        cumsum += *v * inv_sum_exp;
                        *v = cumsum.min(1.0);
                    }
                    surv
                })
                .collect()
        });

        Ok(survival)
    }

    #[cfg(feature = "python")]
    fn get_node_embeddings(
        &self,
        node_features: Vec<Vec<f64>>,
        adjacency: Vec<Vec<f64>>,
    ) -> PyResult<Vec<Vec<f64>>> {
        Ok(detach_gil(|| {
            self.forward_layers(node_features, &adjacency)
        }))
    }

    #[cfg(feature = "python")]
    fn get_time_bins(&self) -> Vec<f64> {
        self.time_bins.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "GraphSurvModel(hidden={}, layers={}, aggregation={})",
            self.config.hidden_dim, self.config.num_layers, self.config.aggregation
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    node_features,
    adjacency_matrices,
    time,
    event,
    config=None
))]
pub fn fit_graph_surv(
    node_features: Vec<Vec<Vec<f64>>>,
    adjacency_matrices: Vec<Vec<Vec<f64>>>,
    time: Vec<f64>,
    event: Vec<i32>,
    config: Option<GraphSurvConfig>,
) -> PyResult<GraphSurvModel> {
    let config = match config {
        Some(config) => config,
        None => GraphSurvConfig::new(64, 3, 4, 20, 0.1, None, 0.001, 64, 100, None)?,
    };

    let n = node_features.len();
    if n == 0 || time.len() != n || event.len() != n || adjacency_matrices.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Input arrays must have the same non-zero length",
        ));
    }

    Ok(detach_gil(|| {
        let n_node_features = node_features[0]
            .first()
            .map(|n| n.len())
            .unwrap_or(config.hidden_dim);

        let mut rng = crate::internal::rng::Rng::new();
        if let Some(seed) = config.seed {
            rng.seed(seed);
        }

        let mut rand_vec = |len| -> Vec<f64> { (0..len).map(|_| rng.f64() * 0.1 - 0.05).collect() };
        let mut rand_mat =
            |rows, cols| -> Vec<Vec<f64>> { (0..rows).map(|_| rand_vec(cols)).collect() };

        let feat_dim = n_node_features.max(config.hidden_dim);
        let layer_weights: Vec<Vec<Vec<f64>>> = (0..config.num_layers)
            .map(|_| rand_mat(config.hidden_dim, feat_dim))
            .collect();
        let layer_biases = rand_mat(config.num_layers, config.hidden_dim);
        let query_weights = rand_mat(config.hidden_dim, config.hidden_dim);
        let key_weights = rand_mat(config.hidden_dim, config.hidden_dim);
        let value_weights = rand_mat(config.hidden_dim, config.hidden_dim);
        let output_weights = rand_mat(config.num_time_bins, config.hidden_dim);
        let output_biases = rand_vec(config.num_time_bins);

        let min_time = time.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_time = time.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let time_bins: Vec<f64> = (0..=config.num_time_bins)
            .map(|i| min_time + (max_time - min_time) * i as f64 / config.num_time_bins as f64)
            .collect();

        GraphSurvModel {
            layer_weights,
            layer_biases,
            query_weights,
            key_weights,
            value_weights,
            output_weights,
            output_biases,
            time_bins,
            config,
            _n_node_features: n_node_features,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_validation() {
        let result = GraphSurvConfig::new(
            64,
            3,
            4,
            20,
            0.1,
            Some("invalid".to_string()),
            0.001,
            64,
            100,
            None,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_global_pooling() {
        let features = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let mean = global_pooling(&features, "mean");
        assert!((mean[0] - 2.0).abs() < 1e-6);
        assert!((mean[1] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_message_passing() {
        let features = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let adj = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        let weights = vec![vec![0.1, 0.2], vec![0.3, 0.4]];
        let biases = vec![0.0, 0.0];
        let output = message_passing(&features, &adj, &weights, &biases);
        assert_eq!(output.len(), 2);
    }

    #[test]
    fn test_graph_attention_exact_two_nodes() {
        let nf = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let adj = vec![vec![1.0, 1.0], vec![0.0, 1.0]];
        let eye = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let out = graph_attention(&nf, &adj, &eye, &eye, &eye, 1);
        let s = (1.0 / 2.0_f64.sqrt()).exp();
        let w0 = s / (s + 1.0);
        assert!((out[0][0] - w0).abs() < 1e-12);
        assert!((out[0][1] - (1.0 - w0)).abs() < 1e-12);
        assert!((out[1][0]).abs() < 1e-12 && (out[1][1] - 1.0).abs() < 1e-12);
    }
}
