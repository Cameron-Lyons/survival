#[derive(Module, Debug)]
struct DeepSurvNetwork {
    layers: Vec<Linear>,
    dropouts: Vec<Dropout>,
    output: Linear,
}

fn apply_activation(x: Tensor<2>, activation: Activation) -> Tensor<2> {
    match activation {
        Activation::ReLU => relu(x),
        Activation::SELU => selu_activation(x),
        Activation::Tanh => tanh(x),
    }
}

impl DeepSurvNetwork {
    fn new(device: &Device, n_features: usize, config: &DeepSurvConfig) -> Self {
        let mut layers = Vec::new();
        let mut dropouts = Vec::new();

        let mut input_size = n_features;
        for &hidden_size in &config.hidden_layers {
            layers.push(
                LinearConfig::new(input_size, hidden_size)
                    .with_bias(true)
                    .init(device),
            );
            dropouts.push(DropoutConfig::new(config.dropout_rate).init());
            input_size = hidden_size;
        }

        let output = LinearConfig::new(input_size, 1)
            .with_bias(false)
            .init(device);

        Self {
            layers,
            dropouts,
            output,
        }
    }

    fn forward(&self, x: Tensor<2>, activation: Activation) -> Tensor<2> {
        let mut current = x;

        for (layer, dropout) in self.layers.iter().zip(self.dropouts.iter()) {
            current = layer.forward(current);
            current = apply_activation(current, activation);
            current = dropout.forward(current);
        }

        self.output.forward(current)
    }

    fn forward_inference(&self, x: Tensor<2>, activation: Activation) -> Tensor<2> {
        let mut current = x;

        for layer in self.layers.iter() {
            current = layer.forward(current);
            current = apply_activation(current, activation);
        }

        self.output.forward(current)
    }
}

fn compute_cox_loss_and_gradient_cpu(
    risk_scores: &[f32],
    time: &[f64],
    status: &[i32],
    batch_indices: &[usize],
) -> (f64, Vec<f32>) {
    let n = batch_indices.len();
    if n == 0 {
        return (0.0, Vec::new());
    }

    let mut sorted_order: Vec<usize> = (0..n).collect();
    sorted_order.sort_by(|&a, &b| {
        let ta = time[batch_indices[b]];
        let tb = time[batch_indices[a]];
        ta.total_cmp(&tb)
    });

    let max_risk = risk_scores
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let max_risk_f64 = max_risk as f64;
    let mut exp_risks = Vec::with_capacity(n);
    for &r in risk_scores {
        exp_risks.push((r - max_risk).clamp(-700.0, 700.0).exp());
    }

    let mut cumsum_exp = vec![0.0f32; n];
    let mut running_sum = 0.0f32;
    let mut log_likelihood = 0.0f64;
    let mut n_events = 0usize;

    for (i, &sorted_idx) in sorted_order.iter().enumerate() {
        running_sum += exp_risks[sorted_idx];
        cumsum_exp[i] = running_sum;
        let idx = batch_indices[sorted_idx];
        if status[idx] == 1 {
            let log_risk_sum = (running_sum as f64).ln() + max_risk_f64;
            log_likelihood += risk_scores[sorted_idx] as f64 - log_risk_sum;
            n_events += 1;
        }
    }

    let mut gradients = vec![0.0f32; n];
    let mut cumsum_d_over_riskset = 0.0f32;

    for (sorted_pos, &sorted_idx) in sorted_order.iter().enumerate().rev() {
        let batch_idx = batch_indices[sorted_idx];
        let risk_set_sum = cumsum_exp[sorted_pos];

        if status[batch_idx] == 1 && risk_set_sum > 0.0 {
            cumsum_d_over_riskset += 1.0 / risk_set_sum;
        }

        if status[batch_idx] == 1 {
            gradients[sorted_idx] = exp_risks[sorted_idx] * cumsum_d_over_riskset - 1.0;
        } else {
            gradients[sorted_idx] = exp_risks[sorted_idx] * cumsum_d_over_riskset;
        }
    }

    let loss = if n_events > 0 {
        let inv_events = 1.0 / n_events as f32;
        for g in &mut gradients {
            *g *= inv_events;
        }
        -log_likelihood / n_events as f64
    } else {
        0.0
    };

    (loss, gradients)
}

#[cfg(test)]
fn compute_cox_gradient_cpu(
    risk_scores: &[f32],
    time: &[f64],
    status: &[i32],
    batch_indices: &[usize],
) -> Vec<f32> {
    compute_cox_loss_and_gradient_cpu(risk_scores, time, status, batch_indices).1
}

fn compute_cox_loss_presorted(
    risk_scores: &[f32],
    status: &[i32],
    indices: &[usize],
    sorted_order: &[usize],
) -> f64 {
    if indices.is_empty() {
        return 0.0;
    }

    let max_risk = risk_scores
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let max_risk_f64 = max_risk as f64;

    let mut log_likelihood = 0.0f64;
    let mut n_events = 0usize;
    let mut cumsum_exp = 0.0f32;

    for &sorted_idx in sorted_order {
        let idx = indices[sorted_idx];
        let exp_r = (risk_scores[sorted_idx] - max_risk)
            .clamp(-700.0, 700.0)
            .exp();
        cumsum_exp += exp_r;

        if status[idx] == 1 {
            let log_risk_sum = (cumsum_exp as f64).ln() + max_risk_f64;
            log_likelihood += risk_scores[sorted_idx] as f64 - log_risk_sum;
            n_events += 1;
        }
    }

    if n_events == 0 {
        0.0
    } else {
        -log_likelihood / n_events as f64
    }
}

#[cfg(test)]
fn compute_cox_loss_cpu(
    risk_scores: &[f32],
    time: &[f64],
    status: &[i32],
    indices: &[usize],
) -> f64 {
    let n = indices.len();
    if n == 0 {
        return 0.0;
    }
    let mut sorted_order: Vec<usize> = (0..n).collect();
    sorted_order.sort_by(|&a, &b| time[indices[b]].total_cmp(&time[indices[a]]));
    compute_cox_loss_presorted(risk_scores, status, indices, &sorted_order)
}

#[derive(Clone)]
struct StoredWeights {
    layer_weights: Vec<Vec<f32>>,
    layer_biases: Vec<Vec<f32>>,
    output_weights: Vec<f32>,
    layer_input_sizes: Vec<usize>,
    layer_output_sizes: Vec<usize>,
}

impl std::fmt::Debug for StoredWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoredWeights")
            .field("n_layers", &self.layer_weights.len())
            .finish()
    }
}

fn extract_weights_from_autodiff(
    model: &DeepSurvNetwork,
    hidden_layers: &[usize],
    n_features: usize,
) -> StoredWeights {
    let mut layer_weights = Vec::new();
    let mut layer_biases = Vec::new();
    let mut layer_input_sizes = Vec::new();
    let mut layer_output_sizes = Vec::new();

    let mut input_size = n_features;
    for (i, layer) in model.layers.iter().enumerate() {
        let output_size = hidden_layers[i];
        let (w, b) = linear_weight_and_bias_f32(layer);
        layer_weights.push(w);
        layer_biases.push(b);
        layer_input_sizes.push(input_size);
        layer_output_sizes.push(output_size);
        input_size = output_size;
    }

    let out_tensor: Tensor<2> = model.output.weight.val();
    let output_weights: Vec<f32> = tensor_to_vec_f32(out_tensor.without_autodiff());

    StoredWeights {
        layer_weights,
        layer_biases,
        output_weights,
        layer_input_sizes,
        layer_output_sizes,
    }
}

#[inline]
fn predict_single_sample_with_weights(
    x_row: &[f64],
    weights: &StoredWeights,
    activation: Activation,
    curr: &mut Vec<f64>,
    next: &mut Vec<f64>,
) -> f64 {
    const SELU_ALPHA: f64 = 1.6732632423543772;
    const SELU_SCALE: f64 = 1.0507009873554805;

    let n_layers = weights.layer_weights.len();
    if n_layers == 0 {
        return x_row
            .iter()
            .zip(weights.output_weights.iter())
            .map(|(&value, &weight)| value * weight as f64)
            .sum();
    }

    let mut input_slice = x_row;
    for layer_idx in 0..n_layers {
        let input_size = weights.layer_input_sizes[layer_idx];
        let output_size = weights.layer_output_sizes[layer_idx];
        let w = &weights.layer_weights[layer_idx];
        let b = &weights.layer_biases[layer_idx];

        next.clear();
        next.reserve(output_size);
        let in_s = &input_slice[..input_size];
        for h in 0..output_size {
            let mut sum = if !b.is_empty() { b[h] as f64 } else { 0.0 };
            let w_row = &w[h * input_size..(h + 1) * input_size];
            for (&xv, &wv) in in_s.iter().zip(w_row.iter()) {
                sum += xv * wv as f64;
            }

            let act = match activation {
                Activation::ReLU => sum.max(0.0),
                Activation::SELU => {
                    if sum > 0.0 {
                        SELU_SCALE * sum
                    } else {
                        SELU_SCALE * SELU_ALPHA * (sum.exp() - 1.0)
                    }
                }
                Activation::Tanh => sum.tanh(),
            };
            next.push(act);
        }
        std::mem::swap(curr, next);
        input_slice = curr.as_slice();
    }

    curr.iter()
        .zip(weights.output_weights.iter())
        .map(|(&value, &weight)| value * weight as f64)
        .sum()
}

fn predict_with_weights(
    x: &[f64],
    n: usize,
    p: usize,
    weights: &StoredWeights,
    activation: Activation,
) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let max_width = weights
        .layer_output_sizes
        .iter()
        .copied()
        .max()
        .unwrap_or(0)
        .max(p);

    if n >= 64 {
        (0..n)
            .into_par_iter()
            .map_init(
                || (Vec::with_capacity(max_width), Vec::with_capacity(max_width)),
                |(curr, next), i| {
                    let x_row = &x[i * p..(i + 1) * p];
                    predict_single_sample_with_weights(x_row, weights, activation, curr, next)
                },
            )
            .collect()
    } else {
        let mut curr = Vec::with_capacity(max_width);
        let mut next = Vec::with_capacity(max_width);
        let mut results = Vec::with_capacity(n);
        for i in 0..n {
            let x_row = &x[i * p..(i + 1) * p];
            results.push(predict_single_sample_with_weights(
                x_row, weights, activation, &mut curr, &mut next,
            ));
        }
        results
    }
}
