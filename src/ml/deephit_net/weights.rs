#[derive(Clone)]
struct StoredWeights {
    shared_weights: Vec<Vec<f32>>,
    shared_biases: Vec<Vec<f32>>,
    shared_dims: Vec<(usize, usize)>,
    cause_specific_weights: Vec<Vec<Vec<f32>>>,
    cause_specific_biases: Vec<Vec<Vec<f32>>>,
    cause_specific_dims: Vec<Vec<(usize, usize)>>,
    output_weights: Vec<Vec<f32>>,
    output_biases: Vec<Vec<f32>>,
    output_dims: Vec<(usize, usize)>,
    num_risks: usize,
    num_durations: usize,
    n_features: usize,
}

impl std::fmt::Debug for StoredWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoredWeights")
            .field("num_risks", &self.num_risks)
            .field("num_durations", &self.num_durations)
            .finish()
    }
}

type LayerStackWeights = (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<(usize, usize)>);

fn extract_layer_stack(layers: &[Linear], sizes: &[usize], initial_in: usize) -> LayerStackWeights {
    let mut weights = Vec::with_capacity(layers.len());
    let mut biases = Vec::with_capacity(layers.len());
    let mut dims = Vec::with_capacity(layers.len());
    let mut in_size = initial_in;
    for (i, layer) in layers.iter().enumerate() {
        let out_size = sizes[i];
        let (w, b) = linear_weight_and_bias_f32(layer);
        weights.push(w);
        biases.push(b);
        dims.push((in_size, out_size));
        in_size = out_size;
    }
    (weights, biases, dims)
}

fn extract_weights(
    model: &DeepHitNetwork,
    config: &DeepHitConfig,
    n_features: usize,
) -> StoredWeights {
    let (shared_weights, shared_biases, shared_dims) =
        extract_layer_stack(&model.shared.layers, &config.shared_layers, n_features);

    let shared_output_size = config.shared_layers.last().copied().unwrap_or(n_features);
    let final_in_size = config
        .cause_specific_layers
        .last()
        .copied()
        .unwrap_or(shared_output_size);

    let mut cause_specific_weights = Vec::with_capacity(model.cause_specific.len());
    let mut cause_specific_biases = Vec::with_capacity(model.cause_specific.len());
    let mut cause_specific_dims = Vec::with_capacity(model.cause_specific.len());
    let mut output_weights = Vec::with_capacity(model.cause_specific.len());
    let mut output_biases = Vec::with_capacity(model.cause_specific.len());
    let mut output_dims = Vec::with_capacity(model.cause_specific.len());

    for cs_net in &model.cause_specific {
        let (cs_w, cs_b, cs_d) = extract_layer_stack(
            &cs_net.layers,
            &config.cause_specific_layers,
            shared_output_size,
        );
        cause_specific_weights.push(cs_w);
        cause_specific_biases.push(cs_b);
        cause_specific_dims.push(cs_d);

        let (out_w, out_b) = linear_weight_and_bias_f32(&cs_net.output);
        output_weights.push(out_w);
        output_biases.push(out_b);
        output_dims.push((final_in_size, config.num_durations));
    }

    StoredWeights {
        shared_weights,
        shared_biases,
        shared_dims,
        cause_specific_weights,
        cause_specific_biases,
        cause_specific_dims,
        output_weights,
        output_biases,
        output_dims,
        num_risks: config.num_risks,
        num_durations: config.num_durations,
        n_features,
    }
}

struct DeepHitScratch {
    shared: Vec<f64>,
    curr: Vec<f64>,
    next: Vec<f64>,
}

impl DeepHitScratch {
    fn new(cap: usize) -> Self {
        Self {
            shared: Vec::with_capacity(cap),
            curr: Vec::with_capacity(cap),
            next: Vec::with_capacity(cap),
        }
    }
}

#[inline]
fn forward_relu_stack<'a>(
    input: &'a [f64],
    weights: &[Vec<f32>],
    biases: &[Vec<f32>],
    dims: &[(usize, usize)],
    dst: &'a mut Vec<f64>,
    next: &mut Vec<f64>,
) -> &'a [f64] {
    if weights.is_empty() {
        return input;
    }
    let mut in_slice = input;
    for i in 0..weights.len() {
        let (in_dim, out_dim) = dims[i];
        linear_forward_into(in_slice, &weights[i], &biases[i], in_dim, out_dim, next);
        relu_vec(next);
        std::mem::swap(dst, next);
        in_slice = dst.as_slice();
    }
    dst.as_slice()
}

#[inline]
fn predict_deephit_row(
    x_row: &[f64],
    weights: &StoredWeights,
    scratch: &mut DeepHitScratch,
    out_row: &mut [f64],
) {
    let shared_slice = forward_relu_stack(
        x_row,
        &weights.shared_weights,
        &weights.shared_biases,
        &weights.shared_dims,
        &mut scratch.shared,
        &mut scratch.next,
    );

    for (risk_idx, (cs_weights, cs_biases)) in weights
        .cause_specific_weights
        .iter()
        .zip(&weights.cause_specific_biases)
        .enumerate()
    {
        let cs_in_slice = forward_relu_stack(
            shared_slice,
            cs_weights,
            cs_biases,
            &weights.cause_specific_dims[risk_idx],
            &mut scratch.curr,
            &mut scratch.next,
        );

        let (in_dim, out_dim) = weights.output_dims[risk_idx];
        linear_forward_into(
            cs_in_slice,
            &weights.output_weights[risk_idx],
            &weights.output_biases[risk_idx],
            in_dim,
            out_dim,
            &mut scratch.next,
        );

        let dst_start = risk_idx * weights.num_durations;
        out_row[dst_start..dst_start + out_dim].copy_from_slice(&scratch.next[..out_dim]);
    }
}

fn predict_with_weights(x: &[f64], n: usize, weights: &StoredWeights) -> Vec<f64> {
    let total_outputs = weights.num_risks * weights.num_durations;
    let mut all_logits = vec![0.0f64; n * total_outputs];
    if n == 0 || total_outputs == 0 {
        return all_logits;
    }

    let cap = weights
        .shared_dims
        .iter()
        .map(|&(_, o)| o)
        .chain(
            weights
                .cause_specific_dims
                .iter()
                .flat_map(|v| v.iter().map(|&(_, o)| o)),
        )
        .chain(weights.output_dims.iter().map(|&(_, o)| o))
        .max()
        .unwrap_or(0)
        .max(weights.n_features);

    if n >= 64 {
        all_logits
            .par_chunks_mut(total_outputs)
            .enumerate()
            .for_each_init(
                || DeepHitScratch::new(cap),
                |scratch, (i, out_row)| {
                    let x_row = &x[i * weights.n_features..(i + 1) * weights.n_features];
                    predict_deephit_row(x_row, weights, scratch, out_row);
                },
            );
    } else {
        let mut scratch = DeepHitScratch::new(cap);
        for (i, out_row) in all_logits.chunks_mut(total_outputs).enumerate() {
            let x_row = &x[i * weights.n_features..(i + 1) * weights.n_features];
            predict_deephit_row(x_row, weights, &mut scratch, out_row);
        }
    }

    all_logits
}
