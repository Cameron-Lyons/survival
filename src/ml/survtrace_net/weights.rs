#[derive(Clone)]
struct StoredWeights {
    cat_embeddings: Vec<Vec<f32>>,
    cat_embedding_dims: Vec<(usize, usize)>,
    num_projection_weights: Vec<f32>,
    num_projection_bias: Vec<f32>,
    num_projection_dims: (usize, usize),
    transformer_layers: Vec<TransformerLayerWeights>,
    output_heads: Vec<(Vec<f32>, Vec<f32>, usize, usize)>,
    hidden_size: usize,
    num_cat_features: usize,
    num_num_features: usize,
    num_events: usize,
}

#[derive(Clone)]
struct TransformerLayerWeights {
    value_w: Vec<f32>,
    value_b: Vec<f32>,
    output_w: Vec<f32>,
    output_b: Vec<f32>,
    intermediate_w: Vec<f32>,
    intermediate_b: Vec<f32>,
    output_dense_w: Vec<f32>,
    output_dense_b: Vec<f32>,
    ln1_gamma: Vec<f32>,
    ln1_beta: Vec<f32>,
    ln2_gamma: Vec<f32>,
    ln2_beta: Vec<f32>,
    hidden_size: usize,
    intermediate_size: usize,
}

impl std::fmt::Debug for StoredWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoredWeights")
            .field("num_transformer_layers", &self.transformer_layers.len())
            .field("num_events", &self.num_events)
            .finish()
    }
}

fn extract_weights(
    model: &SurvTraceNetwork,
    config: &SurvTraceConfig,
    cat_cardinalities: &[usize],
) -> StoredWeights {
    let mut cat_embeddings = Vec::with_capacity(model.cat_embeddings.len());
    let mut cat_embedding_dims = Vec::with_capacity(model.cat_embeddings.len());
    for (i, emb) in model.cat_embeddings.iter().enumerate() {
        cat_embeddings.push(param_to_vec_f32(&emb.weight));
        cat_embedding_dims.push((
            cat_cardinalities.get(i).copied().unwrap_or(2),
            config.hidden_size,
        ));
    }

    let (num_projection_weights, num_projection_bias) =
        linear_weight_and_bias_f32(&model.num_projection);
    let num_projection_dims = (model.num_num_features.max(1), config.hidden_size);

    let transformer_layers = model
        .transformer_layers
        .iter()
        .map(|layer| {
            let (value_w, value_b) = linear_weight_and_bias_f32(&layer.attention.value);
            let (output_w, output_b) = linear_weight_and_bias_f32(&layer.attention.output);
            let (intermediate_w, intermediate_b) = linear_weight_and_bias_f32(&layer.intermediate);
            let (output_dense_w, output_dense_b) = linear_weight_and_bias_f32(&layer.output_dense);
            TransformerLayerWeights {
                value_w,
                value_b,
                output_w,
                output_b,
                intermediate_w,
                intermediate_b,
                output_dense_w,
                output_dense_b,
                ln1_gamma: param_to_vec_f32(&layer.layer_norm1_gamma),
                ln1_beta: param_to_vec_f32(&layer.layer_norm1_beta),
                ln2_gamma: param_to_vec_f32(&layer.layer_norm2_gamma),
                ln2_beta: param_to_vec_f32(&layer.layer_norm2_beta),
                hidden_size: config.hidden_size,
                intermediate_size: config.intermediate_size,
            }
        })
        .collect();

    let output_heads = model
        .output_heads
        .iter()
        .map(|head| {
            let (w, b) = linear_weight_and_bias_f32(head);
            (w, b, config.hidden_size, config.num_durations)
        })
        .collect();

    StoredWeights {
        cat_embeddings,
        cat_embedding_dims,
        num_projection_weights,
        num_projection_bias,
        num_projection_dims,
        transformer_layers,
        output_heads,
        hidden_size: config.hidden_size,
        num_cat_features: model.num_cat_features,
        num_num_features: model.num_num_features,
        num_events: model.num_events,
    }
}

struct SurvTraceCpuScratch {
    hidden: Vec<f64>,
    buf_a: Vec<f64>,
    buf_b: Vec<f64>,
    residual1: Vec<f64>,
    intermediate: Vec<f64>,
}

impl SurvTraceCpuScratch {
    fn new(hidden_size: usize, intermediate_size: usize) -> Self {
        Self {
            hidden: vec![0.0; hidden_size],
            buf_a: Vec::with_capacity(hidden_size),
            buf_b: Vec::with_capacity(hidden_size),
            residual1: Vec::with_capacity(hidden_size),
            intermediate: Vec::with_capacity(intermediate_size),
        }
    }
}

fn predict_with_weights(
    x_cat: Option<&[i64]>,
    x_num: &[f64],
    n: usize,
    weights: &StoredWeights,
    layer_norm_eps: f32,
) -> Vec<Vec<f64>> {
    let hidden_size = weights.hidden_size;
    let num_num = weights.num_num_features;
    let num_cat = weights.num_cat_features;
    let num_events = weights.num_events;
    let max_intermediate = weights
        .transformer_layers
        .iter()
        .map(|l| l.intermediate_size)
        .max()
        .unwrap_or(hidden_size);

    let per_sample: Vec<Vec<Vec<f64>>> = (0..n)
        .into_par_iter()
        .map_init(
            || SurvTraceCpuScratch::new(hidden_size, max_intermediate),
            |scratch, i| {
                scratch.hidden.fill(0.0);

                if let Some(cats) = x_cat {
                    for (feat_idx, emb_weights) in weights.cat_embeddings.iter().enumerate() {
                        let (vocab_size, emb_dim) = weights.cat_embedding_dims[feat_idx];
                        let cat_val = (cats[i * num_cat + feat_idx] as usize).min(vocab_size - 1);
                        let emb_slice = &emb_weights[cat_val * emb_dim..(cat_val + 1) * emb_dim];
                        for (dst, &ew) in scratch.hidden.iter_mut().zip(emb_slice.iter()) {
                            *dst += ew as f64;
                        }
                    }
                }

                if num_num > 0 {
                    let (in_dim, out_dim) = weights.num_projection_dims;
                    let k_len = in_dim.min(num_num);
                    let x_row = &x_num[i * num_num..i * num_num + k_len];
                    for (j, hidden_j) in scratch.hidden.iter_mut().enumerate().take(out_dim) {
                        let mut sum = if !weights.num_projection_bias.is_empty() {
                            weights.num_projection_bias[j] as f64
                        } else {
                            0.0
                        };
                        let w_row = &weights.num_projection_weights[j * in_dim..j * in_dim + k_len];
                        for (&xv, &wv) in x_row.iter().zip(w_row.iter()) {
                            sum += xv * wv as f64;
                        }
                        *hidden_j += sum;
                    }
                }

                for layer in &weights.transformer_layers {
                    apply_transformer_layer_cpu_in_place(layer, layer_norm_eps, scratch);
                }

                let mut sample_outputs = Vec::with_capacity(num_events);
                for (w, b, in_dim, out_dim) in &weights.output_heads {
                    let mut logits = Vec::with_capacity(*out_dim);
                    let h_slice = &scratch.hidden[..*in_dim];
                    for j in 0..*out_dim {
                        let mut sum = if !b.is_empty() { b[j] as f64 } else { 0.0 };
                        let w_row = &w[j * *in_dim..(j + 1) * *in_dim];
                        for (&hv, &wv) in h_slice.iter().zip(w_row.iter()) {
                            sum += hv * wv as f64;
                        }
                        logits.push(sum);
                    }
                    sample_outputs.push(logits);
                }
                sample_outputs
            },
        )
        .collect();

    let mut all_outputs: Vec<Vec<f64>> = (0..num_events)
        .map(|e| {
            let out_dim = weights.output_heads.get(e).map_or(0, |h| h.3);
            Vec::with_capacity(n * out_dim)
        })
        .collect();
    for sample_out in per_sample {
        for (e, logits) in sample_out.into_iter().enumerate() {
            all_outputs[e].extend(logits);
        }
    }

    all_outputs
}

fn apply_transformer_layer_cpu_in_place(
    layer: &TransformerLayerWeights,
    eps: f32,
    scratch: &mut SurvTraceCpuScratch,
) {
    let h = layer.hidden_size;

    // Single-token self-attention has softmax weight = 1.0, so attention output equals `v`.
    linear_forward_into(
        &scratch.hidden,
        &layer.value_w,
        &layer.value_b,
        h,
        h,
        &mut scratch.buf_a,
    );
    linear_forward_into(
        &scratch.buf_a,
        &layer.output_w,
        &layer.output_b,
        h,
        h,
        &mut scratch.buf_b,
    );

    for (a, &b) in scratch.buf_b.iter_mut().zip(scratch.hidden.iter()) {
        *a += b;
    }
    layer_norm_cpu_into(
        &scratch.buf_b,
        &layer.ln1_gamma,
        &layer.ln1_beta,
        eps,
        &mut scratch.residual1,
    );

    linear_forward_into(
        &scratch.residual1,
        &layer.intermediate_w,
        &layer.intermediate_b,
        h,
        layer.intermediate_size,
        &mut scratch.intermediate,
    );
    for v in &mut scratch.intermediate {
        *v = gelu_cpu(*v);
    }

    linear_forward_into(
        &scratch.intermediate,
        &layer.output_dense_w,
        &layer.output_dense_b,
        layer.intermediate_size,
        h,
        &mut scratch.buf_a,
    );

    for (a, &r) in scratch.buf_a.iter_mut().zip(scratch.residual1.iter()) {
        *a += r;
    }
    layer_norm_cpu_into(
        &scratch.buf_a,
        &layer.ln2_gamma,
        &layer.ln2_beta,
        eps,
        &mut scratch.hidden,
    );
}
