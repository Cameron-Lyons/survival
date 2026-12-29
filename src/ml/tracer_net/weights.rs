#[derive(Clone)]
struct StoredWeights {
    feature_projections: Vec<(Vec<f32>, Vec<f32>)>,
    decay_rates: Vec<f32>,
    missing_embeddings: Vec<f32>,
    factorized_layers: Vec<FactorizedLayerWeights>,
    cause_specific_heads: Vec<CauseSpecificHeadWeights>,
    embedding_dim: usize,
    n_features: usize,
    num_events: usize,
    _num_durations: usize,
}

#[derive(Clone)]
struct FactorizedLayerWeights {
    temporal_value_w: Vec<f32>,
    temporal_value_b: Vec<f32>,
    temporal_output_w: Vec<f32>,
    temporal_output_b: Vec<f32>,
    covariate_value_w: Vec<f32>,
    covariate_value_b: Vec<f32>,
    covariate_output_w: Vec<f32>,
    covariate_output_b: Vec<f32>,
    ln_time_gamma: Vec<f32>,
    ln_time_beta: Vec<f32>,
    ln_cov_gamma: Vec<f32>,
    ln_cov_beta: Vec<f32>,
    ffn_w1: Vec<f32>,
    ffn_b1: Vec<f32>,
    ffn_w2: Vec<f32>,
    ffn_b2: Vec<f32>,
    ln_ffn_gamma: Vec<f32>,
    ln_ffn_beta: Vec<f32>,
    embedding_dim: usize,
}

#[derive(Clone)]
struct CauseSpecificHeadWeights {
    mlp1_w: Vec<f32>,
    mlp1_b: Vec<f32>,
    mlp2_w: Vec<f32>,
    mlp2_b: Vec<f32>,
    output_w: Vec<f32>,
    output_b: Vec<f32>,
    input_dim: usize,
    hidden_dim: usize,
    output_dim: usize,
}

impl std::fmt::Debug for StoredWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoredWeights")
            .field("num_factorized_layers", &self.factorized_layers.len())
            .field("num_events", &self.num_events)
            .finish()
    }
}

fn extract_weights(model: &TracerNetwork, config: &TracerConfig) -> StoredWeights {
    let feature_projections = model
        .time_aware_embedding
        .feature_projections
        .iter()
        .map(linear_weight_and_bias_f32)
        .collect();
    let decay_rates = param_to_vec_f32(&model.time_aware_embedding.decay_rates);
    let missing_embeddings = {
        let tensor = model
            .time_aware_embedding
            .missing_embeddings
            .val()
            .without_autodiff();
        let [n_feat, emb_dim] = tensor.dims();
        tensor
            .into_data()
            .try_into_vec()
            .unwrap_or_else(|_| vec![0.0; n_feat * emb_dim])
    };

    let factorized_layers = model
        .factorized_layers
        .iter()
        .map(|layer| {
            let (temporal_value_w, temporal_value_b) =
                linear_weight_and_bias_f32(&layer.temporal_attention.value);
            let (temporal_output_w, temporal_output_b) =
                linear_weight_and_bias_f32(&layer.temporal_attention.output);
            let (covariate_value_w, covariate_value_b) =
                linear_weight_and_bias_f32(&layer.covariate_attention.value);
            let (covariate_output_w, covariate_output_b) =
                linear_weight_and_bias_f32(&layer.covariate_attention.output);
            let (ffn_w1, ffn_b1) = linear_weight_and_bias_f32(&layer.ffn_linear1);
            let (ffn_w2, ffn_b2) = linear_weight_and_bias_f32(&layer.ffn_linear2);
            FactorizedLayerWeights {
                temporal_value_w,
                temporal_value_b,
                temporal_output_w,
                temporal_output_b,
                covariate_value_w,
                covariate_value_b,
                covariate_output_w,
                covariate_output_b,
                ln_time_gamma: param_to_vec_f32(&layer.layer_norm_time_gamma),
                ln_time_beta: param_to_vec_f32(&layer.layer_norm_time_beta),
                ln_cov_gamma: param_to_vec_f32(&layer.layer_norm_cov_gamma),
                ln_cov_beta: param_to_vec_f32(&layer.layer_norm_cov_beta),
                ffn_w1,
                ffn_b1,
                ffn_w2,
                ffn_b2,
                ln_ffn_gamma: param_to_vec_f32(&layer.layer_norm_ffn_gamma),
                ln_ffn_beta: param_to_vec_f32(&layer.layer_norm_ffn_beta),
                embedding_dim: config.embedding_dim,
            }
        })
        .collect();

    let cause_specific_heads = model
        .cause_specific_heads
        .iter()
        .map(|head| {
            let (mlp1_w, mlp1_b) = linear_weight_and_bias_f32(&head.mlp_layer1);
            let (mlp2_w, mlp2_b) = linear_weight_and_bias_f32(&head.mlp_layer2);
            let (output_w, output_b) = linear_weight_and_bias_f32(&head.output);
            CauseSpecificHeadWeights {
                mlp1_w,
                mlp1_b,
                mlp2_w,
                mlp2_b,
                output_w,
                output_b,
                input_dim: config.embedding_dim,
                hidden_dim: config.mlp_hidden_size,
                output_dim: config.num_durations,
            }
        })
        .collect();

    StoredWeights {
        feature_projections,
        decay_rates,
        missing_embeddings,
        factorized_layers,
        cause_specific_heads,
        embedding_dim: config.embedding_dim,
        n_features: model.n_features,
        num_events: model.num_events,
        _num_durations: config.num_durations,
    }
}

struct TracerCpuScratch {
    timestep_emb: Vec<f64>,
    pooled: Vec<f64>,
    buf_a: Vec<f64>,
    buf_b: Vec<f64>,
    normed: Vec<f64>,
    ffn: Vec<f64>,
    head_h1: Vec<f64>,
    head_h2: Vec<f64>,
    head_out: Vec<f64>,
}

impl TracerCpuScratch {
    fn new(embedding_dim: usize, max_head_hidden: usize, max_head_out: usize) -> Self {
        Self {
            timestep_emb: vec![0.0; embedding_dim],
            pooled: vec![0.0; embedding_dim],
            buf_a: Vec::with_capacity(embedding_dim),
            buf_b: Vec::with_capacity(embedding_dim),
            normed: Vec::with_capacity(embedding_dim),
            ffn: Vec::with_capacity(embedding_dim * 4),
            head_h1: Vec::with_capacity(max_head_hidden),
            head_h2: Vec::with_capacity(max_head_hidden),
            head_out: Vec::with_capacity(max_head_out),
        }
    }
}

#[inline]
fn apply_factorized_layer_cpu_in_place(
    layer: &FactorizedLayerWeights,
    eps: f32,
    scratch: &mut TracerCpuScratch,
) {
    let h = layer.embedding_dim;

    // Single-token self-attention has softmax weight = 1.0, so attention output equals `v`.
    linear_forward_into(
        &scratch.timestep_emb,
        &layer.temporal_value_w,
        &layer.temporal_value_b,
        h,
        h,
        &mut scratch.buf_a,
    );
    linear_forward_into(
        &scratch.buf_a,
        &layer.temporal_output_w,
        &layer.temporal_output_b,
        h,
        h,
        &mut scratch.buf_b,
    );
    for (b, &x) in scratch.buf_b.iter_mut().zip(scratch.timestep_emb.iter()) {
        *b += x;
    }
    layer_norm_cpu_into(
        &scratch.buf_b,
        &layer.ln_time_gamma,
        &layer.ln_time_beta,
        eps,
        &mut scratch.normed,
    );

    linear_forward_into(
        &scratch.normed,
        &layer.covariate_value_w,
        &layer.covariate_value_b,
        h,
        h,
        &mut scratch.buf_a,
    );
    linear_forward_into(
        &scratch.buf_a,
        &layer.covariate_output_w,
        &layer.covariate_output_b,
        h,
        h,
        &mut scratch.buf_b,
    );
    for (b, &n1) in scratch.buf_b.iter_mut().zip(scratch.normed.iter()) {
        *b += n1;
    }
    layer_norm_cpu_into(
        &scratch.buf_b,
        &layer.ln_cov_gamma,
        &layer.ln_cov_beta,
        eps,
        &mut scratch.normed,
    );

    let ffn_hidden = h * 4;
    linear_forward_into(
        &scratch.normed,
        &layer.ffn_w1,
        &layer.ffn_b1,
        h,
        ffn_hidden,
        &mut scratch.ffn,
    );
    for v in &mut scratch.ffn {
        *v = gelu_cpu(*v);
    }
    linear_forward_into(
        &scratch.ffn,
        &layer.ffn_w2,
        &layer.ffn_b2,
        ffn_hidden,
        h,
        &mut scratch.buf_a,
    );
    for (a, &n2) in scratch.buf_a.iter_mut().zip(scratch.normed.iter()) {
        *a += n2;
    }
    layer_norm_cpu_into(
        &scratch.buf_a,
        &layer.ln_ffn_gamma,
        &layer.ln_ffn_beta,
        eps,
        &mut scratch.timestep_emb,
    );
}

fn predict_with_weights(
    x: &[f64],
    mask: &[f64],
    time_delta: &[f64],
    seq_lengths: &[usize],
    n_obs: usize,
    max_seq_len: usize,
    weights: &StoredWeights,
    layer_norm_eps: f32,
) -> Vec<Vec<f64>> {
    let n_features = weights.n_features;
    let embedding_dim = weights.embedding_dim;
    let num_events = weights.num_events;
    let max_head_hidden = weights
        .cause_specific_heads
        .iter()
        .map(|h| h.hidden_dim)
        .max()
        .unwrap_or(embedding_dim);
    let max_head_out = weights
        .cause_specific_heads
        .iter()
        .map(|h| h.output_dim)
        .max()
        .unwrap_or(1);

    let per_sample: Vec<Vec<Vec<f64>>> = (0..n_obs)
        .into_par_iter()
        .map_init(
            || TracerCpuScratch::new(embedding_dim, max_head_hidden, max_head_out),
            |scratch, i| {
                let seq_len = seq_lengths
                    .get(i)
                    .copied()
                    .unwrap_or(max_seq_len)
                    .min(max_seq_len);

                scratch.pooled.fill(0.0);

                if seq_len > 0 {
                    let sample_base = i * max_seq_len * n_features;
                    for t in 0..seq_len {
                        scratch.timestep_emb.fill(0.0);
                        let t_base = sample_base + t * n_features;

                        for f in 0..n_features {
                            let idx = t_base + f;
                            let mask_val = mask.get(idx).copied().unwrap_or(1.0);

                            if mask_val > 0.5 {
                                let x_val = x.get(idx).copied().unwrap_or(0.0);
                                let delta_val = time_delta.get(idx).copied().unwrap_or(0.0);
                                let decay_rate =
                                    weights.decay_rates.get(f).copied().unwrap_or(0.1) as f64;
                                let decay = (-delta_val * decay_rate).exp();
                                let (proj_w, proj_b) = &weights.feature_projections[f];
                                for (d, (&w, dst)) in proj_w
                                    .iter()
                                    .zip(scratch.timestep_emb.iter_mut())
                                    .take(embedding_dim)
                                    .enumerate()
                                {
                                    let b = proj_b.get(d).map_or(0.0, |&v| v as f64);
                                    *dst += (x_val * (w as f64) + b) * decay;
                                }
                            } else {
                                let miss_base = f * embedding_dim;
                                for (d, dst) in scratch
                                    .timestep_emb
                                    .iter_mut()
                                    .enumerate()
                                    .take(embedding_dim)
                                {
                                    let missing_emb = weights
                                        .missing_embeddings
                                        .get(miss_base + d)
                                        .copied()
                                        .unwrap_or(0.0)
                                        as f64;
                                    *dst += missing_emb;
                                }
                            }
                        }

                        for layer in &weights.factorized_layers {
                            apply_factorized_layer_cpu_in_place(layer, layer_norm_eps, scratch);
                        }

                        for (pooled_d, &val) in scratch
                            .pooled
                            .iter_mut()
                            .zip(scratch.timestep_emb.iter())
                            .take(embedding_dim)
                        {
                            *pooled_d += val;
                        }
                    }

                    let inv_seq = 1.0 / seq_len as f64;
                    for pooled_d in scratch.pooled.iter_mut().take(embedding_dim) {
                        *pooled_d *= inv_seq;
                    }
                }

                let mut sample_outputs = Vec::with_capacity(num_events);
                for head in &weights.cause_specific_heads {
                    linear_forward_into(
                        &scratch.pooled,
                        &head.mlp1_w,
                        &head.mlp1_b,
                        head.input_dim,
                        head.hidden_dim,
                        &mut scratch.head_h1,
                    );
                    relu_vec(&mut scratch.head_h1);
                    linear_forward_into(
                        &scratch.head_h1,
                        &head.mlp2_w,
                        &head.mlp2_b,
                        head.hidden_dim,
                        head.hidden_dim,
                        &mut scratch.head_h2,
                    );
                    relu_vec(&mut scratch.head_h2);
                    linear_forward_into(
                        &scratch.head_h2,
                        &head.output_w,
                        &head.output_b,
                        head.hidden_dim,
                        head.output_dim,
                        &mut scratch.head_out,
                    );
                    sample_outputs.push(scratch.head_out.clone());
                }
                sample_outputs
            },
        )
        .collect();

    let mut all_outputs: Vec<Vec<f64>> = (0..num_events)
        .map(|e| {
            let out_dim = weights
                .cause_specific_heads
                .get(e)
                .map_or(0, |h| h.output_dim);
            Vec::with_capacity(n_obs * out_dim)
        })
        .collect();
    for sample_out in per_sample {
        for (e, out) in sample_out.into_iter().enumerate() {
            all_outputs[e].extend(out);
        }
    }

    all_outputs
}
