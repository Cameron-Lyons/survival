#[derive(Module, Debug)]
struct SharedNetwork {
    layers: Vec<Linear>,
    dropouts: Vec<Dropout>,
}

impl SharedNetwork {
    fn new(
        device: &Device,
        n_features: usize,
        hidden_layers: &[usize],
        dropout_rate: f64,
        _use_batch_norm: bool,
    ) -> Self {
        let mut layers = Vec::new();
        let mut dropouts = Vec::new();

        let mut input_size = n_features;
        for &hidden_size in hidden_layers {
            layers.push(LinearConfig::new(input_size, hidden_size).init(device));
            dropouts.push(DropoutConfig::new(dropout_rate).init());
            input_size = hidden_size;
        }

        Self { layers, dropouts }
    }

    fn forward(&self, x: Tensor<2>, training: bool) -> Tensor<2> {
        let mut current = x;

        for i in 0..self.layers.len() {
            current = self.layers[i].forward(current);
            current = relu(current);
            if training {
                current = self.dropouts[i].forward(current);
            }
        }

        current
    }

    fn output_size(&self, hidden_layers: &[usize]) -> usize {
        *hidden_layers.last().unwrap_or(&0)
    }
}

#[derive(Module, Debug)]
struct CauseSpecificNetwork {
    layers: Vec<Linear>,
    dropouts: Vec<Dropout>,
    output: Linear,
}

impl CauseSpecificNetwork {
    fn new(
        device: &Device,
        input_size: usize,
        hidden_layers: &[usize],
        num_durations: usize,
        dropout_rate: f64,
    ) -> Self {
        let mut layers = Vec::new();
        let mut dropouts = Vec::new();

        let mut current_size = input_size;
        for &hidden_size in hidden_layers {
            layers.push(LinearConfig::new(current_size, hidden_size).init(device));
            dropouts.push(DropoutConfig::new(dropout_rate).init());
            current_size = hidden_size;
        }

        let output = LinearConfig::new(current_size, num_durations).init(device);

        Self {
            layers,
            dropouts,
            output,
        }
    }

    fn forward(&self, x: Tensor<2>, training: bool) -> Tensor<2> {
        let mut current = x;

        for i in 0..self.layers.len() {
            current = self.layers[i].forward(current);
            current = relu(current);
            if training {
                current = self.dropouts[i].forward(current);
            }
        }

        self.output.forward(current)
    }
}

#[derive(Module, Debug)]
struct DeepHitNetwork {
    shared: SharedNetwork,
    cause_specific: Vec<CauseSpecificNetwork>,
    num_risks: usize,
    num_durations: usize,
}

impl DeepHitNetwork {
    fn new(device: &Device, n_features: usize, config: &DeepHitConfig) -> Self {
        let shared = SharedNetwork::new(
            device,
            n_features,
            &config.shared_layers,
            config.dropout_rate,
            config.use_batch_norm,
        );

        let shared_output_size = shared.output_size(&config.shared_layers);
        let shared_output = if shared_output_size == 0 {
            n_features
        } else {
            shared_output_size
        };

        let mut cause_specific = Vec::new();
        for _ in 0..config.num_risks {
            cause_specific.push(CauseSpecificNetwork::new(
                device,
                shared_output,
                &config.cause_specific_layers,
                config.num_durations,
                config.dropout_rate,
            ));
        }

        Self {
            shared,
            cause_specific,
            num_risks: config.num_risks,
            num_durations: config.num_durations,
        }
    }

    fn forward(&self, x: Tensor<2>, training: bool) -> Tensor<2> {
        let shared_out = if self.shared.layers.is_empty() {
            x
        } else {
            self.shared.forward(x, training)
        };

        let mut all_outputs = Vec::new();
        for cs_net in &self.cause_specific {
            let out = cs_net.forward(shared_out.clone(), training);
            all_outputs.push(out);
        }

        let combined = Tensor::cat(all_outputs, 1);
        debug_assert_eq!(combined.dims()[1], self.num_risks * self.num_durations);
        combined
    }

    fn forward_inference(&self, x: Tensor<2>) -> Tensor<2> {
        self.forward(x, false)
    }
}

fn softmax_pmf(
    logits: &[f32],
    num_risks: usize,
    num_durations: usize,
    batch_size: usize,
) -> Vec<f32> {
    let total_outputs = num_risks * num_durations;
    let mut pmf = vec![0.0f32; batch_size * total_outputs];
    if batch_size == 0 || total_outputs == 0 {
        return pmf;
    }

    let process_row = |(row_logits, row_pmf): (&[f32], &mut [f32])| {
        let max_val = row_logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let mut exp_sum = 0.0f32;
        for (&logit, dst) in row_logits.iter().zip(row_pmf.iter_mut()) {
            let e = (logit - max_val).exp();
            *dst = e;
            exp_sum += e;
        }
        let inv_sum = 1.0 / exp_sum;
        for dst in row_pmf.iter_mut() {
            *dst *= inv_sum;
        }
    };

    if batch_size * total_outputs >= 4096 {
        logits
            .par_chunks(total_outputs)
            .zip(pmf.par_chunks_mut(total_outputs))
            .for_each(process_row);
    } else {
        logits
            .chunks(total_outputs)
            .zip(pmf.chunks_mut(total_outputs))
            .for_each(process_row);
    }

    pmf
}

fn compute_nll_loss(
    pmf: &[f32],
    durations: &[usize],
    events: &[i32],
    num_risks: usize,
    num_durations: usize,
    batch_indices: &[usize],
) -> f64 {
    let batch_size = batch_indices.len();
    let total_outputs = num_risks * num_durations;
    let mut total_loss = 0.0f64;
    let eps = 1e-7;

    for (local_idx, &global_idx) in batch_indices.iter().enumerate() {
        let duration_bin = durations[global_idx].min(num_durations - 1);
        let event = events[global_idx];
        let pmf_start = local_idx * total_outputs;

        if event > 0 {
            let risk_idx = (event - 1) as usize;
            if risk_idx < num_risks {
                let pmf_val = pmf[pmf_start + risk_idx * num_durations + duration_bin];
                total_loss -= (pmf_val.max(eps) as f64).ln();
            }
        } else {
            let mut survival_prob = 1.0f32;
            for risk in 0..num_risks {
                for t in 0..=duration_bin {
                    survival_prob -= pmf[pmf_start + risk * num_durations + t];
                }
            }
            survival_prob = survival_prob.max(eps);
            total_loss -= (survival_prob as f64).ln();
        }
    }

    total_loss / batch_size.max(1) as f64
}

fn compute_ranking_loss(
    pmf: &[f32],
    durations: &[usize],
    events: &[i32],
    num_risks: usize,
    num_durations: usize,
    batch_indices: &[usize],
    sigma: f64,
) -> f64 {
    let batch_size = batch_indices.len();
    if batch_size < 2 {
        return 0.0;
    }

    let total_outputs = num_risks * num_durations;
    let mut cif = vec![0.0f32; batch_size * total_outputs];
    for i in 0..batch_size {
        let base = i * total_outputs;
        for risk in 0..num_risks {
            let r_base = base + risk * num_durations;
            let mut acc = 0.0f32;
            for t in 0..num_durations {
                acc += pmf[r_base + t];
                cif[r_base + t] = acc;
            }
        }
    }

    let batch_durations: Vec<usize> = batch_indices
        .iter()
        .map(|&idx| durations[idx].min(num_durations - 1))
        .collect();

    let inv_sigma = 1.0 / sigma;
    let mut total_loss = 0.0f64;
    let mut n_pairs = 0usize;

    for (i, &idx_i) in batch_indices.iter().enumerate() {
        let event_i = events[idx_i];
        if event_i <= 0 {
            continue;
        }

        let risk_i = (event_i - 1) as usize;
        if risk_i >= num_risks {
            continue;
        }

        let duration_i = batch_durations[i];
        let risk_offset = risk_i * num_durations + duration_i;
        let cif_i = cif[i * total_outputs + risk_offset];

        for (j, &duration_j) in batch_durations.iter().enumerate() {
            if i == j || duration_i >= duration_j {
                continue;
            }

            let cif_j = cif[j * total_outputs + risk_offset];
            let diff = cif_j - cif_i;
            total_loss += (diff as f64 * inv_sigma).exp();
            n_pairs += 1;
        }
    }

    if n_pairs > 0 {
        total_loss / n_pairs as f64
    } else {
        0.0
    }
}

fn compute_combined_gradient(
    _logits: &[f32],
    pmf: &[f32],
    durations: &[usize],
    events: &[i32],
    num_risks: usize,
    num_durations: usize,
    batch_indices: &[usize],
    _alpha: f64,
    _sigma: f64,
) -> Vec<f32> {
    let batch_size = batch_indices.len();
    let total_outputs = num_risks * num_durations;
    let mut gradients = vec![0.0f32; batch_size * total_outputs];

    for (local_idx, &global_idx) in batch_indices.iter().enumerate() {
        let duration_bin = durations[global_idx].min(num_durations - 1);
        let event = events[global_idx];
        let start = local_idx * total_outputs;

        if event > 0 {
            let risk_idx = (event - 1) as usize;
            if risk_idx < num_risks {
                let target_idx = start + risk_idx * num_durations + duration_bin;
                for j in start..start + total_outputs {
                    if j == target_idx {
                        gradients[j] = pmf[j] - 1.0;
                    } else {
                        gradients[j] = pmf[j];
                    }
                }
            }
        } else {
            for j in start..start + total_outputs {
                let t = (j - start) % num_durations;
                if t <= duration_bin {
                    gradients[j] = pmf[j];
                }
            }
        }
    }

    let scale = 1.0 / batch_size.max(1) as f32;
    for g in &mut gradients {
        *g *= scale;
    }

    gradients
}
