fn compute_nll_logistic_hazard_loss(
    logits: &[f32],
    durations: &[usize],
    events: &[i32],
    num_durations: usize,
    batch_indices: &[usize],
) -> f64 {
    let mut total_loss = 0.0;
    let mut n_events = 0usize;

    for (local_idx, &global_idx) in batch_indices.iter().enumerate() {
        let duration_bin = durations[global_idx].min(num_durations - 1);
        let event = events[global_idx];
        let row_start = local_idx * num_durations;

        for t in 0..=duration_bin {
            let logit = logits[row_start + t];
            let softplus = (1.0f32 + (-logit).exp()).ln();
            let loss = if t == duration_bin && event == 1 {
                softplus
            } else {
                logit + softplus
            };
            total_loss += loss as f64;
        }

        if event == 1 {
            n_events += 1;
        }
    }

    if n_events > 0 {
        total_loss / n_events as f64
    } else {
        total_loss / batch_indices.len().max(1) as f64
    }
}

fn compute_nll_logistic_hazard_loss_and_gradient(
    logits: &[f32],
    durations: &[usize],
    events: &[i32],
    num_durations: usize,
    batch_indices: &[usize],
) -> (f64, Vec<f32>) {
    let batch_size = batch_indices.len();
    let mut gradients = vec![0.0f32; batch_size * num_durations];
    let mut total_loss = 0.0f64;
    let mut n_events_pos = 0usize;
    let mut n_events_sum: i32 = 0;

    for (local_idx, &global_idx) in batch_indices.iter().enumerate() {
        let duration_bin = durations[global_idx].min(num_durations - 1);
        let event = events[global_idx];
        let row_start = local_idx * num_durations;

        for t in 0..=duration_bin {
            let logit = logits[row_start + t];
            let exp_neg = (-logit).exp();
            let one_plus = 1.0f32 + exp_neg;
            let pred = 1.0f32 / one_plus;
            let softplus = one_plus.ln();
            let is_event = t == duration_bin && event == 1;
            let loss = if is_event {
                gradients[row_start + t] = pred - 1.0;
                softplus
            } else {
                gradients[row_start + t] = pred;
                logit + softplus
            };
            total_loss += loss as f64;
        }

        if event == 1 {
            n_events_pos += 1;
        }
        n_events_sum += event;
    }

    let loss = if n_events_pos > 0 {
        total_loss / n_events_pos as f64
    } else {
        total_loss / batch_size.max(1) as f64
    };

    let inv_divisor = 1.0
        / if n_events_sum > 0 {
            n_events_sum as f32
        } else {
            batch_size.max(1) as f32
        };

    for g in &mut gradients {
        *g *= inv_divisor;
    }

    (loss, gradients)
}
