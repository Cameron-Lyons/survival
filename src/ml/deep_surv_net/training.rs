fn fit_deep_surv_inner(
    x: &[f64],
    n_obs: usize,
    n_vars: usize,
    time: &[f64],
    status: &[i32],
    config: &DeepSurvConfig,
) -> DeepSurv {
    let device = super::utils::training_device();

    let seed = config.seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED);

    let mut model: DeepSurvNetwork = DeepSurvNetwork::new(&device, n_vars, config);

    let mut optimizer = AdamConfig::new()
        .with_weight_decay(Some(burn::optim::decay::WeightDecayConfig::new(
            config.l2_reg as f32,
        )))
        .init();

    let mut rng = crate::internal::rng::Rng::with_seed(seed);
    let split = train_validation_split_indices(n_obs, config.validation_fraction, &mut rng);
    let n_train = split.train_indices.len();
    let n_val = split.val_indices.len();
    let train_indices = split.train_indices;
    let val_indices = split.val_indices;

    let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();

    let (x_val_tensor, val_sorted_order): (Option<Tensor<2>>, Vec<usize>) =
        if !val_indices.is_empty() {
            let mut x_val = Vec::with_capacity(n_val * n_vars);
            for &i in &val_indices {
                x_val.extend_from_slice(&x_f32[i * n_vars..(i + 1) * n_vars]);
            }
            let x_val_data = burn::tensor::TensorData::new(x_val, [n_val, n_vars]);
            let mut order: Vec<usize> = (0..n_val).collect();
            order.sort_by(|&a, &b| time[val_indices[b]].total_cmp(&time[val_indices[a]]));
            (Some(Tensor::from_data(x_val_data, &device)), order)
        } else {
            (None, Vec::new())
        };

    let mut train_loss_history = Vec::with_capacity(config.n_epochs);
    let mut val_loss_history = Vec::new();
    let mut early_stopping = EarlyStopping::new(config.early_stopping_patience);

    let activation = config.activation;

    for _epoch in 0..config.n_epochs {
        let epoch_indices = shuffled_epoch_indices(&train_indices, &mut rng);

        let mut epoch_loss = 0.0;
        let mut n_batches = 0;

        for batch_start in (0..n_train).step_by(config.batch_size) {
            let batch_end = (batch_start + config.batch_size).min(n_train);
            let batch_indices = &epoch_indices[batch_start..batch_end];
            let batch_size = batch_indices.len();

            let mut x_batch = Vec::with_capacity(batch_size * n_vars);
            for &i in batch_indices {
                x_batch.extend_from_slice(&x_f32[i * n_vars..(i + 1) * n_vars]);
            }

            let x_data = burn::tensor::TensorData::new(x_batch, [batch_size, n_vars]);
            let x_tensor: Tensor<2> = Tensor::from_data(x_data, &device);

            let risk_scores = model.forward(x_tensor, activation);
            let risk_vec: Vec<f32> = tensor_to_vec_f32(risk_scores.clone().without_autodiff());

            let (loss_val, gradients) =
                compute_cox_loss_and_gradient_cpu(&risk_vec, time, status, batch_indices);

            let grad_data = burn::tensor::TensorData::new(gradients, [batch_size, 1]);
            let grad_tensor: Tensor<2> = Tensor::from_data(grad_data, &device);

            let pseudo_loss = (risk_scores * grad_tensor).mean();

            epoch_loss += loss_val;
            n_batches += 1;

            let grads = pseudo_loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optimizer.step(config.learning_rate, model, grads);
        }

        let avg_train_loss = if n_batches > 0 {
            epoch_loss / n_batches as f64
        } else {
            0.0
        };
        train_loss_history.push(avg_train_loss);

        if let Some(ref val_tensor) = x_val_tensor {
            let val_risk = model.forward_inference(val_tensor.clone(), activation);
            let val_risk_vec: Vec<f32> = tensor_to_vec_f32(val_risk.without_autodiff());

            let val_loss =
                compute_cox_loss_presorted(&val_risk_vec, status, &val_indices, &val_sorted_order);
            val_loss_history.push(val_loss);

            early_stopping.record(val_loss, || {
                extract_weights_from_autodiff(&model, &config.hidden_layers, n_vars)
            });
            if early_stopping.should_stop() {
                break;
            }
        }
    }

    let final_weights = early_stopping
        .into_best_state()
        .unwrap_or_else(|| extract_weights_from_autodiff(&model, &config.hidden_layers, n_vars));

    let all_risks = predict_with_weights(x, n_obs, n_vars, &final_weights, config.activation);

    let mut unique_times: Vec<f64> = time.to_vec();
    unique_times.sort_by(f64::total_cmp);
    unique_times.dedup();

    let baseline_hazard = compute_baseline_hazard(time, status, &all_risks, &unique_times);

    DeepSurv {
        weights: final_weights,
        hidden_layers: config.hidden_layers.clone(),
        activation: config.activation,
        baseline_hazard,
        unique_times,
        train_loss: train_loss_history,
        val_loss: val_loss_history,
        n_vars,
    }
}
