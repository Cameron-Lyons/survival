fn fit_survtrace_inner(
    x_cat: Option<&[i64]>,
    x_num: &[f64],
    n_obs: usize,
    num_cat_features: usize,
    num_num_features: usize,
    cat_cardinalities: &[usize],
    time: &[f64],
    event: &[i32],
    config: &SurvTraceConfig,
) -> SurvTrace {
    let device = super::utils::training_device();
    let seed = config.seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED);

    let (duration_bins, cuts) = compute_duration_bins(time, config.num_durations);

    let mut model: SurvTraceNetwork = SurvTraceNetwork::new(
        &device,
        num_cat_features,
        num_num_features,
        cat_cardinalities,
        config,
    );

    let mut optimizer = AdamConfig::new()
        .with_weight_decay(Some(burn::optim::decay::WeightDecayConfig::new(
            config.weight_decay as f32,
        )))
        .init();

    let mut rng = crate::internal::rng::Rng::with_seed(seed);
    let split = train_validation_split_indices(n_obs, config.validation_fraction, &mut rng);
    let n_train = split.train_indices.len();
    let n_val = split.val_indices.len();
    let train_indices = split.train_indices;
    let val_indices = split.val_indices;

    let x_num_f32: Vec<f32> = x_num.iter().map(|&v| v as f32).collect();
    let num_cols = num_num_features.max(1);

    let val_tensors: Option<(Option<Tensor<2, Int>>, Tensor<2>)> = if !val_indices.is_empty() {
        let x_num_val: Vec<f32> = if num_num_features > 0 {
            let mut buf = Vec::with_capacity(n_val * num_num_features);
            for &i in &val_indices {
                buf.extend_from_slice(&x_num_f32[i * num_num_features..(i + 1) * num_num_features]);
            }
            buf
        } else {
            vec![0.0f32; n_val]
        };
        let x_num_val_tensor: Tensor<2> = Tensor::from_data(
            burn::tensor::TensorData::new(x_num_val, [n_val, num_cols]),
            &device,
        );
        let x_cat_val_tensor: Option<Tensor<2, Int>> = if num_cat_features > 0 {
            x_cat.map(|cats| {
                let mut buf = Vec::with_capacity(n_val * num_cat_features);
                for &i in &val_indices {
                    buf.extend_from_slice(&cats[i * num_cat_features..(i + 1) * num_cat_features]);
                }
                Tensor::from_data(
                    burn::tensor::TensorData::new(buf, [n_val, num_cat_features]),
                    &device,
                )
            })
        } else {
            None
        };
        Some((x_cat_val_tensor, x_num_val_tensor))
    } else {
        None
    };

    let mut train_loss_history = Vec::with_capacity(config.n_epochs);
    let mut val_loss_history = Vec::new();
    let mut early_stopping = EarlyStopping::new(config.early_stopping_patience);

    for _epoch in 0..config.n_epochs {
        let epoch_indices = shuffled_epoch_indices(&train_indices, &mut rng);

        let mut epoch_loss = 0.0;
        let mut n_batches = 0;

        for batch_start in (0..n_train).step_by(config.batch_size) {
            let batch_end = (batch_start + config.batch_size).min(n_train);
            let batch_indices = &epoch_indices[batch_start..batch_end];
            let batch_size = batch_indices.len();

            let x_num_batch: Vec<f32> = if num_num_features > 0 {
                let mut buf = Vec::with_capacity(batch_size * num_num_features);
                for &i in batch_indices {
                    buf.extend_from_slice(
                        &x_num_f32[i * num_num_features..(i + 1) * num_num_features],
                    );
                }
                buf
            } else {
                vec![0.0f32; batch_size]
            };

            let x_num_data = burn::tensor::TensorData::new(x_num_batch, [batch_size, num_cols]);
            let x_num_tensor: Tensor<2> = Tensor::from_data(x_num_data, &device);

            let x_cat_tensor: Option<Tensor<2, Int>> = if num_cat_features > 0 {
                x_cat.map(|cats| {
                    let mut buf = Vec::with_capacity(batch_size * num_cat_features);
                    for &i in batch_indices {
                        buf.extend_from_slice(
                            &cats[i * num_cat_features..(i + 1) * num_cat_features],
                        );
                    }
                    let x_cat_data =
                        burn::tensor::TensorData::new(buf, [batch_size, num_cat_features]);
                    Tensor::from_data(x_cat_data, &device)
                })
            } else {
                None
            };

            let outputs = model.forward(x_cat_tensor, x_num_tensor, true);

            let mut total_loss = 0.0;
            let mut head0_grads: Option<Vec<f32>> = None;

            for (head_idx, logits_tensor) in outputs.iter().enumerate() {
                let logits_vec: Vec<f32> =
                    tensor_to_vec_f32(logits_tensor.clone().without_autodiff());

                if head_idx == 0 {
                    let (loss, grads) = compute_nll_logistic_hazard_loss_and_gradient(
                        &logits_vec,
                        &duration_bins,
                        event,
                        config.num_durations,
                        batch_indices,
                    );
                    total_loss += loss;
                    head0_grads = Some(grads);
                } else {
                    total_loss += compute_nll_logistic_hazard_loss(
                        &logits_vec,
                        &duration_bins,
                        event,
                        config.num_durations,
                        batch_indices,
                    );
                }
            }

            epoch_loss += total_loss;
            n_batches += 1;

            if let Some(grads0) = head0_grads {
                let grad_data =
                    burn::tensor::TensorData::new(grads0, [batch_size, config.num_durations]);
                let grad_tensor: Tensor<2> = Tensor::from_data(grad_data, &device);

                let pseudo_loss = (outputs[0].clone() * grad_tensor).mean();
                let grads = pseudo_loss.backward();
                let grads = GradientsParams::from_grads(grads, &model);
                model = optimizer.step(config.learning_rate, model, grads);
            }
        }

        let avg_train_loss = if n_batches > 0 {
            epoch_loss / n_batches as f64
        } else {
            0.0
        };
        train_loss_history.push(avg_train_loss);

        if let Some((ref x_cat_val_tensor, ref x_num_val_tensor)) = val_tensors {
            let val_outputs =
                model.forward_inference(x_cat_val_tensor.clone(), x_num_val_tensor.clone());

            let mut val_loss = 0.0;
            for logits_tensor in val_outputs {
                let logits_vec: Vec<f32> = tensor_to_vec_f32(logits_tensor.without_autodiff());
                val_loss += compute_nll_logistic_hazard_loss(
                    &logits_vec,
                    &duration_bins,
                    event,
                    config.num_durations,
                    &val_indices,
                );
            }
            val_loss_history.push(val_loss);

            early_stopping.record(val_loss, || {
                extract_weights(&model, config, cat_cardinalities)
            });
            if early_stopping.should_stop() {
                break;
            }
        }
    }

    let final_weights = early_stopping
        .into_best_state()
        .unwrap_or_else(|| extract_weights(&model, config, cat_cardinalities));

    SurvTrace {
        weights: final_weights,
        config: config.clone(),
        duration_cuts: cuts,
        train_loss: train_loss_history,
        val_loss: val_loss_history,
        cat_cardinalities: cat_cardinalities.to_vec(),
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SurvTrace {
    weights: StoredWeights,
    config: SurvTraceConfig,
    #[pyo3(get)]
    pub duration_cuts: Vec<f64>,
    #[pyo3(get)]
    pub train_loss: Vec<f64>,
    #[pyo3(get)]
    pub val_loss: Vec<f64>,
    #[pyo3(get)]
    pub cat_cardinalities: Vec<usize>,
}

#[pymethods]
impl SurvTrace {
    #[staticmethod]
    #[pyo3(signature = (x_cat, x_num, n_obs, num_cat_features, num_num_features, cat_cardinalities, time, event, config))]
    pub fn fit(
        py: Python<'_>,
        x_cat: Option<Vec<i64>>,
        x_num: Vec<f64>,
        n_obs: usize,
        num_cat_features: usize,
        num_num_features: usize,
        cat_cardinalities: Vec<usize>,
        time: Vec<f64>,
        event: Vec<i32>,
        config: &SurvTraceConfig,
    ) -> PyResult<Self> {
        if x_num.len() != n_obs * num_num_features.max(1) && num_num_features > 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "x_num length must equal n_obs * num_num_features",
            ));
        }
        if time.len() != n_obs || event.len() != n_obs {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "time and event must have length n_obs",
            ));
        }
        if let Some(ref cats) = x_cat
            && cats.len() != n_obs * num_cat_features
        {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "x_cat length must equal n_obs * num_cat_features",
            ));
        }

        let config = config.clone();
        let x_cat_clone = x_cat.clone();
        Ok(py.detach(move || {
            fit_survtrace_inner(
                x_cat_clone.as_deref(),
                &x_num,
                n_obs,
                num_cat_features,
                num_num_features,
                &cat_cardinalities,
                &time,
                &event,
                &config,
            )
        }))
    }

    #[pyo3(signature = (x_cat, x_num, n_new, event_idx=0))]
    pub fn predict_hazard(
        &self,
        x_cat: Option<Vec<i64>>,
        x_num: Vec<f64>,
        n_new: usize,
        event_idx: usize,
    ) -> PyResult<Vec<Vec<f64>>> {
        if event_idx >= self.weights.num_events {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "event_idx out of range",
            ));
        }

        let num_durations = self.config.num_durations;
        let eps = self.config.layer_norm_eps;

        Ok(detach_gil(|| {
            let outputs = predict_with_weights(x_cat.as_deref(), &x_num, n_new, &self.weights, eps);
            let logits = &outputs[event_idx];
            (0..n_new)
                .into_par_iter()
                .map(|i| {
                    logits[i * num_durations..(i + 1) * num_durations]
                        .iter()
                        .map(|&logit| 1.0 / (1.0 + (-logit).exp()))
                        .collect()
                })
                .collect()
        }))
    }

    #[pyo3(signature = (x_cat, x_num, n_new, event_idx=0))]
    pub fn predict_survival(
        &self,
        x_cat: Option<Vec<i64>>,
        x_num: Vec<f64>,
        n_new: usize,
        event_idx: usize,
    ) -> PyResult<Vec<Vec<f64>>> {
        if event_idx >= self.weights.num_events {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "event_idx out of range",
            ));
        }

        let num_durations = self.config.num_durations;
        let eps = self.config.layer_norm_eps;

        Ok(detach_gil(|| {
            let outputs = predict_with_weights(x_cat.as_deref(), &x_num, n_new, &self.weights, eps);
            let logits = &outputs[event_idx];
            (0..n_new)
                .into_par_iter()
                .map(|i| {
                    let mut surv = Vec::with_capacity(num_durations);
                    let mut cum_surv = 1.0;
                    for &logit in &logits[i * num_durations..(i + 1) * num_durations] {
                        let haz = 1.0 / (1.0 + (-logit).exp());
                        cum_surv *= 1.0 - haz;
                        surv.push(cum_surv);
                    }
                    surv
                })
                .collect()
        }))
    }

    #[pyo3(signature = (x_cat, x_num, n_new, event_idx=0))]
    pub fn predict_risk(
        &self,
        x_cat: Option<Vec<i64>>,
        x_num: Vec<f64>,
        n_new: usize,
        event_idx: usize,
    ) -> PyResult<Vec<f64>> {
        if event_idx >= self.weights.num_events {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "event_idx out of range",
            ));
        }

        let num_durations = self.config.num_durations;
        let eps = self.config.layer_norm_eps;

        Ok(detach_gil(|| {
            let outputs = predict_with_weights(x_cat.as_deref(), &x_num, n_new, &self.weights, eps);
            let logits = &outputs[event_idx];
            (0..n_new)
                .into_par_iter()
                .map(|i| {
                    let mut cum_surv = 1.0;
                    for &logit in &logits[i * num_durations..(i + 1) * num_durations] {
                        let haz = 1.0 / (1.0 + (-logit).exp());
                        cum_surv *= 1.0 - haz;
                    }
                    1.0 - cum_surv
                })
                .collect()
        }))
    }

    #[pyo3(signature = (x_cat, x_num, n_new))]
    pub fn predict_cumulative_incidence(
        &self,
        x_cat: Option<Vec<i64>>,
        x_num: Vec<f64>,
        n_new: usize,
    ) -> PyResult<Vec<Vec<Vec<f64>>>> {
        let num_events = self.weights.num_events;
        let num_durations = self.config.num_durations;
        let eps = self.config.layer_norm_eps;

        Ok(detach_gil(|| {
            let outputs = predict_with_weights(x_cat.as_deref(), &x_num, n_new, &self.weights, eps);

            (0..n_new)
                .into_par_iter()
                .map(|i| {
                    let mut overall_surv = vec![1.0; num_durations + 1];
                    let mut hazards = vec![0.0; num_events * num_durations];
                    for e in 0..num_events {
                        let row = &outputs[e][i * num_durations..(i + 1) * num_durations];
                        for t in 0..num_durations {
                            hazards[e * num_durations + t] = 1.0 / (1.0 + (-row[t]).exp());
                        }
                    }
                    for t in 0..num_durations {
                        let mut total_haz = 0.0;
                        for e in 0..num_events {
                            total_haz += hazards[e * num_durations + t];
                        }
                        overall_surv[t + 1] = overall_surv[t] * (1.0 - total_haz.min(1.0));
                    }

                    let mut event_cifs = Vec::with_capacity(num_events);
                    for e in 0..num_events {
                        let mut cif = Vec::with_capacity(num_durations);
                        let mut cum_inc = 0.0;
                        for t in 0..num_durations {
                            cum_inc += overall_surv[t] * hazards[e * num_durations + t];
                            cif.push(cum_inc);
                        }
                        event_cifs.push(cif);
                    }
                    event_cifs
                })
                .collect()
        }))
    }

    #[getter]
    pub fn get_num_events(&self) -> usize {
        self.weights.num_events
    }

    #[getter]
    pub fn get_num_durations(&self) -> usize {
        self.config.num_durations
    }

    #[getter]
    pub fn get_hidden_size(&self) -> usize {
        self.config.hidden_size
    }

    #[getter]
    pub fn get_num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }
}

#[pyfunction]
#[pyo3(signature = (x_cat, x_num, n_obs, num_cat_features, num_num_features, cat_cardinalities, time, event, config=None))]
pub fn survtrace(
    py: Python<'_>,
    x_cat: Option<Vec<i64>>,
    x_num: Vec<f64>,
    n_obs: usize,
    num_cat_features: usize,
    num_num_features: usize,
    cat_cardinalities: Vec<usize>,
    time: Vec<f64>,
    event: Vec<i32>,
    config: Option<&SurvTraceConfig>,
) -> PyResult<SurvTrace> {
    let cfg = match config.cloned() {
        Some(cfg) => cfg,
        None => SurvTraceConfig::new(
            16, 3, 2, 64, 0.0, 0.1, 5, 1, 8, 0.001, 64, 100, 0.0001, None, None, 0.1, 1e-12,
        )?,
    };

    SurvTrace::fit(
        py,
        x_cat,
        x_num,
        n_obs,
        num_cat_features,
        num_num_features,
        cat_cardinalities,
        time,
        event,
        &cfg,
    )
}
