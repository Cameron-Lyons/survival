#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct DeepSurv {
    weights: StoredWeights,
    hidden_layers: Vec<usize>,
    activation: Activation,
    #[pyo3(get)]
    pub baseline_hazard: Vec<f64>,
    #[pyo3(get)]
    pub unique_times: Vec<f64>,
    #[pyo3(get)]
    pub train_loss: Vec<f64>,
    #[pyo3(get)]
    pub val_loss: Vec<f64>,
    n_vars: usize,
}

#[pymethods]
impl DeepSurv {
    #[staticmethod]
    #[pyo3(signature = (x, n_obs, n_vars, time, status, config))]
    pub fn fit(
        py: Python<'_>,
        x: Vec<f64>,
        n_obs: usize,
        n_vars: usize,
        time: Vec<f64>,
        status: Vec<i32>,
        config: &DeepSurvConfig,
    ) -> PyResult<Self> {
        validate_training_shape(x.len(), n_obs, n_vars, time.len(), status.len())?;
        ensure_positive_usize("n_vars", n_vars)?;
        config.validate()?;
        config.validate_network_shape(n_obs, n_vars)?;
        validate_deep_training_values(&x, &time, &status)?;

        let config = config.clone();
        Ok(py.detach(move || fit_deep_surv_inner(&x, n_obs, n_vars, &time, &status, &config)))
    }

    #[pyo3(signature = (x_new, n_new))]
    pub fn predict_risk(&self, x_new: Vec<f64>, n_new: usize) -> PyResult<Vec<f64>> {
        validate_prediction_input(&x_new, n_new, self.n_vars)?;

        Ok(detach_gil(|| {
            predict_with_weights(&x_new, n_new, self.n_vars, &self.weights, self.activation)
        }))
    }

    #[pyo3(signature = (x_new, n_new))]
    pub fn predict_survival(&self, x_new: Vec<f64>, n_new: usize) -> PyResult<Vec<Vec<f64>>> {
        validate_prediction_input(&x_new, n_new, self.n_vars)?;

        Ok(detach_gil(|| {
            let risk_scores =
                predict_with_weights(&x_new, n_new, self.n_vars, &self.weights, self.activation);
            risk_scores
                .par_iter()
                .map(|&risk| {
                    let neg_exp_risk = -risk.exp();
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
            let risk_scores =
                predict_with_weights(&x_new, n_new, self.n_vars, &self.weights, self.activation);
            risk_scores
                .par_iter()
                .map(|&risk| {
                    let exp_risk = risk.exp();
                    self.baseline_hazard.iter().map(|&h| h * exp_risk).collect()
                })
                .collect()
        }))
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
            let risk_scores =
                predict_with_weights(&x_new, n_new, self.n_vars, &self.weights, self.activation);
            risk_scores
                .par_iter()
                .map(|&risk| {
                    let neg_exp_risk = -risk.exp();
                    for i in 0..n_times {
                        if (self.baseline_hazard[i] * neg_exp_risk).exp() <= percentile {
                            return Some(self.unique_times[i]);
                        }
                    }
                    None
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

    #[getter]
    pub fn get_n_features(&self) -> usize {
        self.n_vars
    }

    #[getter]
    pub fn get_hidden_layers(&self) -> Vec<usize> {
        self.hidden_layers.clone()
    }
}

#[pyfunction]
#[pyo3(signature = (x, n_obs, n_vars, time, status, config=None))]
pub fn deep_surv(
    py: Python<'_>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    time: Vec<f64>,
    status: Vec<i32>,
    config: Option<&DeepSurvConfig>,
) -> PyResult<DeepSurv> {
    let cfg = match config.cloned() {
        Some(cfg) => cfg,
        None => DeepSurvConfig::new(
            None,
            Activation::SELU,
            0.2,
            0.001,
            256,
            100,
            0.0001,
            None,
            None,
            0.1,
        )?,
    };

    DeepSurv::fit(py, x, n_obs, n_vars, time, status, &cfg)
}
