const NORMAL_CI_Z_SCORE: f64 = crate::constants::Z_SCORE_95;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct MCDropoutConfig {
    #[pyo3(get, set)]
    pub n_samples: usize,
    #[pyo3(get, set)]
    pub dropout_rate: f64,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl MCDropoutConfig {
    #[new]
    #[pyo3(signature = (n_samples=100, dropout_rate=0.1, seed=None))]
    pub fn new(n_samples: usize, dropout_rate: f64, seed: Option<u64>) -> PyResult<Self> {
        if n_samples == 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "n_samples must be positive",
            ));
        }
        if !dropout_rate.is_finite() || !(0.0..1.0).contains(&dropout_rate) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "dropout_rate must be in [0, 1)",
            ));
        }
        Ok(Self {
            n_samples,
            dropout_rate,
            seed,
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct UncertaintyResult {
    #[pyo3(get)]
    pub mean_prediction: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub std_prediction: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub lower_ci: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub upper_ci: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub epistemic_uncertainty: Vec<f64>,
    #[pyo3(get)]
    pub aleatoric_uncertainty: Vec<f64>,
}

#[pymethods]
impl UncertaintyResult {
    fn __repr__(&self) -> String {
        format!(
            "UncertaintyResult(n_samples={}, n_times={})",
            self.mean_prediction.len(),
            self.mean_prediction.first().map(|p| p.len()).unwrap_or(0)
        )
    }

    #[cfg(any(test, feature = "python"))]
    fn total_uncertainty(&self) -> Vec<f64> {
        self.epistemic_uncertainty
            .iter()
            .zip(self.aleatoric_uncertainty.iter())
            .map(|(&e, &a)| (e.powi(2) + a.powi(2)).sqrt())
            .collect()
    }
}

fn validate_probability_prediction_cube(
    predictions: &[Vec<Vec<f64>>],
) -> PyResult<(usize, usize, usize)> {
    let shape = validate_prediction_cube(predictions, "predictions")?;
    for (model_idx, model) in predictions.iter().enumerate() {
        for (obs_idx, row) in model.iter().enumerate() {
            for (time_idx, &value) in row.iter().enumerate() {
                if !(0.0..=1.0).contains(&value) {
                    return Err(uncertainty_value_error(format!(
                        "predictions must contain probabilities between 0 and 1; got {value} at model {model_idx}, observation {obs_idx}, time {time_idx}"
                    )));
                }
            }
        }
    }
    Ok(shape)
}

#[pyfunction]
#[pyo3(signature = (predictions,))]
pub fn mc_dropout_uncertainty(predictions: Vec<Vec<Vec<f64>>>) -> PyResult<UncertaintyResult> {
    let (n_samples, n_obs, n_times) = validate_probability_prediction_cube(&predictions)?;

    let inv_samples = 1.0 / n_samples as f64;
    let inv_times = 1.0 / n_times as f64;

    type ObsDropoutStats = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64);
    let per_obs: Vec<ObsDropoutStats> = (0..n_obs)
        .into_par_iter()
        .map(|i| {
            let mut mean_row = vec![0.0; n_times];
            let mut std_row = vec![0.0; n_times];
            let mut lower_row = vec![0.0; n_times];
            let mut upper_row = vec![0.0; n_times];

            for p in &predictions {
                let src = &p[i];
                for t in 0..n_times {
                    mean_row[t] += src[t];
                }
            }
            for m in &mut mean_row {
                *m *= inv_samples;
            }
            for p in &predictions {
                let src = &p[i];
                for t in 0..n_times {
                    let diff = src[t] - mean_row[t];
                    std_row[t] += diff * diff;
                }
            }

            let mut epistemic_sum = 0.0;
            let mut aleatoric_sum = 0.0;
            for t in 0..n_times {
                let m = mean_row[t];
                let s = (std_row[t] * inv_samples).sqrt();
                std_row[t] = s;
                lower_row[t] = (m - NORMAL_CI_Z_SCORE * s).clamp(0.0, 1.0);
                upper_row[t] = (m + NORMAL_CI_Z_SCORE * s).clamp(0.0, 1.0);
                epistemic_sum += s;
                aleatoric_sum += m * (1.0 - m);
            }

            (
                mean_row,
                std_row,
                lower_row,
                upper_row,
                epistemic_sum * inv_times,
                (aleatoric_sum * inv_times).sqrt(),
            )
        })
        .collect();

    let mut mean_prediction = Vec::with_capacity(n_obs);
    let mut std_prediction = Vec::with_capacity(n_obs);
    let mut lower_ci = Vec::with_capacity(n_obs);
    let mut upper_ci = Vec::with_capacity(n_obs);
    let mut epistemic_uncertainty = Vec::with_capacity(n_obs);
    let mut aleatoric_uncertainty = Vec::with_capacity(n_obs);
    for (m, s, l, u, ep, al) in per_obs {
        mean_prediction.push(m);
        std_prediction.push(s);
        lower_ci.push(l);
        upper_ci.push(u);
        epistemic_uncertainty.push(ep);
        aleatoric_uncertainty.push(al);
    }

    Ok(UncertaintyResult {
        mean_prediction,
        std_prediction,
        lower_ci,
        upper_ci,
        epistemic_uncertainty,
        aleatoric_uncertainty,
    })
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct EnsembleUncertaintyResult {
    #[pyo3(get)]
    pub mean_prediction: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub std_prediction: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub model_disagreement: Vec<f64>,
    #[pyo3(get)]
    pub prediction_intervals: Vec<Vec<(f64, f64)>>,
}

#[pymethods]
impl EnsembleUncertaintyResult {
    fn __repr__(&self) -> String {
        format!(
            "EnsembleUncertaintyResult(n_samples={})",
            self.mean_prediction.len()
        )
    }
}
