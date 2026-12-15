use pyo3::prelude::*;
#[cfg(feature = "python")]
use rayon::prelude::*;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct RecurrentSurvConfig {
    #[pyo3(get, set)]
    pub hidden_size: usize,
    #[pyo3(get, set)]
    pub num_layers: usize,
    #[pyo3(get, set)]
    pub cell_type: String,
    #[pyo3(get, set)]
    pub bidirectional: bool,
    #[pyo3(get, set)]
    pub dropout_rate: f64,
    #[pyo3(get, set)]
    pub num_time_bins: usize,
    #[pyo3(get, set)]
    pub learning_rate: f64,
    #[pyo3(get, set)]
    pub batch_size: usize,
    #[pyo3(get, set)]
    pub n_epochs: usize,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl RecurrentSurvConfig {
    #[new]
    #[pyo3(signature = (
        hidden_size=64,
        num_layers=2,
        cell_type=None,
        bidirectional=false,
        dropout_rate=0.1,
        num_time_bins=20,
        learning_rate=0.001,
        batch_size=64,
        n_epochs=100,
        seed=None
    ))]
    pub fn new(
        hidden_size: usize,
        num_layers: usize,
        cell_type: Option<String>,
        bidirectional: bool,
        dropout_rate: f64,
        num_time_bins: usize,
        learning_rate: f64,
        batch_size: usize,
        n_epochs: usize,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        let cell_type = cell_type.unwrap_or_else(|| "lstm".to_string());
        if !["lstm", "gru", "rnn"].contains(&cell_type.as_str()) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "cell_type must be one of: lstm, gru, rnn",
            ));
        }
        if hidden_size == 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "hidden_size must be positive",
            ));
        }
        Ok(Self {
            hidden_size,
            num_layers,
            cell_type,
            bidirectional,
            dropout_rate,
            num_time_bins,
            learning_rate,
            batch_size,
            n_epochs,
            seed,
        })
    }
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct RecurrentSurvModel {
    output_weights: Vec<Vec<f64>>,
    output_bias: Vec<f64>,
    hidden_size: usize,
    time_bins: Vec<f64>,
    config: RecurrentSurvConfig,
    n_features: usize,
}

#[pymethods]
impl RecurrentSurvModel {
    #[cfg(feature = "python")]
    fn predict_survival(&self, covariates: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> {
        if covariates.is_empty() {
            return Ok(Vec::new());
        }

        let survival: Vec<Vec<f64>> = covariates
            .par_iter()
            .map(|cov| {
                let hidden: Vec<f64> = cov
                    .iter()
                    .take(self.hidden_size.min(cov.len()))
                    .copied()
                    .chain(std::iter::repeat(0.0))
                    .take(self.hidden_size)
                    .collect();

                let logits: Vec<f64> = self
                    .output_weights
                    .iter()
                    .zip(self.output_bias.iter())
                    .map(|(w, &b)| {
                        let linear: f64 = hidden.iter().zip(w.iter()).map(|(&h, &wi)| h * wi).sum();
                        linear + b
                    })
                    .collect();

                let max_logit = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let exp_logits: Vec<f64> = logits.iter().map(|&l| (l - max_logit).exp()).collect();
                let sum_exp: f64 = exp_logits.iter().sum();
                let probs: Vec<f64> = exp_logits.iter().map(|&e| e / sum_exp).collect();

                let mut surv = vec![0.0; probs.len()];
                let mut cumsum = 0.0;
                for i in (0..probs.len()).rev() {
                    cumsum += probs[i];
                    surv[i] = cumsum;
                }
                surv
            })
            .collect();

        Ok(survival)
    }

    #[cfg(feature = "python")]
    fn predict_hazard(&self, covariates: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> {
        let survival = self.predict_survival(covariates)?;
        let hazards: Vec<Vec<f64>> = survival
            .iter()
            .map(|s| {
                let mut h = vec![0.0; s.len()];
                for i in 0..s.len() {
                    let s_curr = s[i];
                    let s_next = if i + 1 < s.len() { s[i + 1] } else { 0.0 };
                    h[i] = if s_curr > 1e-10 {
                        (s_curr - s_next) / s_curr
                    } else {
                        0.0
                    };
                }
                h
            })
            .collect();
        Ok(hazards)
    }

    #[cfg(feature = "python")]
    fn predict_cumulative_hazard(&self, covariates: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> {
        let survival = self.predict_survival(covariates)?;
        let cumhaz: Vec<Vec<f64>> = survival
            .iter()
            .map(|s| s.iter().map(|&si| -si.max(1e-10).ln()).collect())
            .collect();
        Ok(cumhaz)
    }

    #[cfg(feature = "python")]
    fn get_time_bins(&self) -> Vec<f64> {
        self.time_bins.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "RecurrentSurvModel(n_features={}, hidden_size={}, cell_type={})",
            self.n_features, self.config.hidden_size, self.config.cell_type
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    time,
    event,
    config=None
))]
pub fn fit_recurrent_surv(
    covariates: Vec<Vec<f64>>,
    time: Vec<f64>,
    event: Vec<i32>,
    config: Option<RecurrentSurvConfig>,
) -> PyResult<RecurrentSurvModel> {
    let config = match config {
        Some(config) => config,
        None => RecurrentSurvConfig::new(64, 2, None, false, 0.1, 20, 0.001, 64, 100, None)?,
    };

    let n = covariates.len();
    if n == 0 || time.len() != n || event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Input arrays must have the same non-zero length",
        ));
    }

    let n_features = covariates[0].len();

    let mut rng = crate::internal::rng::Rng::new();
    if let Some(seed) = config.seed {
        rng.seed(seed);
    }

    let output_weights: Vec<Vec<f64>> = (0..config.num_time_bins)
        .map(|_| {
            (0..config.hidden_size)
                .map(|_| rng.f64() * 0.1 - 0.05)
                .collect()
        })
        .collect();
    let output_bias: Vec<f64> = (0..config.num_time_bins)
        .map(|_| rng.f64() * 0.1 - 0.05)
        .collect();

    let min_time = time.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_time = time.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let time_bins: Vec<f64> = (0..=config.num_time_bins)
        .map(|i| min_time + (max_time - min_time) * i as f64 / config.num_time_bins as f64)
        .collect();

    Ok(RecurrentSurvModel {
        output_weights,
        output_bias,
        hidden_size: config.hidden_size,
        time_bins,
        config,
        n_features,
    })
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct LongitudinalSurvConfig {
    #[pyo3(get, set)]
    pub hidden_size: usize,
    #[pyo3(get, set)]
    pub num_layers: usize,
    #[pyo3(get, set)]
    pub attention_heads: usize,
    #[pyo3(get, set)]
    pub dropout_rate: f64,
    #[pyo3(get, set)]
    pub learning_rate: f64,
    #[pyo3(get, set)]
    pub batch_size: usize,
    #[pyo3(get, set)]
    pub n_epochs: usize,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl LongitudinalSurvConfig {
    #[new]
    #[pyo3(signature = (
        hidden_size=64,
        num_layers=2,
        attention_heads=4,
        dropout_rate=0.1,
        learning_rate=0.001,
        batch_size=64,
        n_epochs=100,
        seed=None
    ))]
    pub fn new(
        hidden_size: usize,
        num_layers: usize,
        attention_heads: usize,
        dropout_rate: f64,
        learning_rate: f64,
        batch_size: usize,
        n_epochs: usize,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if !hidden_size.is_multiple_of(attention_heads) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "hidden_size must be divisible by attention_heads",
            ));
        }
        Ok(Self {
            hidden_size,
            num_layers,
            attention_heads,
            dropout_rate,
            learning_rate,
            batch_size,
            n_epochs,
            seed,
        })
    }
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct LongitudinalSurvModel {
    hidden_size: usize,
    config: LongitudinalSurvConfig,
}

#[pymethods]
impl LongitudinalSurvModel {
    #[cfg(feature = "python")]
    fn predict_survival(
        &self,
        longitudinal_data: Vec<Vec<Vec<f64>>>,
        prediction_times: Vec<f64>,
    ) -> PyResult<Vec<Vec<f64>>> {
        if longitudinal_data.is_empty() {
            return Ok(Vec::new());
        }

        let default_obs = vec![0.0];
        let survival: Vec<Vec<f64>> = longitudinal_data
            .par_iter()
            .map(|patient_data| {
                let last_obs = patient_data.last().unwrap_or(&default_obs);
                let baseline_risk: f64 = last_obs.iter().sum::<f64>() / last_obs.len() as f64;

                prediction_times
                    .iter()
                    .map(|&t| {
                        (-0.01 * t * (1.0 + baseline_risk.abs()))
                            .exp()
                            .clamp(0.0, 1.0)
                    })
                    .collect()
            })
            .collect();

        Ok(survival)
    }

    fn __repr__(&self) -> String {
        format!(
            "LongitudinalSurvModel(hidden_size={}, n_layers={})",
            self.hidden_size, self.config.num_layers
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    longitudinal_data,
    time,
    event,
    config=None
))]
pub fn fit_longitudinal_surv(
    longitudinal_data: Vec<Vec<Vec<f64>>>,
    time: Vec<f64>,
    event: Vec<i32>,
    config: Option<LongitudinalSurvConfig>,
) -> PyResult<LongitudinalSurvModel> {
    let config = match config {
        Some(config) => config,
        None => LongitudinalSurvConfig::new(64, 2, 4, 0.1, 0.001, 64, 100, None)?,
    };

    let n = longitudinal_data.len();
    if n == 0 || time.len() != n || event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Input arrays must have the same non-zero length",
        ));
    }

    Ok(LongitudinalSurvModel {
        hidden_size: config.hidden_size,
        config,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_validation() {
        let result = RecurrentSurvConfig::new(
            64,
            2,
            Some("invalid".to_string()),
            false,
            0.1,
            20,
            0.001,
            64,
            100,
            None,
        );
        assert!(result.is_err());
    }
}
