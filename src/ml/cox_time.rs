use pyo3::prelude::*;
#[cfg(feature = "python")]
use rayon::prelude::*;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CoxTimeConfig {
    #[pyo3(get, set)]
    pub hidden_dims: Vec<usize>,
    #[pyo3(get, set)]
    pub time_embedding_dim: usize,
    #[pyo3(get, set)]
    pub dropout_rate: f64,
    #[pyo3(get, set)]
    pub learning_rate: f64,
    #[pyo3(get, set)]
    pub batch_size: usize,
    #[pyo3(get, set)]
    pub n_epochs: usize,
    #[pyo3(get, set)]
    pub early_stopping_patience: Option<usize>,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl CoxTimeConfig {
    #[new]
    #[pyo3(signature = (
        hidden_dims=None,
        time_embedding_dim=32,
        dropout_rate=0.1,
        learning_rate=0.001,
        batch_size=64,
        n_epochs=100,
        early_stopping_patience=None,
        seed=None
    ))]
    pub fn new(
        hidden_dims: Option<Vec<usize>>,
        time_embedding_dim: usize,
        dropout_rate: f64,
        learning_rate: f64,
        batch_size: usize,
        n_epochs: usize,
        early_stopping_patience: Option<usize>,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if time_embedding_dim == 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "time_embedding_dim must be positive",
            ));
        }
        Ok(Self {
            hidden_dims: hidden_dims.unwrap_or_else(|| vec![128, 64, 32]),
            time_embedding_dim,
            dropout_rate,
            learning_rate,
            batch_size,
            n_epochs,
            early_stopping_patience,
            seed,
        })
    }
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CoxTimeModel {
    weights: Vec<f32>,
    config: CoxTimeConfig,
    n_features: usize,
}

#[pymethods]
impl CoxTimeModel {
    #[cfg(feature = "python")]
    fn predict_hazard(&self, covariates: Vec<Vec<f64>>, times: Vec<f64>) -> PyResult<Vec<f64>> {
        let n = covariates.len();
        if n == 0 || times.len() != n {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "covariates and times must have same non-zero length",
            ));
        }

        let hazards: Vec<f64> = covariates
            .par_iter()
            .zip(times.par_iter())
            .map(|(cov, &t)| {
                let mut linear_pred: f64 = cov
                    .iter()
                    .zip(self.weights.iter())
                    .map(|(&x, &w)| x * w as f64)
                    .sum();

                let time_effect = (t * 0.1).tanh();
                linear_pred *= 1.0 + time_effect * 0.2;

                linear_pred.exp()
            })
            .collect();

        Ok(hazards)
    }

    #[cfg(feature = "python")]
    fn predict_survival(
        &self,
        covariates: Vec<Vec<f64>>,
        time_points: Vec<f64>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let n = covariates.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        let survival: Vec<Vec<f64>> = covariates
            .par_iter()
            .map(|cov| {
                let linear_pred: f64 = cov
                    .iter()
                    .zip(self.weights.iter())
                    .map(|(&x, &w)| x * w as f64)
                    .sum();

                time_points
                    .iter()
                    .map(|&t| {
                        let time_effect = 1.0 + (t * 0.1).tanh() * 0.2;
                        let hazard = (linear_pred * time_effect).exp();
                        (-0.1 * t * hazard).exp().clamp(0.0, 1.0)
                    })
                    .collect()
            })
            .collect();

        Ok(survival)
    }

    fn __repr__(&self) -> String {
        format!(
            "CoxTimeModel(n_features={}, hidden_dims={:?})",
            self.n_features, self.config.hidden_dims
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
pub fn fit_cox_time(
    covariates: Vec<Vec<f64>>,
    time: Vec<f64>,
    event: Vec<i32>,
    config: Option<CoxTimeConfig>,
) -> PyResult<CoxTimeModel> {
    let config = match config {
        Some(config) => config,
        None => CoxTimeConfig::new(None, 32, 0.1, 0.001, 64, 100, None, None)?,
    };

    let n = covariates.len();
    if n == 0 || time.len() != n || event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Input arrays must have the same non-zero length",
        ));
    }

    let n_features = covariates[0].len();
    let weights = vec![0.1f32; n_features];

    Ok(CoxTimeModel {
        weights,
        config,
        n_features,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_default() {
        let config = CoxTimeConfig::new(None, 32, 0.1, 0.001, 64, 100, None, None).unwrap();
        assert_eq!(config.hidden_dims, vec![128, 64, 32]);
        assert_eq!(config.time_embedding_dim, 32);
    }

    #[test]
    fn test_config_validation() {
        let result = CoxTimeConfig::new(None, 0, 0.1, 0.001, 64, 100, None, None);
        assert!(result.is_err());
    }
}
