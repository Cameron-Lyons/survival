#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct StackingConfig {
    #[pyo3(get, set)]
    pub n_folds: usize,
    #[pyo3(get, set)]
    pub meta_model: String,
    #[pyo3(get, set)]
    pub use_probabilities: bool,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl StackingConfig {
    #[new]
    #[pyo3(signature = (
        n_folds=5,
        meta_model="cox",
        use_probabilities=true,
        seed=None
    ))]
    pub fn new(
        n_folds: usize,
        meta_model: &str,
        use_probabilities: bool,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if n_folds < 2 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "n_folds must be at least 2",
            ));
        }
        Ok(Self {
            n_folds,
            meta_model: meta_model.to_string(),
            use_probabilities,
            seed,
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct StackingResult {
    #[pyo3(get)]
    pub meta_coefficients: Vec<f64>,
    #[pyo3(get)]
    pub stacked_predictions: Vec<f64>,
    #[pyo3(get)]
    pub c_index: f64,
    #[pyo3(get)]
    pub base_model_importance: Vec<f64>,
}

#[pymethods]
impl StackingResult {
    fn __repr__(&self) -> String {
        format!(
            "StackingResult(n_base_models={}, C-index={:.4})",
            self.meta_coefficients.len(),
            self.c_index
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    base_predictions,
    config
))]
pub fn stacking_survival(
    time: Vec<f64>,
    event: Vec<i32>,
    base_predictions: Vec<Vec<f64>>,
    config: StackingConfig,
) -> PyResult<StackingResult> {
    let n = time.len();
    let n_models = base_predictions.len();

    if n == 0 || event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and event must have the same non-zero length",
        ));
    }
    if n_models == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Must provide at least one base model",
        ));
    }

    Ok(detach_gil(|| {
        let seed = config.seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED);
        let folds = create_cv_folds(n, config.n_folds, seed);
        let oof_predictions = compute_oof_scaled_predictions(&base_predictions, &folds, n);

        let meta_coefficients = fit_base_cox_cols(&time, &event, &oof_predictions, 0.01, 100);

        let mut stacked_predictions = vec![0.0; n];
        for (m, &b) in meta_coefficients.iter().enumerate() {
            if b != 0.0 {
                let col = &oof_predictions[m];
                for (dst, &x) in stacked_predictions.iter_mut().zip(col.iter()) {
                    *dst += x * b;
                }
            }
        }
        for v in &mut stacked_predictions {
            *v = v.exp();
        }

        let c_index = compute_c_index(&time, &event, &stacked_predictions);

        let total_abs: f64 = meta_coefficients.iter().map(|&c| c.abs()).sum();
        let base_model_importance: Vec<f64> = if total_abs > 0.0 {
            meta_coefficients
                .iter()
                .map(|&c| c.abs() / total_abs)
                .collect()
        } else {
            vec![1.0 / n_models as f64; n_models]
        };

        StackingResult {
            meta_coefficients,
            stacked_predictions,
            c_index,
            base_model_importance,
        }
    }))
}
