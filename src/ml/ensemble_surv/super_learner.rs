#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]

pub struct SuperLearnerConfig {
    #[pyo3(get, set)]
    pub n_folds: usize,
    #[pyo3(get, set)]
    pub meta_learner: String,
    #[pyo3(get, set)]
    pub include_original_features: bool,
    #[pyo3(get, set)]
    pub optimize_weights: bool,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl SuperLearnerConfig {
    #[new]
    #[pyo3(signature = (
        n_folds=5,
        meta_learner="nnls",
        include_original_features=false,
        optimize_weights=true,
        seed=None
    ))]
    pub fn new(
        n_folds: usize,
        meta_learner: &str,
        include_original_features: bool,
        optimize_weights: bool,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if n_folds < 2 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "n_folds must be at least 2",
            ));
        }
        Ok(Self {
            n_folds,
            meta_learner: meta_learner.to_string(),
            include_original_features,
            optimize_weights,
            seed,
        })
    }
}

fn create_cv_folds(n: usize, n_folds: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut indices: Vec<usize> = (0..n).collect();
    let mut rng_state = seed;
    lcg64_shuffle_with_state(&mut indices, &mut rng_state);

    let fold_size = n / n_folds;
    let mut folds = Vec::with_capacity(n_folds);

    for i in 0..n_folds {
        let start = i * fold_size;
        let end = if i == n_folds - 1 {
            n
        } else {
            (i + 1) * fold_size
        };
        folds.push(indices[start..end].to_vec());
    }

    folds
}

fn fit_base_cox_cols(
    time: &[f64],
    event: &[i32],
    feature_cols: &[Vec<f64>],
    learning_rate: f64,
    n_iter: usize,
) -> Vec<f64> {
    let n = time.len();
    let n_features = feature_cols.len();
    if n == 0 || n_features == 0 {
        return vec![0.0; n_features];
    }

    let mut coefficients = vec![0.0; n_features];

    let mut sorted_indices: Vec<usize> = (0..n).collect();
    sorted_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let event_sorted: Vec<i32> = sorted_indices.iter().map(|&i| event[i]).collect();
    let cols_sorted: Vec<Vec<f64>> = feature_cols
        .iter()
        .map(|col| sorted_indices.iter().map(|&i| col[i]).collect())
        .collect();

    let mut linear_pred = vec![0.0; n];
    let mut exp_lp = vec![0.0; n];
    let mut inv_risk = vec![0.0; n];
    let step_scale = learning_rate / n as f64;

    for _ in 0..n_iter {
        linear_pred.fill(0.0);
        for (j, &b) in coefficients.iter().enumerate() {
            if b != 0.0 {
                let col = &cols_sorted[j];
                for (lp, &x) in linear_pred.iter_mut().zip(col.iter()) {
                    *lp += x * b;
                }
            }
        }

        let mut risk_sum = 0.0;
        for pos in 0..n {
            let ep = linear_pred[pos].exp();
            exp_lp[pos] = ep;
            risk_sum += ep;
            inv_risk[pos] = if event_sorted[pos] == 1 {
                1.0 / risk_sum
            } else {
                0.0
            };
        }

        for (j, col) in cols_sorted.iter().enumerate() {
            let mut weighted_sum = 0.0;
            let mut grad = 0.0;
            for pos in 0..n {
                let xij = col[pos];
                weighted_sum += xij * exp_lp[pos];
                let ir = inv_risk[pos];
                if ir > 0.0 {
                    grad += xij - weighted_sum * ir;
                }
            }
            coefficients[j] += step_scale * grad;
        }
    }

    coefficients
}

fn nnls_weights(predictions: &[Vec<f64>], outcomes: &[f64], n_models: usize) -> Vec<f64> {
    let n = outcomes.len();
    let mut weights = vec![1.0 / n_models as f64; n_models];
    if n == 0 || n_models == 0 {
        return weights;
    }

    let scale = 2.0 / n as f64;
    let mut gram = vec![0.0; n_models * n_models];
    let mut rhs = vec![0.0; n_models];

    for a in 0..n_models {
        let pa = &predictions[a];
        let mut r = 0.0;
        for i in 0..n {
            r += pa[i] * outcomes[i];
        }
        rhs[a] = scale * r;
        for b in a..n_models {
            let pb = &predictions[b];
            let mut dot = 0.0;
            for i in 0..n {
                dot += pa[i] * pb[i];
            }
            let val = scale * dot;
            gram[a * n_models + b] = val;
            gram[b * n_models + a] = val;
        }
    }

    let mut gradient = vec![0.0; n_models];
    for _ in 0..100 {
        for m in 0..n_models {
            let row = &gram[m * n_models..(m + 1) * n_models];
            let dot: f64 = row.iter().zip(weights.iter()).map(|(&g, &w)| g * w).sum();
            gradient[m] = dot - rhs[m];
        }

        for (w, &g) in weights.iter_mut().zip(gradient.iter()) {
            *w = (*w - 0.01 * g).max(0.0);
        }

        let sum: f64 = weights.iter().sum();
        if sum > 0.0 {
            let inv_sum = 1.0 / sum;
            for w in &mut weights {
                *w *= inv_sum;
            }
        }
    }

    weights
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SuperLearnerResult {
    #[pyo3(get)]
    pub weights: Vec<f64>,
    #[pyo3(get)]
    pub cv_risks: Vec<f64>,
    #[pyo3(get)]
    pub model_names: Vec<String>,
    #[pyo3(get)]
    pub ensemble_c_index: f64,
    #[pyo3(get)]
    pub individual_c_indices: Vec<f64>,
}

#[pymethods]
impl SuperLearnerResult {
    fn __repr__(&self) -> String {
        format!(
            "SuperLearnerResult(n_models={}, C-index={:.4})",
            self.weights.len(),
            self.ensemble_c_index
        )
    }

    #[cfg(feature = "python")]
    fn best_model(&self) -> (String, f64) {
        let (idx, &max_c) = self
            .individual_c_indices
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap_or((0, &0.0));
        (self.model_names[idx].clone(), max_c)
    }
}

fn compute_oof_scaled_predictions(
    base_predictions: &[Vec<f64>],
    folds: &[Vec<usize>],
    n: usize,
) -> Vec<Vec<f64>> {
    let n_models = base_predictions.len();
    let mut oof_predictions: Vec<Vec<f64>> = vec![vec![0.0; n]; n_models];
    let mut is_test = vec![false; n];

    for test_indices in folds {
        is_test.fill(false);
        for &idx in test_indices {
            is_test[idx] = true;
        }
        let n_train = n - test_indices.len();
        let is_test_ref: &[bool] = &is_test;

        oof_predictions
            .par_iter_mut()
            .enumerate()
            .for_each(|(m, model_oof)| {
                let preds_m = &base_predictions[m];
                let train_sum: f64 = preds_m
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| !is_test_ref[i])
                    .map(|(_, &v)| v)
                    .sum();
                let scale = if n_train == 0 {
                    1.0
                } else {
                    train_sum / n_train as f64
                };
                let inv_scale = 1.0 / scale.max(1e-10);
                for &test_i in test_indices {
                    model_oof[test_i] = preds_m[test_i] * inv_scale;
                }
            });
    }

    oof_predictions
}

fn blend_weighted_predictions(predictions: &[Vec<f64>], weights: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .into_par_iter()
        .map(|i| {
            weights
                .iter()
                .zip(predictions.iter())
                .map(|(&w, p)| w * p[i])
                .sum()
        })
        .collect()
}

fn compute_c_index(time: &[f64], event: &[i32], risk: &[f64]) -> f64 {
    concordance_index_with_horizon(risk, time, event, None)
}

#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    covariates,
    base_learner_predictions,
    model_names,
    config
))]
pub fn super_learner_survival(
    time: Vec<f64>,
    event: Vec<i32>,
    covariates: Vec<Vec<f64>>,
    base_learner_predictions: Vec<Vec<f64>>,
    model_names: Vec<String>,
    config: SuperLearnerConfig,
) -> PyResult<SuperLearnerResult> {
    let n = time.len();
    let n_models = base_learner_predictions.len();

    if n == 0 || event.len() != n || covariates.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Input arrays must have the same non-zero length",
        ));
    }
    if n_models == 0 || model_names.len() != n_models {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Must provide predictions from at least one model",
        ));
    }

    Ok(detach_gil(|| {
        let seed = config.seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED);
        let folds = create_cv_folds(n, config.n_folds, seed);
        let cv_predictions = compute_oof_scaled_predictions(&base_learner_predictions, &folds, n);

        let outcomes: Vec<f64> = event.iter().map(|&e| e as f64).collect();
        let weights = if config.optimize_weights {
            nnls_weights(&cv_predictions, &outcomes, n_models)
        } else {
            vec![1.0 / n_models as f64; n_models]
        };

        let ensemble_risk = blend_weighted_predictions(&base_learner_predictions, &weights, n);

        let ensemble_c_index = compute_c_index(&time, &event, &ensemble_risk);

        let individual_c_indices: Vec<f64> = base_learner_predictions
            .par_iter()
            .map(|preds| compute_c_index(&time, &event, preds))
            .collect();

        let cv_risks: Vec<f64> = (0..n_models)
            .into_par_iter()
            .map(|m| {
                cv_predictions[m]
                    .iter()
                    .zip(outcomes.iter())
                    .map(|(&p, &o)| (p - o).powi(2))
                    .sum::<f64>()
                    / n as f64
            })
            .collect();

        SuperLearnerResult {
            weights,
            cv_risks,
            model_names,
            ensemble_c_index,
            individual_c_indices,
        }
    }))
}
