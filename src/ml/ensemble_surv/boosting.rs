#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ComponentwiseBoostingConfig {
    #[pyo3(get, set)]
    pub n_iterations: usize,
    #[pyo3(get, set)]
    pub learning_rate: f64,
    #[pyo3(get, set)]
    pub early_stopping_rounds: Option<usize>,
    #[pyo3(get, set)]
    pub subsample_ratio: f64,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl ComponentwiseBoostingConfig {
    #[new]
    #[pyo3(signature = (
        n_iterations=100,
        learning_rate=0.1,
        early_stopping_rounds=None,
        subsample_ratio=1.0,
        seed=None
    ))]
    pub fn new(
        n_iterations: usize,
        learning_rate: f64,
        early_stopping_rounds: Option<usize>,
        subsample_ratio: f64,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if learning_rate <= 0.0 || learning_rate > 1.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "learning_rate must be in (0, 1]",
            ));
        }
        if subsample_ratio <= 0.0 || subsample_ratio > 1.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "subsample_ratio must be in (0, 1]",
            ));
        }
        Ok(Self {
            n_iterations,
            learning_rate,
            early_stopping_rounds,
            subsample_ratio,
            seed,
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ComponentwiseBoostingResult {
    #[pyo3(get)]
    pub coefficients: Vec<f64>,
    #[pyo3(get)]
    pub selected_features: Vec<usize>,
    #[pyo3(get)]
    pub iteration_log_likelihood: Vec<f64>,
    #[pyo3(get)]
    pub feature_importance: Vec<f64>,
    #[pyo3(get)]
    pub optimal_iterations: usize,
}

#[pymethods]
impl ComponentwiseBoostingResult {
    fn __repr__(&self) -> String {
        format!(
            "ComponentwiseBoostingResult(n_selected={}, iterations={})",
            self.selected_features
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            self.optimal_iterations
        )
    }

    #[cfg(any(test, feature = "python"))]
    fn predict_risk(&self, covariates: Vec<Vec<f64>>) -> Vec<f64> {
        detach_gil(|| {
            covariates
                .par_iter()
                .map(|x| {
                    x.iter()
                        .zip(self.coefficients.iter())
                        .map(|(&xi, &bi)| xi * bi)
                        .sum::<f64>()
                        .exp()
                })
                .collect()
        })
    }
}

#[inline]
fn eval_boosting_feature_sorted(
    col_sorted: &[f64],
    exp_lp_sorted: &[f64],
    inv_risk_at_event: &[f64],
) -> Option<(f64, f64)> {
    let mut gradient = 0.0;
    let mut hessian = 0.0;
    let mut weighted_sum = 0.0;
    let mut weighted_sq_sum = 0.0;

    for pos in 0..col_sorted.len() {
        let xij = col_sorted[pos];
        let x_ep = xij * exp_lp_sorted[pos];
        weighted_sum += x_ep;
        weighted_sq_sum += x_ep * xij;

        let ir = inv_risk_at_event[pos];
        if ir > 0.0 {
            let mean = weighted_sum * ir;
            gradient += xij - mean;
            hessian += weighted_sq_sum * ir - mean * mean;
        }
    }

    if hessian.abs() > 1e-10 {
        Some((gradient.abs(), gradient / hessian))
    } else {
        None
    }
}

#[inline]
fn eval_boosting_feature_indexed(
    col: &[f64],
    sorted_indices: &[usize],
    exp_lp: &[f64],
    inv_risk_at_event: &[f64],
) -> Option<(f64, f64)> {
    let mut gradient = 0.0;
    let mut hessian = 0.0;
    let mut weighted_sum = 0.0;
    let mut weighted_sq_sum = 0.0;

    for (pos, &i) in sorted_indices.iter().enumerate() {
        let xij = col[i];
        let x_ep = xij * exp_lp[i];
        weighted_sum += x_ep;
        weighted_sq_sum += x_ep * xij;

        let ir = inv_risk_at_event[pos];
        if ir > 0.0 {
            let mean = weighted_sum * ir;
            gradient += xij - mean;
            hessian += weighted_sq_sum * ir - mean * mean;
        }
    }

    if hessian.abs() > 1e-10 {
        Some((gradient.abs(), gradient / hessian))
    } else {
        None
    }
}

#[inline]
fn select_best_boosting_feature(
    x_cols: &[Vec<f64>],
    use_par: bool,
    eval: impl Fn(&[f64]) -> Option<(f64, f64)> + Sync,
) -> (usize, f64) {
    let best = if use_par {
        x_cols
            .par_iter()
            .enumerate()
            .filter_map(|(j, col)| eval(col).map(|(score, update)| (score, j, update)))
            .reduce_with(|a, b| {
                if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) {
                    b
                } else {
                    a
                }
            })
    } else {
        let mut best: Option<(f64, usize, f64)> = None;
        for (j, col) in x_cols.iter().enumerate() {
            if let Some((score, update)) = eval(col)
                && best.is_none_or(|cur| score > cur.0)
            {
                best = Some((score, j, update));
            }
        }
        best
    };
    best.map_or((0, 0.0), |(_, j, u)| (j, u))
}

#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    covariates,
    config
))]
pub fn componentwise_boosting(
    time: Vec<f64>,
    event: Vec<i32>,
    covariates: Vec<Vec<f64>>,
    config: ComponentwiseBoostingConfig,
) -> PyResult<ComponentwiseBoostingResult> {
    let n = time.len();
    if n == 0 || event.len() != n || covariates.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Input arrays must have the same non-zero length",
        ));
    }

    let n_features = if covariates.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Covariates cannot be empty",
        ));
    } else {
        covariates[0].len()
    };

    Ok(detach_gil(|| {
        let seed = config.seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED);
        let mut rng_state = seed;

        let mut sorted_all: Vec<usize> = (0..n).collect();
        sorted_all.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

        let event_sorted: Vec<i32> = sorted_all.iter().map(|&i| event[i]).collect();

        let full_sample = config.subsample_ratio >= 1.0;

        let x_cols: Vec<Vec<f64>> = (0..n_features)
            .into_par_iter()
            .map(|j| {
                if full_sample {
                    sorted_all.iter().map(|&i| covariates[i][j]).collect()
                } else {
                    (0..n).map(|i| covariates[i][j]).collect()
                }
            })
            .collect();

        let mut coefficients: Vec<f64> = vec![0.0; n_features];
        let mut linear_pred: Vec<f64> = vec![0.0; n];
        let mut exp_lp: Vec<f64> = vec![1.0; n];
        let mut inv_risk_at_event: Vec<f64> = vec![0.0; n];
        let mut selected_features = Vec::with_capacity(config.n_iterations);
        let mut iteration_log_likelihood = Vec::with_capacity(config.n_iterations);
        let mut feature_selection_count = vec![0usize; n_features];

        let mut best_ll = f64::NEG_INFINITY;
        let mut rounds_without_improvement = 0;
        let mut optimal_iterations = 0;

        let sample_size = (n as f64 * config.subsample_ratio).ceil() as usize;
        let mut sample_buf: Vec<usize> = Vec::new();
        let use_par = n_features > 1 && n * n_features >= 16_384;

        if full_sample {
            let mut risk_sum = 0.0;
            for pos in 0..n {
                risk_sum += 1.0;
                inv_risk_at_event[pos] = if event_sorted[pos] == 1 {
                    1.0 / risk_sum
                } else {
                    0.0
                };
            }
        }

        for iter in 0..config.n_iterations {
            let (best_feature, best_update) = if full_sample {
                select_best_boosting_feature(&x_cols, use_par, |col| {
                    eval_boosting_feature_sorted(col, &exp_lp, &inv_risk_at_event)
                })
            } else {
                sample_buf.clear();
                sample_buf.extend(0..n);
                lcg64_shuffle_with_state(&mut sample_buf, &mut rng_state);
                sample_buf.truncate(sample_size);
                sample_buf.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

                inv_risk_at_event.resize(sample_buf.len(), 0.0);
                let mut risk_sum = 0.0;
                for (pos, &i) in sample_buf.iter().enumerate() {
                    risk_sum += exp_lp[i];
                    inv_risk_at_event[pos] = if event[i] == 1 { 1.0 / risk_sum } else { 0.0 };
                }

                select_best_boosting_feature(&x_cols, use_par, |col| {
                    eval_boosting_feature_indexed(col, &sample_buf, &exp_lp, &inv_risk_at_event)
                })
            };

            let step = config.learning_rate * best_update;
            coefficients[best_feature] += step;
            selected_features.push(best_feature);
            feature_selection_count[best_feature] += 1;

            let best_col = &x_cols[best_feature];
            let ll = if full_sample {
                let mut ll = 0.0;
                let mut risk_sum = 0.0;
                for pos in 0..n {
                    let lp = linear_pred[pos] + step * best_col[pos];
                    linear_pred[pos] = lp;
                    let ep = lp.exp();
                    exp_lp[pos] = ep;
                    risk_sum += ep;
                    if event_sorted[pos] == 1 {
                        ll += lp - risk_sum.ln();
                        inv_risk_at_event[pos] = 1.0 / risk_sum;
                    } else {
                        inv_risk_at_event[pos] = 0.0;
                    }
                }
                ll
            } else {
                for i in 0..n {
                    let lp = linear_pred[i] + step * best_col[i];
                    linear_pred[i] = lp;
                    exp_lp[i] = lp.exp();
                }
                let mut ll = 0.0;
                let mut risk_sum = 0.0;
                for &i in &sorted_all {
                    risk_sum += exp_lp[i];
                    if event[i] == 1 {
                        ll += linear_pred[i] - risk_sum.ln();
                    }
                }
                ll
            };

            iteration_log_likelihood.push(ll);

            if ll > best_ll {
                best_ll = ll;
                optimal_iterations = iter + 1;
                rounds_without_improvement = 0;
            } else {
                rounds_without_improvement += 1;
            }

            if let Some(patience) = config.early_stopping_rounds
                && rounds_without_improvement >= patience
            {
                break;
            }
        }

        let total_selections: f64 = feature_selection_count.iter().sum::<usize>() as f64;
        let feature_importance: Vec<f64> = if total_selections > 0.0 {
            feature_selection_count
                .iter()
                .map(|&c| c as f64 / total_selections)
                .collect()
        } else {
            vec![0.0; n_features]
        };

        ComponentwiseBoostingResult {
            coefficients,
            selected_features,
            iteration_log_likelihood,
            feature_importance,
            optimal_iterations,
        }
    }))
}
