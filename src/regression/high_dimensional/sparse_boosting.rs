#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SparseBoostingConfig {
    #[pyo3(get, set)]
    pub n_iterations: usize,
    #[pyo3(get, set)]
    pub learning_rate: f64,
    #[pyo3(get, set)]
    pub subsample_ratio: f64,
    #[pyo3(get, set)]
    pub early_stopping_rounds: usize,
    #[pyo3(get, set)]
    pub l1_penalty: f64,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl SparseBoostingConfig {
    #[new]
    #[pyo3(signature = (n_iterations=100, learning_rate=0.1, subsample_ratio=0.8, early_stopping_rounds=10, l1_penalty=0.0, seed=None))]
    pub fn new(
        n_iterations: usize,
        learning_rate: f64,
        subsample_ratio: f64,
        early_stopping_rounds: usize,
        l1_penalty: f64,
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
        Ok(SparseBoostingConfig {
            n_iterations,
            learning_rate,
            subsample_ratio,
            early_stopping_rounds,
            l1_penalty,
            seed,
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SparseBoostingResult {
    #[pyo3(get)]
    pub coefficients: Vec<f64>,
    #[pyo3(get)]
    pub selected_features: Vec<usize>,
    #[pyo3(get)]
    pub feature_importance: Vec<f64>,
    #[pyo3(get)]
    pub iteration_scores: Vec<f64>,
    #[pyo3(get)]
    pub best_iteration: usize,
    #[pyo3(get)]
    pub n_selected: usize,
}

#[pyfunction]
#[pyo3(signature = (time, event, covariates, config))]
pub fn sparse_boosting_cox(
    time: Vec<f64>,
    event: Vec<i32>,
    covariates: Vec<f64>,
    config: &SparseBoostingConfig,
) -> PyResult<SparseBoostingResult> {
    let n = time.len();
    if n == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and event must not be empty",
        ));
    }
    if event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and event must have same length",
        ));
    }

    let p = if covariates.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates cannot be empty",
        ));
    } else if !covariates.len().is_multiple_of(n) {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates length must be divisible by number of observations",
        ));
    } else {
        covariates.len() / n
    };
    if p == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "number of covariates must be positive",
        ));
    }

    let config_cloned = config.clone();
    detach_high_dim(move || {
        sparse_boosting_cox_core(&time, &event, &covariates, &config_cloned, n, p)
    })
}

fn sparse_boosting_cox_core(
    time: &[f64],
    event: &[i32],
    covariates: &[f64],
    config: &SparseBoostingConfig,
    n: usize,
    p: usize,
) -> PyResult<SparseBoostingResult> {
    let mut rng = crate::internal::rng::Rng::new();
    if let Some(seed) = config.seed {
        rng.seed(seed);
    }

    let mut beta = vec![0.0; p];
    let mut feature_selection_count = vec![0usize; p];
    let mut iteration_scores = Vec::with_capacity(config.n_iterations);
    let mut best_score = f64::NEG_INFINITY;
    let mut best_iteration = 0;
    let mut no_improvement_count = 0;

    let mut sorted_indices: Vec<usize> = (0..n).collect();
    sorted_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let sample_size = ((n as f64 * config.subsample_ratio) as usize).min(n);
    let mut sample_pool: Vec<usize> = Vec::with_capacity(n);
    let mut in_sample = vec![false; n];
    let mut sampled_sorted: Vec<usize> = Vec::with_capacity(sample_size);
    let mut risk_sums: Vec<f64> = Vec::with_capacity(sample_size);
    let mut row_coeffs = vec![0.0; n];
    let mut gradients = vec![0.0; p];

    let mut raw_eta = vec![0.0; n];
    let mut exp_eta = vec![1.0; n];
    let mut current_score =
        compute_partial_likelihood_sorted(&sorted_indices, event, &raw_eta, &exp_eta);

    const PARALLEL_GEMV_THRESHOLD: usize = 262_144;

    for iter in 0..config.n_iterations {
        sample_pool.clear();
        sample_pool.extend(0..n);
        for i in 0..sample_size {
            let j = i + rng.usize(0..(n - i));
            sample_pool.swap(i, j);
        }

        in_sample.fill(false);
        for &idx in &sample_pool[..sample_size] {
            in_sample[idx] = true;
        }

        sampled_sorted.clear();
        risk_sums.clear();
        let mut running_risk = 0.0;
        for &i in &sorted_indices {
            if !in_sample[i] {
                continue;
            }
            running_risk += exp_eta[i];
            sampled_sorted.push(i);
            risk_sums.push(running_risk);
        }

        row_coeffs.fill(0.0);
        let mut cum_inv_risk = 0.0;
        for pos in (0..sampled_sorted.len()).rev() {
            let idx = sampled_sorted[pos];
            let r = risk_sums[pos];
            let is_ev = event[idx] == 1 && r > 0.0;
            if is_ev {
                cum_inv_risk += 1.0 / r;
            }
            row_coeffs[idx] = f64::from(u8::from(is_ev)) - exp_eta[idx] * cum_inv_risk;
        }

        let accumulate_gemv = |x_chunk: &[f64], c_chunk: &[f64], out: &mut [f64]| {
            for (row, &coeff) in x_chunk.chunks_exact(p).zip(c_chunk.iter()) {
                if coeff == 0.0 {
                    continue;
                }
                for (g, &xval) in out.iter_mut().zip(row.iter()) {
                    *g += coeff * xval;
                }
            }
        };

        gradients.fill(0.0);
        if n * p >= PARALLEL_GEMV_THRESHOLD {
            let chunk_rows = n.div_ceil(rayon::current_num_threads().max(1)).max(64);
            let partials: Vec<Vec<f64>> = covariates
                .par_chunks(chunk_rows * p)
                .zip(row_coeffs.par_chunks(chunk_rows))
                .map(|(x_chunk, c_chunk)| {
                    let mut local = vec![0.0; p];
                    accumulate_gemv(x_chunk, c_chunk, &mut local);
                    local
                })
                .collect();
            for local in partials {
                for (g, v) in gradients.iter_mut().zip(local) {
                    *g += v;
                }
            }
        } else {
            accumulate_gemv(covariates, &row_coeffs, &mut gradients);
        }

        let Some((best_j, best_grad)) = gradients
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .map(|(j, &g)| (j, g))
        else {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "internal error: unable to select gradient",
            ));
        };

        let update = config.learning_rate
            * best_grad.signum()
            * (best_grad.abs() - config.l1_penalty).max(0.0);

        let old_beta = beta[best_j];
        if update.abs() > crate::constants::DIVISION_FLOOR {
            beta[best_j] = (beta[best_j] + update).clamp(-10.0, 10.0);
            feature_selection_count[best_j] += 1;
        }
        let delta = beta[best_j] - old_beta;
        if delta != 0.0 {
            for i in 0..n {
                raw_eta[i] += covariates[i * p + best_j] * delta;
                exp_eta[i] = raw_eta[i].clamp(-700.0, 700.0).exp();
            }
            current_score =
                compute_partial_likelihood_sorted(&sorted_indices, event, &raw_eta, &exp_eta);
        }

        iteration_scores.push(current_score);

        if current_score > best_score {
            best_score = current_score;
            best_iteration = iter;
            no_improvement_count = 0;
        } else {
            no_improvement_count += 1;
        }

        if no_improvement_count >= config.early_stopping_rounds {
            break;
        }
    }

    let selected_features: Vec<usize> = (0..p)
        .filter(|&j| beta[j].abs() > crate::constants::DIVISION_FLOOR)
        .collect();

    let total_selections: usize = feature_selection_count.iter().sum();
    let feature_importance: Vec<f64> = feature_selection_count
        .iter()
        .map(|&c| c as f64 / total_selections.max(1) as f64)
        .collect();

    Ok(SparseBoostingResult {
        coefficients: beta,
        selected_features: selected_features.clone(),
        feature_importance,
        iteration_scores,
        best_iteration,
        n_selected: selected_features.len(),
    })
}

fn compute_partial_likelihood_sorted(
    sorted_indices: &[usize],
    event: &[i32],
    raw_eta: &[f64],
    exp_eta: &[f64],
) -> f64 {
    let mut log_lik = 0.0;
    let mut risk_sum = 0.0;

    for &i in sorted_indices {
        risk_sum += exp_eta[i];
        if event[i] == 1 && risk_sum > 0.0 {
            log_lik += raw_eta[i].clamp(-700.0, 700.0) - risk_sum.ln();
        }
    }

    log_lik
}
