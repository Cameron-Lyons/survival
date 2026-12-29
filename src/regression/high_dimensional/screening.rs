#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SISConfig {
    #[pyo3(get, set)]
    pub n_select: usize,
    #[pyo3(get, set)]
    pub iterative: bool,
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub threshold: f64,
}

#[pymethods]
impl SISConfig {
    #[new]
    #[pyo3(signature = (n_select=None, iterative=false, max_iter=5, threshold=0.0))]
    pub fn new(
        n_select: Option<usize>,
        iterative: bool,
        max_iter: usize,
        threshold: f64,
    ) -> PyResult<Self> {
        Ok(SISConfig {
            n_select: n_select.unwrap_or(0),
            iterative,
            max_iter,
            threshold,
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SISResult {
    #[pyo3(get)]
    pub selected_features: Vec<usize>,
    #[pyo3(get)]
    pub marginal_scores: Vec<f64>,
    #[pyo3(get)]
    pub ranking: Vec<usize>,
    #[pyo3(get)]
    pub n_selected: usize,
    #[pyo3(get)]
    pub iteration_selections: Vec<Vec<usize>>,
}

#[pyfunction]
#[pyo3(signature = (time, event, covariates, config))]
pub fn sis_cox(
    time: Vec<f64>,
    event: Vec<i32>,
    covariates: Vec<f64>,
    config: &SISConfig,
) -> PyResult<SISResult> {
    let n = time.len();
    if event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and event must have same length",
        ));
    }

    let p = if covariates.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates cannot be empty",
        ));
    } else {
        covariates.len() / n
    };

    let config_cloned = config.clone();
    Ok(detach_high_dim(move || {
        sis_cox_core(&time, &event, &covariates, &config_cloned, n, p)
    }))
}

fn sis_cox_core(
    time: &[f64],
    event: &[i32],
    covariates: &[f64],
    config: &SISConfig,
    n: usize,
    p: usize,
) -> SISResult {
    let n_select = if config.n_select > 0 {
        config.n_select.min(p)
    } else {
        (n as f64 / (n as f64).ln()).floor() as usize
    };

    let mut sorted_indices: Vec<usize> = (0..n).collect();
    sorted_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));
    let event_sorted: Vec<i32> = sorted_indices.iter().map(|&i| event[i]).collect();

    let marginal_scores: Vec<f64> = (0..p)
        .into_par_iter()
        .map_init(
            || vec![0.0; n],
            |col_x, j| {
                for (dst, &i) in col_x.iter_mut().zip(sorted_indices.iter()) {
                    *dst = covariates[i * p + j];
                }

                let mut beta = 0.0;
                for iter in 0..20 {
                    let mut gradient = 0.0;
                    let mut hessian = 0.0;
                    let mut risk_sum = 0.0;
                    let mut weighted_x = 0.0;
                    let mut weighted_xx = 0.0;

                    for r in 0..n {
                        let x_ij = col_x[r];
                        let exp_bx = if iter == 0 {
                            1.0
                        } else {
                            (beta * x_ij).clamp(-700.0, 700.0).exp()
                        };

                        risk_sum += exp_bx;
                        let wx = exp_bx * x_ij;
                        weighted_x += wx;
                        weighted_xx += wx * x_ij;

                        if event_sorted[r] == 1 && risk_sum > 0.0 {
                            let inv_r = 1.0 / risk_sum;
                            let x_bar = weighted_x * inv_r;
                            let x_sq_bar = weighted_xx * inv_r;
                            gradient += x_ij - x_bar;
                            hessian += x_sq_bar - x_bar * x_bar;
                        }
                    }

                    if hessian.abs() > crate::constants::DIVISION_FLOOR {
                        let new_beta = (beta + gradient / hessian).clamp(-10.0, 10.0);
                        let diff = (new_beta - beta).abs();
                        beta = new_beta;
                        if diff <= 1e-15 {
                            break;
                        }
                    } else {
                        break;
                    }
                }

                beta.abs()
            },
        )
        .collect();

    let mut ranking: Vec<usize> = (0..p).collect();
    ranking.sort_by(|&a, &b| marginal_scores[b].total_cmp(&marginal_scores[a]));

    let mut iteration_selections = Vec::new();

    let selected_features = if config.iterative {
        let mut selected: Vec<usize> = ranking[..n_select.min(p)].to_vec();
        iteration_selections.push(selected.clone());

        let mut is_selected = vec![false; p];
        for &j in &selected {
            is_selected[j] = true;
        }

        // Pre-standardize covariates to unit L2 norm columns so correlations are Z_new^T * Z.
        let inv_n = 1.0 / n as f64;
        let mut means = vec![0.0; p];
        let mut sum_sq = vec![0.0; p];
        for row in covariates.chunks_exact(p) {
            for j in 0..p {
                let v = row[j];
                means[j] += v;
                sum_sq[j] += v * v;
            }
        }
        let mut inv_norms = vec![0.0; p];
        for j in 0..p {
            let mean = means[j] * inv_n;
            means[j] = mean;
            let var = sum_sq[j] * inv_n - mean * mean;
            if var > crate::constants::DIVISION_FLOOR {
                inv_norms[j] = 1.0 / (var * n as f64).sqrt();
            }
        }

        let mut z = vec![0.0; n * p];
        for (z_row, x_row) in z.chunks_exact_mut(p).zip(covariates.chunks_exact(p)) {
            for j in 0..p {
                z_row[j] = (x_row[j] - means[j]) * inv_norms[j];
            }
        }
        let z_view = ndarray::ArrayView2::from_shape((n, p), &z).expect("z dimensions match n * p");

        let mut max_corr = vec![0.0f64; p];
        let mut residual_scores = vec![0.0f64; p];
        let mut newly_selected = selected.clone();
        let mut new_ranking: Vec<usize> = (0..p).collect();

        for _iter in 0..config.max_iter {
            let m_new = newly_selected.len();
            if m_new > 0 {
                let mut z_new_t = vec![0.0; m_new * n];
                for (r, &k) in newly_selected.iter().enumerate() {
                    let dst = &mut z_new_t[r * n..(r + 1) * n];
                    for i in 0..n {
                        dst[i] = z[i * p + k];
                    }
                }
                let z_new_t_view = ndarray::ArrayView2::from_shape((m_new, n), &z_new_t)
                    .expect("z_new_t dimensions match m_new * n");
                let corr_mat = z_new_t_view.dot(&z_view);
                for r in 0..m_new {
                    let corr_row = corr_mat.row(r);
                    for j in 0..p {
                        if !is_selected[j] {
                            let c = corr_row[j].abs();
                            if c > max_corr[j] {
                                max_corr[j] = c;
                            }
                        }
                    }
                }
            }

            for j in 0..p {
                residual_scores[j] = if is_selected[j] {
                    0.0
                } else {
                    marginal_scores[j] * (1.0 - max_corr[j])
                };
            }

            new_ranking.clear();
            new_ranking.extend(0..p);
            new_ranking.sort_by(|&a, &b| residual_scores[b].total_cmp(&residual_scores[a]));

            let new_selected: Vec<usize> = new_ranking
                .iter()
                .filter(|&&j| !is_selected[j] && residual_scores[j] > config.threshold)
                .take(n_select / 2)
                .copied()
                .collect();

            if new_selected.is_empty() {
                break;
            }

            for &j in &new_selected {
                is_selected[j] = true;
            }
            selected.extend_from_slice(&new_selected);
            iteration_selections.push(selected.clone());
            newly_selected = new_selected;
        }

        selected
    } else {
        ranking[..n_select.min(p)].to_vec()
    };

    SISResult {
        selected_features: selected_features.clone(),
        marginal_scores,
        ranking,
        n_selected: selected_features.len(),
        iteration_selections,
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct StabilitySelectionConfig {
    #[pyo3(get, set)]
    pub n_bootstrap: usize,
    #[pyo3(get, set)]
    pub subsample_ratio: f64,
    #[pyo3(get, set)]
    pub lambda_range: Vec<f64>,
    #[pyo3(get, set)]
    pub threshold: f64,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl StabilitySelectionConfig {
    #[new]
    #[pyo3(signature = (n_bootstrap=100, subsample_ratio=0.5, lambda_range=None, threshold=0.6, seed=None))]
    pub fn new(
        n_bootstrap: usize,
        subsample_ratio: f64,
        lambda_range: Option<Vec<f64>>,
        threshold: f64,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if subsample_ratio <= 0.0 || subsample_ratio > 1.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "subsample_ratio must be in (0, 1]",
            ));
        }
        if threshold <= 0.0 || threshold > 1.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "threshold must be in (0, 1]",
            ));
        }
        Ok(StabilitySelectionConfig {
            n_bootstrap,
            subsample_ratio,
            lambda_range: lambda_range.unwrap_or_else(|| vec![0.01, 0.1, 1.0]),
            threshold,
            seed,
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct StabilitySelectionResult {
    #[pyo3(get)]
    pub selected_features: Vec<usize>,
    #[pyo3(get)]
    pub selection_probabilities: Vec<f64>,
    #[pyo3(get)]
    pub stable_features: Vec<usize>,
    #[pyo3(get)]
    pub per_lambda_selections: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub n_selected: usize,
}

#[pyfunction]
#[pyo3(signature = (time, event, covariates, config))]
pub fn stability_selection_cox(
    time: Vec<f64>,
    event: Vec<i32>,
    covariates: Vec<f64>,
    config: &StabilitySelectionConfig,
) -> PyResult<StabilitySelectionResult> {
    let n = time.len();
    if event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and event must have same length",
        ));
    }

    let p = if covariates.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates cannot be empty",
        ));
    } else {
        covariates.len() / n
    };

    let config_cloned = config.clone();
    Ok(detach_high_dim(move || {
        stability_selection_cox_core(&time, &event, &covariates, &config_cloned, n, p)
    }))
}

fn stability_selection_cox_core(
    time: &[f64],
    event: &[i32],
    covariates: &[f64],
    config: &StabilitySelectionConfig,
    n: usize,
    p: usize,
) -> StabilitySelectionResult {
    let mut rng = crate::internal::rng::Rng::new();
    if let Some(seed) = config.seed {
        rng.seed(seed);
    }

    let sample_size = ((n as f64 * config.subsample_ratio) as usize).min(n);
    let mut sample_pool: Vec<usize> = Vec::with_capacity(n);
    let bootstrap_samples: Vec<Vec<usize>> = (0..config.n_bootstrap)
        .map(|_| {
            sample_pool.clear();
            sample_pool.extend(0..n);
            for i in 0..sample_size {
                let j = i + rng.usize(0..(n - i));
                sample_pool.swap(i, j);
            }
            sample_pool[..sample_size].to_vec()
        })
        .collect();

    let n_lambdas = config.lambda_range.len();
    let lambda_range = &config.lambda_range;

    let selection_counts: Vec<Vec<usize>> = bootstrap_samples
        .par_iter()
        .map_init(
            || {
                (
                    Vec::<usize>::with_capacity(sample_size),
                    Vec::<i32>::with_capacity(sample_size),
                    vec![0.0; sample_size * p],
                    vec![0.0; p],
                    vec![0.0; sample_size],
                    vec![0.0; sample_size],
                    vec![0.0; sample_size],
                )
            },
            |(
                sorted_local,
                sample_event,
                sample_x_cols,
                beta,
                raw_eta,
                exp_eta,
                inv_risk_event,
            ),
             sample_indices| {
                let mut local_counts = vec![vec![0usize; p]; n_lambdas];
                let m = sample_indices.len();
                if m == 0 {
                    return local_counts;
                }

                sorted_local.clear();
                sorted_local.extend(0..m);
                sorted_local
                    .sort_by(|&a, &b| time[sample_indices[b]].total_cmp(&time[sample_indices[a]]));

                sample_event.clear();
                for &pos in sorted_local.iter() {
                    sample_event.push(event[sample_indices[pos]]);
                }

                // Pack column-major in descending time order once per bootstrap replicate.
                for j in 0..p {
                    let col_dst = &mut sample_x_cols[j * m..(j + 1) * m];
                    for (r, &pos) in sorted_local.iter().enumerate() {
                        col_dst[r] = covariates[sample_indices[pos] * p + j];
                    }
                }

                for (lambda_idx, &lambda) in lambda_range.iter().enumerate() {
                    fit_lasso_simple_col_major(
                        sample_event,
                        sample_x_cols,
                        m,
                        p,
                        lambda,
                        beta,
                        raw_eta,
                        exp_eta,
                        inv_risk_event,
                    );
                    for j in 0..p {
                        if beta[j].abs() > crate::constants::DIVISION_FLOOR {
                            local_counts[lambda_idx][j] += 1;
                        }
                    }
                }

                local_counts
            },
        )
        .reduce(
            || vec![vec![0usize; p]; n_lambdas],
            |mut acc, local| {
                for l in 0..n_lambdas {
                    for j in 0..p {
                        acc[l][j] += local[l][j];
                    }
                }
                acc
            },
        );

    let per_lambda_selections: Vec<Vec<f64>> = selection_counts
        .iter()
        .map(|counts| {
            counts
                .iter()
                .map(|&c| c as f64 / config.n_bootstrap as f64)
                .collect()
        })
        .collect();

    let selection_probabilities: Vec<f64> = (0..p)
        .map(|j| {
            per_lambda_selections
                .iter()
                .map(|probs| probs[j])
                .fold(0.0f64, f64::max)
        })
        .collect();

    let selected_features: Vec<usize> = (0..p)
        .filter(|&j| selection_probabilities[j] >= config.threshold)
        .collect();

    let stable_features: Vec<usize> = (0..p)
        .filter(|&j| selection_probabilities[j] >= 0.9)
        .collect();

    StabilitySelectionResult {
        selected_features: selected_features.clone(),
        selection_probabilities,
        stable_features,
        per_lambda_selections,
        n_selected: selected_features.len(),
    }
}

fn fit_lasso_simple_col_major(
    event_sorted: &[i32],
    x_cols: &[f64],
    n: usize,
    p: usize,
    lambda: f64,
    beta: &mut [f64],
    raw_eta: &mut [f64],
    exp_eta: &mut [f64],
    inv_risk_event: &mut [f64],
) {
    beta.fill(0.0);
    raw_eta[..n].fill(0.0);
    let mut eta_dirty = true;
    let mut max_abs_eta = 0.0f64;

    for _ in 0..50 {
        let mut iter_changed = false;

        for j in 0..p {
            let x_col = &x_cols[j * n..(j + 1) * n];
            let bj = beta[j];

            if eta_dirty {
                let mut risk_sum = 0.0;
                let mut max_e = 0.0f64;
                for r in 0..n {
                    let re = raw_eta[r];
                    max_e = max_e.max(re.abs());
                    let e = re.clamp(-700.0, 700.0).exp();
                    exp_eta[r] = e;
                    risk_sum += e;
                    inv_risk_event[r] = if event_sorted[r] == 1 && risk_sum > 0.0 {
                        1.0 / risk_sum
                    } else {
                        0.0
                    };
                }
                max_abs_eta = max_e;
                eta_dirty = false;
            }

            let mut gradient = 0.0;
            let mut hessian = 0.0;
            let mut weighted_x = 0.0;
            let mut weighted_xx = 0.0;

            if max_abs_eta < 350.0 {
                for r in 0..n {
                    let x_ij = x_col[r];
                    let w = exp_eta[r];
                    let wx = w * x_ij;
                    weighted_x += wx;
                    weighted_xx += wx * x_ij;

                    let inv_r = inv_risk_event[r];
                    if inv_r > 0.0 {
                        let x_bar = weighted_x * inv_r;
                        let x_sq_bar = weighted_xx * inv_r;
                        gradient += x_ij - x_bar;
                        hessian += x_sq_bar - x_bar * x_bar;
                    }
                }
            } else {
                let mut risk_sum = 0.0;
                for r in 0..n {
                    let x_ij = x_col[r];
                    let bx = bj * x_ij;
                    let eta_minus_j = (raw_eta[r] - bx).clamp(-700.0, 700.0);
                    let w = eta_minus_j.exp() * bx.clamp(-700.0, 700.0).exp();

                    risk_sum += w;
                    let wx = w * x_ij;
                    weighted_x += wx;
                    weighted_xx += wx * x_ij;

                    if event_sorted[r] == 1 && risk_sum > 0.0 {
                        let inv_r = 1.0 / risk_sum;
                        let x_bar = weighted_x * inv_r;
                        let x_sq_bar = weighted_xx * inv_r;
                        gradient += x_ij - x_bar;
                        hessian += x_sq_bar - x_bar * x_bar;
                    }
                }
            }

            if hessian.abs() > crate::constants::DIVISION_FLOOR {
                let z = bj + gradient / hessian;
                let new_bj = soft_threshold(z, lambda / hessian).clamp(-10.0, 10.0);
                let delta = new_bj - bj;
                if delta != 0.0 {
                    beta[j] = new_bj;
                    for r in 0..n {
                        raw_eta[r] += delta * x_col[r];
                    }
                    eta_dirty = true;
                    iter_changed = true;
                }
            }
        }

        if !iter_changed {
            break;
        }
    }
}
