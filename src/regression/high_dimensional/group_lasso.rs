#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]

pub struct GroupLassoConfig {
    #[pyo3(get, set)]
    pub lambda: f64,
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub tol: f64,
    #[pyo3(get, set)]
    pub standardize: bool,
    #[pyo3(get, set)]
    pub group_weights: Option<Vec<f64>>,
}

#[pymethods]
impl GroupLassoConfig {
    #[new]
    #[pyo3(signature = (lambda_=1.0, max_iter=1000, tol=1e-6, standardize=true, group_weights=None))]
    pub fn new(
        lambda_: f64,
        max_iter: usize,
        tol: f64,
        standardize: bool,
        group_weights: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        if lambda_ < 0.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "lambda must be non-negative",
            ));
        }
        Ok(GroupLassoConfig {
            lambda: lambda_,
            max_iter,
            tol,
            standardize,
            group_weights,
        })
    }

    #[getter]
    pub fn lambda_(&self) -> f64 {
        self.lambda
    }

    #[setter]
    pub fn set_lambda_(&mut self, value: f64) -> PyResult<()> {
        if value < 0.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "lambda must be non-negative",
            ));
        }
        self.lambda = value;
        Ok(())
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct GroupLassoResult {
    #[pyo3(get)]
    pub coefficients: Vec<f64>,
    #[pyo3(get)]
    pub selected_groups: Vec<usize>,
    #[pyo3(get)]
    pub group_norms: Vec<f64>,
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[pyo3(get)]
    pub n_iter: usize,
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub lambda: f64,
    #[pyo3(get)]
    pub n_groups: usize,
    #[pyo3(get)]
    pub df: usize,
}

#[pymethods]
impl GroupLassoResult {
    #[getter]
    pub fn lambda_(&self) -> f64 {
        self.lambda
    }
}

#[cfg(feature = "python")]
#[inline]
fn detach_high_dim<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let mut f = Some(f);
    match pyo3::Python::try_attach(|py| py.detach(|| (f.take().unwrap())())) {
        Some(result) => result,
        None => (f.take().unwrap())(),
    }
}

#[cfg(not(feature = "python"))]
#[inline]
fn detach_high_dim<T>(f: impl FnOnce() -> T) -> T {
    f()
}

fn group_soft_threshold_into(beta_group: &[f64], lambda: f64, out: &mut [f64]) {
    let norm: f64 = beta_group.iter().map(|&b| b * b).sum::<f64>().sqrt();
    if norm <= lambda {
        out.fill(0.0);
    } else {
        let scale = 1.0 - lambda / norm;
        for (dst, &b) in out.iter_mut().zip(beta_group.iter()) {
            *dst = b * scale;
        }
    }
}

#[pyfunction]
#[pyo3(signature = (time, event, covariates, groups, config))]
pub fn group_lasso_cox(
    time: Vec<f64>,
    event: Vec<i32>,
    covariates: Vec<f64>,
    groups: Vec<usize>,
    config: &GroupLassoConfig,
) -> PyResult<GroupLassoResult> {
    let n = time.len();
    if event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and event must have same length",
        ));
    }

    let p = if covariates.is_empty() {
        0
    } else {
        covariates.len() / n
    };

    if p == 0 || groups.len() != p {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "groups must have length equal to number of covariates",
        ));
    }

    let config_cloned = config.clone();
    Ok(detach_high_dim(move || {
        group_lasso_cox_core(&time, &event, &covariates, &groups, &config_cloned, n, p)
    }))
}

fn group_lasso_cox_core(
    time: &[f64],
    event: &[i32],
    covariates: &[f64],
    groups: &[usize],
    config: &GroupLassoConfig,
    n: usize,
    p: usize,
) -> GroupLassoResult {
    let max_group = *groups.iter().max().unwrap_or(&0);
    let n_groups = max_group + 1;

    let mut group_indices: Vec<Vec<usize>> = vec![Vec::new(); n_groups];
    for (j, &g) in groups.iter().enumerate() {
        group_indices[g].push(j);
    }

    let group_weights: Vec<f64> = config.group_weights.clone().unwrap_or_else(|| {
        group_indices
            .iter()
            .map(|g| (g.len() as f64).sqrt())
            .collect()
    });

    let inv_n = 1.0 / n as f64;
    let mut x_means = vec![0.0; p];
    let mut x_stds = vec![1.0; p];
    if config.standardize {
        for row in covariates.chunks_exact(p) {
            for (m, &v) in x_means.iter_mut().zip(row.iter()) {
                *m += v;
            }
        }
        for m in &mut x_means {
            *m *= inv_n;
        }
        let mut x_vars = vec![0.0; p];
        for row in covariates.chunks_exact(p) {
            for ((var, &v), &mean) in x_vars.iter_mut().zip(row.iter()).zip(x_means.iter()) {
                let diff = v - mean;
                *var += diff * diff;
            }
        }
        for (sd, &var) in x_stds.iter_mut().zip(x_vars.iter()) {
            *sd = (var * inv_n).sqrt().max(crate::constants::DIVISION_FLOOR);
        }
    }

    let mut sorted_indices: Vec<usize> = (0..n).collect();
    sorted_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let event_sorted: Vec<i32> = sorted_indices.iter().map(|&i| event[i]).collect();

    // Pack covariates per group in sorted_indices order so each group update streams contiguously.
    let mut x_by_group: Vec<Vec<f64>> = Vec::with_capacity(n_groups);
    for indices in &group_indices {
        let g_len = indices.len();
        let mut xg = Vec::with_capacity(n * g_len);
        if config.standardize {
            for &i in &sorted_indices {
                let row = &covariates[i * p..(i + 1) * p];
                for &j in indices {
                    xg.push((row[j] - x_means[j]) / x_stds[j]);
                }
            }
        } else {
            for &i in &sorted_indices {
                let row = &covariates[i * p..(i + 1) * p];
                for &j in indices {
                    xg.push(row[j]);
                }
            }
        }
        x_by_group.push(xg);
    }

    let max_group_len = group_indices.iter().map(Vec::len).max().unwrap_or(0);
    let mut gradient = vec![0.0; max_group_len];
    let mut hessian_diag = vec![0.0; max_group_len];
    let mut weighted_x = vec![0.0; max_group_len];
    let mut weighted_xx = vec![0.0; max_group_len];
    let mut z_buf = vec![0.0; max_group_len];
    let mut new_beta_group = vec![0.0; max_group_len];
    let mut deltas = vec![0.0; max_group_len];

    let mut beta = vec![0.0f64; p];
    let mut raw_eta = vec![0.0f64; n];
    let mut exp_eta = vec![1.0f64; n];
    let mut inv_risk_event = vec![0.0f64; n];
    let mut eta_dirty = true;

    let mut converged = false;
    let mut n_iter = 0;

    for iter in 0..config.max_iter {
        n_iter = iter + 1;
        let mut max_change = 0.0f64;

        for g in 0..n_groups {
            let indices = &group_indices[g];
            let g_len = indices.len();
            if g_len == 0 {
                continue;
            }

            if eta_dirty {
                for (dst, &re) in exp_eta.iter_mut().zip(raw_eta.iter()) {
                    *dst = re.clamp(-700.0, 700.0).exp();
                }
                let mut risk_sum = 0.0;
                for r in 0..n {
                    risk_sum += exp_eta[r];
                    inv_risk_event[r] = if event_sorted[r] == 1 && risk_sum > 0.0 {
                        1.0 / risk_sum
                    } else {
                        0.0
                    };
                }
                eta_dirty = false;
            }

            let xg = &x_by_group[g];
            let grad = &mut gradient[..g_len];
            let hess = &mut hessian_diag[..g_len];
            let wx = &mut weighted_x[..g_len];
            let wxx = &mut weighted_xx[..g_len];
            grad.fill(0.0);
            hess.fill(0.0);
            wx.fill(0.0);
            wxx.fill(0.0);

            if g_len == 1 {
                let mut g0 = 0.0;
                let mut h0 = 0.0;
                let mut wx0 = 0.0;
                let mut wxx0 = 0.0;
                for r in 0..n {
                    let xval = xg[r];
                    let w = exp_eta[r];
                    let wx_inc = w * xval;
                    wx0 += wx_inc;
                    wxx0 += wx_inc * xval;

                    let inv_r = inv_risk_event[r];
                    if inv_r > 0.0 {
                        let x_bar = wx0 * inv_r;
                        let x_sq_bar = wxx0 * inv_r;
                        g0 += xval - x_bar;
                        h0 += x_sq_bar - x_bar * x_bar;
                    }
                }
                grad[0] = g0;
                hess[0] = h0;
            } else {
                for r in 0..n {
                    let x_row = &xg[r * g_len..(r + 1) * g_len];
                    let w = exp_eta[r];
                    for k in 0..g_len {
                        let xval = x_row[k];
                        let wx_inc = w * xval;
                        wx[k] += wx_inc;
                        wxx[k] += wx_inc * xval;
                    }

                    let inv_r = inv_risk_event[r];
                    if inv_r > 0.0 {
                        for k in 0..g_len {
                            let x_bar = wx[k] * inv_r;
                            let x_sq_bar = wxx[k] * inv_r;
                            grad[k] += x_row[k] - x_bar;
                            hess[k] += x_sq_bar - x_bar * x_bar;
                        }
                    }
                }
            }

            let z = &mut z_buf[..g_len];
            let mut hess_sum = 0.0;
            for (k, &j) in indices.iter().enumerate() {
                let h = hess[k].max(crate::constants::DIVISION_FLOOR);
                z[k] = beta[j] + grad[k] / h;
                hess_sum += hess[k];
            }

            let avg_hessian = hess_sum / g_len as f64;
            let group_lambda = config.lambda * group_weights[g]
                / avg_hessian.max(crate::constants::DIVISION_FLOOR);

            let new_bg = &mut new_beta_group[..g_len];
            group_soft_threshold_into(z, group_lambda, new_bg);

            let mut any_changed = false;
            for (k, &j) in indices.iter().enumerate() {
                let new_val = new_bg[k].clamp(-10.0, 10.0);
                let delta = new_val - beta[j];
                deltas[k] = delta;
                if delta != 0.0 {
                    beta[j] = new_val;
                    max_change = max_change.max(delta.abs());
                    any_changed = true;
                }
            }

            if any_changed {
                let d_slice = &deltas[..g_len];
                for (eta_r, x_row) in raw_eta.iter_mut().zip(xg.chunks_exact(g_len)) {
                    let mut inc = 0.0;
                    for k in 0..g_len {
                        inc += x_row[k] * d_slice[k];
                    }
                    *eta_r += inc;
                }
                eta_dirty = true;
            }
        }

        if max_change < config.tol {
            converged = true;
            break;
        }
    }

    if config.standardize {
        for j in 0..p {
            beta[j] /= x_stds[j];
        }
    }

    let group_norms: Vec<f64> = (0..n_groups)
        .map(|g| {
            group_indices[g]
                .iter()
                .map(|&j| beta[j] * beta[j])
                .sum::<f64>()
                .sqrt()
        })
        .collect();

    let selected_groups: Vec<usize> = (0..n_groups)
        .filter(|&g| group_norms[g] > crate::constants::DIVISION_FLOOR)
        .collect();

    let df: usize = beta
        .iter()
        .filter(|&&b| b.abs() > crate::constants::DIVISION_FLOOR)
        .count();

    let mut log_likelihood = 0.0;
    let mut risk_sum = 0.0;
    for &i in &sorted_indices {
        let row = &covariates[i * p..(i + 1) * p];
        let mut eta_i = 0.0;
        for (&xval, &b) in row.iter().zip(beta.iter()) {
            eta_i += xval * b;
        }
        risk_sum += eta_i.exp();
        if event[i] == 1 && risk_sum > 0.0 {
            log_likelihood += eta_i - risk_sum.ln();
        }
    }

    GroupLassoResult {
        coefficients: beta,
        selected_groups,
        group_norms,
        log_likelihood,
        n_iter,
        converged,
        lambda: config.lambda,
        n_groups,
        df,
    }
}
