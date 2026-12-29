use crate::internal::cox_risk::{
    CoxRiskOrder, CoxRiskWorkspace, compute_cox_deviance_ordered,
    compute_cox_gradient_hessian_packed_sorted, compute_cox_gradient_ordered, cox_risk_shift,
};
use crate::internal::matrix::{
    standardize_or_borrow_row_major_matrix, standardize_row_major_matrix,
};
use crate::internal::statistical::soft_threshold;
use crate::internal::typed_inputs::{CovariateMatrix, CoxRegressionInput, SurvivalData, Weights};
use pyo3::prelude::*;
use rayon::prelude::*;

#[cfg(feature = "python")]
#[inline]
fn detach_elastic_net<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let mut f = Some(f);
    match pyo3::Python::try_attach(|py| py.detach(|| (f.take().unwrap())())) {
        Some(result) => result,
        None => (f.take().unwrap())(),
    }
}

#[cfg(all(test, not(feature = "python")))]
#[inline]
fn detach_elastic_net<T>(f: impl FnOnce() -> T) -> T {
    f()
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum PenaltyType {
    Lasso,
    Ridge,
    ElasticNet,
}

#[cfg(feature = "python")]
#[pymethods]
impl PenaltyType {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "lasso" | "l1" => Ok(PenaltyType::Lasso),
            "ridge" | "l2" => Ok(PenaltyType::Ridge),
            "elastic_net" | "elasticnet" | "enet" => Ok(PenaltyType::ElasticNet),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown penalty type. Use 'lasso', 'ridge', or 'elastic_net'",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ElasticNetConfig {
    #[pyo3(get, set)]
    pub alpha: f64,
    #[pyo3(get, set)]
    pub l1_ratio: f64,
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub tol: f64,
    #[pyo3(get, set)]
    pub standardize: bool,
    #[pyo3(get, set)]
    pub warm_start: bool,
}

#[pymethods]
impl ElasticNetConfig {
    #[new]
    #[pyo3(signature = (alpha=1.0, l1_ratio=0.5, max_iter=1000, tol=1e-7, standardize=true, warm_start=false))]
    pub fn new(
        alpha: f64,
        l1_ratio: f64,
        max_iter: usize,
        tol: f64,
        standardize: bool,
        warm_start: bool,
    ) -> PyResult<Self> {
        if alpha < 0.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "alpha must be non-negative",
            ));
        }
        if !(0.0..=1.0).contains(&l1_ratio) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "l1_ratio must be between 0 and 1",
            ));
        }
        Ok(ElasticNetConfig {
            alpha,
            l1_ratio,
            max_iter,
            tol,
            standardize,
            warm_start,
        })
    }

    #[staticmethod]
    pub fn lasso(alpha: f64) -> PyResult<Self> {
        Self::new(alpha, 1.0, 1000, 1e-7, true, false)
    }

    #[staticmethod]
    pub fn ridge(alpha: f64) -> PyResult<Self> {
        Self::new(alpha, 0.0, 1000, 1e-7, true, false)
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ElasticNetCoxResult {
    #[pyo3(get)]
    pub coefficients: Vec<f64>,
    #[pyo3(get)]
    pub nonzero_indices: Vec<usize>,
    #[pyo3(get)]
    pub lambda_used: f64,
    #[pyo3(get)]
    pub l1_ratio: f64,
    #[pyo3(get)]
    pub n_iter: usize,
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub deviance: f64,
    #[pyo3(get)]
    pub df: f64,
    #[pyo3(get)]
    pub scale_factors: Option<Vec<f64>>,
    #[pyo3(get)]
    pub intercept: f64,
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ElasticNetCoxPath {
    #[pyo3(get)]
    pub lambdas: Vec<f64>,
    #[pyo3(get)]
    pub coefficients: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub deviances: Vec<f64>,
    #[pyo3(get)]
    pub df: Vec<f64>,
    #[pyo3(get)]
    pub n_iters: Vec<usize>,
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ElasticNetPathConfig {
    #[pyo3(get, set)]
    pub l1_ratio: f64,
    #[pyo3(get, set)]
    pub n_lambda: usize,
    #[pyo3(get, set)]
    pub lambda_min_ratio: Option<f64>,
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub tol: f64,
}

#[pymethods]
impl ElasticNetPathConfig {
    #[new]
    #[pyo3(signature = (
        l1_ratio=0.5,
        n_lambda=100,
        lambda_min_ratio=None,
        max_iter=1000,
        tol=1e-7
    ))]
    pub fn new(
        l1_ratio: f64,
        n_lambda: usize,
        lambda_min_ratio: Option<f64>,
        max_iter: usize,
        tol: f64,
    ) -> PyResult<Self> {
        if !(0.0..=1.0).contains(&l1_ratio) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "l1_ratio must be between 0 and 1",
            ));
        }
        if n_lambda < 2 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "n_lambda must be at least 2",
            ));
        }
        if max_iter == 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "max_iter must be positive",
            ));
        }
        if let Some(lambda_min_ratio) = lambda_min_ratio
            && !(0.0..1.0).contains(&lambda_min_ratio)
        {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "lambda_min_ratio must be greater than 0 and less than 1",
            ));
        }

        Ok(Self {
            l1_ratio,
            n_lambda,
            lambda_min_ratio,
            max_iter,
            tol,
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ElasticNetCVConfig {
    #[pyo3(get, set)]
    pub l1_ratio: f64,
    #[pyo3(get, set)]
    pub n_lambda: usize,
    #[pyo3(get, set)]
    pub n_folds: usize,
}

#[pymethods]
impl ElasticNetCVConfig {
    #[new]
    #[pyo3(signature = (l1_ratio=0.5, n_lambda=100, n_folds=10))]
    pub fn new(l1_ratio: f64, n_lambda: usize, n_folds: usize) -> PyResult<Self> {
        if !(0.0..=1.0).contains(&l1_ratio) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "l1_ratio must be between 0 and 1",
            ));
        }
        if n_lambda < 2 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "n_lambda must be at least 2",
            ));
        }
        if n_folds < 2 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "n_folds must be at least 2",
            ));
        }

        Ok(Self {
            l1_ratio,
            n_lambda,
            n_folds,
        })
    }
}

struct ElasticNetData<'a> {
    x: &'a [f64],
    n: usize,
    p: usize,
    time: &'a [f64],
    status: &'a [i32],
    weights: &'a [f64],
    offset: &'a [f64],
}

struct ElasticNetDescentConfig<'a> {
    lambda: f64,
    l1_ratio: f64,
    max_iter: usize,
    tol: f64,
    beta_init: Option<&'a [f64]>,
}

struct ElasticNetSortedData {
    order: CoxRiskOrder,
    x_sorted: Vec<f64>,
    status_sorted: Vec<i32>,
    weights_sorted: Vec<f64>,
    offset_sorted: Vec<f64>,
    n: usize,
    p: usize,
}

impl ElasticNetSortedData {
    fn from_data(data: &ElasticNetData) -> Self {
        let order = CoxRiskOrder::from_times(data.time);
        let n = data.n;
        let p = data.p;
        let mut x_sorted = Vec::with_capacity(n * p);
        let mut status_sorted = Vec::with_capacity(n);
        let mut weights_sorted = Vec::with_capacity(n);
        let mut offset_sorted = Vec::with_capacity(n);
        for &idx in &order.sorted_indices {
            x_sorted.extend_from_slice(&data.x[idx * p..(idx + 1) * p]);
            status_sorted.push(data.status[idx]);
            weights_sorted.push(data.weights[idx]);
            offset_sorted.push(data.offset[idx]);
        }
        Self {
            order,
            x_sorted,
            status_sorted,
            weights_sorted,
            offset_sorted,
            n,
            p,
        }
    }
}

struct ElasticNetWorkspace {
    risk: CoxRiskWorkspace,
    eta: Vec<f64>,
    exp_eta: Vec<f64>,
    gradient: Vec<f64>,
    hessian_diag: Vec<f64>,
    changed: Vec<(usize, f64)>,
}

impl ElasticNetWorkspace {
    fn new(n: usize, p: usize) -> Self {
        Self {
            risk: CoxRiskWorkspace::with_capacity(n, p),
            eta: vec![0.0; n],
            exp_eta: vec![0.0; n],
            gradient: vec![0.0; p],
            hessian_diag: vec![0.0; p],
            changed: Vec::with_capacity(p),
        }
    }
}

fn fill_shifted_exp(eta: &[f64], weights: &[f64], exp_eta: &mut [f64]) -> f64 {
    let shift = cox_risk_shift(eta, weights);
    for ((dst, &e), &w) in exp_eta.iter_mut().zip(eta.iter()).zip(weights.iter()) {
        *dst = if w > 0.0 { (e - shift).exp() } else { 0.0 };
    }
    shift
}

fn compute_linear_predictors_into(
    x: &[f64],
    offset: &[f64],
    p: usize,
    beta: &[f64],
    eta: &mut [f64],
) {
    eta.copy_from_slice(offset);
    let mut nonzeros = 0usize;
    for &b in beta {
        if b != 0.0 {
            nonzeros += 1;
        }
    }
    if nonzeros == 0 {
        return;
    }
    if nonzeros * 4 <= p {
        for (j, &b) in beta.iter().enumerate() {
            if b == 0.0 {
                continue;
            }
            for (i, eta_i) in eta.iter_mut().enumerate() {
                *eta_i += x[i * p + j] * b;
            }
        }
    } else {
        for (eta_i, row) in eta.iter_mut().zip(x.chunks_exact(p)) {
            let mut acc = *eta_i;
            for (&xv, &b) in row.iter().zip(beta.iter()) {
                acc += xv * b;
            }
            *eta_i = acc;
        }
    }
}

#[cfg(test)]
fn compute_cox_gradient_hessian(data: &ElasticNetData, beta: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let sorted = ElasticNetSortedData::from_data(data);
    let mut ws = ElasticNetWorkspace::new(data.n, data.p);
    compute_linear_predictors_into(
        &sorted.x_sorted,
        &sorted.offset_sorted,
        data.p,
        beta,
        &mut ws.eta,
    );
    fill_shifted_exp(&ws.eta, &sorted.weights_sorted, &mut ws.exp_eta);
    compute_cox_gradient_hessian_packed_sorted(
        &sorted.order.block_ends,
        &sorted.x_sorted,
        data.p,
        &sorted.status_sorted,
        &sorted.weights_sorted,
        &ws.exp_eta,
        &mut ws.gradient,
        &mut ws.hessian_diag,
        &mut ws.risk,
    );
    (ws.gradient, ws.hessian_diag)
}

fn compute_cox_deviance_ordered_ws(
    order: &CoxRiskOrder,
    data: &ElasticNetData,
    beta: &[f64],
    eta: &mut [f64],
    exp_eta: &mut [f64],
) -> f64 {
    compute_linear_predictors_into(data.x, data.offset, data.p, beta, eta);
    let shift = fill_shifted_exp(eta, data.weights, exp_eta);
    compute_cox_deviance_ordered(order, data.status, data.weights, eta, shift, exp_eta)
}

#[cfg(test)]
fn compute_cox_deviance(data: &ElasticNetData, beta: &[f64]) -> f64 {
    let order = CoxRiskOrder::from_times(data.time);
    let mut eta = vec![0.0; data.n];
    let mut exp_eta = vec![0.0; data.n];
    compute_cox_deviance_ordered_ws(&order, data, beta, &mut eta, &mut exp_eta)
}

fn coordinate_descent_cox_prepared(
    sorted: &ElasticNetSortedData,
    config: ElasticNetDescentConfig,
    ws: &mut ElasticNetWorkspace,
) -> (Vec<f64>, usize, bool) {
    let n = sorted.n;
    let p = sorted.p;
    let mut beta = config
        .beta_init
        .map(|b| b.to_vec())
        .unwrap_or_else(|| vec![0.0; p]);

    let l1_penalty = config.lambda * config.l1_ratio;
    let l2_penalty = config.lambda * (1.0 - config.l1_ratio);

    compute_linear_predictors_into(
        &sorted.x_sorted,
        &sorted.offset_sorted,
        p,
        &beta,
        &mut ws.eta,
    );

    let mut converged = false;
    let mut n_iter = 0;

    for iter in 0..config.max_iter {
        n_iter = iter + 1;

        fill_shifted_exp(&ws.eta, &sorted.weights_sorted, &mut ws.exp_eta);
        compute_cox_gradient_hessian_packed_sorted(
            &sorted.order.block_ends,
            &sorted.x_sorted,
            p,
            &sorted.status_sorted,
            &sorted.weights_sorted,
            &ws.exp_eta,
            &mut ws.gradient,
            &mut ws.hessian_diag,
            &mut ws.risk,
        );

        let mut max_change = 0.0f64;
        ws.changed.clear();
        for (j, b_slot) in beta.iter_mut().enumerate().take(p) {
            let h_jj = ws.hessian_diag[j] + l2_penalty;
            if h_jj.abs() < crate::constants::DIVISION_FLOOR {
                continue;
            }

            let old_b = *b_slot;
            let z = ws.gradient[j] + ws.hessian_diag[j] * old_b;
            let new_b = soft_threshold(z, l1_penalty) / h_jj;
            let delta = new_b - old_b;
            if delta != 0.0 {
                *b_slot = new_b;
                max_change = max_change.max(delta.abs());
                ws.changed.push((j, delta));
            }
        }

        if max_change < config.tol {
            converged = true;
            break;
        }

        // Update sorted linear predictors incrementally; refresh periodically to avoid drift.
        if iter % 64 == 63 || ws.changed.len() * 4 > p {
            compute_linear_predictors_into(
                &sorted.x_sorted,
                &sorted.offset_sorted,
                p,
                &beta,
                &mut ws.eta,
            );
        } else {
            for &(j, delta) in &ws.changed {
                for r in 0..n {
                    ws.eta[r] += sorted.x_sorted[r * p + j] * delta;
                }
            }
        }
    }

    (beta, n_iter, converged)
}

fn elastic_net_cox_inner(
    input: &CoxRegressionInput,
    config: &ElasticNetConfig,
) -> ElasticNetCoxResult {
    let x = &input.covariates.values;
    let n_obs = input.covariates.n_obs;
    let n_vars = input.covariates.n_vars;
    let time = &input.survival.time;
    let status = &input.survival.status;
    let wt = input.weights_or_unit_cow();
    let off = input.offset_or_zero_cow();

    let (x_std, _means, sds) =
        standardize_or_borrow_row_major_matrix(x, n_obs, n_vars, config.standardize);

    let fit_data = ElasticNetData {
        x: x_std.as_ref(),
        n: n_obs,
        p: n_vars,
        time,
        status,
        weights: wt.as_ref(),
        offset: off.as_ref(),
    };
    let sorted = ElasticNetSortedData::from_data(&fit_data);
    let mut ws = ElasticNetWorkspace::new(n_obs, n_vars);

    let (beta_std, n_iter, converged) = coordinate_descent_cox_prepared(
        &sorted,
        ElasticNetDescentConfig {
            lambda: config.alpha,
            l1_ratio: config.l1_ratio,
            max_iter: config.max_iter,
            tol: config.tol,
            beta_init: None,
        },
        &mut ws,
    );

    let coefficients: Vec<f64> = if config.standardize {
        beta_std
            .iter()
            .zip(sds.iter())
            .map(|(&b, &s)| if s > 0.0 { b / s } else { b })
            .collect()
    } else {
        beta_std
    };

    let nonzero_indices: Vec<usize> = coefficients
        .iter()
        .enumerate()
        .filter(|(_, c)| c.abs() > crate::constants::DIVISION_FLOOR)
        .map(|(i, _)| i)
        .collect();

    let df = nonzero_indices.len() as f64;
    let deviance_data = ElasticNetData {
        x,
        n: n_obs,
        p: n_vars,
        time,
        status,
        weights: wt.as_ref(),
        offset: off.as_ref(),
    };
    let deviance = compute_cox_deviance_ordered_ws(
        &sorted.order,
        &deviance_data,
        &coefficients,
        &mut ws.eta,
        &mut ws.exp_eta,
    );

    ElasticNetCoxResult {
        coefficients,
        nonzero_indices,
        lambda_used: config.alpha,
        l1_ratio: config.l1_ratio,
        n_iter,
        converged,
        deviance,
        df,
        scale_factors: if config.standardize { Some(sds) } else { None },
        intercept: 0.0,
    }
}

#[cfg(any(test, feature = "python"))]
#[pyfunction(name = "elastic_net_cox")]
#[pyo3(signature = (input, config))]
pub fn elastic_net_cox_typed(
    input: &CoxRegressionInput,
    config: &ElasticNetConfig,
) -> PyResult<ElasticNetCoxResult> {
    Ok(detach_elastic_net(|| elastic_net_cox_inner(input, config)))
}

fn compute_elastic_net_lambdas(
    order: &CoxRiskOrder,
    x_std: &[f64],
    n_obs: usize,
    n_vars: usize,
    status: &[i32],
    weights: &[f64],
    offset: &[f64],
    l1_ratio: f64,
    n_lambda: usize,
    lambda_min_ratio: Option<f64>,
    ws: &mut ElasticNetWorkspace,
) -> Vec<f64> {
    ws.eta.copy_from_slice(offset);
    fill_shifted_exp(&ws.eta, weights, &mut ws.exp_eta);
    compute_cox_gradient_ordered(
        order,
        x_std,
        n_obs,
        n_vars,
        status,
        weights,
        &ws.exp_eta,
        &mut ws.gradient,
        &mut ws.risk,
    );

    let lambda_max = ws.gradient.iter().map(|g| g.abs()).fold(0.0, f64::max)
        / (n_obs as f64 * l1_ratio.max(0.001));

    let min_ratio = lambda_min_ratio.unwrap_or(if n_obs < n_vars { 0.01 } else { 0.0001 });
    let lambda_min = lambda_max * min_ratio;

    (0..n_lambda)
        .map(|i| {
            let frac = i as f64 / (n_lambda - 1) as f64;
            lambda_max * (lambda_min / lambda_max).powf(frac)
        })
        .collect()
}

fn elastic_net_cox_path_inner(
    input: &CoxRegressionInput,
    config: &ElasticNetPathConfig,
) -> ElasticNetCoxPath {
    let x = &input.covariates.values;
    let n_obs = input.covariates.n_obs;
    let n_vars = input.covariates.n_vars;
    let time = &input.survival.time;
    let status = &input.survival.status;
    let wt = input.weights_or_unit_cow();
    let off = input.offset_or_zero_cow();

    let (x_std, _means, sds) = standardize_row_major_matrix(x, n_obs, n_vars);

    let fit_data = ElasticNetData {
        x: &x_std,
        n: n_obs,
        p: n_vars,
        time,
        status,
        weights: wt.as_ref(),
        offset: off.as_ref(),
    };
    let sorted = ElasticNetSortedData::from_data(&fit_data);
    let mut ws = ElasticNetWorkspace::new(n_obs, n_vars);

    let lambdas = compute_elastic_net_lambdas(
        &sorted.order,
        &x_std,
        n_obs,
        n_vars,
        status,
        wt.as_ref(),
        off.as_ref(),
        config.l1_ratio,
        config.n_lambda,
        config.lambda_min_ratio,
        &mut ws,
    );

    let mut all_coefficients = Vec::with_capacity(config.n_lambda);
    let mut all_deviances = Vec::with_capacity(config.n_lambda);
    let mut all_df = Vec::with_capacity(config.n_lambda);
    let mut all_n_iters = Vec::with_capacity(config.n_lambda);

    let mut beta_warm = vec![0.0; n_vars];
    let deviance_data = ElasticNetData {
        x,
        n: n_obs,
        p: n_vars,
        time,
        status,
        weights: wt.as_ref(),
        offset: off.as_ref(),
    };

    for &lambda in &lambdas {
        let (beta_std, n_iter, _converged) = coordinate_descent_cox_prepared(
            &sorted,
            ElasticNetDescentConfig {
                lambda,
                l1_ratio: config.l1_ratio,
                max_iter: config.max_iter,
                tol: config.tol,
                beta_init: Some(&beta_warm),
            },
            &mut ws,
        );

        let coefficients: Vec<f64> = beta_std
            .iter()
            .zip(sds.iter())
            .map(|(&b, &s)| if s > 0.0 { b / s } else { b })
            .collect();
        beta_warm = beta_std;

        let df = coefficients
            .iter()
            .filter(|&&c| c.abs() > crate::constants::DIVISION_FLOOR)
            .count() as f64;
        let deviance = compute_cox_deviance_ordered_ws(
            &sorted.order,
            &deviance_data,
            &coefficients,
            &mut ws.eta,
            &mut ws.exp_eta,
        );

        all_coefficients.push(coefficients);
        all_deviances.push(deviance);
        all_df.push(df);
        all_n_iters.push(n_iter);
    }

    ElasticNetCoxPath {
        lambdas,
        coefficients: all_coefficients,
        deviances: all_deviances,
        df: all_df,
        n_iters: all_n_iters,
    }
}

#[cfg(any(test, feature = "python"))]
#[pyfunction(name = "elastic_net_cox_path")]
#[pyo3(signature = (input, config=None))]
pub fn elastic_net_cox_path_typed(
    input: &CoxRegressionInput,
    config: Option<&ElasticNetPathConfig>,
) -> PyResult<ElasticNetCoxPath> {
    let default_config;
    let config = match config {
        Some(config) => config,
        None => {
            default_config = ElasticNetPathConfig {
                l1_ratio: 0.5,
                n_lambda: 100,
                lambda_min_ratio: None,
                max_iter: 1000,
                tol: 1e-7,
            };
            &default_config
        }
    };

    Ok(detach_elastic_net(|| {
        elastic_net_cox_path_inner(input, config)
    }))
}

fn elastic_net_cox_cv_inner(
    input: &CoxRegressionInput,
    config: &ElasticNetCVConfig,
) -> (f64, f64, Vec<f64>, Vec<f64>) {
    let x = &input.covariates.values;
    let n_obs = input.covariates.n_obs;
    let n_vars = input.covariates.n_vars;
    let time = &input.survival.time;
    let status = &input.survival.status;
    let wt = input.weights_or_unit_cow();
    let offset = input.offset_or_zero_cow();
    let wt_ref = wt.as_ref();
    let offset_ref = offset.as_ref();

    // Compute only the lambda grid (gradient at beta=0) without fitting a discarded full-data path.
    let (x_std_full, _, _) = standardize_row_major_matrix(x, n_obs, n_vars);
    let full_order = CoxRiskOrder::from_times(time);
    let mut full_ws = ElasticNetWorkspace::new(n_obs, n_vars);
    let lambdas = compute_elastic_net_lambdas(
        &full_order,
        &x_std_full,
        n_obs,
        n_vars,
        status,
        wt_ref,
        offset_ref,
        config.l1_ratio,
        config.n_lambda,
        None,
        &mut full_ws,
    );
    let n_lambdas = lambdas.len();

    // Parallelize across folds: each fold standardizes and sorts once and warm-starts along lambdas.
    let per_fold_devs: Vec<Option<Vec<f64>>> = (0..config.n_folds)
        .into_par_iter()
        .map(|fold| {
            let mut train_idx = Vec::with_capacity(n_obs);
            let mut test_idx = Vec::with_capacity(n_obs / config.n_folds + 1);
            for i in 0..n_obs {
                if i % config.n_folds == fold {
                    test_idx.push(i);
                } else {
                    train_idx.push(i);
                }
            }
            if train_idx.is_empty() || test_idx.is_empty() {
                return None;
            }

            let gather_subset = |indices: &[usize]| {
                let m = indices.len();
                let mut sub_x = Vec::with_capacity(m * n_vars);
                let mut sub_time = Vec::with_capacity(m);
                let mut sub_status = Vec::with_capacity(m);
                let mut sub_wt = Vec::with_capacity(m);
                let mut sub_offset = Vec::with_capacity(m);
                for &i in indices {
                    sub_x.extend_from_slice(&x[i * n_vars..(i + 1) * n_vars]);
                    sub_time.push(time[i]);
                    sub_status.push(status[i]);
                    sub_wt.push(wt_ref[i]);
                    sub_offset.push(offset_ref[i]);
                }
                (sub_x, sub_time, sub_status, sub_wt, sub_offset)
            };

            let train_n = train_idx.len();
            let (train_x, train_time, train_status, train_wt, train_offset) =
                gather_subset(&train_idx);
            let test_n = test_idx.len();
            let (test_x, test_time, test_status, test_wt, test_offset) = gather_subset(&test_idx);

            let (train_x_std, _means, train_sds) =
                standardize_row_major_matrix(&train_x, train_n, n_vars);
            let train_data = ElasticNetData {
                x: &train_x_std,
                n: train_n,
                p: n_vars,
                time: &train_time,
                status: &train_status,
                weights: &train_wt,
                offset: &train_offset,
            };
            let train_sorted = ElasticNetSortedData::from_data(&train_data);
            let mut train_ws = ElasticNetWorkspace::new(train_n, n_vars);

            let test_order = CoxRiskOrder::from_times(&test_time);
            let test_data = ElasticNetData {
                x: &test_x,
                n: test_n,
                p: n_vars,
                time: &test_time,
                status: &test_status,
                weights: &test_wt,
                offset: &test_offset,
            };
            let mut test_eta = vec![0.0; test_n];
            let mut test_exp_eta = vec![0.0; test_n];

            let mut beta_warm = vec![0.0; n_vars];
            let mut coefficients = vec![0.0; n_vars];
            let mut fold_devs = Vec::with_capacity(n_lambdas);

            for &lambda in &lambdas {
                let (beta_std, _n_iter, _converged) = coordinate_descent_cox_prepared(
                    &train_sorted,
                    ElasticNetDescentConfig {
                        lambda,
                        l1_ratio: config.l1_ratio,
                        max_iter: 1000,
                        tol: 1e-7,
                        beta_init: Some(&beta_warm),
                    },
                    &mut train_ws,
                );
                for ((dst, &b), &s) in coefficients
                    .iter_mut()
                    .zip(beta_std.iter())
                    .zip(train_sds.iter())
                {
                    *dst = if s > 0.0 { b / s } else { b };
                }
                beta_warm = beta_std;

                let dev = compute_cox_deviance_ordered_ws(
                    &test_order,
                    &test_data,
                    &coefficients,
                    &mut test_eta,
                    &mut test_exp_eta,
                );
                fold_devs.push(dev);
            }

            Some(fold_devs)
        })
        .collect();

    let mut cv_deviances: Vec<Vec<f64>> = vec![Vec::with_capacity(config.n_folds); n_lambdas];
    for fold_devs in per_fold_devs.into_iter().flatten() {
        for (l, dev) in fold_devs.into_iter().enumerate() {
            cv_deviances[l].push(dev);
        }
    }

    let mean_deviances: Vec<f64> = cv_deviances
        .iter()
        .map(|devs| {
            if devs.is_empty() {
                f64::INFINITY
            } else {
                devs.iter().sum::<f64>() / devs.len() as f64
            }
        })
        .collect();

    let se_deviances: Vec<f64> = cv_deviances
        .iter()
        .zip(mean_deviances.iter())
        .map(|(devs, &mean)| {
            if devs.len() < 2 {
                f64::INFINITY
            } else {
                let var =
                    devs.iter().map(|&d| (d - mean).powi(2)).sum::<f64>() / (devs.len() - 1) as f64;
                (var / devs.len() as f64).sqrt()
            }
        })
        .collect();

    let (min_idx, &min_dev) = mean_deviances
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap_or((0, &f64::INFINITY));

    let lambda_min = lambdas[min_idx];

    let threshold = min_dev + se_deviances[min_idx];
    let lambda_1se = mean_deviances
        .iter()
        .enumerate()
        .filter(|(_, d)| **d <= threshold)
        .map(|(i, _)| lambdas[i])
        .next()
        .unwrap_or(lambda_min);

    (lambda_min, lambda_1se, mean_deviances, se_deviances)
}

#[cfg(any(test, feature = "python"))]
#[pyfunction(name = "elastic_net_cox_cv")]
#[pyo3(signature = (input, config=None))]
pub fn elastic_net_cox_cv_typed(
    input: &CoxRegressionInput,
    config: Option<&ElasticNetCVConfig>,
) -> PyResult<(f64, f64, Vec<f64>, Vec<f64>)> {
    let default_config;
    let config = match config {
        Some(config) => config,
        None => {
            default_config = ElasticNetCVConfig {
                l1_ratio: 0.5,
                n_lambda: 100,
                n_folds: 10,
            };
            &default_config
        }
    };

    Ok(detach_elastic_net(|| {
        elastic_net_cox_cv_inner(input, config)
    }))
}

pub fn elastic_net_cox(
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    time: Vec<f64>,
    status: Vec<i32>,
    config: &ElasticNetConfig,
    weights: Option<Vec<f64>>,
    offset: Option<Vec<f64>>,
) -> PyResult<ElasticNetCoxResult> {
    let input = CoxRegressionInput::try_new(
        CovariateMatrix::try_new(x, n_obs, n_vars)?,
        SurvivalData::try_new(time, status)?,
        weights.map(Weights::try_new).transpose()?,
        offset,
    )?;
    Ok(elastic_net_cox_inner(&input, config))
}

pub fn elastic_net_cox_path(
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    time: Vec<f64>,
    status: Vec<i32>,
    l1_ratio: f64,
    n_lambda: usize,
    lambda_min_ratio: Option<f64>,
    weights: Option<Vec<f64>>,
    max_iter: usize,
    tol: f64,
) -> PyResult<ElasticNetCoxPath> {
    let input = CoxRegressionInput::try_new(
        CovariateMatrix::try_new(x, n_obs, n_vars)?,
        SurvivalData::try_new(time, status)?,
        weights.map(Weights::try_new).transpose()?,
        None,
    )?;
    let config = ElasticNetPathConfig::new(l1_ratio, n_lambda, lambda_min_ratio, max_iter, tol)?;
    Ok(elastic_net_cox_path_inner(&input, &config))
}

pub fn elastic_net_cox_cv(
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    time: Vec<f64>,
    status: Vec<i32>,
    l1_ratio: f64,
    n_lambda: usize,
    n_folds: usize,
    weights: Option<Vec<f64>>,
) -> PyResult<(f64, f64, Vec<f64>, Vec<f64>)> {
    let input = CoxRegressionInput::try_new(
        CovariateMatrix::try_new(x, n_obs, n_vars)?,
        SurvivalData::try_new(time, status)?,
        weights.map(Weights::try_new).transpose()?,
        None,
    )?;
    let config = ElasticNetCVConfig::new(l1_ratio, n_lambda, n_folds)?;
    Ok(elastic_net_cox_cv_inner(&input, &config))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_soft_threshold() {
        assert!((soft_threshold(5.0, 2.0) - 3.0).abs() < 1e-10);
        assert!((soft_threshold(-5.0, 2.0) - (-3.0)).abs() < 1e-10);
        assert!((soft_threshold(1.0, 2.0) - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_elastic_net_config() {
        let config = ElasticNetConfig::lasso(0.1).unwrap();
        assert_eq!(config.l1_ratio, 1.0);

        let config = ElasticNetConfig::ridge(0.1).unwrap();
        assert_eq!(config.l1_ratio, 0.0);
    }

    #[test]
    fn test_elastic_net_cox_basic() {
        use crate::internal::typed_inputs::{CovariateMatrix, CoxRegressionInput, SurvivalData};

        let x = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        let time = vec![1.0, 2.0, 3.0, 4.0];
        let status = vec![1, 1, 0, 1];
        let config = ElasticNetConfig::new(0.1, 0.5, 100, 1e-5, true, false).unwrap();

        let input = CoxRegressionInput::try_new(
            CovariateMatrix::try_new(x, 4, 2).unwrap(),
            SurvivalData::try_new(time, status).unwrap(),
            None,
            None,
        )
        .unwrap();

        let result = elastic_net_cox_typed(&input, &config).unwrap();
        assert_eq!(result.coefficients.len(), 2);

        let unstandardized_config =
            ElasticNetConfig::new(0.1, 0.5, 100, 1e-5, false, false).expect("config is valid");
        let unstandardized = elastic_net_cox_typed(&input, &unstandardized_config).unwrap();
        assert_eq!(unstandardized.coefficients.len(), 2);
        assert!(unstandardized.scale_factors.is_none());
    }

    #[test]
    fn test_elastic_net_deviance_uses_shifted_risk_scores_for_large_offsets() {
        let x = vec![0.0, 0.0, 0.0];
        let time = vec![1.0, 2.0, 3.0];
        let status = vec![1, 0, 1];
        let weights = vec![1.0, 1.0, 1.0];
        let offset = vec![710.0, 709.0, 708.0];
        let data = ElasticNetData {
            x: &x,
            n: 3,
            p: 1,
            time: &time,
            status: &status,
            weights: &weights,
            offset: &offset,
        };

        let deviance = compute_cox_deviance(&data, &[0.0]);
        let expected = 2.0 * (1.0 + (-1.0_f64).exp() + (-2.0_f64).exp()).ln();
        assert!(deviance.is_finite());
        assert!((deviance - expected).abs() < 1e-12);

        let (gradient, hessian_diag) = compute_cox_gradient_hessian(&data, &[0.0]);
        assert!(gradient.iter().all(|value| value.is_finite()));
        assert!(hessian_diag.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn test_elastic_net_risk_sets_include_equal_times() {
        let x = vec![0.0, 2.0, 2.0];
        let time = vec![1.0, 1.0, 2.0];
        let status = vec![1, 0, 0];
        let weights = vec![1.0, 1.0, 1.0];
        let offset = vec![0.0, 0.0, 0.0];
        let data = ElasticNetData {
            x: &x,
            n: 3,
            p: 1,
            time: &time,
            status: &status,
            weights: &weights,
            offset: &offset,
        };

        let (gradient, _) = compute_cox_gradient_hessian(&data, &[0.0]);
        assert!((gradient[0] + 4.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_elastic_net_path_and_cv_smoke() {
        let mut rng = crate::internal::rng::Rng::with_seed(1111);
        let (n, p) = (40, 6);
        let x: Vec<f64> = (0..n * p).map(|_| rng.f64() * 2.0 - 1.0).collect();
        let time: Vec<f64> = (0..n).map(|_| (rng.usize(1..=20) as f64) * 0.5).collect();
        let status: Vec<i32> = (0..n).map(|_| i32::from(rng.f64() < 0.7)).collect();
        let input = CoxRegressionInput::try_new(
            CovariateMatrix::try_new(x, n, p).unwrap(),
            SurvivalData::try_new(time, status).unwrap(),
            None,
            None,
        )
        .unwrap();
        let path_cfg = ElasticNetPathConfig::new(0.5, 6, None, 100, 1e-6).unwrap();
        let path = elastic_net_cox_path_typed(&input, Some(&path_cfg)).unwrap();
        assert_eq!(path.lambdas.len(), 6);
        assert!(path.deviances.iter().all(|d| d.is_finite()));

        let cv_cfg = ElasticNetCVConfig::new(0.5, 6, 4).unwrap();
        let (lmin, l1se, means, ses) = elastic_net_cox_cv_typed(&input, Some(&cv_cfg)).unwrap();
        assert!(lmin.is_finite() && l1se.is_finite());
        assert_eq!(means.len(), 6);
        assert_eq!(ses.len(), 6);
    }
}
