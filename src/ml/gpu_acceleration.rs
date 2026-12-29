use pyo3::prelude::*;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

use super::utils::detach_gil;

static GPU_AVAILABLE: AtomicBool = AtomicBool::new(false);

fn available_cpu_count() -> usize {
    std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", eq, eq_int, from_py_object)]
pub enum ComputeBackend {
    CPU,
    CUDA,
    OpenCL,
    Metal,
    Vulkan,
    Auto,
}

#[pymethods]
impl ComputeBackend {
    fn __repr__(&self) -> String {
        match self {
            ComputeBackend::CPU => "ComputeBackend.CPU".to_string(),
            ComputeBackend::CUDA => "ComputeBackend.CUDA".to_string(),
            ComputeBackend::OpenCL => "ComputeBackend.OpenCL".to_string(),
            ComputeBackend::Metal => "ComputeBackend.Metal".to_string(),
            ComputeBackend::Vulkan => "ComputeBackend.Vulkan".to_string(),
            ComputeBackend::Auto => "ComputeBackend.Auto".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct GPUConfig {
    #[pyo3(get, set)]
    pub backend: ComputeBackend,
    #[pyo3(get, set)]
    pub device_id: usize,
    #[pyo3(get, set)]
    pub n_threads: usize,
    #[pyo3(get, set)]
    pub batch_size: usize,
    #[pyo3(get, set)]
    pub memory_limit_mb: usize,
    #[pyo3(get, set)]
    pub use_mixed_precision: bool,
}

#[pymethods]
impl GPUConfig {
    #[new]
    #[pyo3(signature = (backend=ComputeBackend::Auto, device_id=0, n_threads=0, batch_size=256, memory_limit_mb=0, use_mixed_precision=false))]
    pub fn new(
        backend: ComputeBackend,
        device_id: usize,
        n_threads: usize,
        batch_size: usize,
        memory_limit_mb: usize,
        use_mixed_precision: bool,
    ) -> Self {
        let n_threads = if n_threads == 0 {
            available_cpu_count()
        } else {
            n_threads
        };
        Self {
            backend,
            device_id,
            n_threads,
            batch_size,
            memory_limit_mb,
            use_mixed_precision,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct DeviceInfo {
    #[pyo3(get)]
    pub name: String,
    #[pyo3(get)]
    pub backend: ComputeBackend,
    #[pyo3(get)]
    pub memory_total_mb: usize,
    #[pyo3(get)]
    pub memory_available_mb: usize,
    #[pyo3(get)]
    pub compute_units: usize,
    #[pyo3(get)]
    pub is_available: bool,
}

#[pymethods]
impl DeviceInfo {
    fn __repr__(&self) -> String {
        format!(
            "DeviceInfo(name='{}', memory={}MB, compute_units={}, available={})",
            self.name, self.memory_total_mb, self.compute_units, self.is_available
        )
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ParallelCoxResult {
    #[pyo3(get)]
    pub coefficients: Vec<f64>,
    #[pyo3(get)]
    pub standard_errors: Vec<f64>,
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[pyo3(get)]
    pub computation_time_ms: f64,
    #[pyo3(get)]
    pub backend_used: ComputeBackend,
    #[pyo3(get)]
    pub n_iterations: usize,
    #[pyo3(get)]
    pub converged: bool,
}

#[pymethods]
impl ParallelCoxResult {
    fn __repr__(&self) -> String {
        format!(
            "ParallelCoxResult(n_coef={}, ll={:.4}, time={:.2}ms, backend={:?})",
            self.coefficients.len(),
            self.log_likelihood,
            self.computation_time_ms,
            self.backend_used
        )
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct BatchPredictionResult {
    #[pyo3(get)]
    pub predictions: Vec<f64>,
    #[pyo3(get)]
    pub survival_probabilities: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub computation_time_ms: f64,
    #[pyo3(get)]
    pub batch_size_used: usize,
    #[pyo3(get)]
    pub backend_used: ComputeBackend,
}

#[pymethods]
impl BatchPredictionResult {
    fn __repr__(&self) -> String {
        format!(
            "BatchPredictionResult(n={}, time={:.2}ms, backend={:?})",
            self.predictions.len(),
            self.computation_time_ms,
            self.backend_used
        )
    }
}

#[inline]
fn clamped_row_lp(xi: &[f64], coefficients: &[f64]) -> f64 {
    xi.iter()
        .zip(coefficients.iter())
        .map(|(&xv, &c)| xv * c)
        .sum::<f64>()
        .clamp(
            crate::constants::LINEAR_PRED_CLAMP_MIN,
            crate::constants::LINEAR_PRED_CLAMP_MAX,
        )
}

#[inline]
fn map_maybe_par<T: Sync, R: Send>(
    slice: &[T],
    use_par: bool,
    f: impl Fn(usize, &T) -> R + Sync + Send,
) -> Vec<R> {
    if use_par {
        slice.par_iter().enumerate().map(|(i, x)| f(i, x)).collect()
    } else {
        slice.iter().enumerate().map(|(i, x)| f(i, x)).collect()
    }
}

fn parallel_matrix_vector_mult(matrix: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    map_maybe_par(matrix, matrix.len() * vector.len() >= 4096, |_, row| {
        row.iter().zip(vector.iter()).map(|(&a, &b)| a * b).sum()
    })
}

fn parallel_exp_sum(values: &[f64]) -> f64 {
    let clamped_exp = |&v: &f64| {
        v.clamp(
            crate::constants::LINEAR_PRED_CLAMP_MIN,
            crate::constants::LINEAR_PRED_CLAMP_MAX,
        )
        .exp()
    };
    if values.len() >= 4096 {
        values.par_iter().map(clamped_exp).sum()
    } else {
        values.iter().map(clamped_exp).sum()
    }
}

fn parallel_log_likelihood(
    x: &[Vec<f64>],
    time: &[f64],
    event: &[usize],
    coefficients: &[f64],
) -> f64 {
    let n = x.len();
    if n == 0 {
        return 0.0;
    }

    let linear_pred = map_maybe_par(x, n * coefficients.len() >= 4096, |_, xi| {
        clamped_row_lp(xi, coefficients)
    });

    let mut sorted_indices: Vec<usize> = (0..n).collect();
    sorted_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let mut log_likelihood = 0.0;
    let mut risk_set_sum = 0.0;

    for &i in &sorted_indices {
        let lp = linear_pred[i];
        risk_set_sum += lp.exp();
        if event[i] == 1 && risk_set_sum > crate::constants::DIVISION_FLOOR {
            log_likelihood += lp - risk_set_sum.ln();
        }
    }

    log_likelihood
}

fn parallel_gradient_hessian(
    x: &[Vec<f64>],
    time: &[f64],
    event: &[usize],
    coefficients: &[f64],
    regularization: f64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = x.len();
    let p = if n > 0 { x[0].len() } else { 0 };

    if n == 0 || p == 0 {
        return (Vec::new(), Vec::new());
    }

    let exp_pred = map_maybe_par(x, n * p >= 4096, |_, xi| {
        clamped_row_lp(xi, coefficients).exp()
    });

    let mut sorted_indices: Vec<usize> = (0..n).collect();
    sorted_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let mut gradient = vec![0.0; p];
    let mut hessian_flat = vec![0.0; p * p];

    let mut risk_set_sum = 0.0;
    let mut risk_set_x = vec![0.0; p];
    let mut risk_set_x2 = vec![0.0; p * p];
    let mut mean_x = vec![0.0; p];

    for &i in &sorted_indices {
        let ep = exp_pred[i];
        let xi = &x[i];
        risk_set_sum += ep;
        for j in 0..p {
            let w_xij = ep * xi[j];
            risk_set_x[j] += w_xij;
            let row = j * p;
            for k in j..p {
                risk_set_x2[row + k] += w_xij * xi[k];
            }
        }

        if event[i] == 1 && risk_set_sum > crate::constants::DIVISION_FLOOR {
            let inv_risk = 1.0 / risk_set_sum;
            for j in 0..p {
                let mj = risk_set_x[j] * inv_risk;
                mean_x[j] = mj;
                gradient[j] += xi[j] - mj;
            }
            for j in 0..p {
                let mj = mean_x[j];
                let row = j * p;
                for k in j..p {
                    hessian_flat[row + k] -= risk_set_x2[row + k] * inv_risk - mj * mean_x[k];
                }
            }
        }
    }

    let mut hessian = vec![vec![0.0; p]; p];
    for j in 0..p {
        gradient[j] -= regularization * coefficients[j];
        let row = j * p;
        hessian[j][j] = hessian_flat[row + j] - regularization;
        for k in (j + 1)..p {
            let v = hessian_flat[row + k];
            hessian[j][k] = v;
            hessian[k][j] = v;
        }
    }

    (gradient, hessian)
}

#[pyfunction]
pub fn get_available_devices() -> PyResult<Vec<DeviceInfo>> {
    let mut devices = Vec::new();
    let cpu_count = available_cpu_count();

    devices.push(DeviceInfo {
        name: format!("CPU ({cpu_count} cores)"),
        backend: ComputeBackend::CPU,
        memory_total_mb: 0,
        memory_available_mb: 0,
        compute_units: cpu_count,
        is_available: true,
    });

    Ok(devices)
}

fn resolve_compute_backend(backend: ComputeBackend) -> PyResult<ComputeBackend> {
    match backend {
        ComputeBackend::CPU | ComputeBackend::Auto => Ok(ComputeBackend::CPU),
        ComputeBackend::CUDA => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "CUDA backend is not available: this build only implements the CPU backend",
        )),
        ComputeBackend::OpenCL => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "OpenCL backend is not available: this build only implements the CPU backend",
        )),
        ComputeBackend::Metal => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Metal backend is not available: this build only implements the CPU backend",
        )),
        ComputeBackend::Vulkan => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Vulkan backend is not available: this build only implements the CPU backend",
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (backend=ComputeBackend::Auto))]
pub fn is_gpu_available(backend: ComputeBackend) -> PyResult<bool> {
    match backend {
        ComputeBackend::CPU => Ok(true),
        ComputeBackend::Auto => Ok(GPU_AVAILABLE.load(Ordering::SeqCst)),
        _ => Ok(false),
    }
}

#[pyfunction]
#[pyo3(signature = (x, time, event, config=None))]
pub fn parallel_cox_regression(
    x: Vec<Vec<f64>>,
    time: Vec<f64>,
    event: Vec<usize>,
    config: Option<GPUConfig>,
) -> PyResult<ParallelCoxResult> {
    let start_time = std::time::Instant::now();

    let n = x.len();
    if n == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "input data cannot be empty",
        ));
    }

    let config =
        config.unwrap_or_else(|| GPUConfig::new(ComputeBackend::Auto, 0, 0, 256, 0, false));

    let backend_used = resolve_compute_backend(config.backend)?;

    let (coefficients, standard_errors, log_likelihood, n_iterations, converged) =
        detach_gil(|| {
            let p = x[0].len();
            let regularization = 0.01;
            let max_iter = 100;
            let tol = crate::constants::CONVERGENCE_EPSILON;

            let mut sorted_indices: Vec<usize> = (0..n).collect();
            sorted_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

            let event_sorted: Vec<usize> = sorted_indices.iter().map(|&i| event[i]).collect();

            // Column-major sorted layout enables register-accumulated per-feature sweeps
            // parallelized across features with zero inner-loop memory writes.
            let x_cols_sorted: Vec<Vec<f64>> = (0..p)
                .into_par_iter()
                .map(|j| {
                    sorted_indices
                        .iter()
                        .map(|&i| x[i].get(j).copied().unwrap_or(0.0))
                        .collect()
                })
                .collect();

            let mut coefficients = vec![0.0; p];
            let mut linear_pred = vec![0.0; n];
            let mut exp_pred = vec![0.0; n];
            let mut inv_risk_at_event = vec![0.0; n];

            let mut converged = false;
            let mut n_iterations = 0;

            let use_par_features = p > 1 && n * p >= 8192;

            let eval_feature_grad_hess = |col: &[f64], ep: &[f64], inv_r: &[f64]| -> (f64, f64) {
                let mut rx = 0.0;
                let mut rx2 = 0.0;
                let mut grad = 0.0;
                let mut hess = 0.0;
                for pos in 0..col.len() {
                    let xij = col[pos];
                    let w_xij = ep[pos] * xij;
                    rx += w_xij;
                    rx2 += w_xij * xij;
                    let ir = inv_r[pos];
                    if ir > 0.0 {
                        let mean_x = rx * ir;
                        grad += xij - mean_x;
                        hess -= rx2 * ir - mean_x * mean_x;
                    }
                }
                (grad, hess)
            };

            let fill_linear_pred = |coefficients: &[f64], linear_pred: &mut [f64]| {
                linear_pred.fill(0.0);
                for (j, &c) in coefficients.iter().enumerate() {
                    if c != 0.0 {
                        for (lp, &xv) in linear_pred.iter_mut().zip(x_cols_sorted[j].iter()) {
                            *lp += xv * c;
                        }
                    }
                }
            };

            for iter in 0..max_iter {
                n_iterations = iter + 1;

                if p == 0 {
                    converged = true;
                    break;
                }

                fill_linear_pred(&coefficients, &mut linear_pred);

                let mut risk_set_sum = 0.0;
                for pos in 0..n {
                    let lp = linear_pred[pos].clamp(
                        crate::constants::LINEAR_PRED_CLAMP_MIN,
                        crate::constants::LINEAR_PRED_CLAMP_MAX,
                    );
                    let ep = lp.exp();
                    exp_pred[pos] = ep;
                    risk_set_sum += ep;
                    inv_risk_at_event[pos] = if event_sorted[pos] == 1
                        && risk_set_sum > crate::constants::DIVISION_FLOOR
                    {
                        1.0 / risk_set_sum
                    } else {
                        0.0
                    };
                }

                let updates = map_maybe_par(&x_cols_sorted, use_par_features, |j, col| {
                    let (g, h) = eval_feature_grad_hess(col, &exp_pred, &inv_risk_at_event);
                    let g_reg = g - regularization * coefficients[j];
                    let h_reg = h - regularization;
                    if h_reg.abs() > crate::constants::DIVISION_FLOOR {
                        (-g_reg / h_reg).clamp(-1.0, 1.0)
                    } else {
                        0.0
                    }
                });

                let mut max_update: f64 = 0.0;
                for (coef, u) in coefficients.iter_mut().zip(updates) {
                    *coef += u;
                    max_update = max_update.max(u.abs());
                }

                if max_update < tol {
                    converged = true;
                    break;
                }
            }

            // Single final fused pass for log_likelihood and diagonal Hessian (for standard errors).
            fill_linear_pred(&coefficients, &mut linear_pred);

            let mut risk_set_sum = 0.0;
            let mut log_likelihood = 0.0;
            for pos in 0..n {
                let lp = linear_pred[pos].clamp(
                    crate::constants::LINEAR_PRED_CLAMP_MIN,
                    crate::constants::LINEAR_PRED_CLAMP_MAX,
                );
                let ep = lp.exp();
                exp_pred[pos] = ep;
                risk_set_sum += ep;
                if event_sorted[pos] == 1 && risk_set_sum > crate::constants::DIVISION_FLOOR {
                    log_likelihood += lp - risk_set_sum.ln();
                    inv_risk_at_event[pos] = 1.0 / risk_set_sum;
                } else {
                    inv_risk_at_event[pos] = 0.0;
                }
            }

            let standard_errors = map_maybe_par(&x_cols_sorted, use_par_features, |_, col| {
                let (_, h) = eval_feature_grad_hess(col, &exp_pred, &inv_risk_at_event);
                let h_reg = h - regularization;
                if h_reg.abs() > crate::constants::DIVISION_FLOOR {
                    (-1.0 / h_reg).sqrt()
                } else {
                    f64::NAN
                }
            });

            (
                coefficients,
                standard_errors,
                log_likelihood,
                n_iterations,
                converged,
            )
        });

    let computation_time_ms = start_time.elapsed().as_secs_f64() * 1000.0;

    Ok(ParallelCoxResult {
        coefficients,
        standard_errors,
        log_likelihood,
        computation_time_ms,
        backend_used,
        n_iterations,
        converged,
    })
}

#[pyfunction]
#[pyo3(signature = (x, coefficients, time_points, config=None))]
pub fn batch_predict_survival(
    x: Vec<Vec<f64>>,
    coefficients: Vec<f64>,
    time_points: Vec<f64>,
    config: Option<GPUConfig>,
) -> PyResult<BatchPredictionResult> {
    let start_time = std::time::Instant::now();

    let n = x.len();
    if n == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "input data cannot be empty",
        ));
    }

    let config =
        config.unwrap_or_else(|| GPUConfig::new(ComputeBackend::Auto, 0, 0, 256, 0, false));

    let backend_used = resolve_compute_backend(config.backend)?;

    let batch_size_used = config.batch_size.min(n);

    let (predictions, survival_probabilities) = detach_gil(|| {
        let predictions: Vec<f64> = x
            .par_iter()
            .map(|xi| {
                let linear_pred: f64 = xi
                    .iter()
                    .zip(coefficients.iter())
                    .map(|(&xv, &c)| xv * c)
                    .sum();
                linear_pred
                    .clamp(
                        crate::constants::LINEAR_PRED_CLAMP_MIN,
                        crate::constants::LINEAR_PRED_CLAMP_MAX,
                    )
                    .exp()
            })
            .collect();

        let baseline_hazard = 0.1;

        let survival_probabilities: Vec<Vec<f64>> = predictions
            .par_iter()
            .map(|&risk| {
                let neg_rate = -baseline_hazard * risk;
                time_points.iter().map(|&t| (neg_rate * t).exp()).collect()
            })
            .collect();

        (predictions, survival_probabilities)
    });

    let computation_time_ms = start_time.elapsed().as_secs_f64() * 1000.0;

    Ok(BatchPredictionResult {
        predictions,
        survival_probabilities,
        computation_time_ms,
        batch_size_used,
        backend_used,
    })
}

#[pyfunction]
#[pyo3(signature = (matrices, vectors))]
pub fn parallel_matrix_operations(
    matrices: Vec<Vec<Vec<f64>>>,
    vectors: Vec<Vec<f64>>,
) -> PyResult<Vec<Vec<f64>>> {
    let n = matrices.len();
    if n != vectors.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "matrices and vectors must have the same length",
        ));
    }

    let results: Vec<Vec<f64>> = detach_gil(|| {
        matrices
            .par_iter()
            .zip(vectors.par_iter())
            .map(|(matrix, vector)| parallel_matrix_vector_mult(matrix, vector))
            .collect()
    });

    Ok(results)
}

#[pyfunction]
#[pyo3(signature = (n_samples, n_features, config=None))]
pub fn benchmark_compute_backend(
    n_samples: usize,
    n_features: usize,
    config: Option<GPUConfig>,
) -> PyResult<std::collections::HashMap<String, f64>> {
    let config =
        config.unwrap_or_else(|| GPUConfig::new(ComputeBackend::Auto, 0, 0, 256, 0, false));
    let _backend_used = resolve_compute_backend(config.backend)?;

    let results = detach_gil(|| {
        let mut results = std::collections::HashMap::new();

        let x: Vec<Vec<f64>> = (0..n_samples)
            .map(|i| {
                (0..n_features)
                    .map(|j| (i * n_features + j) as f64 * 0.01)
                    .collect()
            })
            .collect();
        let time: Vec<f64> = (0..n_samples).map(|i| (i + 1) as f64).collect();
        let event: Vec<usize> = (0..n_samples).map(|i| i % 2).collect();
        let coefficients: Vec<f64> = (0..n_features).map(|j| 0.1 * (j as f64 + 1.0)).collect();

        let start = std::time::Instant::now();
        parallel_log_likelihood(&x, &time, &event, &coefficients);
        results.insert(
            "log_likelihood_ms".to_string(),
            start.elapsed().as_secs_f64() * 1000.0,
        );

        let start = std::time::Instant::now();
        parallel_exp_sum(&coefficients);
        results.insert(
            "exp_sum_ms".to_string(),
            start.elapsed().as_secs_f64() * 1000.0,
        );

        let start = std::time::Instant::now();
        let (_grad, _hess) = parallel_gradient_hessian(&x, &time, &event, &coefficients, 0.01);
        results.insert(
            "gradient_hessian_ms".to_string(),
            start.elapsed().as_secs_f64() * 1000.0,
        );

        results.insert("n_samples".to_string(), n_samples as f64);
        results.insert("n_features".to_string(), n_features as f64);
        results.insert("n_threads".to_string(), config.n_threads as f64);
        results
    });

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_available_devices() {
        let devices = get_available_devices().unwrap();
        assert!(!devices.is_empty());
        assert!(devices.iter().any(|d| d.backend == ComputeBackend::CPU));
        assert!(!devices.iter().any(|d| d.backend == ComputeBackend::CUDA));
        assert!(!is_gpu_available(ComputeBackend::CUDA).unwrap());
    }

    #[test]
    fn test_unavailable_gpu_backend_errors() {
        let config = GPUConfig::new(ComputeBackend::CUDA, 0, 4, 256, 1024, false);
        let result = parallel_cox_regression(
            vec![vec![1.0], vec![2.0]],
            vec![1.0, 2.0],
            vec![1, 0],
            Some(config),
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_parallel_cox_regression() {
        let x = vec![
            vec![1.0, 0.5],
            vec![2.0, 1.0],
            vec![1.5, 0.7],
            vec![0.5, 1.5],
            vec![2.5, 0.3],
        ];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let event = vec![1, 0, 1, 1, 0];

        let result = parallel_cox_regression(x, time, event, None).unwrap();
        assert!(!result.coefficients.is_empty());
        assert!(result.computation_time_ms > 0.0);
        assert!(result.log_likelihood.is_finite());
    }

    #[test]
    fn test_batch_predict_survival() {
        let x = vec![vec![1.0, 0.5], vec![2.0, 1.0], vec![1.5, 0.7]];
        let coefficients = vec![0.5, -0.3];
        let time_points = vec![1.0, 2.0, 5.0, 10.0];

        let result = batch_predict_survival(x, coefficients, time_points, None).unwrap();
        assert_eq!(result.predictions.len(), 3);
        assert_eq!(result.survival_probabilities.len(), 3);
        assert!(result.computation_time_ms >= 0.0);
    }
}
