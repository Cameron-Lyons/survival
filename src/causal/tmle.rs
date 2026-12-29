use pyo3::prelude::*;
use rayon::prelude::*;

use crate::constants::{DIVISION_FLOOR, normal_ci_95};
use crate::internal::statistical::normal_sf;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct TMLEConfig {
    #[pyo3(get, set)]
    pub n_folds: usize,
    #[pyo3(get, set)]
    pub trimming: f64,
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub tol: f64,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl TMLEConfig {
    #[new]
    #[pyo3(signature = (
        n_folds=5,
        trimming=0.01,
        max_iter=100,
        tol=1e-6,
        seed=None
    ))]
    pub fn new(
        n_folds: usize,
        trimming: f64,
        max_iter: usize,
        tol: f64,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if n_folds < 2 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "n_folds must be at least 2",
            ));
        }
        Ok(Self {
            n_folds,
            trimming,
            max_iter,
            tol,
            seed,
        })
    }
}

fn flatten_covariates(covariates: &[Vec<f64>]) -> (Vec<f64>, usize) {
    let n = covariates.len();
    let p = covariates[0].len();
    let mut flat = Vec::with_capacity(n * p);
    for row in covariates {
        flat.extend_from_slice(&row[..p]);
    }
    (flat, p)
}

fn fit_logistic_and_predict(
    x_flat: &[f64],
    n: usize,
    p: usize,
    treatment: &[i32],
    max_iter: usize,
    tol: f64,
    trimming: f64,
) -> Vec<f64> {
    let mut coeffs = vec![0.0; p];
    let mut grad = vec![0.0; p];
    let mut intercept = 0.0;
    let learning_rate = 0.1 / n as f64;

    for _ in 0..max_iter {
        grad.fill(0.0);
        let mut grad_intercept = 0.0;

        for i in 0..n {
            let row = &x_flat[i * p..(i + 1) * p];
            let mut logit = intercept;
            for j in 0..p {
                logit += row[j] * coeffs[j];
            }
            let pred = 1.0 / (1.0 + (-logit).exp());
            let error = treatment[i] as f64 - pred;
            grad_intercept += error;
            for j in 0..p {
                grad[j] += error * row[j];
            }
        }

        let mut max_change: f64 = 0.0;
        for j in 0..p {
            let change = learning_rate * grad[j];
            coeffs[j] += change;
            max_change = max_change.max(change.abs());
        }
        let intercept_change = learning_rate * grad_intercept;
        intercept += intercept_change;
        max_change = max_change.max(intercept_change.abs());

        if max_change < tol {
            break;
        }
    }

    (0..n)
        .map(|i| {
            let row = &x_flat[i * p..(i + 1) * p];
            let mut logit = intercept;
            for j in 0..p {
                logit += row[j] * coeffs[j];
            }
            let prob = 1.0 / (1.0 + (-logit).exp());
            prob.clamp(trimming, 1.0 - trimming)
        })
        .collect()
}

fn precompute_x_stats(x_flat: &[f64], n: usize, p: usize) -> (Vec<f64>, Vec<f64>) {
    let inv_n = 1.0 / n as f64;
    let mut x_mean = vec![0.0; p];
    for i in 0..n {
        let row = &x_flat[i * p..(i + 1) * p];
        for j in 0..p {
            x_mean[j] += row[j];
        }
    }
    for m in &mut x_mean {
        *m *= inv_n;
    }

    let mut denom = vec![0.0; p];
    for i in 0..n {
        let row = &x_flat[i * p..(i + 1) * p];
        for j in 0..p {
            let xc = row[j] - x_mean[j];
            denom[j] += xc * xc;
        }
    }

    let inv_denom: Vec<f64> = denom
        .iter()
        .map(|&d| {
            if d.abs() > crate::constants::DIVISION_FLOOR {
                1.0 / d
            } else {
                0.0
            }
        })
        .collect();

    (x_mean, inv_denom)
}

fn fit_linear_with_stats(
    x_flat: &[f64],
    n: usize,
    p: usize,
    x_mean: &[f64],
    inv_denom: &[f64],
    y: &[f64],
) -> (Vec<f64>, f64) {
    let y_mean = y.iter().sum::<f64>() / n as f64;
    let mut num = vec![0.0; p];
    for i in 0..n {
        let row = &x_flat[i * p..(i + 1) * p];
        let yc = y[i] - y_mean;
        for j in 0..p {
            num[j] += (row[j] - x_mean[j]) * yc;
        }
    }

    let mut coeffs = vec![0.0; p];
    let mut mean_dot = 0.0;
    for j in 0..p {
        let c = num[j] * inv_denom[j];
        coeffs[j] = c;
        mean_dot += x_mean[j] * c;
    }

    (coeffs, y_mean - mean_dot)
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct TMLEResult {
    #[pyo3(get)]
    pub ate: f64,
    #[pyo3(get)]
    pub se: f64,
    #[pyo3(get)]
    pub ci_lower: f64,
    #[pyo3(get)]
    pub ci_upper: f64,
    #[pyo3(get)]
    pub pvalue: f64,
    #[pyo3(get)]
    pub influence_function: Vec<f64>,
    #[pyo3(get)]
    pub n_obs: usize,
}

#[pymethods]
impl TMLEResult {
    fn __repr__(&self) -> String {
        format!(
            "TMLEResult(ATE={:.4}, SE={:.4}, p={:.4})",
            self.ate, self.se, self.pvalue
        )
    }

    #[cfg(feature = "python")]
    fn is_significant(&self, alpha: f64) -> bool {
        self.pvalue < alpha
    }
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    treatment,
    outcome,
    config=None
))]
pub fn tmle_ate(
    covariates: Vec<Vec<f64>>,
    treatment: Vec<i32>,
    outcome: Vec<f64>,
    config: Option<TMLEConfig>,
) -> PyResult<TMLEResult> {
    let config = match config {
        Some(config) => config,
        None => TMLEConfig::new(5, 0.01, 100, 1e-6, None)?,
    };

    let n = covariates.len();
    if n == 0 || treatment.len() != n || outcome.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All inputs must have the same non-zero length",
        ));
    }

    Ok(crate::causal::detach_gil(move || {
        let (x_flat, p) = flatten_covariates(&covariates);
        drop(covariates);

        let propensity = fit_logistic_and_predict(
            &x_flat,
            n,
            p,
            &treatment,
            config.max_iter,
            config.tol,
            config.trimming,
        );
        let (x_mean, inv_denom) = precompute_x_stats(&x_flat, n, p);
        let (q_coeffs, q_intercept) =
            fit_linear_with_stats(&x_flat, n, p, &x_mean, &inv_denom, &outcome);

        let mut q_initial = Vec::with_capacity(n);
        let mut num = 0.0;
        let mut denom = 0.0;
        for i in 0..n {
            let row = &x_flat[i * p..(i + 1) * p];
            let mut q = q_intercept;
            for j in 0..p {
                q += row[j] * q_coeffs[j];
            }
            q_initial.push(q);
            let clever = if treatment[i] == 1 {
                1.0 / propensity[i]
            } else {
                -1.0 / (1.0 - propensity[i])
            };
            num += clever * (outcome[i] - q);
            denom += clever * clever;
        }

        let epsilon = if denom.abs() > crate::constants::DIVISION_FLOOR {
            num / denom
        } else {
            0.0
        };

        let mut diff_sum = 0.0;
        for &p_i in propensity.iter().take(n) {
            let h1 = 1.0 / p_i;
            let h0 = -1.0 / (1.0 - p_i);
            diff_sum += epsilon * (h1 - h0);
        }
        let ate = diff_sum / n as f64;

        let mut var_sum = 0.0;
        let mut influence_function = Vec::with_capacity(n);
        for i in 0..n {
            let h1 = 1.0 / propensity[i];
            let h0 = -1.0 / (1.0 - propensity[i]);
            let q1 = q_initial[i] + epsilon * h1;
            let q0 = q_initial[i] + epsilon * h0;
            let d = if treatment[i] == 1 {
                (outcome[i] - q1) * h1
            } else {
                (outcome[i] - q0) * h0
            };
            let if_i = d + q1 - q0 - ate;
            var_sum += if_i * if_i;
            influence_function.push(if_i);
        }

        let se = (var_sum / (n * (n - 1)) as f64).sqrt();
        let z = ate / se.max(DIVISION_FLOOR);
        let pvalue = 2.0 * normal_sf(z.abs());
        let (ci_lower, ci_upper) = normal_ci_95(ate, se);

        TMLEResult {
            ate,
            se,
            ci_lower,
            ci_upper,
            pvalue,
            influence_function,
            n_obs: n,
        }
    }))
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct TMLESurvivalResult {
    #[pyo3(get)]
    pub survival_diff: Vec<f64>,
    #[pyo3(get)]
    pub time_points: Vec<f64>,
    #[pyo3(get)]
    pub se: Vec<f64>,
    #[pyo3(get)]
    pub ci_lower: Vec<f64>,
    #[pyo3(get)]
    pub ci_upper: Vec<f64>,
    #[pyo3(get)]
    pub rmst_diff: f64,
    #[pyo3(get)]
    pub rmst_se: f64,
}

#[pymethods]
impl TMLESurvivalResult {
    fn __repr__(&self) -> String {
        format!(
            "TMLESurvivalResult(n_times={}, rmst_diff={:.4})",
            self.time_points.len(),
            self.rmst_diff
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    treatment,
    time,
    event,
    time_points=None,
    config=None
))]
pub fn tmle_survival(
    covariates: Vec<Vec<f64>>,
    treatment: Vec<i32>,
    time: Vec<f64>,
    event: Vec<i32>,
    time_points: Option<Vec<f64>>,
    config: Option<TMLEConfig>,
) -> PyResult<TMLESurvivalResult> {
    let config = match config {
        Some(config) => config,
        None => TMLEConfig::new(5, 0.01, 100, 1e-6, None)?,
    };

    let n = covariates.len();
    if n == 0 || treatment.len() != n || time.len() != n || event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All inputs must have the same non-zero length",
        ));
    }

    Ok(crate::causal::detach_gil(move || {
        let max_time = time.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let time_points =
            time_points.unwrap_or_else(|| (1..=10).map(|i| max_time * i as f64 / 10.0).collect());

        let (x_flat, p) = flatten_covariates(&covariates);
        drop(covariates);

        let propensity = fit_logistic_and_predict(
            &x_flat,
            n,
            p,
            &treatment,
            config.max_iter,
            config.tol,
            config.trimming,
        );

        let (x_mean, inv_denom) = precompute_x_stats(&x_flat, n, p);

        // Precompute time-invariant clever covariates and h1/h0 once.
        let mut h1 = Vec::with_capacity(n);
        let mut h0 = Vec::with_capacity(n);
        let mut clever = Vec::with_capacity(n);
        let mut clever_denom = 0.0;
        let mut h_diff_mean = 0.0;

        for i in 0..n {
            let h1i = 1.0 / propensity[i];
            let h0i = -1.0 / (1.0 - propensity[i]);
            let ci = if treatment[i] == 1 { h1i } else { h0i };
            h1.push(h1i);
            h0.push(h0i);
            clever.push(ci);
            clever_denom += ci * ci;
            h_diff_mean += h1i - h0i;
        }
        h_diff_mean /= n as f64;
        let inv_clever_denom = if clever_denom.abs() > crate::constants::DIVISION_FLOOR {
            1.0 / clever_denom
        } else {
            0.0
        };
        let inv_n_nm1 = 1.0 / (n * (n - 1)) as f64;

        let eval_time = |&t: &f64| {
            let mut y_sum = 0.0;
            for i in 0..n {
                let y = if time[i] > t {
                    1.0
                } else if event[i] == 1 {
                    0.0
                } else {
                    0.5
                };
                y_sum += y;
            }
            let y_mean = y_sum / n as f64;

            let mut num = vec![0.0; p];
            for i in 0..n {
                let y = if time[i] > t {
                    1.0
                } else if event[i] == 1 {
                    0.0
                } else {
                    0.5
                };
                let yc = y - y_mean;
                let row = &x_flat[i * p..(i + 1) * p];
                for j in 0..p {
                    num[j] += (row[j] - x_mean[j]) * yc;
                }
            }

            let mut q_coeffs = vec![0.0; p];
            let mut mean_dot = 0.0;
            for j in 0..p {
                let c = num[j] * inv_denom[j];
                q_coeffs[j] = c;
                mean_dot += x_mean[j] * c;
            }
            let q_intercept = y_mean - mean_dot;

            let mut q_initial = Vec::with_capacity(n);
            let mut eps_num = 0.0;
            for i in 0..n {
                let row = &x_flat[i * p..(i + 1) * p];
                let mut q = q_intercept;
                for j in 0..p {
                    q += row[j] * q_coeffs[j];
                }
                q_initial.push(q);
                let y = if time[i] > t {
                    1.0
                } else if event[i] == 1 {
                    0.0
                } else {
                    0.5
                };
                eps_num += clever[i] * (y - q);
            }

            let epsilon = eps_num * inv_clever_denom;
            let diff = epsilon * h_diff_mean;

            let mut var_sum = 0.0;
            for i in 0..n {
                let y = if time[i] > t {
                    1.0
                } else if event[i] == 1 {
                    0.0
                } else {
                    0.5
                };
                let q1 = q_initial[i] + epsilon * h1[i];
                let q0 = q_initial[i] + epsilon * h0[i];
                let d = if treatment[i] == 1 {
                    (y - q1) * h1[i]
                } else {
                    (y - q0) * h0[i]
                };
                let if_i = d + q1 - q0 - diff;
                var_sum += if_i * if_i;
            }

            let se = (var_sum * inv_n_nm1).sqrt();
            let (lower, upper) = normal_ci_95(diff, se);
            (diff, se, lower, upper)
        };

        let per_time: Vec<(f64, f64, f64, f64)> =
            if time_points.len() > 1 && n * time_points.len() >= 1024 {
                time_points.par_iter().map(eval_time).collect()
            } else {
                time_points.iter().map(eval_time).collect()
            };

        let mut survival_diff = Vec::with_capacity(per_time.len());
        let mut se_vec = Vec::with_capacity(per_time.len());
        let mut ci_lower = Vec::with_capacity(per_time.len());
        let mut ci_upper = Vec::with_capacity(per_time.len());

        for (d, s, lo, hi) in per_time {
            survival_diff.push(d);
            se_vec.push(s);
            ci_lower.push(lo);
            ci_upper.push(hi);
        }

        let mut rmst_diff = 0.0;
        for i in 1..time_points.len() {
            let dt = time_points[i] - time_points[i - 1];
            let avg_diff = (survival_diff[i] + survival_diff[i - 1]) * 0.5;
            rmst_diff += dt * avg_diff;
        }

        let rmst_se = se_vec.iter().map(|&s| s * s).sum::<f64>().sqrt() / time_points.len() as f64;

        TMLESurvivalResult {
            survival_diff,
            time_points,
            se: se_vec,
            ci_lower,
            ci_upper,
            rmst_diff,
            rmst_se,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_validation() {
        let result = TMLEConfig::new(1, 0.01, 100, 1e-6, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_tmle_ate() {
        let covariates = vec![
            vec![1.0, 2.0],
            vec![1.5, 2.5],
            vec![2.0, 3.0],
            vec![2.5, 3.5],
            vec![3.0, 4.0],
        ];
        let treatment = vec![0, 1, 0, 1, 1];
        let outcome = vec![1.0, 2.0, 1.5, 2.5, 3.0];

        let result = tmle_ate(covariates, treatment, outcome, None).unwrap();
        assert!(result.se > 0.0);
    }

    #[test]
    fn test_tmle_ate_dimension_mismatch() {
        let covariates = vec![vec![1.0], vec![2.0]];
        let treatment = vec![0, 1, 0];
        let outcome = vec![1.0, 2.0];
        let result = tmle_ate(covariates, treatment, outcome, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_tmle_ate_empty_input() {
        let result = tmle_ate(vec![], vec![], vec![], None);
        assert!(result.is_err());
    }

    #[test]
    fn test_tmle_ate_output_properties() {
        let covariates = vec![
            vec![1.0, 0.5],
            vec![0.0, 1.0],
            vec![1.5, 0.3],
            vec![0.2, 0.8],
            vec![1.1, 0.6],
            vec![0.3, 1.2],
            vec![0.9, 0.4],
            vec![0.5, 0.9],
            vec![1.3, 0.7],
            vec![0.1, 1.1],
        ];
        let treatment = vec![1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
        let outcome = vec![2.0, 1.0, 2.5, 1.5, 3.0, 0.5, 2.2, 1.3, 2.8, 0.8];

        let result = tmle_ate(covariates, treatment, outcome, None).unwrap();
        assert!(result.se >= 0.0);
        assert!(result.pvalue >= 0.0 && result.pvalue <= 1.0);
        assert!(result.ci_lower <= result.ate);
        assert!(result.ci_upper >= result.ate);
        assert_eq!(result.n_obs, 10);
        assert_eq!(result.influence_function.len(), 10);
        assert!(result.ate.is_finite());
    }

    #[test]
    fn test_tmle_ate_custom_config() {
        let covariates = vec![
            vec![1.0],
            vec![2.0],
            vec![3.0],
            vec![4.0],
            vec![5.0],
            vec![6.0],
        ];
        let treatment = vec![1, 0, 1, 0, 1, 0];
        let outcome = vec![3.0, 1.0, 4.0, 2.0, 5.0, 1.5];

        let config = TMLEConfig::new(2, 0.05, 200, 1e-8, Some(42)).unwrap();
        let result = tmle_ate(covariates, treatment, outcome, Some(config)).unwrap();
        assert!(result.ate.is_finite());
        assert!(result.se.is_finite());
    }

    #[test]
    fn test_tmle_survival_basic() {
        let covariates = vec![
            vec![1.0, 0.5],
            vec![0.0, 1.0],
            vec![1.5, 0.3],
            vec![0.2, 0.8],
            vec![1.1, 0.6],
            vec![0.3, 1.2],
            vec![0.9, 0.4],
            vec![0.5, 0.9],
            vec![1.3, 0.7],
            vec![0.1, 1.1],
        ];
        let treatment = vec![1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let event = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];

        let result = tmle_survival(covariates, treatment, time, event, None, None).unwrap();
        assert!(!result.survival_diff.is_empty());
        assert!(!result.time_points.is_empty());
        assert_eq!(result.survival_diff.len(), result.time_points.len());
        assert_eq!(result.se.len(), result.time_points.len());
        assert_eq!(result.ci_lower.len(), result.time_points.len());
        assert_eq!(result.ci_upper.len(), result.time_points.len());
        assert!(result.rmst_se >= 0.0);
    }

    #[test]
    fn test_tmle_survival_custom_time_points() {
        let covariates = vec![
            vec![1.0],
            vec![2.0],
            vec![3.0],
            vec![4.0],
            vec![5.0],
            vec![6.0],
        ];
        let treatment = vec![1, 0, 1, 0, 1, 0];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let event = vec![1, 0, 1, 1, 0, 1];
        let time_points = vec![1.0, 3.0, 5.0];

        let result =
            tmle_survival(covariates, treatment, time, event, Some(time_points), None).unwrap();
        assert_eq!(result.time_points.len(), 3);
        assert_eq!(result.survival_diff.len(), 3);
    }

    #[test]
    fn test_tmle_survival_dimension_mismatch() {
        let covariates = vec![vec![1.0], vec![2.0]];
        let treatment = vec![1, 0, 1];
        let time = vec![1.0, 2.0];
        let event = vec![1, 0];
        let result = tmle_survival(covariates, treatment, time, event, None, None);
        assert!(result.is_err());
    }
}
