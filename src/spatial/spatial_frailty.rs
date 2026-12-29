use crate::constants::{PARALLEL_THRESHOLD_MEDIUM, exp_ci_bounds_95};
use crate::internal::matrix::invert_flat_square_matrix_with_fallback;
use crate::internal::sorting::descending_time_indices;
use crate::internal::statistical::normal_sf;
use crate::spatial::detach_if_python;
use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SpatialFrailtyResult {
    #[pyo3(get)]
    pub coefficients: Vec<f64>,
    #[pyo3(get)]
    pub std_errors: Vec<f64>,
    #[pyo3(get)]
    pub hazard_ratios: Vec<f64>,
    #[pyo3(get)]
    pub hr_ci_lower: Vec<f64>,
    #[pyo3(get)]
    pub hr_ci_upper: Vec<f64>,
    #[pyo3(get)]
    pub spatial_frailties: Vec<f64>,
    #[pyo3(get)]
    pub frailty_variance: f64,
    #[pyo3(get)]
    pub spatial_correlation: f64,
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[pyo3(get)]
    pub dic: f64,
    #[pyo3(get)]
    pub n_regions: usize,
    #[pyo3(get)]
    pub converged: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum SpatialCorrelationStructure {
    CAR,
    SAR,
    Exponential,
    Matern,
}

#[cfg(feature = "python")]
#[pymethods]
impl SpatialCorrelationStructure {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "car" | "conditional_autoregressive" => Ok(SpatialCorrelationStructure::CAR),
            "sar" | "simultaneous_autoregressive" => Ok(SpatialCorrelationStructure::SAR),
            "exponential" | "exp" => Ok(SpatialCorrelationStructure::Exponential),
            "matern" => Ok(SpatialCorrelationStructure::Matern),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown spatial correlation structure",
            )),
        }
    }
}

#[pyfunction]
#[pyo3(signature = (
    time,
    status,
    x,
    n_obs,
    n_vars,
    region_id,
    adjacency_matrix,
    n_regions,
    correlation_structure=SpatialCorrelationStructure::CAR,
    max_iter=100,
    tol=1e-6
))]
pub fn spatial_frailty_model(
    time: Vec<f64>,
    status: Vec<i32>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    region_id: Vec<usize>,
    adjacency_matrix: Vec<f64>,
    n_regions: usize,
    correlation_structure: SpatialCorrelationStructure,
    max_iter: usize,
    tol: f64,
) -> PyResult<SpatialFrailtyResult> {
    if time.len() != n_obs || status.len() != n_obs || region_id.len() != n_obs {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time, status, and region_id must have length n_obs",
        ));
    }
    if x.len() != n_obs * n_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x must have length n_obs * n_vars",
        ));
    }
    if adjacency_matrix.len() != n_regions * n_regions {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "adjacency_matrix must have length n_regions * n_regions",
        ));
    }

    Ok(detach_if_python(move || {
        let precision_diag = match correlation_structure {
            SpatialCorrelationStructure::CAR => {
                compute_car_precision_diag(&adjacency_matrix, n_regions)
            }
            SpatialCorrelationStructure::SAR => {
                compute_sar_precision_diag(&adjacency_matrix, n_regions, 0.5)
            }
            SpatialCorrelationStructure::Exponential | SpatialCorrelationStructure::Matern => {
                let full = compute_distance_precision(
                    &adjacency_matrix,
                    n_regions,
                    1.0,
                    correlation_structure,
                );
                (0..n_regions).map(|r| full[r * n_regions + r]).collect()
            }
        };

        // Hoist descending time sort and pack sorted arrays + region grouping once before EM.
        let indices = descending_time_indices(&time);
        let mut status_sorted = Vec::with_capacity(n_obs);
        let mut region_sorted = Vec::with_capacity(n_obs);
        let mut x_sorted = Vec::with_capacity(n_obs * n_vars);
        for &orig in &indices {
            status_sorted.push(status[orig]);
            region_sorted.push(region_id[orig]);
            x_sorted.extend_from_slice(&x[orig * n_vars..(orig + 1) * n_vars]);
        }

        let mut region_obs_by_region = vec![Vec::new(); n_regions];
        for (i, &region) in region_id.iter().enumerate().take(n_obs) {
            if region < n_regions {
                region_obs_by_region[region].push(i);
            }
        }

        let mut beta = vec![0.0; n_vars];
        let mut frailties = vec![0.0; n_regions];
        let mut frailty_variance = 1.0;
        let spatial_rho = 0.5;

        let mut converged = false;
        let mut log_lik = f64::NEG_INFINITY;

        // Reusable scratch buffers across EM iterations.
        let mut x_beta = vec![0.0; n_obs];
        let mut gradient = vec![0.0; n_vars];
        let mut hessian_diag = vec![0.0; n_vars];
        let mut weighted_x = vec![0.0; n_vars];
        let mut weighted_x_sq = vec![0.0; n_vars];
        let mut new_beta = vec![0.0; n_vars];

        for _iter in 0..max_iter {
            new_beta.copy_from_slice(&beta);

            for _ in 0..5 {
                gradient.fill(0.0);
                hessian_diag.fill(0.0);
                weighted_x.fill(0.0);
                weighted_x_sq.fill(0.0);
                let mut risk_sum = 0.0;

                for pos in 0..n_obs {
                    let row = &x_sorted[pos * n_vars..(pos + 1) * n_vars];
                    let mut e = frailties[region_sorted[pos]];
                    for j in 0..n_vars {
                        e += row[j] * new_beta[j];
                    }
                    let w = e.clamp(-500.0, 500.0).exp();
                    risk_sum += w;
                    for j in 0..n_vars {
                        let xij = row[j];
                        let wx = w * xij;
                        weighted_x[j] += wx;
                        weighted_x_sq[j] += wx * xij;
                    }

                    if status_sorted[pos] == 1 && risk_sum > 0.0 {
                        let inv_risk = 1.0 / risk_sum;
                        for j in 0..n_vars {
                            let x_bar = weighted_x[j] * inv_risk;
                            let x_sq_bar = weighted_x_sq[j] * inv_risk;
                            gradient[j] += row[j] - x_bar;
                            hessian_diag[j] += x_sq_bar - x_bar * x_bar;
                        }
                    }
                }

                for j in 0..n_vars {
                    if hessian_diag[j].abs() > 1e-10 {
                        new_beta[j] += 0.5 * gradient[j] / hessian_diag[j];
                    }
                }
            }

            // Compute x_beta once after beta updates; reused for frailty update & log-likelihood.
            for i in 0..n_obs {
                let row = &x[i * n_vars..(i + 1) * n_vars];
                let mut acc = 0.0;
                for j in 0..n_vars {
                    acc += row[j] * new_beta[j];
                }
                x_beta[i] = acc;
            }

            for r in 0..n_regions {
                let region_obs = &region_obs_by_region[r];
                if region_obs.is_empty() {
                    continue;
                }

                let mut frailty_grad = 0.0;
                let mut frailty_hess = 0.0;
                let f_r = frailties[r];

                for &i in region_obs {
                    let exp_lp = (f_r + x_beta[i]).clamp(-500.0, 500.0).exp();
                    let term = exp_lp * time[i];
                    if status[i] == 1 {
                        frailty_grad += 1.0;
                    }
                    frailty_grad -= term;
                    frailty_hess += term;
                }

                let prior_precision = precision_diag[r] / frailty_variance;
                frailty_grad -= prior_precision * f_r;
                frailty_hess += prior_precision;

                if frailty_hess.abs() > 1e-10 {
                    frailties[r] += 0.5 * frailty_grad / frailty_hess;
                }
            }

            let mean_frailty: f64 = frailties.iter().sum::<f64>() / n_regions as f64;
            for f in frailties.iter_mut() {
                *f -= mean_frailty;
            }

            let new_frailty_var =
                (frailties.iter().map(|&f| f * f).sum::<f64>() / n_regions as f64).max(0.01);

            let mut new_loglik = 0.0;
            let mut risk_sum = 0.0;
            for pos in 0..n_obs {
                let orig = indices[pos];
                let clamped = (frailties[region_sorted[pos]] + x_beta[orig]).clamp(-500.0, 500.0);
                risk_sum += clamped.exp();
                if status_sorted[pos] == 1 && risk_sum > 0.0 {
                    new_loglik += clamped - risk_sum.ln();
                }
            }

            let max_change = beta
                .iter()
                .zip(new_beta.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);

            beta.copy_from_slice(&new_beta);
            frailty_variance = new_frailty_var;

            if (new_loglik - log_lik).abs() < tol && max_change < tol {
                converged = true;
                log_lik = new_loglik;
                break;
            }
            log_lik = new_loglik;
        }

        let se = compute_standard_errors_sorted(
            &status_sorted,
            &region_sorted,
            &x_sorted,
            &beta,
            &frailties,
            n_obs,
            n_vars,
            &mut weighted_x,
            &mut weighted_x_sq,
        );

        let hazard_ratios: Vec<f64> = beta.iter().map(|&b| b.exp()).collect();
        let (hr_ci_lower, hr_ci_upper) = exp_ci_bounds_95(&beta, &se);

        let p_d = 2.0 * (log_lik - compute_saturated_loglik(&time, &status));
        let dic = -2.0 * log_lik + 2.0 * p_d;

        SpatialFrailtyResult {
            coefficients: beta,
            std_errors: se,
            hazard_ratios,
            hr_ci_lower,
            hr_ci_upper,
            spatial_frailties: frailties,
            frailty_variance,
            spatial_correlation: spatial_rho,
            log_likelihood: log_lik,
            dic,
            n_regions,
            converged,
        }
    }))
}

fn compute_car_precision_diag(adjacency: &[f64], n: usize) -> Vec<f64> {
    if n > PARALLEL_THRESHOLD_MEDIUM {
        (0..n)
            .into_par_iter()
            .map(|i| adjacency[i * n..(i + 1) * n].iter().sum::<f64>())
            .collect()
    } else {
        (0..n)
            .map(|i| adjacency[i * n..(i + 1) * n].iter().sum::<f64>())
            .collect()
    }
}

fn compute_sar_precision_diag(adjacency: &[f64], n: usize, rho: f64) -> Vec<f64> {
    let row_sums: Vec<f64> = (0..n)
        .map(|i| adjacency[i * n..(i + 1) * n].iter().sum::<f64>().max(1.0))
        .collect();

    // Algebraically: sum_k (delta_{ik} - rho * w_{ij}) * (delta_{ki} - rho * w_{kj})
    // for diagonal i == j simplifies to: (1 - rho * w_{ii}) * (1 - rho * sum_k w_{ki}).
    let mut col_sum_w = vec![0.0; n];
    for k in 0..n {
        let inv_rs = 1.0 / row_sums[k];
        let row = &adjacency[k * n..(k + 1) * n];
        for j in 0..n {
            col_sum_w[j] += row[j] * inv_rs;
        }
    }

    (0..n)
        .map(|i| {
            let w_ii = adjacency[i * n + i] / row_sums[i];
            (1.0 - rho * w_ii) * (1.0 - rho * col_sum_w[i])
        })
        .collect()
}

fn compute_distance_precision(
    distances: &[f64],
    n: usize,
    range_param: f64,
    structure: SpatialCorrelationStructure,
) -> Vec<f64> {
    let cov_entry = |i: usize, j: usize| -> f64 {
        let d = distances[i * n + j];
        match structure {
            SpatialCorrelationStructure::Exponential => (-d / range_param).exp(),
            SpatialCorrelationStructure::Matern => {
                let scaled_d = 3.0_f64.sqrt() * d / range_param;
                if scaled_d < 1e-10 {
                    1.0
                } else {
                    ((1.0 + scaled_d) * (-scaled_d).exp()).max(0.0)
                }
            }
            _ => {
                if i == j {
                    1.0
                } else {
                    0.0
                }
            }
        }
    };
    if n == 0 {
        return Vec::new();
    }
    let mut covariance = vec![0.0; n * n];
    let fill_row = |(i, row): (usize, &mut [f64])| {
        for (j, slot) in row.iter_mut().enumerate() {
            *slot = cov_entry(i, j);
        }
    };
    if n > PARALLEL_THRESHOLD_MEDIUM {
        covariance.par_chunks_mut(n).enumerate().for_each(fill_row);
    } else {
        covariance.chunks_mut(n).enumerate().for_each(fill_row);
    }

    invert_flat_square_matrix_with_fallback(&covariance, n)
}

fn compute_saturated_loglik(_time: &[f64], _status: &[i32]) -> f64 {
    0.0
}

fn compute_standard_errors_sorted(
    status_sorted: &[i32],
    region_sorted: &[usize],
    x_sorted: &[f64],
    beta: &[f64],
    frailties: &[f64],
    n_obs: usize,
    n_vars: usize,
    weighted_x: &mut [f64],
    weighted_x_sq: &mut [f64],
) -> Vec<f64> {
    let mut info_diag = vec![0.0; n_vars];
    weighted_x.fill(0.0);
    weighted_x_sq.fill(0.0);
    let mut risk_sum = 0.0;

    for pos in 0..n_obs {
        let row = &x_sorted[pos * n_vars..(pos + 1) * n_vars];
        let mut e = frailties[region_sorted[pos]];
        for j in 0..n_vars {
            e += row[j] * beta[j];
        }
        let w = e.clamp(-500.0, 500.0).exp();
        risk_sum += w;
        for j in 0..n_vars {
            let xij = row[j];
            let wx = w * xij;
            weighted_x[j] += wx;
            weighted_x_sq[j] += wx * xij;
        }

        if status_sorted[pos] == 1 && risk_sum > 0.0 {
            let inv_risk = 1.0 / risk_sum;
            for j in 0..n_vars {
                let x_bar = weighted_x[j] * inv_risk;
                let x_sq_bar = weighted_x_sq[j] * inv_risk;
                info_diag[j] += x_sq_bar - x_bar * x_bar;
            }
        }
    }

    info_diag
        .iter()
        .map(|&info| {
            if info > 1e-10 {
                (1.0 / info).sqrt()
            } else {
                0.0
            }
        })
        .collect()
}

#[pyfunction]
pub fn compute_spatial_smoothed_rates(
    observed_events: Vec<f64>,
    expected_events: Vec<f64>,
    adjacency_matrix: Vec<f64>,
    n_regions: usize,
    smoothing_param: f64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if observed_events.len() != n_regions || expected_events.len() != n_regions {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "observed_events and expected_events must have length n_regions",
        ));
    }

    Ok(detach_if_python(move || {
        let raw_rates: Vec<f64> = observed_events
            .iter()
            .zip(expected_events.iter())
            .map(|(&o, &e)| if e > 0.0 { o / e } else { 0.0 })
            .collect();

        let eval_row = |i: usize| {
            let row = &adjacency_matrix[i * n_regions..(i + 1) * n_regions];
            let mut weighted_sum = raw_rates[i] * (1.0 - smoothing_param);
            let mut weight_sum = 1.0 - smoothing_param;

            for j in 0..n_regions {
                let w = row[j];
                if w > 0.0 {
                    weighted_sum += smoothing_param * w * raw_rates[j];
                    weight_sum += smoothing_param * w;
                }
            }
            weighted_sum / weight_sum
        };

        let smoothed_rates: Vec<f64> = if n_regions > PARALLEL_THRESHOLD_MEDIUM {
            (0..n_regions).into_par_iter().map(eval_row).collect()
        } else {
            (0..n_regions).map(eval_row).collect()
        };

        (raw_rates, smoothed_rates)
    }))
}

#[pyfunction]
pub fn moran_i_test(
    values: Vec<f64>,
    adjacency_matrix: Vec<f64>,
    n_regions: usize,
) -> PyResult<(f64, f64, f64)> {
    if values.len() != n_regions {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "values must have length n_regions",
        ));
    }

    Ok(detach_if_python(move || {
        let mean_val: f64 = values.iter().sum::<f64>() / n_regions as f64;
        let deviations: Vec<f64> = values.iter().map(|&v| v - mean_val).collect();

        let row_sums = |i: usize| -> (f64, f64) {
            let row = &adjacency_matrix[i * n_regions..(i + 1) * n_regions];
            let di = deviations[i];
            let (mut lw, mut ln) = (0.0, 0.0);
            for j in 0..n_regions {
                let w = row[j];
                lw += w;
                ln += w * di * deviations[j];
            }
            (lw, ln)
        };
        let (w_sum, numerator) = if n_regions > PARALLEL_THRESHOLD_MEDIUM {
            (0..n_regions)
                .into_par_iter()
                .map(row_sums)
                .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
        } else {
            (0..n_regions)
                .map(row_sums)
                .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
        };

        let denominator: f64 = deviations.iter().map(|&d| d * d).sum();

        let moran_i = if denominator > 0.0 && w_sum > 0.0 {
            (n_regions as f64 / w_sum) * (numerator / denominator)
        } else {
            0.0
        };

        let expected_i = -1.0 / (n_regions as f64 - 1.0);
        let var_i = (n_regions as f64).powi(2) / (w_sum.powi(2) * (n_regions as f64 - 1.0));
        let z_score = (moran_i - expected_i) / var_i.sqrt();
        let p_value = 2.0 * normal_sf(z_score.abs());

        (moran_i, z_score, p_value)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spatial_frailty_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let status = vec![1, 0, 1, 0, 1, 0];
        let x = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let region_id = vec![0, 0, 1, 1, 2, 2];
        let adjacency = vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];

        let result = spatial_frailty_model(
            time,
            status,
            x,
            6,
            1,
            region_id,
            adjacency,
            3,
            SpatialCorrelationStructure::CAR,
            50,
            1e-4,
        )
        .unwrap();

        assert_eq!(result.n_regions, 3);
        assert_eq!(result.spatial_frailties.len(), 3);
    }

    #[test]
    fn test_moran_i() {
        let values = vec![1.0, 2.0, 1.5, 2.5];
        let adjacency = vec![
            0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0,
        ];

        let (moran_i, _, p_value) = moran_i_test(values, adjacency, 4).unwrap();

        assert!((-1.0..=1.0).contains(&moran_i));
        assert!((0.0..=1.0).contains(&p_value));
    }
}
