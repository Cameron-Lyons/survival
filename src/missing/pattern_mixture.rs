use std::collections::BTreeMap;

use pyo3::prelude::*;
use rayon::prelude::*;

use crate::constants::normal_ci_bounds_95;
use crate::missing::detach_if_python;

type CoxEstimate = (Vec<f64>, Vec<f64>);
type SensitivityResult = (f64, Vec<f64>, Vec<f64>);

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct PatternMixtureResult {
    #[pyo3(get)]
    pub pattern_coefficients: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub pattern_se: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub pattern_weights: Vec<f64>,
    #[pyo3(get)]
    pub averaged_coefficients: Vec<f64>,
    #[pyo3(get)]
    pub averaged_se: Vec<f64>,
    #[pyo3(get)]
    pub averaged_ci_lower: Vec<f64>,
    #[pyo3(get)]
    pub averaged_ci_upper: Vec<f64>,
    #[pyo3(get)]
    pub n_patterns: usize,
    #[pyo3(get)]
    pub pattern_sizes: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum SensitivityAnalysisType {
    TiltingModel,
    SelectionModel,
    DeltaAdjustment,
}

#[cfg(feature = "python")]
#[pymethods]
impl SensitivityAnalysisType {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "tilting" | "tiltingmodel" => Ok(SensitivityAnalysisType::TiltingModel),
            "selection" | "selectionmodel" => Ok(SensitivityAnalysisType::SelectionModel),
            "delta" | "deltaadjustment" => Ok(SensitivityAnalysisType::DeltaAdjustment),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown sensitivity analysis type",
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
    dropout_pattern,
    dropout_time=None
))]
pub fn pattern_mixture_model(
    time: Vec<f64>,
    status: Vec<i32>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    dropout_pattern: Vec<i32>,
    dropout_time: Option<Vec<f64>>,
) -> PyResult<PatternMixtureResult> {
    if time.len() != n_obs || status.len() != n_obs || dropout_pattern.len() != n_obs {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All arrays must have length n_obs",
        ));
    }
    if let Some(ref dt) = dropout_time
        && dt.len() != n_obs
    {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "dropout_time must have length n_obs when provided",
        ));
    }
    if x.len() != n_obs * n_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x must have length n_obs * n_vars",
        ));
    }

    Ok(detach_if_python(move || {
        let mut pattern_groups: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (i, &p) in dropout_pattern.iter().enumerate() {
            pattern_groups.entry(p).or_default().push(i);
        }

        let groups: Vec<Vec<usize>> = pattern_groups.into_values().collect();
        let n_patterns = groups.len();

        let fit_group = |pattern_idx: &Vec<usize>| -> (usize, f64, Vec<f64>, Vec<f64>) {
            let n_pattern = pattern_idx.len();
            let weight = n_pattern as f64 / n_obs as f64;
            if n_pattern < n_vars + 1 {
                return (
                    n_pattern,
                    weight,
                    vec![0.0; n_vars],
                    vec![f64::INFINITY; n_vars],
                );
            }

            let pattern_time: Vec<f64> = pattern_idx.iter().map(|&i| time[i]).collect();
            let pattern_status: Vec<i32> = pattern_idx.iter().map(|&i| status[i]).collect();
            let mut pattern_x = Vec::with_capacity(n_pattern * n_vars);
            for &i in pattern_idx {
                pattern_x.extend_from_slice(&x[i * n_vars..(i + 1) * n_vars]);
            }

            let mut indices: Vec<usize> = (0..n_pattern).collect();
            indices.sort_by(|&a, &b| pattern_time[b].total_cmp(&pattern_time[a]));

            let (coef, se) =
                fit_cox_pattern_indexed(&pattern_status, &pattern_x, &indices, n_pattern, n_vars);
            (n_pattern, weight, coef, se)
        };

        let fitted: Vec<(usize, f64, Vec<f64>, Vec<f64>)> = if n_patterns > 1 && n_obs >= 200 {
            groups.par_iter().map(fit_group).collect()
        } else {
            groups.iter().map(fit_group).collect()
        };

        let mut pattern_coefficients = Vec::with_capacity(n_patterns);
        let mut pattern_se = Vec::with_capacity(n_patterns);
        let mut pattern_weights = Vec::with_capacity(n_patterns);
        let mut pattern_sizes = Vec::with_capacity(n_patterns);

        for (size, weight, coef, se) in fitted {
            pattern_sizes.push(size);
            pattern_weights.push(weight);
            pattern_coefficients.push(coef);
            pattern_se.push(se);
        }

        let mut averaged_coef = vec![0.0; n_vars];
        for (coef, &weight) in pattern_coefficients.iter().zip(pattern_weights.iter()) {
            for j in 0..n_vars {
                averaged_coef[j] += coef[j] * weight;
            }
        }

        let mut averaged_var = vec![0.0; n_vars];
        for (i, (coef, se)) in pattern_coefficients
            .iter()
            .zip(pattern_se.iter())
            .enumerate()
        {
            let weight = pattern_weights[i];
            for j in 0..n_vars {
                let within_var = se[j] * se[j];
                let diff = coef[j] - averaged_coef[j];
                let between_var = diff * diff;
                averaged_var[j] += weight * (within_var + between_var);
            }
        }

        let averaged_se: Vec<f64> = averaged_var.iter().map(|&v| v.sqrt()).collect();
        let (averaged_ci_lower, averaged_ci_upper) =
            normal_ci_bounds_95(&averaged_coef, &averaged_se);

        PatternMixtureResult {
            pattern_coefficients,
            pattern_se,
            pattern_weights,
            averaged_coefficients: averaged_coef,
            averaged_se,
            averaged_ci_lower,
            averaged_ci_upper,
            n_patterns,
            pattern_sizes,
        }
    }))
}

fn fit_cox_pattern_indexed(
    status: &[i32],
    x: &[f64],
    indices: &[usize],
    n_obs: usize,
    n_vars: usize,
) -> CoxEstimate {
    if !status.contains(&1) {
        return (vec![0.0; n_vars], vec![f64::INFINITY; n_vars]);
    }

    let mut beta = vec![0.0; n_vars];
    let max_iter = 25;
    let tol = 1e-6;

    let mut exp_eta = vec![0.0; n_obs];
    let mut gradient = vec![0.0; n_vars];
    let mut hessian_diag = vec![0.0; n_vars];
    let mut weighted_x = vec![0.0; n_vars];
    let mut weighted_x_sq = vec![0.0; n_vars];

    for _ in 0..max_iter {
        for i in 0..n_obs {
            let row = &x[i * n_vars..(i + 1) * n_vars];
            let mut e = 0.0;
            for j in 0..n_vars {
                e += row[j] * beta[j];
            }
            exp_eta[i] = e.clamp(-500.0, 500.0).exp();
        }

        gradient.fill(0.0);
        hessian_diag.fill(0.0);
        weighted_x.fill(0.0);
        weighted_x_sq.fill(0.0);
        let mut risk_sum = 0.0;

        for &i in indices {
            let row = &x[i * n_vars..(i + 1) * n_vars];
            let w = exp_eta[i];
            risk_sum += w;
            for j in 0..n_vars {
                let xij = row[j];
                let wx = w * xij;
                weighted_x[j] += wx;
                weighted_x_sq[j] += wx * xij;
            }

            if status[i] == 1 && risk_sum > 0.0 {
                let inv_risk = 1.0 / risk_sum;
                for j in 0..n_vars {
                    let x_bar = weighted_x[j] * inv_risk;
                    let x_sq_bar = weighted_x_sq[j] * inv_risk;
                    gradient[j] += row[j] - x_bar;
                    hessian_diag[j] += x_sq_bar - x_bar * x_bar;
                }
            }
        }

        let mut max_change: f64 = 0.0;
        for j in 0..n_vars {
            if hessian_diag[j].abs() > 1e-10 {
                let update = gradient[j] / hessian_diag[j];
                beta[j] += update;
                max_change = max_change.max(update.abs());
            }
        }

        if max_change < tol {
            break;
        }
    }

    for i in 0..n_obs {
        let row = &x[i * n_vars..(i + 1) * n_vars];
        let mut e = 0.0;
        for j in 0..n_vars {
            e += row[j] * beta[j];
        }
        exp_eta[i] = e.clamp(-500.0, 500.0).exp();
    }

    hessian_diag.fill(0.0);
    weighted_x.fill(0.0);
    weighted_x_sq.fill(0.0);
    let mut risk_sum = 0.0;

    for &i in indices {
        let row = &x[i * n_vars..(i + 1) * n_vars];
        let w = exp_eta[i];
        risk_sum += w;
        for j in 0..n_vars {
            let xij = row[j];
            let wx = w * xij;
            weighted_x[j] += wx;
            weighted_x_sq[j] += wx * xij;
        }

        if status[i] == 1 && risk_sum > 0.0 {
            let inv_risk = 1.0 / risk_sum;
            for j in 0..n_vars {
                let x_bar = weighted_x[j] * inv_risk;
                let x_sq_bar = weighted_x_sq[j] * inv_risk;
                hessian_diag[j] += x_sq_bar - x_bar * x_bar;
            }
        }
    }

    let se = hessian_diag
        .iter()
        .map(|&info| {
            if info > 1e-10 {
                (1.0 / info).sqrt()
            } else {
                f64::INFINITY
            }
        })
        .collect();

    (beta, se)
}

#[pyfunction]
#[pyo3(signature = (
    time,
    status,
    x,
    n_obs,
    n_vars,
    dropout_pattern,
    delta_values,
    analysis_type=SensitivityAnalysisType::DeltaAdjustment
))]
pub fn sensitivity_analysis(
    time: Vec<f64>,
    status: Vec<i32>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    dropout_pattern: Vec<i32>,
    delta_values: Vec<f64>,
    analysis_type: SensitivityAnalysisType,
) -> PyResult<Vec<SensitivityResult>> {
    Ok(detach_if_python(move || {
        let mut indices: Vec<usize> = (0..n_obs).collect();
        indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

        let eval_delta = |&delta: &f64| -> SensitivityResult {
            let adjusted_result = match analysis_type {
                SensitivityAnalysisType::DeltaAdjustment => delta_adjustment_model_indexed(
                    &status,
                    &x,
                    &indices,
                    n_obs,
                    n_vars,
                    &dropout_pattern,
                    delta,
                ),
                SensitivityAnalysisType::TiltingModel => tilting_model_indexed(
                    &status,
                    &x,
                    &indices,
                    n_obs,
                    n_vars,
                    &dropout_pattern,
                    delta,
                ),
                SensitivityAnalysisType::SelectionModel => selection_model_indexed(
                    &status,
                    &x,
                    &indices,
                    n_obs,
                    n_vars,
                    &dropout_pattern,
                    delta,
                ),
            };
            (delta, adjusted_result.0, adjusted_result.1)
        };

        if delta_values.len() > 1 && n_obs >= 200 {
            delta_values.par_iter().map(eval_delta).collect()
        } else {
            delta_values.iter().map(eval_delta).collect()
        }
    }))
}

fn delta_adjustment_model_indexed(
    status: &[i32],
    x: &[f64],
    indices: &[usize],
    n_obs: usize,
    n_vars: usize,
    dropout_pattern: &[i32],
    delta: f64,
) -> CoxEstimate {
    let mut adjusted_x = x.to_vec();
    for i in 0..n_obs {
        if dropout_pattern[i] > 0 {
            let shift = delta * dropout_pattern[i] as f64;
            let row = &mut adjusted_x[i * n_vars..(i + 1) * n_vars];
            for val in row.iter_mut() {
                *val += shift;
            }
        }
    }
    fit_cox_pattern_indexed(status, &adjusted_x, indices, n_obs, n_vars)
}

fn tilting_model_indexed(
    status: &[i32],
    x: &[f64],
    indices: &[usize],
    n_obs: usize,
    n_vars: usize,
    dropout_pattern: &[i32],
    tilt_param: f64,
) -> CoxEstimate {
    let weights: Vec<f64> = dropout_pattern
        .iter()
        .map(|&p| (tilt_param * p as f64).exp())
        .collect();

    let total_weight: f64 = weights.iter().sum();
    let scale = n_obs as f64 / total_weight;
    let normalized_weights: Vec<f64> = weights.iter().map(|&w| w * scale).collect();

    fit_weighted_cox_indexed(status, x, &normalized_weights, indices, n_obs, n_vars)
}

fn selection_model_indexed(
    status: &[i32],
    x: &[f64],
    indices: &[usize],
    n_obs: usize,
    n_vars: usize,
    dropout_pattern: &[i32],
    selection_param: f64,
) -> CoxEstimate {
    let mut ipw_weights = vec![1.0; n_obs];
    for i in 0..n_obs {
        if dropout_pattern[i] > 0 {
            let linear_pred: f64 = x[i * n_vars..(i + 1) * n_vars].iter().sum();
            let dropout_prob = 1.0 / (1.0 + (-selection_param * linear_pred).exp());
            ipw_weights[i] = 1.0 / dropout_prob.max(0.01);
        }
    }

    fit_weighted_cox_indexed(status, x, &ipw_weights, indices, n_obs, n_vars)
}

fn fit_weighted_cox_indexed(
    status: &[i32],
    x: &[f64],
    weights: &[f64],
    indices: &[usize],
    n_obs: usize,
    n_vars: usize,
) -> CoxEstimate {
    let mut beta = vec![0.0; n_vars];
    let max_iter = 25;
    let tol = 1e-6;

    let mut exp_eta = vec![0.0; n_obs];
    let mut gradient = vec![0.0; n_vars];
    let mut hessian_diag = vec![0.0; n_vars];
    let mut weighted_x = vec![0.0; n_vars];
    let mut weighted_x_sq = vec![0.0; n_vars];

    for _ in 0..max_iter {
        for i in 0..n_obs {
            let row = &x[i * n_vars..(i + 1) * n_vars];
            let mut e = 0.0;
            for j in 0..n_vars {
                e += row[j] * beta[j];
            }
            exp_eta[i] = e.clamp(-500.0, 500.0).exp();
        }

        gradient.fill(0.0);
        hessian_diag.fill(0.0);
        weighted_x.fill(0.0);
        weighted_x_sq.fill(0.0);
        let mut risk_sum = 0.0;

        for &i in indices {
            let row = &x[i * n_vars..(i + 1) * n_vars];
            let wi = weights[i];
            let we = wi * exp_eta[i];
            risk_sum += we;
            for j in 0..n_vars {
                let xij = row[j];
                let wex = we * xij;
                weighted_x[j] += wex;
                weighted_x_sq[j] += wex * xij;
            }

            if status[i] == 1 && risk_sum > 0.0 {
                let inv_risk = 1.0 / risk_sum;
                for j in 0..n_vars {
                    let x_bar = weighted_x[j] * inv_risk;
                    let x_sq_bar = weighted_x_sq[j] * inv_risk;
                    gradient[j] += wi * (row[j] - x_bar);
                    hessian_diag[j] += wi * (x_sq_bar - x_bar * x_bar);
                }
            }
        }

        let mut max_change: f64 = 0.0;
        for j in 0..n_vars {
            if hessian_diag[j].abs() > 1e-10 {
                let update = gradient[j] / hessian_diag[j];
                beta[j] += update;
                max_change = max_change.max(update.abs());
            }
        }

        if max_change < tol {
            break;
        }
    }

    let se = hessian_diag
        .iter()
        .map(|&h| {
            if h.abs() > 1e-10 {
                (1.0 / h).sqrt()
            } else {
                f64::INFINITY
            }
        })
        .collect();

    (beta, se)
}

#[pyfunction]
pub fn tipping_point_analysis(
    time: Vec<f64>,
    status: Vec<i32>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    dropout_pattern: Vec<i32>,
    coef_index: usize,
    target_value: f64,
    delta_range: (f64, f64),
    n_steps: usize,
) -> PyResult<Option<f64>> {
    if coef_index >= n_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "coef_index must be less than n_vars",
        ));
    }

    Ok(detach_if_python(move || {
        let mut indices: Vec<usize> = (0..n_obs).collect();
        indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

        let delta_step = (delta_range.1 - delta_range.0) / n_steps as f64;
        let mut adjusted_x = vec![0.0; x.len()];
        let mut prev_coef = None;
        let mut prev_delta = None;

        for i in 0..=n_steps {
            let delta = delta_range.0 + i as f64 * delta_step;
            adjusted_x.copy_from_slice(&x);
            for row_idx in 0..n_obs {
                if dropout_pattern[row_idx] > 0 {
                    let shift = delta * dropout_pattern[row_idx] as f64;
                    let row = &mut adjusted_x[row_idx * n_vars..(row_idx + 1) * n_vars];
                    for val in row.iter_mut() {
                        *val += shift;
                    }
                }
            }

            let (coef, _) = fit_cox_pattern_indexed(&status, &adjusted_x, &indices, n_obs, n_vars);
            let current_coef = coef[coef_index];

            if let Some(prev) = prev_coef
                && ((prev < target_value && current_coef >= target_value)
                    || (prev > target_value && current_coef <= target_value))
            {
                let frac = (target_value - prev) / (current_coef - prev);
                if let Some(prev_delta) = prev_delta {
                    let tipping_delta = prev_delta + frac * delta_step;
                    return Some(tipping_delta);
                }
            }

            prev_coef = Some(current_coef);
            prev_delta = Some(delta);
        }

        None
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pattern_mixture_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let status = vec![1, 0, 1, 0, 1, 0, 1, 0];
        let x = vec![
            1.0, 0.5, 0.0, 1.2, 1.0, 0.0, 0.0, 0.8, 1.0, 1.5, 0.0, 0.3, 1.0, 0.9, 0.0, 1.1,
        ];
        let dropout = vec![0, 0, 0, 1, 1, 1, 2, 2];

        let result = pattern_mixture_model(time, status, x, 8, 2, dropout, None).unwrap();

        assert!(result.n_patterns >= 1);
        assert_eq!(result.averaged_coefficients.len(), 2);
    }

    #[test]
    fn test_sensitivity_analysis() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let status = vec![1, 0, 1, 0, 1];
        let x = vec![1.0, 0.0, 1.0, 0.0, 1.0];
        let dropout = vec![0, 0, 1, 1, 0];
        let deltas = vec![-0.5, 0.0, 0.5];

        let results = sensitivity_analysis(
            time,
            status,
            x,
            5,
            1,
            dropout,
            deltas,
            SensitivityAnalysisType::DeltaAdjustment,
        )
        .unwrap();

        assert_eq!(results.len(), 3);
    }
}
