use std::collections::HashSet;

use pyo3::prelude::*;
use rayon::prelude::*;

use crate::constants::normal_ci_bounds_95;
use crate::internal::matrix::solve_flat_linear_system;
use crate::internal::statistical::sample_normal;
use crate::missing::detach_if_python;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct MultipleImputationResult {
    #[pyo3(get)]
    pub pooled_coefficients: Vec<f64>,
    #[pyo3(get)]
    pub pooled_se: Vec<f64>,
    #[pyo3(get)]
    pub pooled_ci_lower: Vec<f64>,
    #[pyo3(get)]
    pub pooled_ci_upper: Vec<f64>,
    #[pyo3(get)]
    pub within_variance: Vec<f64>,
    #[pyo3(get)]
    pub between_variance: Vec<f64>,
    #[pyo3(get)]
    pub total_variance: Vec<f64>,
    #[pyo3(get)]
    pub fraction_missing_info: Vec<f64>,
    #[pyo3(get)]
    pub relative_efficiency: Vec<f64>,
    #[pyo3(get)]
    pub n_imputations: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum ImputationMethod {
    PMM,
    Regression,
    MICE,
    KNN,
}

#[cfg(feature = "python")]
#[pymethods]
impl ImputationMethod {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "pmm" | "predictive_mean_matching" => Ok(ImputationMethod::PMM),
            "regression" | "reg" => Ok(ImputationMethod::Regression),
            "mice" | "chained_equations" => Ok(ImputationMethod::MICE),
            "knn" | "k_nearest" => Ok(ImputationMethod::KNN),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown imputation method",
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
    missing_indicators,
    n_imputations=5,
    method=ImputationMethod::PMM,
    max_iter=20,
    seed=None
))]
pub fn multiple_imputation_survival(
    time: Vec<f64>,
    status: Vec<i32>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    missing_indicators: Vec<bool>,
    n_imputations: usize,
    method: ImputationMethod,
    max_iter: usize,
    seed: Option<u64>,
) -> PyResult<MultipleImputationResult> {
    if time.len() != n_obs || status.len() != n_obs {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and status must have length n_obs",
        ));
    }
    if x.len() != n_obs * n_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x must have length n_obs * n_vars",
        ));
    }
    if missing_indicators.len() != n_obs * n_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "missing_indicators must have length n_obs * n_vars",
        ));
    }

    let base_seed = seed.unwrap_or(12345);

    Ok(detach_if_python(move || {
        // Hoist descending time sort once across all imputations.
        let mut time_indices: Vec<usize> = (0..n_obs).collect();
        time_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

        let run_one = |m: usize| {
            let mut rng = crate::internal::rng::Rng::with_seed(base_seed + m as u64);
            let imputed_x = impute_dataset(
                &x,
                &missing_indicators,
                n_obs,
                n_vars,
                method,
                max_iter,
                &mut rng,
            );
            fit_cox_model_indexed(&status, &imputed_x, &time_indices, n_obs, n_vars)
        };

        let imputation_results: Vec<Vec<f64>> =
            if n_imputations > 1 && n_imputations.saturating_mul(n_obs * n_vars.max(1)) >= 4096 {
                (0..n_imputations).into_par_iter().map(run_one).collect()
            } else {
                (0..n_imputations).map(run_one).collect()
            };

        rubin_rules(&imputation_results, n_vars)
    }))
}

fn impute_dataset(
    x: &[f64],
    missing: &[bool],
    n_obs: usize,
    n_vars: usize,
    method: ImputationMethod,
    max_iter: usize,
    rng: &mut crate::internal::rng::Rng,
) -> Vec<f64> {
    let mut imputed = x.to_vec();

    for j in 0..n_vars {
        let mut col_missing = Vec::new();
        let mut col_observed = Vec::new();
        for i in 0..n_obs {
            if missing[i * n_vars + j] {
                col_missing.push(i);
            } else {
                col_observed.push(i);
            }
        }

        if col_missing.is_empty() || col_observed.is_empty() {
            continue;
        }

        match method {
            ImputationMethod::PMM => {
                impute_pmm(
                    &mut imputed,
                    &col_missing,
                    &col_observed,
                    j,
                    n_obs,
                    n_vars,
                    rng,
                );
            }
            ImputationMethod::Regression => {
                impute_regression_iters(
                    &mut imputed,
                    &col_missing,
                    &col_observed,
                    j,
                    n_vars,
                    1,
                    rng,
                );
            }
            ImputationMethod::MICE => {
                if max_iter > 0 {
                    impute_regression_iters(
                        &mut imputed,
                        &col_missing,
                        &col_observed,
                        j,
                        n_vars,
                        max_iter,
                        rng,
                    );
                }
            }
            ImputationMethod::KNN => {
                impute_knn(
                    &mut imputed,
                    &col_missing,
                    &col_observed,
                    j,
                    n_obs,
                    n_vars,
                    5,
                );
            }
        }
    }

    imputed
}

fn impute_pmm(
    x: &mut [f64],
    missing_idx: &[usize],
    observed_idx: &[usize],
    var_j: usize,
    _n_obs: usize,
    n_vars: usize,
    rng: &mut crate::internal::rng::Rng,
) {
    let n_observed = observed_idx.len();
    let k_donors = 5.min(n_observed);

    if k_donors >= n_observed {
        let observed_values: Vec<f64> = observed_idx
            .iter()
            .map(|&i| x[i * n_vars + var_j])
            .collect();
        for &i in missing_idx {
            let donor_idx = rng.usize(0..n_observed);
            x[i * n_vars + var_j] = observed_values[donor_idx];
        }
        return;
    }

    // Separate finite predictions from non-finite ones so 1D binary search is exact.
    let mut finite_pairs: Vec<(f64, f64)> = Vec::with_capacity(n_observed);
    let mut all_pairs: Vec<(f64, f64)> = Vec::with_capacity(n_observed);
    for &obs_i in observed_idx {
        let row = &x[obs_i * n_vars..(obs_i + 1) * n_vars];
        let mut pred = 0.0;
        for (k, &v) in row.iter().enumerate() {
            if k != var_j {
                pred += v;
            }
        }
        let val = row[var_j];
        all_pairs.push((pred, val));
        if pred.is_finite() {
            finite_pairs.push((pred, val));
        }
    }

    finite_pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let n_finite = finite_pairs.len();

    let mut fallback_dists: Vec<(f64, f64)> = Vec::new();
    let mut donors = [0.0f64; 5];

    for &i in missing_idx {
        let row = &x[i * n_vars..(i + 1) * n_vars];
        let mut other_pred = 0.0;
        for (k, &v) in row.iter().enumerate() {
            if k != var_j {
                other_pred += v;
            }
        }

        if other_pred.is_finite() && n_finite >= k_donors {
            let pos = finite_pairs.partition_point(|&(p, _)| p < other_pred);
            let mut left = pos;
            let mut right = pos;
            for slot in donors.iter_mut().take(k_donors) {
                let take_left = match (left > 0, right < n_finite) {
                    (true, true) => {
                        (other_pred - finite_pairs[left - 1].0)
                            <= (finite_pairs[right].0 - other_pred)
                    }
                    (true, false) => true,
                    (false, true) => false,
                    (false, false) => unreachable!(),
                };
                if take_left {
                    left -= 1;
                    *slot = finite_pairs[left].1;
                } else {
                    *slot = finite_pairs[right].1;
                    right += 1;
                }
            }
            let donor_idx = rng.usize(0..k_donors);
            x[i * n_vars + var_j] = donors[donor_idx];
        } else {
            fallback_dists.clear();
            fallback_dists.extend(
                all_pairs
                    .iter()
                    .map(|&(obs_pred, val)| ((other_pred - obs_pred).abs(), val)),
            );
            fallback_dists.select_nth_unstable_by(k_donors - 1, |a, b| a.0.total_cmp(&b.0));
            let donor_idx = rng.usize(0..k_donors);
            x[i * n_vars + var_j] = fallback_dists[donor_idx].1;
        }
    }
}

fn solve_spd_cholesky_or_fallback(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-12 {
                    return solve_flat_linear_system(a, b, n);
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    // Forward substitution: L y = b
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }

    // Backward substitution: L^T x = y
    let mut sol = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * sol[k];
        }
        sol[i] = sum / l[i * n + i];
    }

    if sol.iter().any(|v| !v.is_finite()) {
        return solve_flat_linear_system(a, b, n);
    }

    sol
}

fn impute_regression_iters(
    x: &mut [f64],
    missing_idx: &[usize],
    observed_idx: &[usize],
    var_j: usize,
    n_vars: usize,
    n_iters: usize,
    rng: &mut crate::internal::rng::Rng,
) {
    if n_vars < 2 {
        let mean_obs: f64 = observed_idx
            .iter()
            .map(|&i| x[i * n_vars + var_j])
            .sum::<f64>()
            / observed_idx.len() as f64;
        for &i in missing_idx {
            x[i * n_vars + var_j] = mean_obs;
        }
        return;
    }

    // Feature column map: index 0 is intercept (1.0), 1..p map to columns k != var_j.
    let p = n_vars;
    let pred_cols: Vec<usize> = (0..n_vars).filter(|&k| k != var_j).collect();

    let mut xtx = vec![0.0; p * p];
    let mut xty = vec![0.0; p];
    let mut row_buf = vec![0.0; p];
    row_buf[0] = 1.0;

    for &obs_i in observed_idx {
        let x_row = &x[obs_i * n_vars..(obs_i + 1) * n_vars];
        let y_i = x_row[var_j];
        for (idx, &col) in pred_cols.iter().enumerate() {
            row_buf[idx + 1] = x_row[col];
        }

        for j in 0..p {
            let rj = row_buf[j];
            xty[j] += rj * y_i;
            for k in 0..=j {
                xtx[j * p + k] += rj * row_buf[k];
            }
        }
    }

    for j in 0..p {
        xtx[j * p + j] += 0.001;
        for k in 0..j {
            xtx[k * p + j] = xtx[j * p + k];
        }
    }

    let beta = solve_spd_cholesky_or_fallback(&xtx, &xty, p);

    let mut residual_var = 0.0;
    for &obs_i in observed_idx {
        let x_row = &x[obs_i * n_vars..(obs_i + 1) * n_vars];
        let mut pred = beta[0];
        for (idx, &col) in pred_cols.iter().enumerate() {
            pred += x_row[col] * beta[idx + 1];
        }
        let diff = x_row[var_j] - pred;
        residual_var += diff * diff;
    }
    residual_var /= (observed_idx.len().saturating_sub(p)).max(1) as f64;
    let residual_sd = residual_var.sqrt();

    // Earlier MICE iterations overwrite the same missing entries with identical (beta, residual_sd);
    // advance RNG identically so the final draw is bit-for-bit identical while fitting once.
    if n_iters > 1 {
        let skipped = (n_iters - 1) * missing_idx.len();
        for _ in 0..skipped {
            let _ = sample_normal(rng);
        }
    }

    for &i in missing_idx {
        let x_row = &x[i * n_vars..(i + 1) * n_vars];
        let mut pred = beta[0];
        for (idx, &col) in pred_cols.iter().enumerate() {
            pred += x_row[col] * beta[idx + 1];
        }
        let noise = sample_normal(rng) * residual_sd;
        x[i * n_vars + var_j] = pred + noise;
    }
}

fn impute_knn(
    x: &mut [f64],
    missing_idx: &[usize],
    observed_idx: &[usize],
    var_j: usize,
    _n_obs: usize,
    n_vars: usize,
    k: usize,
) {
    let n_observed = observed_idx.len();
    let k_actual = k.min(n_observed);
    if k_actual == 0 {
        return;
    }

    if k_actual == n_observed {
        let mean_val: f64 = observed_idx
            .iter()
            .map(|&obs_i| x[obs_i * n_vars + var_j])
            .sum::<f64>()
            / n_observed as f64;
        for &i in missing_idx {
            x[i * n_vars + var_j] = mean_val;
        }
        return;
    }

    let x_ref: &[f64] = x;
    let compute_for_missing = |i: usize, distances: &mut Vec<(f64, usize, f64)>| -> f64 {
        let row_i = &x_ref[i * n_vars..(i + 1) * n_vars];
        distances.clear();
        for (obs_pos, &obs_i) in observed_idx.iter().enumerate() {
            let row_o = &x_ref[obs_i * n_vars..(obs_i + 1) * n_vars];
            let mut dist_sq = 0.0;
            for v in 0..n_vars {
                if v != var_j {
                    let d = row_i[v] - row_o[v];
                    dist_sq += d * d;
                }
            }
            distances.push((dist_sq, obs_pos, row_o[var_j]));
        }
        // Tie-break by original `observed_idx` position (`obs_pos`) to match stable `sort_by`.
        distances.select_nth_unstable_by(k_actual - 1, |a, b| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        });
        distances[..k_actual].iter().map(|(_, _, v)| v).sum::<f64>() / k_actual as f64
    };

    let imputed_vals: Vec<f64> = if missing_idx.len() * n_observed * n_vars >= 100_000 {
        missing_idx
            .par_iter()
            .map_init(
                || Vec::with_capacity(n_observed),
                |distances, &i| compute_for_missing(i, distances),
            )
            .collect()
    } else {
        let mut distances = Vec::with_capacity(n_observed);
        missing_idx
            .iter()
            .map(|&i| compute_for_missing(i, &mut distances))
            .collect()
    };

    for (&i, val) in missing_idx.iter().zip(imputed_vals) {
        x[i * n_vars + var_j] = val;
    }
}

fn fit_cox_model_indexed(
    status: &[i32],
    x: &[f64],
    indices: &[usize],
    n_obs: usize,
    n_vars: usize,
) -> Vec<f64> {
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

    // Re-evaluate final information matrix using pre-sorted indices and scratch buffers.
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

    let mut result = Vec::with_capacity(2 * n_vars);
    result.extend_from_slice(&beta);
    for &info in &hessian_diag {
        result.push(if info > 1e-10 {
            (1.0 / info).sqrt()
        } else {
            0.0
        });
    }

    result
}

fn rubin_rules(results: &[Vec<f64>], n_vars: usize) -> MultipleImputationResult {
    let m = results.len();

    let mut pooled_coef = vec![0.0; n_vars];
    for result in results {
        for j in 0..n_vars {
            pooled_coef[j] += result[j];
        }
    }
    for coef in pooled_coef.iter_mut().take(n_vars) {
        *coef /= m as f64;
    }

    let mut within_var = vec![0.0; n_vars];
    for result in results {
        for j in 0..n_vars {
            let se = if j + n_vars < result.len() {
                result[j + n_vars]
            } else {
                0.1
            };
            within_var[j] += se.powi(2);
        }
    }
    for var in within_var.iter_mut().take(n_vars) {
        *var /= m as f64;
    }

    let mut between_var = vec![0.0; n_vars];
    for result in results {
        for j in 0..n_vars {
            between_var[j] += (result[j] - pooled_coef[j]).powi(2);
        }
    }
    for var in between_var.iter_mut().take(n_vars) {
        *var /= (m - 1).max(1) as f64;
    }

    let total_var: Vec<f64> = (0..n_vars)
        .map(|j| within_var[j] + (1.0 + 1.0 / m as f64) * between_var[j])
        .collect();

    let pooled_se: Vec<f64> = total_var.iter().map(|&v| v.sqrt()).collect();

    let (pooled_ci_lower, pooled_ci_upper) = normal_ci_bounds_95(&pooled_coef, &pooled_se);

    let fmi: Vec<f64> = (0..n_vars)
        .map(|j| {
            if total_var[j] > 0.0 {
                ((1.0 + 1.0 / m as f64) * between_var[j]) / total_var[j]
            } else {
                0.0
            }
        })
        .collect();

    let rel_eff: Vec<f64> = fmi.iter().map(|&f| 1.0 / (1.0 + f / m as f64)).collect();

    MultipleImputationResult {
        pooled_coefficients: pooled_coef,
        pooled_se,
        pooled_ci_lower,
        pooled_ci_upper,
        within_variance: within_var,
        between_variance: between_var,
        total_variance: total_var,
        fraction_missing_info: fmi,
        relative_efficiency: rel_eff,
        n_imputations: m,
    }
}

#[pyfunction]
#[pyo3(signature = (
    time,
    status,
    x,
    n_obs,
    n_vars,
    missing_indicators,
    n_imputations=5
))]
pub fn analyze_missing_pattern(
    time: Vec<f64>,
    status: Vec<i32>,
    x: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    missing_indicators: Vec<bool>,
    n_imputations: usize,
) -> PyResult<(Vec<f64>, Vec<String>, bool)> {
    if time.len() != n_obs || status.len() != n_obs {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and status must have length n_obs",
        ));
    }
    if x.len() != n_obs * n_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x must have length n_obs * n_vars",
        ));
    }
    if missing_indicators.len() != n_obs * n_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "missing_indicators must have length n_obs * n_vars",
        ));
    }
    if n_imputations == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "n_imputations must be > 0",
        ));
    }
    Ok(detach_if_python(move || {
        let mut missing_per_var = vec![0usize; n_vars];
        let mut seen: HashSet<String> = HashSet::new();
        let mut patterns: Vec<String> = Vec::new();
        let mut pattern_buf = String::with_capacity(n_vars);
        let mut is_monotone = true;

        for i in 0..n_obs {
            let row = &missing_indicators[i * n_vars..(i + 1) * n_vars];
            pattern_buf.clear();
            let mut found_missing = false;
            for (j, &is_miss) in row.iter().enumerate() {
                if is_miss {
                    missing_per_var[j] += 1;
                    pattern_buf.push('1');
                    found_missing = true;
                } else {
                    pattern_buf.push('0');
                    if found_missing {
                        is_monotone = false;
                    }
                }
            }
            if !seen.contains(pattern_buf.as_str()) {
                let owned = pattern_buf.clone();
                seen.insert(owned.clone());
                patterns.push(owned);
            }
        }

        let missing_pct: Vec<f64> = missing_per_var
            .iter()
            .map(|&m| m as f64 / n_obs as f64 * 100.0)
            .collect();

        (missing_pct, patterns, is_monotone)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multiple_imputation_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let status = vec![1, 0, 1, 0, 1];
        let x = vec![1.0, 0.5, 0.0, 1.2, 1.0, 0.0, 0.0, 0.8, 1.0, 1.5];
        let missing = vec![
            false, false, false, true, false, false, false, false, false, true,
        ];

        let result = multiple_imputation_survival(
            time,
            status,
            x,
            5,
            2,
            missing,
            3,
            ImputationMethod::PMM,
            10,
            Some(42),
        )
        .unwrap();

        assert_eq!(result.pooled_coefficients.len(), 2);
        assert_eq!(result.n_imputations, 3);
    }

    #[test]
    fn test_rubin_rules() {
        let results = vec![
            vec![0.5, 0.3, 0.1, 0.1],
            vec![0.6, 0.2, 0.1, 0.1],
            vec![0.4, 0.4, 0.1, 0.1],
        ];

        let pooled = rubin_rules(&results, 2);

        assert!((pooled.pooled_coefficients[0] - 0.5).abs() < 0.01);
        assert!(
            pooled
                .fraction_missing_info
                .iter()
                .all(|&f| (0.0..=1.0).contains(&f))
        );
    }

    #[test]
    fn impute_knn_preserves_stable_tie_breaking() {
        // Identical covariates: stable tie-break must pick earliest observed indices 0, 1, 2 -> mean 1.0.
        let mut x = vec![0.0; 11 * 2];
        for i in 0..10 {
            x[i * 2 + 1] = i as f64;
        }
        x[10 * 2 + 1] = f64::NAN;
        let obs: Vec<usize> = (0..10).collect();
        impute_knn(&mut x, &[10], &obs, 1, 11, 2, 3);
        assert!((x[10 * 2 + 1] - 1.0).abs() < 1e-14);

        // Discrete covariates with boundary ties: row 4 matches rows 0 and 2 (dist=0), then ties at dist=1 on rows 1, 3 -> mean of (10, 30, 20) = 20.0.
        let mut x2 = vec![0.0, 10.0, 1.0, 20.0, 0.0, 30.0, 1.0, 40.0, 0.0, f64::NAN];
        impute_knn(&mut x2, &[4], &[0, 1, 2, 3], 1, 5, 2, 3);
        assert!((x2[4 * 2 + 1] - 20.0).abs() < 1e-14);
    }
}
