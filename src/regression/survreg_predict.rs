use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::match_arg::match_arg;
use crate::internal::validation::validate_length;
use crate::regression::parametric_survival::SurvregFit;
use crate::regression::survreg_distributions::SurvregTransform;
use ndarray::{Array2, ArrayView1, ArrayView2, s};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::BTreeMap;

// R's NA_real_ payload, kept distinct from a numerical NaN in new data.
const NA_REAL: f64 = f64::from_bits(0x7ff8_0000_0000_07a2);

// Uncentered R model matrices can carry signaling NA alongside quiet NaN.
// Their product can yield either missing kind in R. Prefer NA here.
fn design_missing(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    let mut nan = None;
    for value in values {
        if value.is_nan() {
            if value.to_bits() as u32 == 1954 {
                return Some(NA_REAL);
            }
            nan = Some(value);
        }
    }
    nan
}

fn response_standard_error(error: f64, derivative: f64) -> f64 {
    if error.is_nan() {
        error
    } else if derivative.is_nan() {
        derivative
    } else {
        error / derivative
    }
}

fn standard_error(variance: f64) -> f64 {
    if variance.is_nan() {
        variance
    } else {
        variance.sqrt()
    }
}

#[doc = " The `type` argument of `predict.survreg` (`link`/`linear` are `lp`)."]
#[pyclass(module = "survival._survival", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurvregPredictType {
    #[doc = " `itrans(eta)`: the prediction on the original response scale."]
    Response,
    #[doc = " The linear predictor `eta`."]
    Lp,
    #[doc = " Per-term contributions to `eta`, centred at the training means."]
    Terms,
    #[doc = " Quantiles of the response distribution, one column per `p`."]
    Quantile,
    #[doc = " Quantiles on the transformed (linear predictor) scale."]
    Uquantile,
}

impl SurvregPredictType {
    const CHOICES: [(&'static str, Self); 7] = [
        ("response", Self::Response),
        ("link", Self::Lp),
        ("lp", Self::Lp),
        ("linear", Self::Lp),
        ("terms", Self::Terms),
        ("quantile", Self::Quantile),
        ("uquantile", Self::Uquantile),
    ];

    pub fn parse(name: &str) -> SurvivalResult<Self> {
        let index = match_arg(name, &Self::CHOICES.map(|(choice, _)| choice))?;
        Ok(Self::CHOICES[index].1)
    }
}

#[doc = " The value of `predict.survreg`."]
#[pyclass(module = "survival._survival", from_py_object)]
#[derive(Debug, Clone, PartialEq)]
pub struct SurvregPrediction {
    #[doc = " Column count retained independently of the row count."]
    #[pyo3(get)]
    pub n_columns: usize,
    #[pyo3(get)]
    pub predict_type: SurvregPredictType,
    #[doc = " One row per observation.  `Response`/`Lp` have a single column,"]
    #[doc = " `Quantile`/`Uquantile` one column per requested probability, `Terms`"]
    #[doc = " one column per term."]
    #[pyo3(get)]
    pub fit: Vec<Vec<f64>>,
    #[doc = " Standard errors laid out like `fit`, when requested."]
    #[pyo3(get)]
    pub se_fit: Option<Vec<Vec<f64>>>,
}

#[pymethods]
impl SurvregPrediction {
    fn __repr__(&self) -> String {
        format!(
            "SurvregPrediction(type={:?}, n={}, columns={}, has_se={})",
            self.predict_type,
            self.fit.len(),
            self.n_columns,
            self.se_fit.is_some()
        )
    }

    #[cfg(feature = "python")]
    #[doc = " Independent writable float64 matrices, including empty dimensions."]
    fn to_arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        crate::internal::numpy_utils::prediction_matrix_arrays(
            py,
            &self.fit,
            self.se_fit.as_deref(),
            self.n_columns,
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SurvregNewdata<'a> {
    pub covariates: ArrayView2<'a, f64>,
    pub offset: Option<&'a [f64]>,
    pub strata: Option<&'a [usize]>,
}

struct PredictionRows<'a> {
    x: ArrayView2<'a, f64>,
    eta: Cow<'a, [f64]>,
    strata: Cow<'a, [usize]>,
}

fn prediction_design<'a>(
    fit: &'a SurvregFit,
    newdata: Option<&'a SurvregNewdata<'_>>,
) -> SurvivalResult<ArrayView2<'a, f64>> {
    let Some(newdata) = newdata else {
        return Ok(fit.covariates.view());
    };
    let nvar = fit.nvar();
    let n = newdata.covariates.nrows();
    validate_length(nvar, newdata.covariates.ncols(), "newdata columns")?;
    if let Some(((row, column), value)) = newdata
        .covariates
        .indexed_iter()
        .find(|(_, value)| value.is_infinite())
    {
        return Err(SurvivalError::invalid_input(format!(
            "newdata contains non-finite value {value} at row {row}, column {column}"
        )));
    }
    if let Some(offset) = newdata.offset {
        validate_length(n, offset.len(), "offset")?;
        if let Some(value) = offset.iter().find(|value| value.is_infinite()) {
            return Err(SurvivalError::invalid_input(format!(
                "offset contains non-finite value {value}"
            )));
        }
    }
    match newdata.strata {
        Some(strata) => {
            validate_length(n, strata.len(), "strata")?;
            if let Some(&bad) = strata.iter().find(|&&s| s >= fit.nstrata()) {
                return Err(SurvivalError::invalid_input(format!(
                    "newdata stratum {bad} is not one of the {} fitted strata",
                    fit.nstrata()
                )));
            }
        }
        None if fit.nstrata() > 1 => {
            return Err(SurvivalError::invalid_input(
                "the fit has several strata; newdata must give the stratum of every row",
            ));
        }
        None => {}
    }
    Ok(newdata.covariates)
}

fn prediction_rows<'a>(
    fit: &'a SurvregFit,
    newdata: Option<&'a SurvregNewdata<'_>>,
) -> SurvivalResult<PredictionRows<'a>> {
    let x = prediction_design(fit, newdata)?;
    let Some(newdata) = newdata else {
        return Ok(PredictionRows {
            x,
            eta: Cow::Borrowed(&fit.linear_predictors),
            strata: Cow::Borrowed(&fit.strata),
        });
    };
    let coef = &fit.coefficients[..fit.nvar()];
    let strata = match newdata.strata {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(vec![0; x.nrows()]),
    };
    let eta = if coef.iter().any(|b| b.is_nan()) {
        // Older serialized fits also represent an aliased coefficient as NaN.
        vec![NA_REAL; x.nrows()]
    } else {
        x.outer_iter()
            .enumerate()
            .map(|(i, row)| {
                let lp: f64 = row.iter().zip(coef).map(|(x, b)| x * b).sum();
                let offset = newdata.offset.map_or(0.0, |offset| offset[i]);
                if lp.is_nan() {
                    design_missing(row.iter().copied().chain([offset])).unwrap_or(lp)
                } else {
                    lp + offset
                }
            })
            .collect()
    };
    Ok(PredictionRows {
        x: newdata.covariates.view(),
        eta: Cow::Owned(eta),
        strata,
    })
}

fn quadratic(x: ArrayView1<'_, f64>, variance: &[Vec<f64>]) -> f64 {
    let value: f64 = x
        .iter()
        .enumerate()
        .map(|(j, xj)| {
            xj * x
                .iter()
                .enumerate()
                .map(|(k, xk)| variance[j][k] * xk)
                .sum::<f64>()
        })
        .sum();
    if value.is_nan() {
        design_missing(x.iter().copied()).unwrap_or(value)
    } else {
        value
    }
}

/// All quantile gradients for a row share its location covariates. Only one
/// log-scale derivative, q * sigma, varies. Accumulate g' V g in its original
/// order, reusing each covariance row's inner product up to that derivative.
fn quantile_standard_errors(
    x: ArrayView1<'_, f64>,
    variance: &[Vec<f64>],
    stratum: usize,
    sigma: f64,
    quantiles: &[f64],
) -> Vec<f64> {
    if quantiles.is_empty() {
        return Vec::new();
    }
    if let Some(missing) = design_missing(x.iter().copied()) {
        return vec![missing; quantiles.len()];
    }
    let scale_column = x.len() + stratum;
    if let &[q] = quantiles {
        let mut gradient = x.to_vec();
        gradient.resize(variance.len(), 0.0);
        gradient[scale_column] = q * sigma;
        return vec![if q.is_nan() {
            q
        } else {
            standard_error(quadratic(ArrayView1::from(&gradient), variance))
        }];
    }
    let mut sums = vec![-0.0; quantiles.len()];
    for (j, row) in variance.iter().enumerate() {
        let location: f64 = row.iter().zip(x).map(|(v, x)| v * x).sum();
        // Inactive scale derivatives are zero. Keep their products: a
        // nonfinite covariance can still propagate through a zero derivative.
        let prefix = row[x.len()..scale_column]
            .iter()
            .fold(location, |acc, v| acc + v * 0.0);
        let suffix: f64 = row[scale_column + 1..].iter().map(|v| v * 0.0).sum();
        let weight = x.get(j).copied().unwrap_or(0.0);
        let covariance = row[scale_column];
        for (&q, sum) in quantiles.iter().zip(&mut sums) {
            let derivative = q * sigma;
            let inner = (prefix + covariance * derivative) + suffix;
            let outer = if j == scale_column {
                derivative
            } else {
                weight
            };
            *sum += outer * inner;
        }
    }
    for (v, &q) in sums.iter_mut().zip(quantiles) {
        *v = if q.is_nan() { q } else { standard_error(*v) };
    }
    sums
}

/// Computes `X * mat` in parallel across row chunks when the matmul FLOPs
/// justify multi-core dispatch without threaded BLAS.
fn matmul_rows_parallel(x: ArrayView2<'_, f64>, mat: &Array2<f64>) -> Array2<f64> {
    let n = x.nrows();
    let k = x.ncols();
    let cols = mat.ncols();
    if n * k * cols < 500_000 {
        return x.dot(mat);
    }
    let chunks = rayon::current_num_threads().clamp(2, 16);
    let chunk_rows = n.div_ceil(chunks).max(256);
    let mut out = Array2::<f64>::zeros((n, cols));
    let out_slice = out.as_slice_mut().expect("standard layout");
    out_slice
        .par_chunks_mut(chunk_rows * cols)
        .enumerate()
        .for_each(|(chunk_idx, dst)| {
            let start = chunk_idx * chunk_rows;
            let len = dst.len() / cols;
            let prod = x.slice(s![start..start + len, ..]).dot(mat);
            dst.copy_from_slice(prod.as_slice().expect("standard layout"));
        });
    out
}

/// Computes `x_i^T V_xx x_i` for every row of `x` using one GEMM `X * V_xx`,
/// falling back to `quadratic` for rows containing NaN or when `variance` has
/// non-finite entries.
fn batch_location_se(x: ArrayView2<'_, f64>, variance: &[Vec<f64>]) -> Vec<f64> {
    let n = x.nrows();
    let nvar = x.ncols();
    let v_finite = (0..nvar).all(|j| (0..nvar).all(|k| variance[j][k].is_finite()));
    if !v_finite || n < 16 {
        return x
            .outer_iter()
            .map(|row| standard_error(quadratic(row, variance)))
            .collect();
    }
    let mut v_xx = Array2::<f64>::zeros((nvar, nvar));
    for j in 0..nvar {
        for k in 0..nvar {
            v_xx[[j, k]] = variance[j][k];
        }
    }
    let xv = matmul_rows_parallel(x, &v_xx);
    let x_std = x.as_standard_layout();
    let x_slice = x_std.as_slice().expect("standard layout");
    let xv_slice = xv.as_slice().expect("standard layout");
    let row_se = |i: usize| -> f64 {
        let xr = &x_slice[i * nvar..(i + 1) * nvar];
        let xvr = &xv_slice[i * nvar..(i + 1) * nvar];
        let val: f64 = xr.iter().zip(xvr).map(|(a, b)| a * b).sum();
        if val.is_nan() {
            standard_error(design_missing(xr.iter().copied()).unwrap_or(val))
        } else {
            standard_error(val)
        }
    };
    if n >= 2048 {
        (0..n).into_par_iter().map(row_se).collect()
    } else {
        (0..n).map(row_se).collect()
    }
}

fn apply_quantile_transform(
    distribution: &crate::regression::survreg_distributions::SurvregDistribution,
    pred: &mut [Vec<f64>],
    se: Option<&mut [Vec<f64>]>,
) -> SurvivalResult<()> {
    if distribution.transform_callbacks.is_some() {
        let values: Vec<_> = pred.iter().flatten().copied().collect();
        let values = distribution.inverse_values(&values)?;
        for (v, value) in pred.iter_mut().flatten().zip(values) {
            *v = value;
        }
        if let Some(se) = se {
            let values: Vec<_> = pred.iter().flatten().copied().collect();
            let derivatives = distribution.transform_derivatives(&values)?;
            for (s_val, d) in se.iter_mut().flatten().zip(derivatives) {
                *s_val = response_standard_error(*s_val, d);
            }
        }
    } else {
        for v in pred.iter_mut().flatten() {
            *v = distribution.transform.inverse(*v)?;
        }
        if let Some(se) = se {
            for (s_val, &value) in se.iter_mut().flatten().zip(pred.iter().flatten()) {
                *s_val = response_standard_error(*s_val, distribution.transform.derivative(value)?);
            }
        }
    }
    Ok(())
}

pub fn predict_survreg(
    fit: &SurvregFit,
    newdata: Option<&SurvregNewdata<'_>>,
    predict_type: SurvregPredictType,
    se_fit: bool,
    p: &[f64],
    assign: Option<&[usize]>,
    terms: Option<&[usize]>,
) -> SurvivalResult<SurvregPrediction> {
    fit.check_dimensions()?;
    if se_fit {
        fit.check_covariance(&fit.variance_matrix)?;
    }
    let nvar = fit.nvar();
    let variance = &fit.variance_matrix;
    let fixed_scale = variance.len() == nvar;

    match predict_type {
        SurvregPredictType::Lp | SurvregPredictType::Response => {
            let rows = prediction_rows(fit, newdata)?;
            let mut pred = rows.eta.into_owned();
            let mut se = se_fit.then(|| batch_location_se(rows.x, variance));
            if predict_type == SurvregPredictType::Response {
                pred = fit.distribution.inverse_values(&pred)?;
                if let Some(se) = se.as_mut() {
                    let derivatives = fit.distribution.transform_derivatives(&pred)?;
                    for (s, d) in se.iter_mut().zip(derivatives) {
                        *s = response_standard_error(*s, d);
                    }
                }
            }
            Ok(SurvregPrediction {
                n_columns: 1,
                predict_type,
                fit: pred.into_iter().map(|v| vec![v]).collect(),
                se_fit: se.map(|se| se.into_iter().map(|v| vec![v]).collect()),
            })
        }
        SurvregPredictType::Quantile | SurvregPredictType::Uquantile => {
            if newdata.is_none() {
                fit.check_stored_strata()?;
            }
            let rows = prediction_rows(fit, newdata)?;
            let qq = fit.distribution.quantiles(p)?;
            let n = rows.eta.len();
            let nq = qq.len();
            let scalar = n == 1 && nq == 1;
            let apply_builtin_transform = predict_type == SurvregPredictType::Quantile
                && fit.distribution.transform_callbacks.is_none();
            let transform = fit.distribution.transform;

            // Fast batch path for quantile predictions & standard errors:
            // g^T V g = a + q * (b + q * c) with a = x^T V_xx x,
            // b = sigma * x^T (V_xs + V_sx^T), c = sigma^2 * V_ss,
            // computed via one matrix product X * [V_xx | V_xs_sym] and fused
            // parallel row evaluation (2 FMAs + 1 sqrt per quantile).
            let v_all_finite =
                se_fit && variance.iter().all(|row| row.iter().all(|v| v.is_finite()));
            if se_fit && !fixed_scale && v_all_finite && n >= 16 && nq > 0 {
                let nstrata = fit.nstrata();
                let mut v_cols = Array2::<f64>::zeros((nvar, nvar + nstrata));
                for j in 0..nvar {
                    for k in 0..nvar {
                        v_cols[[j, k]] = variance[j][k];
                    }
                    for s_idx in 0..nstrata {
                        v_cols[[j, nvar + s_idx]] =
                            variance[j][nvar + s_idx] + variance[nvar + s_idx][j];
                    }
                }
                let c_by_stratum: Vec<f64> = (0..nstrata)
                    .map(|s_idx| {
                        let sig = fit.scale[s_idx];
                        sig * sig * variance[nvar + s_idx][nvar + s_idx]
                    })
                    .collect();
                // For `Quantile` with builtin `Log` transform (Weibull, Lognormal,
                // Loglogistic, Exponential): `exp(eta + q * sigma) = exp(eta) * exp(q * sigma)`,
                // precomputing `exp(q * sigma)` once per stratum eliminates `n * (Q - 1)` `exp()`
                // calls, and `se / (1 / pred) = se * pred` eliminates `n * Q` divisions.
                let use_factored_log_exp = apply_builtin_transform
                    && transform == SurvregTransform::Log
                    && qq.iter().all(|q| q.is_finite())
                    && fit.scale.iter().all(|s| s.is_finite());
                let (exp_q_by_stratum, exp_q_bounds): (Vec<Vec<f64>>, Vec<(f64, f64)>) =
                    if use_factored_log_exp {
                        let table: Vec<Vec<f64>> = (0..nstrata)
                            .map(|s_idx| {
                                let sig = fit.scale[s_idx];
                                qq.iter().map(|&q| (q * sig).exp()).collect()
                            })
                            .collect();
                        let bounds: Vec<(f64, f64)> = table
                            .iter()
                            .map(|row| {
                                let mut lo = f64::INFINITY;
                                let mut hi = 0.0f64;
                                for &v in row {
                                    if v < lo {
                                        lo = v;
                                    }
                                    if v > hi {
                                        hi = v;
                                    }
                                }
                                (lo, hi)
                            })
                            .collect();
                        (table, bounds)
                    } else {
                        (Vec::new(), Vec::new())
                    };
                let x_std = rows.x.as_standard_layout();
                let x_slice = x_std.as_slice().expect("standard layout");
                let xv_stride = nvar + nstrata;
                let eta_slice = rows.eta.as_ref();
                let strata_slice = rows.strata.as_ref();

                let fill_chunk = |start: usize,
                                  pred_chunk: &mut [Vec<f64>],
                                  se_chunk: &mut [Vec<f64>]|
                 -> SurvivalResult<()> {
                    let len = pred_chunk.len();
                    // Compute X_chunk * V_cols directly in L1/L2 cache per thread,
                    // avoiding a full-size intermediate `xv` allocation & copy.
                    let xv_chunk = x_std.slice(s![start..start + len, ..]).dot(&v_cols);
                    let xv_slice = xv_chunk.as_slice().expect("standard layout");
                    for local in 0..len {
                        let i = start + local;
                        let eta = eta_slice[i];
                        let stratum = strata_slice[i];
                        let sigma = fit.scale[stratum];
                        let xr = &x_slice[i * nvar..(i + 1) * nvar];
                        if use_factored_log_exp && eta.is_finite() && !xr.iter().any(|v| v.is_nan())
                        {
                            let exp_eta = eta.exp();
                            let (min_eq, max_eq) = exp_q_bounds[stratum];
                            if exp_eta.is_finite()
                                && exp_eta >= f64::MIN_POSITIVE
                                && min_eq >= f64::MIN_POSITIVE
                                && max_eq.is_finite()
                                && (exp_eta * max_eq).is_finite()
                                && (exp_eta * min_eq) >= f64::MIN_POSITIVE
                            {
                                let exp_qs = &exp_q_by_stratum[stratum];
                                let xvr = &xv_slice[local * xv_stride..(local + 1) * xv_stride];
                                let a: f64 = xr.iter().zip(&xvr[..nvar]).map(|(u, v)| u * v).sum();
                                let b = sigma * xvr[nvar + stratum];
                                let c = c_by_stratum[stratum];
                                // Branchless auto-vectorizable inner loop: `exp_eta`, `exp_qs`,
                                // and every product `exp_eta * eq` are strictly normal finite > 0.
                                let mut fit_row = vec![0.0; nq];
                                let mut se_row = vec![0.0; nq];
                                for (((f_dst, s_dst), &q), &eq) in
                                    fit_row.iter_mut().zip(&mut se_row).zip(&qq).zip(exp_qs)
                                {
                                    let pred_val = exp_eta * eq;
                                    let se_u = (a + q * (b + q * c)).sqrt();
                                    *f_dst = pred_val;
                                    *s_dst = se_u * pred_val;
                                }
                                pred_chunk[local] = fit_row;
                                se_chunk[local] = se_row;
                                continue;
                            }
                        }
                        let mut fit_row = Vec::with_capacity(nq);
                        let mut se_row = Vec::with_capacity(nq);
                        for &q in &qq {
                            let val = if q.is_nan() && (scalar || !eta.is_nan()) {
                                q
                            } else if eta.is_nan() {
                                eta
                            } else {
                                eta + q * sigma
                            };
                            fit_row.push(if apply_builtin_transform {
                                transform.inverse(val)?
                            } else {
                                val
                            });
                        }
                        if let Some(missing) = design_missing(xr.iter().copied()) {
                            se_row.resize(nq, missing);
                        } else {
                            let xvr = &xv_slice[local * xv_stride..(local + 1) * xv_stride];
                            let a: f64 = xr.iter().zip(&xvr[..nvar]).map(|(u, v)| u * v).sum();
                            let b = sigma * xvr[nvar + stratum];
                            let c = c_by_stratum[stratum];
                            for &q in &qq {
                                se_row.push(if q.is_nan() {
                                    q
                                } else {
                                    standard_error(a + q * (b + q * c))
                                });
                            }
                        }
                        if apply_builtin_transform {
                            for (s_val, &pred_val) in se_row.iter_mut().zip(&fit_row) {
                                *s_val = response_standard_error(
                                    *s_val,
                                    transform.derivative(pred_val)?,
                                );
                            }
                        }
                        pred_chunk[local] = fit_row;
                        se_chunk[local] = se_row;
                    }
                    Ok(())
                };

                let mut pred: Vec<Vec<f64>> = vec![Vec::new(); n];
                let mut se_rows: Vec<Vec<f64>> = vec![Vec::new(); n];
                if n >= 1024 {
                    let threads = rayon::current_num_threads().clamp(2, 16);
                    let chunk_rows = n.div_ceil(threads).max(128);
                    pred.par_chunks_mut(chunk_rows)
                        .zip(se_rows.par_chunks_mut(chunk_rows))
                        .enumerate()
                        .try_for_each(|(chunk_idx, (p_chunk, s_chunk))| {
                            fill_chunk(chunk_idx * chunk_rows, p_chunk, s_chunk)
                        })?;
                } else {
                    fill_chunk(0, &mut pred, &mut se_rows)?;
                }
                if predict_type == SurvregPredictType::Quantile
                    && fit.distribution.transform_callbacks.is_some()
                {
                    apply_quantile_transform(&fit.distribution, &mut pred, Some(&mut se_rows))?;
                }
                return Ok(SurvregPrediction {
                    n_columns: p.len(),
                    predict_type,
                    fit: pred,
                    se_fit: Some(se_rows),
                });
            }

            let mut pred: Vec<Vec<f64>> = rows
                .eta
                .iter()
                .zip(rows.strata.iter())
                .map(|(&eta, &stratum)| {
                    let scale = fit.scale[stratum];
                    qq.iter()
                        .map(|&q| {
                            if q.is_nan() && (scalar || !eta.is_nan()) {
                                q
                            } else if eta.is_nan() {
                                eta
                            } else {
                                eta + q * scale
                            }
                        })
                        .collect()
                })
                .collect();
            let mut se = se_fit.then(|| {
                if fixed_scale {
                    let loc_se = batch_location_se(rows.x, variance);
                    loc_se.into_iter().map(|s_val| vec![s_val; nq]).collect()
                } else {
                    rows.x
                        .outer_iter()
                        .zip(rows.strata.iter())
                        .map(|(x, &stratum)| {
                            quantile_standard_errors(x, variance, stratum, fit.scale[stratum], &qq)
                        })
                        .collect::<Vec<Vec<f64>>>()
                }
            });
            if predict_type == SurvregPredictType::Quantile {
                apply_quantile_transform(&fit.distribution, &mut pred, se.as_deref_mut())?;
            }
            Ok(SurvregPrediction {
                n_columns: p.len(),
                predict_type,
                fit: pred,
                se_fit: se,
            })
        }
        SurvregPredictType::Terms => predict_terms(fit, newdata, assign, terms, se_fit),
    }
}

#[derive(Default)]
struct PredictionTerm {
    columns: Vec<usize>,
    outputs: Vec<usize>,
    first_alias: Option<usize>,
    coefs: Vec<f64>,
    means: Vec<f64>,
    flat_v: Vec<f64>,
}

#[inline(always)]
fn term_with_error_fixed<const FIXED: usize>(
    k: usize,
    products: &[f64],
    flat_v: &[f64],
) -> (f64, f64) {
    let n = if FIXED > 0 { FIXED } else { k };
    let mut sum = 0.0;
    let mut var = 0.0;
    for j in 0..n {
        let xj = products[j];
        sum += xj;
        let vrow = &flat_v[j * n..(j + 1) * n];
        let mut inner = 0.0;
        for c in 0..n {
            inner += vrow[c] * products[c];
        }
        var += xj * inner;
    }
    (sum, var.sqrt())
}

/// R's term SE uses coefficient-weighted design columns in its covariance
/// quadratic form. Sum the products in the design order for that term using
/// the pre-extracted flat submatrix `flat_v`.
#[inline]
fn term_with_error_flat(k: usize, products: &[f64], flat_v: &[f64]) -> (f64, f64) {
    match k {
        1 => term_with_error_fixed::<1>(1, products, flat_v),
        2 => term_with_error_fixed::<2>(2, products, flat_v),
        3 => term_with_error_fixed::<3>(3, products, flat_v),
        _ => term_with_error_fixed::<0>(k, products, flat_v),
    }
}

fn predict_terms(
    fit: &SurvregFit,
    newdata: Option<&SurvregNewdata<'_>>,
    assign: Option<&[usize]>,
    terms: Option<&[usize]>,
    se_fit: bool,
) -> SurvivalResult<SurvregPrediction> {
    // Term contributions use only the design. Keep the ordinary validation
    // of offsets and strata without calculating an unused linear predictor.
    let x = prediction_design(fit, newdata)?;
    let nvar = x.ncols();
    let (mut groups, centered): (Vec<_>, _) = if let Some(assign) = assign {
        validate_length(nvar, assign.len(), "assign")?;
        let mut by_id = BTreeMap::<usize, PredictionTerm>::new();
        for (j, &id) in assign.iter().enumerate() {
            if id != 0 {
                by_id.entry(id).or_default().columns.push(j);
            }
        }
        (by_id.into_values().collect(), assign.contains(&0))
    } else {
        let intercept = fit.has_intercept();
        let groups = (usize::from(intercept)..nvar)
            .map(|j| PredictionTerm {
                columns: vec![j],
                ..Default::default()
            })
            .collect();
        (groups, intercept)
    };
    // Selectors index the sorted distinct positive IDs. Multiple requests for
    // the same term share its calculation but retain their output positions.
    let ngroups = groups.len();
    let n_columns = if let Some(terms) = terms {
        for (out, &index) in terms.iter().enumerate() {
            let group = groups.get_mut(index).ok_or_else(|| {
                SurvivalError::invalid_input(format!(
                    "term {index} is out of range for a model with {ngroups} terms"
                ))
            })?;
            group.outputs.push(out);
        }
        groups.retain(|g| !g.outputs.is_empty());
        terms.len()
    } else {
        for (out, group) in groups.iter_mut().enumerate() {
            group.outputs.push(out);
        }
        ngroups
    };

    for group in &mut groups {
        group.first_alias = group
            .columns
            .iter()
            .position(|&j| fit.coefficients[j].is_nan());
        group.coefs = group.columns.iter().map(|&j| fit.coefficients[j]).collect();
        group.means = group.columns.iter().map(|&j| fit.means[j]).collect();
        if se_fit {
            let k = group.columns.len();
            let mut fv = Vec::with_capacity(k * k);
            for &j in &group.columns {
                for &c in &group.columns {
                    fv.push(fit.variance_matrix[j][c]);
                }
            }
            group.flat_v = fv;
        }
    }

    let n = x.nrows();
    let x_std = x.as_standard_layout();
    let x_slice = x_std.as_slice().expect("standard layout");
    let fill_range =
        |start: usize, pred_slice: &mut [Vec<f64>], mut err_slice: Option<&mut [Vec<f64>]>| {
            let mut stack_buf = [0.0f64; 16];
            let mut heap_buf = Vec::new();
            for local in 0..pred_slice.len() {
                let i = start + local;
                let row = &x_slice[i * nvar..(i + 1) * nvar];
                let mut pred = vec![0.0; n_columns];
                let mut se = err_slice.as_ref().map(|_| vec![0.0; n_columns]);
                for group in &groups {
                    let columns = &group.columns;
                    let k = columns.len();
                    let (mut value, mut error) = if let Some(alias) = group.first_alias {
                        // R multiplies the design by coefficients before computing
                        // the SE. An earlier missing product keeps its own payload.
                        let error = if se_fit {
                            columns[..alias]
                                .iter()
                                .map(|&j| row[j])
                                .find(|xv| xv.is_nan())
                                .unwrap_or(NA_REAL)
                        } else {
                            NA_REAL
                        };
                        (NA_REAL, error)
                    } else if se_fit {
                        let prod: &mut [f64] = if k <= stack_buf.len() {
                            &mut stack_buf[..k]
                        } else {
                            heap_buf.resize(k, 0.0);
                            &mut heap_buf[..k]
                        };
                        for c in 0..k {
                            let val = row[columns[c]] - if centered { group.means[c] } else { 0.0 };
                            prod[c] = val * group.coefs[c];
                        }
                        term_with_error_flat(k, prod, &group.flat_v)
                    } else {
                        let mut sum = 0.0;
                        for c in 0..k {
                            let val = row[columns[c]] - if centered { group.means[c] } else { 0.0 };
                            sum += val * group.coefs[c];
                        }
                        (sum, 0.0)
                    };
                    if value.is_nan() && group.first_alias.is_none() {
                        // Centering and coefficient multiplication quiet the original
                        // R NA. For those products the first missing column wins.
                        let values = columns.iter().map(|&j| row[j]);
                        let first = values.clone().find(|xv| xv.is_nan());
                        if let Some(missing) = first {
                            value = if centered {
                                missing
                            } else {
                                design_missing(values).unwrap_or(missing)
                            };
                            error = missing;
                        }
                    }
                    if let Some(se) = se.as_mut() {
                        for &out in &group.outputs {
                            se[out] = error;
                        }
                    }
                    for &out in &group.outputs {
                        pred[out] = value;
                    }
                }
                pred_slice[local] = pred;
                if let (Some(errs), Some(se_row)) = (err_slice.as_deref_mut(), se) {
                    errs[local] = se_row;
                }
            }
        };

    let mut predictions = vec![Vec::new(); n];
    let mut errors = se_fit.then(|| vec![Vec::new(); n]);
    let use_parallel = n >= 2048 && (se_fit || n >= 8192);
    if use_parallel {
        let threads = rayon::current_num_threads().clamp(2, 16);
        let chunk_rows = n.div_ceil(threads).max(256);
        if let Some(errs) = errors.as_mut() {
            predictions
                .par_chunks_mut(chunk_rows)
                .zip(errs.par_chunks_mut(chunk_rows))
                .enumerate()
                .for_each(|(chunk_idx, (p_chunk, e_chunk))| {
                    fill_range(chunk_idx * chunk_rows, p_chunk, Some(e_chunk));
                });
        } else {
            predictions
                .par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(chunk_idx, p_chunk)| {
                    fill_range(chunk_idx * chunk_rows, p_chunk, None);
                });
        }
    } else {
        fill_range(0, &mut predictions, errors.as_deref_mut());
    }
    Ok(SurvregPrediction {
        n_columns,
        predict_type: SurvregPredictType::Terms,
        fit: predictions,
        se_fit: errors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regression::parametric_survival::{SurvregControl, SurvregData, survreg_fit};
    use crate::regression::survreg_distributions::SurvregDistribution;

    fn probability_fit(family: &str, scale: f64) -> SurvregFit {
        let data = SurvregData::try_new(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 8.0, 10.0],
            vec![1, 1, 0, 1, 0, 1, 1, 1],
            ndarray::array![
                [1.0, 0.0],
                [1.0, 1.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [1.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [1.0, 0.0]
            ],
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        survreg_fit(
            &data,
            &SurvregDistribution::from_name(family, None).unwrap(),
            None,
            scale,
            &SurvregControl::default(),
            false,
        )
        .unwrap()
    }

    #[test]
    fn aliases_preserve_the_missing_kind_of_independent_terms_and_standard_errors() {
        let mut fit = probability_fit("weibull", 0.0);
        // Simulate a fit saved when aliases used the ordinary NaN payload.
        fit.coefficients[0] = f64::NAN;
        let x = ndarray::array![
            [1.0, 0.0],
            [1.0, f64::NAN],
            [1.0, NA_REAL],
            [f64::NAN, NA_REAL],
            [NA_REAL, f64::NAN]
        ];
        let newdata = SurvregNewdata {
            covariates: x.view(),
            offset: None,
            strata: None,
        };
        let terms = predict_survreg(
            &fit,
            Some(&newdata),
            SurvregPredictType::Terms,
            true,
            &[],
            Some(&[1, 2]),
            None,
        )
        .unwrap();
        for rows in [&terms.fit, terms.se_fit.as_ref().unwrap()] {
            assert!(rows.iter().all(|r| r[0].to_bits() == NA_REAL.to_bits()));
            assert!(rows[0][1].is_finite());
            assert!(rows[1][1].is_nan() && rows[1][1].to_bits() as u32 != 1954);
            assert_eq!(rows[2][1].to_bits(), NA_REAL.to_bits());
        }
        for kind in [
            SurvregPredictType::Lp,
            SurvregPredictType::Response,
            SurvregPredictType::Uquantile,
            SurvregPredictType::Quantile,
        ] {
            let prediction =
                predict_survreg(&fit, Some(&newdata), kind, true, &[0.4], None, None).unwrap();
            assert!(
                prediction
                    .fit
                    .iter()
                    .all(|r| r[0].to_bits() == NA_REAL.to_bits()),
                "{kind:?}"
            );
            let errors = prediction.se_fit.unwrap();
            assert!(
                errors[1][0].is_nan() && errors[1][0].to_bits() as u32 != 1954,
                "{kind:?}"
            );
            assert_eq!(errors[2][0].to_bits(), NA_REAL.to_bits(), "{kind:?}");
            assert_eq!(errors[3][0].to_bits(), NA_REAL.to_bits(), "{kind:?}");
            assert_eq!(errors[4][0].to_bits(), NA_REAL.to_bits(), "{kind:?}");
        }
        fit.coefficients[0] = 1.0;
        fit.coefficients[1] = f64::NAN;
        let grouped = predict_survreg(
            &fit,
            Some(&newdata),
            SurvregPredictType::Terms,
            true,
            &[],
            Some(&[1, 1]),
            None,
        )
        .unwrap();
        assert!(
            grouped
                .fit
                .iter()
                .all(|r| r[0].to_bits() == NA_REAL.to_bits())
        );
        let errors = grouped.se_fit.unwrap();
        assert!(errors[3][0].is_nan() && errors[3][0].to_bits() as u32 != 1954);
        assert_eq!(errors[4][0].to_bits(), NA_REAL.to_bits());
        fit.coefficients[1] = 1.0;
        let full_rank = prediction_rows(&fit, Some(&newdata)).unwrap();
        assert_eq!(full_rank.eta[3].to_bits(), NA_REAL.to_bits());
        assert_eq!(full_rank.eta[4].to_bits(), NA_REAL.to_bits());
    }

    #[test]
    fn scalar_and_vector_quantiles_follow_r_missing_operand_order() {
        let fit = probability_fit("weibull", 0.0);
        let x = ndarray::array![[1.0, f64::NAN], [1.0, NA_REAL]];
        for (row, probability) in [NA_REAL, f64::NAN].into_iter().enumerate() {
            let one = SurvregNewdata {
                covariates: x.slice(ndarray::s![row..row + 1, ..]),
                offset: None,
                strata: None,
            };
            for p in [vec![probability], vec![probability, 0.4]] {
                let prediction = predict_survreg(
                    &fit,
                    Some(&one),
                    SurvregPredictType::Uquantile,
                    false,
                    &p,
                    None,
                    None,
                )
                .unwrap();
                let value = prediction.fit[0][0];
                let expected = if p.len() == 1 {
                    probability
                } else {
                    x[[row, 1]]
                };
                assert!(value.is_nan());
                assert_eq!(
                    value.to_bits() as u32 == 1954,
                    expected.to_bits() as u32 == 1954
                );
            }
        }
    }

    #[test]
    fn missing_probability_columns_preserve_other_quantiles() {
        for family in [
            "weibull",
            "lognormal",
            "loglogistic",
            "gaussian",
            "logistic",
            "t",
        ] {
            let fit = probability_fit(family, 0.0);
            for kind in [SurvregPredictType::Quantile, SurvregPredictType::Uquantile] {
                for errors in [false, true] {
                    let baseline =
                        predict_survreg(&fit, None, kind, errors, &[0.2, 0.8], None, None).unwrap();
                    let actual = predict_survreg(
                        &fit,
                        None,
                        kind,
                        errors,
                        &[
                            0.2,
                            f64::NAN,
                            -0.1,
                            1.1,
                            f64::INFINITY,
                            f64::NEG_INFINITY,
                            0.8,
                        ],
                        None,
                        None,
                    )
                    .unwrap();
                    assert_eq!(actual.n_columns, 7);
                    for (row, expected) in actual.fit.iter().zip(&baseline.fit) {
                        assert_eq!(row[0], expected[0]);
                        assert_eq!(row[6], expected[1]);
                        assert!(row[1..6].iter().all(|value| value.is_nan()));
                    }
                    if let Some(errors) = actual.se_fit {
                        for (row, expected) in errors.iter().zip(baseline.se_fit.unwrap()) {
                            assert_eq!(row[0], expected[0]);
                            assert_eq!(row[6], expected[1]);
                            assert!(row[1..6].iter().all(|value| value.is_nan()));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fixed_scale_probability_errors_keep_location_standard_errors() {
        for family in ["weibull", "gaussian"] {
            let fit = probability_fit(family, 0.7);
            let lp =
                predict_survreg(&fit, None, SurvregPredictType::Lp, true, &[], None, None).unwrap();
            for kind in [SurvregPredictType::Quantile, SurvregPredictType::Uquantile] {
                let actual =
                    predict_survreg(&fit, None, kind, true, &[f64::NAN], None, None).unwrap();
                assert!(actual.fit.iter().all(|row| row[0].is_nan()));
                for (row, expected) in actual
                    .se_fit
                    .unwrap()
                    .iter()
                    .zip(lp.se_fit.as_ref().unwrap())
                {
                    if family == "weibull" && kind == SurvregPredictType::Quantile {
                        assert!(row[0].is_nan());
                    } else {
                        assert_eq!(row[0], expected[0]);
                    }
                }
            }
        }
    }

    #[test]
    fn prediction_types_parse_like_match_arg() {
        assert_eq!(
            SurvregPredictType::parse("link").unwrap(),
            SurvregPredictType::Lp
        );
        assert_eq!(
            SurvregPredictType::parse("linear").unwrap(),
            SurvregPredictType::Lp
        );
        assert_eq!(
            SurvregPredictType::parse("uq").unwrap(),
            SurvregPredictType::Uquantile
        );
        assert!(SurvregPredictType::parse("Response").is_err());
        assert!(SurvregPredictType::parse("l").is_err());
        assert!(SurvregPredictType::parse("").is_err());
        assert!(SurvregPredictType::parse("mystery").is_err());
    }

    #[test]
    fn sparse_term_assignments_and_repeated_selectors_keep_design_order() {
        let fit = probability_fit("weibull", 0.0);
        let design = ndarray::array![[1.0, 0.0, 3.0], [1.0, 0.0, -0.25]];
        let x = design.slice(ndarray::s![.., ..;2]);
        let newdata = SurvregNewdata {
            covariates: x,
            offset: None,
            strata: None,
        };
        let high = usize::MAX;
        let selected = fit
            .predict(
                Some(&newdata),
                SurvregPredictType::Terms,
                true,
                &[],
                Some(&[high, 2]),
                Some(&[1, 0, 1]),
            )
            .unwrap();
        let grouped = fit
            .predict(
                Some(&newdata),
                SurvregPredictType::Terms,
                true,
                &[],
                Some(&[high, high]),
                Some(&[0, 0]),
            )
            .unwrap();
        for (i, row) in x.outer_iter().enumerate() {
            let weighted = [row[0] * fit.coefficients[0], row[1] * fit.coefficients[1]];
            let v = &fit.variance_matrix;
            let se = |j: usize| (weighted[j] * (v[j][j] * weighted[j])).sqrt();
            assert_eq!(selected.fit[i], [weighted[0], weighted[1], weighted[0]]);
            assert_eq!(selected.se_fit.as_ref().unwrap()[i], [se(0), se(1), se(0)]);
            let variance = quadratic(ArrayView1::from(&weighted[..]), v);
            assert_eq!(grouped.fit[i], [weighted.iter().sum::<f64>(); 2]);
            assert_eq!(grouped.se_fit.as_ref().unwrap()[i], [variance.sqrt(); 2]);
        }
    }

    #[test]
    fn quadratic_form_matches_manual_expansion() {
        let variance = vec![vec![2.0, 0.5], vec![0.5, 1.0]];
        let x = [1.0, 3.0];
        assert!((quadratic(ArrayView1::from(&x), &variance) - 14.0).abs() < 1e-12);
    }

    #[test]
    fn quantile_standard_errors_match_dense_gradients_for_each_stratum() {
        let x = [1.0, -2.75];
        let mut variance = vec![
            vec![1.0, -0.1, 0.0, 0.25, 0.45],
            vec![-0.1, 0.5, -0.1, 0.0, -0.05],
            vec![0.0, -0.1, 0.43, 0.0, 0.025],
            vec![0.25, 0.0, 0.0, 0.52, 0.0],
            vec![0.45, -0.05, 0.025, 0.0, 0.75],
        ];
        let qs = [-2.4, -0.0, 0.3, 3.1, f64::INFINITY, f64::NAN];
        for covariance in [0.45, f64::INFINITY] {
            variance[0][4] = covariance;
            for stratum in 0..3 {
                let actual =
                    quantile_standard_errors((&x[..]).into(), &variance, stratum, 1.3, &qs);
                let mut gradient = [1.0, -2.75, 0.0, 0.0, 0.0];
                for (se, q) in actual.into_iter().zip(qs) {
                    gradient[x.len() + stratum] = q * 1.3;
                    let dense = quadratic((&gradient[..]).into(), &variance).sqrt();
                    assert!(se.to_bits() == dense.to_bits() || (se.is_nan() && dense.is_nan()));
                }
            }
        }
    }

    fn assert_quantile_matches_scalar_ref(
        fit: &SurvregFit,
        x: &Array2<f64>,
        offset: &[f64],
        p: &[f64],
        rows: &[usize],
        fit_tol: f64,
    ) -> SurvregPrediction {
        let newdata = SurvregNewdata {
            covariates: x.view(),
            offset: Some(offset),
            strata: None,
        };
        let pred = predict_survreg(
            fit,
            Some(&newdata),
            SurvregPredictType::Quantile,
            true,
            p,
            None,
            None,
        )
        .unwrap();
        let se = pred.se_fit.as_ref().unwrap();
        let qq = fit.distribution.quantiles(p).unwrap();
        for &i in rows {
            let eta = x[[i, 0]] * fit.coefficients[0] + x[[i, 1]] * fit.coefficients[1] + offset[i];
            let ref_se_u =
                quantile_standard_errors(x.row(i), &fit.variance_matrix, 0, fit.scale[0], &qq);
            for (k, &q) in qq.iter().enumerate() {
                let ref_f = (eta + q * fit.scale[0]).exp();
                let ref_s = response_standard_error(ref_se_u[k], 1.0 / ref_f);
                assert_eq!(pred.fit[i][k].is_nan(), ref_f.is_nan(), "row {i} q {k}");
                if ref_f.is_finite() {
                    assert!(
                        (pred.fit[i][k] - ref_f).abs() <= fit_tol * ref_f.abs().max(1e-300),
                        "row {i} q {k}: {:e} vs {:e}",
                        pred.fit[i][k],
                        ref_f
                    );
                } else if !ref_f.is_nan() {
                    assert_eq!(pred.fit[i][k], ref_f);
                }
                assert_eq!(se[i][k].is_nan(), ref_s.is_nan(), "row {i} q {k} se");
                if ref_s.is_finite() {
                    assert!(
                        (se[i][k] - ref_s).abs() <= 1e-12 * ref_s.abs().max(1e-300),
                        "row {i} q {k} se: {:e} vs {:e}",
                        se[i][k],
                        ref_s
                    );
                }
            }
        }
        pred
    }

    #[test]
    fn batch_parallel_quantile_predictions_match_scalar_reference() {
        let fit = probability_fit("weibull", 0.0);
        let n = 1100; // exceeds parallel batch threshold (1024)
        let mut x = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 {
                1.0
            } else {
                ((i % 13) as f64 - 6.0) * 0.25
            }
        });
        x[[17, 1]] = f64::NAN;
        let mut offset = vec![0.0; n];
        offset[33] = -800.0; // forces subnormal / zero exp(eta) fallback
        for p in [&[0.5][..], &[0.1, 0.25, 0.5, 0.75, 0.9][..]] {
            assert_quantile_matches_scalar_ref(
                &fit,
                &x,
                &offset,
                p,
                &[0, 17, 33, 512, n - 1],
                1e-12,
            );
        }
    }

    #[test]
    fn batch_quantile_predictions_avoid_factored_exp_overflow_underflow_and_subnormals() {
        let mut fit = probability_fit("weibull", 0.0);
        fit.scale[0] = 250.0;
        let x = Array2::from_shape_fn((32, 2), |(i, j)| if j == 0 { 1.0 } else { (i % 3) as f64 });
        let mut offset = vec![0.0; 32];
        offset[0] = -830.0; // exp(eta)==0 while q*sigma~+829.7
        offset[1] = 750.0; // exp(eta)==+inf while eta+q*sigma~+658
        offset[2] = 500.0; // exp(q*sigma)==0 while eta+q*sigma~-242
        offset[3] = -720.0; // exp(eta) subnormal while eta+q*sigma~-701
        let p = [0.05, 0.5, 0.66, 1.0 - 1e-12];
        let pred = assert_quantile_matches_scalar_ref(&fit, &x, &offset, &p, &[0, 1, 2, 3], 1e-13);
        for (row, col) in [(0, 3), (1, 1), (2, 0), (3, 2)] {
            assert!(pred.fit[row][col].is_finite() && pred.fit[row][col] > 0.0);
        }
    }
}
