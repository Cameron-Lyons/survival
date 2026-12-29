use std::collections::HashMap;

use crate::core::natural_spline::{NaturalSplineSetup, prepare_ns_for_grid_and_data};
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatMatrix, FloatVec};
use crate::internal::qr::LinpackLeastSquares;
use ndarray::ArrayView2;
use pyo3::prelude::*;
use rayon::prelude::*;

#[doc = " Numerical diagnostic curves in transformed time and coefficient units."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CoxZphSmooth {
    #[pyo3(get)]
    pub x: Vec<f64>,
    #[doc = " Prediction-time by term matrix. Singular terms contain NaNs."]
    #[pyo3(get)]
    pub y: Vec<Vec<f64>>,
    #[doc = " One standard error, before R's factor of two for plotted bands."]
    #[pyo3(get)]
    pub std_err: Option<Vec<Vec<f64>>>,
    #[doc = " Zero-based columns skipped because the spline design is singular."]
    #[pyo3(get)]
    pub skipped: Vec<usize>,
}

/// Validates that `y` contains no infinities and identifies which columns contain any NaN
/// in a single row-major pass (parallelized when large).
fn scan_y_columns(y: ArrayView2<'_, f64>) -> SurvivalResult<Vec<bool>> {
    let (_, p) = y.dim();
    if let Some(slice) = y.as_slice() {
        let scan_chunk = |chunk: &[f64]| -> Result<Vec<bool>, ()> {
            let mut has_nan = vec![false; p];
            for row in chunk.chunks_exact(p) {
                for (flag, &v) in has_nan.iter_mut().zip(row) {
                    if v.is_infinite() {
                        return Err(());
                    }
                    if v.is_nan() {
                        *flag = true;
                    }
                }
            }
            Ok(has_nan)
        };
        if slice.len() >= 32_768 {
            const CHUNK_ROWS: usize = 2048;
            let merged = slice.par_chunks(CHUNK_ROWS * p).map(scan_chunk).try_reduce(
                || vec![false; p],
                |mut acc, part| {
                    for (a, b) in acc.iter_mut().zip(part) {
                        *a |= b;
                    }
                    Ok(acc)
                },
            );
            return merged
                .map_err(|()| SurvivalError::invalid_input("residuals must be finite or NaN"));
        }
        return scan_chunk(slice)
            .map_err(|()| SurvivalError::invalid_input("residuals must be finite or NaN"));
    }
    let mut has_nan = vec![false; p];
    for (col, slot) in has_nan.iter_mut().enumerate().take(p) {
        for &v in y.column(col) {
            if v.is_infinite() {
                return Err(SurvivalError::invalid_input(
                    "residuals must be finite or NaN",
                ));
            }
            if v.is_nan() {
                *slot = true;
            }
        }
    }
    Ok(has_nan)
}

/// Attempts an upper-triangular Cholesky factorization `R^T R = G` (`df x df`)
/// and returns `Some(R)` only when `kappa_F(R) = ||R||_F * ||R^{-1}||_F <= 1e2`
/// (guaranteeing `cond_2(B^T B) <= 1e4` and >= 12 digits of precision vs Householder QR).
fn well_conditioned_cholesky(gram: &[f64], df: usize) -> Option<Vec<f64>> {
    let mut r = vec![0.0; df * df];
    let mut norm_r_sq = 0.0_f64;
    for i in 0..df {
        for j in i..df {
            let mut sum = gram[i * df + j];
            for k in 0..i {
                sum -= r[k * df + i] * r[k * df + j];
            }
            if i == j {
                if !(sum > 0.0 && sum.is_finite()) {
                    return None;
                }
                let diag = sum.sqrt();
                r[i * df + i] = diag;
                norm_r_sq += diag * diag;
            } else {
                let val = sum / r[i * df + i];
                if !val.is_finite() {
                    return None;
                }
                r[i * df + j] = val;
                norm_r_sq += val * val;
            }
        }
    }
    let mut inv_norm_sq = 0.0_f64;
    let mut col = vec![0.0; df];
    for j in 0..df {
        let diag_inv = 1.0 / r[j * df + j];
        if !diag_inv.is_finite() {
            return None;
        }
        col[j] = diag_inv;
        inv_norm_sq += diag_inv * diag_inv;
        for i in (0..j).rev() {
            let mut sum = 0.0;
            for k in (i + 1)..=j {
                sum += r[i * df + k] * col[k];
            }
            let val = -sum / r[i * df + i];
            if !val.is_finite() {
                return None;
            }
            col[i] = val;
            inv_norm_sq += val * val;
        }
    }
    let cond_f = (norm_r_sq * inv_norm_sq).sqrt();
    (cond_f.is_finite() && cond_f <= 1e2).then_some(r)
}

type NormalChunkResult = (Vec<f64>, Vec<f64>, Vec<bool>);

fn fused_normal_chunk<const FIXED_DF: usize>(
    setup: &NaturalSplineSetup,
    x_chunk: &[f64],
    y_chunk: &[f64],
    p: usize,
) -> Result<NormalChunkResult, ()> {
    let df = if FIXED_DF > 0 {
        FIXED_DF
    } else {
        setup.df_out()
    };
    let mut gram_stack = [0.0; 256];
    let mut gram = vec![0.0; df * df];
    let mut bt_y = vec![0.0; df * p];
    let mut b_stack = [0.0; 16];
    let b = &mut b_stack[..df];
    let g_buf = &mut gram_stack[..df * df];
    let mut any_nonfinite = false;
    for (&xv, y_row) in x_chunk.iter().zip(y_chunk.chunks_exact(p)) {
        setup.eval_row(xv, b);
        for i in 0..df {
            let bi = b[i];
            let g_row = &mut g_buf[i * df..];
            for j in i..df {
                g_row[j] += bi * b[j];
            }
        }
        if FIXED_DF == 4 {
            let (b0, b1, b2, b3) = (b[0], b[1], b[2], b[3]);
            let (r0, rest) = bt_y.split_at_mut(p);
            let (r1, rest) = rest.split_at_mut(p);
            let (r2, r3) = rest.split_at_mut(p);
            for j in 0..p {
                let yv = y_row[j];
                any_nonfinite |= !yv.is_finite();
                r0[j] += b0 * yv;
                r1[j] += b1 * yv;
                r2[j] += b2 * yv;
                r3[j] += b3 * yv;
            }
        } else {
            for &yv in y_row {
                any_nonfinite |= !yv.is_finite();
            }
            for i in 0..df {
                let bi = b[i];
                let dst_row = &mut bt_y[i * p..(i + 1) * p];
                for (dst, &yv) in dst_row.iter_mut().zip(y_row) {
                    *dst += bi * yv;
                }
            }
        }
    }
    gram.copy_from_slice(g_buf);
    let mut has_nan = vec![false; p];
    if any_nonfinite {
        for y_row in y_chunk.chunks_exact(p) {
            for (flag, &yv) in has_nan.iter_mut().zip(y_row) {
                if yv.is_infinite() {
                    return Err(());
                }
                if yv.is_nan() {
                    *flag = true;
                }
            }
        }
    }
    Ok((gram, bt_y, has_nan))
}

/// Fused single-pass validation, NaN detection, spline basis evaluation, and
/// accumulation of `B^T B` (`df x df`) and `B^T Y` (`df x p`) directly from `x` and `y`
/// without allocating an `n x df` observed basis matrix.
fn fused_normal_pass(
    setup: &NaturalSplineSetup,
    x: &[f64],
    y_slice: &[f64],
    p: usize,
) -> SurvivalResult<NormalChunkResult> {
    let df = setup.df_out();
    let n = x.len();
    let run_chunk = |xc: &[f64], yc: &[f64]| {
        if df == 4 {
            fused_normal_chunk::<4>(setup, xc, yc, p)
        } else {
            fused_normal_chunk::<0>(setup, xc, yc, p)
        }
    };

    if n * p >= 32_768 && n >= 2048 {
        const CHUNK_ROWS: usize = 4096;
        let parts: Result<Vec<_>, ()> = x
            .par_chunks(CHUNK_ROWS)
            .zip(y_slice.par_chunks(CHUNK_ROWS * p))
            .map(|(xc, yc)| run_chunk(xc, yc))
            .collect();
        let parts =
            parts.map_err(|()| SurvivalError::invalid_input("residuals must be finite or NaN"))?;
        let mut gram = vec![0.0; df * df];
        let mut bt_y = vec![0.0; df * p];
        let mut has_nan = vec![false; p];
        for (g, by, nan) in parts {
            for (dst, src) in gram.iter_mut().zip(g) {
                *dst += src;
            }
            for (dst, src) in bt_y.iter_mut().zip(by) {
                *dst += src;
            }
            for (dst, src) in has_nan.iter_mut().zip(nan) {
                *dst |= src;
            }
        }
        Ok((gram, bt_y, has_nan))
    } else {
        run_chunk(x, y_slice)
            .map_err(|()| SurvivalError::invalid_input("residuals must be finite or NaN"))
    }
}

fn write_smoothed_column(
    result: &mut CoxZphSmooth,
    predicted: ArrayView2<'_, f64>,
    column: usize,
    coef: &[f64],
    variance: f64,
    leverage: &[f64],
) {
    for (row, basis_row) in predicted.rows().into_iter().enumerate() {
        result.y[row][column] = basis_row.iter().zip(coef).map(|(a, b)| a * b).sum();
        if let Some(errors) = &mut result.std_err {
            errors[row][column] = (variance * leverage[row]).sqrt();
        }
    }
}

fn qr_leverage(qr: &LinpackLeastSquares, predicted: ArrayView2<'_, f64>, se: bool) -> Vec<f64> {
    if !se {
        return Vec::new();
    }
    predicted
        .rows()
        .into_iter()
        .map(|row| {
            qr.prediction_variance(row.as_slice().expect("contiguous basis row"))
                .expect("full-rank spline")
        })
        .collect()
}

pub fn cox_zph_smooth(
    x: &[f64],
    y: ArrayView2<'_, f64>,
    variance: &[f64],
    df: usize,
    nsmo: usize,
    se: bool,
) -> SurvivalResult<CoxZphSmooth> {
    let invalid = SurvivalError::invalid_input;
    if x.is_empty() || x.iter().any(|v| !v.is_finite()) {
        return Err(invalid("x must contain finite transformed event times"));
    }
    let (n, p) = y.dim();
    if n != x.len() || p == 0 || variance.len() != p {
        return Err(invalid(
            "y rows must match x and its columns must match variance",
        ));
    }
    if se && variance.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(invalid("variance must be finite and nonnegative"));
    }
    if df < 2 || nsmo < 2 {
        return Err(invalid("df and nsmo must both be at least 2"));
    }

    let (low, high) = x
        .iter()
        .copied()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    if low >= high {
        return Err(invalid(
            "smoothing requires distinct transformed event times",
        ));
    }
    let mut grid: Vec<f64> = (0..nsmo)
        .map(|i| low + (high - low) * (i as f64 / (nsmo - 1) as f64))
        .collect();
    grid[nsmo - 1] = high;

    let setup = prepare_ns_for_grid_and_data(&grid, x, df, low, high)?;
    let predicted = setup.evaluate_matrix(&grid);

    let mut result = CoxZphSmooth {
        x: grid,
        y: vec![vec![f64::NAN; p]; nsmo],
        std_err: se.then(|| vec![vec![f64::NAN; p]; nsmo]),
        skipped: Vec::new(),
    };

    // Ultra-fast single-pass normal-equations path for contiguous `y` when `B` is
    // well-conditioned (condition number < 1e3): reads `y` only once and never
    // materializes the `n x df` observed basis matrix.
    let col_has_nan = if let Some(y_slice) = y.as_slice()
        && n >= 256
        && df <= 16
        && setup.df_out() == df
    {
        let (gram, bt_y, has_nan) = fused_normal_pass(&setup, x, y_slice, p)?;
        let all_complete = !has_nan.iter().any(|&flag| flag);
        if all_complete && let Some(r_upper) = well_conditioned_cholesky(&gram, df) {
            let leverage: Vec<f64> = if se {
                let mut solved = vec![0.0; df];
                predicted
                    .rows()
                    .into_iter()
                    .map(|row| {
                        let row = row.as_slice().expect("contiguous basis row");
                        let mut sum_sq = 0.0;
                        for j in 0..df {
                            let mut prev = 0.0;
                            for k in 0..j {
                                prev += r_upper[k * df + j] * solved[k];
                            }
                            let val = (row[j] - prev) / r_upper[j * df + j];
                            solved[j] = val;
                            sum_sq += val * val;
                        }
                        sum_sq
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mut z = vec![0.0; df];
            let mut coef = vec![0.0; df];
            for column in 0..p {
                // Forward solve `R^T z = (B^T Y)[:, column]`.
                for i in 0..df {
                    let mut sum = bt_y[i * p + column];
                    for k in 0..i {
                        sum -= r_upper[k * df + i] * z[k];
                    }
                    z[i] = sum / r_upper[i * df + i];
                }
                // Back solve `R coef = z`.
                for i in (0..df).rev() {
                    let mut sum = z[i];
                    for k in i + 1..df {
                        sum -= r_upper[i * df + k] * coef[k];
                    }
                    coef[i] = sum / r_upper[i * df + i];
                }
                write_smoothed_column(
                    &mut result,
                    predicted.view(),
                    column,
                    &coef,
                    variance[column],
                    &leverage,
                );
            }
            return Ok(result);
        }
        has_nan
    } else {
        scan_y_columns(y)?
    };

    let observed = setup.evaluate_matrix(x);
    let complete_cols: Vec<usize> = (0..p).filter(|&col| !col_has_nan[col]).collect();
    let missing_cols: Vec<usize> = (0..p).filter(|&col| col_has_nan[col]).collect();

    if !complete_cols.is_empty() {
        let columns: Vec<Vec<f64>> = (0..df).map(|col| observed.column(col).to_vec()).collect();
        let qr = LinpackLeastSquares::new(columns, n);
        if qr.rank() < df {
            result.skipped.extend_from_slice(&complete_cols);
        } else {
            let leverage = qr_leverage(&qr, predicted.view(), se);
            let mut col_buf = vec![0.0; n];
            for &column in &complete_cols {
                for (dst, &src) in col_buf.iter_mut().zip(y.column(column)) {
                    *dst = src;
                }
                let coef = qr.coefficients(&col_buf);
                write_smoothed_column(
                    &mut result,
                    predicted.view(),
                    column,
                    &coef,
                    variance[column],
                    &leverage,
                );
            }
        }
    }

    if !missing_cols.is_empty() {
        let mut fits = HashMap::new();
        for column in missing_cols {
            let rows: Vec<usize> = (0..n).filter(|&row| !y[[row, column]].is_nan()).collect();
            let (qr, leverage) = fits.entry(rows.clone()).or_insert_with(|| {
                let columns = (0..df)
                    .map(|col| rows.iter().map(|&row| observed[[row, col]]).collect())
                    .collect();
                let qr = LinpackLeastSquares::new(columns, rows.len());
                let leverage = qr_leverage(&qr, predicted.view(), se && qr.rank() == df);
                (qr, leverage)
            });
            if qr.rank() < df {
                result.skipped.push(column);
                continue;
            }
            let coef =
                qr.coefficients(&rows.iter().map(|&row| y[[row, column]]).collect::<Vec<_>>());
            write_smoothed_column(
                &mut result,
                predicted.view(),
                column,
                &coef,
                variance[column],
                leverage,
            );
        }
        result.skipped.sort_unstable();
    }

    Ok(result)
}

#[cfg(feature = "python")]
#[pyfunction(name = "cox_zph_smooth")]
#[pyo3(signature = (x, y, variance, df=4, nsmo=40, se=true))]
pub(crate) fn cox_zph_smooth_py(
    py: Python<'_>,
    x: FloatVec,
    y: FloatMatrix,
    variance: FloatVec,
    df: usize,
    nsmo: usize,
    se: bool,
) -> PyResult<CoxZphSmooth> {
    Ok(py.detach(|| cox_zph_smooth(&x, y.view(), &variance, df, nsmo, se))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array, s};

    #[test]
    fn linear_spline_recovers_a_line_and_its_analytic_variance() {
        let x = [0.0, 1.0, 2.0, 3.0];
        let y = array![[1.0, 2.0], [3.0, 6.0], [5.0, 10.0], [7.0, 14.0]];
        let result = cox_zph_smooth(&x, y.view(), &[1.0, 4.0], 2, 9, true).unwrap();
        for (i, &value) in result.x.iter().enumerate() {
            assert!((result.y[i][0] - (1.0 + 2.0 * value)).abs() < 1e-12);
            assert!((result.y[i][1] - 2.0 * result.y[i][0]).abs() < 1e-12);
            let expected = (0.25 + (value - 1.5).powi(2) / 5.0).sqrt();
            let error = &result.std_err.as_ref().unwrap()[i];
            assert!((error[0] - expected).abs() < 1e-12);
            assert!((error[1] - 2.0 * expected).abs() < 1e-12);
        }
    }

    #[test]
    fn missing_residuals_use_their_own_design_and_singular_terms_are_skipped() {
        let y = array![
            [1.0, f64::NAN, f64::NAN],
            [2.0, 4.0, 2.0],
            [3.0, 6.0, f64::NAN],
            [4.0, 8.0, f64::NAN]
        ];
        let result =
            cox_zph_smooth(&[0.0, 1.0, 2.0, 3.0], y.view(), &[1.0; 3], 2, 4, true).unwrap();
        assert_eq!(result.skipped, vec![2]);
        assert!(result.y.iter().all(|row| row[2].is_nan()));
        assert!((result.y[0][1] - 2.0).abs() < 1e-12);
        assert!(result.std_err.unwrap()[0][1] > 0.7_f64.sqrt());
        assert!(cox_zph_smooth(&[0.0; 4], y.view(), &[1.0; 3], 2, 4, false).is_err());
        assert!(cox_zph_smooth(&[0.0, 1.0, 2.0, 3.0], y.view(), &[1.0; 3], 1, 4, true).is_err());
    }

    #[test]
    fn tsqr_matches_direct_linpack_across_large_complete_mixed_and_singular_designs() {
        let n = 5000;
        let p = 6;
        let df = 4;
        let nsmo = 25;
        let x: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let mut y = Array2::from_shape_fn((n, p), |(i, j)| {
            (x[i] * (j + 1) as f64).sin() + 0.25 * (i % 7) as f64
        });
        // Add NaNs to column 2 so mixed complete/missing path is exercised too.
        y[(10, 2)] = f64::NAN;
        y[(2500, 2)] = f64::NAN;
        let variance = [1.0, 2.0, 0.5, 3.0, 1.5, 0.75];

        let actual = cox_zph_smooth(&x, y.view(), &variance, df, nsmo, true).unwrap();

        // Direct reference via LinpackLeastSquares on the same spline basis.
        let mut all = actual.x.clone();
        all.extend_from_slice(&x);
        let basis = crate::core::natural_spline::ns(&all, Some(df), None, true, (0.0, 1.0))
            .unwrap()
            .values;
        let predicted = basis.slice(s![..nsmo, ..]);
        let observed = basis.slice(s![nsmo.., ..]);
        let full_cols: Vec<Vec<f64>> = (0..df).map(|c| observed.column(c).to_vec()).collect();
        let full_qr = LinpackLeastSquares::new(full_cols, n);
        for col in [0, 1, 3, 4, 5] {
            let ycol: Vec<f64> = y.column(col).to_vec();
            let coef = full_qr.coefficients(&ycol);
            for row in 0..nsmo {
                let expected_y: f64 = predicted
                    .row(row)
                    .iter()
                    .zip(&coef)
                    .map(|(a, b)| a * b)
                    .sum();
                assert!(
                    (actual.y[row][col] - expected_y).abs() < 1e-11,
                    "col {col} row {row}: {} vs {expected_y}",
                    actual.y[row][col]
                );
                let lev = full_qr
                    .prediction_variance(predicted.row(row).as_slice().unwrap())
                    .unwrap();
                let expected_se = (variance[col] * lev).sqrt();
                assert!(
                    (actual.std_err.as_ref().unwrap()[row][col] - expected_se).abs() < 1e-12,
                    "se col {col} row {row}"
                );
            }
        }
        assert!(actual.skipped.is_empty());

        // Singular spline (only 2 distinct x values for df=4) skips all complete columns.
        let x_sing: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.0 } else { 1.0 }).collect();
        let y_full = Array2::from_shape_fn((n, 3), |(i, j)| (i + j) as f64 * 0.01);
        let sing = cox_zph_smooth(&x_sing, y_full.view(), &[1.0; 3], 4, 10, true).unwrap();
        assert_eq!(sing.skipped, vec![0, 1, 2]);
        assert!(sing.y.iter().flatten().all(|v| v.is_nan()));
    }

    #[test]
    fn well_conditioned_cholesky_rejects_large_off_diagonal_shear() {
        // Upper triangular R with unit diagonal (max_diag == min_diag == 1.0)
        // but huge off-diagonal shear -> cond_F(R) ~ 1e8, must reject.
        let r_true = [[1.0_f64, 1e4, 0.0], [0.0, 1.0, 1e4], [0.0, 0.0, 1.0]];
        let mut gram = vec![0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                gram[i * 3 + j] = (0..3).map(|k| r_true[k][i] * r_true[k][j]).sum();
            }
        }
        assert!(well_conditioned_cholesky(&gram, 3).is_none());

        // Well-conditioned 4x4 Gram matrix passes.
        let good = [
            4.0, 0.5, 0.0, 0.0, 0.5, 4.0, 0.5, 0.0, 0.0, 0.5, 4.0, 0.5, 0.0, 0.0, 0.5, 4.0,
        ];
        assert!(well_conditioned_cholesky(&good, 4).is_some());
    }
}
