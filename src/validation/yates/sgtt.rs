use super::{YatesContrast, estimates, quadratic_form};
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatMatrix, FloatRows, FloatVec};
use crate::internal::qr::LinpackQr;
use crate::internal::simd::{dot_product, sum_of_squares};
use crate::internal::validation::{validate_finite, validate_length};
use pyo3::prelude::*;
use rayon::prelude::*;

const QR_TOLERANCE: f64 = 1e-7;

pub struct YatesSgttInput<'a> {
    pub x: &'a [Vec<f64>],
    pub assign: &'a [usize],
    pub adjustment_terms: &'a [Vec<usize>],
    pub beta: &'a [f64],
    pub vmat: &'a [Vec<f64>],
    pub coefficient_assign: &'a [usize],
    pub test_terms: &'a [(usize, String)],
    pub sigma2: Option<f64>,
    pub include_intercept: bool,
}

#[doc = " The estimable SAS hypothesis matrix and one test per requested term."]
#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object, get_all)]
pub struct YatesSgttResult {
    pub sas: Vec<Vec<f64>>,
    #[doc = " Original full-design column numbers retained by the QR (zero based)."]
    pub columns: Vec<usize>,
    pub test: Vec<YatesContrast>,
}

/// Unpivoted in-place Householder QR of a local `m x p` column-major block (`cols[j]` has length `m`).
/// After reduction, every column `j` is identically zero in rows `r..m` where `r = m.min(p)`,
/// so the top `r` rows hold an exact orthogonal projection `R_block` of the block.
fn householder_reduce_block(cols: &mut [Vec<f64>], m: usize) -> usize {
    let p = cols.len();
    let r = m.min(p);
    for l in 0..r {
        if l + 1 == m {
            break;
        }
        let (head, tail) = cols.split_at_mut(l + 1);
        let xl = &mut head[l];
        let mut nrmxl = sum_of_squares(&xl[l..m]).sqrt();
        if nrmxl == 0.0 {
            continue;
        }
        if xl[l] != 0.0 {
            nrmxl = nrmxl.copysign(xl[l]);
        }
        let scale = 1.0 / nrmxl;
        for v in &mut xl[l..m] {
            *v *= scale;
        }
        xl[l] += 1.0;
        let inv_xl0 = -1.0 / xl[l];
        for xj in tail.iter_mut() {
            let t = dot_product(&xl[l..m], &xj[l..m]) * inv_xl0;
            for (v, &h) in xj[l..m].iter_mut().zip(&xl[l..m]) {
                *v += t * h;
            }
        }
        xl[l] = -nrmxl;
        xl[l + 1..m].fill(0.0);
    }
    r
}

/// LINPACK column-pivoted QR on an `n x p` column-major matrix, returning `B` solving `X * B = X`
/// directly from `R_{11}^{-1} R_{12}` (eliminating `x.clone()` and all `p` calls to `qr.coefficients`).
fn self_projection_from_columns(mut x: Vec<Vec<f64>>, n: usize) -> Vec<Vec<f64>> {
    let p = x.len();
    let mut pivot: Vec<usize> = (0..p).collect();
    let mut qraux: Vec<f64> = x.iter().map(|col| sum_of_squares(col).sqrt()).collect();
    let mut original: Vec<f64> = qraux
        .iter()
        .map(|&v| if v == 0.0 { 1.0 } else { v })
        .collect();
    let mut k = p + 1;
    for l in 0..n.min(p) {
        let run = (l..k - 1)
            .take_while(|&j| qraux[j] < original[j] * QR_TOLERANCE)
            .count();
        x[l..].rotate_left(run);
        pivot[l..].rotate_left(run);
        qraux[l..].rotate_left(run);
        original[l..].rotate_left(run);
        k -= run;
        if l + 1 == n {
            continue;
        }
        let (head, tail) = x.split_at_mut(l + 1);
        let xl = &mut head[l];
        let mut nrmxl = sum_of_squares(&xl[l..]).sqrt();
        if nrmxl == 0.0 {
            continue;
        }
        if xl[l] != 0.0 {
            nrmxl = nrmxl.copysign(xl[l]);
        }
        let scale = 1.0 / nrmxl;
        for value in &mut xl[l..] {
            *value *= scale;
        }
        xl[l] += 1.0;
        let inv_xl0 = -1.0 / xl[l];
        for (offset, xj) in tail.iter_mut().enumerate() {
            let j = l + 1 + offset;
            let t = dot_product(&xl[l..], &xj[l..]) * inv_xl0;
            for (value, &h) in xj[l..].iter_mut().zip(&xl[l..]) {
                *value += t * h;
            }
            if qraux[j] != 0.0 {
                let tt = (1.0 - (xj[l].abs() / qraux[j]).powi(2)).max(0.0);
                if tt < 1e-6 {
                    qraux[j] = sum_of_squares(&xj[l + 1..]).sqrt();
                } else {
                    qraux[j] *= tt.sqrt();
                }
            }
        }
        qraux[l] = xl[l];
        xl[l] = -nrmxl;
    }
    let rank = (k - 1).min(n);

    // Extract B directly from R:
    // Pivot columns j < rank have exact unit vectors; non-pivot columns col >= rank
    // solve R_{11} * coef = R_{12}[:, col - rank] via tiny rank x rank back-substitution.
    let mut b = vec![vec![f64::NAN; p]; p];
    for j in 0..rank {
        let orig = pivot[j];
        for i in 0..rank {
            b[orig][pivot[i]] = if i == j { 1.0 } else { 0.0 };
        }
    }
    let mut rhs = vec![0.0; rank];
    for col in rank..p {
        let orig = pivot[col];
        rhs.copy_from_slice(&x[col][..rank]);
        for j in (0..rank).rev() {
            let coef = rhs[j] / x[j][j];
            b[orig][pivot[j]] = coef;
            for i in 0..j {
                rhs[i] -= coef * x[j][i];
            }
        }
    }
    b
}

/// Parallel chunked TSQR reduction of `n x p` rows filled by `fill_block(lo, hi, &mut cols)`.
fn tsqr_reduce(
    n: usize,
    p: usize,
    fill_block: impl Fn(usize, usize, &mut [Vec<f64>]) -> SurvivalResult<()> + Sync,
) -> SurvivalResult<(Vec<Vec<f64>>, usize)> {
    if n <= 256 || n <= p.saturating_mul(4) {
        let mut cols = vec![vec![0.0; n]; p];
        fill_block(0, n, &mut cols)?;
        return Ok((cols, n));
    }
    let n_threads = rayon::current_num_threads().max(1);
    let chunk_rows = (n / (n_threads * 2)).max(p.max(512));
    let blocks: Vec<(Vec<Vec<f64>>, usize)> = (0..n.div_ceil(chunk_rows))
        .into_par_iter()
        .map(|c| -> SurvivalResult<(Vec<Vec<f64>>, usize)> {
            let lo = c * chunk_rows;
            let hi = (lo + chunk_rows).min(n);
            let m = hi - lo;
            let mut cols = vec![vec![0.0; m]; p];
            fill_block(lo, hi, &mut cols)?;
            let r = householder_reduce_block(&mut cols, m);
            for col in &mut cols {
                col.truncate(r);
            }
            Ok((cols, r))
        })
        .collect::<SurvivalResult<Vec<_>>>()?;

    let total_r: usize = blocks.iter().map(|(_, r)| *r).sum();
    let mut stacked = vec![Vec::with_capacity(total_r); p];
    for (block_cols, _) in blocks {
        for (dst, src) in stacked.iter_mut().zip(block_cols) {
            dst.extend_from_slice(&src);
        }
    }
    Ok((stacked, total_r))
}

fn validate_sgtt_meta(
    n: usize,
    p: usize,
    assign: &[usize],
    adjustment_terms: &[Vec<usize>],
    beta: &[f64],
    vmat: &[Vec<f64>],
    coefficient_assign: &[usize],
    test_terms: &[(usize, String)],
    sigma2: Option<f64>,
) -> SurvivalResult<()> {
    let nterms = adjustment_terms.len();
    if n == 0 || p == 0 {
        return Err(SurvivalError::invalid_input(
            "SAS design must have rows and columns",
        ));
    }
    if assign
        .iter()
        .chain(coefficient_assign)
        .any(|&term| term > nterms)
        || test_terms
            .iter()
            .any(|(term, _)| *term == 0 || *term > nterms)
        || adjustment_terms
            .iter()
            .enumerate()
            .any(|(i, terms)| terms.iter().any(|&term| term <= i + 1 || term > nterms))
    {
        return Err(SurvivalError::invalid_input("invalid SAS term assignment"));
    }
    validate_length(
        beta.len(),
        coefficient_assign.len(),
        "coefficient assignments",
    )?;
    validate_finite(beta, "beta")?;
    validate_length(beta.len(), vmat.len(), "variance rows")?;
    for row in vmat {
        validate_length(beta.len(), row.len(), "variance columns")?;
        validate_finite(row, "variance")?;
    }
    if sigma2.is_some_and(|value| !value.is_finite() || value < 0.0) {
        return Err(SurvivalError::invalid_input(
            "sigma2 must be finite and non-negative",
        ));
    }
    Ok(())
}

fn finish_sgtt(
    mut b: Vec<Vec<f64>>,
    p: usize,
    assign: &[usize],
    adjustment_terms: &[Vec<usize>],
    beta: &[f64],
    vmat: &[Vec<f64>],
    coefficient_assign: &[usize],
    test_terms: &[(usize, String)],
    sigma2: Option<f64>,
    include_intercept: bool,
) -> SurvivalResult<YatesSgttResult> {
    let columns: Vec<usize> = (0..p)
        .filter(|&j| !b[0][j].is_nan() && (include_intercept || assign[j] != 0))
        .collect();
    validate_length(beta.len(), columns.len(), "estimable SAS columns")?;
    for row in &mut b {
        for value in row {
            if value.is_nan() {
                *value = 0.0;
            }
        }
    }
    for (i, adjusters) in adjustment_terms.iter().enumerate() {
        if adjusters.is_empty() {
            continue;
        }
        let mut predictors = vec![vec![1.0; p]];
        predictors.extend(
            (0..p)
                .filter(|&j| adjusters.contains(&assign[j]))
                .map(|j| b.iter().map(|row| row[j]).collect()),
        );
        let adjustment = LinpackQr::new(predictors, p);
        for j in (0..p).filter(|&j| assign[j] == i + 1) {
            let column: Vec<f64> = b.iter().map(|row| row[j]).collect();
            let residual = adjustment.residual(&column);
            for (row, value) in b.iter_mut().zip(residual) {
                row[j] = value;
            }
        }
    }
    let sas: Vec<Vec<f64>> = columns
        .iter()
        .map(|&i| columns.iter().map(|&j| b[j][i]).collect())
        .collect();
    let test = test_terms
        .iter()
        .map(|(term, name)| {
            let rows: Vec<Vec<f64>> = sas
                .iter()
                .zip(coefficient_assign)
                .filter(|(_, assignment)| **assignment == *term)
                .map(|(row, _)| row.clone())
                .collect();
            let (estimate, var) = estimates(&rows, beta, vmat);
            let (chisq, df) = quadratic_form(&var, &estimate);
            YatesContrast {
                name: name.clone(),
                chisq,
                df: Some(df),
                ss: sigma2.map(|s| chisq * s),
            }
        })
        .collect();
    Ok(YatesSgttResult { sas, columns, test })
}

fn run_sgtt(
    n: usize,
    ncol: Option<usize>,
    assign: &[usize],
    adjustment_terms: &[Vec<usize>],
    beta: &[f64],
    vmat: &[Vec<f64>],
    coefficient_assign: &[usize],
    test_terms: &[(usize, String)],
    sigma2: Option<f64>,
    include_intercept: bool,
    fill_block: impl Fn(usize, usize, &mut [Vec<f64>]) -> SurvivalResult<()> + Sync,
) -> SurvivalResult<YatesSgttResult> {
    let p = assign.len();
    validate_sgtt_meta(
        n,
        p,
        assign,
        adjustment_terms,
        beta,
        vmat,
        coefficient_assign,
        test_terms,
        sigma2,
    )?;
    if let Some(ncol) = ncol {
        validate_length(p, ncol, "SAS design columns")?;
    }
    let (r_cols, r_rows) = tsqr_reduce(n, p, fill_block)?;
    let b = self_projection_from_columns(r_cols, r_rows);
    finish_sgtt(
        b,
        p,
        assign,
        adjustment_terms,
        beta,
        vmat,
        coefficient_assign,
        test_terms,
        sigma2,
        include_intercept,
    )
}

pub fn yates_sgtt(input: &YatesSgttInput<'_>) -> SurvivalResult<YatesSgttResult> {
    let p = input.assign.len();
    run_sgtt(
        input.x.len(),
        None,
        input.assign,
        input.adjustment_terms,
        input.beta,
        input.vmat,
        input.coefficient_assign,
        input.test_terms,
        input.sigma2,
        input.include_intercept,
        |lo, hi, cols| {
            for (i, row) in input.x[lo..hi].iter().enumerate() {
                validate_length(p, row.len(), "SAS design columns")?;
                validate_finite(row, "SAS design")?;
                for (j, &v) in row.iter().enumerate() {
                    cols[j][i] = v;
                }
            }
            Ok(())
        },
    )
}

#[doc = " Python entry point for the native SAS hypothesis construction."]
#[cfg(feature = "python")]
#[pyfunction(name = "yates_sgtt")]
#[pyo3(signature = (x, assign, adjustment_terms, beta, vmat, coefficient_assign, test_terms, sigma2=None, include_intercept=true))]
pub(crate) fn yates_sgtt_py(
    py: Python<'_>,
    x: FloatMatrix,
    assign: Vec<usize>,
    adjustment_terms: Vec<Vec<usize>>,
    beta: FloatVec,
    vmat: FloatRows,
    coefficient_assign: Vec<usize>,
    test_terms: Vec<(usize, String)>,
    sigma2: Option<f64>,
    include_intercept: bool,
) -> PyResult<YatesSgttResult> {
    Ok(py.detach(|| {
        let p = assign.len();
        let flat = x.as_flat();
        run_sgtt(
            x.nrow(),
            Some(x.ncol()),
            &assign,
            &adjustment_terms,
            &beta,
            &vmat,
            &coefficient_assign,
            &test_terms,
            sigma2,
            include_intercept,
            |lo, hi, cols| {
                let chunk = &flat[lo * p..hi * p];
                validate_finite(chunk, "SAS design")?;
                for (i, row) in chunk.chunks_exact(p).enumerate() {
                    for (j, &v) in row.iter().enumerate() {
                        cols[j][i] = v;
                    }
                }
                Ok(())
            },
        )
    })?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_factorial_type_three_hypothesis() {
        let x = vec![
            vec![1., 0., 1., 0., 1., 0., 0., 0., 1.],
            vec![1., 1., 0., 0., 1., 0., 0., 1., 0.],
            vec![1., 0., 1., 1., 0., 0., 1., 0., 0.],
            vec![1., 1., 0., 1., 0., 1., 0., 0., 0.],
        ];
        let result = yates_sgtt(&YatesSgttInput {
            x: &x,
            assign: &[0, 1, 1, 2, 2, 3, 3, 3, 3],
            adjustment_terms: &[vec![3], vec![3], vec![]],
            beta: &[2., 3., 4., 5.],
            vmat: &[
                vec![1., 0., 0., 0.],
                vec![0., 1., 0., 0.],
                vec![0., 0., 1., 0.],
                vec![0., 0., 0., 1.],
            ],
            coefficient_assign: &[0, 1, 2, 3],
            test_terms: &[(1, "a".into())],
            sigma2: Some(2.0),
            include_intercept: true,
        })
        .unwrap();
        assert_eq!(result.columns, vec![0, 1, 3, 5]);
        let expected = [
            vec![1., 0., 0., 0.],
            vec![0., 1., 0., 0.5],
            vec![0., 0., 1., 0.5],
            vec![0., 0., 0., 1.],
        ];
        for (row, expected) in result.sas.iter().zip(expected) {
            for (actual, expected) in row.iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
        assert!((result.test[0].chisq - 24.2).abs() < 1e-10);
        assert_eq!(result.test[0].df, Some(1));
    }
}
