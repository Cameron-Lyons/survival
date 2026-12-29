pub mod agscore3;
pub mod coxscore2;

pub use agscore3::agscore3;
pub use coxscore2::coxscore2;

use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::validation::{validate_finite, validate_length, validate_non_negative};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

/// Order-preserving `u64` key matching `f64::total_cmp`.
#[inline]
pub(crate) fn f64_total_key(x: f64) -> u64 {
    let bits = x.to_bits();
    let mask = ((bits as i64) >> 63) as u64;
    bits ^ (mask >> 1) ^ (1u64 << 63)
}

/// Group `0..strata.len()` into per-stratum row lists in O(n) without global sorting.
/// Returns `None` if all rows share a single stratum (so caller skips bucketing overhead).
pub(crate) fn bucket_rows_by_strata(strata: &[i32]) -> Option<Vec<Vec<usize>>> {
    let n = strata.len();
    if n < 2 {
        return None;
    }
    let first = strata[0];
    let mut lo = first;
    let mut hi = first;
    for &s in &strata[1..] {
        if s < lo {
            lo = s;
        }
        if s > hi {
            hi = s;
        }
    }
    if lo == hi {
        return None;
    }
    let span = (i64::from(hi) - i64::from(lo)) as usize;
    if span <= n.saturating_mul(2).max(256) {
        let mut counts = vec![0usize; span + 1];
        for &s in strata {
            counts[(i64::from(s) - i64::from(lo)) as usize] += 1;
        }
        let mut slot = vec![usize::MAX; span + 1];
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (idx, &c) in counts.iter().enumerate() {
            if c > 0 {
                slot[idx] = groups.len();
                groups.push(Vec::with_capacity(c));
            }
        }
        for (row, &s) in strata.iter().enumerate() {
            let g = slot[(i64::from(s) - i64::from(lo)) as usize];
            groups[g].push(row);
        }
        Some(groups)
    } else {
        let mut map: std::collections::HashMap<i32, usize> = std::collections::HashMap::new();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (row, &s) in strata.iter().enumerate() {
            let g = *map.entry(s).or_insert_with(|| {
                let idx = groups.len();
                groups.push(Vec::new());
                idx
            });
            groups[g].push(row);
        }
        Some(groups)
    }
}

/// Partition a sorted `strata` slice into contiguous `[start..end)` stratum ranges.
pub(crate) fn sorted_strata_ranges(strata: &[i32]) -> Vec<std::ops::Range<usize>> {
    let n = strata.len();
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < n {
        let s = strata[start];
        let mut end = start + 1;
        while end < n && strata[end] == s {
            end += 1;
        }
        ranges.push(start..end);
        start = end;
    }
    ranges
}

/// Order `0..n` by `(strata[i], time[i] total_cmp, status[i] descending, i)` using
/// cache-friendly packed keys and parallel sort on large inputs.
pub(crate) fn order_by_stratum_time_status(
    strata: &[i32],
    time: &[f64],
    status: &[i32],
) -> Vec<usize> {
    let n = strata.len();
    let mut keys: Vec<(i32, u64, i32, usize)> = (0..n)
        .map(|i| (strata[i], f64_total_key(time[i]), -status[i], i))
        .collect();
    if n >= 8192 {
        keys.par_sort_unstable();
    } else {
        keys.sort_unstable();
    }
    keys.into_iter().map(|(_, _, _, i)| i).collect()
}

/// Collapsed Efron tie scalar sums over `dd in 0..deaths`:
/// collapses the `O(deaths * nvar)` tie loop into `O(deaths)` scalar work
/// plus a single `O(nvar)` vector update with zero divisions in `j`.
pub(crate) struct EfronTieScalars {
    pub cumhaz_add: f64,
    pub mh1: f64,
    pub s_ht: f64,
    pub s_hwt: f64,
    pub s_hw2t: f64,
    pub c_mh3_a: f64,
    pub c_mh3_a2: f64,
}

#[inline]
pub(crate) fn efron_tie_scalars(
    deaths: usize,
    meanwt_per_death: f64,
    denom: f64,
    e_denom: f64,
) -> EfronTieScalars {
    let d_f = deaths as f64;
    let inv_deaths = 1.0 / d_f;
    let mut s_h = 0.0;
    let mut s_hw = 0.0;
    let mut s_ht = 0.0;
    let mut s_hwt = 0.0;
    let mut s_hw2t = 0.0;
    let mut s_t = 0.0;
    let mut s_wt = 0.0;
    for dd in 0..deaths {
        let downwt = dd as f64 * inv_deaths;
        let inv_t = 1.0 / (denom - downwt * e_denom);
        let h = meanwt_per_death * inv_t;
        let hw = h * downwt;
        let ht = h * inv_t;
        let hwt = hw * inv_t;
        s_h += h;
        s_hw += hw;
        s_ht += ht;
        s_hwt += hwt;
        s_hw2t += hwt * downwt;
        s_t += inv_t;
        s_wt += downwt * inv_t;
    }
    EfronTieScalars {
        cumhaz_add: s_h,
        mh1: s_hw,
        s_ht,
        s_hwt,
        s_hw2t,
        c_mh3_a: s_t * inv_deaths,
        c_mh3_a2: s_wt * inv_deaths,
    }
}

/// Apply one tied death group's Breslow or Efron update to `cumhaz`, `xhaz`, and `resid_flat`.
#[inline]
pub(crate) fn apply_score_death_group(
    group_start: usize,
    group_end: usize,
    deaths: usize,
    meanwt: f64,
    denom: f64,
    e_denom: f64,
    method: crate::regression::TieMethod,
    status: &[i32],
    covar_flat: &[f64],
    score: &[f64],
    nvar: usize,
    a: &[f64],
    a2: &[f64],
    cumhaz: &mut f64,
    xhaz: &mut [f64],
    xbar: &mut [f64],
    mh2: &mut [f64],
    mh3: &mut [f64],
    resid_flat: &mut [f64],
) {
    if deaths < 2 || !method.is_efron() {
        let hazard = meanwt / denom;
        *cumhaz += hazard;
        for j in 0..nvar {
            let xb = a[j] / denom;
            xbar[j] = xb;
            xhaz[j] += xb * hazard;
        }
        for k in group_start..group_end {
            if status[k] == 1 {
                let c_row = &covar_flat[k * nvar..(k + 1) * nvar];
                let r_row = &mut resid_flat[k * nvar..(k + 1) * nvar];
                for j in 0..nvar {
                    r_row[j] += c_row[j] - xbar[j];
                }
            }
        }
    } else {
        let scalars = efron_tie_scalars(deaths, meanwt / deaths as f64, denom, e_denom);
        *cumhaz += scalars.cumhaz_add;
        let mh1 = scalars.mh1;
        for j in 0..nvar {
            let aj = a[j];
            let a2j = a2[j];
            xhaz[j] += scalars.s_ht * aj - scalars.s_hwt * a2j;
            mh2[j] = scalars.s_hwt * aj - scalars.s_hw2t * a2j;
            mh3[j] = scalars.c_mh3_a * aj - scalars.c_mh3_a2 * a2j;
        }
        for k in group_start..group_end {
            if status[k] == 1 {
                let sc = score[k];
                let c_row = &covar_flat[k * nvar..(k + 1) * nvar];
                let r_row = &mut resid_flat[k * nvar..(k + 1) * nvar];
                for j in 0..nvar {
                    let x = c_row[j];
                    r_row[j] += (x - mh3[j]) + sc * (x * mh1 - mh2[j]);
                }
            }
        }
    }
}

/// Scatter per-stratum `(orig_rows, flat_resid)` blocks back into an `(n, nvar)` matrix.
pub(crate) fn scatter_stratum_blocks<R: AsRef<[usize]>>(
    n: usize,
    nvar: usize,
    blocks: Vec<(R, Vec<f64>)>,
) -> Array2<f64> {
    let mut out = Array2::zeros((n, nvar));
    let dst = out.as_slice_mut().expect("zeros are contiguous");
    for (ord_s, res_s) in blocks {
        for (pos, &row) in ord_s.as_ref().iter().enumerate() {
            dst[row * nvar..(row + 1) * nvar].copy_from_slice(&res_s[pos * nvar..(pos + 1) * nvar]);
        }
    }
    out
}

/// The rows of `matrix` in `order` (row `k` is `matrix` row `order[k]`),
/// copied as whole contiguous rows.
pub(crate) fn gather_rows(matrix: ArrayView2<'_, f64>, order: &[usize]) -> Array2<f64> {
    let ncols = matrix.ncols();
    let n = order.len();
    if n == 0 || ncols == 0 {
        return Array2::zeros((n, ncols));
    }
    let source = matrix.as_standard_layout();
    let source = source.as_slice().expect("standard layout is contiguous");
    let mut rows = vec![0.0; n * ncols];
    if n >= 8192 {
        let chunk_rows = 2048usize;
        rows.par_chunks_mut(chunk_rows * ncols)
            .zip(order.par_chunks(chunk_rows))
            .for_each(|(dst_chunk, ord_chunk)| {
                for (dst_row, &src_idx) in dst_chunk.chunks_exact_mut(ncols).zip(ord_chunk) {
                    dst_row.copy_from_slice(&source[src_idx * ncols..(src_idx + 1) * ncols]);
                }
            });
    } else {
        for (dst_row, &src_idx) in rows.chunks_exact_mut(ncols).zip(order) {
            dst_row.copy_from_slice(&source[src_idx * ncols..(src_idx + 1) * ncols]);
        }
    }
    Array2::from_shape_vec((n, ncols), rows).expect("one row per ordered index")
}

/// Undoes [`gather_rows`]: row `order[k]` of the result is row `k` of `sorted`.
pub(crate) fn scatter_rows(sorted: &Array2<f64>, order: &[usize]) -> Array2<f64> {
    let ncols = sorted.ncols();
    let source = sorted.as_standard_layout();
    let source = source.as_slice().expect("standard layout is contiguous");
    let mut rows = Array2::zeros((order.len(), ncols));
    if ncols == 0 {
        return rows;
    }
    let target = rows.as_slice_mut().expect("a new array is contiguous");
    for (position, &row) in order.iter().enumerate() {
        target[row * ncols..(row + 1) * ncols]
            .copy_from_slice(&source[position * ncols..(position + 1) * ncols]);
    }
    rows
}

pub(crate) fn validate_score_inputs(
    n: usize,
    covariates: ArrayView2<'_, f64>,
    score: &[f64],
    weights: Option<&[f64]>,
    strata: Option<&[i32]>,
) -> SurvivalResult<()> {
    if covariates.nrows() != n {
        return Err(SurvivalError::invalid_input(format!(
            "covariates has {} rows but the response has {n}",
            covariates.nrows()
        )));
    }
    if covariates.ncols() == 0 {
        return Err(SurvivalError::invalid_input(
            "covariates must have at least one column",
        ));
    }
    if let Some(value) = covariates.iter().find(|value| !value.is_finite()) {
        return Err(SurvivalError::invalid_input(format!(
            "covariates contains non-finite value {value}"
        )));
    }
    validate_length(n, score.len(), "score")?;
    validate_finite(score, "score")?;
    validate_non_negative(score, "score")?;
    if let Some(weights) = weights {
        validate_length(n, weights.len(), "weights")?;
        validate_finite(weights, "weights")?;
        validate_non_negative(weights, "weights")?;
    }
    if let Some(strata) = strata {
        validate_length(n, strata.len(), "strata")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_gather_and_scatter_copy_rows_of_any_layout() {
        let matrix = Array2::from_shape_fn((3, 4), |(i, j)| (i * 4 + j) as f64 - 0.5);
        let order = [3, 0, 2, 1];
        let columns = matrix.t();
        let gathered = gather_rows(columns, &order);
        for (position, &row) in order.iter().enumerate() {
            assert_eq!(gathered.row(position), columns.row(row));
        }
        assert_eq!(scatter_rows(&gathered, &order), columns);
        let empty = Array2::<f64>::zeros((2, 0));
        assert_eq!(gather_rows(empty.view(), &[1, 0]).dim(), (2, 0));
        assert_eq!(scatter_rows(&empty, &[1, 0]).dim(), (2, 0));
    }
}
