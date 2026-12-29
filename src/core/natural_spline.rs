use crate::core::bspline::spline_design;
use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::matrix::lu_inverse;
use crate::internal::qr::LinpackQr;
use crate::internal::validation::validate_finite;
use ndarray::{Array2, s};
use pyo3::prelude::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[doc = " A natural spline basis matrix with the attributes R attaches to it."]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SplineBasisResult {
    #[doc = " Row-major `n_rows x n_cols` basis values (`NaN` rows for missing x)."]
    #[pyo3(get)]
    pub basis: Vec<f64>,
    #[pyo3(get)]
    pub n_rows: usize,
    #[pyo3(get)]
    pub n_cols: usize,
    #[doc = " Interior knots."]
    #[pyo3(get)]
    pub knots: Vec<f64>,
    #[pyo3(get)]
    pub boundary_knots: (f64, f64),
}

crate::internal::pickle::picklable!(SplineBasisResult);

#[doc = " The knot specification of an `nsk` term: interior knots (or a target"]
#[doc = " `df`), boundary knots (`None` = the 5%/95% quantiles of the data, R's"]
#[doc = " `b = 0.05` default) and whether the basis carries an intercept column."]
#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct NaturalSplineKnot {
    #[pyo3(get)]
    pub knots: Vec<f64>,
    #[pyo3(get)]
    pub boundary_knots: Option<(f64, f64)>,
    #[pyo3(get)]
    pub intercept: bool,
    #[pyo3(get)]
    pub df: Option<usize>,
}

#[pymethods]
impl NaturalSplineKnot {
    #[new]
    #[pyo3(signature = (knots=None, boundary_knots=None, df=None, intercept=None))]
    pub fn new(
        knots: Option<Vec<f64>>,
        boundary_knots: Option<(f64, f64)>,
        df: Option<usize>,
        intercept: Option<bool>,
    ) -> PyResult<Self> {
        Ok(Self::try_new(
            knots,
            boundary_knots,
            df,
            intercept.unwrap_or(false),
        )?)
    }

    #[doc = " The basis evaluated at `x`; `NaN` entries of `x` give `NaN` rows."]
    pub fn basis(&self, x: Vec<f64>) -> PyResult<SplineBasisResult> {
        Ok(self.evaluate(&x)?)
    }

    #[doc = " `basis(x) %*% coef`."]
    pub fn predict(&self, x: Vec<f64>, coef: Vec<f64>) -> PyResult<Vec<f64>> {
        validate_finite(&coef, "coef")?;
        let basis = self.evaluate(&x)?;
        if coef.len() != basis.n_cols {
            return Err(SurvivalError::invalid_input(format!(
                "coef length ({}) must match number of basis functions ({})",
                coef.len(),
                basis.n_cols
            ))
            .into());
        }
        Ok(basis
            .basis
            .chunks(basis.n_cols)
            .map(|row| row.iter().zip(&coef).map(|(b, c)| b * c).sum())
            .collect())
    }
}

impl NaturalSplineKnot {
    pub fn try_new(
        knots: Option<Vec<f64>>,
        boundary_knots: Option<(f64, f64)>,
        df: Option<usize>,
        intercept: bool,
    ) -> SurvivalResult<Self> {
        if let Some((low, high)) = boundary_knots
            && !(low.is_finite() && high.is_finite() && low < high)
        {
            return Err(SurvivalError::invalid_input(
                "boundary_knots must be finite and strictly increasing",
            ));
        }
        let knots = knots.unwrap_or_default();
        validate_finite(&knots, "knots")?;
        let minimum = 1 + usize::from(intercept);
        if let Some(df) = df
            && df < minimum
        {
            return Err(SurvivalError::invalid_input(format!(
                "df must be at least {minimum} when intercept is {intercept}"
            )));
        }
        Ok(Self {
            knots,
            boundary_knots,
            intercept,
            df,
        })
    }

    fn evaluate(&self, x: &[f64]) -> SurvivalResult<SplineBasisResult> {
        nsk_basis(
            x,
            self.df,
            (!self.knots.is_empty()).then_some(self.knots.as_slice()),
            self.intercept,
            self.boundary_knots,
        )
    }
}

#[doc = " R's `nsk(x, df = NULL, knots = NULL, Boundary.knots = <5%/95%>)` without"]
#[doc = " an intercept column."]
#[pyfunction]
#[pyo3(signature = (x, df=None, knots=None, boundary_knots=None))]
pub fn nsk(
    x: Vec<f64>,
    df: Option<usize>,
    knots: Option<Vec<f64>>,
    boundary_knots: Option<(f64, f64)>,
) -> PyResult<SplineBasisResult> {
    Ok(nsk_basis(&x, df, knots.as_deref(), false, boundary_knots)?)
}

pub fn nsk_basis(
    x: &[f64],
    df: Option<usize>,
    knots: Option<&[f64]>,
    intercept: bool,
    boundary_knots: Option<(f64, f64)>,
) -> SurvivalResult<SplineBasisResult> {
    if let Some(value) = x.iter().find(|value| value.is_infinite()) {
        return Err(SurvivalError::invalid_input(format!(
            "x contains non-finite value {value}"
        )));
    }
    let observed: Vec<f64> = x.iter().copied().filter(|value| !value.is_nan()).collect();
    if observed.is_empty() {
        return Err(SurvivalError::invalid_input(
            "x must contain at least one non-missing value",
        ));
    }
    let boundary = match boundary_knots {
        Some(pair) => pair,
        None => {
            let mut work = observed.clone();
            let q = select_quantiles_type7(&mut work, &[0.05, 0.95]);
            (q[0], q[1])
        }
    };
    let mut kx: Vec<f64> = knots.map(<[f64]>::to_vec).unwrap_or_default();
    if kx.is_empty() {
        kx = vec![boundary.0, boundary.1];
    } else {
        let max_knot = kx.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_knot = kx.iter().copied().fold(f64::INFINITY, f64::min);
        if boundary.1 > max_knot {
            kx.push(boundary.1);
        }
        if boundary.0 < min_knot {
            kx.push(boundary.0);
        }
        kx.sort_by(f64::total_cmp);
    }
    if kx.len() < 2 || kx[0] >= kx[kx.len() - 1] {
        return Err(SurvivalError::invalid_input(
            "nsk needs two distinct boundary knots",
        ));
    }
    let bknot = (kx[0], kx[kx.len() - 1]);
    let mut iknot: Vec<f64> = kx[1..kx.len() - 1].to_vec();

    let mut basis = if iknot.is_empty() {
        ns(&observed, df, None, intercept, bknot)?
    } else {
        ns(&observed, df, Some(&iknot), intercept, bknot)?
    };
    iknot = basis.knots.clone();
    let mut all: Vec<f64> = vec![bknot.0, bknot.1];
    all.extend(&iknot);
    let mut unique = Vec::with_capacity(all.len());
    for value in all {
        if !unique.contains(&value) {
            unique.push(value);
        }
    }
    if unique.len() < iknot.len() + 2 {
        basis = if unique.len() == 2 {
            ns(&observed, None, None, intercept, bknot)?
        } else {
            ns(&observed, None, Some(&unique[2..]), intercept, bknot)?
        };
        iknot = basis.knots.clone();
    }

    let mut kx = vec![bknot.0];
    kx.extend(&iknot);
    kx.push(bknot.1);
    let kbasis = ns(&kx, df, Some(&iknot), intercept, bknot)?;
    let n_obs = observed.len();
    let ibasis = if intercept {
        let inverse = lu_inverse(&kbasis.values).map_err(|_| singular_knot_basis())?;
        basis.values.dot(&inverse)
    } else {
        let with_one = |values: &Array2<f64>| {
            let mut out = Array2::ones((values.nrows(), values.ncols() + 1));
            out.slice_mut(s![.., 1..]).assign(values);
            out
        };
        let inverse = lu_inverse(&with_one(&kbasis.values)).map_err(|_| singular_knot_basis())?;
        let full = with_one(&basis.values).dot(&inverse);
        full.slice(s![.., 1..]).to_owned()
    };
    if let Some(value) = ibasis.iter().find(|value| !value.is_finite()) {
        return Err(SurvivalError::computation(format!(
            "knot-height transform produced non-finite value {value}"
        )));
    }

    let n_cols = ibasis.ncols();
    let mut values = Vec::with_capacity(x.len() * n_cols);
    let mut observed_row = 0;
    for value in x {
        if value.is_nan() {
            values.extend(std::iter::repeat_n(f64::NAN, n_cols));
        } else {
            values.extend(ibasis.row(observed_row).iter().copied());
            observed_row += 1;
        }
    }
    debug_assert_eq!(observed_row, n_obs);
    Ok(SplineBasisResult {
        basis: values,
        n_rows: x.len(),
        n_cols,
        knots: iknot,
        boundary_knots: bknot,
    })
}

fn singular_knot_basis() -> SurvivalError {
    SurvivalError::computation(
        "knot-height transform is singular; knots must be distinct and well-spaced",
    )
}

pub(crate) struct NaturalSplineBasis {
    pub(crate) values: Array2<f64>,
    pub(crate) knots: Vec<f64>,
}

/// Precomputed cubic natural-spline evaluator (`ord = 4`) with its boundary
/// constraint projection folded into a compact `m x df_out` matrix, allowing
/// zero-allocation per-row evaluation in 4*df_out FMAs.
pub(crate) struct NaturalSplineSetup {
    aknots: Vec<f64>,
    low: f64,
    high: f64,
    tt_low_proj: Option<[Vec<f64>; 2]>,
    tt_high_proj: Option<[Vec<f64>; 2]>,
    /// Row-major `m x df_out` matrix mapping B-spline basis entries `[shift..n_basis]`
    /// directly to the final `df_out` natural-spline columns (`(Q^T B)[2..]`).
    proj: Vec<f64>,
    shift: usize,
    df_out: usize,
    pub(crate) knots: Vec<f64>,
}

impl NaturalSplineSetup {
    pub(crate) fn from_knots(
        knots: Vec<f64>,
        intercept: bool,
        low: f64,
        high: f64,
        has_low: bool,
        has_high: bool,
    ) -> SurvivalResult<Self> {
        let n_interior = knots.len();
        let mut aknots: Vec<f64> = vec![low, low, low, low, high, high, high, high];
        aknots.extend(&knots);
        aknots.sort_by(f64::total_cmp);

        let n_basis = n_interior + 4;
        let shift = usize::from(!intercept);
        let m = n_basis - shift;
        let df_out = m.saturating_sub(2);

        let constraint = spline_design(&aknots, &[low, high], 4, &[2, 2])?;
        let qr_cols: Vec<Vec<f64>> = constraint
            .rows()
            .into_iter()
            .map(|row| row.as_slice().expect("contiguous")[shift..].to_vec())
            .collect();
        let qr = LinpackQr::new(qr_cols, m);

        // Precompute `proj[i * df_out + j] = (Q^T e_i)[2 + j]` once (`m` tiny solves).
        let mut proj = vec![0.0; m * df_out];
        let mut unit = vec![0.0; m];
        for i in 0..m {
            unit.fill(0.0);
            unit[i] = 1.0;
            qr.qty(&mut unit);
            proj[i * df_out..(i + 1) * df_out].copy_from_slice(&unit[2..m]);
        }

        let project_boundary = |pivot: f64| -> SurvivalResult<[Vec<f64>; 2]> {
            let tt = spline_design(&aknots, &[pivot, pivot], 4, &[0, 1])?;
            let mut r0 = tt.row(0).as_slice().expect("contiguous")[shift..].to_vec();
            let mut r1 = tt.row(1).as_slice().expect("contiguous")[shift..].to_vec();
            qr.qty(&mut r0);
            qr.qty(&mut r1);
            Ok([r0[2..m].to_vec(), r1[2..m].to_vec()])
        };
        let tt_low_proj = if has_low {
            Some(project_boundary(low)?)
        } else {
            None
        };
        let tt_high_proj = if has_high {
            Some(project_boundary(high)?)
        } else {
            None
        };

        Ok(Self {
            aknots,
            low,
            high,
            tt_low_proj,
            tt_high_proj,
            proj,
            shift,
            df_out,
            knots,
        })
    }

    #[inline]
    pub(crate) fn df_out(&self) -> usize {
        self.df_out
    }

    #[inline]
    pub(crate) fn eval_row(&self, value: f64, out: &mut [f64]) {
        let df_out = self.df_out;
        debug_assert_eq!(out.len(), df_out);
        if let Some([r0, r1]) = &self.tt_low_proj
            && value < self.low
        {
            let delta = value - self.low;
            for col in 0..df_out {
                out[col] = r0[col] + delta * r1[col];
            }
            return;
        }
        if let Some([r0, r1]) = &self.tt_high_proj
            && value > self.high
        {
            let delta = value - self.high;
            for col in 0..df_out {
                out[col] = r0[col] + delta * r1[col];
            }
            return;
        }
        let aknots = &self.aknots;
        let last_legit = aknots.len() - 4;
        let mut curs = aknots.partition_point(|&knot| knot <= value);
        if curs > last_legit && value == aknots[last_legit] {
            curs = last_legit;
        }
        let mut rdel = [0.0; 3];
        let mut ldel = [0.0; 3];
        for i in 0..3 {
            rdel[i] = aknots[curs + i] - value;
            ldel[i] = value - aknots[curs - (i + 1)];
        }
        let mut b = [1.0, 0.0, 0.0, 0.0];
        for j in 1..=3 {
            let mut saved = 0.0;
            for r in 0..j {
                let den = rdel[r] + ldel[j - 1 - r];
                if den != 0.0 {
                    let term = b[r] / den;
                    b[r] = saved + rdel[r] * term;
                    saved = ldel[j - 1 - r] * term;
                } else {
                    if r != 0 || rdel[r] != 0.0 {
                        b[r] = saved;
                    }
                    saved = 0.0;
                }
            }
            b[j] = saved;
        }
        let offset = curs - 4;
        let shift = self.shift;
        out.fill(0.0);
        for (k, &bk) in b.iter().enumerate() {
            let col = offset + k;
            if col >= shift {
                let prow = &self.proj[(col - shift) * df_out..(col - shift + 1) * df_out];
                for (dst, &p) in out.iter_mut().zip(prow) {
                    *dst += bk * p;
                }
            }
        }
    }

    pub(crate) fn evaluate_matrix(&self, x: &[f64]) -> Array2<f64> {
        let n = x.len();
        let df_out = self.df_out;
        if df_out == 0 || n == 0 {
            return Array2::zeros((n, df_out));
        }
        let mut values = Array2::zeros((n, df_out));
        let out_slice = values.as_slice_mut().expect("new array is contiguous");
        let eval_chunk = |x_chunk: &[f64], out_chunk: &mut [f64]| {
            for (&value, out_row) in x_chunk.iter().zip(out_chunk.chunks_exact_mut(df_out)) {
                self.eval_row(value, out_row);
            }
        };
        if n >= 2048 {
            const CHUNK_ROWS: usize = 2048;
            out_slice
                .par_chunks_mut(CHUNK_ROWS * df_out)
                .zip(x.par_chunks(CHUNK_ROWS))
                .for_each(|(out_chunk, x_chunk)| eval_chunk(x_chunk, out_chunk));
        } else {
            eval_chunk(x, out_slice);
        }
        values
    }
}

/// Builds a `NaturalSplineSetup` for `grid.chain(x)` where all values lie in `[low, high]`,
/// computing interior knots via `O(log n)` two-sorted-slice selection when `x` is already sorted
/// (avoiding allocating and partitioning a full copy of `x`).
pub(crate) fn prepare_ns_for_grid_and_data(
    grid: &[f64],
    x: &[f64],
    df: usize,
    low: f64,
    high: f64,
) -> SurvivalResult<NaturalSplineSetup> {
    let n_interior = df.saturating_sub(2);
    let mut knots = if n_interior == 0 {
        Vec::new()
    } else {
        let probs: Vec<f64> = (1..=n_interior)
            .map(|i| i as f64 / (n_interior + 1) as f64)
            .collect();
        if x.windows(2).all(|w| w[0].total_cmp(&w[1]).is_le()) {
            quantiles_type7_two_sorted(grid, x, &probs)
        } else {
            let mut all = Vec::with_capacity(grid.len() + x.len());
            all.extend_from_slice(grid);
            all.extend_from_slice(x);
            select_quantiles_type7(&mut all, &probs)
        }
    };
    shove_boundary_knots(&mut knots, low, high)?;
    NaturalSplineSetup::from_knots(knots, true, low, high, false, false)
}

/// Exact `k`-th order statistic (`0 <= k < a.len() + b.len()`) of two slices sorted
/// under `f64::total_cmp`, in `O(log(min(a.len(), b.len())))`.
fn kth_of_two_sorted(a: &[f64], b: &[f64], k: usize) -> f64 {
    let (a, b) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let m = a.len();
    let n = b.len();
    let mut lo = k.saturating_sub(n);
    let mut hi = k.min(m);
    while lo <= hi {
        let i = lo + (hi - lo) / 2;
        let j = k - i;
        let a_left = if i > 0 { Some(a[i - 1]) } else { None };
        let b_right = if j < n { Some(b[j]) } else { None };
        let b_left = if j > 0 { Some(b[j - 1]) } else { None };
        let a_right = if i < m { Some(a[i]) } else { None };
        if let (Some(al), Some(br)) = (a_left, b_right)
            && al.total_cmp(&br).is_gt()
        {
            hi = i - 1;
        } else if let (Some(bl), Some(ar)) = (b_left, a_right)
            && bl.total_cmp(&ar).is_gt()
        {
            lo = i + 1;
        } else {
            return match (a_right, b_right) {
                (Some(ar), Some(br)) => {
                    if ar.total_cmp(&br).is_le() {
                        ar
                    } else {
                        br
                    }
                }
                (Some(ar), None) => ar,
                (None, Some(br)) => br,
                (None, None) => unreachable!("k < a.len() + b.len()"),
            };
        }
    }
    unreachable!("binary search on valid k always terminates")
}

#[inline]
fn type7_indices(n: usize, probability: f64) -> (usize, usize, f64) {
    let fuzz = 4.0 * f64::EPSILON;
    let nppm = 1.0 + probability * (n as f64 - 1.0);
    let j = (nppm + fuzz).floor();
    let mut h = nppm - j;
    if h.abs() < fuzz {
        h = 0.0;
    }
    (
        (j as usize).clamp(1, n) - 1,
        ((j + 1.0) as usize).clamp(1, n) - 1,
        h,
    )
}

#[inline]
fn interpolate_type7(lower: f64, upper: f64, h: f64) -> f64 {
    if h == 1.0 {
        upper
    } else if h > 0.0 && h < 1.0 && lower != upper {
        (1.0 - h) * lower + h * upper
    } else {
        lower
    }
}

fn quantiles_type7_two_sorted(a: &[f64], b: &[f64], probs: &[f64]) -> Vec<f64> {
    let n = a.len() + b.len();
    probs
        .iter()
        .map(|&p| {
            let (lo_idx, hi_idx, h) = type7_indices(n, p);
            let lower = kth_of_two_sorted(a, b, lo_idx);
            if h > 0.0 {
                interpolate_type7(lower, kth_of_two_sorted(a, b, hi_idx), h)
            } else {
                lower
            }
        })
        .collect()
}

pub(crate) fn ns(
    x: &[f64],
    df: Option<usize>,
    knots: Option<&[f64]>,
    intercept: bool,
    boundary_knots: (f64, f64),
) -> SurvivalResult<NaturalSplineBasis> {
    let (low, high) = if boundary_knots.0 <= boundary_knots.1 {
        boundary_knots
    } else {
        (boundary_knots.1, boundary_knots.0)
    };
    let computed_from_df = knots.is_none() && df.is_some();
    let mut knots: Vec<f64> = match (knots, df) {
        (Some(knots), _) => knots.to_vec(),
        (None, Some(df)) => {
            let n_interior = df.saturating_sub(1 + usize::from(intercept));
            if n_interior == 0 {
                Vec::new()
            } else {
                let mut inside: Vec<f64> = x
                    .iter()
                    .copied()
                    .filter(|&v| !(v < low || v > high))
                    .collect();
                if inside.is_empty() {
                    return Err(SurvivalError::invalid_input(
                        "no x values inside the boundary knots to place interior knots",
                    ));
                }
                let probs: Vec<f64> = (1..=n_interior)
                    .map(|i| i as f64 / (n_interior + 1) as f64)
                    .collect();
                select_quantiles_type7(&mut inside, &probs)
            }
        }
        (None, None) => Vec::new(),
    };
    if computed_from_df {
        shove_boundary_knots(&mut knots, low, high)?;
    }

    let mut has_low = false;
    let mut has_high = false;
    for &v in x {
        if v < low {
            has_low = true;
        } else if v > high {
            has_high = true;
        }
    }
    let setup = NaturalSplineSetup::from_knots(knots, intercept, low, high, has_low, has_high)?;
    let values = setup.evaluate_matrix(x);
    Ok(NaturalSplineBasis {
        values,
        knots: setup.knots,
    })
}

fn select_quantiles_type7(values: &mut [f64], probs: &[f64]) -> Vec<f64> {
    let n = values.len();
    debug_assert!(n > 0);
    if probs.is_empty() {
        return Vec::new();
    }
    if values.windows(2).all(|w| w[0].total_cmp(&w[1]).is_le()) {
        return probs.iter().map(|&p| quantile_type7(values, p)).collect();
    }
    if probs.len().saturating_mul(8) >= n {
        values.sort_unstable_by(f64::total_cmp);
        return probs.iter().map(|&p| quantile_type7(values, p)).collect();
    }
    let mut start = 0usize;
    let select_at = |values: &mut [f64], start: &mut usize, idx: usize| -> f64 {
        if idx < *start {
            values[idx]
        } else {
            let (_, pivot, _) =
                values[*start..].select_nth_unstable_by(idx - *start, f64::total_cmp);
            *start = idx + 1;
            *pivot
        }
    };
    probs
        .iter()
        .map(|&p| {
            let (lo_idx, hi_idx, h) = type7_indices(n, p);
            let lower = select_at(values, &mut start, lo_idx);
            if h == 0.0 {
                lower
            } else if h < 1.0 && hi_idx == lo_idx + 1 && hi_idx >= start {
                let upper = values[start..]
                    .iter()
                    .copied()
                    .min_by(f64::total_cmp)
                    .unwrap_or(lower);
                interpolate_type7(lower, upper, h)
            } else {
                let upper = select_at(values, &mut start, hi_idx);
                interpolate_type7(lower, upper, h)
            }
        })
        .collect()
}

fn shove_boundary_knots(knots: &mut [f64], low: f64, high: f64) -> SurvivalResult<()> {
    if knots.is_empty() {
        return Ok(());
    }
    for (pivot, sign) in [(low, 1.0), (high, -1.0)] {
        if !knots.contains(&pivot) {
            continue;
        }
        let nearest = knots
            .iter()
            .copied()
            .filter(|&k| if sign > 0.0 { k > pivot } else { k < pivot })
            .fold(None, |best: Option<f64>, k| {
                Some(best.map_or(k, |b| {
                    if (k - pivot).abs() < (b - pivot).abs() {
                        k
                    } else {
                        b
                    }
                }))
            })
            .ok_or_else(|| {
                SurvivalError::invalid_input(format!(
                    "all interior knots match the {} boundary knot",
                    if sign > 0.0 { "left" } else { "right" }
                ))
            })?;
        for knot in knots.iter_mut().filter(|k| **k == pivot) {
            *knot += sign * (nearest - pivot).abs() / 8.0;
        }
    }
    Ok(())
}

pub(crate) fn quantile_type7(sorted: &[f64], probability: f64) -> f64 {
    let (lo_idx, hi_idx, h) = type7_indices(sorted.len(), probability);
    interpolate_type7(sorted[lo_idx], sorted[hi_idx], h)
}

#[cfg(test)]
#[allow(clippy::excessive_precision)]
mod tests {
    use super::*;

    fn rows(result: &SplineBasisResult) -> Vec<Vec<f64>> {
        result
            .basis
            .chunks(result.n_cols)
            .map(<[f64]>::to_vec)
            .collect()
    }

    #[test]
    fn ns_matches_r_for_explicit_knots() {
        let basis = ns(
            &[1.0, 2.5, 4.0, 7.0, 10.0],
            None,
            Some(&[3.0, 6.0]),
            false,
            (1.0, 10.0),
        )
        .unwrap();
        let expected = [
            [0.0, 0.0, 0.0],
            [
                -0.122845343733707452,
                0.44094969526769551,
                -0.280604351533987995,
            ],
            [
                0.065189184912002263,
                0.56834878911104147,
                -0.357347497832567473,
            ],
            [
                0.498970572264373358,
                0.34211664055868773,
                0.051769930034081833,
            ],
            [
                -0.150537634408602128,
                0.41397849462365582,
                0.736559139784946248,
            ],
        ];
        for (row, expected) in expected.iter().enumerate() {
            for (col, expected) in expected.iter().enumerate() {
                let actual = basis.values[[row, col]];
                assert!(
                    (actual - expected).abs() < 1e-12,
                    "[{row}, {col}]: {actual} != {expected}"
                );
            }
        }
        let basis = ns(
            &[0.5, 2.5, 4.0, 7.0, 12.0],
            None,
            Some(&[3.0, 6.0]),
            true,
            (1.0, 10.0),
        )
        .unwrap();
        let expected = [
            [
                -0.48225065196458722,
                -0.275073995262384130,
                0.75645348697155645,
                -0.481379491709172214,
            ],
            [
                0.44710430827990233,
                -0.078683656574832644,
                0.31950505558078979,
                -0.203321399005957110,
            ],
            [
                0.60915949400686498,
                0.208343982651436943,
                0.17467309532759609,
                -0.106826601788556796,
            ],
            [
                0.10363454326473556,
                0.525584479133833993,
                0.26892839666767082,
                0.098344267055638035,
            ],
            [
                0.0,
                -0.731182795698924526,
                0.51075268817204256,
                1.220430107526882191,
            ],
        ];
        for (row, expected) in expected.iter().enumerate() {
            for (col, expected) in expected.iter().enumerate() {
                let actual = basis.values[[row, col]];
                assert!(
                    (actual - expected).abs() < 1e-12,
                    "[{row}, {col}]: {actual} != {expected}"
                );
            }
        }
    }

    #[test]
    fn nsk_is_knot_height_parameterised() {
        let result = nsk_basis(
            &[1.0, 3.0, 5.0, 7.0, 10.0],
            None,
            Some(&[3.0, 5.0, 7.0]),
            false,
            Some((1.0, 10.0)),
        )
        .unwrap();
        assert_eq!(result.n_rows, 5);
        assert_eq!(result.n_cols, 4);
        assert_eq!(result.knots, vec![3.0, 5.0, 7.0]);
        for (row, values) in rows(&result).iter().enumerate() {
            for (col, actual) in values.iter().enumerate() {
                let expected = if row > 0 && row - 1 == col { 1.0 } else { 0.0 };
                assert!(
                    (actual - expected).abs() < 1e-10,
                    "[{row}, {col}] = {actual}"
                );
            }
        }
    }

    #[test]
    fn nsk_df_places_quantile_knots_and_default_boundary() {
        let result = nsk_basis(&[1.0, 2.0, 3.0, 4.0, 5.0], Some(3), None, false, None).unwrap();
        assert_eq!(result.n_cols, 3);
        assert!((result.boundary_knots.0 - 1.2).abs() < 1e-12);
        assert!((result.boundary_knots.1 - 4.8).abs() < 1e-12);
        assert!((result.knots[0] - 2.6666666666666665).abs() < 1e-12);
        assert!((result.knots[1] - 3.333333333333333).abs() < 1e-12);
        let expected = [
            [
                -0.30663390663390655,
                0.12972972972972971,
                -0.0075075075075074962,
            ],
            [
                1.02389993299084203,
                -0.36452981907527365,
                0.0210954756409301933,
            ],
            [
                0.52303439803439766,
                0.52303439803439866,
                -0.0230343980343980653,
            ],
            [
                -0.36452981907527360,
                1.02389993299084203,
                0.3195344104435014487,
            ],
            [
                0.12972972972972999,
                -0.30663390663390683,
                1.1844116844116845400,
            ],
        ];
        for (row, expected) in expected.iter().enumerate() {
            for (actual, expected) in rows(&result)[row].iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
            }
        }
    }

    #[test]
    fn nsk_keeps_missing_rows_and_widens_the_boundary_to_the_knots() {
        let result =
            nsk_basis(&[1.0, f64::NAN, 2.0, 3.0, 4.0], Some(3), None, false, None).unwrap();
        let observed = nsk_basis(&[1.0, 2.0, 3.0, 4.0], Some(3), None, false, None).unwrap();
        assert_eq!(result.n_rows, 5);
        assert!(rows(&result)[1].iter().all(|v| v.is_nan()));
        assert_eq!(rows(&result)[2], rows(&observed)[1]);

        let widened = nsk_basis(
            &[2.0, 3.0, 4.0],
            None,
            Some(&[1.0, 6.0]),
            false,
            Some((2.0, 4.0)),
        )
        .unwrap();
        assert_eq!(widened.boundary_knots, (1.0, 6.0));
        assert!(widened.knots.is_empty());
    }

    #[test]
    fn nsk_collapses_duplicate_quantile_knots() {
        let tied = nsk_basis(&[0.0, 1.0, 1.0, 1.0, 2.0], Some(4), None, false, None)
            .expect("duplicate computed knots collapse like R's nsk");
        assert_eq!(tied.n_cols, 2);
        assert_eq!(tied.knots, vec![1.0]);
    }

    #[test]
    fn predict_and_constructor_validate() {
        let spline =
            NaturalSplineKnot::try_new(Some(vec![3.0, 5.0, 7.0]), Some((1.0, 10.0)), None, false)
                .unwrap();
        let x = vec![1.0, 3.0, 5.0, 7.0, 10.0];
        let predictions = spline.predict(x, vec![30.0, 50.0, 70.0, 100.0]).unwrap();
        for (actual, expected) in predictions.iter().zip([0.0, 30.0, 50.0, 70.0, 100.0]) {
            assert!((actual - expected).abs() < 1e-9);
        }
        assert!(NaturalSplineKnot::try_new(None, Some((2.0, 2.0)), Some(3), false).is_err());
        assert!(NaturalSplineKnot::try_new(None, Some((0.0, 10.0)), Some(1), true).is_err());
        assert!(NaturalSplineKnot::try_new(Some(vec![f64::NAN]), None, None, false).is_err());
        assert!(nsk_basis(&[1.0, f64::INFINITY], Some(3), None, false, None).is_err());
        assert!(nsk_basis(&[f64::NAN], Some(3), None, false, None).is_err());
        assert!(nsk_basis(&[1.0, 1.0], Some(3), None, false, None).is_err());
        assert_eq!(
            nsk(vec![1.0, 2.0, 3.0], Some(2), None, None)
                .unwrap()
                .n_cols,
            2
        );
    }

    #[test]
    fn quantile_type7_matches_r() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(quantile_type7(&x, 0.05), 1.2);
        assert_eq!(quantile_type7(&x, 0.5), 3.0);
        assert!((quantile_type7(&x, 1.0 / 3.0) - 2.3333333333333335).abs() < 1e-15);
        assert_eq!(quantile_type7(&x, 1.0), 5.0);
        assert_eq!(quantile_type7(&[7.0], 0.3), 7.0);
    }
}
