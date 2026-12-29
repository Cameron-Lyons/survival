#[cfg(feature = "python")]
use super::scaling::stable_mean;
#[cfg(any(test, feature = "python"))]
use super::scaling::{PredictionRisks, PredictorOrigin};
#[cfg(feature = "python")]
use super::{
    Basehaz, CoxNewData, CoxPrediction, CoxSurvfitCurve, CoxTermsPrediction, PredictReference,
    SurvfitOptions, default_assign,
};
use super::{CoxPHFit, CoxphData, CoxphOptions};
#[cfg(feature = "python")]
use crate::constants::PARALLEL_CELL_THRESHOLD;
#[cfg(any(test, feature = "python"))]
use crate::core::strata_order::validate_intervals;
use crate::error::SurvivalError;
#[cfg(any(test, feature = "python"))]
use crate::error::SurvivalResult;
#[cfg(feature = "python")]
use crate::internal::matrix::matrix_rows;
use crate::internal::numpy_utils::{FloatMatrix, FloatVec, IntVec};
#[cfg(feature = "python")]
use crate::internal::step::find_interval;
#[cfg(any(test, feature = "python"))]
use crate::internal::validation::{validate_finite, validate_length};
use crate::regression::cox_optimizer::TieMethod;
#[cfg(any(test, feature = "python"))]
use crate::regression::cox_optimizer::predictor_bound_needs_anchor;
#[cfg(feature = "python")]
use crate::regression::coxph_diagnostics::SchoenfeldResiduals;
#[cfg(feature = "python")]
use crate::validation::BrierResult;
#[cfg(feature = "python")]
use crate::validation::brier::{BrierOutcomes, brier_of_rows};
#[cfg(any(test, feature = "python"))]
use ndarray::{Array2, ArrayView2};
use pyo3::prelude::*;
#[cfg(any(test, feature = "python"))]
use rayon::prelude::*;
#[cfg(any(test, feature = "python"))]
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(feature = "python")]
mod borrowed {
    use super::FloatMatrix as OwnedFloatMatrix;
    use ndarray::ArrayView2;
    use numpy::{
        PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods,
    };
    use pyo3::{Borrowed, FromPyObject, PyAny, PyErr, PyResult, types::PyAnyMethods};

    pub(super) enum FloatMatrix<'py> {
        Borrowed(PyReadonlyArray2<'py, f64>),
        Owned(OwnedFloatMatrix),
    }

    impl<'py> FloatMatrix<'py> {
        pub(super) fn view(&self) -> ArrayView2<'_, f64> {
            match self {
                Self::Borrowed(array) => array.as_array(),
                Self::Owned(matrix) => matrix.view(),
            }
        }

        pub(super) fn into_owned(self) -> OwnedFloatMatrix {
            match self {
                Self::Borrowed(array) => OwnedFloatMatrix::from_view(array.as_array()),
                Self::Owned(matrix) => matrix,
            }
        }
    }

    impl<'py> FromPyObject<'_, 'py> for FloatMatrix<'py> {
        type Error = PyErr;

        fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
            if obj.is_exact_instance_of::<PyUntypedArray>()
                && let Ok(array) = obj.cast::<PyArray2<f64>>()
            {
                let array = array.to_owned();
                if array.is_aligned() && !array.is_empty() {
                    return Ok(Self::Borrowed(array.readonly()));
                }
            }
            obj.extract::<OwnedFloatMatrix>().map(Self::Owned)
        }
    }
}

#[cfg(any(test, feature = "python"))]
const DIRECT_DOT_BLOCK_ROWS: usize = 4096;
#[cfg(any(test, feature = "python"))]
const PARALLEL_DOT_CELLS: usize = 131_072;
#[cfg(feature = "python")]
const SURVIVAL_FILL_CHUNK_ROWS: usize = 8192;
// Slightly below cox_optimizer::predictors::PREDICTOR_PRECISION_LIMIT (67_108_864.0)
// so `c.abs() <= SAFE_COVARIATE_LIMIT / max_beta` mathematically guarantees
// `!predictor_bound_needs_anchor(c.abs() * max_beta)` without an extra multiply.
#[cfg(any(test, feature = "python"))]
const SAFE_COVARIATE_LIMIT: f64 = 67_108_863.0;

#[cfg(any(test, feature = "python"))]
fn validate_x_finite(x: ArrayView2<'_, f64>, allow_missing: bool) -> SurvivalResult<()> {
    if let Some(value) = x
        .iter()
        .find(|value| value.is_infinite() || (!allow_missing && value.is_nan()))
    {
        return Err(SurvivalError::invalid_input(format!(
            "newdata contains non-finite value {value}"
        )));
    }
    Ok(())
}

#[cfg(any(test, feature = "python"))]
fn for_each_block(
    out: &mut [f64],
    block_rows: usize,
    parallel: bool,
    f: impl Fn(usize, &mut [f64]) + Sync,
) {
    if parallel {
        out.par_chunks_mut(block_rows)
            .enumerate()
            .for_each(|(idx, block)| f(idx, block));
    } else {
        for (idx, block) in out.chunks_mut(block_rows).enumerate() {
            f(idx, block);
        }
    }
}

/// Computes `cov_lp[i] = sum_j (x[i, j] - means[j]) * coef[j]` directly on `x`
/// without copying or transposing `x`, while checking finiteness and safe scale.
/// Returns `(cov_lp, unsafe_covariate)`.
// `!(c.abs() <= limit)` intentionally flags NaN, Inf, and `|c| > limit` in one comparison.
#[cfg(any(test, feature = "python"))]
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn direct_validate_and_dot(
    x: ArrayView2<'_, f64>,
    means: &[f64],
    coef: &[f64],
    allow_missing: bool,
) -> SurvivalResult<(Vec<f64>, bool)> {
    let (m, p) = x.dim();
    if m == 0 || p == 0 {
        return Ok((vec![0.0; m], false));
    }
    let max_beta = coef.iter().map(|b| b.abs()).fold(0.0, f64::max);
    let limit = if max_beta > 0.0 {
        (SAFE_COVARIATE_LIMIT / max_beta).min(f64::MAX)
    } else {
        f64::MAX
    };
    let parallel = m.saturating_mul(p) >= PARALLEL_DOT_CELLS && m >= 2 * DIRECT_DOT_BLOCK_ROWS;
    let flagged = AtomicBool::new(false);
    let mut out = vec![0.0_f64; m];

    if let Some(row_slice) = x.as_slice() {
        for_each_block(
            &mut out,
            DIRECT_DOT_BLOCK_ROWS,
            parallel,
            |chunk_idx, block| {
                let i0 = chunk_idx * DIRECT_DOT_BLOCK_ROWS;
                let mut local_flag = false;
                for (r, dst) in block.iter_mut().enumerate() {
                    let row = &row_slice[(i0 + r) * p..(i0 + r + 1) * p];
                    let mut acc = 0.0_f64;
                    for j in 0..p {
                        let c = row[j] - means[j];
                        local_flag |= !(c.abs() <= limit);
                        acc += c * coef[j];
                    }
                    *dst = acc;
                }
                if local_flag {
                    flagged.store(true, Ordering::Relaxed);
                }
            },
        );
    } else if x.strides()[0] == 1 {
        let cols: Vec<&[f64]> = (0..p)
            .map(|j| x.column(j).to_slice().expect("unit row stride"))
            .collect();
        for_each_block(
            &mut out,
            DIRECT_DOT_BLOCK_ROWS,
            parallel,
            |chunk_idx, block| {
                let i0 = chunk_idx * DIRECT_DOT_BLOCK_ROWS;
                let len = block.len();
                let mut local_flag = false;
                for (j, col) in cols.iter().enumerate() {
                    let slice = &col[i0..i0 + len];
                    let mean = means[j];
                    let beta = coef[j];
                    if j == 0 {
                        for r in 0..len {
                            let c = slice[r] - mean;
                            local_flag |= !(c.abs() <= limit);
                            block[r] = c * beta;
                        }
                    } else {
                        for r in 0..len {
                            let c = slice[r] - mean;
                            local_flag |= !(c.abs() <= limit);
                            block[r] += c * beta;
                        }
                    }
                }
                if local_flag {
                    flagged.store(true, Ordering::Relaxed);
                }
            },
        );
    } else {
        let mut local_flag = false;
        for (i, row) in x.outer_iter().enumerate() {
            let mut acc = 0.0_f64;
            for (j, &v) in row.iter().enumerate() {
                let c = v - means[j];
                local_flag |= !(c.abs() <= limit);
                acc += c * coef[j];
            }
            out[i] = acc;
        }
        flagged.store(local_flag, Ordering::Relaxed);
    }

    if flagged.load(Ordering::Relaxed) {
        validate_x_finite(x, allow_missing)?;
        let unsafe_cov = x.outer_iter().any(|row| {
            row.iter()
                .zip(means)
                .any(|(&v, &mean)| predictor_bound_needs_anchor((v - mean).abs() * max_beta))
        });
        return Ok((out, unsafe_cov));
    }
    Ok((out, false))
}

#[cfg(feature = "python")]
fn check_no_orphan_new_args(
    has_newdata: bool,
    has_strata: bool,
    has_offset: bool,
    has_time: bool,
    has_entry: bool,
) -> SurvivalResult<()> {
    if !has_newdata && (has_strata || has_offset || has_time || has_entry) {
        return Err(SurvivalError::invalid_input(
            "new_strata, new_offset, new_time and new_entry require newdata",
        ));
    }
    Ok(())
}

#[cfg(any(test, feature = "python"))]
#[cfg_attr(not(feature = "python"), allow(dead_code))]
struct PreparedBorrowedNewdata {
    nrows: usize,
    log_risk: PredictionRisks,
    stratum_pos: Option<Vec<usize>>,
}

#[cfg(feature = "python")]
impl PreparedBorrowedNewdata {
    fn risks(&self) -> Vec<f64> {
        match &self.log_risk {
            PredictionRisks::Scalar(values) => {
                if values.len() >= PARALLEL_CELL_THRESHOLD {
                    values.par_iter().map(|&v| v.exp()).collect()
                } else {
                    values.iter().map(|&v| v.exp()).collect()
                }
            }
            PredictionRisks::Scaled(_) => self.log_risk.risks(),
        }
    }
}

#[cfg(feature = "python")]
fn fill_survival_row<const COMPLEMENT: bool>(
    curves: &super::log_curves::CachedCurves,
    logs: Option<&[super::log_curves::LogCurve]>,
    prepared: &PreparedBorrowedNewdata,
    risk: &[f64],
    at: f64,
    row: &mut [f64],
    parallel_inner: bool,
) {
    let stratum_pos = prepared.stratum_pos.as_deref();
    if let Some(logs) = logs {
        let indices: Vec<usize> = curves
            .iter()
            .map(|curve| find_interval(&curve.time, at, false))
            .collect();
        for (i, dst) in row.iter_mut().enumerate() {
            let s = stratum_pos.map_or(0, |p| p[i]);
            let idx = indices[s];
            let surv = if idx == 0 {
                1.0
            } else {
                (-logs[s].log_cumulative[idx - 1].exp_at_scale(prepared.log_risk.scale(i))).exp()
            };
            *dst = if COMPLEMENT { 1.0 - surv } else { surv };
        }
        return;
    }

    let baselines: Vec<(bool, f64, f64)> = curves
        .iter()
        .map(|curve| {
            let idx = find_interval(&curve.time, at, false);
            match idx.checked_sub(1) {
                None => (false, 0.0, 1.0),
                Some(j) => {
                    let cumhaz = curve.cumhaz[j];
                    (true, cumhaz, (-cumhaz).exp())
                }
            }
        })
        .collect();
    let fill_slice = |sub: &mut [f64], offset: usize| {
        let r_slice = &risk[offset..offset + sub.len()];
        let adjust = |surv: f64| if COMPLEMENT { 1.0 - surv } else { surv };
        match stratum_pos {
            None => {
                let (present, cumhaz, baseline) = baselines[0];
                if !present {
                    sub.fill(adjust(1.0));
                } else if baseline == 0.0 && cumhaz.is_finite() {
                    let neg_ch = -cumhaz;
                    for (dst, &r) in sub.iter_mut().zip(r_slice) {
                        *dst = adjust((neg_ch * r).exp());
                    }
                } else {
                    for (dst, &r) in sub.iter_mut().zip(r_slice) {
                        *dst = adjust(baseline.powf(r));
                    }
                }
            }
            Some(pos) => {
                let p_slice = &pos[offset..offset + sub.len()];
                for ((dst, &r), &s) in sub.iter_mut().zip(r_slice).zip(p_slice) {
                    let (present, cumhaz, baseline) = baselines[s];
                    let surv = if !present {
                        1.0
                    } else if baseline == 0.0 && cumhaz.is_finite() {
                        (-cumhaz * r).exp()
                    } else {
                        baseline.powf(r)
                    };
                    *dst = adjust(surv);
                }
            }
        }
    };
    if parallel_inner && row.len() >= 2 * SURVIVAL_FILL_CHUNK_ROWS {
        row.par_chunks_mut(SURVIVAL_FILL_CHUNK_ROWS)
            .enumerate()
            .for_each(|(chunk_idx, sub)| {
                fill_slice(sub, chunk_idx * SURVIVAL_FILL_CHUNK_ROWS);
            });
    } else {
        fill_slice(row, 0);
    }
}

#[cfg(any(test, feature = "python"))]
impl CoxPHFit {
    fn map_strata_positions(
        &self,
        strata: Option<&[i32]>,
        m: usize,
    ) -> SurvivalResult<Option<Vec<usize>>> {
        let Some(strata) = strata else {
            return Ok(None);
        };
        let err = |code| {
            SurvivalError::invalid_input(format!(
                "New data has a strata not found in the original model: {code}"
            ))
        };
        if let [c0] = self.sorted.codes.as_slice() {
            if let Some(&bad) = strata.iter().find(|&&c| c != *c0) {
                return Err(err(bad));
            }
            return Ok(Some(vec![0; m]));
        }
        let mut positions = Vec::with_capacity(m);
        for &code in strata {
            let pos = match self.sorted.codes.as_slice() {
                [c0, c1] if code == *c0 => 0,
                [c0, c1] if code == *c1 => 1,
                [_, _] => return Err(err(code)),
                _ => self.sorted.position_of(code).ok_or_else(|| err(code))?,
            };
            positions.push(pos);
        }
        Ok(Some(positions))
    }

    fn validate_borrowed_metadata(
        &self,
        m: usize,
        ncols: usize,
        allow_missing: bool,
        strata: Option<&[i32]>,
        offset: Option<&[f64]>,
        time: Option<&[f64]>,
        entry: Option<&[f64]>,
    ) -> SurvivalResult<Option<Vec<usize>>> {
        if let Some(strata) = strata {
            validate_length(m, strata.len(), "newdata strata")?;
        }
        if let Some(offset) = offset {
            validate_length(m, offset.len(), "newdata offset")?;
            if let Some(value) = offset
                .iter()
                .find(|value| value.is_infinite() || (!allow_missing && value.is_nan()))
            {
                return Err(SurvivalError::invalid_input(format!(
                    "newdata offset contains non-finite value {value}"
                )));
            }
        }
        if let Some(time) = time {
            validate_length(m, time.len(), "newdata time")?;
            validate_finite(time, "newdata time")?;
        }
        if let Some(entry) = entry {
            validate_length(m, entry.len(), "newdata entry")?;
            validate_finite(entry, "newdata entry")?;
        }
        if let (Some(entry), Some(time)) = (entry, time) {
            validate_intervals(entry, time)?;
        }
        if ncols != self.nvar() {
            return Err(SurvivalError::invalid_input(format!(
                "newdata has {ncols} columns but the model has {}",
                self.nvar()
            )));
        }
        self.map_strata_positions(strata, m)
    }

    fn validate_and_dot_borrowed(
        &self,
        x: ArrayView2<'_, f64>,
        means: &[f64],
        allow_missing: bool,
        strata: Option<&[i32]>,
        offset: Option<&[f64]>,
        time: Option<&[f64]>,
        entry: Option<&[f64]>,
    ) -> SurvivalResult<(Vec<f64>, bool, Option<Vec<usize>>)> {
        let (m, ncols) = x.dim();
        if m == 0 {
            return Err(SurvivalError::invalid_input(
                "newdata must have at least one row",
            ));
        }
        if ncols != self.nvar() {
            validate_x_finite(x, allow_missing)?;
            self.validate_borrowed_metadata(m, ncols, allow_missing, strata, offset, time, entry)?;
            unreachable!("ncols mismatch must return an error");
        }
        let coef = self.coefficients_or_zero();
        let (lp, unsafe_cov) = direct_validate_and_dot(x, means, &coef, allow_missing)?;
        let stratum_pos =
            self.validate_borrowed_metadata(m, ncols, allow_missing, strata, offset, time, entry)?;
        Ok((lp, unsafe_cov, stratum_pos))
    }

    fn prepare_borrowed_newdata(
        &self,
        x: ArrayView2<'_, f64>,
        allow_missing: bool,
        strata: Option<&[i32]>,
        offset: Option<&[f64]>,
        time: Option<&[f64]>,
        entry: Option<&[f64]>,
        require_strata_msg: Option<&str>,
    ) -> SurvivalResult<PreparedBorrowedNewdata> {
        let m = x.nrows();
        let (mut lp, unsafe_cov, stratum_pos) = self.validate_and_dot_borrowed(
            x,
            &self.means,
            allow_missing,
            strata,
            offset,
            time,
            entry,
        )?;
        if let Some(msg) = require_strata_msg
            && strata.is_none()
            && self.sorted.nstrata() > 1
        {
            return Err(SurvivalError::invalid_input(msg));
        }
        let owned_origins;
        let origins: &[PredictorOrigin] = match self.curves.get() {
            Some(curves) => &curves.origins,
            None => {
                owned_origins = self.curve_origins(self.offset_mean());
                &owned_origins
            }
        };
        let needs_fallback = unsafe_cov
            || origins
                .iter()
                .any(|o| o.covariates.is_some() || o.offset.abs() > 200.0)
            || offset.is_some_and(|vals| vals.iter().any(|v| v.abs() > 200.0));
        let log_risk = if needs_fallback {
            self.prediction_log_risks_at(x, offset, origins, strata)
        } else {
            let uniform_origin =
                stratum_pos.is_none() || origins.iter().all(|o| o.offset == origins[0].offset);
            if uniform_origin {
                let origin_off = origins[0].offset;
                if let Some(offset) = offset {
                    for (v, &o) in lp.iter_mut().zip(offset) {
                        *v = (*v + o) - origin_off;
                    }
                } else if origin_off != 0.0 {
                    for v in &mut lp {
                        *v -= origin_off;
                    }
                }
            } else {
                let pos = stratum_pos.as_deref().expect("non-uniform requires strata");
                if let Some(offset) = offset {
                    for ((v, &o), &s) in lp.iter_mut().zip(offset).zip(pos) {
                        *v = (*v + o) - origins[s].offset;
                    }
                } else {
                    for (v, &s) in lp.iter_mut().zip(pos) {
                        *v -= origins[s].offset;
                    }
                }
            }
            PredictionRisks::Scalar(lp)
        };
        Ok(PreparedBorrowedNewdata {
            nrows: m,
            log_risk,
            stratum_pos,
        })
    }
}

#[cfg(feature = "python")]
impl CoxPHFit {
    fn compute_survival_at_prepared(
        &self,
        times: &[f64],
        prepared: &PreparedBorrowedNewdata,
    ) -> SurvivalResult<Array2<f64>> {
        let m = prepared.nrows;
        if times.is_empty() {
            return Ok(Array2::ones((0, m)));
        }
        let curves = self.baseline_curves()?;
        let logs = prepared
            .log_risk
            .needs_logs(curves.stable)
            .then(|| curves.logs());
        let risk = if logs.is_some() {
            Vec::new()
        } else {
            prepared.risks()
        };
        let mut result = Array2::zeros((times.len(), m));
        let cells = result
            .as_slice_mut()
            .expect("a new array is in standard layout");
        if m > 0 && times.len().saturating_mul(m) >= PARALLEL_CELL_THRESHOLD {
            let parallel_inner =
                logs.is_none() && times.len() < 8 && m >= 2 * SURVIVAL_FILL_CHUNK_ROWS;
            cells.par_chunks_mut(m).zip(times).for_each(|(row, &at)| {
                fill_survival_row::<false>(curves, logs, prepared, &risk, at, row, parallel_inner);
            });
        } else {
            for (row, &at) in cells.chunks_mut(m.max(1)).zip(times) {
                fill_survival_row::<false>(curves, logs, prepared, &risk, at, row, false);
            }
        }
        Ok(result)
    }

    fn compute_expected_prepared(
        &self,
        prepared: &PreparedBorrowedNewdata,
        time: &[f64],
        entry: Option<&[f64]>,
        as_survival: bool,
    ) -> SurvivalResult<CoxPrediction> {
        let m = prepared.nrows;
        let curves = self.baseline_curves()?;
        let logs = prepared
            .log_risk
            .needs_logs(curves.stable)
            .then(|| curves.logs());
        let stratum_pos = prepared.stratum_pos.as_deref();
        let scalar = match &prepared.log_risk {
            PredictionRisks::Scalar(v) => Some(v.as_slice()),
            PredictionRisks::Scaled(_) => None,
        };
        let mut fit = vec![0.0_f64; m];
        for_each_block(
            &mut fit,
            DIRECT_DOT_BLOCK_ROWS,
            m >= 2 * DIRECT_DOT_BLOCK_ROWS,
            |chunk_idx, block| {
                let i0 = chunk_idx * DIRECT_DOT_BLOCK_ROWS;
                for (r, dst) in block.iter_mut().enumerate() {
                    let i = i0 + r;
                    let s = stratum_pos.map_or(0, |p| p[i]);
                    let curve = &curves[s];
                    let first = entry.map_or(0, |e| find_interval(&curve.time, e[i], false));
                    let end = find_interval(&curve.time, time[i], false);
                    let haz = if let Some(logs) = logs {
                        logs[s].range_hazard(first, end, prepared.log_risk.scale(i))
                    } else {
                        let risk = match scalar {
                            Some(v) => v[i].exp(),
                            None => prepared.log_risk.scale(i).exp_at(0.0),
                        };
                        let h_end = end.checked_sub(1).map_or(0.0, |j| curve.cumhaz[j]);
                        let h_first = first.checked_sub(1).map_or(0.0, |j| curve.cumhaz[j]);
                        (h_end - h_first) * risk
                    };
                    *dst = if as_survival { (-haz).exp() } else { haz };
                }
            },
        );
        Ok(CoxPrediction { fit, se_fit: None })
    }

    fn compute_expected_survival_prepared(
        &self,
        prepared: &PreparedBorrowedNewdata,
        group: &[usize],
        weights: &[f64],
        y: Option<&[f64]>,
        times: Option<&[f64]>,
        method: &str,
    ) -> SurvivalResult<crate::population::SurvExpResult> {
        use crate::population::{CoxExpectedBaseline, survexp_cox_prepared};
        let curves = self.baseline_curves()?;
        let strata: Vec<usize> = match &prepared.stratum_pos {
            Some(pos) => pos.clone(),
            None => vec![0; prepared.nrows],
        };
        let events: Vec<Vec<usize>> = curves
            .iter()
            .map(|curve| {
                curve
                    .n_event
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &n)| (n > 0.0).then_some(i))
                    .collect()
            })
            .collect();
        if prepared.log_risk.needs_logs(curves.stable) {
            let baselines: Vec<CoxExpectedBaseline> = curves
                .iter()
                .zip(&events)
                .map(|(curve, ev)| CoxExpectedBaseline {
                    time: ev.iter().map(|&i| curve.time[i]).collect(),
                    cumhaz: vec![0.0; ev.len()],
                })
                .collect();
            let evaluate = |row: usize, previous: usize, current: usize| {
                let s = strata[row];
                let first = previous.checked_sub(1).map_or(0, |k| events[s][k] + 1);
                let end = current.checked_sub(1).map_or(0, |k| events[s][k] + 1);
                let curve = &curves.logs()[s];
                let scale = prepared.log_risk.scale(row);
                (
                    curve.range_hazard(0, end, scale),
                    curve.range_hazard(0, first, scale),
                    curve.range_log_hazard(first, end, scale),
                )
            };
            return crate::population::survexp_cox_evaluated(
                &baselines,
                &vec![1.0; prepared.nrows],
                &strata,
                group,
                weights,
                y,
                times,
                method,
                Some(&evaluate),
            );
        }
        let risk = prepared.risks();
        let baselines: Vec<CoxExpectedBaseline> = curves
            .iter()
            .zip(&events)
            .map(|(curve, ev)| CoxExpectedBaseline {
                time: ev.iter().map(|&i| curve.time[i]).collect(),
                cumhaz: ev.iter().map(|&i| curve.cumhaz[i]).collect(),
            })
            .collect();
        survexp_cox_prepared(&baselines, &risk, &strata, group, weights, y, times, method)
    }

    fn compute_brier_prepared(
        &self,
        outcomes: BrierOutcomes<'_>,
        prepared: &PreparedBorrowedNewdata,
    ) -> SurvivalResult<BrierResult> {
        let times = outcomes.times;
        if times.is_empty() {
            return brier_of_rows(outcomes, prepared.nrows, |_, _| {});
        }
        let curves = self.baseline_curves()?;
        let logs = prepared
            .log_risk
            .needs_logs(curves.stable)
            .then(|| curves.logs());
        let risk = if logs.is_some() {
            Vec::new()
        } else {
            prepared.risks()
        };
        brier_of_rows(outcomes, prepared.nrows, |t, row| {
            fill_survival_row::<true>(curves, logs, prepared, &risk, times[t], row, false);
        })
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl CoxPrediction {
    #[doc = " Independent writable float64 snapshots; absent errors remain None."]
    fn to_arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use numpy::IntoPyArray;
        use pyo3::types::PyDict;
        let (fit, se) = py.detach(|| -> SurvivalResult<_> {
            if let Some(se) = &self.se_fit {
                validate_length(self.fit.len(), se.len(), "prediction errors")?;
            }
            Ok((self.fit.clone(), self.se_fit.clone()))
        })?;
        let result = PyDict::new(py);
        result.set_item("fit", fit.into_pyarray(py))?;
        result.set_item("se_fit", se.map(|se| se.into_pyarray(py)))?;
        Ok(result)
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl CoxTermsPrediction {
    #[doc = " Independent writable float64 matrices, including empty dimensions."]
    fn to_arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let result = crate::internal::numpy_utils::prediction_matrix_arrays(
            py,
            &self.fit,
            self.se_fit.as_deref(),
            self.n_columns,
        )?;
        result.set_item("constant", self.constant)?;
        Ok(result)
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl CoxSurvfitCurve {
    #[doc = " `surv`, `cumhaz` and `std_err` as independent float64 time-by-curve matrices."]
    fn to_arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use crate::internal::matrix::matrix_from_rows_with_columns;
        use numpy::IntoPyArray;
        let width = self.surv.first().map_or(0, Vec::len);
        let (surv, cumhaz, std_err) = py.detach(|| -> SurvivalResult<_> {
            Ok((
                matrix_from_rows_with_columns(&self.surv, width, "surv")?,
                matrix_from_rows_with_columns(&self.cumhaz, width, "cumhaz")?,
                self.std_err
                    .as_deref()
                    .map(|rows| matrix_from_rows_with_columns(rows, width, "std_err"))
                    .transpose()?,
            ))
        })?;
        let result = pyo3::types::PyDict::new(py);
        result.set_item("surv", surv.into_pyarray(py))?;
        result.set_item("cumhaz", cumhaz.into_pyarray(py))?;
        result.set_item("std_err", std_err.map(|values| values.into_pyarray(py)))?;
        Ok(result)
    }
}

#[cfg(feature = "python")]
pub(crate) fn newdata_from_python(
    x: Option<FloatMatrix>,
    strata: Option<IntVec>,
    offset: Option<FloatVec>,
    time: Option<FloatVec>,
    entry: Option<FloatVec>,
) -> SurvivalResult<Option<CoxNewData>> {
    check_no_orphan_new_args(
        x.is_some(),
        strata.is_some(),
        offset.is_some(),
        time.is_some(),
        entry.is_some(),
    )?;
    let Some(x) = x else {
        return Ok(None);
    };
    Ok(Some(CoxNewData {
        x: x.into_inner(),
        strata: strata.map(IntVec::into_inner),
        offset: offset.map(FloatVec::into_inner),
        time: time.map(FloatVec::into_inner),
        entry: entry.map(FloatVec::into_inner),
    }))
}

#[cfg(feature = "python")]
#[pymethods]
impl CoxPHFit {
    #[doc = " Pickle and copy support (see `internal::pickle`)."]
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<crate::internal::pickle::Reduced<'py>> {
        crate::internal::pickle::reduce(py, self)
    }

    #[getter]
    fn var(&self) -> Vec<Vec<f64>> {
        matrix_rows(&self.var)
    }

    #[getter]
    fn naive_var(&self) -> Option<Vec<Vec<f64>>> {
        self.naive_var.as_ref().map(matrix_rows)
    }

    #[getter]
    fn x(&self) -> Vec<Vec<f64>> {
        matrix_rows(&self.x)
    }

    #[getter(nvar)]
    fn nvar_getter(&self) -> usize {
        self.nvar()
    }

    #[pyo3(name = "hazard_ratios")]
    fn hazard_ratios_py(&self) -> Vec<f64> {
        self.hazard_ratios()
    }

    #[doc = " `basehaz(fit, centered)`."]
    #[pyo3(name = "basehaz", signature = (centered = true))]
    fn basehaz_py(&self, centered: bool) -> PyResult<Basehaz> {
        Ok(self.basehaz(centered)?)
    }

    #[doc = " `predict(fit, newdata, type, se.fit, reference)` for the vector-valued"]
    #[doc = " types `lp`, `risk`, `expected` and `survival`."]
    #[pyo3(signature = (r#type = "lp", newdata = None, new_strata = None, new_offset = None, new_time = None, new_entry = None, se_fit = false, reference = "strata", *, collapse = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        r#type: &str,
        newdata: Option<borrowed::FloatMatrix<'py>>,
        new_strata: Option<IntVec>,
        new_offset: Option<FloatVec>,
        new_time: Option<FloatVec>,
        new_entry: Option<FloatVec>,
        se_fit: bool,
        reference: &str,
        collapse: Option<IntVec>,
    ) -> PyResult<CoxPrediction> {
        check_no_orphan_new_args(
            newdata.is_some(),
            new_strata.is_some(),
            new_offset.is_some(),
            new_time.is_some(),
            new_entry.is_some(),
        )?;
        let reference = PredictReference::parse(reference)?;

        if !se_fit
            && let Some(ref borrowed_x) = newdata
            && matches!(r#type, "expected" | "survival")
        {
            self.check_prediction_dimensions()?;
            let prepared = self.prepare_borrowed_newdata(
                borrowed_x.view(),
                true,
                new_strata.as_deref(),
                new_offset.as_deref(),
                new_time.as_deref(),
                new_entry.as_deref(),
                Some("newdata must carry the strata for expected predictions"),
            )?;
            let time = new_time.as_deref().ok_or_else(|| {
                SurvivalError::invalid_input(
                    "newdata must contain the follow-up time for type = 'expected'",
                )
            })?;
            if self.entry.is_some() && new_entry.is_none() {
                return Err(SurvivalError::invalid_input(
                    "New data has a different survival type than the model",
                )
                .into());
            }
            drop(newdata);
            let as_survival = r#type == "survival";
            return Ok(py.detach(|| {
                let prediction = self.compute_expected_prepared(
                    &prepared,
                    time,
                    new_entry.as_deref(),
                    as_survival,
                )?;
                match collapse.as_deref() {
                    Some(group) => prediction.collapse(group),
                    None => Ok(prediction),
                }
            })?);
        }

        if !se_fit
            && let Some(ref borrowed_x) = newdata
            && matches!(r#type, "lp" | "risk")
            && !(self.strata.is_some() && reference == PredictReference::Strata)
        {
            self.check_prediction_dimensions()?;
            let x = borrowed_x.view();
            let (m, ncols) = x.dim();
            let zero_means;
            let means: &[f64] = if reference == PredictReference::Zero {
                zero_means = vec![0.0; ncols];
                &zero_means
            } else {
                &self.means
            };
            let (mut fit, unsafe_cov, _) = self.validate_and_dot_borrowed(
                x,
                means,
                true,
                new_strata.as_deref(),
                new_offset.as_deref(),
                new_time.as_deref(),
                new_entry.as_deref(),
            )?;
            let training_offset =
                reference == PredictReference::Zero && self.means.iter().any(|&v| v != 0.0);
            let offset_mean = if training_offset {
                stable_mean(&self.offset)
            } else {
                0.0
            };
            let unsafe_offset = match new_offset.as_deref() {
                Some(vals) => vals.iter().any(|&o| (o - offset_mean).abs() > 200.0),
                None => offset_mean.abs() > 200.0,
            };
            if !unsafe_cov && !unsafe_offset {
                drop(newdata);
                let as_risk = r#type == "risk";
                return Ok(py.detach(|| {
                    match new_offset.as_deref() {
                        Some(vals) => {
                            for (dst, &o) in fit.iter_mut().zip(vals) {
                                *dst += o - offset_mean;
                            }
                        }
                        None if offset_mean != 0.0 => {
                            for dst in &mut fit {
                                *dst -= offset_mean;
                            }
                        }
                        None => {}
                    }
                    if as_risk {
                        if m >= PARALLEL_CELL_THRESHOLD {
                            fit.par_iter_mut().for_each(|v| *v = v.exp());
                        } else {
                            fit.iter_mut().for_each(|v| *v = v.exp());
                        }
                    }
                    let prediction = CoxPrediction { fit, se_fit: None };
                    match collapse.as_deref() {
                        Some(group) => prediction.collapse(group),
                        None => Ok(prediction),
                    }
                })?);
            }
        }

        let newdata = newdata_from_python(
            newdata.map(borrowed::FloatMatrix::into_owned),
            new_strata,
            new_offset,
            new_time,
            new_entry,
        )?;
        let newdata = newdata.as_ref();
        Ok(py.detach(|| {
            let prediction = match r#type {
                "lp" => self.predict_lp(newdata, se_fit, reference),
                "risk" => self.predict_risk(newdata, se_fit, reference),
                "expected" => self.predict_expected(newdata, se_fit),
                "survival" => self.predict_survival(newdata, se_fit),
                other => {
                    return Err(SurvivalError::invalid_input(format!(
                        "type must be 'lp', 'risk', 'expected' or 'survival', got '{other}'; use predict_terms for 'terms'"
                    )));
                }
            }?;
            match collapse.as_deref() {
                Some(group) => prediction.collapse(group),
                None => Ok(prediction),
            }
        })?)
    }

    #[doc = " `predict(fit, type = \"terms\")`; `assign` lists the columns of each"]
    #[doc = " term (default: one term per column)."]
    #[pyo3(name = "predict_terms", signature = (newdata = None, new_strata = None, new_offset = None, se_fit = false, reference = "sample", assign = None, *, collapse = None))]
    fn predict_terms_py(
        &self,
        py: Python<'_>,
        newdata: Option<FloatMatrix>,
        new_strata: Option<IntVec>,
        new_offset: Option<FloatVec>,
        se_fit: bool,
        reference: &str,
        assign: Option<Vec<Vec<usize>>>,
        collapse: Option<IntVec>,
    ) -> PyResult<CoxTermsPrediction> {
        let newdata = newdata_from_python(newdata, new_strata, new_offset, None, None)?;
        let reference = PredictReference::parse(reference)?;
        let assign = assign.unwrap_or_else(|| default_assign(self.nvar()));
        Ok(py.detach(|| match collapse.as_deref() {
            Some(group) => {
                self.predict_terms_grouped(newdata.as_ref(), se_fit, reference, &assign, group)
            }
            None => self.predict_terms(newdata.as_ref(), se_fit, reference, &assign),
        })?)
    }

    #[doc = " `survfit(fit, newdata, stype, ctype, se.fit, censor, start.time)`."]
    #[pyo3(name = "survfit", signature = (newdata = None, new_strata = None, new_offset = None, stype = 2, ctype = None, se_fit = true, censor = true, start_time = None))]
    fn survfit_py(
        &self,
        py: Python<'_>,
        newdata: Option<FloatMatrix>,
        new_strata: Option<IntVec>,
        new_offset: Option<FloatVec>,
        stype: u8,
        ctype: Option<u8>,
        se_fit: bool,
        censor: bool,
        start_time: Option<f64>,
    ) -> PyResult<Vec<CoxSurvfitCurve>> {
        let newdata = newdata_from_python(newdata, new_strata, new_offset, None, None)?;
        let options = SurvfitOptions {
            stype,
            ctype,
            se_fit,
            censor,
            start_time,
        };
        Ok(py.detach(|| self.survfit(newdata.as_ref(), options))?)
    }

    #[doc = " Survival at requested times: a NumPy matrix of shape (n_times, n_rows)."]
    #[doc = " Omit newdata to predict for the original training rows."]
    #[pyo3(name = "predict_survival_at", signature = (times, newdata = None, new_strata = None, new_offset = None))]
    fn predict_survival_at_py<'py>(
        &self,
        py: Python<'py>,
        times: FloatVec,
        newdata: Option<borrowed::FloatMatrix<'py>>,
        new_strata: Option<IntVec>,
        new_offset: Option<FloatVec>,
    ) -> PyResult<FloatMatrix> {
        check_no_orphan_new_args(
            newdata.is_some(),
            new_strata.is_some(),
            new_offset.is_some(),
            false,
            false,
        )?;
        if let Some(borrowed_x) = newdata {
            self.check_prediction_dimensions()?;
            validate_finite(&times, "times")?;
            let prepared = self.prepare_borrowed_newdata(
                borrowed_x.view(),
                false,
                new_strata.as_deref(),
                new_offset.as_deref(),
                None,
                None,
                Some("newdata must carry the strata for survival predictions"),
            )?;
            drop(borrowed_x);
            return Ok(FloatMatrix::new(py.detach(|| {
                self.compute_survival_at_prepared(&times, &prepared)
            })?));
        }
        Ok(FloatMatrix::new(
            py.detach(|| self.predict_survival_at(&times, None))?,
        ))
    }

    #[doc = " `brier(time, status, times, ...)` with `phat` this fit's event"]
    #[doc = " probabilities, `1 - predict_survival_at(times, newdata)`. Each row of"]
    #[doc = " probabilities is scored as it is evaluated and never stored, so the"]
    #[doc = " result's `phat` is empty. Omit newdata to score the training rows."]
    #[pyo3(name = "brier", signature = (time, status, times, weights=None, ties=true, efron=false, timefix=true, start=None, newdata=None, new_strata=None, new_offset=None))]
    fn brier_py<'py>(
        &self,
        py: Python<'py>,
        time: FloatVec,
        status: IntVec,
        times: FloatVec,
        weights: Option<FloatVec>,
        ties: bool,
        efron: bool,
        timefix: bool,
        start: Option<FloatVec>,
        newdata: Option<borrowed::FloatMatrix<'py>>,
        new_strata: Option<IntVec>,
        new_offset: Option<FloatVec>,
    ) -> PyResult<BrierResult> {
        check_no_orphan_new_args(
            newdata.is_some(),
            new_strata.is_some(),
            new_offset.is_some(),
            false,
            false,
        )?;
        let outcomes = BrierOutcomes {
            start: start.as_deref(),
            time: &time,
            status: &status,
            weights: weights.as_deref(),
            times: &times,
            ties,
            efron,
            timefix,
        };
        if let Some(borrowed_x) = newdata {
            self.check_prediction_dimensions()?;
            validate_finite(&times, "times")?;
            let prepared = self.prepare_borrowed_newdata(
                borrowed_x.view(),
                false,
                new_strata.as_deref(),
                new_offset.as_deref(),
                None,
                None,
                Some("newdata must carry the strata for survival predictions"),
            )?;
            drop(borrowed_x);
            return Ok(py.detach(|| self.compute_brier_prepared(outcomes, &prepared))?);
        }
        Ok(py.detach(|| self.brier_scores(outcomes, None))?)
    }

    #[pyo3(name = "expected_survival", signature = (newdata, group, weights, new_strata=None, new_offset=None, y=None, times=None, method="ederer"))]
    fn expected_survival_py<'py>(
        &self,
        py: Python<'py>,
        newdata: borrowed::FloatMatrix<'py>,
        group: IntVec,
        weights: FloatVec,
        new_strata: Option<IntVec>,
        new_offset: Option<FloatVec>,
        y: Option<FloatVec>,
        times: Option<FloatVec>,
        method: &str,
    ) -> PyResult<crate::population::SurvExpResult> {
        let group = group
            .iter()
            .map(|&v| {
                usize::try_from(v)
                    .map_err(|_| SurvivalError::invalid_input("group codes must be nonnegative"))
            })
            .collect::<SurvivalResult<Vec<_>>>()?;
        self.check_prediction_dimensions()?;
        let prepared = self.prepare_borrowed_newdata(
            newdata.view(),
            false,
            new_strata.as_deref(),
            new_offset.as_deref(),
            None,
            None,
            Some("newdata must carry the strata for expected survival"),
        )?;
        drop(newdata);
        Ok(py.detach(|| {
            self.compute_expected_survival_prepared(
                &prepared,
                &group,
                &weights,
                y.as_deref(),
                times.as_deref(),
                method,
            )
        })?)
    }

    #[doc = " `residuals(fit, type = \"martingale\", weighted, collapse)`."]
    #[pyo3(name = "martingale_residuals", signature = (weighted = false, collapse = None))]
    fn martingale_residuals_py<'py>(
        &self,
        py: Python<'py>,
        weighted: bool,
        collapse: Option<IntVec>,
    ) -> PyResult<Bound<'py, pyo3::types::PyList>> {
        if !weighted && collapse.is_none() {
            return pyo3::types::PyList::new(py, &self.residuals);
        }
        let values = self.martingale_residuals(weighted, collapse.as_deref())?;
        pyo3::types::PyList::new(py, values)
    }

    #[doc = " `residuals(fit, type = \"deviance\", weighted, collapse)`."]
    #[pyo3(name = "deviance_residuals", signature = (weighted = false, collapse = None))]
    fn deviance_residuals_py(
        &self,
        weighted: bool,
        collapse: Option<IntVec>,
    ) -> PyResult<Vec<f64>> {
        Ok(self.deviance_residuals(weighted, collapse.as_deref())?)
    }

    #[doc = " `residuals(fit, type = \"score\", weighted, collapse)`."]
    #[pyo3(name = "score_residuals", signature = (weighted = false, collapse = None))]
    fn score_residuals_py(
        &self,
        py: Python<'_>,
        weighted: bool,
        collapse: Option<IntVec>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let residuals = py.detach(|| self.score_residuals(weighted, collapse.as_deref()))?;
        Ok(matrix_rows(&residuals))
    }

    #[doc = " `residuals(fit, type = \"dfbeta\", weighted, collapse)`."]
    #[pyo3(name = "dfbeta", signature = (weighted = true, collapse = None))]
    fn dfbeta_py(
        &self,
        py: Python<'_>,
        weighted: bool,
        collapse: Option<IntVec>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let dfbeta = py.detach(|| self.dfbeta(weighted, collapse.as_deref()))?;
        Ok(matrix_rows(&dfbeta))
    }

    #[doc = " `residuals(fit, type = \"dfbetas\", weighted, collapse)`."]
    #[pyo3(name = "dfbetas", signature = (weighted = true, collapse = None))]
    fn dfbetas_py(
        &self,
        py: Python<'_>,
        weighted: bool,
        collapse: Option<IntVec>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let dfbetas = py.detach(|| self.dfbetas(weighted, collapse.as_deref()))?;
        Ok(matrix_rows(&dfbetas))
    }

    #[doc = " `residuals(fit, type = \"schoenfeld\", weighted)`."]
    #[pyo3(name = "schoenfeld_residuals", signature = (weighted = false))]
    fn schoenfeld_residuals_py(
        &self,
        py: Python<'_>,
        weighted: bool,
    ) -> PyResult<SchoenfeldResiduals> {
        Ok(py.detach(|| self.schoenfeld_residuals(weighted))?)
    }

    #[doc = " `residuals(fit, type = \"scaledsch\", weighted)`."]
    #[pyo3(name = "scaled_schoenfeld_residuals", signature = (weighted = false))]
    fn scaled_schoenfeld_residuals_py(
        &self,
        py: Python<'_>,
        weighted: bool,
    ) -> PyResult<SchoenfeldResiduals> {
        Ok(py.detach(|| self.scaled_schoenfeld_residuals(weighted))?)
    }

    #[doc = " `residuals(fit, type = \"partial\", weighted, collapse)`; `assign`"]
    #[doc = " lists the columns of each term (default: one term per column)."]
    #[pyo3(name = "partial_residuals", signature = (assign = None, weighted = false, collapse = None))]
    fn partial_residuals_py(
        &self,
        py: Python<'_>,
        assign: Option<Vec<Vec<usize>>>,
        weighted: bool,
        collapse: Option<IntVec>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let assign = assign.unwrap_or_else(|| default_assign(self.nvar()));
        let residuals =
            py.detach(|| self.partial_residuals(&assign, weighted, collapse.as_deref()))?;
        Ok(matrix_rows(&residuals))
    }

    #[doc = " `survfit(fit, newdata, id)` for time-dependent new data."]
    #[pyo3(name = "survfit_individual", signature = (newdata, new_entry, new_time, id, new_strata = None, new_offset = None, stype = 2, ctype = None, se_fit = true, censor = true, start_time = None))]
    fn survfit_individual_py(
        &self,
        py: Python<'_>,
        newdata: FloatMatrix,
        new_entry: FloatVec,
        new_time: FloatVec,
        id: IntVec,
        new_strata: Option<IntVec>,
        new_offset: Option<FloatVec>,
        stype: u8,
        ctype: Option<u8>,
        se_fit: bool,
        censor: bool,
        start_time: Option<f64>,
    ) -> PyResult<Vec<CoxSurvfitCurve>> {
        let newdata = newdata_from_python(
            Some(newdata),
            new_strata,
            new_offset,
            Some(new_time),
            Some(new_entry),
        )?
        .expect("newdata was supplied");
        let options = SurvfitOptions {
            stype,
            ctype,
            se_fit,
            censor,
            start_time,
        };
        Ok(py.detach(|| self.survfit_individual(&newdata, &id, options))?)
    }
}

#[doc = " `coxph()` on explicit data: fits `Surv(time, status) ~ x` (or"]
#[doc = " `Surv(entry, time, status) ~ x` when `entry` is given)."]
#[doc = ""]
#[doc = " `nocenter` lists the values of a column that exempt it from centring"]
#[doc = " (R's default `c(-1, 0, 1)` when omitted; an empty list centres every"]
#[doc = " column, R's `nocenter = NULL`). A cluster or non-integer case weights"]
#[doc = " select robust variance by default. Set `robust=False` for model-based variance."]
#[pyfunction]
#[pyo3(signature = (time, status, x, entry=None, strata=None, weights=None, offset=None, method="efron", init=None, iter_max=None, eps=None, toler_chol=None, nocenter=None, cluster=None, robust=None))]
pub fn coxph_fit(
    py: Python<'_>,
    time: FloatVec,
    status: IntVec,
    x: FloatMatrix,
    entry: Option<FloatVec>,
    strata: Option<IntVec>,
    weights: Option<FloatVec>,
    offset: Option<FloatVec>,
    method: &str,
    init: Option<Vec<f64>>,
    iter_max: Option<usize>,
    eps: Option<f64>,
    toler_chol: Option<f64>,
    nocenter: Option<Vec<f64>>,
    cluster: Option<IntVec>,
    robust: Option<bool>,
) -> PyResult<CoxPHFit> {
    if x.nrow() != time.len() {
        return Err(SurvivalError::invalid_input(format!(
            "x has {} rows but time has {}",
            x.nrow(),
            time.len()
        ))
        .into());
    }
    let data = CoxphData {
        time: time.into_inner(),
        entry: entry.map(FloatVec::into_inner),
        status: status.into_inner(),
        x: x.into_inner(),
        weights: weights.map(FloatVec::into_inner),
        strata: strata.map(IntVec::into_inner),
        offset: offset.map(FloatVec::into_inner),
    };
    let defaults = CoxphOptions::default();
    let options = CoxphOptions {
        method: TieMethod::parse(Some(method))?,
        init,
        iter_max: iter_max.unwrap_or(defaults.iter_max),
        eps: eps.unwrap_or(defaults.eps),
        toler_chol: toler_chol.unwrap_or(defaults.toler_chol),
        nocenter: nocenter.or(defaults.nocenter),
        cluster: cluster.map(IntVec::into_inner),
        robust,
    };
    Ok(py.detach(move || CoxPHFit::fit(data, options))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{ShapeBuilder, s};

    #[test]
    fn direct_validate_and_dot_and_borrowed_newdata_reject_infinities_with_tiny_coefficients() {
        let assert_non_finite = |err: SurvivalError| {
            assert!(
                err.to_string()
                    .contains("newdata contains non-finite value"),
                "{err}"
            );
        };
        let fit = CoxPHFit::fit(
            CoxphData {
                time: vec![1.0, 2.0, 3.0, 4.0, 5.0],
                entry: None,
                status: vec![1; 5],
                x: Array2::from_shape_vec((5, 1), vec![1.0, 2.0, 3.0, 4.0, 5.0]).unwrap(),
                weights: None,
                strata: None,
                offset: None,
            },
            CoxphOptions {
                init: Some(vec![1e-305]),
                iter_max: 0,
                ..CoxphOptions::default()
            },
        )
        .unwrap();

        for &inf in &[f64::INFINITY, f64::NEG_INFINITY] {
            for &allow_missing in &[false, true] {
                let c_arr = Array2::from_shape_vec((2, 1), vec![1.0, inf]).unwrap();
                let f_arr = Array2::from_shape_vec((2, 1).f(), vec![1.0, inf]).unwrap();
                for view in [c_arr.view(), f_arr.view()] {
                    for coef in [&[1e-305][..], &[0.0][..]] {
                        assert_non_finite(
                            direct_validate_and_dot(view, &[3.0], coef, allow_missing).unwrap_err(),
                        );
                    }
                    assert_non_finite(
                        fit.prepare_borrowed_newdata(
                            view,
                            allow_missing,
                            None,
                            None,
                            None,
                            None,
                            None,
                        )
                        .err()
                        .expect("inf newdata must be rejected"),
                    );
                }

                let mut f_wide =
                    Array2::from_shape_vec((4, 4).f(), (0..16).map(|v| v as f64).collect())
                        .unwrap();
                f_wide[(2, 2)] = inf;
                for view in [f_wide.slice(s![.., ..;2]), f_wide.slice(s![..;2, ..;2])] {
                    assert_non_finite(
                        direct_validate_and_dot(view, &[1.0, 2.0], &[1e-305, 0.0], allow_missing)
                            .unwrap_err(),
                    );
                }
            }
        }

        let nan_arr = Array2::from_shape_vec((2, 1), vec![1.0, f64::NAN]).unwrap();
        assert_non_finite(
            direct_validate_and_dot(nan_arr.view(), &[0.0], &[1e-305], false).unwrap_err(),
        );
        let (lp, unsafe_cov) =
            direct_validate_and_dot(nan_arr.view(), &[0.0], &[1e-305], true).unwrap();
        assert!(!unsafe_cov && lp[0] == 1e-305 && lp[1].is_nan());

        let finite = Array2::from_shape_vec((2, 1), vec![4.0, 5.0]).unwrap();
        assert_eq!(
            direct_validate_and_dot(finite.view(), &[3.0], &[1e-305], false).unwrap(),
            (vec![1e-305, 2e-305], false)
        );
    }
}
