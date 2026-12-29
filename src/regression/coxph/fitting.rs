use super::scaling::add_predictor_parts;
use super::scaling::{
    RiskPredictors, predictor_origin_scales, predictor_origins, predictor_ranks, predictor_scales,
    stable_mean,
};
use super::{CoxPHFit, CoxphData, CoxphOptions, SortedRows};
use crate::concordance::{ConcordanceCounts, ConcordanceFit, ConcordanceOptions, concordancefit};
use crate::core::SurvResponse;
use crate::core::strata_order::{DenseGroups, weighted_rowsum};
use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::typed_inputs::{CountingProcessData, SurvivalData};
use crate::internal::validation::validate_finite;
use crate::regression::cox_optimizer::{CoxFitBuilder, CoxFitResults, TieMethod};
use crate::regression::coxph_diagnostics::{
    ScoreOrder, martingale_residuals_at, martingale_residuals_at_scales, score_residuals_at,
    score_residuals_at_scales, score_residuals_in_order,
};
use crate::regression::coxph_wtest::{wald_statistic, wald_tests};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;
use std::cell::OnceCell;
use std::sync::OnceLock;

pub(super) fn crossprod(rows: &Array2<f64>) -> Array2<f64> {
    rows.t().dot(rows)
}

pub(crate) fn centre_offset(offset: Option<&[f64]>, n: usize) -> (Vec<f64>, f64) {
    match offset {
        Some(offset) if offset.iter().any(|&value| value != 0.0) => {
            let mean = stable_mean(offset);
            (offset.iter().map(|value| value - mean).collect(), mean)
        }
        _ => (vec![0.0; n], 0.0),
    }
}

/// Per-stratum centering is used only for unsafe offset scales. Its absolute
/// origins are retained separately so small covariate effects survive restoration.
pub(crate) fn centre_offset_by_stratum(
    offset: Option<&[f64]>,
    n: usize,
    strata: Option<&[i32]>,
) -> (Vec<f64>, f64, Option<Vec<f64>>) {
    let Some(offset) = offset.filter(|values| values.iter().any(|v| v.abs() > 200.0)) else {
        let (values, center) = centre_offset(offset, n);
        return (values, center, None);
    };
    let overall = stable_mean(offset);
    let groups = strata.map_or_else(
        || vec![(0, (0..n).collect())],
        crate::core::strata_order::stratum_groups,
    );
    let mut centered = vec![0.0; n];
    let mut centers = Vec::with_capacity(groups.len());
    for (_, rows) in groups {
        let values: Vec<f64> = rows.iter().map(|&i| offset[i]).collect();
        let proposed = stable_mean(&values);
        let center = if values.iter().any(|value| !(*value - proposed).is_finite()) {
            0.0
        } else {
            proposed
        };
        for i in rows {
            centered[i] = offset[i] - center;
        }
        centers.push(center);
    }
    (centered, overall, Some(centers))
}

pub(crate) fn nocenter_columns(x: &Array2<f64>, values: Option<&[f64]>) -> Vec<bool> {
    let n = x.nrows();
    let p = x.ncols();
    let Some(values) = values else {
        return vec![false; p];
    };
    if n == 0 || p == 0 {
        return vec![true; p];
    }
    let Some(flat) = x.as_slice() else {
        return (0..p)
            .map(|col| x.column(col).iter().all(|value| values.contains(value)))
            .collect();
    };
    let is_default_unit =
        values.len() == 3 && values[0] == -1.0 && values[1] == 0.0 && values[2] == 1.0;
    let contains = |v: f64| {
        if is_default_unit {
            v == -1.0 || v == 0.0 || v == 1.0
        } else {
            values.contains(&v)
        }
    };
    let mut ok = vec![true; p];
    let probe = n.min(64);
    for row in flat[..probe * p].chunks_exact(p) {
        for (flag, &v) in ok.iter_mut().zip(row) {
            if *flag && !contains(v) {
                *flag = false;
            }
        }
    }
    let active: Vec<usize> = ok
        .iter()
        .enumerate()
        .filter_map(|(j, &flag)| flag.then_some(j))
        .collect();
    if active.is_empty() || probe == n {
        return ok;
    }
    let rest = &flat[probe * p..];
    let check_chunk = |chunk: &[f64]| {
        let mut local = vec![true; active.len()];
        let mut rem = active.len();
        for row in chunk.chunks_exact(p) {
            for (k, &col) in active.iter().enumerate() {
                if local[k] && !contains(row[col]) {
                    local[k] = false;
                    rem -= 1;
                }
            }
            if rem == 0 {
                break;
            }
        }
        local
    };
    let merged = if (n - probe) >= 16_384 {
        rest.par_chunks(4096 * p).map(check_chunk).reduce(
            || vec![true; active.len()],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x &= y;
                }
                a
            },
        )
    } else {
        check_chunk(rest)
    };
    for (&col, flag) in active.iter().zip(merged) {
        ok[col] = flag;
    }
    ok
}

pub(crate) fn add_offset_mean(linear_predictors: &mut [f64], offset_mean: f64) {
    if offset_mean != 0.0 {
        for value in linear_predictors {
            *value += offset_mean;
        }
    }
}

pub(crate) struct FittedCox {
    pub method: TieMethod,
    pub coefficients: Vec<f64>,
    pub var: Array2<f64>,
    pub loglik: [f64; 2],
    pub iter: usize,
    pub flag: i32,
    pub means: Vec<f64>,
    pub nocenter: Vec<bool>,
    pub first: Vec<f64>,
    pub linear_predictors: Vec<f64>,
    pub offset_mean: f64,
    pub retained: Option<RiskPredictors>,
    pub residuals: Option<Vec<f64>>,
    pub wald_test: f64,
}

pub(crate) fn fit_cox_engine(
    data: &CoxphData,
    options: &CoxphOptions,
    offset: Option<&[f64]>,
    iterate_empty: bool,
) -> SurvivalResult<(CoxFitResults, Vec<bool>)> {
    let nvar = data.x.ncols();
    data.check_fit_input()?;
    if let Some(init) = &options.init {
        if init.len() != nvar {
            return Err(SurvivalError::invalid_input(
                "Wrong length for inital values",
            ));
        }
        validate_finite(init, "init")?;
    }
    let nocenter = nocenter_columns(&data.x, options.nocenter.as_deref());
    let doscale = nocenter.iter().map(|&skip| !skip).collect();

    let mut engine =
        CoxFitBuilder::new(data.time.as_slice(), data.status.as_slice(), data.x.view())
            .method(options.method)
            .max_iter(options.iter_max)
            .iterate_empty(iterate_empty)
            .eps(options.eps)
            .toler(options.toler_chol)
            .doscale(doscale)
            .initial_beta(options.init.clone().unwrap_or_else(|| vec![0.0; nvar]));
    if let Some(entry) = &data.entry {
        engine = engine.entry_times(entry.as_slice());
    }
    if let Some(strata) = &data.strata {
        engine = engine.strata(strata.as_slice());
    }
    if let Some(offset) = offset {
        engine = engine.offset(offset);
    }
    if let Some(weights) = &data.weights {
        engine = engine.weights(weights.as_slice());
    }
    let mut engine = engine.build()?;
    engine.fit()?;
    Ok((engine.results(), nocenter))
}

#[inline(always)]
fn fill_lp_fixed<const P: usize, const HAS_OFF: bool>(
    lc: &mut [f64],
    oc: &[f64],
    xc: &[f64],
    coefficients: &[f64],
    center: f64,
) {
    let mut b = [0.0; P];
    b.copy_from_slice(&coefficients[..P]);
    if HAS_OFF {
        for ((dst, &o), xr) in lc.iter_mut().zip(oc).zip(xc.chunks_exact(P)) {
            let mut sum = 0.0;
            for j in 0..P {
                sum += xr[j] * b[j];
            }
            *dst = sum + o - center;
        }
    } else {
        for (dst, xr) in lc.iter_mut().zip(xc.chunks_exact(P)) {
            let mut sum = 0.0;
            for j in 0..P {
                sum += xr[j] * b[j];
            }
            *dst = sum - center;
        }
    }
}

fn compute_linear_predictors(
    x: &Array2<f64>,
    coefficients: &[f64],
    centred_offset: Option<&[f64]>,
    center: f64,
) -> Vec<f64> {
    let n = x.nrows();
    let nvar = x.ncols();
    if nvar == 0 {
        return match centred_offset {
            Some(off) => off.iter().map(|&o| o - center).collect(),
            None => vec![-center; n],
        };
    }
    let fill_chunk = |lc: &mut [f64], oc: Option<&[f64]>, xc: &[f64]| match (nvar, oc) {
        (1, None) => fill_lp_fixed::<1, false>(lc, &[], xc, coefficients, center),
        (2, None) => fill_lp_fixed::<2, false>(lc, &[], xc, coefficients, center),
        (3, None) => fill_lp_fixed::<3, false>(lc, &[], xc, coefficients, center),
        (4, None) => fill_lp_fixed::<4, false>(lc, &[], xc, coefficients, center),
        (1, Some(off)) => fill_lp_fixed::<1, true>(lc, off, xc, coefficients, center),
        (2, Some(off)) => fill_lp_fixed::<2, true>(lc, off, xc, coefficients, center),
        (3, Some(off)) => fill_lp_fixed::<3, true>(lc, off, xc, coefficients, center),
        (4, Some(off)) => fill_lp_fixed::<4, true>(lc, off, xc, coefficients, center),
        (_, None) => {
            for (dst, xr) in lc.iter_mut().zip(xc.chunks_exact(nvar)) {
                *dst = xr.iter().zip(coefficients).map(|(x, b)| x * b).sum::<f64>() - center;
            }
        }
        (_, Some(off)) => {
            for ((dst, &o), xr) in lc.iter_mut().zip(off).zip(xc.chunks_exact(nvar)) {
                *dst = xr.iter().zip(coefficients).map(|(x, b)| x * b).sum::<f64>() + o - center;
            }
        }
    };
    let x_layout = x.as_standard_layout();
    let x_flat = x_layout.as_slice().expect("standard layout");
    let mut lp = vec![0.0; n];
    if n >= 8_192 && n.saturating_mul(nvar) >= 65_536 {
        const CHUNK: usize = 4096;
        match centred_offset {
            Some(off) => {
                lp.par_chunks_mut(CHUNK)
                    .zip(off.par_chunks(CHUNK))
                    .zip(x_flat.par_chunks(CHUNK * nvar))
                    .for_each(|((lc, oc), xc)| fill_chunk(lc, Some(oc), xc));
            }
            None => {
                lp.par_chunks_mut(CHUNK)
                    .zip(x_flat.par_chunks(CHUNK * nvar))
                    .for_each(|(lc, xc)| fill_chunk(lc, None, xc));
            }
        }
    } else {
        fill_chunk(&mut lp, centred_offset, x_flat);
    }
    lp
}

/// Fused cancellation-free two-pass martingale + score residuals for a single
/// right-censored stratum. Pass 1 sweeps backward to compute risk-set sums and
/// per-death-time hazard/mean terms; Pass 2 sweeps forward to accumulate
/// cumulative hazard and weighted-mean hazard with no backward subtraction.
///
/// This handles case-cohort offsets (e.g., `-100` for cases vs `0` for
/// subcohort rows) in ordinary `f64` with full IEEE-754 precision even when
/// cases fail after the last subcohort member, returning `None` for extreme
/// spans or weights so the caller falls back to `LogRiskSweep`.
pub(crate) fn fused_right_censored_mart_and_score(
    order: &[usize],
    time: &[f64],
    status: &[i32],
    x: ArrayView2<'_, f64>,
    means: &[f64],
    lp: &[f64],
    weights: &[f64],
    efron: bool,
) -> Option<(Vec<f64>, Array2<f64>)> {
    let n = order.len();
    let p = x.ncols();
    if n == 0 {
        return Some((Vec::new(), Array2::zeros((0, p))));
    }
    let (mut min_lp, mut max_lp) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_case_lp, mut max_case_lp) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_sub_lp, mut max_sub_lp) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_w, mut max_w) = (f64::INFINITY, 0.0_f64);
    for i in 0..n {
        let v = lp[i];
        let w = weights[i];
        if !v.is_finite() || !w.is_finite() || !(1e-50..=1e50).contains(&w) {
            return None;
        }
        min_lp = min_lp.min(v);
        max_lp = max_lp.max(v);
        min_w = min_w.min(w);
        max_w = max_w.max(w);
        if status[i] != 0 {
            min_case_lp = min_case_lp.min(v);
            max_case_lp = max_case_lp.max(v);
        } else {
            min_sub_lp = min_sub_lp.min(v);
            max_sub_lp = max_sub_lp.max(v);
        }
    }
    if max_w > min_w * 1e6 || (max_lp - min_lp) > 380.0 {
        return None;
    }
    if min_case_lp.is_finite() && (max_case_lp - min_case_lp) > 20.0 {
        return None;
    }
    if min_sub_lp.is_finite() && (max_sub_lp - min_sub_lp) > 20.0 {
        return None;
    }
    if min_case_lp.is_finite() && min_sub_lp.is_finite() && (max_case_lp - min_sub_lp) > 20.0 {
        return None;
    }

    let shift = -0.5 * (min_lp + max_lp);
    let mut risk: Vec<f64> = lp.iter().map(|&v| v + shift).collect();
    crate::internal::simd::exp_slice(&mut risk);

    let x_std = x.as_standard_layout();
    let x_flat = x_std.as_slice().expect("standard layout");

    // Pass 1 (backward): running risk-set sums (purely additive) and per-death-time
    // hazard & mean vectors.
    let mut denom = 0.0_f64;
    let mut a = vec![0.0_f64; p];
    let mut a2 = vec![0.0_f64; p];
    let mut death_groups: Vec<(usize, usize, f64, f64)> = Vec::new();
    let mut death_vecs: Vec<f64> = Vec::new();

    let mut end = n;
    while end > 0 {
        let t = time[order[end - 1]];
        let mut start = end - 1;
        while start > 0 && time[order[start - 1]] == t {
            start -= 1;
        }
        let mut ndead = 0usize;
        let mut death_wt = 0.0_f64;
        let mut e_denom = 0.0_f64;
        let mut tied_init = false;
        for &row in order[start..end].iter().rev() {
            let w = weights[row];
            let wr = w * risk[row];
            denom += wr;
            let xr = &x_flat[row * p..(row + 1) * p];
            for j in 0..p {
                a[j] += wr * (xr[j] - means[j]);
            }
            if status[row] != 0 {
                ndead += 1;
                death_wt += w;
                if efron {
                    if !tied_init {
                        a2.fill(0.0);
                        tied_init = true;
                    }
                    e_denom += wr;
                    for j in 0..p {
                        a2[j] += wr * (xr[j] - means[j]);
                    }
                }
            }
        }
        if ndead > 0 {
            let base_idx = death_vecs.len();
            death_vecs.resize(base_idx + 3 * p, 0.0);
            let (mean_avg, rest) = death_vecs[base_idx..].split_at_mut(p);
            let (xh_surv, xh_dead) = rest.split_at_mut(p);
            let (h_surv, h_dead) = if !efron || ndead == 1 {
                let inv_d = 1.0 / denom;
                let h = death_wt * inv_d;
                for j in 0..p {
                    let xb = a[j] * inv_d;
                    let xbh = xb * h;
                    mean_avg[j] = xb;
                    xh_surv[j] = xbh;
                    xh_dead[j] = xbh;
                }
                (h, h)
            } else {
                let d_f = ndead as f64;
                let wt = death_wt / d_f;
                let mut h_surv = 0.0;
                let mut h_dead = 0.0;
                let mut s_h_s = 0.0;
                let mut s_h_d = 0.0;
                let mut s_h_d2 = 0.0;
                for k in 0..ndead {
                    let frac = k as f64 / d_f;
                    let share = 1.0 - frac;
                    let dk = denom - frac * e_denom;
                    if !(dk > 0.0 && dk.is_finite()) {
                        return None;
                    }
                    let inv_dk = 1.0 / dk;
                    let step_h = wt * inv_dk;
                    let step_h2 = step_h * inv_dk;
                    h_surv += step_h;
                    h_dead += step_h * share;
                    s_h_s += step_h2;
                    s_h_d += step_h2 * share;
                    s_h_d2 += step_h2 * share * share;
                }
                let inv_dwt = 1.0 / death_wt;
                let c_avg_s = h_surv * inv_dwt;
                let c_avg_d = h_dead * inv_dwt;
                for j in 0..p {
                    let surv_a = a[j] - a2[j];
                    let dead_a = a2[j];
                    mean_avg[j] = c_avg_s * surv_a + c_avg_d * dead_a;
                    xh_surv[j] = s_h_s * surv_a + s_h_d * dead_a;
                    xh_dead[j] = s_h_d * surv_a + s_h_d2 * dead_a;
                }
                (h_surv, h_dead)
            };
            death_groups.push((start, end, h_surv, h_dead));
        }
        end = start;
    }

    // Pass 2 (forward): accumulate cumulative hazard & weighted mean hazard
    // strictly forward in time (zero backward subtraction).
    let mut mart = vec![0.0_f64; n];
    let mut score = Array2::<f64>::zeros((n, p));
    let score_flat = score.as_slice_mut().expect("contiguous");
    let mut cum_h = 0.0_f64;
    let mut cum_xh = vec![0.0_f64; p];
    let mut xh_d = vec![0.0_f64; p];
    let mut pos = 0usize;

    let write_censored =
        |row: usize, cum_h: f64, cum_xh: &[f64], mart: &mut [f64], score_flat: &mut [f64]| {
            let r = risk[row];
            mart[row] = -r * cum_h;
            let xr = &x_flat[row * p..(row + 1) * p];
            let sr = &mut score_flat[row * p..(row + 1) * p];
            for j in 0..p {
                sr[j] = -r * ((xr[j] - means[j]) * cum_h - cum_xh[j]);
            }
        };

    for (g_idx, &(d_start, d_end, h_surv, h_dead)) in death_groups.iter().enumerate().rev() {
        for &row in &order[pos..d_start] {
            write_censored(row, cum_h, &cum_xh, &mut mart, score_flat);
        }
        let base_idx = g_idx * 3 * p;
        let mean_avg = &death_vecs[base_idx..base_idx + p];
        let xh_surv = &death_vecs[base_idx + p..base_idx + 2 * p];
        let xh_dead = &death_vecs[base_idx + 2 * p..base_idx + 3 * p];
        let h_d = cum_h + h_dead;
        cum_h += h_surv;
        for j in 0..p {
            xh_d[j] = cum_xh[j] + xh_dead[j];
            cum_xh[j] += xh_surv[j];
        }
        for &row in &order[d_start..d_end] {
            if status[row] == 0 {
                write_censored(row, cum_h, &cum_xh, &mut mart, score_flat);
            } else {
                let r = risk[row];
                let xr = &x_flat[row * p..(row + 1) * p];
                let sr = &mut score_flat[row * p..(row + 1) * p];
                mart[row] = 1.0 - r * h_d;
                for j in 0..p {
                    let xc = xr[j] - means[j];
                    sr[j] = (xc - mean_avg[j]) - r * (xc * h_d - xh_d[j]);
                }
            }
        }
        pos = d_end;
    }
    for &row in &order[pos..n] {
        write_censored(row, cum_h, &cum_xh, &mut mart, score_flat);
    }

    if !mart.iter().all(|v| v.is_finite()) || !score_flat.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some((mart, score))
}

impl CoxPHFit {
    #[allow(clippy::type_complexity)]
    fn build_fit_shell(
        data: CoxphData,
        options: &CoxphOptions,
        nevent: usize,
        cluster: Option<Vec<i32>>,
    ) -> SurvivalResult<(Self, Option<RiskPredictors>, Option<Vec<f64>>, f64)> {
        let n = data.n();
        let nvar = data.x.ncols();
        let has_nonzero_offset = data
            .offset
            .as_deref()
            .is_some_and(|off| off.iter().any(|&v| v != 0.0));
        let (centred_offset, offset_mean, offset_centers) = if has_nonzero_offset {
            let (v, m, c) =
                centre_offset_by_stratum(data.offset.as_deref(), n, data.strata.as_deref());
            (Some(v), m, c)
        } else {
            (None, 0.0, None)
        };
        let (results, nocenter) = fit_cox_engine(&data, options, centred_offset.as_deref(), false)?;
        let offset = data.offset.unwrap_or_else(|| vec![0.0; n]);
        let weights = data.weights.unwrap_or_else(|| vec![1.0; n]);
        let mut coefficients = results.coefficients;
        let center: f64 = coefficients
            .iter()
            .zip(&results.means)
            .map(|(b, m)| b * m)
            .sum();
        let mut linear_predictors =
            compute_linear_predictors(&data.x, &coefficients, centred_offset.as_deref(), center);
        let sorted = SortedRows::new(results.order, data.strata.as_deref());
        let retained = predictor_origins(
            data.x.view(),
            &coefficients,
            &sorted,
            offset_centers.is_some(),
        )
        .map(|origins| {
            let scales = predictor_scales(
                data.x.view(),
                &coefficients,
                &results.means,
                &offset,
                &sorted,
                &origins,
            );
            let public_origins = predictor_origin_scales(&origins, &results.means, &coefficients);
            let public = scales
                .iter()
                .enumerate()
                .map(|(i, &value)| {
                    add_predictor_parts(value, public_origins[sorted.stratum_index[i]]).log_value()
                })
                .collect();
            let retained = RiskPredictors::new(origins, scales, public_origins, public);
            linear_predictors = retained.values.clone();
            retained
        });
        let rank = results.info.map_or(results.flag, |info| info[0]);
        let exact = options.method == TieMethod::Exact;
        if (exact || options.iter_max > 0) && i64::from(rank) < nvar as i64 {
            for (j, coefficient) in coefficients.iter_mut().enumerate() {
                if results.var[(j, j)] == 0.0 {
                    *coefficient = f64::NAN;
                }
            }
        }
        let ranks = retained
            .as_ref()
            .map(|saved| predictor_ranks(&saved.scales, &sorted));
        let placeholder_concordance = ConcordanceFit {
            concordance: Vec::new(),
            n,
            count: Vec::new(),
            count_strata: None,
            var: None,
            cvar: None,
            dfbeta: None,
            influence: None,
            ranks: None,
        };
        let fit = Self {
            coefficients,
            var: results.var,
            naive_var: None,
            loglik: results.loglik,
            score: results.sctest,
            rscore: None,
            wald_test: 0.0,
            iter: results.iter,
            flag: results.flag,
            info: results.info,
            linear_predictors,
            residuals: Vec::new(),
            means: results.means,
            first: results.score,
            n,
            nevent,
            method: options.method,
            time: data.time,
            entry: data.entry,
            status: data.status,
            x: data.x,
            weights,
            strata: data.strata,
            offset,
            nocenter,
            cluster,
            concordance: placeholder_concordance,
            sorted,
            risk_predictors: None,
            curves: OnceLock::new(),
        };
        Ok((fit, retained, ranks, offset_mean))
    }

    fn finalize_fit(
        &mut self,
        options: &CoxphOptions,
        retained: Option<RiskPredictors>,
        offset_mean: f64,
    ) -> SurvivalResult<()> {
        let shift: Vec<f64> = self
            .coefficients_or_zero()
            .iter()
            .enumerate()
            .map(|(i, b)| b - options.init.as_ref().map_or(0.0, |init| init[i]))
            .collect();
        self.wald_test = wald_statistic(&self.var, &shift, options.toler_chol)?;
        if let Some(saved) = retained {
            self.restore_retained_predictors(saved);
        } else {
            add_offset_mean(&mut self.linear_predictors, offset_mean);
        }
        Ok(())
    }

    fn init_score_residuals(
        &self,
        init: Option<&[f64]>,
        score_order: Option<&OnceCell<ScoreOrder>>,
    ) -> SurvivalResult<Array2<f64>> {
        if let Some(init) = init
            && let Some(origins) = predictor_origins(self.x.view(), init, &self.sorted, false)
        {
            let scales = predictor_scales(
                self.x.view(),
                init,
                &self.means,
                &vec![0.0; self.n],
                &self.sorted,
                &origins,
            );
            return score_residuals_at_scales(self, &scales);
        }
        let lp0: Vec<f64> = match init {
            Some(init) => (0..self.n)
                .map(|i| self.x.row(i).iter().zip(init).map(|(x, b)| x * b).sum())
                .collect(),
            None => vec![0.0; self.n],
        };
        match score_order {
            Some(order) => score_residuals_in_order(self, &lp0, order),
            None => score_residuals_at(self, &lp0),
        }
    }

    fn apply_robust_variance(
        &mut self,
        scores_beta: Array2<f64>,
        scores_init: Array2<f64>,
        toler_chol: f64,
    ) -> SurvivalResult<()> {
        let nvar = self.x.ncols();
        let groups = match &self.cluster {
            Some(cluster) => DenseGroups::new(cluster),
            None => DenseGroups::identity(self.n),
        };
        let dfbeta = weighted_rowsum(
            scores_beta.dot(&self.var).view(),
            Some(&self.weights),
            &groups,
        );
        self.naive_var = Some(std::mem::replace(&mut self.var, crossprod(&dfbeta)));
        let scores = weighted_rowsum(scores_init.view(), Some(&self.weights), &groups);
        let u: Vec<f64> = (0..nvar).map(|j| scores.column(j).sum()).collect();
        let u_matrix = Array2::from_shape_vec((nvar, 1), u)
            .map_err(|err| SurvivalError::computation(err.to_string()))?;
        self.rscore = Some(wald_tests(&crossprod(&scores), &u_matrix, toler_chol)?.test[0]);
        Ok(())
    }

    /// Fits a non-robust Cox model and simultaneously computes unweighted score
    /// residuals plus a caller-provided post-processing closure `post` on the
    /// score residuals — all overlapped with `concordancefit` via `rayon::join`.
    /// Used by case-cohort estimators (`cch.rs`).
    pub(crate) fn fit_with_scores_and<T: Send>(
        data: CoxphData,
        options: CoxphOptions,
        post: impl FnOnce(&Self, Array2<f64>) -> T + Send,
    ) -> SurvivalResult<(Self, T)> {
        debug_assert_eq!(options.robust, Some(false));
        let n = data.n();
        let nevent = data.status.iter().filter(|&&s| s == 1).count();
        if nevent == 0 {
            let fit = Self::fit(data, options)?;
            let scores = fit.score_residuals(false, None)?;
            let extra = post(&fit, scores);
            return Ok((fit, extra));
        }
        let (mut fit, retained, ranks, offset_mean) =
            Self::build_fit_shell(data, &options, nevent, None)?;

        let compute_concordance = || {
            fit_concordance(
                &fit.time,
                fit.entry.as_deref(),
                &fit.status,
                ranks.as_deref().unwrap_or(&fit.linear_predictors),
                &fit.weights,
                fit.strata.as_deref(),
                None,
            )
        };
        let compute_mart_scores_post = || -> SurvivalResult<(Vec<f64>, T)> {
            let (mart, scores) = if retained.is_none()
                && fit.entry.is_none()
                && fit.sorted.bounds.len() == 1
                && fit.method != TieMethod::Exact
                && let Some(fused) = fused_right_censored_mart_and_score(
                    &fit.sorted.order,
                    &fit.time,
                    &fit.status,
                    fit.x.view(),
                    &fit.means,
                    &fit.linear_predictors,
                    &fit.weights,
                    fit.method.is_efron(),
                ) {
                fused
            } else {
                let mart = match &retained {
                    Some(saved) => martingale_residuals_at_scales(&fit, &saved.scales)?,
                    None => martingale_residuals_at(&fit, &fit.linear_predictors)?,
                };
                let scores = match &retained {
                    Some(saved) => score_residuals_at_scales(&fit, &saved.scales)?,
                    None => score_residuals_at(&fit, &fit.linear_predictors)?,
                };
                (mart, scores)
            };
            let extra = post(&fit, scores);
            Ok((mart, extra))
        };

        let (concordance, mart_extra) = if n >= 1_000 {
            rayon::join(compute_concordance, compute_mart_scores_post)
        } else {
            (compute_concordance(), compute_mart_scores_post())
        };
        fit.concordance = concordance?;
        let (residuals, extra) = mart_extra?;
        fit.residuals = residuals;
        fit.finalize_fit(&options, retained, offset_mean)?;
        Ok((fit, extra))
    }

    #[cfg(test)]
    pub(crate) fn fused_mart_and_score(&self) -> Option<(Vec<f64>, Array2<f64>)> {
        fused_right_censored_mart_and_score(
            &self.sorted.order,
            &self.time,
            &self.status,
            self.x.view(),
            &self.means,
            &self.linear_predictors,
            &self.weights,
            self.method.is_efron(),
        )
    }

    pub fn fit(data: CoxphData, options: CoxphOptions) -> SurvivalResult<Self> {
        data.validate()?;
        let n = data.n();
        let nevent = data.status.iter().filter(|&&s| s == 1).count();
        if nevent == 0 {
            let (centred_offset, _) = centre_offset(data.offset.as_deref(), n);
            return Ok(Self::without_events(data, centred_offset, &options));
        }
        let robust = options.robust.unwrap_or_else(|| {
            options.cluster.is_some()
                || data
                    .weights
                    .as_ref()
                    .is_some_and(|weights| weights.iter().any(|weight| weight.fract() != 0.0))
        });
        let cluster = options.cluster.clone();
        let (mut fit, retained, ranks, offset_mean) =
            Self::build_fit_shell(data, &options, nevent, cluster)?;

        let do_robust = robust && fit.coefficients.iter().any(|b| !b.is_nan());
        if do_robust && fit.method == TieMethod::Exact {
            return Err(SurvivalError::invalid_input(
                "dfbeta residuals are not available for the exact method",
            ));
        }

        let compute_concordance = || {
            fit_concordance(
                &fit.time,
                fit.entry.as_deref(),
                &fit.status,
                ranks.as_deref().unwrap_or(&fit.linear_predictors),
                &fit.weights,
                fit.strata.as_deref(),
                fit.cluster.as_deref(),
            )
        };
        let compute_martingale = || match &retained {
            Some(saved) => martingale_residuals_at_scales(&fit, &saved.scales),
            None => martingale_residuals_at(&fit, &fit.linear_predictors),
        };

        if do_robust && n >= 8192 {
            let ((concordance, residuals), (scores_beta, scores_init)) = rayon::join(
                || rayon::join(compute_concordance, compute_martingale),
                || {
                    rayon::join(
                        || match &retained {
                            Some(saved) => score_residuals_at_scales(&fit, &saved.scales),
                            None => score_residuals_at(&fit, &fit.linear_predictors),
                        },
                        || fit.init_score_residuals(options.init.as_deref(), None),
                    )
                },
            );
            fit.concordance = concordance?;
            fit.residuals = residuals?;
            fit.apply_robust_variance(scores_beta?, scores_init?, options.toler_chol)?;
        } else {
            let (concordance, residuals) = if n >= 8_192 {
                rayon::join(compute_concordance, compute_martingale)
            } else {
                (compute_concordance(), compute_martingale())
            };
            fit.concordance = concordance?;
            fit.residuals = residuals?;
            if !robust {
                fit.cluster = None;
            }
            if do_robust {
                let score_order = OnceCell::new();
                let scores_beta = match &retained {
                    Some(saved) => score_residuals_at_scales(&fit, &saved.scales)?,
                    None => score_residuals_in_order(&fit, &fit.linear_predictors, &score_order)?,
                };
                let scores_init =
                    fit.init_score_residuals(options.init.as_deref(), Some(&score_order))?;
                fit.apply_robust_variance(scores_beta, scores_init, options.toler_chol)?;
            }
        }

        fit.finalize_fit(&options, retained, offset_mean)?;
        Ok(fit)
    }

    fn without_events(data: CoxphData, centred_offset: Vec<f64>, options: &CoxphOptions) -> Self {
        let n = data.n();
        let nvar = data.x.ncols();
        let means = (0..nvar)
            .map(|col| data.x.column(col).sum() / n as f64)
            .collect();
        let concordance = ConcordanceFit {
            concordance: vec![f64::NAN],
            n,
            count: vec![ConcordanceCounts {
                concordant: 0.0,
                discordant: 0.0,
                tied_x: 0.0,
                tied_y: 0.0,
                tied_xy: 0.0,
            }],
            count_strata: None,
            var: None,
            cvar: None,
            dfbeta: None,
            influence: None,
            ranks: None,
        };
        Self {
            coefficients: vec![f64::NAN; nvar],
            var: Array2::zeros((nvar, nvar)),
            naive_var: None,
            loglik: [0.0; 2],
            score: 0.0,
            rscore: None,
            wald_test: 0.0,
            iter: 0,
            flag: 0,
            info: None,
            linear_predictors: centred_offset,
            residuals: vec![0.0; n],
            means,
            first: vec![0.0; nvar],
            n,
            nevent: 0,
            method: options.method,
            nocenter: nocenter_columns(&data.x, options.nocenter.as_deref()),
            sorted: SortedRows::by_time(&data.time, data.strata.as_deref()),
            time: data.time,
            entry: data.entry,
            status: data.status,
            x: data.x,
            weights: data.weights.unwrap_or_else(|| vec![1.0; n]),
            strata: data.strata,
            offset: data.offset.unwrap_or_else(|| vec![0.0; n]),
            cluster: None,
            concordance,
            risk_predictors: None,
            curves: OnceLock::new(),
        }
    }

    pub(crate) fn from_fitted(
        data: CoxphData,
        fitted: FittedCox,
        cluster: Option<&[i32]>,
    ) -> SurvivalResult<Self> {
        let n = data.n();
        let weights = data.weights.unwrap_or_else(|| vec![1.0; n]);
        let sorted = SortedRows::by_time(&data.time, data.strata.as_deref());
        let ranks = fitted
            .retained
            .as_ref()
            .map(|saved| predictor_ranks(&saved.scales, &sorted));
        let concordance = fit_concordance(
            &data.time,
            data.entry.as_deref(),
            &data.status,
            ranks.as_deref().unwrap_or(&fitted.linear_predictors),
            &weights,
            data.strata.as_deref(),
            cluster,
        )?;
        let mut fit = Self {
            coefficients: fitted.coefficients,
            var: fitted.var,
            naive_var: None,
            loglik: fitted.loglik,
            score: f64::NAN,
            rscore: None,
            wald_test: fitted.wald_test,
            iter: fitted.iter,
            flag: fitted.flag,
            info: None,
            linear_predictors: fitted.linear_predictors,
            residuals: Vec::new(),
            means: fitted.means,
            first: fitted.first,
            n,
            nevent: data.status.iter().filter(|&&s| s == 1).count(),
            method: fitted.method,
            sorted,
            time: data.time,
            entry: data.entry,
            status: data.status,
            x: data.x,
            weights,
            strata: data.strata,
            offset: data.offset.unwrap_or_else(|| vec![0.0; n]),
            nocenter: fitted.nocenter,
            cluster: None,
            concordance,
            risk_predictors: None,
            curves: OnceLock::new(),
        };
        fit.residuals = if let Some(saved) = &fitted.retained {
            martingale_residuals_at_scales(&fit, &saved.scales)?
        } else {
            match fitted.residuals {
                Some(residuals) => residuals,
                None => martingale_residuals_at(&fit, &fit.linear_predictors)?,
            }
        };
        if let Some(saved) = fitted.retained {
            fit.restore_retained_predictors(saved);
        } else {
            add_offset_mean(&mut fit.linear_predictors, fitted.offset_mean);
        }
        Ok(fit)
    }
}

fn fit_concordance(
    time: &[f64],
    entry: Option<&[f64]>,
    status: &[i32],
    linear_predictors: &[f64],
    weights: &[f64],
    strata: Option<&[i32]>,
    cluster: Option<&[i32]>,
) -> SurvivalResult<ConcordanceFit> {
    let x = ArrayView2::from_shape((linear_predictors.len(), 1), linear_predictors)
        .map_err(|err| SurvivalError::computation(err.to_string()))?;
    let options = ConcordanceOptions {
        reverse: true,
        timefix: false,
        ..ConcordanceOptions::default()
    };
    linear_predictor_concordance(time, entry, status, x, weights, strata, cluster, &options)
}

pub(crate) fn linear_predictor_concordance(
    time: &[f64],
    entry: Option<&[f64]>,
    status: &[i32],
    x: ArrayView2<'_, f64>,
    weights: &[f64],
    strata: Option<&[i32]>,
    cluster: Option<&[i32]>,
    options: &ConcordanceOptions,
) -> SurvivalResult<ConcordanceFit> {
    match entry {
        Some(entry) => {
            let data = CountingProcessData {
                start: entry.to_vec(),
                stop: time.to_vec(),
                event: status.to_vec(),
            };
            concordancefit(
                SurvResponse::Counting(&data),
                x,
                Some(weights),
                strata,
                cluster,
                options,
            )
        }
        None => {
            let data = SurvivalData {
                time: time.to_vec(),
                status: status.to_vec(),
            };
            concordancefit(
                SurvResponse::Right(&data),
                x,
                Some(weights),
                strata,
                cluster,
                options,
            )
        }
    }
}
