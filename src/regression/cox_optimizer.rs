use crate::constants::{COX_CONVERGENCE_TOLERANCE, COX_MAX_ITER, COX_RANK_TOLERANCE};
use crate::core::risk_sweep::{RecenteredRiskSet, RiskSetSums, sort_rows_by_u64_key};
use crate::core::time_order::{stratum_time_order, total_order_key};
use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::matrix::{chinv2, cholesky2, chsolve2};
use ndarray::{Array1, Array2, ArrayView2, CowArray, Ix1, Ix2};
use pyo3::prelude::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::efron_steps::{EfronStepSums, scaled_first};
use super::exact_ties::{
    ExactRiskAccumulator, ExactRiskTree, ExactTiedSweep, LinearRiskAccumulator, exact_tied_moments,
    linear_sweep_shift, sweep_levels,
};

mod gram;
mod workspace;
use workspace::EvaluationWorkspace;
mod log_risk;
mod precision;
mod predictors;
mod scaling;
pub(crate) use predictors::{
    add_predictor_parts, bounds_need_anchor, covariate_anchor_needed, predictor_bound_needs_anchor,
    relative_covariate_scale,
};

#[doc = " Tie handling of the partial likelihood (R's `coxph(ties = )`), shared by"]
#[doc = " the fitters and by every residual kernel of the package.  The C kernels"]
#[doc = " receive it as `method = as.integer(method == \"efron\")`, so for them"]
#[doc = " `Exact` behaves like `Breslow` (R's `coxmart2.c` for the exact fitters);"]
#[doc = " the routines R refuses for an exact fit (score, Schoenfeld and detail"]
#[doc = " output) reject it explicitly."]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[pyclass(module = "survival._survival", eq, eq_int, from_py_object)]
pub enum TieMethod {
    Breslow,
    Efron,
    Exact,
}

crate::internal::pickle::picklable!(TieMethod);

impl TieMethod {
    pub fn parse(name: Option<&str>) -> SurvivalResult<Self> {
        match name.map(str::to_ascii_lowercase).as_deref() {
            None | Some("efron") => Ok(Self::Efron),
            Some("breslow") => Ok(Self::Breslow),
            Some("exact") => Ok(Self::Exact),
            Some(other) => Err(SurvivalError::invalid_input(format!(
                "ties must be 'efron', 'breslow' or 'exact', got '{other}'"
            ))),
        }
    }

    pub fn r_name(self) -> &'static str {
        match self {
            Self::Breslow => "breslow",
            Self::Efron => "efron",
            Self::Exact => "exact",
        }
    }

    pub(crate) fn is_efron(self) -> bool {
        self == Self::Efron
    }

    pub(crate) fn reject_exact(self, what: &str) -> SurvivalResult<()> {
        if self == Self::Exact {
            return Err(SurvivalError::invalid_input(format!(
                "{what} residuals are not available for the exact method"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CoxFitResults {
    pub coefficients: Vec<f64>,
    pub means: Vec<f64>,
    pub score: Vec<f64>,
    pub var: Array2<f64>,
    pub loglik: [f64; 2],
    pub sctest: f64,
    pub flag: i32,
    pub iter: usize,
    pub info: Option<[i32; 4]>,
    pub order: Vec<usize>,
}

pub(crate) struct CoxFitBuilder<'a> {
    time: CowArray<'a, f64, Ix1>,
    status: CowArray<'a, i32, Ix1>,
    covar: CowArray<'a, f64, Ix2>,
    entry_times: Option<CowArray<'a, f64, Ix1>>,
    strata: Option<CowArray<'a, i32, Ix1>>,
    offset: Option<CowArray<'a, f64, Ix1>>,
    weights: Option<CowArray<'a, f64, Ix1>>,
    method: TieMethod,
    max_iter: usize,
    iterate_empty: bool,
    eps: f64,
    toler: f64,
    doscale: Option<Vec<bool>>,
    initial_beta: Option<Vec<f64>>,
}

impl<'a> CoxFitBuilder<'a> {
    pub(crate) fn new(
        time: impl Into<CowArray<'a, f64, Ix1>>,
        status: impl Into<CowArray<'a, i32, Ix1>>,
        covar: impl Into<CowArray<'a, f64, Ix2>>,
    ) -> Self {
        Self {
            time: time.into(),
            status: status.into(),
            covar: covar.into(),
            entry_times: None,
            strata: None,
            offset: None,
            weights: None,
            method: TieMethod::Breslow,
            max_iter: COX_MAX_ITER,
            iterate_empty: false,
            eps: COX_CONVERGENCE_TOLERANCE,
            toler: COX_RANK_TOLERANCE,
            doscale: None,
            initial_beta: None,
        }
    }

    pub(crate) fn entry_times(mut self, entry_times: impl Into<CowArray<'a, f64, Ix1>>) -> Self {
        self.entry_times = Some(entry_times.into());
        self
    }

    pub(crate) fn strata(mut self, strata: impl Into<CowArray<'a, i32, Ix1>>) -> Self {
        self.strata = Some(strata.into());
        self
    }

    pub(crate) fn offset(mut self, offset: impl Into<CowArray<'a, f64, Ix1>>) -> Self {
        self.offset = Some(offset.into());
        self
    }

    pub(crate) fn weights(mut self, weights: impl Into<CowArray<'a, f64, Ix1>>) -> Self {
        self.weights = Some(weights.into());
        self
    }

    pub(crate) fn method(mut self, method: TieMethod) -> Self {
        self.method = method;
        self
    }

    pub(crate) fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    pub(crate) fn iterate_empty(mut self, value: bool) -> Self {
        self.iterate_empty = value;
        self
    }

    pub(crate) fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    pub(crate) fn toler(mut self, toler: f64) -> Self {
        self.toler = toler;
        self
    }

    pub(crate) fn doscale(mut self, doscale: Vec<bool>) -> Self {
        self.doscale = Some(doscale);
        self
    }

    pub(crate) fn initial_beta(mut self, initial_beta: Vec<f64>) -> Self {
        self.initial_beta = Some(initial_beta);
        self
    }

    pub(crate) fn build(self) -> SurvivalResult<CoxFit> {
        let n = self.covar.nrows();
        let nvar = self.covar.ncols();
        let check = |name: &str, len: usize| -> SurvivalResult<()> {
            if len != n {
                return Err(SurvivalError::invalid_input(format!(
                    "{name} has {len} rows but covariates has {n}"
                )));
            }
            Ok(())
        };
        check("time", self.time.len())?;
        check("status", self.status.len())?;
        if let Some(entry) = &self.entry_times {
            check("entry_times", entry.len())?;
        }
        if let Some(strata) = &self.strata {
            check("strata", strata.len())?;
        }
        if let Some(offset) = &self.offset {
            check("offset", offset.len())?;
        }
        if let Some(weights) = &self.weights {
            check("weights", weights.len())?;
            if self.method == TieMethod::Exact && weights.iter().any(|&w| w != 1.0) {
                return Err(SurvivalError::invalid_input(
                    "Case weights are not supported for the exact method",
                ));
            }
        }
        let doscale = self.doscale.unwrap_or_else(|| vec![true; nvar]);
        if doscale.len() != nvar {
            return Err(SurvivalError::invalid_input(format!(
                "doscale has {} entries but covariates has {nvar} columns",
                doscale.len()
            )));
        }
        let initial_beta = self.initial_beta.unwrap_or_else(|| vec![0.0; nvar]);
        if initial_beta.len() != nvar {
            return Err(SurvivalError::invalid_input(
                "Wrong length for inital values",
            ));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(SurvivalError::invalid_input(
                "eps must be a finite positive value",
            ));
        }
        if !(self.toler.is_finite() && self.toler > 0.0) {
            return Err(SurvivalError::invalid_input(
                "toler.chol must be a finite positive value",
            ));
        }

        let unsorted_time = self.time.as_standard_layout();
        let unsorted_time_slice = unsorted_time.as_slice().expect("standard layout");
        let strata = self.strata.as_ref().map(|codes| codes.as_standard_layout());
        let codes = strata
            .as_ref()
            .map(|codes| codes.as_slice().expect("standard layout"));
        let order = if codes.is_none() && u32::try_from(n).is_ok() {
            let mut keyed: Vec<(u64, u32)> = if n >= 65_536 {
                unsorted_time_slice
                    .par_iter()
                    .enumerate()
                    .map(|(i, &t)| (total_order_key(t), i as u32))
                    .collect()
            } else {
                unsorted_time_slice
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| (total_order_key(t), i as u32))
                    .collect()
            };
            parallel_sort_rows_by_u64_key(&mut keyed);
            if n >= 65_536 {
                keyed.into_par_iter().map(|(_, i)| i as usize).collect()
            } else {
                keyed.into_iter().map(|(_, i)| i as usize).collect()
            }
        } else {
            stratum_time_order(unsorted_time_slice, codes)
        };
        let (stratum_end, stratum_bounds) = if let Some(c) = codes {
            let mut stratum_end = vec![0i32; n];
            let mut stratum_bounds = Vec::new();
            let mut s_start = 0;
            for (position, &row) in order.iter().enumerate() {
                let last = position + 1 == n || c[row] != c[order[position + 1]];
                if last {
                    stratum_end[position] = 1;
                    stratum_bounds.push((s_start, position + 1));
                    s_start = position + 1;
                }
            }
            (stratum_end, stratum_bounds)
        } else {
            let mut stratum_end = vec![0i32; n];
            let mut stratum_bounds = Vec::new();
            if n > 0 {
                stratum_end[n - 1] = 1;
                stratum_bounds.push((0, n));
            }
            (stratum_end, stratum_bounds)
        };

        let unsorted_status = self.status.as_standard_layout();
        let unsorted_status_slice = unsorted_status.as_slice().expect("standard layout");
        let unsorted_covar = self.covar.as_standard_layout();
        let unsorted_rows = unsorted_covar.as_slice().expect("standard layout");
        let unsorted_entry_std = self.entry_times.as_ref().map(|e| e.as_standard_layout());
        let unsorted_entry_slice = unsorted_entry_std
            .as_ref()
            .map(|e| e.as_slice().expect("standard layout"));
        let (time_vec, status_vec, covar_vec, entry_vec) =
            if n >= 16_384 || (n >= 8_192 && n.saturating_mul(nvar) >= 65_536) {
                let mut time_vec = vec![0.0_f64; n];
                let mut status_vec = vec![0i32; n];
                let mut covar_vec = vec![0.0_f64; n * nvar];
                let mut entry_vec = unsorted_entry_slice.map(|_| vec![0.0_f64; n]);
                const CHUNK: usize = 2048;
                let n_chunks = n.div_ceil(CHUNK);
                let mut t_chunks: Vec<&mut [f64]> = time_vec.chunks_mut(CHUNK).collect();
                let mut s_chunks: Vec<&mut [i32]> = status_vec.chunks_mut(CHUNK).collect();
                let mut x_chunks: Vec<&mut [f64]> = if nvar > 0 {
                    covar_vec.chunks_mut(CHUNK * nvar).collect()
                } else {
                    (0..n_chunks).map(|_| &mut [][..]).collect()
                };
                let mut e_chunks: Vec<&mut [f64]> = match entry_vec.as_mut() {
                    Some(v) => v.chunks_mut(CHUNK).collect(),
                    None => (0..n_chunks).map(|_| &mut [][..]).collect(),
                };
                order
                    .par_chunks(CHUNK)
                    .zip(t_chunks.par_iter_mut())
                    .zip(s_chunks.par_iter_mut())
                    .zip(x_chunks.par_iter_mut())
                    .zip(e_chunks.par_iter_mut())
                    .for_each(|((((ord_c, t_c), s_c), x_c), e_c)| {
                        for (k, &row) in ord_c.iter().enumerate() {
                            t_c[k] = unsorted_time_slice[row];
                            s_c[k] = unsorted_status_slice[row];
                            if nvar > 0 {
                                x_c[k * nvar..(k + 1) * nvar]
                                    .copy_from_slice(&unsorted_rows[row * nvar..(row + 1) * nvar]);
                            }
                            if let Some(e_src) = unsorted_entry_slice {
                                e_c[k] = e_src[row];
                            }
                        }
                    });
                (time_vec, status_vec, covar_vec, entry_vec)
            } else {
                let mut time_vec = Vec::with_capacity(n);
                let mut status_vec = Vec::with_capacity(n);
                let mut covar_vec = Vec::with_capacity(n * nvar);
                let mut entry_vec = unsorted_entry_slice.map(|_| Vec::with_capacity(n));
                for &row in &order {
                    time_vec.push(unsorted_time_slice[row]);
                    status_vec.push(unsorted_status_slice[row]);
                    if let (Some(e_src), Some(e_dst)) = (unsorted_entry_slice, entry_vec.as_mut()) {
                        e_dst.push(e_src[row]);
                    }
                    covar_vec.extend_from_slice(&unsorted_rows[row * nvar..(row + 1) * nvar]);
                }
                (time_vec, status_vec, covar_vec, entry_vec)
            };
        let time = Array1::from_vec(time_vec);
        let status = Array1::from_vec(status_vec);
        let covar =
            Array2::from_shape_vec((n, nvar), covar_vec).expect("one sorted row per input row");

        let gather_f64 = |values: &CowArray<'_, f64, Ix1>| -> Array1<f64> {
            let std = values.as_standard_layout();
            let src = std.as_slice().expect("standard layout");
            if n >= 16_384 {
                let mut dst = vec![0.0_f64; n];
                order
                    .par_chunks(2048)
                    .zip(dst.par_chunks_mut(2048))
                    .for_each(|(oc, dc)| {
                        for (&row, out) in oc.iter().zip(dc) {
                            *out = src[row];
                        }
                    });
                Array1::from_vec(dst)
            } else {
                Array1::from_iter(order.iter().map(|&i| src[i]))
            }
        };

        let (offset, large_offset, all_zero_offset) = match self.offset.as_ref() {
            None => (Array1::zeros(n), false, true),
            Some(off) => {
                let gathered = gather_f64(off);
                let s = gathered.as_slice().expect("contiguous");
                let mut large = false;
                let mut all_zero = true;
                for &o in s {
                    if o != 0.0 {
                        all_zero = false;
                        if o.abs() > predictors::PREDICTOR_PRECISION_LIMIT {
                            large = true;
                        }
                    }
                }
                (gathered, large, all_zero)
            }
        };
        let (weights, unit_weights) = match self.weights.as_ref() {
            None => (Array1::ones(n), true),
            Some(w) => {
                let gathered = gather_f64(w);
                let unit = gathered.iter().all(|&v| v == 1.0);
                (gathered, unit)
            }
        };
        let gathered_entry = entry_vec.map(Array1::from_vec);

        let mut data = CoxData {
            time,
            status,
            covar,
            stratum_end: Array1::from_vec(stratum_end),
            stratum_bounds,
            offset,
            weights,
            efron: self.method == TieMethod::Efron,
            predictor_bounds: vec![0.0; nvar],
            large_offset,
            all_zero_offset,
            unit_weights,
        };
        let mut scale = vec![1.0; nvar];
        let mut means = vec![0.0; nvar];
        let mut beta = initial_beta;

        let fitter = match (self.method, gathered_entry) {
            (TieMethod::Exact, None) => {
                scaling::scale_center_parts(
                    &mut data,
                    scaling::ScaleKind::Coxexact,
                    None,
                    &doscale,
                    &mut means,
                    &mut scale,
                    &mut beta,
                );
                Fitter::Coxexact
            }
            (TieMethod::Exact, Some(entry)) => {
                let walk = AgWalk::new(
                    entry.as_slice().expect("contiguous"),
                    data.time.as_slice().expect("contiguous"),
                    data.status.as_slice().expect("contiguous"),
                    data.stratum_end.as_slice().expect("contiguous"),
                );
                scaling::scale_center_parts(
                    &mut data,
                    scaling::ScaleKind::Agexact,
                    None,
                    &doscale,
                    &mut means,
                    &mut scale,
                    &mut beta,
                );
                Fitter::Agexact { walk }
            }
            (_, None) => {
                scaling::scale_center_parts(
                    &mut data,
                    scaling::ScaleKind::Coxfit6,
                    None,
                    &doscale,
                    &mut means,
                    &mut scale,
                    &mut beta,
                );
                Fitter::Coxfit6 {
                    workspace: EvaluationWorkspace::new(n, nvar, false),
                }
            }
            (_, Some(entry)) => {
                let entry_slice = entry.as_slice().expect("contiguous");
                let head = AgWalk::build_by_stop(
                    entry_slice,
                    data.time.as_slice().expect("contiguous"),
                    data.status.as_slice().expect("contiguous"),
                    data.stratum_end.as_slice().expect("contiguous"),
                );
                let walk = if n >= 12_000 {
                    let (walk, ()) = rayon::join(
                        || {
                            AgWalk::finish_from_by_stop(
                                &head.by_stop,
                                &head.bounds,
                                &head.row_bounds,
                                entry_slice,
                                n,
                            )
                        },
                        || {
                            scaling::scale_center_parts(
                                &mut data,
                                scaling::ScaleKind::Agfit4,
                                Some(&head.by_stop),
                                &doscale,
                                &mut means,
                                &mut scale,
                                &mut beta,
                            );
                        },
                    );
                    walk.into_walk(head)
                } else {
                    scaling::scale_center_parts(
                        &mut data,
                        scaling::ScaleKind::Agfit4,
                        Some(&head.by_stop),
                        &doscale,
                        &mut means,
                        &mut scale,
                        &mut beta,
                    );
                    AgWalk::finish_from_by_stop(
                        &head.by_stop,
                        &head.bounds,
                        &head.row_bounds,
                        entry_slice,
                        n,
                    )
                    .into_walk(head)
                };
                Fitter::Agfit4 {
                    walk,
                    risk_set: RecenteredRiskSet::new(nvar),
                    workspace: Box::new(EvaluationWorkspace::new(n, nvar, true)),
                }
            }
        };

        Ok(CoxFit {
            data,
            fitter,
            max_iter: self.max_iter,
            iterate_empty: self.iterate_empty,
            eps: self.eps,
            toler: self.toler,
            scale,
            means,
            beta,
            u: vec![0.0; nvar],
            imat: Array2::zeros((nvar, nvar)),
            loglik: [0.0; 2],
            sctest: 0.0,
            flag: 0,
            iter: 0,
            info: None,
            order,
        })
    }
}

/// Parallel stable sort on `(key, original_index)` pairs.
/// Because `original_index` increases monotonically in input order, sorting the
/// full `(u64, u32)` tuple with `par_sort_unstable` / `sort_unstable` is exact
/// and stable with zero extra buffer allocation.
fn parallel_sort_rows_by_u64_key(items: &mut [(u64, u32)]) {
    let n = items.len();
    if n <= 1 {
        return;
    }
    if items.windows(2).all(|w| w[0].0 <= w[1].0) {
        return;
    }
    if n >= 8_192 {
        items.par_sort_unstable();
    } else {
        sort_rows_by_u64_key(items);
    }
}

fn spans_a_death_contiguous(stop: &[f64], entry: &[f64], status: &[i32]) -> Vec<bool> {
    let m = stop.len();
    let mut spans = vec![false; m];
    let mut last_death = f64::NEG_INFINITY;
    let mut end = 0;
    while end < m {
        let start = end;
        let time = stop[start];
        while end < m && stop[end] == time {
            end += 1;
        }
        if status[start..end].contains(&1) {
            last_death = time;
        }
        for i in start..end {
            spans[i] = entry[i] < last_death;
        }
    }
    spans
}

#[derive(Debug, Clone, Copy)]
struct DeathBlock {
    entry_end: usize,
    stop_end: usize,
    first_death: usize,
    ndead: usize,
}

struct AgWalkHead {
    by_stop: Vec<Joining>,
    bounds: Vec<(usize, usize)>,
    row_bounds: Vec<(usize, usize)>,
}

struct AgWalkTail {
    by_entry: Vec<(f64, usize)>,
    death_blocks: Vec<DeathBlock>,
    block_bounds: Vec<(usize, usize)>,
    growing: Vec<bool>,
    has_empty_reset: Vec<bool>,
}

impl AgWalkTail {
    fn into_walk(self, head: AgWalkHead) -> AgWalk {
        AgWalk {
            by_stop: head.by_stop,
            by_entry: self.by_entry,
            bounds: head.bounds,
            death_blocks: self.death_blocks,
            block_bounds: self.block_bounds,
            row_bounds: head.row_bounds,
            growing: self.growing,
            has_empty_reset: self.has_empty_reset,
        }
    }
}

struct AgWalk {
    by_stop: Vec<Joining>,
    by_entry: Vec<(f64, usize)>,
    bounds: Vec<(usize, usize)>,
    death_blocks: Vec<DeathBlock>,
    block_bounds: Vec<(usize, usize)>,
    row_bounds: Vec<(usize, usize)>,
    growing: Vec<bool>,
    has_empty_reset: Vec<bool>,
}

impl AgWalk {
    fn build_by_stop(
        entry: &[f64],
        time: &[f64],
        status: &[i32],
        stratum_end: &[i32],
    ) -> AgWalkHead {
        let n = time.len();
        let mut by_stop = Vec::with_capacity(n);
        let mut bounds = Vec::new();
        let mut row_bounds = Vec::new();
        let mut start = 0;
        for end in 0..n {
            if stratum_end[end] != 1 {
                continue;
            }
            let spans = spans_a_death_contiguous(
                &time[start..=end],
                &entry[start..=end],
                &status[start..=end],
            );
            let first = by_stop.len();
            let mut block_end = end + 1;
            while block_end > start {
                let mut block_start = block_end - 1;
                while block_start > start && time[block_start - 1] == time[block_end - 1] {
                    block_start -= 1;
                }
                for row in block_start..block_end {
                    if spans[row - start] {
                        by_stop.push(Joining {
                            row,
                            time: time[row],
                            death: status[row] == 1,
                        });
                    }
                }
                block_end = block_start;
            }
            bounds.push((first, by_stop.len()));
            row_bounds.push((start, end + 1));
            start = end + 1;
        }
        AgWalkHead {
            by_stop,
            bounds,
            row_bounds,
        }
    }

    fn finish_from_by_stop(
        by_stop: &[Joining],
        bounds: &[(usize, usize)],
        _row_bounds: &[(usize, usize)],
        entry: &[f64],
        n: usize,
    ) -> AgWalkTail {
        let mut by_entry = Vec::with_capacity(by_stop.len());
        let mut death_blocks = Vec::new();
        let mut block_bounds = Vec::new();
        let mut growing = Vec::with_capacity(bounds.len());
        let mut has_empty_reset = Vec::with_capacity(bounds.len());
        for &(first, last) in bounds {
            let s_stop = &by_stop[first..last];
            let leaving = by_entry.len();
            if u32::try_from(n).is_ok() {
                let mut keyed: Vec<(u64, u32)> = if s_stop.len() >= 65_536 {
                    s_stop
                        .par_iter()
                        .enumerate()
                        .map(|(pos, j)| (!total_order_key(entry[j.row]), pos as u32))
                        .collect()
                } else {
                    s_stop
                        .iter()
                        .enumerate()
                        .map(|(pos, j)| (!total_order_key(entry[j.row]), pos as u32))
                        .collect()
                };
                parallel_sort_rows_by_u64_key(&mut keyed);
                by_entry.extend(keyed.into_iter().map(|(_, pos)| {
                    let r = s_stop[pos as usize].row;
                    (entry[r], r)
                }));
            } else {
                by_entry.extend(s_stop.iter().map(|j| (entry[j.row], j.row)));
                by_entry[leaving..].sort_by(|l, r| r.0.total_cmp(&l.0));
            }
            let s_entry = &by_entry[leaving..];
            let b_first = death_blocks.len();
            let (mut joined, mut left) = (0usize, 0usize);
            let mut empty_reset = false;
            while let Some(next) = s_stop[joined..].iter().position(|j| j.death) {
                let first_death = joined + next;
                let t = s_stop[first_death].time;
                let prev_joined = joined;
                while left < s_entry.len() && s_entry[left].0 >= t {
                    left += 1;
                }
                if prev_joined > 0 && prev_joined == left {
                    empty_reset = true;
                }
                let mut ndead = 0usize;
                while joined < s_stop.len() && s_stop[joined].time >= t {
                    if s_stop[joined].death {
                        ndead += 1;
                    }
                    joined += 1;
                }
                death_blocks.push(DeathBlock {
                    entry_end: left,
                    stop_end: joined,
                    first_death,
                    ndead,
                });
            }
            block_bounds.push((b_first, death_blocks.len()));
            let first_death = s_stop.iter().rev().find(|row| row.death);
            growing.push(first_death.is_none_or(|death| s_entry[0].0 < death.time));
            has_empty_reset.push(empty_reset);
        }
        AgWalkTail {
            by_entry,
            death_blocks,
            block_bounds,
            growing,
            has_empty_reset,
        }
    }

    fn new(entry: &[f64], time: &[f64], status: &[i32], stratum_end: &[i32]) -> Self {
        let head = Self::build_by_stop(entry, time, status, stratum_end);
        let tail = Self::finish_from_by_stop(
            &head.by_stop,
            &head.bounds,
            &head.row_bounds,
            entry,
            time.len(),
        );
        tail.into_walk(head)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Joining {
    row: usize,
    time: f64,
    death: bool,
}

enum Fitter {
    Coxfit6 {
        workspace: EvaluationWorkspace,
    },
    Agfit4 {
        walk: AgWalk,
        risk_set: RecenteredRiskSet,
        workspace: Box<EvaluationWorkspace>,
    },
    Coxexact,
    Agexact {
        walk: AgWalk,
    },
}

impl Fitter {
    fn rescales(&self) -> Option<i32> {
        match self {
            Self::Agfit4 { risk_set, .. } => Some(risk_set.rescales),
            _ => None,
        }
    }
}

struct CoxData {
    time: Array1<f64>,
    status: Array1<i32>,
    covar: Array2<f64>,
    stratum_end: Array1<i32>,
    stratum_bounds: Vec<(usize, usize)>,
    offset: Array1<f64>,
    weights: Array1<f64>,
    efron: bool,
    predictor_bounds: Vec<f64>,
    large_offset: bool,
    all_zero_offset: bool,
    unit_weights: bool,
}

pub(crate) struct CoxFit {
    data: CoxData,
    fitter: Fitter,
    max_iter: usize,
    iterate_empty: bool,
    eps: f64,
    toler: f64,
    scale: Vec<f64>,
    means: Vec<f64>,
    beta: Vec<f64>,
    u: Vec<f64>,
    imat: Array2<f64>,
    loglik: [f64; 2],
    sctest: f64,
    flag: i32,
    iter: usize,
    info: Option<[i32; 4]>,
    order: Vec<usize>,
}

trait AgRiskSet {
    fn clear(&mut self);
    fn add(&mut self, person: usize, x: &[f64]) -> SurvivalResult<()>;
    fn remove(&mut self, person: usize, x: &[f64]);
    fn risk(&self, person: usize) -> f64;
    fn recenter(&self) -> f64;
    fn sums(&self) -> &RiskSetSums;
}

struct CentredAtZero<'a> {
    sums: &'a mut RiskSetSums,
    risk: &'a [f64],
    weights: &'a Array1<f64>,
}

impl AgRiskSet for CentredAtZero<'_> {
    fn clear(&mut self) {
        self.sums.clear();
    }

    fn add(&mut self, person: usize, x: &[f64]) -> SurvivalResult<()> {
        self.sums.add(self.weights[person], self.risk[person], x);
        Ok(())
    }

    fn remove(&mut self, person: usize, x: &[f64]) {
        self.sums.remove(self.weights[person], self.risk[person], x);
    }

    fn risk(&self, person: usize) -> f64 {
        self.risk[person]
    }

    fn recenter(&self) -> f64 {
        0.0
    }

    fn sums(&self) -> &RiskSetSums {
        self.sums
    }
}

struct Recentred<'a> {
    set: &'a mut RecenteredRiskSet,
    eta: &'a [f64],
    weights: &'a Array1<f64>,
}

impl AgRiskSet for Recentred<'_> {
    fn clear(&mut self) {
        self.set.clear();
    }

    fn add(&mut self, person: usize, x: &[f64]) -> SurvivalResult<()> {
        self.set.add(self.eta[person], self.weights[person], x)
    }

    fn remove(&mut self, person: usize, x: &[f64]) {
        self.set.remove(self.eta[person], self.weights[person], x);
    }

    fn risk(&self, person: usize) -> f64 {
        self.set.risk(self.eta[person], self.weights[person])
    }

    fn recenter(&self) -> f64 {
        self.set.recenter
    }

    fn sums(&self) -> &RiskSetSums {
        &self.set.sums
    }
}

fn add_scaled(u: &mut [f64], w: f64, x: &[f64]) {
    for (u, &x) in u.iter_mut().zip(x) {
        *u += w * x;
    }
}

pub(super) fn efron_step_totals(
    steps: usize,
    wtave: f64,
    total: f64,
    tied_denom: f64,
    step_sums: &mut EfronStepSums,
) -> (f64, f64, f64, f64, f64) {
    let steps_f = steps as f64;
    let batch_log =
        steps >= 4 && total > 0.0 && total.is_finite() && tied_denom >= 0.0 && tied_denom <= total;
    let e_ratio = if batch_log { tied_denom / total } else { 0.0 };
    let mut prod = 1.0_f64;
    let mut log_prod = 0.0_f64;
    let mut loglik = 0.0;
    let (mut sum_r, mut sum_sr, mut alpha, mut gamma) = (0.0, 0.0, 0.0, 0.0);
    for j in 0..steps {
        let fraction = j as f64 / steps_f;
        let share = 1.0 - fraction;
        let denom = if j == 0 {
            total
        } else {
            total - fraction * tied_denom
        };
        if batch_log {
            if j > 0 {
                prod *= 1.0 - fraction * e_ratio;
                if prod < 1e-100 {
                    log_prod += prod.ln();
                    prod = 1.0;
                }
            }
        } else {
            loglik -= wtave * denom.ln();
        }
        let r = total / denom;
        sum_r += r;
        sum_sr += share * r;
        step_sums.add(share, denom, total);
        let inv = wtave / denom;
        alpha += inv;
        gamma += share * inv;
    }
    if batch_log {
        log_prod += prod.ln();
        loglik = -wtave * (steps_f * total.ln() + log_prod);
    }
    (loglik, sum_r, sum_sr, alpha, gamma)
}

pub(super) fn subtract_efron_score(
    risk_set: &RiskSetSums,
    tied: &RiskSetSums,
    steps: usize,
    wtave: f64,
    sum_r: f64,
    sum_sr: f64,
    step_sums: &EfronStepSums,
    u: &mut [f64],
) {
    let total = risk_set.denom;
    let tied_denom = tied.denom;
    let a_finite = steps >= 4 && risk_set.a.iter().chain(&tied.a).all(|v| v.is_finite());
    if a_finite && step_sums.is_usable() && sum_r.is_finite() && sum_sr.is_finite() {
        let scale = 1.0 / total;
        for (i, score) in u.iter_mut().enumerate() {
            let (survivors, deaths) = scaled_first(risk_set.a[i], tied.a[i], scale);
            *score -= wtave * (survivors * sum_r + deaths * sum_sr);
        }
    } else {
        let steps_f = steps as f64;
        for j in 0..steps {
            let fraction = j as f64 / steps_f;
            let denom = if j == 0 {
                total
            } else {
                total - fraction * tied_denom
            };
            for (i, score) in u.iter_mut().enumerate() {
                let first = if j == 0 {
                    risk_set.a[i]
                } else {
                    risk_set.a[i] - fraction * tied.a[i]
                };
                *score -= wtave * (first / denom);
            }
        }
    }
}

/// Adds the score and information terms of the `ndead` deaths at one time,
/// whose case weights total `death_weight`, and returns their log-likelihood
/// term. Only Efron's steps after the first read the deaths' own
/// risk-weighted sums `tied`, so callers accumulate those only when `efron`
/// and `ndead > 1`: Breslow fits and untied deaths skip that work.
///
/// The log-likelihood and score visit Efron's steps one by one, as R's
/// `coxfit6` does. The information of several steps is collapsed into five
/// sums over the steps ([`crate::regression::efron_steps`]), taking
/// O(ndead + nvar^2) instead of O(ndead nvar^2) time, whenever the risk-set
/// sums and step sums are finite; otherwise each step is added in turn.
fn death_time_update(
    efron: bool,
    risk_set: &RiskSetSums,
    ndead: usize,
    death_weight: f64,
    tied: &RiskSetSums,
    u: &mut [f64],
    imat: &mut Array2<f64>,
) -> f64 {
    let nvar = u.len();
    let steps = if efron { ndead } else { 1 };
    let wtave = death_weight / steps as f64;
    if steps == 1 {
        let denom = risk_set.denom;
        let loglik = 0.0 - wtave * denom.ln();
        let imat = imat.as_slice_mut().expect("standard layout");
        let cmat = &risk_set.cmat;
        for i in 0..nvar {
            let mean = risk_set.a[i] / denom;
            u[i] -= wtave * mean;
            for k in 0..=i {
                imat[k * nvar + i] += wtave * ((cmat[i * nvar + k] - mean * risk_set.a[k]) / denom);
            }
        }
        return loglik;
    }

    let mut step_sums = EfronStepSums::default();
    let (loglik, sum_r, sum_sr, _, _) =
        efron_step_totals(steps, wtave, risk_set.denom, tied.denom, &mut step_sums);
    subtract_efron_score(risk_set, tied, steps, wtave, sum_r, sum_sr, &step_sums, u);

    let imat = imat.as_slice_mut().expect("standard layout");
    if step_sums.is_usable() && lower_sums_finite(risk_set, tied, nvar) {
        add_collapsed_information(&step_sums, risk_set, tied, wtave, imat);
    } else {
        add_step_information(risk_set, ndead, steps, wtave, tied, imat);
    }
    loglik
}

/// R's information update for each of the `steps` Efron steps in turn.
fn add_step_information(
    risk_set: &RiskSetSums,
    ndead: usize,
    steps: usize,
    wtave: f64,
    tied: &RiskSetSums,
    imat: &mut [f64],
) {
    let nvar = risk_set.a.len();
    let (cmat, cmat2) = (&risk_set.cmat, &tied.cmat);
    for j in 0..steps {
        let fraction = j as f64 / ndead as f64;
        let sum = |all: f64, deaths: f64| if j == 0 { all } else { all - fraction * deaths };
        let denom = sum(risk_set.denom, tied.denom);
        for i in 0..nvar {
            let mean = sum(risk_set.a[i], tied.a[i]) / denom;
            for k in 0..=i {
                let second = sum(cmat[i * nvar + k], cmat2[i * nvar + k]);
                let first = sum(risk_set.a[k], tied.a[k]);
                imat[k * nvar + i] += wtave * ((second - mean * first) / denom);
            }
        }
    }
}

/// The information of a tie set's Efron steps from their [`EfronStepSums`].
fn add_collapsed_information(
    step_sums: &EfronStepSums,
    risk_set: &RiskSetSums,
    tied: &RiskSetSums,
    wtave: f64,
    imat: &mut [f64],
) {
    let nvar = risk_set.a.len();
    let scale = 1.0 / risk_set.denom;
    for i in 0..nvar {
        let moments_i = scaled_first(risk_set.a[i], tied.a[i], scale);
        for k in 0..=i {
            let moments_k = scaled_first(risk_set.a[k], tied.a[k], scale);
            let (second, tied_second) = (risk_set.cmat[i * nvar + k], tied.cmat[i * nvar + k]);
            imat[k * nvar + i] +=
                wtave * step_sums.entry(moments_i, moments_k, second, tied_second, scale);
        }
    }
}

fn lower_sums_finite(risk_set: &RiskSetSums, tied: &RiskSetSums, nvar: usize) -> bool {
    let lower = |cmat: &[f64]| {
        (0..nvar).all(|i| cmat[i * nvar..=i * nvar + i].iter().all(|v| v.is_finite()))
    };
    risk_set.a.iter().chain(&tied.a).all(|v| v.is_finite())
        && lower(&risk_set.cmat)
        && lower(&tied.cmat)
}

fn apply_exact_event_moments(
    covar: &Array2<f64>,
    weights: &Array1<f64>,
    u: &mut [f64],
    imat: &mut Array2<f64>,
    death_indices: &[usize],
    linear_predictors: &[f64],
    log_denom: f64,
    mean: &[f64],
    covariance: ArrayView2<'_, f64>,
) -> f64 {
    let mut contribution = -log_denom;
    for &person in death_indices {
        contribution += weights[person] * linear_predictors[person];
        for (variable, value) in u.iter_mut().enumerate() {
            *value += weights[person] * covar[(person, variable)];
        }
    }
    for (variable, value) in u.iter_mut().enumerate() {
        *value -= mean[variable];
        for other in 0..covar.ncols() {
            imat[(variable, other)] += covariance[(variable, other)];
        }
    }
    contribution
}

fn add_exact_event_contribution(
    covar: &Array2<f64>,
    weights: &Array1<f64>,
    u: &mut [f64],
    imat: &mut Array2<f64>,
    death_indices: &[usize],
    risk_indices: &[usize],
    linear_predictors: &[f64],
    log_risk: &[f64],
    sweep: Option<&ExactTiedSweep>,
) -> f64 {
    if death_indices.len() == risk_indices.len() {
        return 0.0;
    }
    let deaths = death_indices.len();
    let moments = match sweep {
        Some(sweep) if deaths <= sweep.levels() && deaths <= risk_indices.len() / 2 => {
            sweep.moments(deaths, deaths)
        }
        _ => exact_tied_moments(risk_indices, deaths, log_risk, covar),
    };
    apply_exact_event_moments(
        covar,
        weights,
        u,
        imat,
        death_indices,
        linear_predictors,
        moments.log_denom,
        &moments.mean,
        moments.covariance.view(),
    )
}

/// Splits `time[s_start..s_end]` (sorted ascending) into tie-boundary-aligned
/// chunks so no tied time ever straddles a chunk boundary.
pub(super) fn tie_aligned_chunks(
    time: &[f64],
    s_start: usize,
    s_end: usize,
    max_chunk_rows: usize,
    min_chunk_rows: usize,
) -> Vec<(usize, usize)> {
    let m = s_end - s_start;
    if m < 2 * min_chunk_rows {
        return vec![(s_start, s_end)];
    }
    let threads = rayon::current_num_threads().max(1);
    let target = threads
        .max(m.div_ceil(max_chunk_rows))
        .min(m / min_chunk_rows)
        .clamp(1, 32);
    if target <= 1 {
        return vec![(s_start, s_end)];
    }
    let mut chunks = Vec::with_capacity(target);
    let mut prev = s_start;
    for k in 1..target {
        let raw = s_start + (m * k) / target;
        let mut cut = raw.max(prev);
        while cut < s_end && cut > s_start && time[cut - 1] == time[cut] {
            cut += 1;
        }
        if cut > prev && cut < s_end {
            chunks.push((prev, cut));
            prev = cut;
        }
    }
    if prev < s_end {
        chunks.push((prev, s_end));
    }
    chunks
}

/// Splits `slice` (representing indices `base..base + slice.len()`) into
/// disjoint mutable sub-slices matching contiguous `ranges`.
pub(super) fn split_mut_by_ranges<'a, T>(
    mut slice: &'a mut [T],
    base: usize,
    ranges: &[(usize, usize)],
) -> Vec<&'a mut [T]> {
    let mut out = Vec::with_capacity(ranges.len());
    let mut cursor = base;
    for &(start, end) in ranges {
        debug_assert_eq!(start, cursor);
        let len = end - start;
        let (head, tail) = slice.split_at_mut(len);
        out.push(head);
        slice = tail;
        cursor = end;
    }
    out
}

/// Computes `risk = exp(eta) * weight` for a slice (optionally parallelized in
/// chunks), returning `false` if any risk falls outside `1e-100..=1e100`.
pub(super) fn fill_risk_from_eta(
    eta: &[f64],
    weights: &[f64],
    zero_eta: bool,
    unit_weights: bool,
    parallel: bool,
    risk: &mut [f64],
) -> bool {
    if zero_eta {
        if unit_weights {
            risk.fill(1.0);
            return true;
        }
        risk.copy_from_slice(weights);
        return risk.iter().all(|&r| (1e-100..=1e100).contains(&r));
    }
    let fill_chunk = |rc: &mut [f64], ec: &[f64], wc: &[f64]| {
        crate::internal::simd::exp_slice_into(ec, rc);
        let mut ok = true;
        if unit_weights {
            for &r in rc.iter() {
                ok &= (1e-100..=1e100).contains(&r);
            }
        } else {
            for (r, &w) in rc.iter_mut().zip(wc) {
                let v = *r * w;
                *r = v;
                ok &= (1e-100..=1e100).contains(&v);
            }
        }
        ok
    };
    if parallel {
        const CHUNK: usize = 4096;
        risk.par_chunks_mut(CHUNK)
            .zip(eta.par_chunks(CHUNK))
            .zip(weights.par_chunks(CHUNK))
            .all(|((rc, ec), wc)| fill_chunk(rc, ec, wc))
    } else {
        fill_chunk(risk, eta, weights)
    }
}

/// Computes `eta` and `risk = exp(eta) * weight` for one row chunk using SIMD
/// `exp_slice_into`. Returns `false` if any risk falls outside `1e-100..=1e100`.
pub(super) fn compute_eta_and_risk_chunk(
    covar_chunk: &[f64],
    offset_chunk: &[f64],
    weights_chunk: &[f64],
    beta: &[f64],
    zero_eta: bool,
    unit_weights: bool,
    all_zero_offset: bool,
    nvar: usize,
    eta_chunk: &mut [f64],
    risk_chunk: &mut [f64],
) -> bool {
    if zero_eta {
        eta_chunk.fill(0.0);
    } else {
        fill_eta_chunk(
            eta_chunk,
            offset_chunk,
            covar_chunk,
            beta,
            nvar,
            all_zero_offset,
        );
    }
    fill_risk_from_eta(
        eta_chunk,
        weights_chunk,
        zero_eta,
        unit_weights,
        false,
        risk_chunk,
    )
}

#[inline(always)]
fn fill_eta_fixed<const P: usize, const ZERO_OFF: bool>(
    eta_chunk: &mut [f64],
    off_chunk: &[f64],
    x_chunk: &[f64],
    beta: &[f64],
) {
    let mut b = [0.0; P];
    b.copy_from_slice(&beta[..P]);
    if ZERO_OFF {
        for (dst, xr) in eta_chunk.iter_mut().zip(x_chunk.chunks_exact(P)) {
            let mut sum = 0.0;
            for j in 0..P {
                sum += b[j] * xr[j];
            }
            *dst = sum;
        }
    } else {
        for ((dst, &off), xr) in eta_chunk
            .iter_mut()
            .zip(off_chunk)
            .zip(x_chunk.chunks_exact(P))
        {
            let mut sum = 0.0;
            for j in 0..P {
                sum += b[j] * xr[j];
            }
            *dst = off + sum;
        }
    }
}

#[inline]
fn fill_eta_chunk(
    eta_chunk: &mut [f64],
    off_chunk: &[f64],
    x_chunk: &[f64],
    beta: &[f64],
    nvar: usize,
    all_zero_offset: bool,
) {
    match (nvar, all_zero_offset) {
        (0, true) => eta_chunk.fill(0.0),
        (0, false) => eta_chunk.copy_from_slice(off_chunk),
        (1, true) => fill_eta_fixed::<1, true>(eta_chunk, off_chunk, x_chunk, beta),
        (2, true) => fill_eta_fixed::<2, true>(eta_chunk, off_chunk, x_chunk, beta),
        (3, true) => fill_eta_fixed::<3, true>(eta_chunk, off_chunk, x_chunk, beta),
        (4, true) => fill_eta_fixed::<4, true>(eta_chunk, off_chunk, x_chunk, beta),
        (1, false) => fill_eta_fixed::<1, false>(eta_chunk, off_chunk, x_chunk, beta),
        (2, false) => fill_eta_fixed::<2, false>(eta_chunk, off_chunk, x_chunk, beta),
        (3, false) => fill_eta_fixed::<3, false>(eta_chunk, off_chunk, x_chunk, beta),
        (4, false) => fill_eta_fixed::<4, false>(eta_chunk, off_chunk, x_chunk, beta),
        (_, true) => {
            for (dst, xr) in eta_chunk.iter_mut().zip(x_chunk.chunks_exact(nvar)) {
                *dst = beta.iter().zip(xr).fold(0.0, |sum, (&b, &x)| sum + b * x);
            }
        }
        (_, false) => {
            for ((dst, &off), xr) in eta_chunk
                .iter_mut()
                .zip(off_chunk)
                .zip(x_chunk.chunks_exact(nvar))
            {
                *dst = off + beta.iter().zip(xr).fold(0.0, |sum, (&b, &x)| sum + b * x);
            }
        }
    }
}

fn reduce_fit_parts(
    parts: impl IntoIterator<Item = (f64, Vec<f64>, Array2<f64>)>,
    u: &mut [f64],
    imat: &mut Array2<f64>,
) -> f64 {
    let mut loglik = 0.0;
    for (ll, lu, limat) in parts {
        loglik += ll;
        for (dst, src) in u.iter_mut().zip(lu) {
            *dst += src;
        }
        *imat += &limat;
    }
    loglik
}

#[inline(always)]
fn add_fixed_moments<const P: usize>(
    denom: &mut f64,
    a: &mut [f64; P],
    cmat: &mut [f64; 16],
    risk: f64,
    x: &[f64],
) {
    *denom += risk;
    for i in 0..P {
        let xi = x[i];
        let rxi = risk * xi;
        a[i] += rxi;
        for k in 0..=i {
            cmat[i * P + k] += rxi * x[k];
        }
    }
}

fn accumulate_chunk_risk_set(risk_chunk: &[f64], covar_chunk: &[f64], nvar: usize) -> RiskSetSums {
    let mut sums = RiskSetSums::zeros(nvar, true);
    match nvar {
        0 => {
            sums.denom = crate::internal::simd::sum_f64(risk_chunk);
        }
        1 => accumulate_chunk_risk_set_fixed::<1>(risk_chunk, covar_chunk, &mut sums),
        2 => accumulate_chunk_risk_set_fixed::<2>(risk_chunk, covar_chunk, &mut sums),
        3 => accumulate_chunk_risk_set_fixed::<3>(risk_chunk, covar_chunk, &mut sums),
        4 => accumulate_chunk_risk_set_fixed::<4>(risk_chunk, covar_chunk, &mut sums),
        _ => {
            for (&r, xr) in risk_chunk.iter().zip(covar_chunk.chunks_exact(nvar)) {
                sums.add(0.0, r, xr);
            }
        }
    }
    sums
}

fn accumulate_chunk_risk_set_fixed<const P: usize>(
    risk_chunk: &[f64],
    covar_chunk: &[f64],
    sums: &mut RiskSetSums,
) {
    let mut denom = 0.0;
    let mut a = [0.0; P];
    let mut cmat = [0.0; 16];
    for (&r, xr) in risk_chunk.iter().zip(covar_chunk.chunks_exact(P)) {
        add_fixed_moments::<P>(&mut denom, &mut a, &mut cmat, r, xr);
    }
    sums.denom = denom;
    sums.a[..P].copy_from_slice(&a);
    sums.cmat[..P * P].copy_from_slice(&cmat[..P * P]);
}

#[inline]
fn add_risk_set_sums(dst: &mut RiskSetSums, src: &RiskSetSums) {
    dst.count += src.count;
    dst.weight += src.weight;
    dst.denom += src.denom;
    for (d, &s) in dst.a.iter_mut().zip(&src.a) {
        *d += s;
    }
    for (d, &s) in dst.cmat.iter_mut().zip(&src.cmat) {
        *d += s;
    }
}

/// Fast single-step inverse-denom variant of [`death_time_update`] used on
/// paths where NEON / parallel reassociation is already enabled.
fn death_time_update_fast(
    efron: bool,
    risk_set: &RiskSetSums,
    ndead: usize,
    death_weight: f64,
    tied: &RiskSetSums,
    u: &mut [f64],
    imat: &mut Array2<f64>,
) -> f64 {
    let nvar = u.len();
    let steps = if efron { ndead } else { 1 };
    if steps == 1 {
        let denom = risk_set.denom;
        let inv_denom = 1.0 / denom;
        let wtave = death_weight;
        if (1e-100..=1e100).contains(&wtave) && (1e-100..=1e100).contains(&inv_denom) {
            let loglik = -wtave * denom.ln();
            let imat_s = imat.as_slice_mut().expect("standard layout");
            let cmat = &risk_set.cmat;
            let a = &risk_set.a;
            let wt_inv = wtave * inv_denom;
            for i in 0..nvar {
                let mean = a[i] * inv_denom;
                u[i] -= wtave * mean;
                for k in 0..=i {
                    imat_s[k * nvar + i] += wt_inv * (cmat[i * nvar + k] - mean * a[k]);
                }
            }
            return loglik;
        }
    }
    death_time_update(efron, risk_set, ndead, death_weight, tied, u, imat)
}

impl CoxData {
    fn rows<'a>(&'a self) -> impl Fn(usize) -> &'a [f64] + 'a {
        let nvar = self.covar.ncols();
        let covar = self.covar.as_slice().expect("row-major covariates");
        move |person| &covar[person * nvar..(person + 1) * nvar]
    }

    #[cfg(test)]
    fn linear_predictors(&self, beta: &[f64]) -> Vec<f64> {
        let row = self.rows();
        (0..self.covar.nrows())
            .map(|person| {
                self.offset[person]
                    + beta
                        .iter()
                        .zip(row(person))
                        .fold(0.0, |sum, (&b, &x)| sum + b * x)
            })
            .collect()
    }

    fn fill_linear_predictors(&self, beta: &[f64], eta: &mut [f64]) {
        let n = eta.len();
        let nvar = self.covar.ncols();
        let offset = self.offset.as_slice().expect("contiguous");
        if beta.iter().all(|&b| b == 0.0) {
            if self.all_zero_offset {
                eta.fill(0.0);
            } else {
                eta.copy_from_slice(offset);
            }
            return;
        }
        let covar = self.covar.as_slice().expect("row-major covariates");
        if n >= 8_192 && n.saturating_mul(nvar) >= 65_536 && nvar > 0 {
            const CHUNK: usize = 4096;
            eta.par_chunks_mut(CHUNK)
                .zip(offset.par_chunks(CHUNK))
                .zip(covar.par_chunks(CHUNK * nvar))
                .for_each(|((ec, oc), xc)| {
                    fill_eta_chunk(ec, oc, xc, beta, nvar, self.all_zero_offset);
                });
        } else if nvar > 0 {
            fill_eta_chunk(eta, offset, covar, beta, nvar, self.all_zero_offset);
        } else {
            eta.copy_from_slice(offset);
        }
    }

    fn exact_predictors(&self, beta: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut eta = vec![0.0; self.covar.nrows()];
        self.fill_linear_predictors(beta, &mut eta);
        let weights = self.weights.as_slice().expect("contiguous");
        let log_risk = if weights.iter().all(|&w| w == 1.0) {
            eta.clone()
        } else {
            eta.iter()
                .zip(weights.iter())
                .map(|(&e, &w)| e + w.ln())
                .collect()
        };
        (eta, log_risk)
    }

    fn coxfit6_stratum(
        &self,
        stratum_start: usize,
        stratum_end: usize,
        eta: &[f64],
        zero_eta: bool,
        risk_set: &mut RiskSetSums,
        tied: &mut RiskSetSums,
        loglik: &mut f64,
        u: &mut [f64],
        imat: &mut Array2<f64>,
    ) -> Option<()> {
        let row = self.rows();
        risk_set.clear();
        let mut end = stratum_end;
        while end > stratum_start {
            let time = self.time[end - 1];
            let mut start = end - 1;
            while start > stratum_start && self.time[start - 1] == time {
                start -= 1;
            }
            let ndead = (start..end)
                .filter(|&person| self.status[person] != 0)
                .count();
            let tied_sums = self.efron && ndead > 1;
            if tied_sums {
                tied.clear();
            }
            let mut death_weight = 0.0;
            for person in (start..end).rev() {
                let (weight, x) = (self.weights[person], row(person));
                let risk = if zero_eta {
                    weight
                } else {
                    eta[person].exp() * weight
                };
                if !(1e-100..=1e100).contains(&risk) {
                    return None;
                }
                risk_set.add(weight, risk, x);
                if self.status[person] != 0 {
                    if tied_sums {
                        tied.add(weight, risk, x);
                    }
                    death_weight += weight;
                    if !zero_eta {
                        *loglik += weight * eta[person];
                    }
                    add_scaled(u, weight, x);
                }
            }
            if ndead > 0 {
                *loglik +=
                    death_time_update(self.efron, risk_set, ndead, death_weight, tied, u, imat);
            }
            end = start;
        }
        Some(())
    }

    fn coxfit6_chunk_precomputed_fixed<const P: usize>(
        &self,
        c_start: usize,
        c_end: usize,
        eta: &[f64],
        risk: &[f64],
        zero_eta: bool,
        risk_set: &mut RiskSetSums,
        tied: &mut RiskSetSums,
        loglik: &mut f64,
        u: &mut [f64],
        imat: &mut Array2<f64>,
    ) {
        let time = self.time.as_slice().expect("contiguous");
        let status = self.status.as_slice().expect("contiguous");
        let weights = self.weights.as_slice().expect("contiguous");
        let covar = self.covar.as_slice().expect("row-major covariates");

        let mut rs_denom = risk_set.denom;
        let mut rs_a = [0.0; P];
        let mut rs_c = [0.0; 16];
        rs_a.copy_from_slice(&risk_set.a[..P]);
        rs_c[..P * P].copy_from_slice(&risk_set.cmat[..P * P]);
        let mut local_ll = *loglik;
        let mut local_u = [0.0; P];
        local_u.copy_from_slice(&u[..P]);

        let mut end = c_end;
        while end > c_start {
            let t = time[end - 1];
            let mut start = end - 1;
            while start > c_start && time[start - 1] == t {
                start -= 1;
            }
            let ndead = if end - start == 1 {
                usize::from(status[start] != 0)
            } else {
                status[start..end].iter().filter(|&&s| s != 0).count()
            };
            if ndead == 0 {
                for person in (start..end).rev() {
                    let x = &covar[person * P..(person + 1) * P];
                    add_fixed_moments::<P>(&mut rs_denom, &mut rs_a, &mut rs_c, risk[person], x);
                }
                end = start;
                continue;
            }
            let tied_sums = self.efron && ndead > 1;
            let mut t_denom = 0.0;
            let mut t_a = [0.0; P];
            let mut t_c = [0.0; 16];
            let mut death_weight = 0.0;
            for person in (start..end).rev() {
                let r = risk[person];
                let x = &covar[person * P..(person + 1) * P];
                add_fixed_moments::<P>(&mut rs_denom, &mut rs_a, &mut rs_c, r, x);
                if status[person] != 0 {
                    let w = if self.unit_weights {
                        1.0
                    } else {
                        weights[person]
                    };
                    if tied_sums {
                        add_fixed_moments::<P>(&mut t_denom, &mut t_a, &mut t_c, r, x);
                    }
                    death_weight += w;
                    if !zero_eta {
                        local_ll += w * eta[person];
                    }
                    for j in 0..P {
                        local_u[j] += w * x[j];
                    }
                }
            }
            risk_set.denom = rs_denom;
            risk_set.a[..P].copy_from_slice(&rs_a);
            risk_set.cmat[..P * P].copy_from_slice(&rs_c[..P * P]);
            if tied_sums {
                tied.denom = t_denom;
                tied.a[..P].copy_from_slice(&t_a);
                tied.cmat[..P * P].copy_from_slice(&t_c[..P * P]);
            }
            local_ll += death_time_update_fast(
                self.efron,
                risk_set,
                ndead,
                death_weight,
                tied,
                &mut local_u,
                imat,
            );
            end = start;
        }
        risk_set.denom = rs_denom;
        risk_set.a[..P].copy_from_slice(&rs_a);
        risk_set.cmat[..P * P].copy_from_slice(&rs_c[..P * P]);
        *loglik = local_ll;
        u[..P].copy_from_slice(&local_u);
    }

    fn coxfit6_chunk_precomputed(
        &self,
        c_start: usize,
        c_end: usize,
        eta: &[f64],
        risk: &[f64],
        zero_eta: bool,
        risk_set: &mut RiskSetSums,
        tied: &mut RiskSetSums,
        loglik: &mut f64,
        u: &mut [f64],
        imat: &mut Array2<f64>,
    ) {
        let nvar = u.len();
        match nvar {
            1 => self.coxfit6_chunk_precomputed_fixed::<1>(
                c_start, c_end, eta, risk, zero_eta, risk_set, tied, loglik, u, imat,
            ),
            2 => self.coxfit6_chunk_precomputed_fixed::<2>(
                c_start, c_end, eta, risk, zero_eta, risk_set, tied, loglik, u, imat,
            ),
            3 => self.coxfit6_chunk_precomputed_fixed::<3>(
                c_start, c_end, eta, risk, zero_eta, risk_set, tied, loglik, u, imat,
            ),
            4 => self.coxfit6_chunk_precomputed_fixed::<4>(
                c_start, c_end, eta, risk, zero_eta, risk_set, tied, loglik, u, imat,
            ),
            _ => {
                let time = self.time.as_slice().expect("contiguous");
                let status = self.status.as_slice().expect("contiguous");
                let weights = self.weights.as_slice().expect("contiguous");
                let covar = self.covar.as_slice().expect("row-major covariates");
                let mut end = c_end;
                while end > c_start {
                    let t = time[end - 1];
                    let mut start = end - 1;
                    while start > c_start && time[start - 1] == t {
                        start -= 1;
                    }
                    let ndead = if end - start == 1 {
                        usize::from(status[start] != 0)
                    } else {
                        status[start..end].iter().filter(|&&s| s != 0).count()
                    };
                    let tied_sums = self.efron && ndead > 1;
                    if tied_sums {
                        tied.clear();
                    }
                    let mut death_weight = 0.0;
                    for person in (start..end).rev() {
                        let w = if self.unit_weights {
                            1.0
                        } else {
                            weights[person]
                        };
                        let r = risk[person];
                        let x = &covar[person * nvar..(person + 1) * nvar];
                        risk_set.add(w, r, x);
                        if status[person] != 0 {
                            if tied_sums {
                                tied.add(w, r, x);
                            }
                            death_weight += w;
                            if !zero_eta {
                                *loglik += w * eta[person];
                            }
                            add_scaled(u, w, x);
                        }
                    }
                    if ndead > 0 {
                        *loglik += death_time_update_fast(
                            self.efron,
                            risk_set,
                            ndead,
                            death_weight,
                            tied,
                            u,
                            imat,
                        );
                    }
                    end = start;
                }
            }
        }
    }

    /// Parallel tie-boundary-aligned single-stratum sweep for [`Self::coxfit6`].
    fn coxfit6_parallel_single(
        &self,
        beta: &[f64],
        zero_eta: bool,
        eta: &mut [f64],
        risk: &mut Vec<f64>,
        u: &mut [f64],
        imat: &mut Array2<f64>,
    ) -> Option<f64> {
        let n = self.time.len();
        let nvar = u.len();
        let time = self.time.as_slice().expect("contiguous");
        let weights = self.weights.as_slice().expect("contiguous");
        let offset = self.offset.as_slice().expect("contiguous");
        let covar = self.covar.as_slice().expect("row-major covariates");

        let chunks = tie_aligned_chunks(time, 0, n, 16_384, 1024);
        if chunks.len() < 2 {
            return None;
        }
        let n_chunks = chunks.len();
        risk.resize(n, 0.0);

        // Pass 1: fused eta + SIMD exp + range check across all chunks, plus
        // chunk RiskSetSums totals for c > 0 (balanced — no straggler chunk).
        let eta_slices = split_mut_by_ranges(eta, 0, &chunks);
        let risk_slices = split_mut_by_ranges(risk.as_mut_slice(), 0, &chunks);
        let pass1: Vec<Option<RiskSetSums>> = chunks
            .par_iter()
            .enumerate()
            .zip(eta_slices.into_par_iter())
            .zip(risk_slices.into_par_iter())
            .map(|(((c, &(c_start, c_end)), eta_c), risk_c)| {
                let x_c = &covar[c_start * nvar..c_end * nvar];
                let ok = compute_eta_and_risk_chunk(
                    x_c,
                    &offset[c_start..c_end],
                    &weights[c_start..c_end],
                    beta,
                    zero_eta,
                    self.unit_weights,
                    self.all_zero_offset,
                    nvar,
                    eta_c,
                    risk_c,
                );
                if !ok {
                    return None;
                }
                if c > 0 {
                    Some(accumulate_chunk_risk_set(risk_c, x_c, nvar))
                } else {
                    Some(RiskSetSums::zeros(0, false))
                }
            })
            .collect();

        let mut chunk_totals = Vec::with_capacity(n_chunks);
        for item in pass1 {
            chunk_totals.push(item?);
        }

        // Pass 2: suffix-sum chunk totals into starting risk-set bases for all C chunks.
        let mut bases: Vec<RiskSetSums> = (0..n_chunks)
            .map(|_| RiskSetSums::zeros(nvar, true))
            .collect();
        for c in (0..n_chunks - 1).rev() {
            let mut b = bases[c + 1].clone();
            add_risk_set_sums(&mut b, &chunk_totals[c + 1]);
            bases[c] = b;
        }

        // Pass 3: parallel sweep across all C chunks from their exact suffix bases.
        let eta_ref: &[f64] = eta;
        let risk_ref: &[f64] = risk;
        let parts: Vec<(f64, Vec<f64>, Array2<f64>)> = chunks
            .par_iter()
            .zip(bases.into_par_iter())
            .map(|(&(c_start, c_end), mut base)| {
                let mut local_tied = RiskSetSums::zeros(nvar, true);
                let mut local_ll = 0.0;
                let mut local_u = vec![0.0; nvar];
                let mut local_imat = Array2::zeros((nvar, nvar));
                self.coxfit6_chunk_precomputed(
                    c_start,
                    c_end,
                    eta_ref,
                    risk_ref,
                    zero_eta,
                    &mut base,
                    &mut local_tied,
                    &mut local_ll,
                    &mut local_u,
                    &mut local_imat,
                );
                (local_ll, local_u, local_imat)
            })
            .collect();

        Some(reduce_fit_parts(parts.into_iter().rev(), u, imat))
    }

    fn coxfit6(
        &self,
        beta: &[f64],
        workspace: &mut EvaluationWorkspace,
        u: &mut [f64],
        imat: &mut Array2<f64>,
    ) -> f64 {
        if self.needs_paired_predictors(beta) {
            return self.coxfit6_log(beta, u, imat);
        }
        let EvaluationWorkspace {
            eta,
            risk,
            risk_set,
            tied,
            gram,
        } = workspace;
        if let Some(gram) = gram {
            if let Some(loglik) = self.coxfit6_gram(beta, eta, gram, u, imat) {
                return loglik;
            }
            u.fill(0.0);
            imat.fill(0.0);
        }
        let zero_eta = self.all_zero_offset && beta.iter().all(|&b| b == 0.0);
        let n = self.time.len();
        let nvar = u.len();
        let allow_fast_exp = (self.efron && n >= 256) || (!self.efron && n >= 48_000);
        let allow_parallel_single = (self.efron && n >= 12_000) || (!self.efron && n >= 48_000);
        let allow_parallel_strata = (self.efron && n >= 4_096) || (!self.efron && n >= 48_000);

        if allow_parallel_single && self.stratum_bounds.len() == 1 {
            if let Some(loglik) = self.coxfit6_parallel_single(beta, zero_eta, eta, risk, u, imat) {
                return loglik;
            }
            // Retry via log-space or single-chunk fallback cleanly.
            u.fill(0.0);
            imat.fill(0.0);
        }

        if zero_eta {
            eta.fill(0.0);
        } else {
            self.fill_linear_predictors(beta, eta);
        }

        if self.stratum_bounds.len() >= 2 && (allow_parallel_strata || n >= 16_384) {
            if allow_fast_exp {
                risk.resize(n, 0.0);
                let weights = self.weights.as_slice().expect("contiguous");
                if !fill_risk_from_eta(eta, weights, zero_eta, self.unit_weights, true, risk) {
                    u.fill(0.0);
                    imat.fill(0.0);
                    return self.coxfit6_log(beta, u, imat);
                }
            }
            let risk_ref: &[f64] = risk;
            let eta_ref: &[f64] = eta;
            type FitPart = (f64, Vec<f64>, Array2<f64>);
            let results: Option<Vec<FitPart>> = self
                .stratum_bounds
                .par_iter()
                .map(|&(s_start, s_end)| {
                    let mut local_risk = RiskSetSums::zeros(nvar, true);
                    let mut local_tied = RiskSetSums::zeros(nvar, true);
                    let mut local_ll = 0.0;
                    let mut local_u = vec![0.0; nvar];
                    let mut local_imat = Array2::zeros((nvar, nvar));
                    if allow_fast_exp {
                        self.coxfit6_chunk_precomputed(
                            s_start,
                            s_end,
                            eta_ref,
                            risk_ref,
                            zero_eta,
                            &mut local_risk,
                            &mut local_tied,
                            &mut local_ll,
                            &mut local_u,
                            &mut local_imat,
                        );
                    } else {
                        self.coxfit6_stratum(
                            s_start,
                            s_end,
                            eta_ref,
                            zero_eta,
                            &mut local_risk,
                            &mut local_tied,
                            &mut local_ll,
                            &mut local_u,
                            &mut local_imat,
                        )?;
                    }
                    Some((local_ll, local_u, local_imat))
                })
                .collect();
            let Some(results) = results else {
                u.fill(0.0);
                imat.fill(0.0);
                return self.coxfit6_log(beta, u, imat);
            };
            return reduce_fit_parts(results.into_iter().rev(), u, imat);
        }

        if allow_fast_exp {
            risk.resize(n, 0.0);
            let weights = self.weights.as_slice().expect("contiguous");
            if !fill_risk_from_eta(eta, weights, zero_eta, self.unit_weights, false, risk) {
                u.fill(0.0);
                imat.fill(0.0);
                return self.coxfit6_log(beta, u, imat);
            }
            let mut loglik = 0.0;
            for &(s_start, s_end) in self.stratum_bounds.iter().rev() {
                risk_set.clear();
                self.coxfit6_chunk_precomputed(
                    s_start,
                    s_end,
                    eta,
                    risk,
                    zero_eta,
                    risk_set,
                    tied,
                    &mut loglik,
                    u,
                    imat,
                );
            }
            return loglik;
        }

        let mut loglik = 0.0;
        for &(s_start, s_end) in self.stratum_bounds.iter().rev() {
            if self
                .coxfit6_stratum(
                    s_start,
                    s_end,
                    eta,
                    zero_eta,
                    risk_set,
                    tied,
                    &mut loglik,
                    u,
                    imat,
                )
                .is_none()
            {
                // Keep the ordinary sweep bit-for-bit unchanged. Restart in
                // log space before an extreme risk spoils its running sums.
                u.fill(0.0);
                imat.fill(0.0);
                return self.coxfit6_log(beta, u, imat);
            }
        }
        loglik
    }

    fn agfit4_chunk_centred_fixed<const P: usize>(
        &self,
        by_stop: &[Joining],
        by_entry: &[(f64, usize)],
        blocks: &[DeathBlock],
        mut joined: usize,
        mut left: usize,
        eta: &[f64],
        risk: &[f64],
        risk_set: &mut RiskSetSums,
        tied: &mut RiskSetSums,
        loglik: &mut f64,
        u: &mut [f64],
        imat: &mut Array2<f64>,
    ) {
        let weights = self.weights.as_slice().expect("contiguous");
        let covar = self.covar.as_slice().expect("row-major covariates");

        let mut rs_count = risk_set.count;
        let mut rs_denom = risk_set.denom;
        let mut rs_a = [0.0; P];
        let mut rs_c = [0.0; 16];
        rs_a.copy_from_slice(&risk_set.a[..P]);
        rs_c[..P * P].copy_from_slice(&risk_set.cmat[..P * P]);
        let mut local_ll = *loglik;
        let mut local_u = [0.0; P];
        local_u.copy_from_slice(&u[..P]);

        for &block in blocks {
            while left < block.entry_end {
                let person = by_entry[left].1;
                rs_count -= 1;
                if rs_count == 0 {
                    rs_denom = 0.0;
                    rs_a = [0.0; P];
                    rs_c = [0.0; 16];
                } else {
                    let x = &covar[person * P..(person + 1) * P];
                    add_fixed_moments::<P>(&mut rs_denom, &mut rs_a, &mut rs_c, -risk[person], x);
                }
                left += 1;
            }
            while joined < block.stop_end {
                let person = by_stop[joined].row;
                let x = &covar[person * P..(person + 1) * P];
                add_fixed_moments::<P>(&mut rs_denom, &mut rs_a, &mut rs_c, risk[person], x);
                rs_count += 1;
                joined += 1;
            }
            let ndead = block.ndead;
            let tied_sums = self.efron && ndead > 1;
            let mut t_denom = 0.0;
            let mut t_a = [0.0; P];
            let mut t_c = [0.0; 16];
            let mut death_weight = 0.0;
            for joining in &by_stop[block.first_death..block.stop_end] {
                if !joining.death {
                    continue;
                }
                let person = joining.row;
                let w = if self.unit_weights {
                    1.0
                } else {
                    weights[person]
                };
                let x = &covar[person * P..(person + 1) * P];
                if tied_sums {
                    add_fixed_moments::<P>(&mut t_denom, &mut t_a, &mut t_c, risk[person], x);
                }
                death_weight += w;
                local_ll += w * eta[person];
                for j in 0..P {
                    local_u[j] += w * x[j];
                }
            }
            risk_set.count = rs_count;
            risk_set.denom = rs_denom;
            risk_set.a[..P].copy_from_slice(&rs_a);
            risk_set.cmat[..P * P].copy_from_slice(&rs_c[..P * P]);
            if tied_sums {
                tied.denom = t_denom;
                tied.a[..P].copy_from_slice(&t_a);
                tied.cmat[..P * P].copy_from_slice(&t_c[..P * P]);
            }
            local_ll += death_time_update_fast(
                self.efron,
                risk_set,
                ndead,
                death_weight,
                tied,
                &mut local_u,
                imat,
            );
        }
        risk_set.count = rs_count;
        risk_set.denom = rs_denom;
        risk_set.a[..P].copy_from_slice(&rs_a);
        risk_set.cmat[..P * P].copy_from_slice(&rs_c[..P * P]);
        *loglik = local_ll;
        u[..P].copy_from_slice(&local_u);
    }

    fn agfit4_chunk_centred(
        &self,
        by_stop: &[Joining],
        by_entry: &[(f64, usize)],
        blocks: &[DeathBlock],
        joined: usize,
        left: usize,
        eta: &[f64],
        risk: &[f64],
        risk_set: &mut RiskSetSums,
        tied: &mut RiskSetSums,
        loglik: &mut f64,
        u: &mut [f64],
        imat: &mut Array2<f64>,
    ) {
        let nvar = u.len();
        match nvar {
            1 => self.agfit4_chunk_centred_fixed::<1>(
                by_stop, by_entry, blocks, joined, left, eta, risk, risk_set, tied, loglik, u, imat,
            ),
            2 => self.agfit4_chunk_centred_fixed::<2>(
                by_stop, by_entry, blocks, joined, left, eta, risk, risk_set, tied, loglik, u, imat,
            ),
            3 => self.agfit4_chunk_centred_fixed::<3>(
                by_stop, by_entry, blocks, joined, left, eta, risk, risk_set, tied, loglik, u, imat,
            ),
            4 => self.agfit4_chunk_centred_fixed::<4>(
                by_stop, by_entry, blocks, joined, left, eta, risk, risk_set, tied, loglik, u, imat,
            ),
            _ => {
                let row = self.rows();
                let mut j = joined;
                let mut l = left;
                for &block in blocks {
                    while l < block.entry_end {
                        let person = by_entry[l].1;
                        risk_set.remove(self.weights[person], risk[person], row(person));
                        l += 1;
                    }
                    while j < block.stop_end {
                        let person = by_stop[j].row;
                        risk_set.add(self.weights[person], risk[person], row(person));
                        j += 1;
                    }
                    let ndead = block.ndead;
                    let tied_sums = self.efron && ndead > 1;
                    if tied_sums {
                        tied.clear();
                    }
                    let mut death_weight = 0.0;
                    for joining in &by_stop[block.first_death..block.stop_end] {
                        if !joining.death {
                            continue;
                        }
                        let person = joining.row;
                        let (weight, x) = (self.weights[person], row(person));
                        if tied_sums {
                            tied.add(weight, risk[person], x);
                        }
                        death_weight += weight;
                        *loglik += weight * eta[person];
                        add_scaled(u, weight, x);
                    }
                    *loglik += death_time_update_fast(
                        self.efron,
                        risk_set,
                        ndead,
                        death_weight,
                        tied,
                        u,
                        imat,
                    );
                }
            }
        }
    }

    fn agfit4_delta_fixed<const P: usize>(
        &self,
        by_stop_slice: &[Joining],
        by_entry_slice: &[(f64, usize)],
        risk: &[f64],
    ) -> RiskSetSums {
        let covar = self.covar.as_slice().expect("row-major covariates");
        let mut denom = 0.0;
        let mut a = [0.0; P];
        let mut cmat = [0.0; 16];
        for j in by_stop_slice {
            let person = j.row;
            let x = &covar[person * P..(person + 1) * P];
            add_fixed_moments::<P>(&mut denom, &mut a, &mut cmat, risk[person], x);
        }
        for &(_, person) in by_entry_slice {
            let x = &covar[person * P..(person + 1) * P];
            add_fixed_moments::<P>(&mut denom, &mut a, &mut cmat, -risk[person], x);
        }
        let mut sums = RiskSetSums::zeros(P, true);
        sums.denom = denom;
        sums.a[..P].copy_from_slice(&a);
        sums.cmat[..P * P].copy_from_slice(&cmat[..P * P]);
        sums
    }

    fn agfit4_delta(
        &self,
        by_stop_slice: &[Joining],
        by_entry_slice: &[(f64, usize)],
        risk: &[f64],
        nvar: usize,
    ) -> RiskSetSums {
        match nvar {
            1 => self.agfit4_delta_fixed::<1>(by_stop_slice, by_entry_slice, risk),
            2 => self.agfit4_delta_fixed::<2>(by_stop_slice, by_entry_slice, risk),
            3 => self.agfit4_delta_fixed::<3>(by_stop_slice, by_entry_slice, risk),
            4 => self.agfit4_delta_fixed::<4>(by_stop_slice, by_entry_slice, risk),
            _ => {
                let row = self.rows();
                let mut sums = RiskSetSums::zeros(nvar, true);
                for j in by_stop_slice {
                    let person = j.row;
                    sums.add(0.0, risk[person], row(person));
                }
                for &(_, person) in by_entry_slice {
                    sums.add(0.0, -risk[person], row(person));
                }
                sums
            }
        }
    }

    /// Parallel block-chunked single-stratum sweep for centred [`Self::agfit4`].
    fn agfit4_parallel_single(
        &self,
        by_stop: &[Joining],
        by_entry: &[(f64, usize)],
        blocks: &[DeathBlock],
        eta: &[f64],
        risk: &[f64],
        u: &mut [f64],
        imat: &mut Array2<f64>,
    ) -> f64 {
        let n_blocks = blocks.len();
        let nvar = u.len();
        let total_work = by_stop.len() + by_entry.len();
        let target = rayon::current_num_threads()
            .min(by_stop.len() / 1024)
            .clamp(2, 12);
        let mut cuts = Vec::with_capacity(target + 1);
        cuts.push(0usize);
        let mut prev_b = 0usize;
        for k in 1..target {
            let goal = (total_work * k) / target;
            let b = blocks[prev_b..n_blocks]
                .partition_point(|blk| blk.stop_end + blk.entry_end < goal)
                + prev_b;
            if b > prev_b && b < n_blocks {
                cuts.push(b);
                prev_b = b;
            }
        }
        cuts.push(n_blocks);
        let n_chunks = cuts.len() - 1;
        if n_chunks < 2 {
            let mut sums = RiskSetSums::zeros(nvar, true);
            let mut tied = RiskSetSums::zeros(nvar, true);
            let mut ll = 0.0;
            self.agfit4_chunk_centred(
                by_stop, by_entry, blocks, 0, 0, eta, risk, &mut sums, &mut tied, &mut ll, u, imat,
            );
            return ll;
        }

        // Chunk ranges: `(b_start, b_end, joined_0, left_0, joined_1, left_1)`.
        let mut ranges = Vec::with_capacity(n_chunks);
        for c in 0..n_chunks {
            let (b_start, b_end) = (cuts[c], cuts[c + 1]);
            let (j0, l0) = if b_start == 0 {
                (0, 0)
            } else {
                (blocks[b_start - 1].stop_end, blocks[b_start - 1].entry_end)
            };
            let (j1, l1) = (blocks[b_end - 1].stop_end, blocks[b_end - 1].entry_end);
            ranges.push((b_start, b_end, j0, l0, j1, l1));
        }

        // Pass 1: balanced net risk-set deltas across chunks 0..C-1.
        let deltas: Vec<RiskSetSums> = ranges[..n_chunks - 1]
            .par_iter()
            .map(|&(_, _, j0, l0, j1, l1)| {
                self.agfit4_delta(&by_stop[j0..j1], &by_entry[l0..l1], risk, nvar)
            })
            .collect();

        // Pass 2: prefix-sum chunk deltas into exact starting risk-set bases.
        let mut bases = Vec::with_capacity(n_chunks);
        bases.push(RiskSetSums::zeros(nvar, true));
        for c in 0..n_chunks - 1 {
            let mut next_base = bases[c].clone();
            add_risk_set_sums(&mut next_base, &deltas[c]);
            next_base.count = ranges[c + 1].2 - ranges[c + 1].3;
            bases.push(next_base);
        }

        // Pass 3: all C chunks run their sweeps in parallel from their prefix bases.
        let parts: Vec<(f64, Vec<f64>, Array2<f64>)> = ranges
            .par_iter()
            .zip(bases.into_par_iter())
            .map(|(&(b_start, b_end, j0, l0, _, _), mut base)| {
                let mut tied = RiskSetSums::zeros(nvar, true);
                let mut ll = 0.0;
                let mut lu = vec![0.0; nvar];
                let mut limat = Array2::zeros((nvar, nvar));
                self.agfit4_chunk_centred(
                    by_stop,
                    by_entry,
                    &blocks[b_start..b_end],
                    j0,
                    l0,
                    eta,
                    risk,
                    &mut base,
                    &mut tied,
                    &mut ll,
                    &mut lu,
                    &mut limat,
                );
                (ll, lu, limat)
            })
            .collect();

        reduce_fit_parts(parts, u, imat)
    }

    fn agfit4(
        &self,
        beta: &[f64],
        walk: &AgWalk,
        risk_set: &mut RecenteredRiskSet,
        workspace: &mut EvaluationWorkspace,
        u: &mut [f64],
        imat: &mut Array2<f64>,
    ) -> SurvivalResult<f64> {
        if self.needs_paired_predictors(beta) {
            return self.agfit4_scales(beta, walk, u, imat);
        }
        let EvaluationWorkspace {
            eta,
            risk,
            tied,
            gram,
            ..
        } = workspace;
        let zero_eta = self.all_zero_offset && beta.iter().all(|&b| b == 0.0);
        let n = eta.len();
        let nvar = u.len();
        let allow_fast_exp = (self.efron && n >= 256) || (!self.efron && n >= 48_000);
        let allow_parallel_single = (self.efron && n >= 12_000) || (!self.efron && n >= 48_000);
        let allow_parallel_strata = (self.efron && n >= 4_096) || (!self.efron && n >= 48_000);

        let weights = self.weights.as_slice().expect("contiguous");
        let scale_and_bounds = |rc: &mut [f64], wc: &[f64]| -> (f64, f64) {
            let (mut lo, mut hi) = (f64::INFINITY, 0.0_f64);
            if self.unit_weights {
                for &v in rc.iter() {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            } else {
                for (v, &w) in rc.iter_mut().zip(wc) {
                    let r = *v * w;
                    *v = r;
                    lo = lo.min(r);
                    hi = hi.max(r);
                }
            }
            (lo, hi)
        };
        let (in_range, min_risk, max_risk) = if zero_eta {
            eta.fill(0.0);
            risk.resize(n, 0.0);
            if self.unit_weights {
                risk.fill(1.0);
                (true, 1.0, 1.0)
            } else {
                risk.copy_from_slice(weights);
                let (lo, hi) = weights
                    .iter()
                    .fold((f64::INFINITY, 0.0_f64), |(lo, hi), &w| {
                        (lo.min(w), hi.max(w))
                    });
                (true, lo, hi)
            }
        } else if allow_fast_exp && n >= 12_000 && nvar > 0 {
            // Fused single-pass parallel eta + |eta| < 199 check + SIMD exp + (min, max) risk.
            risk.resize(n, 0.0);
            let offset = self.offset.as_slice().expect("contiguous");
            let covar = self.covar.as_slice().expect("row-major covariates");
            const CHUNK: usize = 2048;
            eta.par_chunks_mut(CHUNK)
                .zip(risk.par_chunks_mut(CHUNK))
                .zip(offset.par_chunks(CHUNK))
                .zip(weights.par_chunks(CHUNK))
                .zip(covar.par_chunks(CHUNK * nvar))
                .map(|((((ec, rc), oc), wc), xc)| {
                    fill_eta_chunk(ec, oc, xc, beta, nvar, self.all_zero_offset);
                    if !ec.iter().all(|&e| e.abs() < 199.0) {
                        return (false, f64::INFINITY, 0.0);
                    }
                    crate::internal::simd::exp_slice_into(ec, rc);
                    let (lo, hi) = scale_and_bounds(rc, wc);
                    (true, lo, hi)
                })
                .reduce(
                    || (true, f64::INFINITY, 0.0),
                    |(ok0, a0, b0), (ok1, a1, b1)| (ok0 & ok1, a0.min(a1), b0.max(b1)),
                )
        } else {
            self.fill_linear_predictors(beta, eta);
            if eta.iter().all(|e| e.abs() < 199.0) {
                risk.resize(n, 0.0);
                if allow_fast_exp {
                    crate::internal::simd::exp_slice_into(eta, risk);
                    let (lo, hi) = scale_and_bounds(risk, weights);
                    (true, lo, hi)
                } else {
                    for ((value, &e), &w) in risk.iter_mut().zip(eta.iter()).zip(weights.iter()) {
                        *value = if self.unit_weights {
                            e.exp()
                        } else {
                            e.exp() * w
                        };
                    }
                    (true, 0.0, f64::INFINITY)
                }
            } else {
                (false, 0.0, f64::INFINITY)
            }
        };

        if in_range {
            risk_set.sums.clear();
            if let Some(gram) = gram {
                if let Some(loglik) = self.agfit4_gram(walk, eta, risk, gram, u, imat) {
                    return Ok(loglik);
                }
                u.fill(0.0);
                imat.fill(0.0);
            }
            let nvar = u.len();
            if walk.bounds.len() == 1 && allow_parallel_single {
                let (start, end) = walk.bounds[0];
                let (b_start, b_end) = walk.block_bounds[0];
                let blocks = &walk.death_blocks[b_start..b_end];
                if blocks.len() >= 16
                    && !walk.has_empty_reset[0]
                    && min_risk >= 1e-100
                    && max_risk <= 1e100
                    && max_risk <= min_risk * 1e5
                {
                    return Ok(self.agfit4_parallel_single(
                        &walk.by_stop[start..end],
                        &walk.by_entry[start..end],
                        blocks,
                        eta,
                        risk,
                        u,
                        imat,
                    ));
                }
            }
            if walk.bounds.len() >= 2 && (allow_parallel_strata || n >= 16_384) {
                let parts: Vec<(f64, Vec<f64>, Array2<f64>)> = walk
                    .bounds
                    .par_iter()
                    .zip(&walk.block_bounds)
                    .map(|(&(start, end), &(b_start, b_end))| {
                        let mut local_sums = RiskSetSums::zeros(nvar, true);
                        let mut local_tied = RiskSetSums::zeros(nvar, true);
                        let mut local_ll = 0.0;
                        let mut local_u = vec![0.0; nvar];
                        let mut local_imat = Array2::zeros((nvar, nvar));
                        if allow_fast_exp {
                            self.agfit4_chunk_centred(
                                &walk.by_stop[start..end],
                                &walk.by_entry[start..end],
                                &walk.death_blocks[b_start..b_end],
                                0,
                                0,
                                eta,
                                risk,
                                &mut local_sums,
                                &mut local_tied,
                                &mut local_ll,
                                &mut local_u,
                                &mut local_imat,
                            );
                        } else {
                            let mut centred = CentredAtZero {
                                sums: &mut local_sums,
                                risk,
                                weights: &self.weights,
                            };
                            self.agfit4_stratum(
                                &walk.by_stop[start..end],
                                &walk.by_entry[start..end],
                                &walk.death_blocks[b_start..b_end],
                                eta,
                                &mut centred,
                                &mut local_tied,
                                &mut local_ll,
                                &mut local_u,
                                &mut local_imat,
                            )
                            .expect("centred risk set cannot overflow");
                        }
                        (local_ll, local_u, local_imat)
                    })
                    .collect();
                return Ok(reduce_fit_parts(parts, u, imat));
            }
            if allow_fast_exp {
                let mut loglik = 0.0;
                for (&(start, end), &(b_start, b_end)) in walk.bounds.iter().zip(&walk.block_bounds)
                {
                    risk_set.sums.clear();
                    self.agfit4_chunk_centred(
                        &walk.by_stop[start..end],
                        &walk.by_entry[start..end],
                        &walk.death_blocks[b_start..b_end],
                        0,
                        0,
                        eta,
                        risk,
                        &mut risk_set.sums,
                        tied,
                        &mut loglik,
                        u,
                        imat,
                    );
                }
                return Ok(loglik);
            }
            let centred = CentredAtZero {
                sums: &mut risk_set.sums,
                risk,
                weights: &self.weights,
            };
            self.agfit4_walk(walk, eta, centred, tied, u, imat)
        } else {
            risk_set.restart();
            let recentred = Recentred {
                set: risk_set,
                eta,
                weights: &self.weights,
            };
            self.agfit4_walk(walk, eta, recentred, tied, u, imat)
        }
    }

    fn agfit4_stratum(
        &self,
        by_stop: &[Joining],
        by_entry: &[(f64, usize)],
        blocks: &[DeathBlock],
        eta: &[f64],
        risk_set: &mut impl AgRiskSet,
        tied: &mut RiskSetSums,
        loglik: &mut f64,
        u: &mut [f64],
        imat: &mut Array2<f64>,
    ) -> SurvivalResult<()> {
        let row = self.rows();
        risk_set.clear();
        let (mut joined, mut left) = (0, 0);
        for &block in blocks {
            while left < block.entry_end {
                let person = by_entry[left].1;
                risk_set.remove(person, row(person));
                left += 1;
            }
            while joined < block.stop_end {
                let person = by_stop[joined].row;
                risk_set.add(person, row(person))?;
                joined += 1;
            }
            let ndead = block.ndead;
            let tied_sums = self.efron && ndead > 1;
            if tied_sums {
                tied.clear();
            }
            let mut death_weight = 0.0;
            for joining in &by_stop[block.first_death..block.stop_end] {
                if !joining.death {
                    continue;
                }
                let person = joining.row;
                let (weight, x) = (self.weights[person], row(person));
                if tied_sums {
                    tied.add(weight, risk_set.risk(person), x);
                }
                death_weight += weight;
                *loglik += weight * (eta[person] - risk_set.recenter());
                add_scaled(u, weight, x);
            }
            *loglik += death_time_update(
                self.efron,
                risk_set.sums(),
                ndead,
                death_weight,
                tied,
                u,
                imat,
            );
        }
        Ok(())
    }

    fn agfit4_walk(
        &self,
        walk: &AgWalk,
        eta: &[f64],
        mut risk_set: impl AgRiskSet,
        tied: &mut RiskSetSums,
        u: &mut [f64],
        imat: &mut Array2<f64>,
    ) -> SurvivalResult<f64> {
        let mut loglik = 0.0;
        for (&(start, end), &(b_start, b_end)) in walk.bounds.iter().zip(&walk.block_bounds) {
            self.agfit4_stratum(
                &walk.by_stop[start..end],
                &walk.by_entry[start..end],
                &walk.death_blocks[b_start..b_end],
                eta,
                &mut risk_set,
                tied,
                &mut loglik,
                u,
                imat,
            )?;
        }
        Ok(loglik)
    }

    fn exact_sweep(
        &self,
        log_risk: &[f64],
        rows: impl Iterator<Item = (f64, bool)>,
    ) -> Option<ExactTiedSweep> {
        // In descending stop order these risk sets grow by the size of each
        // time block. Plan the recursion for the ties that justify its cost.
        let mut tied = Vec::new();
        let mut rows = rows.peekable();
        let mut nrisk = 0;
        while let Some((time, death)) = rows.next() {
            let mut deaths = usize::from(death);
            nrisk += 1;
            while let Some((_, death)) = rows.next_if(|&(stop, _)| stop == time) {
                nrisk += 1;
                deaths += usize::from(death);
            }
            if deaths >= 2 && deaths <= nrisk / 2 {
                tied.push((deaths, nrisk));
            }
        }
        let levels = sweep_levels(nrisk, &mut tied);
        if levels < 2 {
            return None;
        }
        Some(ExactTiedSweep::new(
            levels,
            self.covar.ncols(),
            linear_sweep_shift(log_risk)?,
        ))
    }

    fn coxexact(&self, beta: &[f64], u: &mut [f64], imat: &mut Array2<f64>) -> f64 {
        if self.needs_paired_predictors(beta) {
            let entry = vec![f64::NEG_INFINITY; self.time.len()];
            let walk = AgWalk::new(
                &entry,
                self.time.as_slice().expect("contiguous"),
                self.status.as_slice().expect("contiguous"),
                self.stratum_end.as_slice().expect("contiguous"),
            );
            return self.exact_scales(beta, &walk, u, imat);
        }
        let (linear_predictors, log_risk) = self.exact_predictors(beta);
        let row = self.rows();
        let mut loglik = 0.0;
        let mut stratum_start = 0usize;

        for stratum_end in 0..self.covar.nrows() {
            if self.stratum_end[stratum_end] != 1 {
                continue;
            }
            let mut risk_indices = Vec::with_capacity(stratum_end - stratum_start + 1);
            let mut death_indices = Vec::new();
            let linear_shift = linear_sweep_shift(&log_risk[stratum_start..=stratum_end]);
            let mut linear_singleton =
                linear_shift.map(|shift| LinearRiskAccumulator::new(self.covar.ncols(), shift));
            let mut singleton_moments = linear_singleton
                .is_none()
                .then(|| ExactRiskAccumulator::new(self.covar.ncols()));
            let mut sweep = self.exact_sweep(
                &log_risk[stratum_start..=stratum_end],
                (stratum_start..=stratum_end)
                    .rev()
                    .map(|i| (self.time[i], self.status[i] != 0)),
            );
            let mut time_end = stratum_end;
            loop {
                let event_time = self.time[time_end];
                let mut time_start = time_end;
                while time_start > stratum_start && self.time[time_start - 1] == event_time {
                    time_start -= 1;
                }
                risk_indices.extend(time_start..=time_end);
                for (person, &log_weight) in log_risk
                    .iter()
                    .enumerate()
                    .take(time_end + 1)
                    .skip(time_start)
                {
                    if let Some(linear) = linear_singleton.as_mut() {
                        linear.add(log_weight, row(person));
                    } else if let Some(moments) = singleton_moments.as_mut() {
                        moments.add(person, log_weight, &self.covar);
                    }
                    if let Some(sweep) = sweep.as_mut() {
                        sweep.add(log_weight, row(person));
                    }
                }
                death_indices.clear();
                death_indices
                    .extend((time_start..=time_end).filter(|&person| self.status[person] != 0));
                if !death_indices.is_empty() {
                    loglik += if death_indices.len() == 1 && risk_indices.len() > 1 {
                        if let Some(linear) = linear_singleton.as_ref() {
                            apply_exact_event_moments(
                                &self.covar,
                                &self.weights,
                                u,
                                imat,
                                &death_indices,
                                &linear_predictors,
                                linear.log_denom(),
                                &linear.mean,
                                linear.covariance.view(),
                            )
                        } else {
                            let moments = singleton_moments.as_ref().expect("log singleton");
                            apply_exact_event_moments(
                                &self.covar,
                                &self.weights,
                                u,
                                imat,
                                &death_indices,
                                &linear_predictors,
                                moments.log_denom,
                                &moments.mean,
                                moments.covariance.view(),
                            )
                        }
                    } else {
                        add_exact_event_contribution(
                            &self.covar,
                            &self.weights,
                            u,
                            imat,
                            &death_indices,
                            &risk_indices,
                            &linear_predictors,
                            &log_risk,
                            sweep.as_ref(),
                        )
                    };
                }
                if time_start == stratum_start {
                    break;
                }
                time_end = time_start - 1;
            }
            stratum_start = stratum_end + 1;
        }
        loglik
    }

    fn agexact(&self, beta: &[f64], walk: &AgWalk, u: &mut [f64], imat: &mut Array2<f64>) -> f64 {
        if self.needs_paired_predictors(beta) {
            return self.exact_scales(beta, walk, u, imat);
        }
        let (linear_predictors, log_risk) = self.exact_predictors(beta);
        let covariates = self.rows();
        let mut loglik = 0.0;
        let mut death_indices = Vec::new();
        let mut risk_indices = Vec::new();

        for (stratum, &(start, end)) in walk.bounds.iter().enumerate() {
            if start == end {
                continue;
            }
            let growing = walk.growing[stratum];
            let (first, last) = walk.row_bounds[stratum];
            let mut sweep = if growing {
                self.exact_sweep(
                    &log_risk[first..last],
                    walk.by_stop[start..end]
                        .iter()
                        .map(|row| (row.time, row.death)),
                )
            } else {
                None
            };
            let linear_shift = growing
                .then(|| linear_sweep_shift(&log_risk[first..last]))
                .flatten();
            let mut linear_singleton =
                linear_shift.map(|shift| LinearRiskAccumulator::new(self.covar.ncols(), shift));
            let mut singleton = (growing && linear_singleton.is_none())
                .then(|| ExactRiskAccumulator::new(self.covar.ncols()));
            let mut singleton_rows = 0;
            let mut tree =
                (!growing).then(|| ExactRiskTree::new(first, last - first, self.covar.ncols()));
            risk_indices.clear();
            let (mut joined, mut left) = (start, start);
            while joined < end {
                let event_time = walk.by_stop[joined].time;
                if let Some(tree) = tree.as_mut() {
                    while left < end && walk.by_entry[left].0 >= event_time {
                        tree.set_active(walk.by_entry[left].1, false);
                        left += 1;
                    }
                }
                death_indices.clear();
                while joined < end && walk.by_stop[joined].time == event_time {
                    let row = walk.by_stop[joined].row;
                    if let Some(tree) = tree.as_mut() {
                        tree.set_active(row, true);
                    } else {
                        risk_indices.push(row);
                        if let Some(sweep) = &mut sweep {
                            sweep.add(log_risk[row], covariates(row));
                        }
                    }
                    if walk.by_stop[joined].death {
                        death_indices.push(row);
                    }
                    joined += 1;
                }
                if death_indices.is_empty() {
                    continue;
                }
                let nrisk = tree.as_ref().map_or(risk_indices.len(), ExactRiskTree::len);
                if death_indices.len() == nrisk {
                    continue;
                }
                if death_indices.len() == 1 {
                    loglik += if let Some(tree) = tree.as_mut() {
                        tree.refresh(&log_risk, &self.covar);
                        apply_exact_event_moments(
                            &self.covar,
                            &self.weights,
                            u,
                            imat,
                            &death_indices,
                            &linear_predictors,
                            tree.log_denom(),
                            tree.mean(),
                            tree.covariance(),
                        )
                    } else if let Some(linear) = linear_singleton.as_mut() {
                        for &row in &risk_indices[singleton_rows..] {
                            linear.add(log_risk[row], covariates(row));
                        }
                        singleton_rows = risk_indices.len();
                        apply_exact_event_moments(
                            &self.covar,
                            &self.weights,
                            u,
                            imat,
                            &death_indices,
                            &linear_predictors,
                            linear.log_denom(),
                            &linear.mean,
                            linear.covariance.view(),
                        )
                    } else {
                        let moments = singleton.as_mut().expect("growing risk set");
                        for &row in &risk_indices[singleton_rows..] {
                            moments.add(row, log_risk[row], &self.covar);
                        }
                        singleton_rows = risk_indices.len();
                        apply_exact_event_moments(
                            &self.covar,
                            &self.weights,
                            u,
                            imat,
                            &death_indices,
                            &linear_predictors,
                            moments.log_denom,
                            &moments.mean,
                            moments.covariance.view(),
                        )
                    };
                } else {
                    if let Some(tree) = tree.as_ref() {
                        risk_indices.clear();
                        risk_indices.extend(tree.active_rows());
                    }
                    loglik += add_exact_event_contribution(
                        &self.covar,
                        &self.weights,
                        u,
                        imat,
                        &death_indices,
                        &risk_indices,
                        &linear_predictors,
                        &log_risk,
                        sweep.as_ref(),
                    );
                }
            }
        }
        loglik
    }
}

impl CoxFit {
    fn evaluate(&mut self, beta: &[f64]) -> SurvivalResult<f64> {
        self.u.fill(0.0);
        self.imat.fill(0.0);
        let (data, u, imat) = (&self.data, &mut self.u, &mut self.imat);
        Ok(match &mut self.fitter {
            Fitter::Coxfit6 { workspace } => data.coxfit6(beta, workspace, u, imat),
            Fitter::Agfit4 {
                walk,
                risk_set,
                workspace,
            } => data.agfit4(beta, walk, risk_set, workspace, u, imat)?,
            Fitter::Coxexact => data.coxexact(beta, u, imat),
            Fitter::Agexact { walk } => data.agexact(beta, walk, u, imat),
        })
    }

    fn finish_inverse(&mut self) {
        chinv2(&mut self.imat);
        let nvar = self.beta.len();
        for i in 0..nvar {
            self.beta[i] *= self.scale[i];
            self.u[i] /= self.scale[i];
            self.imat[(i, i)] *= self.scale[i] * self.scale[i];
            for j in 0..i {
                self.imat[(j, i)] *= self.scale[i] * self.scale[j];
                self.imat[(i, j)] = self.imat[(j, i)];
            }
        }
    }

    fn state_is_finite(&self, loglik: f64) -> bool {
        loglik.is_finite()
            && self.u.iter().all(|value| value.is_finite())
            && self.imat.iter().all(|value| value.is_finite())
    }

    pub(crate) fn fit(&mut self) -> SurvivalResult<()> {
        let nvar = self.beta.len();
        let beta0 = self.beta.clone();
        self.iter = 0;
        self.loglik[0] = self.evaluate(&beta0)?;
        self.loglik[1] = self.loglik[0];
        if nvar == 0 && !self.iterate_empty {
            self.flag = 0;
            return Ok(());
        }

        let mut a = self.u.clone();
        self.flag = cholesky2(&mut self.imat, self.toler);
        chsolve2(&self.imat, &mut a);
        self.sctest = a.iter().zip(&self.u).map(|(ai, ui)| ai * ui).sum();

        if self.max_iter == 0 || !self.loglik[0].is_finite() {
            self.finish_inverse();
            if matches!(self.fitter, Fitter::Agexact { .. }) {
                self.flag = 0;
            }
            self.info = self
                .fitter
                .rescales()
                .map(|rescales| [self.flag, rescales, 0, 0]);
            return Ok(());
        }
        let newbeta = self.beta.iter().zip(&a).map(|(b, a)| b + a).collect();
        if matches!(self.fitter, Fitter::Agfit4 { .. }) {
            self.iterate_agfit4(newbeta, a)
        } else {
            self.iterate(newbeta, a)
        }
    }

    fn iterate(&mut self, mut newbeta: Vec<f64>, mut a: Vec<f64>) -> SurvivalResult<()> {
        let (exact, counting) = match self.fitter {
            Fitter::Coxexact => (true, false),
            Fitter::Agexact { .. } => (true, true),
            _ => (false, false),
        };
        let mut halving = 0usize;
        let mut newlk = self.loglik[1];
        for iter in 1..=self.max_iter {
            self.iter = iter;
            newlk = self.evaluate(&newbeta)?;
            self.flag = cholesky2(&mut self.imat, self.toler);
            let finite = self.state_is_finite(newlk);
            if finite
                && (1.0 - self.loglik[1] / newlk).abs() <= self.eps
                && (!exact || halving == 0)
            {
                self.loglik[1] = newlk;
                self.beta.copy_from_slice(&newbeta);
                self.finish_inverse();
                if !exact && halving > 0 {
                    self.flag = -2;
                }
                return Ok(());
            }
            if exact && iter == self.max_iter {
                break;
            }
            if !finite || newlk < self.loglik[1] {
                halving += 1;
                for (new, old) in newbeta.iter_mut().zip(&self.beta) {
                    *new = if exact {
                        (*new + old) / 2.0
                    } else {
                        (*new + halving as f64 * old) / (halving as f64 + 1.0)
                    };
                }
            } else {
                halving = 0;
                self.loglik[1] = newlk;
                self.beta.copy_from_slice(&newbeta);
                a.copy_from_slice(&self.u);
                chsolve2(&self.imat, &mut a);
                for (new, (old, step)) in newbeta.iter_mut().zip(self.beta.iter().zip(&a)) {
                    *new = old + step;
                }
            }
        }

        if exact && (counting || self.max_iter <= 1) {
            self.loglik[1] = newlk;
            self.beta.copy_from_slice(&newbeta);
        } else if self.max_iter > 1 {
            let beta = self.beta.clone();
            self.loglik[1] = self.evaluate(&beta)?;
            self.flag = cholesky2(&mut self.imat, self.toler);
        }
        if !exact {
            self.iter = self.max_iter + 1;
        }
        self.finish_inverse();
        self.flag = 1000;
        Ok(())
    }

    fn iterate_agfit4(&mut self, mut trial: Vec<f64>, mut step: Vec<f64>) -> SurvivalResult<()> {
        let rank = self.flag;
        let (mut halving, mut halvings) = (0, 0);
        let mut ran_out = false;
        let mut newlk = self.loglik[1];
        for iter in 1..=self.max_iter {
            self.iter = iter;
            newlk = self.evaluate(&trial)?;
            let infinite = self.imat.diag().iter().filter(|v| !v.is_finite()).count();
            let rank2 = cholesky2(&mut self.imat, self.toler);
            let fail = infinite + usize::from(!newlk.is_finite()) + rank.abs_diff(rank2) as usize;
            if fail == 0 && halving == 0 && (1.0 - self.loglik[1] / newlk).abs() <= self.eps {
                break;
            }
            if iter == self.max_iter {
                ran_out = true;
                if self.max_iter > 1 && (newlk - self.loglik[1]) / self.loglik[1].abs() < -self.eps
                {
                    trial.copy_from_slice(&self.beta);
                    newlk = self.evaluate(&trial)?;
                    cholesky2(&mut self.imat, self.toler);
                }
                break;
            }
            if fail > 0 || newlk < self.loglik[1] {
                halving += 1;
                halvings += 1;
                let h = f64::from(halving);
                for (new, old) in trial.iter_mut().zip(&self.beta) {
                    *new = (old * h + *new) / (h + 1.0);
                }
            } else {
                halving = 0;
                self.loglik[1] = newlk;
                step.copy_from_slice(&self.u);
                chsolve2(&self.imat, &mut step);
                self.beta.copy_from_slice(&trial);
                for (new, s) in trial.iter_mut().zip(&step) {
                    *new += s;
                }
            }
        }
        self.beta = trial;
        self.loglik[1] = newlk;
        self.finish_inverse();
        self.flag = if ran_out { 1000 } else { rank };
        self.info = self
            .fitter
            .rescales()
            .map(|rescales| [rank, rescales, halvings, i32::from(ran_out)]);
        Ok(())
    }

    pub(crate) fn results(self) -> CoxFitResults {
        CoxFitResults {
            coefficients: self.beta,
            means: self.means,
            score: self.u,
            var: self.imat,
            loglik: self.loglik,
            sctest: self.sctest,
            flag: self.flag,
            iter: self.iter,
            info: self.info,
            order: self.order,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counting_process_order_fixture() -> CoxFit {
        CoxFitBuilder::new(
            Array1::from_vec(vec![2.0, 3.0, 4.0, 2.5, 4.0, 5.0]),
            Array1::from_vec(vec![1, 1, 0, 1, 0, 1]),
            Array2::from_shape_vec(
                (6, 2),
                vec![0.2, 1.0, 0.8, 0.4, 0.5, 1.2, 1.1, 0.3, 0.7, 0.9, 1.3, 0.6],
            )
            .expect("counting-process fixture covariates should have a valid shape"),
        )
        .entry_times(Array1::from_vec(vec![0.5, 1.5, 1.5, 2.0, 0.25, 2.0]))
        .strata(Array1::from_vec(vec![0, 0, 0, 1, 1, 1]))
        .method(TieMethod::Efron)
        .max_iter(10)
        .eps(1e-9)
        .toler(1e-9)
        .build()
        .expect("counting-process fixture should initialize")
    }

    #[test]
    fn tie_method_parses_r_names() {
        assert_eq!(TieMethod::parse(None).unwrap(), TieMethod::Efron);
        assert_eq!(
            TieMethod::parse(Some("Breslow")).unwrap(),
            TieMethod::Breslow
        );
        assert_eq!(TieMethod::parse(Some("exact")).unwrap(), TieMethod::Exact);
        assert!(TieMethod::parse(Some("discrete")).is_err());
        assert_eq!(TieMethod::Efron.r_name(), "efron");
    }

    #[test]
    fn builder_rejects_length_mismatches_and_weighted_exact_fits() {
        let time = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let status = Array1::from_vec(vec![1, 0, 1]);
        let covar = Array2::from_shape_vec((3, 1), vec![0.5, 1.0, 0.3]).unwrap();
        assert!(
            CoxFitBuilder::new(time.clone(), status.clone(), covar.clone())
                .weights(Array1::from_vec(vec![1.0, 2.0]))
                .build()
                .is_err()
        );
        assert!(
            CoxFitBuilder::new(time.clone(), status.clone(), covar.clone())
                .weights(Array1::from_vec(vec![1.0, 2.0, 1.0]))
                .method(TieMethod::Exact)
                .build()
                .is_err()
        );
        assert!(
            CoxFitBuilder::new(time, status, covar)
                .initial_beta(vec![0.0, 0.0])
                .build()
                .is_err()
        );
    }

    #[test]
    fn unsorted_input_matches_sorted_input() {
        let time: Vec<f64> = vec![5.0, 1.0, 4.0, 2.0, 3.0, 6.0, 8.0, 7.0];
        let status: Vec<i32> = vec![1, 1, 0, 0, 1, 0, 0, 1];
        let x: Vec<f64> = vec![0.6, 0.5, 0.8, 1.0, 0.3, 0.4, 0.2, 0.9];
        let strata: Vec<i32> = vec![1, 0, 1, 0, 1, 0, 1, 0];
        let mut order: Vec<usize> = (0..8).collect();
        order.sort_by(|&a, &b| strata[a].cmp(&strata[b]).then(time[a].total_cmp(&time[b])));
        let fit = |idx: &[usize]| {
            let mut engine = CoxFitBuilder::new(
                Array1::from_iter(idx.iter().map(|&i| time[i])),
                Array1::from_iter(idx.iter().map(|&i| status[i])),
                Array2::from_shape_vec((8, 1), idx.iter().map(|&i| x[i]).collect()).unwrap(),
            )
            .strata(Array1::from_iter(idx.iter().map(|&i| strata[i])))
            .method(TieMethod::Efron)
            .build()
            .unwrap();
            engine.fit().unwrap();
            engine.results()
        };
        let unsorted = fit(&(0..8).collect::<Vec<_>>());
        let sorted = fit(&order);
        assert!((unsorted.coefficients[0] - sorted.coefficients[0]).abs() < 1e-12);
        assert!((unsorted.var[(0, 0)] - sorted.var[(0, 0)]).abs() < 1e-12);
        assert_eq!(unsorted.loglik, sorted.loglik);
        assert_eq!(unsorted.order, order);
    }

    #[test]
    fn exact_builder_treats_default_strata_as_one_complete_stratum() {
        let mut fit = CoxFitBuilder::new(
            Array1::from_vec(vec![1.0, 2.0, 3.0]),
            Array1::from_vec(vec![1, 1, 0]),
            Array2::from_shape_vec((3, 1), vec![0.0, 1.0, 2.0]).unwrap(),
        )
        .method(TieMethod::Exact)
        .max_iter(0)
        .build()
        .expect("default-stratum exact fit should initialize");

        fit.fit().unwrap();
        let results = fit.results();
        assert!(results.loglik[0] < 0.0);
        assert!(results.score[0].is_finite());
        assert!(results.var[(0, 0)].is_finite());
    }

    #[test]
    fn converged_coefficients_match_the_reported_log_likelihood() {
        let time = Array1::from_vec((1..=16).map(f64::from).collect());
        let status = Array1::from_vec(vec![1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0]);
        let covariates = vec![
            0.5, 1.2, 1.8, 0.3, 0.2, 2.1, 2.5, 0.8, 0.8, 1.5, 1.5, 0.5, 0.3, 1.8, 2.2, 1.1, 1.0,
            0.9, 0.7, 1.7, 2.0, 0.4, 1.2, 1.3, 0.9, 2.0, 1.6, 0.7, 0.4, 1.4, 2.1, 1.0,
        ];
        let covar = Array2::from_shape_vec((16, 2), covariates).unwrap();

        let mut fit = CoxFitBuilder::new(time.clone(), status.clone(), covar.clone())
            .max_iter(20)
            .eps(1e-5)
            .build()
            .unwrap();
        fit.fit().unwrap();
        let results = fit.results();

        let mut evaluation = CoxFitBuilder::new(time, status, covar)
            .max_iter(0)
            .initial_beta(results.coefficients)
            .build()
            .unwrap();
        evaluation.fit().unwrap();
        assert!((evaluation.results().loglik[0] - results.loglik[1]).abs() < 1e-12);
    }

    #[test]
    fn nonconverged_fit_refactors_information_at_the_last_accepted_beta() {
        let time = Array1::from_vec((1..=8).map(f64::from).collect());
        let status = Array1::from_vec(vec![1, 0, 1, 1, 0, 1, 0, 1]);
        let covar = Array2::from_shape_vec(
            (8, 2),
            vec![
                0.0, 0.2, 1.0, 0.7, 0.4, 1.2, 1.5, 0.1, 0.8, 1.0, 1.1, 0.3, 1.8, 0.9, 2.0, 0.5,
            ],
        )
        .unwrap();
        let mut fit = CoxFitBuilder::new(time.clone(), status.clone(), covar.clone())
            .max_iter(2)
            .eps(1e-12)
            .build()
            .unwrap();
        fit.fit().unwrap();
        let results = fit.results();
        assert_eq!(results.flag, 1000);
        assert_eq!(results.iter, 3);

        let mut evaluation = CoxFitBuilder::new(time, status, covar)
            .max_iter(0)
            .initial_beta(results.coefficients)
            .build()
            .unwrap();
        evaluation.fit().unwrap();
        let evaluated = evaluation.results();
        assert!((evaluated.loglik[0] - results.loglik[1]).abs() < 1e-12);
        for i in 0..2 {
            assert!((evaluated.score[i] - results.score[i]).abs() < 1e-12);
            for j in 0..2 {
                assert!((evaluated.var[(i, j)] - results.var[(i, j)]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn exact_single_iteration_keeps_the_trial_step_like_coxexact() {
        let time = Array1::from_vec(vec![
            1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 6.0, 7.0,
        ]);
        let status = Array1::from_vec(vec![1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0]);
        let covar = Array2::from_shape_vec(
            (12, 2),
            vec![
                0.5, 1.0, 1.2, 0.9, 1.8, 0.7, 0.3, 1.7, 0.2, 2.0, 2.1, 0.4, 2.5, 1.2, 0.8, 1.3,
                0.8, 0.9, 1.5, 2.0, 1.5, 1.6, 0.5, 0.7,
            ],
        )
        .unwrap();
        let mut fit = CoxFitBuilder::new(time, status, covar)
            .method(TieMethod::Exact)
            .max_iter(1)
            .build()
            .unwrap();
        fit.fit().unwrap();
        let results = fit.results();

        assert_eq!(results.iter, 1);
        assert_eq!(results.flag, 1000);
        let expected_coef = [0.349960180979692, -0.21357557725758675];
        let expected_loglik = [-13.748889870622378, -13.508141594122979];
        let expected_var = [
            [0.2913411531607994, 0.0038229400661355514],
            [0.0038229400661355514, 0.5565122484267278],
        ];
        for (actual, expected) in results.coefficients.iter().zip(&expected_coef) {
            assert!((actual - expected).abs() < 1e-8);
        }
        for (actual, expected) in results.loglik.iter().zip(&expected_loglik) {
            assert!((actual - expected).abs() < 1e-8);
        }
        for (i, row) in expected_var.iter().enumerate() {
            for (j, expected) in row.iter().enumerate() {
                assert!((results.var[(i, j)] - expected).abs() < 1e-6);
            }
        }
        assert!((results.sctest - 0.49084981706979436).abs() < 1e-8);
    }

    #[test]
    fn counting_process_tied_methods_fit_with_entry_times() {
        for method in [TieMethod::Efron, TieMethod::Exact] {
            let mut cox = CoxFitBuilder::new(
                Array1::from_vec(vec![2.0, 2.0, 3.0, 4.0, 4.0, 5.0]),
                Array1::from_vec(vec![1, 1, 0, 1, 1, 0]),
                Array2::from_shape_vec((6, 1), vec![0.0, 0.4, 0.2, 1.0, 1.4, 0.8]).unwrap(),
            )
            .entry_times(Array1::from_vec(vec![0.0, 0.5, 0.0, 1.0, 2.0, 0.0]))
            .method(method)
            .max_iter(5)
            .eps(1e-8)
            .toler(1e-8)
            .build()
            .unwrap();
            cox.fit().unwrap();
            let results = cox.results();
            assert!(results.coefficients[0].is_finite());
            assert!(results.var[(0, 0)].is_finite());
            assert!(results.loglik[1].is_finite());
        }
    }

    #[test]
    fn agfit4_walks_rows_by_decreasing_stop_and_entry_time() {
        let fit = counting_process_order_fixture();
        assert_eq!(fit.order, vec![0, 1, 2, 3, 4, 5]);
        let Fitter::Agfit4 { walk, .. } = &fit.fitter else {
            panic!("a counting-process Efron fit is agfit4's");
        };
        assert_eq!(walk.bounds, vec![(0, 3), (3, 6)]);
        let rows = |walk: &AgWalk| walk.by_stop.iter().map(|j| j.row).collect::<Vec<_>>();
        assert_eq!(rows(walk), vec![2, 1, 0, 5, 4, 3]);
        assert_eq!(
            walk.by_entry,
            vec![(1.5, 2), (1.5, 1), (0.5, 0), (2.0, 5), (2.0, 3), (0.25, 4)]
        );

        let fit = CoxFitBuilder::new(
            Array1::from_vec(vec![2.0, 3.0, 2.5, 4.0]),
            Array1::from_vec(vec![1, 0, 0, 1]),
            Array2::from_shape_vec((4, 1), vec![0.1, 0.2, 0.3, 0.4]).unwrap(),
        )
        .entry_times(Array1::from_vec(vec![0.0, 2.2, 2.0, 1.0]))
        .method(TieMethod::Breslow)
        .build()
        .unwrap();
        let Fitter::Agfit4 { walk, .. } = &fit.fitter else {
            panic!("a counting-process Breslow fit is agfit4's");
        };
        assert_eq!(rows(walk), vec![3, 0]);
        assert_eq!(walk.by_entry, vec![(1.0, 3), (0.0, 0)]);
    }

    #[test]
    fn counting_process_evaluation_is_deterministic() {
        let mut fit = counting_process_order_fixture();
        let beta = [0.2, -0.15];
        let first_loglik = fit.evaluate(&beta).unwrap();
        let first_score = fit.u.clone();
        let first_information = fit.imat.clone();
        let second_loglik = fit.evaluate(&beta).unwrap();
        assert_eq!(second_loglik, first_loglik);
        assert_eq!(fit.u, first_score);
        assert_eq!(fit.imat, first_information);
    }

    #[test]
    fn collinear_tied_efron_fit_reports_rank_and_zero_alias_variance() {
        let time = Array1::from_vec(vec![1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let status = Array1::from_vec(vec![1, 1, 1, 0, 1, 1, 0, 1, 0, 1]);
        let x1 = [0.0, 0.4, 0.8, 0.2, 1.0, 1.4, 0.6, 1.2, 1.6, 1.8];
        let x2 = [0.2, 0.16, 0.62, -0.07, 0.95, 0.61, 0.49, 0.68, 1.24, 0.97];
        let mut covariates = Vec::with_capacity(30);
        for (&first, &second) in x1.iter().zip(&x2) {
            covariates.extend_from_slice(&[first, second, first + second]);
        }
        let covar = Array2::from_shape_vec((10, 3), covariates).unwrap();
        let mut fit = CoxFitBuilder::new(time, status, covar)
            .method(TieMethod::Efron)
            .max_iter(50)
            .eps(1e-9)
            .toler(1e-12)
            .build()
            .unwrap();
        fit.fit().unwrap();
        let results = fit.results();

        assert_eq!(results.flag, 2);
        assert_eq!(results.iter, 4);
        let expected_beta = [-2.3468678070137803, 0.5775928193386433, 0.0];
        let expected_variance = [
            [3.9806704210981683, -4.116538359266848, 0.0],
            [-4.116538359266848, 6.056737323572425, 0.0],
            [0.0, 0.0, 0.0],
        ];
        for (i, expected_row) in expected_variance.iter().enumerate() {
            assert!((results.coefficients[i] - expected_beta[i]).abs() < 1e-10);
            for (j, expected) in expected_row.iter().enumerate() {
                assert!((results.var[(i, j)] - expected).abs() < 1e-10);
            }
        }
        assert!((results.loglik[0] - -11.079060882340368).abs() < 1e-12);
        assert!((results.loglik[1] - -9.002136268091796).abs() < 1e-12);
    }

    #[test]
    fn null_model_evaluates_the_log_likelihood_only() {
        let mut fit = CoxFitBuilder::new(
            Array1::from_vec(vec![1.0, 2.0, 3.0]),
            Array1::from_vec(vec![1, 1, 0]),
            Array2::zeros((3, 0)),
        )
        .build()
        .unwrap();
        fit.fit().unwrap();
        let results = fit.results();
        assert!(results.coefficients.is_empty());
        assert!((results.loglik[0] - (-3.0_f64.ln() - 2.0_f64.ln())).abs() < 1e-12);
        assert_eq!(results.iter, 0);
    }

    fn counting_builder(
        time: &[f64],
        entry: &[f64],
        status: &[i32],
        x: &[f64],
    ) -> CoxFitBuilder<'static> {
        CoxFitBuilder::new(
            Array1::from_vec(time.to_vec()),
            Array1::from_vec(status.to_vec()),
            Array2::from_shape_vec((time.len(), 2), x.to_vec()).unwrap(),
        )
        .entry_times(Array1::from_vec(entry.to_vec()))
    }

    const CASE_1520_TIME: [f64; 11] =
        [15.0, 4.0, 25.0, 8.0, 18.0, 6.0, 9.0, 14.0, 11.0, 64.0, 19.0];
    const CASE_1520_ENTRY: [f64; 11] = [9.0, 2.0, 5.0, 1.0, 14.0, 3.0, 7.0, 6.0, 3.0, 39.0, 2.0];
    const CASE_1520_STATUS: [i32; 11] = [1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1];
    const CASE_1520_X: [f64; 22] = [
        -3.397587783734524,
        -1.2399609396099633,
        -4.001456275604981,
        -0.9612195837228918,
        1.2485501179741572,
        -0.36802848351666784,
        -1.922243349085923,
        -0.29505277170923994,
        -0.6191833991904704,
        -0.432759419947449,
        0.9541844726560894,
        3.636570321763567,
        0.9722226187833938,
        -1.5241526403027048,
        -2.083451024212451,
        1.3906982107759198,
        -0.557594058080056,
        1.1836246992905952,
        -6.582305367737362,
        2.3943458650099303,
        0.9175209607015593,
        -1.2770581196683075,
    ];

    fn case_1520() -> CoxFitBuilder<'static> {
        counting_builder(
            &CASE_1520_TIME,
            &CASE_1520_ENTRY,
            &CASE_1520_STATUS,
            &CASE_1520_X,
        )
    }

    #[test]
    fn agfit4_keeps_full_precision_when_risk_scores_span_many_magnitudes() {
        let init = vec![-0.10734736591853931, 0.5817618903234776];
        for method in [TieMethod::Efron, TieMethod::Breslow] {
            let mut fit = case_1520()
                .method(method)
                .initial_beta(init.clone())
                .build()
                .unwrap();
            fit.fit().unwrap();
            let results = fit.results();
            assert_eq!(results.iter, 7);
            assert_eq!(results.flag, 2);
            assert_eq!(results.info, Some([2, 0, 0, 0]));
            for (actual, expected) in results
                .coefficients
                .iter()
                .zip([-2.7295106722, 2.39104660699])
            {
                assert!((actual - expected).abs() < 1e-9, "{actual} vs {expected}");
            }
            assert!((results.loglik[0] - -6.73608164457).abs() < 1e-10);
            assert!((results.loglik[1] - -2.02753429303).abs() < 1e-10);
        }
        let mut at_r = case_1520()
            .method(TieMethod::Efron)
            .initial_beta(vec![-2.729510672, 2.391046607])
            .max_iter(0)
            .build()
            .unwrap();
        at_r.fit().unwrap();
        assert!((at_r.results().loglik[0] - -2.02753429303384).abs() < 1e-12);
    }

    #[test]
    fn agfit4_recentres_the_risk_scores_so_offsets_cancel() {
        let mut fit = case_1520()
            .method(TieMethod::Efron)
            .offset(Array1::from_elem(11, -750.0))
            .build()
            .unwrap();
        fit.fit().unwrap();
        let results = fit.results();
        assert_eq!(results.iter, 8);
        assert_eq!(results.info, Some([2, 9, 0, 0]));
        for (actual, expected) in results
            .coefficients
            .iter()
            .zip([-2.72951067339457, 2.39104660779839])
        {
            assert!((actual - expected).abs() < 1e-11, "{actual} vs {expected}");
        }
        assert!((results.loglik[0] - -7.78322401633604).abs() < 1e-11);
        assert!((results.loglik[1] - -2.02753429303382).abs() < 1e-11);
    }

    #[test]
    fn agfit4_never_converges_while_step_halving() {
        let time = [43.0, 7.0, 2.0, 1.0, 13.0, 3.0, 41.0, 4.0, 10.0];
        let entry = [28.0, 6.0, 1.0, 0.0, 4.0, 0.0, 31.0, 1.0, 5.0];
        let x = [
            0.055792698117579004,
            -1.7304770998879826,
            -1.3617180976588907,
            -0.9673886866286651,
            0.8665565328654526,
            0.9626229915832482,
            0.25602914821193906,
            -0.9861502050896039,
            -0.3219648826811489,
            0.2535879462914172,
            3.191390489555803,
            2.1186597213685254,
            -0.6752767149783483,
            -3.530622409131793,
            1.538739604857286,
            1.4570505303916683,
            0.8826048048813887,
            0.8028742413755462,
        ];
        let mut fit = counting_builder(&time, &entry, &[1; 9], &x)
            .method(TieMethod::Efron)
            .initial_beta(vec![-1.7291049186754255, -1.9022957381326357])
            .build()
            .unwrap();
        fit.fit().unwrap();
        let results = fit.results();
        assert_eq!(results.iter, 20);
        assert_eq!(results.flag, 1000);
        assert_eq!(results.info, Some([2, 26, 2, 1]));
        assert!((results.loglik[0] - -7.44594093298).abs() < 1e-10);
        assert!(results.loglik[1] > -1e-5 && results.loglik[1] < 0.0);
        assert!(results.coefficients[0] > 100.0 && results.coefficients[1] < -200.0);
    }

    #[test]
    fn agfit4_stops_on_an_overflow_of_the_risk_scores_like_r() {
        let time = [
            4.0, 9.0, 3.0, 18.0, 1.0, 13.0, 17.0, 3.0, 19.0, 7.0, 19.0, 16.0, 1.0, 4.0, 28.0, 2.0,
            9.0, 9.0, 10.0, 4.0, 30.0, 2.0, 11.0, 6.0, 18.0, 2.0, 1.0, 9.0, 1.0, 7.0, 3.0, 7.0,
            29.0, 30.0, 6.0,
        ];
        let entry = [
            0.0, 3.0, 0.0, 0.0, 0.0, 6.0, 14.0, 2.0, 7.0, 3.0, 12.0, 8.0, 0.0, 2.0, 19.0, 1.0, 1.0,
            7.0, 1.0, 0.0, 24.0, 0.0, 1.0, 3.0, 10.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 5.0, 9.0, 14.0,
            2.0,
        ];
        let status = [
            0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1,
            1, 1, 0, 0, 1, 1,
        ];
        let x = [
            3.6165533269227357,
            -0.4879961376492757,
            -0.07374622784398623,
            -3.4507779043965923,
            1.6358656834944607,
            -0.8598919210443141,
            -1.628034953476259,
            3.044605832130217,
            -0.1381907769240786,
            -2.290022336297825,
            -5.169547312611223,
            -1.2426684167216626,
            3.3797074865680248,
            0.6998353670379976,
            -0.9738348201398073,
            -1.4788787564880854,
            -1.1408907245660664,
            -2.449214977809486,
            2.977876199920989,
            -0.5818949605748973,
            0.3239725741127991,
            4.027702794420345,
            4.526175051724141,
            0.4359046589960573,
            -0.843288251132816,
            4.678555461786062,
            0.2663470996748524,
            1.292766192793381,
            2.5523899200933173,
            -0.7906935015141873,
            -3.443563059344763,
            1.9884475813699718,
            2.9034185242739685,
            -1.4551660130081876,
            -3.6622036738115136,
            -2.4905286981434718,
            -3.01730333128785,
            1.214847903113503,
            -3.2548423663121304,
            1.2155411367063176,
            3.999558195625989,
            1.0942043157770942,
            -3.4069257920971605,
            -4.734540598859402,
            -6.436541308269048,
            0.19070655020480456,
            0.6682351070805835,
            3.5491378111610317,
            0.9147200886960943,
            -6.385859270136145,
            -1.1551436516541982,
            1.6647006754981148,
            -0.22948718455017655,
            -1.0099375772708195,
            -0.15953077748546501,
            -0.42787448803560046,
            1.2554503602389138,
            -0.04548069174472863,
            0.7710867253472405,
            -2.8163031265829344,
            -2.178341021716092,
            2.5274301278230458,
            -0.015919602663027263,
            -4.6923141276901745,
            -0.018512404298677402,
            4.250801466919925,
            -0.8491604697861556,
            -1.1548651559308794,
            2.5756076923351796,
            2.5733307079845056,
        ];
        for method in [TieMethod::Efron, TieMethod::Breslow] {
            let mut fit = counting_builder(&time, &entry, &status, &x)
                .method(method)
                .initial_beta(vec![-7.291479784304963, 0.7249413356562676])
                .build()
                .unwrap();
            let error = fit.fit().unwrap_err();
            assert_eq!(error.to_string(), "exp overflow due to covariates");
        }
    }

    fn split_data() -> CoxFitBuilder<'static> {
        let (mut time, mut entry, mut status, mut z) = (vec![], vec![], vec![], vec![]);
        for i in 0..120 {
            let x = ((i * 37) % 101) as f64 / 50.0;
            let last = 1 + (i * 53) % 97;
            for t in 1..=last {
                entry.push(f64::from(t - 1));
                time.push(f64::from(t));
                status.push(i32::from(i % 3 != 0 && t == last));
                z.push(x * f64::from(t - 1) / 5.0);
            }
        }
        let n = time.len();
        CoxFitBuilder::new(
            Array1::from_vec(time),
            Array1::from_vec(status),
            Array2::from_shape_vec((n, 1), z).unwrap(),
        )
        .entry_times(Array1::from_vec(entry))
    }

    #[test]
    fn agfit4_log_likelihood_of_survsplit_data_matches_r() {
        let expected = [
            (0.5, -478.751116295908, -478.888803621125),
            (1.0, -743.829243873272, -743.94983459056),
            (2.0, -1321.85189636427, -1321.94656960294),
        ];
        for (beta, efron, breslow) in expected {
            for (method, value) in [(TieMethod::Efron, efron), (TieMethod::Breslow, breslow)] {
                for offset in [0.0, -750.0] {
                    let builder = split_data();
                    let n = builder.time.len();
                    let mut fit = builder
                        .method(method)
                        .initial_beta(vec![beta])
                        .offset(Array1::from_elem(n, offset))
                        .max_iter(0)
                        .build()
                        .unwrap();
                    fit.fit().unwrap();
                    let loglik = fit.results().loglik[0];
                    assert!(
                        (loglik - value).abs() < 1e-9,
                        "{method:?} beta {beta} offset {offset}: {loglik}"
                    );
                }
            }
        }
    }

    #[test]
    fn parallel_radix_sort_matches_serial_and_is_stable() {
        let n = 20_000usize;
        let mut serial: Vec<(u64, u32)> = (0..n)
            .map(|i| {
                let t = ((i.wrapping_mul(2654435761) % 300) as f64) * 0.25 - 10.0;
                (total_order_key(t), i as u32)
            })
            .collect();
        let mut parallel = serial.clone();
        sort_rows_by_u64_key(&mut serial);
        parallel_sort_rows_by_u64_key(&mut parallel);
        assert_eq!(parallel, serial);
    }

    fn assert_eval_matches(
        actual: (f64, &[f64], &Array2<f64>),
        expected: (f64, &[f64], &Array2<f64>),
        tol: f64,
        label: &str,
    ) {
        let ((actual_ll, actual_u, actual_imat), (ref_ll, ref_u, ref_imat)) = (actual, expected);
        assert!(
            actual_ll.is_finite() && (actual_ll - ref_ll).abs() <= tol * ref_ll.abs().max(1.0),
            "{label} ll: {actual_ll:e} vs {ref_ll:e}"
        );
        for j in 0..ref_u.len() {
            assert!(
                actual_u[j].is_finite()
                    && (actual_u[j] - ref_u[j]).abs() <= tol * ref_u[j].abs().max(1.0),
                "{label} u[{j}]: {:e} vs {:e}",
                actual_u[j],
                ref_u[j]
            );
            for k in j..ref_u.len() {
                let scale = (ref_imat[(j, j)] * ref_imat[(k, k)]).sqrt().max(1.0);
                assert!(
                    actual_imat[(j, k)].is_finite()
                        && (actual_imat[(j, k)] - ref_imat[(j, k)]).abs() <= tol * scale,
                    "{label} imat[{j},{k}]: {:e} vs {:e}",
                    actual_imat[(j, k)],
                    ref_imat[(j, k)]
                );
            }
        }
    }

    #[test]
    fn large_single_stratum_parallel_coxfit6_matches_serial_sweep() {
        let n = 16_384usize;
        let time: Vec<f64> = (0..n).map(|i| ((i % 200) + 1) as f64 * 0.5).collect();
        let status: Vec<i32> = (0..n).map(|i| i32::from(i % 3 != 0)).collect();
        let weights: Vec<f64> = (0..n).map(|i| 0.5 + (i % 5) as f64 * 0.25).collect();
        for nvar in [3usize, 10usize] {
            let covar =
                Array2::from_shape_fn((n, nvar), |(i, j)| ((i * (j + 3)) % 29) as f64 * 0.05 - 0.7);
            let mut fit = CoxFitBuilder::new(
                Array1::from_vec(time.clone()),
                Array1::from_vec(status.clone()),
                covar,
            )
            .weights(Array1::from_vec(weights.clone()))
            .method(TieMethod::Efron)
            .build()
            .unwrap();
            let beta: Vec<f64> = (0..nvar)
                .map(|j| 0.15 * if j % 2 == 0 { 1.0 } else { -1.0 })
                .collect();
            let actual_ll = fit.evaluate(&beta).unwrap();
            let mut eta = vec![0.0; n];
            fit.data.fill_linear_predictors(&beta, &mut eta);
            let (mut risk_set, mut tied) = (
                RiskSetSums::zeros(nvar, true),
                RiskSetSums::zeros(nvar, true),
            );
            let (mut ref_ll, mut ref_u, mut ref_imat) =
                (0.0, vec![0.0; nvar], Array2::zeros((nvar, nvar)));
            fit.data
                .coxfit6_stratum(
                    0,
                    n,
                    &eta,
                    false,
                    &mut risk_set,
                    &mut tied,
                    &mut ref_ll,
                    &mut ref_u,
                    &mut ref_imat,
                )
                .unwrap();
            assert_eval_matches(
                (actual_ll, &fit.u, &fit.imat),
                (ref_ll, &ref_u, &ref_imat),
                1e-10,
                &format!("coxfit6 nvar={nvar}"),
            );
        }
    }

    #[test]
    fn large_single_stratum_parallel_agfit4_matches_serial_walk() {
        let n = 16_384usize;
        let nvar = 4usize;
        let time: Vec<f64> = (0..n).map(|i| ((i % 250) + 1) as f64 * 0.5).collect();
        let entry: Vec<f64> = time
            .iter()
            .enumerate()
            .map(|(i, &t)| (t - ((i % 7) as f64 * 0.25 + 0.1)).max(0.0).min(t - 0.05))
            .collect();
        let status: Vec<i32> = (0..n).map(|i| i32::from(i % 4 != 0)).collect();
        let covar =
            Array2::from_shape_fn((n, nvar), |(i, j)| ((i * (j + 5)) % 23) as f64 * 0.04 - 0.4);
        let mut fit = CoxFitBuilder::new(Array1::from_vec(time), Array1::from_vec(status), covar)
            .entry_times(Array1::from_vec(entry))
            .method(TieMethod::Efron)
            .build()
            .unwrap();
        let beta = [0.2, -0.15, 0.1, -0.05];
        let actual_ll = fit.evaluate(&beta).unwrap();
        let Fitter::Agfit4 { walk, .. } = &fit.fitter else {
            panic!("expected Agfit4");
        };
        let mut eta = vec![0.0; n];
        fit.data.fill_linear_predictors(&beta, &mut eta);
        let risk: Vec<f64> = eta
            .iter()
            .zip(fit.data.weights.iter())
            .map(|(&e, &w)| e.exp() * w)
            .collect();
        let (mut sums, mut tied) = (
            RiskSetSums::zeros(nvar, true),
            RiskSetSums::zeros(nvar, true),
        );
        let (mut ref_u, mut ref_imat) = (vec![0.0; nvar], Array2::zeros((nvar, nvar)));
        let centred = CentredAtZero {
            sums: &mut sums,
            risk: &risk,
            weights: &fit.data.weights,
        };
        let ref_ll = fit
            .data
            .agfit4_walk(walk, &eta, centred, &mut tied, &mut ref_u, &mut ref_imat)
            .unwrap();
        assert_eval_matches(
            (actual_ll, &fit.u, &fit.imat),
            (ref_ll, &ref_u, &ref_imat),
            1e-10,
            "agfit4",
        );
    }

    #[test]
    fn death_time_update_fast_handles_extreme_weights_and_offsets_at_large_n() {
        let assert_matches_log_ref = |mut fit: CoxFit, beta: &[f64], label: &str| {
            let nvar = beta.len();
            let actual_ll = fit.evaluate(beta).unwrap();
            let (actual_u, actual_imat) = (fit.u.clone(), fit.imat.clone());
            let (mut ref_u, mut ref_imat) = (vec![0.0; nvar], Array2::zeros((nvar, nvar)));
            let ref_ll = match &fit.fitter {
                Fitter::Coxfit6 { .. } => fit.data.coxfit6_log(beta, &mut ref_u, &mut ref_imat),
                Fitter::Agfit4 { walk, .. } => fit
                    .data
                    .agfit4_scales(beta, walk, &mut ref_u, &mut ref_imat)
                    .unwrap(),
                _ => unreachable!(),
            };
            assert!(
                actual_ll.is_finite() && (actual_ll - ref_ll).abs() <= 1e-9 * ref_ll.abs(),
                "{label} ll: {actual_ll:e} vs {ref_ll:e}"
            );
            for j in 0..nvar {
                assert!(
                    actual_u[j].is_finite()
                        && (actual_u[j] - ref_u[j]).abs() <= 1e-9 * ref_u[j].abs().max(1e-300),
                    "{label} u[{j}]: {:e} vs {:e}",
                    actual_u[j],
                    ref_u[j]
                );
                for k in j..nvar {
                    let scale = ref_imat[(j, j)].sqrt() * ref_imat[(k, k)].sqrt();
                    assert!(
                        actual_imat[(j, k)].is_finite()
                            && scale > 0.0
                            && actual_imat[(j, j)] > 0.0
                            && (actual_imat[(j, k)] - ref_imat[(j, k)]).abs() <= 1e-9 * scale,
                        "{label} imat[{j},{k}]: {:e} vs {:e}",
                        actual_imat[(j, k)],
                        ref_imat[(j, k)]
                    );
                }
            }
        };

        let make_case =
            |n: usize, status_fn: fn(usize) -> i32, w: Vec<f64>, o: Vec<f64>, counting: bool| {
                let time: Vec<f64> = (1..=n).map(|i| i as f64).collect();
                let status: Vec<i32> = (0..n).map(status_fn).collect();
                let covar = Array2::from_shape_fn((n, 2), |(i, j)| {
                    ((i * (j + 3)) % 17) as f64 * 0.05 - 0.4
                });
                let mut b = CoxFitBuilder::new(
                    Array1::from_vec(time.clone()),
                    Array1::from_vec(status),
                    covar,
                )
                .weights(Array1::from_vec(w))
                .offset(Array1::from_vec(o))
                .method(TieMethod::Efron);
                if counting {
                    b = b.entry_times(Array1::from_vec(
                        time.iter().map(|&t| (t - 25.0).max(0.0)).collect(),
                    ));
                }
                b.build().unwrap()
            };

        // Case 1: overflow -> NaN without guard (w = 1e250, offset = -715).
        assert_matches_log_ref(
            make_case(
                512,
                |i| i32::from(i % 2 == 1),
                vec![1e250; 512],
                vec![-715.0; 512],
                false,
            ),
            &[0.2, -0.15],
            "overflow",
        );
        // Case 2: uniform underflow (w = 1e-250, offset = +700).
        assert_matches_log_ref(
            make_case(
                1024,
                |i| i32::from(i % 3 != 0),
                vec![1e-250; 1024],
                vec![700.0; 1024],
                false,
            ),
            &[0.1, -0.2],
            "uniform_underflow",
        );
        // Case 3: heterogeneous underflow in both coxfit6 and agfit4.
        for counting in [false, true] {
            let (w, o): (Vec<f64>, Vec<f64>) = (0..512)
                .map(|i| match (counting, i % 2 == 0) {
                    (true, true) => (1e-250, 100.0),
                    (true, false) => (1e10, 190.0),
                    (false, true) => (1e-250, 500.0),
                    (false, false) => (1e-100, 400.0),
                })
                .unzip();
            assert_matches_log_ref(
                make_case(512, |i| i32::from(i % 2 == 0), w, o, counting),
                &[0.15, -0.1],
                if counting {
                    "het_agfit4"
                } else {
                    "het_coxfit6"
                },
            );
        }
    }

    #[test]
    fn covariate_anchor_needed_handles_subnormal_beta_with_infinite_x() {
        let x_inf = Array2::from_shape_vec((2, 1), vec![1.0, f64::INFINITY]).unwrap();
        let x_fin = Array2::from_shape_vec((2, 1), vec![1.0, -2.0]).unwrap();
        let subnormal_beta = [1e-310];
        assert!(predictors::covariate_anchor_needed(
            x_inf.view(),
            &subnormal_beta
        ));
        assert!(!predictors::covariate_anchor_needed(
            x_fin.view(),
            &subnormal_beta
        ));
    }
}

#[cfg(test)]
mod workspace_tests;

#[cfg(test)]
mod tied_sums_tests;

#[cfg(test)]
mod scaling_tests;
