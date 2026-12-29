#[cfg(test)]
use ndarray::Array2;
use ndarray::ArrayView2;
#[cfg(feature = "python")]
use pyo3::prelude::*;
use rayon::prelude::*;
use std::mem::MaybeUninit;

use super::{SurvfitAJResult, SurvfitKMResult};
use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::expm::{exp_and_neg_expm1, survexpm_flat};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatMatrix, IntVec};
use crate::internal::validation::{validate_finite, validate_length};

const PARALLEL_STEP_THRESHOLD: usize = 4096;
const PARALLEL_MAX_STATES: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurvfitMatrixMethod {
    Discrete,
    MatrixExponential,
}

impl SurvfitMatrixMethod {
    pub fn parse(method: &str) -> SurvivalResult<Self> {
        match method {
            "discrete" => Ok(Self::Discrete),
            "matexp" => Ok(Self::MatrixExponential),
            _ => Err(SurvivalError::invalid_input(
                "method must be 'discrete' or 'matexp'",
            )),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SurvfitMatrixTransition<'a> {
    pub from: usize,
    pub to: usize,
    pub curves: &'a [SurvfitKMResult],
}

fn range_slice_valid(curve: &SurvfitKMResult, r_start: usize, s: usize, e: usize) -> bool {
    let (t, r, ev, h) = (&curve.time, &curve.n_risk, &curve.n_event, &curve.cumhaz);
    let mut prev_t = if s == r_start {
        f64::NEG_INFINITY
    } else {
        t[s - 1]
    };
    let mut prev_h = if s == r_start { 0.0_f64 } else { h[s - 1] };
    for i in s..e {
        let (ti, ri, ei, hi) = (t[i], r[i], ev[i], h[i]);
        if !(ti.is_finite()
            && ri.is_finite()
            && ri >= 0.0
            && ei.is_finite()
            && ei >= 0.0
            && hi.is_finite()
            && hi >= 0.0
            && (i == r_start || (ti > prev_t && hi >= prev_h)))
        {
            return false;
        }
        prev_t = ti;
        prev_h = hi;
    }
    true
}

fn validate_curve_exact(
    curve: &SurvfitKMResult,
    groups: usize,
    has_strata: bool,
) -> SurvivalResult<()> {
    let invalid = SurvivalError::invalid_input;
    if curve.n_curves() != groups || curve.strata.is_some() != has_strata {
        return Err(invalid("all curves must be of the same dimension"));
    }
    validate_length(groups, curve.n.len(), "curve sample sizes")?;
    for (name, values) in [
        ("n_risk", &curve.n_risk),
        ("n_event", &curve.n_event),
        ("cumhaz", &curve.cumhaz),
    ] {
        validate_length(curve.time.len(), values.len(), name)?;
        validate_finite(values, name)?;
        if values.iter().any(|&v| v < 0.0) {
            return Err(invalid(&format!("{name} must be nonnegative")));
        }
    }
    validate_finite(&curve.time, "time")?;
    if let Some(sizes) = &curve.strata
        && sizes.iter().try_fold(0usize, |sum, n| sum.checked_add(*n)) != Some(curve.time.len())
    {
        return Err(invalid("strata sizes must sum to the number of times"));
    }
    for range in curve.curve_ranges() {
        if curve.time[range.clone()].windows(2).any(|w| w[0] >= w[1]) {
            return Err(invalid("times must be strictly increasing within a curve"));
        }
        if curve.cumhaz[range].windows(2).any(|w| w[0] > w[1]) {
            return Err(invalid("cumulative hazards must be nondecreasing"));
        }
    }
    Ok(())
}

fn validate_all_curves(
    transitions: &[SurvfitMatrixTransition<'_>],
    groups: usize,
    has_strata: bool,
) -> SurvivalResult<()> {
    let all_curves: Vec<&SurvfitKMResult> =
        transitions.iter().flat_map(|t| t.curves.iter()).collect();
    let meta_ok = all_curves.iter().all(|c| {
        let len = c.time.len();
        c.n_curves() == groups
            && c.strata.is_some() == has_strata
            && c.n.len() == groups
            && c.n_risk.len() == len
            && c.n_event.len() == len
            && c.cumhaz.len() == len
            && c.strata.as_ref().is_none_or(|sizes| {
                sizes.iter().try_fold(0usize, |sum, n| sum.checked_add(*n)) == Some(len)
            })
    });
    let total_len: usize = all_curves.iter().map(|c| c.time.len()).sum();
    let all_valid = if !meta_ok {
        false
    } else if total_len >= 16_384 && rayon::current_num_threads() > 1 {
        let chunk = (total_len / (rayon::current_num_threads() * 2)).max(4096);
        let mut tasks = Vec::new();
        for &curve in &all_curves {
            for range in curve.curve_ranges() {
                let mut s = range.start;
                while s < range.end {
                    let e = (s + chunk).min(range.end);
                    tasks.push((curve, range.start, s, e));
                    s = e;
                }
            }
        }
        tasks
            .into_par_iter()
            .all(|(curve, r_start, s, e)| range_slice_valid(curve, r_start, s, e))
    } else {
        all_curves.iter().all(|curve| {
            curve
                .curve_ranges()
                .into_iter()
                .all(|r| range_slice_valid(curve, r.start, r.start, r.end))
        })
    };
    if !all_valid {
        for curve in all_curves {
            validate_curve_exact(curve, groups, has_strata)?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct TransView<'a> {
    time: &'a [f64],
    n_risk: &'a [f64],
    n_event: &'a [f64],
    cumhaz: &'a [f64],
    from: usize,
    to: usize,
}

#[inline(always)]
fn vec_copy(s: &[f64]) -> Vec<f64> {
    match s {
        [a] => vec![*a],
        [a, b] => vec![*a, *b],
        [a, b, c] => vec![*a, *b, *c],
        _ => s.to_vec(),
    }
}

#[inline(always)]
fn vec_zeros(n: usize) -> Vec<f64> {
    match n {
        1 => vec![0.0],
        2 => vec![0.0, 0.0],
        3 => vec![0.0, 0.0, 0.0],
        _ => vec![0.0; n],
    }
}

fn merge_event_times_k<const K: usize>(
    views: &[TransView<'_>],
    starts: &[usize],
    ends: &[usize],
    total_upper: usize,
) -> Vec<f64> {
    let mut cursors = [0usize; K];
    let mut end_arr = [0usize; K];
    let mut next_time = [f64::INFINITY; K];
    let mut active = 0usize;
    for k in 0..K {
        let v = &views[k];
        let (mut idx, end) = (starts[k], ends[k]);
        while idx < end && v.n_event[idx] <= 0.0 {
            idx += 1;
        }
        cursors[k] = idx;
        end_arr[k] = end;
        if idx < end {
            next_time[k] = v.time[idx];
            active += 1;
        }
    }
    let mut times = Vec::with_capacity(total_upper);
    while active > 0 {
        let mut min_t = next_time[0];
        for &t in &next_time[1..] {
            min_t = min_t.min(t);
        }
        times.push(min_t);
        for k in 0..K {
            if next_time[k] == min_t {
                let v = &views[k];
                let (mut idx, end) = (cursors[k] + 1, end_arr[k]);
                while idx < end && v.n_event[idx] <= 0.0 {
                    idx += 1;
                }
                cursors[k] = idx;
                if idx < end {
                    next_time[k] = v.time[idx];
                } else {
                    next_time[k] = f64::INFINITY;
                    active -= 1;
                }
            }
        }
    }
    times
}

/// K-way merge of already-sorted event times across transition sub-ranges `[starts[k]..ends[k])`,
/// deduplicated.
fn merge_event_times_subranges(
    views: &[TransView<'_>],
    starts: &[usize],
    ends: &[usize],
) -> Vec<f64> {
    let nt = views.len();
    let total_upper: usize = starts.iter().zip(ends).map(|(&s, &e)| e - s).sum();
    if total_upper == 0 {
        return Vec::new();
    }
    match nt {
        1 => return merge_event_times_k::<1>(views, starts, ends, total_upper),
        2 => return merge_event_times_k::<2>(views, starts, ends, total_upper),
        3 => return merge_event_times_k::<3>(views, starts, ends, total_upper),
        4 => return merge_event_times_k::<4>(views, starts, ends, total_upper),
        _ => {}
    }
    if nt > 16 {
        let mut times = Vec::with_capacity(total_upper);
        for (k, v) in views.iter().enumerate() {
            for i in starts[k]..ends[k] {
                if v.n_event[i] > 0.0 {
                    times.push(v.time[i]);
                }
            }
        }
        times.sort_by(f64::total_cmp);
        times.dedup();
        return times;
    }

    let mut cursors = [0usize; 16];
    let mut end_arr = [0usize; 16];
    let mut next_time = [f64::INFINITY; 16];
    let mut active = 0usize;
    for (k, v) in views.iter().enumerate() {
        let (mut idx, end) = (starts[k], ends[k]);
        while idx < end && v.n_event[idx] <= 0.0 {
            idx += 1;
        }
        cursors[k] = idx;
        end_arr[k] = end;
        if idx < end {
            next_time[k] = v.time[idx];
            active += 1;
        }
    }
    let mut times = Vec::with_capacity(total_upper);
    while active > 0 {
        let mut min_t = f64::INFINITY;
        for &t in &next_time[..nt] {
            min_t = min_t.min(t);
        }
        times.push(min_t);
        for (k, v) in views.iter().enumerate() {
            if next_time[k] == min_t {
                let (mut idx, end) = (cursors[k] + 1, end_arr[k]);
                while idx < end && v.n_event[idx] <= 0.0 {
                    idx += 1;
                }
                cursors[k] = idx;
                if idx < end {
                    next_time[k] = v.time[idx];
                } else {
                    next_time[k] = f64::INFINITY;
                    active -= 1;
                }
            }
        }
    }
    times
}

/// Parallel disjoint-interval K-way merge of active event times from `init_cursor[k]..views[k].time.len()`.
fn merge_active_times_parallel(views: &[TransView<'_>], init_cursor: &[usize]) -> Vec<Vec<f64>> {
    let nt = views.len();
    let mut pivot_k = 0usize;
    let mut pivot_len = 0usize;
    let mut total_rem = 0usize;
    for (k, v) in views.iter().enumerate() {
        let len = v.time.len().saturating_sub(init_cursor[k]);
        total_rem += len;
        if len > pivot_len {
            pivot_len = len;
            pivot_k = k;
        }
    }
    if total_rem == 0 {
        return Vec::new();
    }
    let target_chunks = (rayon::current_num_threads().max(1) * 3).min((total_rem / 4096).max(1));
    if target_chunks <= 1 || pivot_len < 2 {
        let ends: Vec<usize> = views.iter().map(|v| v.time.len()).collect();
        let merged = merge_event_times_subranges(views, init_cursor, &ends);
        return if merged.is_empty() {
            Vec::new()
        } else {
            vec![merged]
        };
    }

    let pivot_times = &views[pivot_k].time[init_cursor[pivot_k]..];
    let mut pivots = Vec::with_capacity(target_chunks - 1);
    for c in 1..target_chunks {
        let t = pivot_times[c * pivot_len / target_chunks];
        if pivots.last() != Some(&t) {
            pivots.push(t);
        }
    }
    let n_intervals = pivots.len() + 1;
    let mut chunks: Vec<Vec<f64>> = (0..n_intervals)
        .into_par_iter()
        .map(|c| {
            let mut starts = vec![0usize; nt];
            let mut ends = vec![0usize; nt];
            for (k, v) in views.iter().enumerate() {
                let base = init_cursor[k];
                let slice = &v.time[base..];
                starts[k] = if c == 0 {
                    base
                } else {
                    base + slice.partition_point(|&tv| tv < pivots[c - 1])
                };
                ends[k] = if c + 1 == n_intervals {
                    v.time.len()
                } else {
                    base + slice.partition_point(|&tv| tv < pivots[c])
                };
            }
            merge_event_times_subranges(views, &starts, &ends)
        })
        .collect();
    chunks.retain(|c| !c.is_empty());
    chunks
}

#[derive(Clone, Copy)]
enum StepOp {
    Identity,
    Single {
        from: u32,
        to: u32,
        stay: f64,
        move_prob: f64,
    },
    Dense(usize),
}

#[inline]
fn apply_step_to_prob(
    prob: &mut [f64],
    next: &mut [f64],
    op: StepOp,
    dense_mats: &[f64],
    ns: usize,
) {
    match op {
        StepOp::Identity => {}
        StepOp::Single {
            from,
            to,
            stay,
            move_prob,
        } => {
            let (f, t) = (from as usize, to as usize);
            let pf = prob[f];
            prob[f] = pf * stay;
            prob[t] += pf * move_prob;
        }
        StepOp::Dense(offset) => {
            let mat = &dense_mats[offset..offset + ns * ns];
            next.fill(0.0);
            for (i, &pi) in prob.iter().enumerate() {
                if pi != 0.0 {
                    for (dst, &mij) in next.iter_mut().zip(&mat[i * ns..(i + 1) * ns]) {
                        *dst += pi * mij;
                    }
                }
            }
            prob.copy_from_slice(next);
        }
    }
}

#[inline]
fn apply_step_to_matrix(
    acc: &mut [f64],
    tmp: &mut [f64],
    op: StepOp,
    dense_mats: &[f64],
    ns: usize,
) {
    match op {
        StepOp::Identity => {}
        StepOp::Single {
            from,
            to,
            stay,
            move_prob,
        } => {
            let (f, t) = (from as usize, to as usize);
            if ns == 3 {
                for base in [0usize, 3, 6] {
                    let a = acc[base + f];
                    acc[base + t] += a * move_prob;
                    acc[base + f] = a * stay;
                }
            } else {
                for r in 0..ns {
                    let base = r * ns;
                    let a = acc[base + f];
                    acc[base + t] += a * move_prob;
                    acc[base + f] = a * stay;
                }
            }
        }
        StepOp::Dense(offset) => {
            let mat = &dense_mats[offset..offset + ns * ns];
            tmp.fill(0.0);
            for i in 0..ns {
                let a_row = &acc[i * ns..(i + 1) * ns];
                let t_row = &mut tmp[i * ns..(i + 1) * ns];
                for (k, &aik) in a_row.iter().enumerate() {
                    if aik != 0.0 {
                        for (dst, &mkj) in t_row.iter_mut().zip(&mat[k * ns..(k + 1) * ns]) {
                            *dst += aik * mkj;
                        }
                    }
                }
            }
            acc.copy_from_slice(tmp);
        }
    }
}

#[inline(always)]
fn advance_step(
    time: f64,
    views: &[TransView<'_>],
    ns: usize,
    method: SurvfitMatrixMethod,
    cursor: &mut [usize],
    previous: &mut [f64],
    risk_buf: &mut [f64],
    events_buf: &mut [f64],
    te_buf: &mut [f64],
    hz_buf: &mut [f64],
    departure: &mut [f64],
    q_flat: &mut [f64],
    e_flat: &mut [f64],
    dense_mats: &mut Vec<f64>,
) -> SurvivalResult<StepOp> {
    for x in risk_buf.iter_mut() {
        *x = 0.0;
    }
    for x in events_buf.iter_mut() {
        *x = 0.0;
    }
    let mut jump_count = 0usize;
    let (mut single_from, mut single_to, mut single_jump) = (0usize, 0usize, 0.0);
    let mut filled_q = false;

    for (k, v) in views.iter().enumerate() {
        let mut cur = cursor[k];
        let len = v.time.len();
        while cur < len && v.time[cur] <= time {
            cur += 1;
        }
        cursor[k] = cur;
        let (ev, hz) = if cur > 0 {
            let i = cur - 1;
            risk_buf[v.from] = v.n_risk[i];
            let ev = v.n_event[i];
            events_buf[v.to] += ev;
            (ev, v.cumhaz[i])
        } else {
            risk_buf[v.from] = 0.0;
            (0.0, 0.0)
        };
        te_buf[k] = ev;
        hz_buf[k] = hz;
        let jump = hz - previous[k];
        previous[k] = hz;
        if v.from != v.to && jump != 0.0 {
            if jump_count == 0 {
                single_from = v.from;
                single_to = v.to;
                single_jump = jump;
            } else {
                if !filled_q {
                    departure.fill(0.0);
                    departure[single_from] = single_jump;
                    q_flat.fill(0.0);
                    q_flat[single_from * ns + single_to] = single_jump;
                    filled_q = true;
                }
                departure[v.from] += jump;
                q_flat[v.from * ns + v.to] = jump;
            }
            jump_count += 1;
        }
    }

    let op = if jump_count == 0 {
        StepOp::Identity
    } else if jump_count == 1 {
        let (stay, move_prob) = match method {
            SurvfitMatrixMethod::Discrete => (1.0 - single_jump.min(1.0), single_jump),
            SurvfitMatrixMethod::MatrixExponential => {
                if single_jump >= 0.0 {
                    exp_and_neg_expm1(-single_jump)
                } else {
                    ((-single_jump).exp(), -(-single_jump).exp_m1())
                }
            }
        };
        StepOp::Single {
            from: single_from as u32,
            to: single_to as u32,
            stay,
            move_prob,
        }
    } else {
        let offset = dense_mats.len();
        match method {
            SurvfitMatrixMethod::Discrete => {
                for s in 0..ns {
                    q_flat[s * ns + s] = 1.0 - departure[s].min(1.0);
                }
                dense_mats.extend_from_slice(q_flat);
            }
            SurvfitMatrixMethod::MatrixExponential => {
                for s in 0..ns {
                    q_flat[s * ns + s] = -departure[s];
                }
                survexpm_flat(ns, q_flat, e_flat)?;
                dense_mats.extend_from_slice(e_flat);
            }
        }
        StepOp::Dense(offset)
    };
    Ok(op)
}

fn run_curve_serial(
    active_times: &[f64],
    views: &[TransView<'_>],
    ns: usize,
    method: SurvfitMatrixMethod,
    cursor: &mut [usize],
    previous: &mut [f64],
    prob: &mut [f64],
    out: &mut SurvfitAJResult,
) -> SurvivalResult<()> {
    let m = active_times.len();
    let nt = views.len();
    out.time.reserve(m);
    out.pstate.reserve(m);
    out.n_risk.reserve(m);
    out.n_event.reserve(m);
    out.n_transition.reserve(m);
    out.cumhaz.reserve(m);
    out.n_censor.reserve(m);

    let mut next = vec![0.0; ns];
    let mut risk_buf = vec![0.0; ns];
    let mut events_buf = vec![0.0; ns];
    let mut te_buf = vec![0.0; nt];
    let mut hz_buf = vec![0.0; nt];
    let mut departure = vec![0.0; ns];
    let mut q_flat = vec![0.0; ns * ns];
    let mut e_flat = vec![0.0; ns * ns];
    let mut dense_mats = Vec::with_capacity(ns * ns);

    for &time in active_times {
        dense_mats.clear();
        let op = advance_step(
            time,
            views,
            ns,
            method,
            cursor,
            previous,
            &mut risk_buf,
            &mut events_buf,
            &mut te_buf,
            &mut hz_buf,
            &mut departure,
            &mut q_flat,
            &mut e_flat,
            &mut dense_mats,
        )?;
        apply_step_to_prob(prob, &mut next, op, &dense_mats, ns);
        out.time.push(time);
        out.pstate.push(vec_copy(prob));
        out.n_risk.push(vec_copy(&risk_buf));
        out.n_event.push(vec_copy(&events_buf));
        out.n_transition.push(vec_copy(&te_buf));
        out.cumhaz.push(vec_copy(&hz_buf));
        out.n_censor.push(vec_zeros(ns));
    }
    Ok(())
}

struct ParInitSlice<'a, T> {
    buf: &'a mut [MaybeUninit<T>],
    written: usize,
}

impl<'a, T> ParInitSlice<'a, T> {
    #[inline]
    fn new(buf: &'a mut [MaybeUninit<T>]) -> Self {
        Self { buf, written: 0 }
    }

    #[inline(always)]
    fn push(&mut self, value: T) {
        self.buf[self.written].write(value);
        self.written += 1;
    }

    #[inline]
    fn commit(mut self) {
        debug_assert_eq!(self.written, self.buf.len());
        self.written = 0;
    }
}

impl<T> Drop for ParInitSlice<'_, T> {
    fn drop(&mut self) {
        if std::mem::needs_drop::<T>() {
            for slot in &mut self.buf[..self.written] {
                // SAFETY: slots `0..self.written` were initialized by `push` and not committed.
                unsafe { slot.assume_init_drop() };
            }
        }
    }
}

struct ChunkOutGuards<'a> {
    ps: ParInitSlice<'a, Vec<f64>>,
    nr: ParInitSlice<'a, Vec<f64>>,
    ne: ParInitSlice<'a, Vec<f64>>,
    nt: ParInitSlice<'a, Vec<f64>>,
    ch: ParInitSlice<'a, Vec<f64>>,
    nc: ParInitSlice<'a, Vec<f64>>,
}

struct ChunkWork<'a> {
    chunk_idx: usize,
    times: Vec<f64>,
    prev_chunk_last_time: Option<f64>,
    t_dst: &'a mut [MaybeUninit<f64>],
    guards: ChunkOutGuards<'a>,
}

struct ChunkDone<'a> {
    ops: Vec<StepOp>,
    dense_mats: Vec<f64>,
    matrix: [f64; PARALLEL_MAX_STATES * PARALLEL_MAX_STATES],
    prob_end: Vec<f64>,
    guards: ChunkOutGuards<'a>,
}

fn run_curve_parallel_chunks(
    time_chunks: Vec<Vec<f64>>,
    m: usize,
    views: &[TransView<'_>],
    ns: usize,
    method: SurvfitMatrixMethod,
    init_cursor: &[usize],
    init_previous: &[f64],
    p0: &[f64],
    out: &mut SurvfitAJResult,
) -> SurvivalResult<()> {
    let nt = views.len();
    let base_len = out.time.len();
    out.time.reserve(m);
    out.pstate.reserve(m);
    out.n_risk.reserve(m);
    out.n_event.reserve(m);
    out.n_transition.reserve(m);
    out.cumhaz.reserve(m);
    out.n_censor.reserve(m);

    macro_rules! take_uninit {
        ($rem:ident, $len:expr) => {{
            let (h, t) = $rem.split_at_mut($len);
            $rem = t;
            h
        }};
    }

    {
        let mut t_rem = &mut out.time.spare_capacity_mut()[..m];
        let mut ps_rem = &mut out.pstate.spare_capacity_mut()[..m];
        let mut nr_rem = &mut out.n_risk.spare_capacity_mut()[..m];
        let mut ne_rem = &mut out.n_event.spare_capacity_mut()[..m];
        let mut nt_rem = &mut out.n_transition.spare_capacity_mut()[..m];
        let mut ch_rem = &mut out.cumhaz.spare_capacity_mut()[..m];
        let mut nc_rem = &mut out.n_censor.spare_capacity_mut()[..m];

        let mut work = Vec::with_capacity(time_chunks.len());
        let mut prev_last: Option<f64> = None;
        for (chunk_idx, tc) in time_chunks.into_iter().enumerate() {
            let len = tc.len();
            let this_last = *tc.last().unwrap();
            work.push(ChunkWork {
                chunk_idx,
                times: tc,
                prev_chunk_last_time: prev_last,
                t_dst: take_uninit!(t_rem, len),
                guards: ChunkOutGuards {
                    ps: ParInitSlice::new(take_uninit!(ps_rem, len)),
                    nr: ParInitSlice::new(take_uninit!(nr_rem, len)),
                    ne: ParInitSlice::new(take_uninit!(ne_rem, len)),
                    nt: ParInitSlice::new(take_uninit!(nt_rem, len)),
                    ch: ParInitSlice::new(take_uninit!(ch_rem, len)),
                    nc: ParInitSlice::new(take_uninit!(nc_rem, len)),
                },
            });
            prev_last = Some(this_last);
        }

        let nn = ns * ns;
        let mut done: Vec<ChunkDone<'_>> = work
            .into_par_iter()
            .map(|mut w| -> SurvivalResult<ChunkDone<'_>> {
                for (slot, &tv) in w.t_dst.iter_mut().zip(&w.times) {
                    slot.write(tv);
                }
                let mut cursor = vec![0usize; nt];
                let mut previous = vec![0.0; nt];
                if let Some(prev_time) = w.prev_chunk_last_time {
                    for (k, v) in views.iter().enumerate() {
                        let pos = v.time.partition_point(|&tv| tv <= prev_time);
                        cursor[k] = pos;
                        if pos > 0 {
                            previous[k] = v.cumhaz[pos - 1];
                        }
                    }
                } else {
                    cursor.copy_from_slice(init_cursor);
                    previous.copy_from_slice(init_previous);
                }

                let is_first = w.chunk_idx == 0;
                let mut ops = if is_first {
                    Vec::new()
                } else {
                    Vec::with_capacity(w.times.len())
                };
                let mut dense_mats = Vec::new();
                let mut departure = [0.0; PARALLEL_MAX_STATES];
                let mut q_flat = [0.0; PARALLEL_MAX_STATES * PARALLEL_MAX_STATES];
                let mut e_flat = [0.0; PARALLEL_MAX_STATES * PARALLEL_MAX_STATES];
                let mut matrix = [0.0; PARALLEL_MAX_STATES * PARALLEL_MAX_STATES];
                let mut tmp = [0.0; PARALLEL_MAX_STATES * PARALLEL_MAX_STATES];
                for s in 0..ns {
                    matrix[s * ns + s] = 1.0;
                }
                let mut prob = if is_first { p0.to_vec() } else { Vec::new() };
                let mut next = [0.0; PARALLEL_MAX_STATES];
                let mut risk_buf = [0.0; PARALLEL_MAX_STATES];
                let mut events_buf = [0.0; PARALLEL_MAX_STATES];
                let mut te_buf = vec![0.0; nt];
                let mut hz_buf = vec![0.0; nt];

                for &time in &w.times {
                    let op = advance_step(
                        time,
                        views,
                        ns,
                        method,
                        &mut cursor,
                        &mut previous,
                        &mut risk_buf[..ns],
                        &mut events_buf[..ns],
                        &mut te_buf,
                        &mut hz_buf,
                        &mut departure[..ns],
                        &mut q_flat[..nn],
                        &mut e_flat[..nn],
                        &mut dense_mats,
                    )?;
                    if is_first {
                        apply_step_to_prob(&mut prob, &mut next[..ns], op, &dense_mats, ns);
                        w.guards.ps.push(vec_copy(&prob));
                    } else {
                        apply_step_to_matrix(
                            &mut matrix[..nn],
                            &mut tmp[..nn],
                            op,
                            &dense_mats,
                            ns,
                        );
                        ops.push(op);
                    }
                    w.guards.nr.push(vec_copy(&risk_buf[..ns]));
                    w.guards.ne.push(vec_copy(&events_buf[..ns]));
                    w.guards.nt.push(vec_copy(&te_buf));
                    w.guards.ch.push(vec_copy(&hz_buf));
                    w.guards.nc.push(vec_zeros(ns));
                }

                Ok(ChunkDone {
                    ops,
                    dense_mats,
                    matrix,
                    prob_end: prob,
                    guards: w.guards,
                })
            })
            .collect::<SurvivalResult<Vec<_>>>()?;

        if done.len() > 1 {
            let mut start_probs = Vec::with_capacity(done.len());
            start_probs.push(Vec::new());
            let mut cur = done[0].prob_end.clone();
            for item in done.iter().skip(1) {
                start_probs.push(cur.clone());
                let mut next = vec![0.0; ns];
                for (i, &pi) in cur.iter().enumerate().take(ns) {
                    if pi != 0.0 {
                        for (dst, &mij) in next.iter_mut().zip(&item.matrix[i * ns..(i + 1) * ns]) {
                            *dst += pi * mij;
                        }
                    }
                }
                cur = next;
            }
            done.par_iter_mut()
                .enumerate()
                .skip(1)
                .for_each(|(chunk_idx, item)| {
                    let mut prob = start_probs[chunk_idx].clone();
                    let mut next = [0.0; PARALLEL_MAX_STATES];
                    for &op in &item.ops {
                        apply_step_to_prob(&mut prob, &mut next[..ns], op, &item.dense_mats, ns);
                        item.guards.ps.push(vec_copy(&prob));
                    }
                    drop(std::mem::take(&mut item.ops));
                    drop(std::mem::take(&mut item.dense_mats));
                });
        }

        for item in done {
            item.guards.ps.commit();
            item.guards.nr.commit();
            item.guards.ne.commit();
            item.guards.nt.commit();
            item.guards.ch.commit();
            item.guards.nc.commit();
        }
    }

    // SAFETY: Every slot in `base_len..base_len + m` across all 7 output vectors was
    // initialized above and all `ParInitSlice` guards were committed.
    unsafe {
        let new_len = base_len + m;
        out.time.set_len(new_len);
        out.pstate.set_len(new_len);
        out.n_risk.set_len(new_len);
        out.n_event.set_len(new_len);
        out.n_transition.set_len(new_len);
        out.cumhaz.set_len(new_len);
        out.n_censor.set_len(new_len);
    }
    Ok(())
}

pub fn survfit_matrix(
    transitions: &[SurvfitMatrixTransition<'_>],
    states: &[String],
    p0: Option<ArrayView2<'_, f64>>,
    method: SurvfitMatrixMethod,
    start_time: Option<f64>,
) -> SurvivalResult<SurvfitAJResult> {
    let invalid = SurvivalError::invalid_input;
    let ns = states.len();
    if ns < 2 || transitions.len() < 2 {
        return Err(invalid(
            "input must have at least 2 states and 2 transitions",
        ));
    }
    if states.iter().any(|s| s.is_empty())
        || states
            .iter()
            .enumerate()
            .any(|(i, s)| states[..i].contains(s))
    {
        return Err(invalid("state names must be nonempty and unique"));
    }
    if let Some(start) = start_time {
        validate_finite(&[start], "start_time")?;
    }
    let mut transitions = transitions.to_vec();
    transitions.sort_by_key(|t| (t.to, t.from));
    for (i, t) in transitions.iter().enumerate() {
        if t.from >= ns || t.to >= ns {
            return Err(invalid("transition state is out of bounds"));
        }
        if i > 0 && (t.from, t.to) == (transitions[i - 1].from, transitions[i - 1].to) {
            return Err(invalid("duplicate transition"));
        }
    }
    let columns = transitions[0].curves.len();
    if columns == 0 {
        return Err(invalid("each transition needs at least one curve"));
    }
    let first = &transitions[0].curves[0];
    let groups = first.n_curves();
    if groups == 0 {
        return Err(invalid("each transition needs at least one stratum"));
    }
    let has_strata = first.strata.is_some();
    for t in &transitions {
        if t.curves.len() != columns {
            return Err(invalid("all curves must be of the same dimension"));
        }
    }
    validate_all_curves(&transitions, groups, has_strata)?;

    let ncurves = columns * groups;
    let initial: Vec<Vec<f64>> = match p0 {
        Some(p0) => {
            if p0.ncols() != ns || ![1, ncurves].contains(&p0.nrows()) {
                return Err(invalid(
                    "p0 must have one row or one per curve, and one column per state",
                ));
            }
            for row in p0.rows() {
                if row.iter().any(|v| !v.is_finite() || *v < 0.0) || (row.sum() - 1.0).abs() > 1e-8
                {
                    return Err(invalid("invalid elements in p0"));
                }
            }
            (0..ncurves)
                .map(|i| p0.row(i % p0.nrows()).to_vec())
                .collect()
        }
        None => {
            let mut row = vec![0.0; ns];
            row[0] = 1.0;
            vec![row; ncurves]
        }
    };
    let t0 = start_time.unwrap_or_else(|| {
        let mut min_t = 0.0_f64;
        for t in &transitions {
            for c in t.curves {
                for range in c.curve_ranges() {
                    if let Some(pos) = c.n_event[range.clone()].iter().position(|&d| d > 0.0) {
                        min_t = min_t.min(c.time[range.start + pos]);
                    }
                }
            }
        }
        min_t
    });
    let nt = transitions.len();
    let mut out = SurvfitAJResult {
        n: Vec::with_capacity(ncurves),
        time: Vec::new(),
        n_risk: Vec::new(),
        n_event: Vec::new(),
        n_censor: Vec::new(),
        n_enter: None,
        n_transition: Vec::new(),
        counts: None,
        pstate: Vec::new(),
        cumhaz: Vec::new(),
        std_err: None,
        std_chaz: None,
        std_auc: None,
        se0: None,
        lower: None,
        upper: None,
        p0: initial,
        strata: Some(Vec::with_capacity(ncurves)),
        strata_codes: None,
        n_id: Vec::with_capacity(ncurves),
        states: states.to_vec(),
        transitions: Vec::new(),
        hazard_from: transitions.iter().map(|t| t.from).collect(),
        hazard_to: transitions.iter().map(|t| t.to).collect(),
        logse: false,
        conf_int: 0.95,
        conf_type: "none".into(),
        type_: if first.type_ == "counting" {
            "mcounting"
        } else {
            "mright"
        }
        .into(),
        t0,
        start_time,
        influence_pstate: None,
    };

    for column in 0..columns {
        let ranges: Vec<_> = transitions
            .iter()
            .map(|t| t.curves[column].curve_ranges())
            .collect();
        for (group, &n) in transitions[0].curves[column]
            .n
            .iter()
            .enumerate()
            .take(groups)
        {
            let before = out.time.len();
            let views: Vec<TransView<'_>> = transitions
                .iter()
                .zip(&ranges)
                .map(|(t, tr)| {
                    let c = &t.curves[column];
                    let r = &tr[group];
                    TransView {
                        time: &c.time[r.clone()],
                        n_risk: &c.n_risk[r.clone()],
                        n_event: &c.n_event[r.clone()],
                        cumhaz: &c.cumhaz[r.clone()],
                        from: t.from,
                        to: t.to,
                    }
                })
                .collect();
            let p0_curve = out.p0[column * groups + group].clone();
            let first_event = views
                .iter()
                .filter_map(|v| {
                    v.n_event
                        .iter()
                        .position(|&d| d > 0.0)
                        .map(|pos| v.time[pos])
                })
                .reduce(f64::min);

            if let Some(first_ev) = first_event {
                let curve_start = start_time.unwrap_or_else(|| first_ev.min(0.0));
                let mut active_starts = vec![0usize; nt];
                let mut last_skipped: Option<f64> = None;
                for (k, v) in views.iter().enumerate() {
                    let p = v.time.partition_point(|&tv| tv <= curve_start);
                    active_starts[k] = p;
                    if let Some(pos) = v.n_event[..p].iter().rposition(|&d| d > 0.0) {
                        let st = v.time[pos];
                        last_skipped = Some(last_skipped.map_or(st, |cur| cur.max(st)));
                    }
                }
                let mut cursor = vec![0usize; nt];
                let mut previous = vec![0.0; nt];
                if let Some(ls) = last_skipped {
                    for (k, v) in views.iter().enumerate() {
                        let pos = v.time.partition_point(|&tv| tv <= ls);
                        cursor[k] = pos;
                        if pos > 0 {
                            previous[k] = v.cumhaz[pos - 1];
                        }
                    }
                }

                let total_upper: usize = views.iter().map(|v| v.time.len()).sum();
                if total_upper >= PARALLEL_STEP_THRESHOLD
                    && ns <= PARALLEL_MAX_STATES
                    && rayon::current_num_threads() > 1
                {
                    let time_chunks = merge_active_times_parallel(&views, &active_starts);
                    let m: usize = time_chunks.iter().map(Vec::len).sum();
                    if m >= PARALLEL_STEP_THRESHOLD {
                        run_curve_parallel_chunks(
                            time_chunks,
                            m,
                            &views,
                            ns,
                            method,
                            &cursor,
                            &previous,
                            &p0_curve,
                            &mut out,
                        )?;
                    } else if m > 0 {
                        let active_times: Vec<f64> = time_chunks.into_iter().flatten().collect();
                        let mut prob = p0_curve;
                        run_curve_serial(
                            &active_times,
                            &views,
                            ns,
                            method,
                            &mut cursor,
                            &mut previous,
                            &mut prob,
                            &mut out,
                        )?;
                    }
                } else {
                    let ends: Vec<usize> = views.iter().map(|v| v.time.len()).collect();
                    let active_times = merge_event_times_subranges(&views, &active_starts, &ends);
                    let mut prob = p0_curve;
                    run_curve_serial(
                        &active_times,
                        &views,
                        ns,
                        method,
                        &mut cursor,
                        &mut previous,
                        &mut prob,
                        &mut out,
                    )?;
                }
            }

            out.strata.as_mut().unwrap().push(out.time.len() - before);
            out.n.push(n);
            out.n_id.push(n);
        }
    }
    Ok(out)
}

#[cfg(feature = "python")]
#[pyfunction(name = "survfit_matrix")]
#[pyo3(signature = (curves, from_state, to_state, states, p0=None, method="discrete", start_time=None))]
pub(crate) fn survfit_matrix_py(
    py: Python<'_>,
    curves: Vec<Vec<SurvfitKMResult>>,
    from_state: IntVec,
    to_state: IntVec,
    states: Vec<String>,
    p0: Option<FloatMatrix>,
    method: &str,
    start_time: Option<f64>,
) -> PyResult<SurvfitAJResult> {
    validate_length(curves.len(), from_state.len(), "from_state")?;
    validate_length(curves.len(), to_state.len(), "to_state")?;
    let method = SurvfitMatrixMethod::parse(method)?;
    let transitions: Vec<_> = curves
        .iter()
        .enumerate()
        .map(|(i, curves)| SurvfitMatrixTransition {
            from: from_state[i] as usize,
            to: to_state[i] as usize,
            curves,
        })
        .collect();
    Ok(py.detach(|| {
        survfit_matrix(
            &transitions,
            &states,
            p0.as_ref().map(|p| p.view()),
            method,
            start_time,
        )
    })?)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod parallel_equivalence_tests {
    use super::*;
    use crate::surv_analysis::{SurvfitKMData, SurvfitKMOptions, survfitkm};

    #[test]
    fn parallel_matrix_curve_matches_serial_for_discrete_and_matexp() {
        let n = 3_000;
        let curves: Vec<_> = (0..3)
            .map(|k| {
                let times: Vec<f64> = (0..n)
                    .map(|i| 1.0 + i as f64 + if i % 10 == 0 { 0.0 } else { k as f64 * 0.1 })
                    .collect();
                let status: Vec<i32> = (0..n).map(|i| i32::from(i % 3 != k)).collect();
                let data = SurvfitKMData::right_censored(times, status).unwrap();
                vec![
                    survfitkm(
                        &data,
                        &SurvfitKMOptions {
                            se_fit: false,
                            ..Default::default()
                        },
                    )
                    .unwrap(),
                ]
            })
            .collect();
        let transitions: Vec<_> = [(0, 1), (0, 2), (1, 2)]
            .into_iter()
            .enumerate()
            .map(|(k, (from, to))| SurvfitMatrixTransition {
                from,
                to,
                curves: &curves[k],
            })
            .collect();
        let states = ["healthy".into(), "ill".into(), "dead".into()];
        let single_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();

        for method in [
            SurvfitMatrixMethod::Discrete,
            SurvfitMatrixMethod::MatrixExponential,
        ] {
            let par_fit = survfit_matrix(&transitions, &states, None, method, None).unwrap();
            let ser_fit = single_pool
                .install(|| survfit_matrix(&transitions, &states, None, method, None))
                .unwrap();
            assert!(par_fit.time.len() >= PARALLEL_STEP_THRESHOLD);
            assert_eq!(par_fit.time, ser_fit.time);
            assert_eq!(par_fit.n_risk, ser_fit.n_risk);
            assert_eq!(par_fit.n_event, ser_fit.n_event);
            assert_eq!(par_fit.n_transition, ser_fit.n_transition);
            assert_eq!(par_fit.cumhaz, ser_fit.cumhaz);
            for (step, (a, b)) in par_fit.pstate.iter().zip(&ser_fit.pstate).enumerate() {
                for s in 0..3 {
                    assert!(
                        (a[s] - b[s]).abs() <= 1e-13,
                        "method={method:?} step={step} s={s}: {} vs {}",
                        a[s],
                        b[s]
                    );
                }
            }
        }
    }

    #[test]
    fn survfit_matrix_handles_more_than_256_states() {
        let opts = SurvfitKMOptions {
            se_fit: false,
            ..Default::default()
        };
        let c1 = vec![
            survfitkm(
                &SurvfitKMData::right_censored(vec![1.0, 2.0], vec![1, 0]).unwrap(),
                &opts,
            )
            .unwrap(),
        ];
        let c2 = vec![
            survfitkm(
                &SurvfitKMData::right_censored(vec![2.0, 3.0], vec![1, 0]).unwrap(),
                &opts,
            )
            .unwrap(),
        ];
        let transitions = [
            SurvfitMatrixTransition {
                from: 0,
                to: 257,
                curves: &c1,
            },
            SurvfitMatrixTransition {
                from: 257,
                to: 258,
                curves: &c2,
            },
        ];
        let states: Vec<String> = (0..260).map(|i| format!("s{i}")).collect();
        let fit = survfit_matrix(
            &transitions,
            &states,
            None,
            SurvfitMatrixMethod::Discrete,
            None,
        )
        .unwrap();
        let last = fit.pstate.last().unwrap();
        assert!((last[0] - 0.5).abs() < 1e-12);
        assert!((last[257] - 0.25).abs() < 1e-12);
        assert!((last[258] - 0.25).abs() < 1e-12);
        assert_eq!(last[1], 0.0);
        assert_eq!(last[2], 0.0);
    }
}
