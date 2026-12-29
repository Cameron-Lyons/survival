use crate::concordance::rank_tree::{BTree8, PairedBTree8};
#[cfg(test)]
use crate::concordance::rank_tree::{PairedRankTree, RankTree};
use rayon::prelude::*;

/// 32-byte-aligned 3-element influence row (`concordant, discordant, tied_x`).
/// Avoids 64-byte cache-line straddling (unlike 40-byte `[f64; 5]`) when full
/// 5-column `influence` output is not requested (`influence < 2`).
#[derive(Clone, Copy, Default)]
#[repr(C, align(32))]
pub(crate) struct Infl3 {
    pub(crate) v: [f64; 3],
    _pad: f64,
}

#[inline(always)]
fn cox_variance_term(wt: f64, wsum: [f64; 3]) -> f64 {
    wt * (wsum[0] * (wt + 2.0 * (wsum[1] + wsum[2]))
        + wsum[1] * (wt + 2.0 * (wsum[0] + wsum[2]))
        + (wsum[0] - wsum[1]) * (wsum[0] - wsum[1]))
}

#[inline(always)]
fn enter_risk_set3(row: &mut [f64; 3], death: [f64; 3]) {
    row[0] -= death[1];
    row[1] -= death[0];
    row[2] -= death[2];
}

#[inline(always)]
fn leave_risk_set3(row: &mut [f64; 3], death: [f64; 3]) {
    row[0] += death[1];
    row[1] += death[0];
    row[2] += death[2];
}

#[inline(always)]
fn enter_risk_set(row: &mut [f64; 5], death: [f64; 3]) {
    row[0] -= death[1];
    row[1] -= death[0];
    row[2] -= death[2];
}

#[inline(always)]
fn leave_risk_set(row: &mut [f64; 5], death: [f64; 3]) {
    row[0] += death[1];
    row[1] += death[0];
    row[2] += death[2];
}

#[inline(always)]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline(always)]
fn row_wt(wt: &[f64], unit_wt: bool, row: usize) -> f64 {
    if unit_wt { 1.0 } else { wt[row] }
}

macro_rules! dispatch_mode {
    ($mode:expr, $func:ident ( $($arg:expr),* $(,)? )) => {
        match $mode {
            1 => $func::<1>($($arg),*),
            2 => $func::<2>($($arg),*),
            3 => $func::<3>($($arg),*),
            4 => $func::<4>($($arg),*),
            5 => $func::<5>($($arg),*),
            6 => $func::<6>($($arg),*),
            7 => $func::<7>($($arg),*),
            _ => $func::<0>($($arg),*),
        }
    };
    ($mode:expr, $func:ident < $($extra:tt),+ > ( $($arg:expr),* $(,)? )) => {
        match $mode {
            1 => $func::<1, $($extra),+>($($arg),*),
            2 => $func::<2, $($extra),+>($($arg),*),
            3 => $func::<3, $($extra),+>($($arg),*),
            4 => $func::<4, $($extra),+>($($arg),*),
            5 => $func::<5, $($extra),+>($($arg),*),
            6 => $func::<6, $($extra),+>($($arg),*),
            7 => $func::<7, $($extra),+>($($arg),*),
            _ => $func::<0, $($extra),+>($($arg),*),
        }
    };
}

#[derive(Debug, Clone, Default)]
pub(crate) struct SweepOutput {
    pub(crate) count: [f64; 6],
    pub(crate) influence: Vec<[f64; 5]>,
    pub(crate) resid: Vec<[f64; 3]>,
}

/// Reusable per-thread workspace for repeated sweeps across predictor columns.
#[derive(Default)]
pub(crate) struct SweepScratch {
    prefix_tree: BTree8,
    paired_prefix_tree: PairedBTree8,
    rank_nodes_buf: Vec<usize>,
    rank_wts_buf: Vec<f64>,
    rank_ab_buf: Vec<(f64, f64)>,
    pub(crate) influence: Vec<[f64; 5]>,
    pub(crate) influence_3: Vec<Infl3>,
    /// True when `influence_3` is stored in `sort_stop` order rather than
    /// original row order (right-censored `influence < 2` fast path).
    pub(crate) influence_3_sorted: bool,
    pub(crate) resid: Vec<[f64; 3]>,
}

/// Sweep input with pre-gathered sequential `stop_sorted`, `status_sorted`,
/// and `start_sorted` slices plus compact `u32` predictor ranks (invariant
/// across predictor columns in the same stratum).
pub(crate) struct SortedSweepInput<'a> {
    pub(crate) start_sorted: Option<&'a [f64]>,
    pub(crate) wt_start_sorted: Option<&'a [f64]>,
    pub(crate) stop_sorted: &'a [f64],
    pub(crate) status_sorted: &'a [u8],
    pub(crate) node: &'a [u32],
    pub(crate) ntree: usize,
    pub(crate) nevent: usize,
    /// Case weights, or empty when `unit_weights` is `true` (all weights = 1.0).
    pub(crate) weight: &'a [f64],
    pub(crate) unit_weights: bool,
    pub(crate) timewt: &'a [f64],
    pub(crate) sort_start: Option<&'a [usize]>,
    pub(crate) sort_stop: &'a [usize],
}

pub(crate) fn concordance_sweep_prefix_into(
    input: &SortedSweepInput<'_>,
    std_err: bool,
    ranks: bool,
    full_influence: bool,
    allow_parallel: bool,
    scratch: &mut SweepScratch,
) -> [f64; 6] {
    if allow_parallel
        && input.sort_start.is_none()
        && input.stop_sorted.len() >= 24_576
        && rayon::current_num_threads() > 1
        && let Some(count) =
            concordance_sweep_parallel_right_into(input, std_err, ranks, full_influence, scratch)
    {
        return count;
    }
    concordance_sweep_prefix_serial_into(input, std_err, ranks, full_influence, scratch)
}

fn concordance_sweep_prefix_serial_into(
    input: &SortedSweepInput<'_>,
    std_err: bool,
    ranks: bool,
    full_influence: bool,
    scratch: &mut SweepScratch,
) -> [f64; 6] {
    if !std_err {
        scratch.influence.clear();
        scratch.influence_3.clear();
        scratch.influence_3_sorted = false;
        scratch.resid.clear();
        scratch.prefix_tree.reset(input.ntree);
        return dispatch_mode!(
            scratch.prefix_tree.mode(),
            count_sweep_prefix_mode(input, &mut scratch.prefix_tree)
        );
    }
    scratch.paired_prefix_tree.reset(input.ntree);
    let mode = scratch.paired_prefix_tree.mode();
    if full_influence {
        scratch.influence_3_sorted = false;
        dispatch_mode!(
            mode,
            influence_sweep_prefix_mode < true,
            false > (input, ranks, scratch)
        )
    } else if input.sort_start.is_none() {
        dispatch_mode!(
            mode,
            influence_sweep_prefix_mode < false,
            true > (input, ranks, scratch)
        )
    } else {
        dispatch_mode!(
            mode,
            influence_sweep_prefix_mode < false,
            false > (input, ranks, scratch)
        )
    }
}

/// Writes per-event rank residuals for a tied death group `0..ndeath` (sorted
/// by ascending predictor rank `nodes`) directly from Loop 2's pre-addition
/// `(risk_above, risk_below)` sums — zero tree walks needed.
#[inline(always)]
fn write_tied_ranks(
    resid: &mut [[f64; 3]],
    nevent_left: &mut usize,
    nodes: &[usize],
    wts: &[f64],
    risk_ab: &[(f64, f64)],
    risk_weight: f64,
    rw_twt: f64,
) {
    let ndeath = nodes.len();
    let base = *nevent_left - ndeath;
    let mut above_strict = 0.0;
    let mut group_w = 0.0;
    let mut cur_x = usize::MAX;
    for k in (0..ndeath).rev() {
        let xk = nodes[k];
        let wk = wts[k];
        if k + 1 == ndeath {
            cur_x = xk;
            group_w = wk;
        } else if xk != cur_x {
            debug_assert!(xk < cur_x);
            above_strict += group_w;
            cur_x = xk;
            group_w = wk;
        } else {
            group_w += wk;
        }
        let (ra, rb) = risk_ab[k];
        let val = if risk_weight > 0.0 {
            ((ra + above_strict) - rb) / risk_weight
        } else {
            0.0
        };
        resid[base + (ndeath - 1 - k)] = [val, rw_twt, wk];
    }
    *nevent_left = base;
}

fn count_sweep_prefix_mode<const MODE: u8>(
    input: &SortedSweepInput<'_>,
    tree: &mut BTree8,
) -> [f64; 6] {
    let n = input.stop_sorted.len();
    let x = input.node;
    let wt = input.weight;
    let unit_wt = input.unit_weights;
    let time_s = input.stop_sorted;
    let status_s = input.status_sorted;
    let sort2 = input.sort_stop;
    let mut count = [0.0; 6];
    let mut utime = 0;
    let mut i2 = 0;

    let mut i = 0;
    while i < n {
        let ii = sort2[i];
        if status_s[i] == 0 {
            tree.addin_mode::<MODE>(x[ii] as usize, row_wt(wt, unit_wt, ii));
            i += 1;
            continue;
        }

        let cur_time = time_s[i];
        if let (Some(start_s), Some(sort1)) = (input.start_sorted, input.sort_start) {
            let wt_start = input.wt_start_sorted;
            while i2 < n && start_s[i2] >= cur_time {
                let jj = sort1[i2];
                let w = if unit_wt {
                    1.0
                } else if let Some(ws) = wt_start {
                    ws[i2]
                } else {
                    wt[jj]
                };
                tree.addin_mode::<MODE>(x[jj] as usize, -w);
                i2 += 1;
            }
        }

        let adjtimewt = input.timewt[utime];
        utime += 1;

        if i + 1 == n || time_s[i + 1] != cur_time {
            let w = row_wt(wt, unit_wt, ii);
            let wsum = tree.walkup_and_addin_mode::<MODE>(x[ii] as usize, w);
            for k in 0..3 {
                count[k] += w * wsum[k] * adjtimewt;
            }
            i += 1;
            continue;
        }

        let mut end = i + 1;
        while end < n && time_s[end] == cur_time {
            end += 1;
        }
        let ndeath = end - i;
        let mut dwt = 0.0;
        let mut dwt2 = 0.0;
        let mut xsave = x[ii];
        let mut prev_node = usize::MAX;
        let mut prev_wsum = [0.0; 3];
        let mut stack_nodes = [0usize; 16];
        let mut stack_wts = [0.0f64; 16];
        let use_stack = ndeath <= 16;

        for (k, &jj) in sort2[i..end].iter().enumerate() {
            let xj = x[jj];
            let wj = row_wt(wt, unit_wt, jj);
            let nj = xj as usize;
            if use_stack {
                stack_nodes[k] = nj;
                stack_wts[k] = wj;
            }
            count[3] += wj * dwt * adjtimewt;
            dwt += wj;
            if xj != xsave {
                dwt2 = 0.0;
                xsave = xj;
            }
            count[4] += wj * dwt2 * adjtimewt;
            dwt2 += wj;

            let wsum = if nj == prev_node {
                prev_wsum
            } else {
                let s = tree.walkup_mode::<MODE>(nj);
                prev_node = nj;
                prev_wsum = s;
                s
            };
            for m in 0..3 {
                count[m] += wj * wsum[m] * adjtimewt;
            }
        }
        if use_stack {
            for k in 0..ndeath {
                tree.addin_mode::<MODE>(stack_nodes[k], stack_wts[k]);
            }
        } else {
            for &jj in &sort2[i..end] {
                tree.addin_mode::<MODE>(x[jj] as usize, row_wt(wt, unit_wt, jj));
            }
        }
        i = end;
    }
    count[3] -= count[4];
    count
}

/// Unified serial influence sweep for:
/// - `FULL = false, SORTED = true`: right-censored `Infl3` stored sequentially in `sort_stop` order
/// - `FULL = false, SORTED = false`: counting-process `Infl3` indexed by original row
/// - `FULL = true,  SORTED = false`: full 5-column `[f64; 5]` indexed by original row
fn influence_sweep_prefix_mode<const MODE: u8, const FULL: bool, const SORTED: bool>(
    input: &SortedSweepInput<'_>,
    ranks: bool,
    scratch: &mut SweepScratch,
) -> [f64; 6] {
    let n = input.stop_sorted.len();
    let ntree = input.ntree;
    let nevent = if ranks { input.nevent } else { 0 };
    let x = input.node;
    let wt = input.weight;
    let unit_wt = input.unit_weights;
    let time_s = input.stop_sorted;
    let status_s = input.status_sorted;
    let sort2 = input.sort_stop;
    let trees = &mut scratch.paired_prefix_tree;
    let mut count = [0.0; 6];

    scratch.influence.clear();
    scratch.influence_3.clear();
    if FULL {
        scratch.influence.resize(n, [0.0; 5]);
        scratch.influence_3_sorted = false;
    } else if SORTED {
        // Every step `i` writes `influence_3[i]` sequentially (zero memset / random writes).
        scratch.influence_3.reserve(n);
        scratch.influence_3_sorted = true;
    } else {
        scratch.influence_3.resize(n, Infl3::default());
        scratch.influence_3_sorted = false;
    }
    let imat3_ptr = scratch.influence_3.as_mut_ptr();
    let imat5 = &mut scratch.influence;

    scratch.resid.clear();
    scratch.resid.resize(nevent, [0.0; 3]);
    let resid = &mut scratch.resid;
    let mut nevent_left = nevent;
    let mut z2 = 0.0;
    let mut utime = 0;
    let mut i2 = 0;

    let mut i = 0;
    while i < n {
        let ii = sort2[i];
        if status_s[i] == 0 {
            let w = row_wt(wt, unit_wt, ii);
            let (death, risk) = trees.walkup_both_add_risk_mode::<MODE>(x[ii] as usize, w);
            if FULL {
                enter_risk_set(&mut imat5[ii], death);
            } else if SORTED {
                // SAFETY: `scratch.influence_3` reserved capacity `n` and `i < n`.
                unsafe {
                    imat3_ptr.add(i).write(Infl3 {
                        v: [-death[1], -death[0], -death[2]],
                        _pad: 0.0,
                    });
                }
            } else {
                // SAFETY: `scratch.influence_3` was resized to `n` and `ii = sort2[i] < n`.
                unsafe {
                    enter_risk_set3(&mut (*imat3_ptr.add(ii)).v, death);
                }
            }
            z2 += cox_variance_term(w, risk);
            i += 1;
            continue;
        }

        let cur_time = time_s[i];
        if !SORTED && let (Some(start_s), Some(sort1)) = (input.start_sorted, input.sort_start) {
            let wt_start = input.wt_start_sorted;
            while i2 < n && start_s[i2] >= cur_time {
                let jj = sort1[i2];
                let w = if unit_wt {
                    1.0
                } else if let Some(ws) = wt_start {
                    ws[i2]
                } else {
                    wt[jj]
                };
                let (death, risk) =
                    trees.walkup_death_add_risk_walkup_risk_mode::<MODE>(x[jj] as usize, -w);
                if FULL {
                    leave_risk_set(&mut imat5[jj], death);
                } else {
                    // SAFETY: `!SORTED` path resized `scratch.influence_3` to `n` and `jj < n`.
                    unsafe {
                        leave_risk_set3(&mut (*imat3_ptr.add(jj)).v, death);
                    }
                }
                z2 -= cox_variance_term(w, risk);
                i2 += 1;
            }
        }

        let adjtimewt = input.timewt[utime];
        utime += 1;

        if i + 1 == n || time_s[i + 1] != cur_time {
            let w = row_wt(wt, unit_wt, ii);
            let (wsum, death_after, risk_after) =
                trees.single_death_step_mode::<MODE>(x[ii] as usize, adjtimewt * w, w);
            for k in 0..3 {
                count[k] += w * wsum[k] * adjtimewt;
            }
            if FULL {
                let row = &mut imat5[ii];
                for k in 0..3 {
                    row[k] += wsum[k] * adjtimewt;
                }
                enter_risk_set(row, death_after);
            } else if SORTED {
                // SAFETY: `scratch.influence_3` reserved capacity `n` and `i < n`.
                unsafe {
                    imat3_ptr.add(i).write(Infl3 {
                        v: [
                            wsum[0] * adjtimewt - death_after[1],
                            wsum[1] * adjtimewt - death_after[0],
                            wsum[2] * adjtimewt - death_after[2],
                        ],
                        _pad: 0.0,
                    });
                }
            } else {
                // SAFETY: `scratch.influence_3` was resized to `n` and `ii < n`.
                unsafe {
                    let row = &mut (*imat3_ptr.add(ii)).v;
                    for k in 0..3 {
                        row[k] += wsum[k] * adjtimewt;
                    }
                    enter_risk_set3(row, death_after);
                }
            }
            z2 += cox_variance_term(w, wsum);
            let risk_weight = trees.total_risk_mode::<MODE>();
            if risk_weight > 0.0 {
                count[5] += w * adjtimewt * z2 / risk_weight;
            }
            if ranks {
                nevent_left -= 1;
                resid[nevent_left] = [
                    if risk_weight > 0.0 {
                        (risk_after[0] - risk_after[1]) / risk_weight
                    } else {
                        0.0
                    },
                    risk_weight * adjtimewt,
                    w,
                ];
            }
            i += 1;
            continue;
        }

        let mut end = i + 1;
        while end < n && time_s[end] == cur_time {
            end += 1;
        }
        let ndeath = end - i;
        let mut dwt = 0.0;
        let mut dwt2 = 0.0;
        let mut xsave = x[ii];
        let mut j2 = i;

        let (mut s_nodes, mut s_wts, mut s_ab) =
            ([0usize; 16], [0.0f64; 16], [(0.0f64, 0.0f64); 16]);
        let (nodes, wts, ab): (&mut [usize], &mut [f64], &mut [(f64, f64)]) = if ndeath <= 16 {
            (
                &mut s_nodes[..ndeath],
                &mut s_wts[..ndeath],
                &mut s_ab[..ndeath],
            )
        } else {
            scratch.rank_nodes_buf.resize(ndeath, 0);
            scratch.rank_wts_buf.resize(ndeath, 0.0);
            if ranks {
                scratch.rank_ab_buf.resize(ndeath, (0.0, 0.0));
            }
            (
                &mut scratch.rank_nodes_buf[..ndeath],
                &mut scratch.rank_wts_buf[..ndeath],
                &mut scratch.rank_ab_buf[..],
            )
        };
        for k in 0..ndeath {
            let pos = i + k;
            let jj = sort2[pos];
            let xj = x[jj];
            let wj = row_wt(wt, unit_wt, jj);
            nodes[k] = xj as usize;
            wts[k] = wj;
            count[3] += wj * dwt * adjtimewt;
            dwt += wj;
            if xj != xsave {
                if FULL {
                    let w_j2 = wts[j2 - i];
                    if w_j2 < dwt2 {
                        while j2 < pos {
                            let kk = sort2[j2];
                            let wk = wts[j2 - i];
                            imat5[kk][4] += (dwt2 - wk) * adjtimewt;
                            imat5[kk][3] -= (dwt2 - wk) * adjtimewt;
                            j2 += 1;
                        }
                    } else {
                        j2 = pos;
                    }
                }
                dwt2 = 0.0;
                xsave = xj;
            }
            count[4] += wj * dwt2 * adjtimewt;
            dwt2 += wj;

            let wsum = trees.walkup_risk_add_death_mode::<MODE>(xj as usize, adjtimewt * wj);
            for m in 0..3 {
                count[m] += wj * wsum[m] * adjtimewt;
            }
            if FULL {
                let row = &mut imat5[jj];
                for m in 0..3 {
                    row[m] += wsum[m] * adjtimewt;
                }
            } else if SORTED {
                // SAFETY: `scratch.influence_3` reserved capacity `n` and `pos = i + k < end <= n`.
                unsafe {
                    imat3_ptr.add(pos).write(Infl3 {
                        v: [
                            wsum[0] * adjtimewt,
                            wsum[1] * adjtimewt,
                            wsum[2] * adjtimewt,
                        ],
                        _pad: 0.0,
                    });
                }
            } else {
                // SAFETY: `scratch.influence_3` was resized to `n` and `jj < n`.
                unsafe {
                    let row = &mut (*imat3_ptr.add(jj)).v;
                    for m in 0..3 {
                        row[m] += wsum[m] * adjtimewt;
                    }
                }
            }
        }
        if FULL && wts[j2 - i] < dwt2 {
            while j2 < end {
                let kk = sort2[j2];
                let wk = wts[j2 - i];
                imat5[kk][4] += (dwt2 - wk) * adjtimewt;
                imat5[kk][3] -= (dwt2 - wk) * adjtimewt;
                j2 += 1;
            }
        }

        for k in 0..ndeath {
            let nj = nodes[k];
            let wj = wts[k];
            let (death, risk) = trees.walkup_both_add_risk_mode::<MODE>(nj, wj);
            if ranks {
                ab[k] = (risk[0], risk[1]);
            }
            if FULL {
                let row = &mut imat5[sort2[i + k]];
                enter_risk_set(row, death);
                row[3] += (dwt - wj) * adjtimewt;
            } else if SORTED {
                // SAFETY: Slot `i + k < end <= n` was initialized in the tied-death loop above.
                unsafe {
                    enter_risk_set3(&mut (*imat3_ptr.add(i + k)).v, death);
                }
            } else {
                // SAFETY: `scratch.influence_3` was resized to `n` and `sort2[i + k] < n`.
                unsafe {
                    enter_risk_set3(&mut (*imat3_ptr.add(sort2[i + k])).v, death);
                }
            }
            z2 += cox_variance_term(wj, risk);
        }
        let risk_weight = trees.total_risk_mode::<MODE>();
        if risk_weight > 0.0 {
            count[5] += dwt * adjtimewt * z2 / risk_weight;
        }
        if ranks {
            write_tied_ranks(
                resid,
                &mut nevent_left,
                nodes,
                wts,
                &ab[..ndeath],
                risk_weight,
                risk_weight * adjtimewt,
            );
        }
        i = end;
    }

    if !FULL && SORTED {
        // SAFETY: Every slot `0..n` of `scratch.influence_3` was written during the sweep above.
        unsafe {
            scratch.influence_3.set_len(n);
        }
        let walks = trees.death_walkups();
        let imat = &mut scratch.influence_3;
        if n >= 16_384 && rayon::current_num_threads() > 1 {
            imat.par_chunks_mut(4096)
                .zip(sort2.par_chunks(4096))
                .for_each(|(rows_chunk, sort_chunk)| {
                    for (row, &ii) in rows_chunk.iter_mut().zip(sort_chunk) {
                        leave_risk_set3(&mut row.v, walks[x[ii] as usize]);
                    }
                });
        } else {
            for (row, &ii) in imat.iter_mut().zip(sort2) {
                leave_risk_set3(&mut row.v, walks[x[ii] as usize]);
            }
        }
    } else if let Some(sort1) = input.sort_start {
        let remaining = &sort1[i2..];
        let use_table = remaining.len() >= ntree;
        let walks = use_table.then(|| trees.death_walkups());
        for &ii in remaining {
            let w = match &walks {
                Some(t) => t[x[ii] as usize],
                None => trees.walkup_death_mode::<MODE>(x[ii] as usize),
            };
            if FULL {
                leave_risk_set(&mut scratch.influence[ii], w);
            } else {
                leave_risk_set3(&mut scratch.influence_3[ii].v, w);
            }
        }
    } else {
        // FULL == true && right-censored
        let walks = trees.death_walkups();
        let imat = &mut scratch.influence;
        if n >= 16_384 && rayon::current_num_threads() > 1 {
            imat.par_chunks_mut(4096).zip(x.par_chunks(4096)).for_each(
                |(rows_chunk, nodes_chunk)| {
                    for (row, &node) in rows_chunk.iter_mut().zip(nodes_chunk) {
                        leave_risk_set(row, walks[node as usize]);
                    }
                },
            );
        } else {
            for (row, &node) in imat.iter_mut().zip(x) {
                leave_risk_set(row, walks[node as usize]);
            }
        }
    }
    count[3] -= count[4];
    count
}

/// Stable 8-bit LSD radix sort of `pairs` by high 32 bits (`rank << 32 | idx`),
/// skipping constant upper bytes.
fn radix_sort_high32(pairs: &mut Vec<u64>, max_rank: u32) {
    let n = pairs.len();
    if n < 256 {
        pairs.sort_unstable();
        return;
    }
    let active_bytes = match max_rank {
        0 => 0,
        1..=255 => 1,
        256..=65_535 => 2,
        65_536..=16_777_215 => 3,
        _ => 4,
    };
    if active_bytes == 0 {
        return;
    }
    let mut counts = [[0u32; 256]; 4];
    for &p in pairs.iter() {
        let hi = (p >> 32) as u32;
        for (b, hist) in counts.iter_mut().enumerate().take(active_bytes) {
            hist[((hi >> (b * 8)) & 0xff) as usize] += 1;
        }
    }
    let mut scratch = vec![0u64; n];
    let mut src_is_pairs = true;
    for (b, hist) in counts.iter().enumerate().take(active_bytes) {
        let shift = 32 + b * 8;
        let mut offsets = [0usize; 256];
        let mut sum = 0usize;
        for (dst, &cnt) in offsets.iter_mut().zip(hist) {
            *dst = sum;
            sum += cnt as usize;
        }
        let (src, dst) = if src_is_pairs {
            (pairs.as_slice(), scratch.as_mut_slice())
        } else {
            (scratch.as_slice(), pairs.as_mut_slice())
        };
        for &p in src {
            let bucket = ((p >> shift) & 0xff) as usize;
            let pos = offsets[bucket];
            offsets[bucket] = pos + 1;
            // SAFETY: `offsets` are prefix sums of the exact histogram of `src`,
            // so `pos < n == dst.len()`.
            unsafe {
                *dst.get_unchecked_mut(pos) = p;
            }
        }
        src_is_pairs = !src_is_pairs;
    }
    if !src_is_pairs {
        std::mem::swap(pairs, &mut scratch);
    }
}

struct ChunkPrepared {
    local_rank: Vec<u32>,
    chunk_w: Vec<f64>,
    unique_ranks: Vec<u32>,
    unique_rw: Vec<f64>,
    unique_dw: Vec<f64>,
    total_rw: f64,
}

struct ChunkSweepResult {
    count: [f64; 6],
    c5_local: f64,
    c5_coeff: f64,
    z2_total: f64,
    imat3: Vec<Infl3>,
    imat5: Vec<[f64; 5]>,
    resid: Vec<[f64; 3]>,
}

const MAX_CHUNKS: usize = 8;

fn split_by_strip<'a>(
    vecs: &'a mut [Vec<[f64; 3]>],
    bounds: &[[usize; MAX_CHUNKS + 1]; MAX_CHUNKS],
    n_strips: usize,
) -> Vec<Vec<&'a mut [[f64; 3]]>> {
    let mut by_strip: Vec<Vec<&mut [[f64; 3]]>> = (0..n_strips)
        .map(|_| Vec::with_capacity(vecs.len()))
        .collect();
    for (p, v) in vecs.iter_mut().enumerate() {
        let mut rem = v.as_mut_slice();
        for (s, strip) in by_strip.iter_mut().enumerate() {
            let len = bounds[p][s + 1] - bounds[p][s];
            let (head, tail) = rem.split_at_mut(len);
            strip.push(head);
            rem = tail;
        }
    }
    by_strip
}

/// Exact parallel time-chunked right-censored concordance sweep (`sort_start == None`).
fn concordance_sweep_parallel_right_into(
    input: &SortedSweepInput<'_>,
    std_err: bool,
    ranks: bool,
    full_influence: bool,
    scratch: &mut SweepScratch,
) -> Option<[f64; 6]> {
    let n = input.stop_sorted.len();
    let ntree = input.ntree;
    if ntree == 0 || n < 2 {
        return None;
    }
    let time_s = input.stop_sorted;
    let status_s = input.status_sorted;
    let sort2 = input.sort_stop;
    let x = input.node;
    let wt = input.weight;
    let unit_wt = input.unit_weights;

    let target_chunks = rayon::current_num_threads().clamp(2, MAX_CHUNKS);
    let mut boundaries = Vec::with_capacity(target_chunks + 1);
    boundaries.push(0usize);
    for c in 1..target_chunks {
        let prev = *boundaries.last().unwrap();
        let mut pos = ((n * c) / target_chunks).max(prev + 1);
        while pos < n && time_s[pos] == time_s[pos - 1] {
            pos += 1;
        }
        if pos > prev && pos < n {
            boundaries.push(pos);
        }
    }
    boundaries.push(n);
    let p_count = boundaries.len() - 1;
    if p_count < 2 {
        return None;
    }

    let chunk_counts: Vec<(usize, usize)> = (0..p_count)
        .into_par_iter()
        .map(|p| {
            let (start, end) = (boundaries[p], boundaries[p + 1]);
            let (mut ut, mut ev) = (0usize, 0usize);
            for k in start..end {
                if status_s[k] == 1 {
                    ev += 1;
                    if k == start || status_s[k - 1] == 0 || time_s[k] != time_s[k - 1] {
                        ut += 1;
                    }
                }
            }
            (ut, ev)
        })
        .collect();
    let mut utime_start = [0usize; MAX_CHUNKS];
    let mut nevent_start = [0usize; MAX_CHUNKS];
    let mut nevent_count = [0usize; MAX_CHUNKS];
    let (mut u_acc, mut e_acc) = (0usize, 0usize);
    for p in 0..p_count {
        utime_start[p] = u_acc;
        nevent_start[p] = e_acc;
        nevent_count[p] = chunk_counts[p].1;
        u_acc += chunk_counts[p].0;
        e_acc += chunk_counts[p].1;
    }
    let total_nevent = if ranks { input.nevent } else { 0 };

    // Step A: Parallel per-chunk rank compression and weight aggregation.
    let chunks: Vec<ChunkPrepared> = (0..p_count)
        .into_par_iter()
        .map(|p| {
            let (start, end) = (boundaries[p], boundaries[p + 1]);
            let m = end - start;
            let mut pairs = Vec::with_capacity(m);
            let mut max_rank = 0u32;
            let mut chunk_w = if unit_wt {
                Vec::new()
            } else {
                Vec::with_capacity(m)
            };
            for k in 0..m {
                let ii = sort2[start + k];
                let r = x[ii];
                max_rank = max_rank.max(r);
                pairs.push(((r as u64) << 32) | (k as u64));
                if !unit_wt {
                    chunk_w.push(wt[ii]);
                }
            }
            let chunk_dw: Vec<f64> = if std_err {
                let mut dw = vec![0.0; m];
                let mut u = utime_start[p];
                let mut k = 0;
                while k < m {
                    if status_s[start + k] == 0 {
                        k += 1;
                        continue;
                    }
                    let t = time_s[start + k];
                    let tw = input.timewt[u];
                    u += 1;
                    while k < m && time_s[start + k] == t {
                        dw[k] = tw * if unit_wt { 1.0 } else { chunk_w[k] };
                        k += 1;
                    }
                }
                dw
            } else {
                Vec::new()
            };

            radix_sort_high32(&mut pairs, max_rank);

            let cap = m.min(ntree);
            let mut local_rank = vec![0u32; m];
            let mut unique_ranks = Vec::with_capacity(cap);
            let mut unique_rw = Vec::with_capacity(cap);
            let mut unique_dw = if std_err {
                Vec::with_capacity(cap)
            } else {
                Vec::new()
            };
            let mut total_rw = 0.0;
            let mut idx = 0usize;
            while idx < m {
                let r = (pairs[idx] >> 32) as u32;
                let lr = unique_ranks.len() as u32;
                let (mut rw_sum, mut dw_sum) = (0.0, 0.0);
                while idx < m && (pairs[idx] >> 32) as u32 == r {
                    let k = pairs[idx] as u32 as usize;
                    local_rank[k] = lr;
                    rw_sum += if unit_wt { 1.0 } else { chunk_w[k] };
                    if std_err {
                        dw_sum += chunk_dw[k];
                    }
                    idx += 1;
                }
                unique_ranks.push(r);
                unique_rw.push(rw_sum);
                if std_err {
                    unique_dw.push(dw_sum);
                }
                total_rw += rw_sum;
            }
            ChunkPrepared {
                local_rank,
                chunk_w,
                unique_ranks,
                unique_rw,
                unique_dw,
                total_rw,
            }
        })
        .collect();

    // Step B: Parallel rank-strip cross-chunk `(r_before, d_after)` accumulation.
    let n_strips = p_count;
    let mut bounds = [[0usize; MAX_CHUNKS + 1]; MAX_CHUNKS];
    for (p, ch) in chunks.iter().enumerate() {
        let ur = &ch.unique_ranks;
        for (s, slot) in bounds[p].iter_mut().enumerate().take(n_strips).skip(1) {
            let split_rank = ((ntree * s) / n_strips) as u32;
            *slot = ur.partition_point(|&r| r < split_rank);
        }
        bounds[p][n_strips] = ur.len();
    }

    let strip_totals: Vec<([f64; MAX_CHUNKS], [f64; MAX_CHUNKS])> = (0..n_strips)
        .into_par_iter()
        .map(|s| {
            let (mut rw_s, mut dw_s) = ([0.0; MAX_CHUNKS], [0.0; MAX_CHUNKS]);
            for p in 0..p_count {
                let (lo, hi) = (bounds[p][s], bounds[p][s + 1]);
                rw_s[p] = chunks[p].unique_rw[lo..hi].iter().sum();
                if std_err {
                    dw_s[p] = chunks[p].unique_dw[lo..hi].iter().sum();
                }
            }
            (rw_s, dw_s)
        })
        .collect();

    let mut strip_r_below = [[0.0; MAX_CHUNKS]; MAX_CHUNKS];
    let mut strip_r_above = [[0.0; MAX_CHUNKS]; MAX_CHUNKS];
    let mut strip_d_below = [[0.0; MAX_CHUNKS]; MAX_CHUNKS];
    let mut strip_d_above = [[0.0; MAX_CHUNKS]; MAX_CHUNKS];
    for (rev, (sr, sd)) in [
        (false, (&mut strip_r_below, &mut strip_d_below)),
        (true, (&mut strip_r_above, &mut strip_d_above)),
    ] {
        let (mut acc_r, mut acc_d) = ([0.0; MAX_CHUNKS], [0.0; MAX_CHUNKS]);
        for idx in 0..n_strips {
            let s = if rev { n_strips - 1 - idx } else { idx };
            let mut pref = 0.0;
            for p in 0..p_count {
                sr[s][p] = pref;
                pref += acc_r[p];
            }
            if std_err {
                let mut suff = 0.0;
                for p in (0..p_count).rev() {
                    sd[s][p] = suff;
                    suff += acc_d[p];
                }
            }
            for p in 0..p_count {
                acc_r[p] += strip_totals[s].0[p];
                acc_d[p] += strip_totals[s].1[p];
            }
        }
    }

    let mut r_before: Vec<Vec<[f64; 3]>> = (0..p_count)
        .map(|p| vec![[0.0; 3]; chunks[p].unique_ranks.len()])
        .collect();
    let mut d_after: Vec<Vec<[f64; 3]>> = (0..p_count)
        .map(|p| {
            if std_err {
                vec![[0.0; 3]; chunks[p].unique_ranks.len()]
            } else {
                Vec::new()
            }
        })
        .collect();
    let mut rb_by_strip = split_by_strip(&mut r_before, &bounds, n_strips);
    let mut da_by_strip = if std_err {
        split_by_strip(&mut d_after, &bounds, n_strips)
    } else {
        (0..n_strips).map(|_| Vec::new()).collect()
    };

    rb_by_strip
        .par_iter_mut()
        .zip(da_by_strip.par_iter_mut())
        .enumerate()
        .for_each(|(s, (rb_slices, da_slices))| {
            let mut ur: [&[u32]; MAX_CHUNKS] = [&[]; MAX_CHUNKS];
            let mut urw: [&[f64]; MAX_CHUNKS] = [&[]; MAX_CHUNKS];
            let mut udw: [&[f64]; MAX_CHUNKS] = [&[]; MAX_CHUNKS];
            let mut total_entries = 0usize;
            for p in 0..p_count {
                let (lo, hi) = (bounds[p][s], bounds[p][s + 1]);
                ur[p] = &chunks[p].unique_ranks[lo..hi];
                urw[p] = &chunks[p].unique_rw[lo..hi];
                if std_err {
                    udw[p] = &chunks[p].unique_dw[lo..hi];
                }
                total_entries += hi - lo;
            }
            if total_entries == 0 {
                return;
            }

            let s_lo = ((ntree * s) / n_strips) as u32;
            let s_hi = ((ntree * (s + 1)) / n_strips) as u32;
            let strip_len = (s_hi - s_lo) as usize;

            // Sort `(dr << 32) | (p << 28) | pos` keeping equal `dr` in ascending `p` order.
            // Uses O(n) L1 counting sort for `strip_len <= 65_536` and stable radix sort otherwise.
            let sorted = if strip_len > 0 && strip_len <= 65_536 && total_entries < (1 << 28) {
                let mut counts = vec![0u32; strip_len];
                for ranks_p in ur.iter().take(p_count) {
                    for &r in *ranks_p {
                        // SAFETY: Strip bounds guarantee `s_lo <= r < s_hi`, so `(r - s_lo) < strip_len`.
                        unsafe {
                            *counts.get_unchecked_mut((r - s_lo) as usize) += 1;
                        }
                    }
                }
                let mut acc = 0u32;
                for slot in &mut counts {
                    let c = *slot;
                    *slot = acc;
                    acc += c;
                }
                let mut buf = vec![0u64; total_entries];
                for (p, ranks_p) in ur.iter().enumerate().take(p_count) {
                    let p_bits = (p as u64) << 28;
                    for (pos, &r) in ranks_p.iter().enumerate() {
                        let dr = (r - s_lo) as usize;
                        // SAFETY: `dr < strip_len == counts.len()` and prefix-summed `idx < total_entries == buf.len()`.
                        unsafe {
                            let c_slot = counts.get_unchecked_mut(dr);
                            let idx = *c_slot as usize;
                            *c_slot = (idx + 1) as u32;
                            *buf.get_unchecked_mut(idx) =
                                ((dr as u64) << 32) | p_bits | (pos as u64);
                        }
                    }
                }
                buf
            } else {
                let mut buf = Vec::with_capacity(total_entries);
                for (p, ranks_p) in ur.iter().enumerate().take(p_count) {
                    let p_bits = (p as u64) << 28;
                    for (pos, &r) in ranks_p.iter().enumerate() {
                        buf.push((((r - s_lo) as u64) << 32) | p_bits | (pos as u64));
                    }
                }
                radix_sort_high32(&mut buf, s_hi.saturating_sub(s_lo));
                buf
            };

            // Forward pass: exact pure-additive `below` (col 1) and `at` (col 2).
            let mut r_below = strip_r_below[s];
            let mut d_below = strip_d_below[s];
            let mut k = 0usize;
            while k < total_entries {
                // SAFETY: `k < total_entries == sorted.len()` and `end < total_entries` in the run scan;
                // each packed entry encodes a valid `(p, pos)` with `pos < ur[p].len() == urw[p].len() == rb_slices[p].len()`.
                let e0 = unsafe { *sorted.get_unchecked(k) };
                let dr = e0 >> 32;
                let mut end = k + 1;
                while end < total_entries && (unsafe { *sorted.get_unchecked(end) } >> 32) == dr {
                    end += 1;
                }
                if end == k + 1 {
                    let p = ((e0 >> 28) & 7) as usize;
                    let pos = (e0 & 0x0fff_ffff) as usize;
                    // SAFETY: `p < p_count` and `pos` came from iterating `0..ur[p].len()`.
                    let rw = unsafe { *urw[p].get_unchecked(pos) };
                    let rslot = unsafe { rb_slices[p].get_unchecked_mut(pos) };
                    rslot[1] = r_below[p];
                    rslot[2] = 0.0;
                    for slot in r_below.iter_mut().take(p_count).skip(p + 1) {
                        *slot += rw;
                    }
                    if std_err {
                        // SAFETY: When `std_err` is true, `udw[p]` and `da_slices[p]` have length `ur[p].len() > pos`.
                        let dw = unsafe { *udw[p].get_unchecked(pos) };
                        let dslot = unsafe { da_slices[p].get_unchecked_mut(pos) };
                        dslot[1] = d_below[p];
                        dslot[2] = 0.0;
                        for slot in d_below.iter_mut().take(p) {
                            *slot += dw;
                        }
                    }
                } else {
                    let (mut rw_here, mut dw_here) = ([0.0; MAX_CHUNKS], [0.0; MAX_CHUNKS]);
                    let mut pos_here = [0usize; MAX_CHUNKS];
                    let mut hit = 0u8;
                    for &e in &sorted[k..end] {
                        let p = ((e >> 28) & 7) as usize;
                        let pos = (e & 0x0fff_ffff) as usize;
                        pos_here[p] = pos;
                        // SAFETY: Packed `(p, pos)` satisfies `p < p_count` and `pos < urw[p].len()` (and `udw[p].len()` when `std_err`).
                        rw_here[p] = unsafe { *urw[p].get_unchecked(pos) };
                        if std_err {
                            dw_here[p] = unsafe { *udw[p].get_unchecked(pos) };
                        }
                        hit |= 1u8 << p;
                    }
                    let mut at_r = 0.0;
                    for p in 0..p_count {
                        if (hit & (1u8 << p)) != 0 {
                            // SAFETY: `pos_here[p]` was set from a valid entry for chunk `p`, so `< rb_slices[p].len()`.
                            let slot = unsafe { rb_slices[p].get_unchecked_mut(pos_here[p]) };
                            slot[1] = r_below[p];
                            slot[2] = at_r;
                        }
                        r_below[p] += at_r;
                        at_r += rw_here[p];
                    }
                    if std_err {
                        let mut at_d = 0.0;
                        for p in (0..p_count).rev() {
                            if (hit & (1u8 << p)) != 0 {
                                // SAFETY: `pos_here[p]` was set from a valid entry for chunk `p`, so `< da_slices[p].len()`.
                                let slot = unsafe { da_slices[p].get_unchecked_mut(pos_here[p]) };
                                slot[1] = d_below[p];
                                slot[2] = at_d;
                            }
                            d_below[p] += at_d;
                            at_d += dw_here[p];
                        }
                    }
                }
                k = end;
            }

            // Backward pass: exact pure-additive `above` (col 0).
            let mut r_above = strip_r_above[s];
            let mut d_above = strip_d_above[s];
            let mut hi = total_entries;
            while hi > 0 {
                // SAFETY: `0 < hi <= total_entries == sorted.len()` and `lo > 0` in the run scan.
                let e0 = unsafe { *sorted.get_unchecked(hi - 1) };
                let dr = e0 >> 32;
                let mut lo = hi - 1;
                while lo > 0 && (unsafe { *sorted.get_unchecked(lo - 1) } >> 32) == dr {
                    lo -= 1;
                }
                if lo + 1 == hi {
                    let p = ((e0 >> 28) & 7) as usize;
                    let pos = (e0 & 0x0fff_ffff) as usize;
                    // SAFETY: Packed `(p, pos)` satisfies `p < p_count` and `pos < urw[p].len() == rb_slices[p].len()`.
                    let rw = unsafe { *urw[p].get_unchecked(pos) };
                    unsafe {
                        rb_slices[p].get_unchecked_mut(pos)[0] = r_above[p];
                    }
                    for slot in r_above.iter_mut().take(p_count).skip(p + 1) {
                        *slot += rw;
                    }
                    if std_err {
                        // SAFETY: When `std_err` is true, `pos < udw[p].len() == da_slices[p].len()`.
                        let dw = unsafe { *udw[p].get_unchecked(pos) };
                        unsafe {
                            da_slices[p].get_unchecked_mut(pos)[0] = d_above[p];
                        }
                        for slot in d_above.iter_mut().take(p) {
                            *slot += dw;
                        }
                    }
                } else {
                    let (mut rw_here, mut dw_here) = ([0.0; MAX_CHUNKS], [0.0; MAX_CHUNKS]);
                    let mut pos_here = [0usize; MAX_CHUNKS];
                    let mut hit = 0u8;
                    for &e in &sorted[lo..hi] {
                        let p = ((e >> 28) & 7) as usize;
                        let pos = (e & 0x0fff_ffff) as usize;
                        pos_here[p] = pos;
                        // SAFETY: Packed `(p, pos)` satisfies `p < p_count` and `pos < urw[p].len()` (and `udw[p].len()` when `std_err`).
                        rw_here[p] = unsafe { *urw[p].get_unchecked(pos) };
                        if std_err {
                            dw_here[p] = unsafe { *udw[p].get_unchecked(pos) };
                        }
                        hit |= 1u8 << p;
                    }
                    let mut at_r = 0.0;
                    for p in 0..p_count {
                        if (hit & (1u8 << p)) != 0 {
                            // SAFETY: `pos_here[p]` was set from a valid entry for chunk `p`, so `< rb_slices[p].len()`.
                            unsafe {
                                rb_slices[p].get_unchecked_mut(pos_here[p])[0] = r_above[p];
                            }
                        }
                        r_above[p] += at_r;
                        at_r += rw_here[p];
                    }
                    if std_err {
                        let mut at_d = 0.0;
                        for p in (0..p_count).rev() {
                            if (hit & (1u8 << p)) != 0 {
                                // SAFETY: `pos_here[p]` was set from a valid entry for chunk `p`, so `< da_slices[p].len()`.
                                unsafe {
                                    da_slices[p].get_unchecked_mut(pos_here[p])[0] = d_above[p];
                                }
                            }
                            d_above[p] += at_d;
                            at_d += dw_here[p];
                        }
                    }
                }
                hi = lo;
            }
        });

    let mut r_before_total = [0.0; MAX_CHUNKS];
    let mut rw_acc = 0.0;
    for p in 0..p_count {
        r_before_total[p] = rw_acc;
        rw_acc += chunks[p].total_rw;
    }

    // Step C: Parallel local sweeps across all chunks.
    let chunk_results: Vec<ChunkSweepResult> = (0..p_count)
        .into_par_iter()
        .map(|p| {
            let (start, end) = (boundaries[p], boundaries[p + 1]);
            let ch = &chunks[p];
            let ntree_local = ch.unique_ranks.len();
            if !std_err {
                let mut tree = BTree8::default();
                tree.reset(ntree_local);
                let count = dispatch_mode!(
                    tree.mode(),
                    chunk_count_sweep(
                        &time_s[start..end],
                        &status_s[start..end],
                        &ch.local_rank,
                        &ch.chunk_w,
                        unit_wt,
                        &input.timewt[utime_start[p]..],
                        &r_before[p],
                        &mut tree,
                    )
                );
                return ChunkSweepResult {
                    count,
                    c5_local: 0.0,
                    c5_coeff: 0.0,
                    z2_total: 0.0,
                    imat3: Vec::new(),
                    imat5: Vec::new(),
                    resid: Vec::new(),
                };
            }
            let mut trees = PairedBTree8::default();
            trees.reset(ntree_local);
            let nevent_p = if ranks { nevent_count[p] } else { 0 };
            let mode = trees.mode();
            if full_influence {
                dispatch_mode!(
                    mode,
                    chunk_infl_sweep<true>(
                        &time_s[start..end],
                        &status_s[start..end],
                        &ch.local_rank,
                        &ch.chunk_w,
                        unit_wt,
                        &input.timewt[utime_start[p]..],
                        &r_before[p],
                        &d_after[p],
                        r_before_total[p],
                        nevent_p,
                        ranks,
                        &mut trees,
                    )
                )
            } else {
                dispatch_mode!(
                    mode,
                    chunk_infl_sweep<false>(
                        &time_s[start..end],
                        &status_s[start..end],
                        &ch.local_rank,
                        &ch.chunk_w,
                        unit_wt,
                        &input.timewt[utime_start[p]..],
                        &r_before[p],
                        &d_after[p],
                        r_before_total[p],
                        nevent_p,
                        ranks,
                        &mut trees,
                    )
                )
            }
        })
        .collect();

    // Step D: Combine counts, cvar (`count[5]`), influence, and ranks.
    let mut count = [0.0; 6];
    let mut z2_running = 0.0;
    for res in &chunk_results {
        for (dst, &src) in count.iter_mut().zip(&res.count).take(5) {
            *dst += src;
        }
        if res.c5_coeff != 0.0 {
            count[5] += res.c5_local + z2_running * res.c5_coeff;
        }
        z2_running += res.z2_total;
    }
    count[3] -= count[4];

    if !std_err {
        scratch.influence.clear();
        scratch.influence_3.clear();
        scratch.influence_3_sorted = false;
        scratch.resid.clear();
        return Some(count);
    }

    if !full_influence {
        scratch.influence.clear();
        scratch.influence_3.clear();
        scratch.influence_3.reserve(n);
        let dst_addr = scratch.influence_3.as_mut_ptr() as usize;
        (0..p_count).into_par_iter().for_each(|p| {
            let src = &chunk_results[p].imat3;
            // SAFETY: Chunk boundaries partition `0..n` into disjoint slices of length `src.len()`,
            // and `scratch.influence_3` reserved capacity `n`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    (dst_addr as *mut Infl3).add(boundaries[p]),
                    src.len(),
                );
            }
        });
        // SAFETY: Every disjoint chunk `boundaries[p]..boundaries[p + 1]` covering `0..n` was copied above.
        unsafe {
            scratch.influence_3.set_len(n);
        }
        scratch.influence_3_sorted = true;
    } else {
        scratch.influence_3.clear();
        scratch.influence_3_sorted = false;
        scratch.influence.clear();
        scratch.influence.resize(n, [0.0; 5]);
        let dst_addr = scratch.influence.as_mut_ptr() as usize;
        (0..p_count).into_par_iter().for_each(|p| {
            let start = boundaries[p];
            let dst = dst_addr as *mut [f64; 5];
            // SAFETY: `sort2` is a permutation of `0..n`, so each chunk writes disjoint
            // indices in `0..n` within `scratch.influence`.
            unsafe {
                for (k, &row) in chunk_results[p].imat5.iter().enumerate() {
                    *dst.add(sort2[start + k]) = row;
                }
            }
        });
    }

    scratch.resid.clear();
    if ranks {
        scratch.resid.resize(total_nevent, [0.0; 3]);
        for (p, res) in chunk_results.iter().enumerate() {
            let cnt = nevent_count[p];
            if cnt > 0 {
                let dst_start = total_nevent - nevent_start[p] - cnt;
                scratch.resid[dst_start..dst_start + cnt].copy_from_slice(&res.resid);
            }
        }
    }

    Some(count)
}

fn chunk_count_sweep<const MODE: u8>(
    time_s: &[f64],
    status_s: &[u8],
    local_rank: &[u32],
    chunk_w: &[f64],
    unit_wt: bool,
    timewt: &[f64],
    r_before: &[[f64; 3]],
    tree: &mut BTree8,
) -> [f64; 6] {
    let m = time_s.len();
    let mut count = [0.0; 6];
    let mut utime = 0usize;
    let mut i = 0usize;
    while i < m {
        if status_s[i] == 0 {
            let w = if unit_wt { 1.0 } else { chunk_w[i] };
            tree.addin_mode::<MODE>(local_rank[i] as usize, w);
            i += 1;
            continue;
        }
        let cur_time = time_s[i];
        let adjtimewt = timewt[utime];
        utime += 1;

        if i + 1 == m || time_s[i + 1] != cur_time {
            let lr = local_rank[i] as usize;
            let w = if unit_wt { 1.0 } else { chunk_w[i] };
            let wsum = add3(tree.walkup_and_addin_mode::<MODE>(lr, w), r_before[lr]);
            for c in 0..3 {
                count[c] += w * wsum[c] * adjtimewt;
            }
            i += 1;
            continue;
        }

        let mut end = i + 1;
        while end < m && time_s[end] == cur_time {
            end += 1;
        }
        let (mut dwt, mut dwt2) = (0.0, 0.0);
        let mut xsave = local_rank[i];
        let (mut prev_lr, mut prev_wsum) = (usize::MAX, [0.0; 3]);
        for k in i..end {
            let lr_u = local_rank[k];
            let lr = lr_u as usize;
            let wj = if unit_wt { 1.0 } else { chunk_w[k] };
            count[3] += wj * dwt * adjtimewt;
            dwt += wj;
            if lr_u != xsave {
                dwt2 = 0.0;
                xsave = lr_u;
            }
            count[4] += wj * dwt2 * adjtimewt;
            dwt2 += wj;

            let wsum = if lr == prev_lr {
                prev_wsum
            } else {
                let s = add3(tree.walkup_mode::<MODE>(lr), r_before[lr]);
                prev_lr = lr;
                prev_wsum = s;
                s
            };
            for c in 0..3 {
                count[c] += wj * wsum[c] * adjtimewt;
            }
        }
        for k in i..end {
            tree.addin_mode::<MODE>(
                local_rank[k] as usize,
                if unit_wt { 1.0 } else { chunk_w[k] },
            );
        }
        i = end;
    }
    count
}

fn chunk_infl_sweep<const MODE: u8, const FULL: bool>(
    time_s: &[f64],
    status_s: &[u8],
    local_rank: &[u32],
    chunk_w: &[f64],
    unit_wt: bool,
    timewt: &[f64],
    r_before: &[[f64; 3]],
    d_after: &[[f64; 3]],
    r_before_total: f64,
    nevent_p: usize,
    ranks: bool,
    trees: &mut PairedBTree8,
) -> ChunkSweepResult {
    let m = time_s.len();
    let mut count = [0.0; 6];
    let mut imat3: Vec<Infl3> = if FULL {
        Vec::new()
    } else {
        Vec::with_capacity(m)
    };
    let imat3_ptr = imat3.as_mut_ptr();
    let mut imat5: Vec<[f64; 5]> = if FULL { vec![[0.0; 5]; m] } else { Vec::new() };
    let mut resid = if ranks {
        vec![[0.0; 3]; nevent_p]
    } else {
        Vec::new()
    };
    let mut nevent_left = nevent_p;
    let (mut rank_nodes_buf, mut rank_wts_buf, mut rank_ab_buf) =
        (Vec::new(), Vec::new(), Vec::new());
    let (mut z2, mut c5_local, mut c5_coeff) = (0.0, 0.0, 0.0);
    let mut utime = 0usize;

    let mut i = 0usize;
    while i < m {
        if status_s[i] == 0 {
            let lr = local_rank[i] as usize;
            let w = if unit_wt { 1.0 } else { chunk_w[i] };
            let (death, risk_loc) = trees.walkup_both_add_risk_mode::<MODE>(lr, w);
            if FULL {
                enter_risk_set(&mut imat5[i], death);
            } else {
                // SAFETY: `imat3` has capacity `m` and `i < m`.
                unsafe {
                    imat3_ptr.add(i).write(Infl3 {
                        v: [-death[1], -death[0], -death[2]],
                        _pad: 0.0,
                    });
                }
            }
            z2 += cox_variance_term(w, add3(risk_loc, r_before[lr]));
            i += 1;
            continue;
        }

        let cur_time = time_s[i];
        let adjtimewt = timewt[utime];
        utime += 1;

        if i + 1 == m || time_s[i + 1] != cur_time {
            let lr = local_rank[i] as usize;
            let w = if unit_wt { 1.0 } else { chunk_w[i] };
            let (rb_loc, death_after, ra_loc) =
                trees.single_death_step_mode::<MODE>(lr, adjtimewt * w, w);
            let wsum = add3(rb_loc, r_before[lr]);
            for c in 0..3 {
                count[c] += w * wsum[c] * adjtimewt;
            }
            if FULL {
                let row = &mut imat5[i];
                for c in 0..3 {
                    row[c] += wsum[c] * adjtimewt;
                }
                enter_risk_set(row, death_after);
            } else {
                // SAFETY: `imat3` has capacity `m` and `i < m`.
                unsafe {
                    imat3_ptr.add(i).write(Infl3 {
                        v: [
                            wsum[0] * adjtimewt - death_after[1],
                            wsum[1] * adjtimewt - death_after[0],
                            wsum[2] * adjtimewt - death_after[2],
                        ],
                        _pad: 0.0,
                    });
                }
            }
            z2 += cox_variance_term(w, wsum);
            let risk_weight = r_before_total + trees.total_risk_mode::<MODE>();
            if risk_weight > 0.0 {
                let coeff = w * adjtimewt / risk_weight;
                c5_coeff += coeff;
                c5_local += coeff * z2;
            }
            if ranks {
                let ra = add3(ra_loc, r_before[lr]);
                nevent_left -= 1;
                resid[nevent_left] = [
                    if risk_weight > 0.0 {
                        (ra[0] - ra[1]) / risk_weight
                    } else {
                        0.0
                    },
                    risk_weight * adjtimewt,
                    w,
                ];
            }
            i += 1;
            continue;
        }

        let mut end = i + 1;
        while end < m && time_s[end] == cur_time {
            end += 1;
        }
        let (mut dwt, mut dwt2) = (0.0, 0.0);
        let mut xsave = local_rank[i];
        let mut j2 = i;
        if ranks {
            rank_nodes_buf.clear();
            rank_wts_buf.clear();
            rank_ab_buf.clear();
        }

        for j in i..end {
            let lr_u = local_rank[j];
            let lr = lr_u as usize;
            let wj = if unit_wt { 1.0 } else { chunk_w[j] };
            count[3] += wj * dwt * adjtimewt;
            dwt += wj;
            if lr_u != xsave {
                if FULL {
                    let w_j2 = if unit_wt { 1.0 } else { chunk_w[j2] };
                    if w_j2 < dwt2 {
                        while j2 < j {
                            let wk = if unit_wt { 1.0 } else { chunk_w[j2] };
                            imat5[j2][4] += (dwt2 - wk) * adjtimewt;
                            imat5[j2][3] -= (dwt2 - wk) * adjtimewt;
                            j2 += 1;
                        }
                    } else {
                        j2 = j;
                    }
                }
                dwt2 = 0.0;
                xsave = lr_u;
            }
            count[4] += wj * dwt2 * adjtimewt;
            dwt2 += wj;

            let wsum = add3(
                trees.walkup_risk_add_death_mode::<MODE>(lr, adjtimewt * wj),
                r_before[lr],
            );
            for c in 0..3 {
                count[c] += wj * wsum[c] * adjtimewt;
            }
            if FULL {
                let row = &mut imat5[j];
                for c in 0..3 {
                    row[c] += wsum[c] * adjtimewt;
                }
            } else {
                // SAFETY: `imat3` has capacity `m` and `j < end <= m`.
                unsafe {
                    imat3_ptr.add(j).write(Infl3 {
                        v: [
                            wsum[0] * adjtimewt,
                            wsum[1] * adjtimewt,
                            wsum[2] * adjtimewt,
                        ],
                        _pad: 0.0,
                    });
                }
            }
        }
        if FULL && (if unit_wt { 1.0 } else { chunk_w[j2] }) < dwt2 {
            while j2 < end {
                let wk = if unit_wt { 1.0 } else { chunk_w[j2] };
                imat5[j2][4] += (dwt2 - wk) * adjtimewt;
                imat5[j2][3] -= (dwt2 - wk) * adjtimewt;
                j2 += 1;
            }
        }

        for k in i..end {
            let lr = local_rank[k] as usize;
            let wj = if unit_wt { 1.0 } else { chunk_w[k] };
            let (death, risk_loc) = trees.walkup_both_add_risk_mode::<MODE>(lr, wj);
            let risk = add3(risk_loc, r_before[lr]);
            if ranks {
                rank_nodes_buf.push(lr);
                rank_wts_buf.push(wj);
                rank_ab_buf.push((risk[0], risk[1]));
            }
            if FULL {
                let row = &mut imat5[k];
                enter_risk_set(row, death);
                row[3] += (dwt - wj) * adjtimewt;
            } else {
                // SAFETY: Slot `k < end <= m` was initialized in the tied-death loop above.
                unsafe {
                    enter_risk_set3(&mut (*imat3_ptr.add(k)).v, death);
                }
            }
            z2 += cox_variance_term(wj, risk);
        }
        let risk_weight = r_before_total + trees.total_risk_mode::<MODE>();
        if risk_weight > 0.0 {
            let coeff = dwt * adjtimewt / risk_weight;
            c5_coeff += coeff;
            c5_local += coeff * z2;
        }
        if ranks {
            write_tied_ranks(
                &mut resid,
                &mut nevent_left,
                &rank_nodes_buf,
                &rank_wts_buf,
                &rank_ab_buf,
                risk_weight,
                risk_weight * adjtimewt,
            );
        }
        i = end;
    }

    let mut walks = trees.death_walkups();
    for (w_loc, &d_ext) in walks.iter_mut().zip(d_after) {
        w_loc[0] += d_ext[0];
        w_loc[1] += d_ext[1];
        w_loc[2] += d_ext[2];
    }
    if FULL {
        for (row, &lr) in imat5.iter_mut().zip(local_rank) {
            leave_risk_set(row, walks[lr as usize]);
        }
    } else {
        // SAFETY: Every slot `0..m` of `imat3` was written during the chunk sweep above.
        unsafe {
            imat3.set_len(m);
        }
        for (row, &lr) in imat3.iter_mut().zip(local_rank) {
            leave_risk_set3(&mut row.v, walks[lr as usize]);
        }
    }
    ChunkSweepResult {
        count,
        c5_local,
        c5_coeff,
        z2_total: z2,
        imat3,
        imat5,
        resid,
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct FastKm {
    pub(crate) etime: Vec<f64>,
    pub(crate) surv: Vec<f64>,
    pub(crate) censor: Vec<f64>,
    pub(crate) nrisk: Vec<f64>,
}

/// Fast Kaplan–Meier pass reading pre-gathered `stop_sorted`, `status_sorted`,
/// `start_sorted`, and `wt_start_sorted` sequentially.
pub(crate) fn fastkm_sorted(
    start_sorted: Option<&[f64]>,
    wt_start_sorted: Option<&[f64]>,
    stop_sorted: &[f64],
    status_sorted: &[u8],
    weight: &[f64],
    unit_weights: bool,
    sort_start: Option<&[usize]>,
    sort_stop: &[usize],
) -> FastKm {
    let n = stop_sorted.len();
    let mut out = FastKm::default();
    if n == 0 {
        return out;
    }
    let mut ncount = vec![0.0; n];
    let mut dcount = vec![0.0; n];
    let mut ccount = vec![0.0; n];
    let mut nevent = 0;
    match (start_sorted, sort_start) {
        (Some(start_s), Some(sort1)) => {
            let (mut ntemp, mut k, mut i) = (0.0, 0, 0);
            while i < n {
                let dtime = stop_sorted[i];
                while k < n && start_s[k] >= dtime {
                    let w = if unit_weights {
                        1.0
                    } else if let Some(ws) = wt_start_sorted {
                        ws[k]
                    } else {
                        weight[sort1[k]]
                    };
                    ntemp -= w;
                    k += 1;
                }
                let (mut dtemp, mut death_here) = (0.0, false);
                while i < n && stop_sorted[i] == dtime {
                    let w = row_wt(weight, unit_weights, sort_stop[i]);
                    ntemp += w;
                    if status_sorted[i] == 1 {
                        dtemp += w;
                        death_here = true;
                    }
                    ncount[i] = ntemp;
                    dcount[i] = dtemp;
                    i += 1;
                }
                nevent += usize::from(death_here);
            }
        }
        _ => {
            let mut dtime = stop_sorted[0];
            let (mut ntemp, mut dtemp, mut ctemp, mut death_here) = (0.0, 0.0, 0.0, false);
            for i in 0..n {
                let t = stop_sorted[i];
                if dtime != t {
                    dtemp = 0.0;
                    ctemp = 0.0;
                    dtime = t;
                    nevent += usize::from(death_here);
                    death_here = false;
                }
                let w = row_wt(weight, unit_weights, sort_stop[i]);
                ntemp += w;
                if status_sorted[i] == 0 {
                    ctemp += w;
                } else {
                    dtemp += w;
                    death_here = true;
                }
                ncount[i] = ntemp;
                dcount[i] = dtemp;
                ccount[i] = ctemp;
            }
            nevent += usize::from(death_here);
        }
    }

    out.etime.reserve(nevent);
    out.nrisk.reserve(nevent);
    out.surv.reserve(nevent);
    out.censor.reserve(nevent);
    let (mut stemp, mut gtemp) = (1.0, 1.0);
    let (mut dtime, mut ctime) = (f64::NAN, f64::NAN);
    let (mut dfirst, mut cfirst) = (true, true);
    for i in (0..n).rev() {
        if out.etime.len() == nevent {
            break;
        }
        let t = stop_sorted[i];
        let s = status_sorted[i];
        if s == 1 && (dfirst || t != dtime) {
            dtime = t;
            dfirst = false;
            out.nrisk.push(ncount[i]);
            out.surv.push(stemp);
            out.censor.push(gtemp);
            out.etime.push(dtime);
            if ncount[i] > 0.0 {
                stemp *= (ncount[i] - dcount[i]) / ncount[i];
            }
        }
        if start_sorted.is_none() && s == 0 && (cfirst || t != ctime) {
            ctime = t;
            cfirst = false;
            if ncount[i] > 0.0 {
                gtemp *= (ncount[i] - ccount[i]) / ncount[i];
            }
        }
    }
    out
}

#[cfg(test)]
struct SweepInput<'a> {
    start: Option<&'a [f64]>,
    stop: &'a [f64],
    status: &'a [i32],
    node: &'a [usize],
    weight: &'a [f64],
    timewt: &'a [f64],
    sort_start: Option<&'a [usize]>,
    sort_stop: &'a [usize],
}

#[cfg(test)]
fn concordance_sweep(input: &SweepInput<'_>, std_err: bool, ranks: bool) -> SweepOutput {
    let n = input.stop.len();
    let ntree = input.node.iter().map(|&x| x + 1).max().unwrap_or(0);
    let (x, wt, time, status, sort2) = (
        input.node,
        input.weight,
        input.stop,
        input.status,
        input.sort_stop,
    );
    if !std_err {
        let mut tree = RankTree::new(ntree);
        let mut count = [0.0; 6];
        let (mut utime, mut i2, mut i) = (0, 0, 0);
        while i < n {
            let ii = sort2[i];
            if status[ii] == 0 {
                tree.addin(x[ii], wt[ii]);
                i += 1;
                continue;
            }
            if let (Some(start), Some(sort1)) = (input.start, input.sort_start) {
                while i2 < n && start[sort1[i2]] >= time[ii] {
                    tree.addin(x[sort1[i2]], -wt[sort1[i2]]);
                    i2 += 1;
                }
            }
            let (mut ndeath, mut dwt, mut dwt2, mut xsave) = (0, 0.0, 0.0, x[ii]);
            let adjtimewt = input.timewt[utime];
            utime += 1;
            let mut j = i;
            while j < n && time[sort2[j]] == time[ii] {
                let jj = sort2[j];
                ndeath += 1;
                count[3] += wt[jj] * dwt * adjtimewt;
                dwt += wt[jj];
                if x[jj] != xsave {
                    dwt2 = 0.0;
                    xsave = x[jj];
                }
                count[4] += wt[jj] * dwt2 * adjtimewt;
                dwt2 += wt[jj];
                let wsum = tree.walkup(x[jj]);
                for k in 0..3 {
                    count[k] += wt[jj] * wsum[k] * adjtimewt;
                }
                j += 1;
            }
            for &jj in &sort2[i..i + ndeath] {
                tree.addin(x[jj], wt[jj]);
            }
            i += ndeath;
        }
        count[3] -= count[4];
        return SweepOutput {
            count,
            influence: Vec::new(),
            resid: Vec::new(),
        };
    }

    let nevent = status.iter().filter(|&&s| s == 1).count();
    let mut trees = PairedRankTree::new(ntree);
    let mut count = [0.0; 6];
    let mut imat = vec![[0.0; 5]; n];
    let mut resid = vec![[0.0; 3]; if ranks { nevent } else { 0 }];
    let (mut nevent_left, mut z2, mut utime, mut i2, mut i) = (nevent, 0.0, 0, 0, 0);
    while i < n {
        let ii = sort2[i];
        if status[ii] == 0 {
            let (death, risk) = trees.walkup_both_add_risk(x[ii], wt[ii]);
            enter_risk_set(&mut imat[ii], death);
            z2 += cox_variance_term(wt[ii], risk);
            i += 1;
            continue;
        }
        if let (Some(start), Some(sort1)) = (input.start, input.sort_start) {
            while i2 < n && start[sort1[i2]] >= time[ii] {
                let jj = sort1[i2];
                let (death, risk) = trees.walkup_death_add_risk_walkup_risk(x[jj], -wt[jj]);
                leave_risk_set(&mut imat[jj], death);
                z2 -= cox_variance_term(wt[jj], risk);
                i2 += 1;
            }
        }
        let (mut ndeath, mut dwt, mut dwt2, mut xsave, mut j2) = (0, 0.0, 0.0, x[ii], i);
        let adjtimewt = input.timewt[utime];
        utime += 1;
        let mut j = i;
        while j < n && time[sort2[j]] == time[ii] {
            let jj = sort2[j];
            ndeath += 1;
            count[3] += wt[jj] * dwt * adjtimewt;
            dwt += wt[jj];
            if x[jj] != xsave {
                if wt[sort2[j2]] < dwt2 {
                    while j2 < j {
                        let kk = sort2[j2];
                        imat[kk][4] += (dwt2 - wt[kk]) * adjtimewt;
                        imat[kk][3] -= (dwt2 - wt[kk]) * adjtimewt;
                        j2 += 1;
                    }
                } else {
                    j2 = j;
                }
                dwt2 = 0.0;
                xsave = x[jj];
            }
            count[4] += wt[jj] * dwt2 * adjtimewt;
            dwt2 += wt[jj];
            let wsum = trees.walkup_risk_add_death(x[jj], adjtimewt * wt[jj]);
            for k in 0..3 {
                count[k] += wt[jj] * wsum[k] * adjtimewt;
                imat[jj][k] += wsum[k] * adjtimewt;
            }
            j += 1;
        }
        if wt[sort2[j2]] < dwt2 {
            while j2 < j {
                let kk = sort2[j2];
                imat[kk][4] += (dwt2 - wt[kk]) * adjtimewt;
                imat[kk][3] -= (dwt2 - wt[kk]) * adjtimewt;
                j2 += 1;
            }
        }
        for &jj in &sort2[i..i + ndeath] {
            let (death, risk) = trees.walkup_both_add_risk(x[jj], wt[jj]);
            enter_risk_set(&mut imat[jj], death);
            imat[jj][3] += (dwt - wt[jj]) * adjtimewt;
            z2 += cox_variance_term(wt[jj], risk);
        }
        let risk_weight = trees.total_risk();
        if risk_weight > 0.0 {
            count[5] += dwt * adjtimewt * z2 / risk_weight;
        }
        if ranks {
            for &jj in &sort2[i..i + ndeath] {
                let wsum = trees.walkup_risk(x[jj]);
                nevent_left -= 1;
                resid[nevent_left] = [
                    if risk_weight > 0.0 {
                        (wsum[0] - wsum[1]) / risk_weight
                    } else {
                        0.0
                    },
                    risk_weight * adjtimewt,
                    wt[jj],
                ];
            }
        }
        i += ndeath;
    }
    match input.sort_start {
        None => {
            let walks = trees.death_walkups();
            for (row, &node) in imat.iter_mut().zip(x) {
                leave_risk_set(row, walks[node]);
            }
        }
        Some(sort1) => {
            let remaining = &sort1[i2..];
            if remaining.len() >= ntree {
                let walks = trees.death_walkups();
                for &ii in remaining {
                    leave_risk_set(&mut imat[ii], walks[x[ii]]);
                }
            } else {
                for &ii in remaining {
                    leave_risk_set(&mut imat[ii], trees.walkup_death(x[ii]));
                }
            }
        }
    }
    count[3] -= count[4];
    SweepOutput {
        count,
        influence: imat,
        resid,
    }
}

#[cfg(test)]
fn fastkm(
    start: Option<&[f64]>,
    stop: &[f64],
    status: &[i32],
    weight: &[f64],
    sort_start: Option<&[usize]>,
    sort_stop: &[usize],
) -> FastKm {
    let stop_sorted: Vec<f64> = sort_stop.iter().map(|&r| stop[r]).collect();
    let status_sorted: Vec<u8> = sort_stop
        .iter()
        .map(|&r| u8::from(status[r] == 1))
        .collect();
    let start_sorted: Option<Vec<f64>> =
        start.and_then(|s| sort_start.map(|ord| ord.iter().map(|&r| s[r]).collect()));
    fastkm_sorted(
        start_sorted.as_deref(),
        None,
        &stop_sorted,
        &status_sorted,
        weight,
        false,
        sort_start,
        sort_stop,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::concordance::rank_tree::btree;
    use crate::internal::rng::Rng;

    fn sweep_right(time: &[f64], status: &[i32], x: &[f64], std_err: bool) -> SweepOutput {
        let n = time.len();
        let mut levels = x.to_vec();
        levels.sort_by(f64::total_cmp);
        levels.dedup();
        let tree = btree(levels.len());
        let node: Vec<usize> = x
            .iter()
            .map(|v| tree[levels.partition_point(|l| l < v)])
            .collect();
        let mut sort_stop: Vec<usize> = (0..n).collect();
        sort_stop.sort_by(|&a, &b| {
            time[b]
                .total_cmp(&time[a])
                .then_with(|| status[a].cmp(&status[b]))
                .then_with(|| x[a].total_cmp(&x[b]))
        });
        let mut etimes: Vec<f64> = (0..n)
            .filter(|&i| status[i] == 1)
            .map(|i| time[i])
            .collect();
        etimes.sort_by(f64::total_cmp);
        etimes.dedup();
        let timewt = vec![1.0; etimes.len()];
        let weight = vec![1.0; n];
        concordance_sweep(
            &SweepInput {
                start: None,
                stop: time,
                status,
                node: &node,
                weight: &weight,
                timewt: &timewt,
                sort_start: None,
                sort_stop: &sort_stop,
            },
            std_err,
            true,
        )
    }

    #[test]
    fn sweep_counts_match_pairwise_enumeration() {
        let time = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0];
        let status = [1, 1, 0, 1, 1, 1, 0, 1];
        let x = [0.5, 0.2, 0.5, 0.9, 0.2, 0.7, 0.1, 0.9];
        let (mut c, mut d, mut tx, mut ty, mut txy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..8 {
            for j in 0..8 {
                if i == j || status[i] != 1 {
                    continue;
                }
                if time[j] > time[i] || (time[j] == time[i] && status[j] == 0) {
                    if x[j] > x[i] {
                        c += 1.0;
                    } else if x[j] < x[i] {
                        d += 1.0;
                    } else {
                        tx += 1.0;
                    }
                } else if time[j] == time[i] && status[j] == 1 && j > i {
                    if x[j] == x[i] {
                        txy += 1.0;
                    } else {
                        ty += 1.0;
                    }
                }
            }
        }
        for std_err in [false, true] {
            let out = sweep_right(&time, &status, &x, std_err);
            assert_eq!(&out.count[..5], &[c, d, tx, ty, txy], "std_err = {std_err}");
        }
        let full = sweep_right(&time, &status, &x, true);
        assert_eq!(full.influence.len(), 8);
        assert_eq!(full.resid.len(), 6);
        for k in 0..5 {
            let total: f64 = full.influence.iter().map(|row| row[k]).sum();
            assert!(
                (total - 2.0 * full.count[k]).abs() < 1e-12,
                "influence column {k}"
            );
        }
        let fast = sweep_right(&time, &status, &x, false);
        assert!(fast.influence.is_empty() && fast.resid.is_empty());
    }

    fn separate_tree_sweep(input: &SweepInput<'_>, std_err: bool, ranks: bool) -> SweepOutput {
        let n = input.stop.len();
        let ntree = input.node.iter().map(|&x| x + 1).max().unwrap_or(0);
        let nevent = input.status.iter().filter(|&&s| s == 1).count();
        let (x, wt, time, status, sort2) = (
            input.node,
            input.weight,
            input.stop,
            input.status,
            input.sort_stop,
        );
        let mut tree = RankTree::new(ntree);
        let mut dtree = RankTree::new(ntree);
        let mut count = [0.0; 6];
        let mut imat = vec![[0.0; 5]; if std_err { n } else { 0 }];
        let mut resid = vec![[0.0; 3]; if std_err && ranks { nevent } else { 0 }];
        let (mut nevent_left, mut z2, mut utime, mut i2, mut i) = (nevent, 0.0, 0, 0, 0);

        while i < n {
            let ii = sort2[i];
            if status[ii] == 0 {
                if std_err {
                    enter_risk_set(&mut imat[ii], dtree.walkup(x[ii]));
                    z2 += cox_variance_term(wt[ii], tree.walkup(x[ii]));
                }
                tree.addin(x[ii], wt[ii]);
                i += 1;
                continue;
            }
            if let (Some(start), Some(sort1)) = (input.start, input.sort_start) {
                while i2 < n && start[sort1[i2]] >= time[ii] {
                    let jj = sort1[i2];
                    if std_err {
                        leave_risk_set(&mut imat[jj], dtree.walkup(x[jj]));
                    }
                    tree.addin(x[jj], -wt[jj]);
                    if std_err {
                        z2 -= cox_variance_term(wt[jj], tree.walkup(x[jj]));
                    }
                    i2 += 1;
                }
            }
            let (mut ndeath, mut dwt, mut dwt2, mut xsave, mut j2) = (0, 0.0, 0.0, x[ii], i);
            let adjtimewt = input.timewt[utime];
            utime += 1;
            let mut j = i;
            while j < n && time[sort2[j]] == time[ii] {
                let jj = sort2[j];
                ndeath += 1;
                count[3] += wt[jj] * dwt * adjtimewt;
                dwt += wt[jj];
                if x[jj] != xsave {
                    if std_err && wt[sort2[j2]] < dwt2 {
                        while j2 < j {
                            let kk = sort2[j2];
                            imat[kk][4] += (dwt2 - wt[kk]) * adjtimewt;
                            imat[kk][3] -= (dwt2 - wt[kk]) * adjtimewt;
                            j2 += 1;
                        }
                    } else {
                        j2 = j;
                    }
                    dwt2 = 0.0;
                    xsave = x[jj];
                }
                count[4] += wt[jj] * dwt2 * adjtimewt;
                dwt2 += wt[jj];
                let wsum = tree.walkup(x[jj]);
                for k in 0..3 {
                    count[k] += wt[jj] * wsum[k] * adjtimewt;
                    if std_err {
                        imat[jj][k] += wsum[k] * adjtimewt;
                    }
                }
                if std_err {
                    dtree.addin(x[jj], adjtimewt * wt[jj]);
                }
                j += 1;
            }
            if std_err && wt[sort2[j2]] < dwt2 {
                while j2 < j {
                    let kk = sort2[j2];
                    imat[kk][4] += (dwt2 - wt[kk]) * adjtimewt;
                    imat[kk][3] -= (dwt2 - wt[kk]) * adjtimewt;
                    j2 += 1;
                }
            }
            for &jj in &sort2[i..i + ndeath] {
                if std_err {
                    enter_risk_set(&mut imat[jj], dtree.walkup(x[jj]));
                    imat[jj][3] += (dwt - wt[jj]) * adjtimewt;
                    z2 += cox_variance_term(wt[jj], tree.walkup(x[jj]));
                }
                tree.addin(x[jj], wt[jj]);
            }
            if std_err {
                let risk_weight = tree.total();
                if risk_weight > 0.0 {
                    count[5] += dwt * adjtimewt * z2 / risk_weight;
                }
                if ranks {
                    for &jj in &sort2[i..i + ndeath] {
                        let wsum = tree.walkup(x[jj]);
                        nevent_left -= 1;
                        resid[nevent_left] = [
                            if risk_weight > 0.0 {
                                (wsum[0] - wsum[1]) / risk_weight
                            } else {
                                0.0
                            },
                            risk_weight * adjtimewt,
                            wt[jj],
                        ];
                    }
                }
            }
            i += ndeath;
        }
        if std_err {
            let remaining: &[usize] = match input.sort_start {
                Some(sort1) => &sort1[i2..],
                None => sort2,
            };
            for &ii in remaining {
                leave_risk_set(&mut imat[ii], dtree.walkup(x[ii]));
            }
        }
        count[3] -= count[4];
        SweepOutput {
            count,
            influence: imat,
            resid,
        }
    }

    fn assert_same_bits(actual: &SweepOutput, expected: &SweepOutput, case: &str) {
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&actual.count), bits(&expected.count), "count {case}");
        assert_eq!(
            bits(actual.influence.as_flattened()),
            bits(expected.influence.as_flattened()),
            "influence {case}"
        );
        assert_eq!(
            bits(actual.resid.as_flattened()),
            bits(expected.resid.as_flattened()),
            "resid {case}"
        );
    }

    #[test]
    fn sweep_matches_the_separate_tree_sweep_bit_for_bit() {
        let mut rng = Rng::with_seed(0x00c0_ffee);
        let mut settled = [0usize; 2];
        for trial in 0..3000 {
            let n = 1 + rng.usize(0..if trial % 10 == 0 { 300 } else { 40 });
            let ntime = 1 + rng.usize(0..n + 2);
            let nx = 1 + rng.usize(0..if trial % 2 == 0 { 3 } else { n + 2 });
            let counting = trial % 3 == 0;
            let stop: Vec<f64> = (0..n).map(|_| (1 + rng.usize(0..ntime)) as f64).collect();
            let status: Vec<i32> = (0..n).map(|_| i32::from(rng.usize(0..3) != 0)).collect();
            let risk: Vec<f64> = (0..n).map(|_| rng.usize(0..nx) as f64 * 0.37).collect();
            let weight: Vec<f64> = (0..n)
                .map(|_| match (trial % 4, rng.usize(0..5)) {
                    (0, _) => 1.0,
                    (_, 0) => 0.0,
                    (_, 1) => 1.0,
                    _ => rng.f64() * 3.0,
                })
                .collect();
            let start: Option<Vec<f64>> = counting.then(|| {
                let lag = 1 + rng.usize(0..4);
                stop.iter()
                    .map(|&s| (s - rng.usize(1..=lag) as f64).max(-1.0))
                    .collect()
            });
            let mut levels = risk.clone();
            levels.sort_by(f64::total_cmp);
            levels.dedup();
            let tree = btree(levels.len());
            let node: Vec<usize> = risk
                .iter()
                .map(|v| tree[levels.partition_point(|l| l < v)])
                .collect();
            let mut sort_stop: Vec<usize> = (0..n).collect();
            sort_stop.sort_by(|&a, &b| {
                stop[b]
                    .total_cmp(&stop[a])
                    .then_with(|| status[a].cmp(&status[b]))
                    .then_with(|| risk[a].total_cmp(&risk[b]))
            });
            let sort_start: Option<Vec<usize>> = start.as_ref().map(|start| {
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| start[b].total_cmp(&start[a]));
                order
            });
            let mut etimes: Vec<f64> = (0..n)
                .filter(|&i| status[i] == 1)
                .map(|i| stop[i])
                .collect();
            etimes.sort_by(f64::total_cmp);
            etimes.dedup();
            if etimes.is_empty() {
                continue;
            }
            let timewt: Vec<f64> = etimes
                .iter()
                .map(|_| match (trial % 5, rng.usize(0..6)) {
                    (0, _) => 1.0,
                    (_, 0) => 0.0,
                    _ => rng.f64() * 2.0,
                })
                .collect();
            let input = SweepInput {
                start: start.as_deref(),
                stop: &stop,
                status: &status,
                node: &node,
                weight: &weight,
                timewt: &timewt,
                sort_start: sort_start.as_deref(),
                sort_stop: &sort_stop,
            };
            if let Some(start) = &start {
                let still_at_risk = start.iter().filter(|&&entry| entry < etimes[0]).count();
                settled[usize::from(still_at_risk >= levels.len())] += 1;
            }
            for (std_err, ranks) in [(true, true), (true, false), (false, true), (false, false)] {
                assert_same_bits(
                    &concordance_sweep(&input, std_err, ranks),
                    &separate_tree_sweep(&input, std_err, ranks),
                    &format!("trial {trial} counting {counting} std_err {std_err} ranks {ranks}"),
                );
            }
        }
        assert!(settled.iter().all(|&cases| cases > 50), "{settled:?}");
    }

    #[test]
    fn fastkm_matches_kaplan_meier() {
        let time: [f64; 6] = [1.0, 2.0, 2.0, 3.0, 4.0, 5.0];
        let status = [1, 0, 1, 1, 0, 1];
        let weight = [1.0; 6];
        let mut sort_stop: Vec<usize> = (0..6).collect();
        sort_stop.sort_by(|&a, &b| {
            time[b]
                .total_cmp(&time[a])
                .then_with(|| status[a].cmp(&status[b]))
        });
        let km = fastkm(None, &time, &status, &weight, None, &sort_stop);
        assert_eq!(km.etime, vec![1.0, 2.0, 3.0, 5.0]);
        assert_eq!(km.nrisk, vec![6.0, 5.0, 3.0, 1.0]);
        let s2 = 5.0 / 6.0;
        let s3 = s2 * 4.0 / 5.0;
        let s5 = s3 * 2.0 / 3.0;
        for (actual, expected) in km.surv.iter().zip([1.0, s2, s3, s5]) {
            assert!((actual - expected).abs() < 1e-12);
        }
        for (actual, expected) in km.censor.iter().zip([1.0, 1.0, 0.75, 0.375]) {
            assert!((actual - expected).abs() < 1e-12);
        }
        let start: [f64; 6] = [0.0; 6];
        let mut sort_start: Vec<usize> = (0..6).collect();
        sort_start.sort_by(|&a, &b| start[b].total_cmp(&start[a]));
        let km2 = fastkm(
            Some(&start),
            &time,
            &status,
            &weight,
            Some(&sort_start),
            &sort_stop,
        );
        assert_eq!(
            (km2.etime, km2.nrisk, km2.surv),
            (km.etime, km.nrisk, km.surv)
        );
        assert!(km2.censor.iter().all(|&g| g == 1.0));
    }

    #[test]
    fn fastkm_emits_every_death_time_whatever_the_weights() {
        let time: [f64; 8] = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0];
        let status = [1, 1, 0, 1, 1, 1, 0, 1];
        let weight = [1.0, 2.0, 0.5, 0.0, 1.0, 2.0, 0.5, 0.0];
        let mut sort_stop: Vec<usize> = (0..8).collect();
        sort_stop.sort_by(|&a, &b| {
            time[b]
                .total_cmp(&time[a])
                .then_with(|| status[a].cmp(&status[b]))
        });
        let km = fastkm(None, &time, &status, &weight, None, &sort_stop);
        assert_eq!(km.etime, vec![1.0, 2.0, 3.0, 4.0, 6.0]);
        assert_eq!(km.nrisk, vec![7.0, 6.0, 3.5, 3.5, 0.0]);
        let s2 = 6.0 / 7.0;
        let s3 = s2 * 4.0 / 6.0;
        let s6 = s3 * 0.5 / 3.5;
        for (actual, expected) in km.surv.iter().zip([1.0, s2, s3, s3, s6]) {
            assert!((actual - expected).abs() < 1e-12, "{:?}", km.surv);
        }
        for (actual, expected) in km.censor.iter().zip([1.0, 1.0, 0.875, 0.875, 0.0]) {
            assert!((actual - expected).abs() < 1e-12, "{:?}", km.censor);
        }
        assert!(km.surv.iter().chain(&km.censor).all(|v| v.is_finite()));
        let start: [f64; 8] = [0.0; 8];
        let mut sort_start: Vec<usize> = (0..8).collect();
        sort_start.sort_by(|&a, &b| start[b].total_cmp(&start[a]));
        let km2 = fastkm(
            Some(&start),
            &time,
            &status,
            &weight,
            Some(&sort_start),
            &sort_stop,
        );
        assert_eq!(
            (km2.etime, km2.nrisk, km2.surv),
            (km.etime, km.nrisk, km.surv)
        );
    }

    #[test]
    fn parallel_right_sweep_matches_serial_sweep() {
        let mut rng = Rng::with_seed(0x9a11_e101);
        let n = 26_000usize;
        let stop: Vec<f64> = (0..n).map(|_| (1 + rng.usize(0..400)) as f64).collect();
        let status: Vec<i32> = (0..n).map(|_| i32::from(rng.usize(0..3) != 0)).collect();
        let risk: Vec<f64> = (0..n)
            .map(|i| {
                if i % 5 == 0 {
                    (i % 127) as f64
                } else {
                    rng.f64() * 1000.0
                }
            })
            .collect();
        let mut levels = risk.clone();
        levels.sort_by(f64::total_cmp);
        levels.dedup();
        let ranks_u32: Vec<u32> = risk
            .iter()
            .map(|v| levels.partition_point(|l| l < v) as u32)
            .collect();
        let mut sort_stop: Vec<usize> = (0..n).collect();
        sort_stop.sort_by(|&a, &b| {
            stop[b]
                .total_cmp(&stop[a])
                .then_with(|| status[a].cmp(&status[b]))
                .then_with(|| ranks_u32[a].cmp(&ranks_u32[b]))
                .then_with(|| a.cmp(&b))
        });
        let stop_sorted: Vec<f64> = sort_stop.iter().map(|&r| stop[r]).collect();
        let status_sorted: Vec<u8> = sort_stop
            .iter()
            .map(|&r| u8::from(status[r] == 1))
            .collect();
        let nevent = status.iter().filter(|&&s| s == 1).count();
        let mut n_etime = 0usize;
        let mut last = None;
        for i in (0..n).rev() {
            if status_sorted[i] == 1 && last != Some(stop_sorted[i]) {
                last = Some(stop_sorted[i]);
                n_etime += 1;
            }
        }
        let dyadic_wt: Vec<f64> = (0..n).map(|i| 0.5 + (i % 7) as f64 * 0.25).collect();
        let dyadic_tw = vec![1.0; n_etime];
        let (mut s_ser, mut s_par) = (SweepScratch::default(), SweepScratch::default());

        for &unit_weights in &[true, false] {
            let inp = SortedSweepInput {
                start_sorted: None,
                wt_start_sorted: None,
                stop_sorted: &stop_sorted,
                status_sorted: &status_sorted,
                node: &ranks_u32,
                ntree: levels.len(),
                nevent,
                weight: if unit_weights { &[] } else { &dyadic_wt },
                unit_weights,
                timewt: &dyadic_tw,
                sort_start: None,
                sort_stop: &sort_stop,
            };
            for &(std_err, ranks, full) in &[
                (false, false, false),
                (true, false, false),
                (true, true, false),
                (true, true, true),
            ] {
                let c_ser =
                    concordance_sweep_prefix_serial_into(&inp, std_err, ranks, full, &mut s_ser);
                let c_par =
                    concordance_sweep_parallel_right_into(&inp, std_err, ranks, full, &mut s_par)
                        .expect("parallel path active");
                for k in 0..5 {
                    assert_eq!(c_ser[k].to_bits(), c_par[k].to_bits(), "k={k}");
                }
                assert!((c_ser[5] - c_par[5]).abs() <= 1e-9 * c_ser[5].abs().max(1.0));
                if std_err && !full {
                    for (a, b) in s_ser.influence_3.iter().zip(&s_par.influence_3) {
                        for k in 0..3 {
                            assert_eq!(a.v[k].to_bits(), b.v[k].to_bits());
                        }
                    }
                } else if std_err {
                    for (a, b) in s_ser.influence.iter().zip(&s_par.influence) {
                        for k in 0..5 {
                            assert_eq!(a[k].to_bits(), b[k].to_bits());
                        }
                    }
                }
                if std_err && ranks {
                    for (a, b) in s_ser.resid.iter().zip(&s_par.resid) {
                        for k in 0..3 {
                            assert!((a[k] - b[k]).abs() <= 1e-12 * a[k].abs().max(1.0));
                        }
                    }
                }
            }
        }
    }
}
