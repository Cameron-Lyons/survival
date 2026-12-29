use crate::concordance::kernels::{
    FastKm, Infl3, SortedSweepInput, SweepOutput, SweepScratch, concordance_sweep_prefix_into,
    fastkm_sorted,
};
use crate::concordance::order::{
    OrderScratch, PredictorRanks, aeq_and_presort_times, descending_time_order, ordered_bits,
    resort_ties_u32_into, sweep_order_with_presorted_u32,
};
use crate::core::strata_order::{SurvResponse, rowsum, stratum_groups, validate_intervals};
use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::simd::{dot_product, sum_of_squares};
use crate::internal::validation::{
    validate_binary_i32, validate_finite, validate_length, validate_non_negative,
};
use ndarray::{Array2, ArrayView2};
use pyo3::prelude::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeWeight {
    N,
    S,
    SOverG,
    NOverG2,
    I,
}

impl TimeWeight {
    pub fn parse(name: &str) -> SurvivalResult<Self> {
        match name {
            "n" => Ok(Self::N),
            "S" => Ok(Self::S),
            "S/G" => Ok(Self::SOverG),
            "n/G2" => Ok(Self::NOverG2),
            "I" => Ok(Self::I),
            other => Err(SurvivalError::invalid_input(format!(
                "timewt must be one of \"n\", \"S\", \"S/G\", \"n/G2\", \"I\", got {other:?}"
            ))),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ConcordanceOptions {
    pub timewt: TimeWeight,
    pub ymin: Option<f64>,
    pub ymax: Option<f64>,
    pub influence: u8,
    pub ranks: bool,
    pub reverse: bool,
    pub timefix: bool,
    pub keepstrata: usize,
    pub std_err: bool,
}

impl Default for ConcordanceOptions {
    fn default() -> Self {
        Self {
            timewt: TimeWeight::N,
            ymin: None,
            ymax: None,
            influence: 0,
            ranks: false,
            reverse: false,
            timefix: true,
            keepstrata: 10,
            std_err: true,
        }
    }
}

#[doc = " The five pair counts of one predictor (or one stratum)."]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ConcordanceCounts {
    #[pyo3(get)]
    pub concordant: f64,
    #[pyo3(get)]
    pub discordant: f64,
    #[pyo3(get)]
    pub tied_x: f64,
    #[pyo3(get)]
    pub tied_y: f64,
    #[pyo3(get)]
    pub tied_xy: f64,
}

impl ConcordanceCounts {
    fn from_sweep(count: &[f64; 6]) -> Self {
        Self {
            concordant: count[0],
            discordant: count[1],
            tied_x: count[2],
            tied_y: count[3],
            tied_xy: count[4],
        }
    }

    fn swap_concordant_discordant(&mut self) {
        std::mem::swap(&mut self.concordant, &mut self.discordant);
    }
}

#[doc = " R's `ranks` data frame: one row per event whose time weight is positive,"]
#[doc = " in ascending time order."]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ConcordanceRanks {
    #[pyo3(get)]
    pub time: Vec<f64>,
    #[doc = " `(weight above - weight below) / total` in the risk set, in `[-1, 1]`."]
    #[pyo3(get)]
    pub rank: Vec<f64>,
    #[doc = " Risk-set weight times the time weight."]
    #[pyo3(get)]
    pub timewt: Vec<f64>,
    #[pyo3(get)]
    pub casewt: Vec<f64>,
}

#[doc = " The `concordance` object.  Vectors indexed by predictor column have"]
#[doc = " length one for a single predictor."]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ConcordanceFit {
    #[doc = " Concordance per predictor column."]
    #[pyo3(get)]
    pub concordance: Vec<f64>,
    #[doc = " Number of observations."]
    #[pyo3(get)]
    pub n: usize,
    #[doc = " Pair counts: one row per predictor, or one per stratum when"]
    #[doc = " `count_strata` is set (R's `keepstrata`)."]
    #[pyo3(get)]
    pub count: Vec<ConcordanceCounts>,
    #[doc = " The stratum label of each `count` row when the counts are kept per"]
    #[doc = " stratum."]
    #[pyo3(get)]
    pub count_strata: Option<Vec<i32>>,
    #[doc = " Influence-based variance matrix (`nvar x nvar`)."]
    #[pyo3(get)]
    pub var: Option<Vec<Vec<f64>>>,
    #[doc = " Cox-model variance per predictor."]
    #[pyo3(get)]
    pub cvar: Option<Vec<f64>>,
    #[doc = " Influence of each observation (or cluster, ascending label) on the"]
    #[doc = " concordance, one column per predictor."]
    #[pyo3(get)]
    pub dfbeta: Option<Vec<Vec<f64>>>,
    #[doc = " Per predictor, the `n x 5` influence of each observation on the five"]
    #[doc = " counts."]
    #[pyo3(get)]
    pub influence: Option<Vec<Vec<Vec<f64>>>>,
    #[doc = " Per predictor, the per-event ranks."]
    #[pyo3(get)]
    pub ranks: Option<Vec<ConcordanceRanks>>,
}

crate::internal::pickle::picklable!(ConcordanceCounts, ConcordanceRanks, ConcordanceFit);

struct SurvTimes<'a> {
    start: Option<Cow<'a, [f64]>>,
    stop: Cow<'a, [f64]>,
    status: &'a [i32],
}

#[derive(Clone, Copy)]
enum StratumRows<'a> {
    All(usize),
    Indexed(&'a [usize]),
}

impl<'a> StratumRows<'a> {
    #[inline]
    fn len(self) -> usize {
        match self {
            Self::All(n) => n,
            Self::Indexed(rows) => rows.len(),
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn gram_block_4x4<const DIAG: bool>(a: [&[f64]; 4], b: [&[f64]; 4], n: usize) -> [[f64; 4]; 4] {
    use std::arch::aarch64::*;
    let mut acc = [[0.0f64; 4]; 4];
    // SAFETY: Caller ensures all 8 slices have length >= `n`, and `k + 2 <= n`
    // guarantees every `vld1q_f64` reads 2 in-bounds `f64` elements; NEON is
    // unconditionally available on aarch64.
    unsafe {
        let mut v = [[vdupq_n_f64(0.0); 4]; 4];
        let mut k = 0usize;
        while k + 2 <= n {
            let xv: [float64x2_t; 4] = std::array::from_fn(|d| vld1q_f64(a[d].as_ptr().add(k)));
            let yv: [float64x2_t; 4] = if DIAG {
                xv
            } else {
                std::array::from_fn(|d| vld1q_f64(b[d].as_ptr().add(k)))
            };
            for di in 0..4 {
                let dj0 = if DIAG { di } else { 0 };
                for dj in dj0..4 {
                    v[di][dj] = vfmaq_f64(v[di][dj], xv[di], yv[dj]);
                }
            }
            k += 2;
        }
        for di in 0..4 {
            let dj0 = if DIAG { di } else { 0 };
            for dj in dj0..4 {
                acc[di][dj] = vaddvq_f64(v[di][dj]);
            }
        }
        if k < n {
            for di in 0..4 {
                let dj0 = if DIAG { di } else { 0 };
                for dj in dj0..4 {
                    acc[di][dj] += a[di][k] * b[dj][k];
                }
            }
        }
    }
    acc
}

fn gram_matrix_from_cols(cols: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let p = cols.len();
    if p == 1 {
        return vec![vec![sum_of_squares(&cols[0])]];
    }
    let n = cols[0].len();
    let mut var = vec![vec![0.0; p]; p];
    if p >= 8 && n >= 1024 {
        let n_blocks = p.div_ceil(4);
        let mut block_pairs = Vec::with_capacity(n_blocks * (n_blocks + 1) / 2);
        for bi in 0..n_blocks {
            for bj in bi..n_blocks {
                block_pairs.push((bi * 4, bj * 4));
            }
        }
        let block_vals: Vec<[[f64; 4]; 4]> = block_pairs
            .par_iter()
            .map(|&(i0, j0)| {
                let (ni, nj) = ((p - i0).min(4), (p - j0).min(4));
                if ni == 4 && nj == 4 {
                    let a: [&[f64]; 4] = std::array::from_fn(|d| cols[i0 + d].as_slice());
                    let b: [&[f64]; 4] = std::array::from_fn(|d| cols[j0 + d].as_slice());
                    #[cfg(target_arch = "aarch64")]
                    {
                        return if i0 == j0 {
                            gram_block_4x4::<true>(a, b, n)
                        } else {
                            gram_block_4x4::<false>(a, b, n)
                        };
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        let mut acc = [[0.0f64; 4]; 4];
                        for k in 0..n {
                            for di in 0..4 {
                                let dj0 = if i0 == j0 { di } else { 0 };
                                for dj in dj0..4 {
                                    acc[di][dj] += a[di][k] * b[dj][k];
                                }
                            }
                        }
                        return acc;
                    }
                }
                let mut acc = [[0.0f64; 4]; 4];
                for di in 0..ni {
                    let start_j = if i0 == j0 { di } else { 0 };
                    for dj in start_j..nj {
                        acc[di][dj] = dot_product(&cols[i0 + di], &cols[j0 + dj]);
                    }
                }
                acc
            })
            .collect();
        for (&(i0, j0), acc) in block_pairs.iter().zip(block_vals) {
            let (ni, nj) = ((p - i0).min(4), (p - j0).min(4));
            for di in 0..ni {
                let start_j = if i0 == j0 { di } else { 0 };
                for dj in start_j..nj {
                    let v = acc[di][dj];
                    var[i0 + di][j0 + dj] = v;
                    var[j0 + dj][i0 + di] = v;
                }
            }
        }
        return var;
    }
    if p * n >= 4096 {
        let mut pairs = Vec::with_capacity(p * (p + 1) / 2);
        for i in 0..p {
            for j in i..p {
                pairs.push((i, j));
            }
        }
        let values: Vec<f64> = pairs
            .par_iter()
            .map(|&(i, j)| dot_product(&cols[i], &cols[j]))
            .collect();
        for (&(i, j), val) in pairs.iter().zip(values) {
            var[i][j] = val;
            var[j][i] = val;
        }
    } else {
        for i in 0..p {
            for j in i..p {
                let val = dot_product(&cols[i], &cols[j]);
                var[i][j] = val;
                var[j][i] = val;
            }
        }
    }
    var
}

#[derive(Default)]
struct ColumnScratch {
    order: OrderScratch,
    nodes_u32: Vec<u32>,
    sort_stop: Vec<usize>,
    sweep: SweepScratch,
}

/// Ranks all `nvar` columns of `x` into compact `u32` ranks in parallel.
/// Uses fine 2-column blocks on row-major `x` to balance heterogeneous P/E
/// cores while reusing cache lines across adjacent columns, and uses O(n)
/// direct counting rank whenever a column's values are integers in `0..4096`.
fn rank_all_columns_u32(x: ArrayView2<'_, f64>, rows: StratumRows<'_>) -> Vec<(Vec<u32>, usize)> {
    const SMALL_INT: usize = 4096;
    let nvar = x.ncols();
    let n = rows.len();
    if let (StratumRows::All(_), Some(slice)) = (rows, x.as_slice())
        && nvar >= 2
    {
        let block_width = 2usize;
        let n_blocks = nvar.div_ceil(block_width);
        let blocks: Vec<Vec<(Vec<u32>, usize)>> = (0..n_blocks)
            .into_par_iter()
            .map(|bi| {
                let c0 = bi * block_width;
                let width = (nvar - c0).min(block_width);
                if n == 0 {
                    return vec![(Vec::new(), 0); width];
                }
                // Optimistic fast path: if the first row of all columns in this
                // 2-col block looks like small non-negative integers in 0..4096,
                // count-rank directly in one row-major scan (zero radix sort!).
                let mut try_int = true;
                for k in 0..width {
                    let v = slice[c0 + k];
                    let iv = v as i32;
                    if (iv as f64) != v || (iv as u32) >= SMALL_INT as u32 {
                        try_int = false;
                        break;
                    }
                }
                if try_int {
                    let mut raw_bufs: Vec<Vec<u32>> = (0..width).map(|_| vec![0u32; n]).collect();
                    let mut present = vec![[0u32; SMALL_INT]; width];
                    let mut max_v = [0u32; 2];
                    let mut ok = true;
                    for r in 0..n {
                        let base = r * nvar + c0;
                        for k in 0..width {
                            // SAFETY: `r < n`, `c0 + k < nvar`, and `slice.len() == n * nvar`.
                            let v = unsafe { *slice.get_unchecked(base + k) };
                            let iv = v as i32;
                            let u = iv as u32;
                            if (iv as f64) != v || u >= SMALL_INT as u32 {
                                ok = false;
                                break;
                            }
                            present[k][u as usize] = 1;
                            if u > max_v[k] {
                                max_v[k] = u;
                            }
                            // SAFETY: `raw_bufs[k]` has length `n` and `r < n`.
                            unsafe {
                                *raw_bufs[k].get_unchecked_mut(r) = u;
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                    if ok {
                        let mut out = Vec::with_capacity(width);
                        for (k, mut buf) in raw_bufs.into_iter().enumerate() {
                            let mut levels = 0u32;
                            for slot in &mut present[k][..=max_v[k] as usize] {
                                let p = *slot;
                                *slot = levels;
                                levels += p;
                            }
                            let table = &present[k];
                            for slot in &mut buf {
                                // SAFETY: Every value stored in `buf` was checked `< SMALL_INT == table.len()`.
                                *slot = unsafe { *table.get_unchecked(*slot as usize) };
                            }
                            out.push((buf, levels as usize));
                        }
                        return out;
                    }
                }

                let mut key_bufs: Vec<Vec<u64>> =
                    (0..width).map(|_| Vec::with_capacity(n)).collect();
                let mut firsts = [0u64; 2];
                let mut diffs = [0u64; 2];
                for k in 0..width {
                    let fk = ordered_bits(slice[c0 + k]);
                    firsts[k] = fk;
                    key_bufs[k].push(fk);
                }
                for r in 1..n {
                    let base = r * nvar + c0;
                    for k in 0..width {
                        let kv = ordered_bits(slice[base + k]);
                        diffs[k] |= kv ^ firsts[k];
                        key_bufs[k].push(kv);
                    }
                }
                let mut scratch = OrderScratch::default();
                let mut out = Vec::with_capacity(width);
                for k in 0..width {
                    out.push(PredictorRanks::rank_from_keys_u32(
                        &mut key_bufs[k],
                        diffs[k],
                        &mut scratch,
                    ));
                }
                out
            })
            .collect();
        let mut all = Vec::with_capacity(nvar);
        for block in blocks {
            all.extend(block);
        }
        return all;
    }

    (0..nvar)
        .into_par_iter()
        .map_init(OrderScratch::default, |scratch, column| {
            let mut rank_out = Vec::new();
            let col = x.column(column);
            let levels = match (rows, col.as_slice()) {
                (StratumRows::All(_), Some(slice)) => {
                    PredictorRanks::rank_slice_into_u32_with_scratch(slice, &mut rank_out, scratch)
                }
                (StratumRows::Indexed(idx), Some(slice)) => {
                    PredictorRanks::rank_into_u32_with_scratch(
                        n,
                        idx.iter().map(|&r| slice[r]),
                        &mut rank_out,
                        scratch,
                    )
                }
                (StratumRows::All(_), None) => PredictorRanks::rank_into_u32_with_scratch(
                    n,
                    col.iter().copied(),
                    &mut rank_out,
                    scratch,
                ),
                (StratumRows::Indexed(idx), None) => PredictorRanks::rank_into_u32_with_scratch(
                    n,
                    idx.iter().map(|&r| x[[r, column]]),
                    &mut rank_out,
                    scratch,
                ),
            };
            (rank_out, levels)
        })
        .collect()
}

pub fn concordancefit(
    response: SurvResponse<'_>,
    x: ArrayView2<'_, f64>,
    weights: Option<&[f64]>,
    strata: Option<&[i32]>,
    cluster: Option<&[i32]>,
    options: &ConcordanceOptions,
) -> SurvivalResult<ConcordanceFit> {
    let n = x.nrows();
    let nvar = x.ncols();
    if n == 0 || nvar == 0 {
        return Err(SurvivalError::invalid_input(
            "x must have at least one row and one column",
        ));
    }
    let has_non_finite = if let Some(slice) = x.as_slice() {
        if slice.len() >= 65_536 {
            slice
                .par_chunks(16_384)
                .any(|chunk| chunk.iter().any(|value| !value.is_finite()))
        } else {
            slice.iter().any(|value| !value.is_finite())
        }
    } else {
        x.iter().any(|value| !value.is_finite())
    };
    if has_non_finite {
        return Err(SurvivalError::invalid_input("x contains missing values"));
    }
    if options.influence > 3 {
        return Err(SurvivalError::invalid_input(
            "influence must be 0, 1, 2 or 3",
        ));
    }
    validate_length(n, response.stop().len(), "y")?;
    validate_length(n, response.status().len(), "status")?;
    validate_finite(response.stop(), "time")?;
    validate_binary_i32(response.status(), "status")?;
    if let Some(start) = response.start() {
        validate_length(n, start.len(), "start")?;
        validate_finite(start, "start")?;
        validate_intervals(start, response.stop())?;
    }
    if matches!(response, SurvResponse::Counting(_))
        && matches!(options.timewt, TimeWeight::SOverG | TimeWeight::NOverG2)
    {
        return Err(SurvivalError::invalid_input(
            "S/G and n/G2 timewt options are not supported for (time1, time2) data",
        ));
    }
    if let Some(weights) = weights {
        validate_length(n, weights.len(), "weights")?;
        validate_finite(weights, "weights")?;
        validate_non_negative(weights, "weights")?;
    }
    if let Some(strata) = strata {
        validate_length(n, strata.len(), "strata")?;
    }
    if let Some(cluster) = cluster {
        validate_length(n, cluster.len(), "cluster")?;
    }
    let std_err = options.std_err;
    let ranks = options.ranks && std_err;
    let influence = if std_err { options.influence } else { 0 };
    let reverse = options.reverse;

    let owned_groups = strata.map(stratum_groups);
    let nstrat = match &owned_groups {
        Some(groups) => groups.len(),
        None => 1,
    };

    // Overlap fused `aeq_and_presort_times` with predictor ranking on single-stratum fits.
    let keep_presorted = nstrat == 1 && owned_groups.is_none() && options.ymin.is_none();
    let run_presort = || {
        aeq_and_presort_times(
            response.start(),
            response.stop(),
            options.timefix,
            keep_presorted,
        )
    };
    let mut precomputed_all_ranks: Option<Vec<(Vec<u32>, usize)>> = None;
    let (presorted_res, precomputed_first_ranks) =
        if nstrat == 1 && n >= 2048 && n <= u32::MAX as usize {
            let rows = match &owned_groups {
                None => StratumRows::All(n),
                Some(groups) => StratumRows::Indexed(&groups[0].1),
            };
            if nvar > 1 && (options.timefix || x.as_slice().is_some()) {
                let (t_res, all_r) = rayon::join(run_presort, || rank_all_columns_u32(x, rows));
                let r0 = all_r[0].clone();
                precomputed_all_ranks = Some(all_r);
                (t_res, Some(r0))
            } else if nvar == 1 {
                let (t_res, r0) =
                    rayon::join(run_presort, || predictor_ranks_for_column_u32(x, rows, 0));
                (t_res, Some(r0))
            } else {
                (run_presort(), None)
            }
        } else {
            (run_presort(), None)
        };
    let presorted = presorted_res?;
    let start_cow = presorted.start;
    let mut stop_cow = presorted.stop;
    let mut presorted_desc_stop = presorted.desc_stop;
    let presorted_desc_start = presorted.desc_start_rows;
    if let Some(ymin) = options.ymin
        && stop_cow.iter().any(|&stop| stop < ymin)
    {
        presorted_desc_stop = None;
        for stop in stop_cow.to_mut() {
            *stop = stop.max(ymin);
        }
    }
    let times = SurvTimes {
        start: start_cow,
        stop: stop_cow,
        status: response.status(),
    };

    let keepstrata = nstrat <= options.keepstrata && nvar == 1 && nstrat > 1;
    let merged =
        matches!(options.timewt, TimeWeight::N | TimeWeight::I) && nstrat > 10 && !keepstrata;
    let merged_events = merged.then(|| times.status.iter().filter(|&&s| s == 1).count());

    if nstrat == 1 {
        let rows = match &owned_groups {
            None => StratumRows::All(n),
            Some(groups) => StratumRows::Indexed(&groups[0].1),
        };
        let prepared = prepare_stratum(
            &times,
            rows,
            x,
            precomputed_first_ranks,
            weights,
            options,
            merged_events,
            ranks,
            presorted_desc_stop,
            presorted_desc_start,
        )?;

        struct SingleStratumCol {
            count: [f64; 6],
            df_col: Vec<f64>,
            var_single: f64,
            infl_out: Vec<Vec<f64>>,
            rank_table: ConcordanceRanks,
        }

        let need_full_infl = influence >= 2;
        let fused_single_var = nvar == 1 && std_err && influence == 0 && cluster.is_none();
        let precomputed_ref = precomputed_all_ranks.as_deref();
        let allow_parallel_sweep = nvar == 1;
        let run_col = |scratch: &mut ColumnScratch, column: usize| -> SingleStratumCol {
            let count = docount_into(
                &prepared,
                x,
                x.column(column).to_slice(),
                precomputed_ref.map(|all| (&all[column].0[..], all[column].1)),
                rows,
                column,
                std_err,
                ranks,
                need_full_infl,
                allow_parallel_sweep,
                scratch,
            );
            let npair = count[0] + count[1] + count[2];
            let somer = (count[0] - count[1]) / npair;
            let mut df_col = Vec::new();
            let mut var_single = 0.0;
            let mut infl_out = Vec::new();
            let sort2_col: &[usize] = if column != 0 && !prepared.predictor_ties.is_empty() {
                &scratch.sort_stop
            } else {
                &prepared.sort_stop
            };
            if std_err {
                let denom = 2.0 * npair;
                if need_full_infl {
                    (df_col, infl_out) = build_full_infl_outputs(
                        &scratch.sweep.influence,
                        rows,
                        n,
                        weights,
                        somer,
                        denom,
                        reverse,
                    );
                } else if fused_single_var {
                    var_single = fused_var_from_infl3(
                        &scratch.sweep.influence_3,
                        scratch.sweep.influence_3_sorted,
                        sort2_col,
                        rows,
                        weights,
                        somer,
                        denom,
                    );
                } else {
                    df_col = build_df_col_from_infl3(
                        &scratch.sweep.influence_3,
                        scratch.sweep.influence_3_sorted,
                        sort2_col,
                        rows,
                        n,
                        weights,
                        somer,
                        denom,
                    );
                }
            }
            let mut rank_table = empty_ranks();
            if ranks {
                append_ranks_slice(
                    &mut rank_table,
                    &prepared.death_times,
                    &scratch.sweep.resid,
                    reverse,
                );
            }
            SingleStratumCol {
                count,
                df_col,
                var_single,
                infl_out,
                rank_table,
            }
        };

        let col_results: Vec<SingleStratumCol> = if nvar > 1 && n >= 256 {
            (0..nvar)
                .into_par_iter()
                .map_init(ColumnScratch::default, run_col)
                .collect()
        } else {
            let mut scratch = ColumnScratch::default();
            (0..nvar).map(|col| run_col(&mut scratch, col)).collect()
        };

        let mut pooled = Vec::with_capacity(nvar);
        let mut df_cols = Vec::with_capacity(if std_err && !fused_single_var {
            nvar
        } else {
            0
        });
        let mut fused_var_val = 0.0;
        let mut influence_out_vec = Vec::with_capacity(if influence >= 2 { nvar } else { 0 });
        let mut rank_tables = Vec::with_capacity(if ranks { nvar } else { 0 });
        for res in col_results {
            pooled.push(res.count);
            if std_err {
                if fused_single_var {
                    fused_var_val = res.var_single;
                } else {
                    df_cols.push(res.df_col);
                }
            }
            if influence >= 2 {
                influence_out_vec.push(res.infl_out);
            }
            if ranks {
                rank_tables.push(res.rank_table);
            }
        }

        let (npair, _, concordance, count) = summarize_pooled(&pooled, reverse);
        let (var, cvar, dfbeta) = if std_err {
            let cvar = pooled
                .iter()
                .zip(&npair)
                .map(|(c, np)| c[5] / (4.0 * np * np))
                .collect();
            if fused_single_var {
                (Some(vec![vec![fused_var_val]]), Some(cvar), None)
            } else {
                let (var, dfbeta) =
                    finalize_df_outputs(&df_cols, n, nvar, cluster, influence, reverse);
                (Some(var), Some(cvar), dfbeta)
            }
        } else {
            (None, None, None)
        };

        return Ok(ConcordanceFit {
            concordance,
            n,
            count,
            count_strata: None,
            var,
            cvar,
            dfbeta,
            influence: (influence >= 2).then_some(influence_out_vec),
            ranks: ranks.then_some(rank_tables),
        });
    }

    // Multi-stratum path (`nstrat > 1`).
    let groups = owned_groups
        .as_ref()
        .expect("multi-stratum requires groups");
    let prep_one = |(_, rows): &(i32, Vec<usize>)| {
        prepare_stratum(
            &times,
            StratumRows::Indexed(rows),
            x,
            None,
            weights,
            options,
            merged_events,
            ranks,
            None,
            None,
        )
    };
    let prepared_strata: Vec<PreparedStratum<'_>> = if n >= 2048 {
        groups
            .par_iter()
            .map(prep_one)
            .collect::<SurvivalResult<Vec<_>>>()?
    } else {
        groups
            .iter()
            .map(prep_one)
            .collect::<SurvivalResult<Vec<_>>>()?
    };

    let total_tasks = nstrat * nvar;
    let run_task = |task: usize| {
        let (s, column) = (task / nvar, task % nvar);
        docount(
            &prepared_strata[s],
            x,
            StratumRows::Indexed(&groups[s].1),
            column,
            std_err,
            ranks,
        )
    };
    let flat_sweeps: Vec<SweepOutput> = if total_tasks > 1 && n * nvar >= 2048 {
        (0..total_tasks).into_par_iter().map(run_task).collect()
    } else {
        (0..total_tasks).map(run_task).collect()
    };

    let rank_tables: Vec<ConcordanceRanks> = if ranks {
        (0..nvar)
            .map(|column| {
                let mut table = empty_ranks();
                for s in 0..nstrat {
                    append_ranks_slice(
                        &mut table,
                        &prepared_strata[s].death_times,
                        &flat_sweeps[s * nvar + column].resid,
                        reverse,
                    );
                }
                table
            })
            .collect()
    } else {
        Vec::new()
    };

    let pooled: Vec<[f64; 6]> = (0..nvar)
        .map(|column| {
            let mut total = [0.0; 6];
            for s in 0..nstrat {
                for (sum, value) in total.iter_mut().zip(flat_sweeps[s * nvar + column].count) {
                    *sum += value;
                }
            }
            total
        })
        .collect();
    let (npair, somer, concordance, mut count) = summarize_pooled(&pooled, reverse);
    if keepstrata {
        count = (0..nstrat)
            .map(|s| {
                let mut c = ConcordanceCounts::from_sweep(&flat_sweeps[s * nvar].count);
                if reverse {
                    c.swap_concordant_discordant();
                }
                c
            })
            .collect();
    }
    let count_strata = keepstrata.then(|| groups.iter().map(|(label, _)| *label).collect());

    let (mut var, mut cvar, mut dfbeta, mut influence_out) = (None, None, None, None);
    if std_err {
        cvar = Some(
            pooled
                .iter()
                .zip(&npair)
                .map(|(c, np)| c[5] / (4.0 * np * np))
                .collect(),
        );
        let build_df_col = |column: usize| -> Vec<f64> {
            let mut col = vec![0.0; n];
            let (s_val, denom) = (somer[column], 2.0 * npair[column]);
            for (s, (_, rows)) in groups.iter().enumerate() {
                let sweep = &flat_sweeps[s * nvar + column];
                for (k, &row) in rows.iter().enumerate() {
                    let inf = sweep.influence[k];
                    let w = weights.map_or(1.0, |wts| wts[row]);
                    col[row] = ((inf[0] - inf[1]) - (inf[0] + inf[1] + inf[2]) * s_val) * w / denom;
                }
            }
            col
        };
        let df_cols: Vec<Vec<f64>> = if nvar > 1 && n >= 2048 {
            (0..nvar).into_par_iter().map(build_df_col).collect()
        } else {
            (0..nvar).map(build_df_col).collect()
        };
        let (var_mat, dfb) = finalize_df_outputs(&df_cols, n, nvar, cluster, influence, reverse);
        var = Some(var_mat);
        dfbeta = dfb;

        if influence >= 2 {
            let build_infl_col = |column: usize| -> Vec<Vec<f64>> {
                let mut out = vec![vec![0.0; 5]; n];
                for (s, (_, rows)) in groups.iter().enumerate() {
                    let sweep = &flat_sweeps[s * nvar + column];
                    for (k, &row) in rows.iter().enumerate() {
                        let r = sweep.influence[k];
                        out[row] = if reverse {
                            vec![r[1], r[0], r[2], r[3], r[4]]
                        } else {
                            r.to_vec()
                        };
                    }
                }
                out
            };
            influence_out = Some(if nvar > 1 && n >= 2048 {
                (0..nvar).into_par_iter().map(build_infl_col).collect()
            } else {
                (0..nvar).map(build_infl_col).collect()
            });
        }
    }

    Ok(ConcordanceFit {
        concordance,
        n,
        count,
        count_strata,
        var,
        cvar,
        dfbeta,
        influence: influence_out,
        ranks: ranks.then_some(rank_tables),
    })
}

fn summarize_pooled(
    pooled: &[[f64; 6]],
    reverse: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<ConcordanceCounts>) {
    let npair: Vec<f64> = pooled.iter().map(|c| c[0] + c[1] + c[2]).collect();
    let somer: Vec<f64> = pooled
        .iter()
        .zip(&npair)
        .map(|(c, np)| (c[0] - c[1]) / np)
        .collect();
    let mut concordance: Vec<f64> = somer.iter().map(|s| (s + 1.0) / 2.0).collect();
    let mut count: Vec<ConcordanceCounts> =
        pooled.iter().map(ConcordanceCounts::from_sweep).collect();
    if reverse {
        for c in &mut concordance {
            *c = 1.0 - *c;
        }
        for row in &mut count {
            row.swap_concordant_discordant();
        }
    }
    (npair, somer, concordance, count)
}

#[inline(always)]
fn scale_df(num: f64, denom: f64, inv_denom: f64, use_recip: bool) -> f64 {
    if use_recip {
        num * inv_denom
    } else {
        num / denom
    }
}

fn build_full_infl_outputs(
    sweep_infl: &[[f64; 5]],
    rows: StratumRows<'_>,
    n: usize,
    weights: Option<&[f64]>,
    somer: f64,
    denom: f64,
    reverse: bool,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let fmt = |r: [f64; 5]| {
        if reverse {
            Vec::from([r[1], r[0], r[2], r[3], r[4]])
        } else {
            Vec::from(r)
        }
    };
    let df_of = |inf: [f64; 5], w: f64| {
        ((inf[0] - inf[1]) - (inf[0] + inf[1] + inf[2]) * somer) * w / denom
    };
    match rows {
        StratumRows::All(_) => {
            let df_col = match weights {
                Some(wts) => sweep_infl
                    .iter()
                    .zip(wts)
                    .map(|(&inf, &w)| df_of(inf, w))
                    .collect(),
                None => sweep_infl.iter().map(|&inf| df_of(inf, 1.0)).collect(),
            };
            let infl_out = sweep_infl.iter().map(|&r| fmt(r)).collect();
            (df_col, infl_out)
        }
        StratumRows::Indexed(idx_rows) => {
            let mut df_col = vec![0.0; n];
            let mut infl_out = vec![vec![0.0; 5]; n];
            for (k, &row) in idx_rows.iter().enumerate() {
                let w = weights.map_or(1.0, |wts| wts[row]);
                df_col[row] = df_of(sweep_infl[k], w);
                infl_out[row] = fmt(sweep_infl[k]);
            }
            (df_col, infl_out)
        }
    }
}

fn fused_var_from_infl3(
    sweep_infl: &[Infl3],
    is_sorted: bool,
    sort2_col: &[usize],
    rows: StratumRows<'_>,
    weights: Option<&[f64]>,
    somer: f64,
    denom: f64,
) -> f64 {
    let inv_denom = 1.0 / denom;
    let use_recip = denom.is_normal() && inv_denom.is_normal();
    let par = sweep_infl.len() >= 16_384 && rayon::current_num_threads() > 1;
    let term = |inf: [f64; 3], w: f64| {
        let num = ((inf[0] - inf[1]) - (inf[0] + inf[1] + inf[2]) * somer) * w;
        let d = scale_df(num, denom, inv_denom, use_recip);
        d * d
    };
    match (rows, weights) {
        (StratumRows::All(_), None) => {
            if par {
                sweep_infl
                    .par_chunks(4096)
                    .map(|c| c.iter().map(|r| term(r.v, 1.0)).sum::<f64>())
                    .sum()
            } else {
                sweep_infl.iter().map(|r| term(r.v, 1.0)).sum()
            }
        }
        (StratumRows::All(_), Some(wts)) if is_sorted => {
            if par {
                sweep_infl
                    .par_chunks(4096)
                    .zip(sort2_col.par_chunks(4096))
                    .map(|(c, sc)| {
                        c.iter()
                            .zip(sc)
                            .map(|(r, &ii)| term(r.v, wts[ii]))
                            .sum::<f64>()
                    })
                    .sum()
            } else {
                sweep_infl
                    .iter()
                    .zip(sort2_col)
                    .map(|(r, &ii)| term(r.v, wts[ii]))
                    .sum()
            }
        }
        (StratumRows::All(_), Some(wts)) => {
            if par {
                sweep_infl
                    .par_chunks(4096)
                    .zip(wts.par_chunks(4096))
                    .map(|(c, wc)| c.iter().zip(wc).map(|(r, &w)| term(r.v, w)).sum::<f64>())
                    .sum()
            } else {
                sweep_infl.iter().zip(wts).map(|(r, &w)| term(r.v, w)).sum()
            }
        }
        (StratumRows::Indexed(idx_rows), wts_opt) => {
            if is_sorted {
                sweep_infl
                    .iter()
                    .zip(sort2_col)
                    .map(|(r, &ii)| term(r.v, wts_opt.map_or(1.0, |wts| wts[idx_rows[ii]])))
                    .sum()
            } else {
                idx_rows
                    .iter()
                    .enumerate()
                    .map(|(k, &r)| term(sweep_infl[k].v, wts_opt.map_or(1.0, |wts| wts[r])))
                    .sum()
            }
        }
    }
}

fn build_df_col_from_infl3(
    sweep_infl: &[Infl3],
    is_sorted: bool,
    sort2_col: &[usize],
    rows: StratumRows<'_>,
    n: usize,
    weights: Option<&[f64]>,
    somer: f64,
    denom: f64,
) -> Vec<f64> {
    let df_of = |inf: [f64; 3], w: f64| {
        ((inf[0] - inf[1]) - (inf[0] + inf[1] + inf[2]) * somer) * w / denom
    };
    if is_sorted {
        let mut df_col = vec![0.0; n];
        match (rows, weights) {
            (StratumRows::All(_), Some(wts)) => {
                for (row, &ii) in sweep_infl.iter().zip(sort2_col) {
                    df_col[ii] = df_of(row.v, wts[ii]);
                }
            }
            (StratumRows::All(_), None) => {
                for (row, &ii) in sweep_infl.iter().zip(sort2_col) {
                    df_col[ii] = df_of(row.v, 1.0);
                }
            }
            (StratumRows::Indexed(idx_rows), wts_opt) => {
                for (row, &ii) in sweep_infl.iter().zip(sort2_col) {
                    let orig = idx_rows[ii];
                    df_col[orig] = df_of(row.v, wts_opt.map_or(1.0, |wts| wts[orig]));
                }
            }
        }
        return df_col;
    }
    match (rows, weights) {
        (StratumRows::All(_), Some(wts)) => sweep_infl
            .iter()
            .zip(wts)
            .map(|(row, &w)| df_of(row.v, w))
            .collect(),
        (StratumRows::All(_), None) => sweep_infl.iter().map(|row| df_of(row.v, 1.0)).collect(),
        (StratumRows::Indexed(idx_rows), wts_opt) => {
            let mut df_col = vec![0.0; n];
            for (k, &row) in idx_rows.iter().enumerate() {
                df_col[row] = df_of(sweep_infl[k].v, wts_opt.map_or(1.0, |wts| wts[row]));
            }
            df_col
        }
    }
}

fn finalize_df_outputs(
    df_cols: &[Vec<f64>],
    n: usize,
    nvar: usize,
    cluster: Option<&[i32]>,
    influence: u8,
    reverse: bool,
) -> (Vec<Vec<f64>>, Option<Vec<Vec<f64>>>) {
    let want_dfbeta = influence == 1 || influence == 3;
    let maybe_neg = |v: f64| if reverse { -v } else { v };
    match cluster {
        None => {
            let var = gram_matrix_from_cols(df_cols);
            let dfbeta = want_dfbeta.then(|| {
                if n * nvar >= 4096 {
                    let mut rows_out = vec![Vec::new(); n];
                    let threads = rayon::current_num_threads().clamp(2, 16);
                    let chunk = n.div_ceil(threads * 2).max(256);
                    rows_out
                        .par_chunks_mut(chunk)
                        .enumerate()
                        .for_each(|(ci, dst)| {
                            let start = ci * chunk;
                            let len = dst.len();
                            let mut local = 0usize;
                            while local + 8 <= len {
                                let r0 = start + local;
                                let mut buf: [Vec<f64>; 8] =
                                    std::array::from_fn(|_| Vec::with_capacity(nvar));
                                for col in df_cols.iter().take(nvar) {
                                    let s = &col[r0..r0 + 8];
                                    for t in 0..8 {
                                        buf[t].push(maybe_neg(s[t]));
                                    }
                                }
                                for (t, v) in buf.into_iter().enumerate() {
                                    dst[local + t] = v;
                                }
                                local += 8;
                            }
                            while local < len {
                                let row = start + local;
                                dst[local] = df_cols
                                    .iter()
                                    .take(nvar)
                                    .map(|col| maybe_neg(col[row]))
                                    .collect();
                                local += 1;
                            }
                        });
                    rows_out
                } else {
                    (0..n)
                        .map(|row| (0..nvar).map(|col| maybe_neg(df_cols[col][row])).collect())
                        .collect()
                }
            });
            (var, dfbeta)
        }
        Some(cluster) => {
            let mut df = Array2::zeros((n, nvar));
            for (col, values) in df_cols.iter().enumerate() {
                for (row, &val) in values.iter().enumerate() {
                    df[[row, col]] = val;
                }
            }
            let df = rowsum(df.view(), cluster);
            let var = df
                .t()
                .dot(&df)
                .outer_iter()
                .map(|row| row.to_vec())
                .collect();
            let dfbeta = want_dfbeta.then(|| {
                df.outer_iter()
                    .map(|row| row.iter().map(|&v| maybe_neg(v)).collect())
                    .collect()
            });
            (var, dfbeta)
        }
    }
}

struct PreparedStratum<'a> {
    weight: Cow<'a, [f64]>,
    unit_weights: bool,
    timewt: Vec<f64>,
    sort_start: Option<Vec<usize>>,
    sort_stop: Vec<usize>,
    /// Pre-gathered sequential `stop[sort_stop[i]]`, `status[sort_stop[i]] == 1`,
    /// and `start[sort_start[i]]` (invariant across all predictor columns).
    stop_sorted: Vec<f64>,
    status_sorted: Vec<u8>,
    start_sorted: Option<Vec<f64>>,
    wt_start_sorted: Option<Vec<f64>>,
    nevent: usize,
    predictor_ties: Vec<Range<usize>>,
    death_times: Vec<f64>,
    /// The first predictor's compact `u32` ranks, which order `sort_stop`.
    first_ranks_u32: Vec<u32>,
    first_levels: usize,
}

fn predictor_ranks_for_column_u32(
    x: ArrayView2<'_, f64>,
    rows: StratumRows<'_>,
    column: usize,
) -> (Vec<u32>, usize) {
    let col = x.column(column);
    let mut rank_out = Vec::new();
    let mut scratch = OrderScratch::default();
    let levels = match (rows, col.as_slice()) {
        (StratumRows::All(_), Some(slice)) => {
            return PredictorRanks::rank_slice_u32_parallel(slice);
        }
        (StratumRows::Indexed(idx), Some(slice)) => PredictorRanks::rank_into_u32_with_scratch(
            idx.len(),
            idx.iter().map(|&r| slice[r]),
            &mut rank_out,
            &mut scratch,
        ),
        (StratumRows::All(n), None) => PredictorRanks::rank_into_u32_with_scratch(
            n,
            col.iter().copied(),
            &mut rank_out,
            &mut scratch,
        ),
        (StratumRows::Indexed(idx), None) => PredictorRanks::rank_into_u32_with_scratch(
            idx.len(),
            idx.iter().map(|&r| x[[r, column]]),
            &mut rank_out,
            &mut scratch,
        ),
    };
    (rank_out, levels)
}

fn prepare_stratum<'a>(
    times: &'a SurvTimes<'a>,
    rows: StratumRows<'_>,
    x: ArrayView2<'_, f64>,
    precomputed_first_ranks: Option<(Vec<u32>, usize)>,
    weights: Option<&'a [f64]>,
    options: &ConcordanceOptions,
    merged_events: Option<usize>,
    ranks: bool,
    presorted_desc_stop: Option<Vec<(u64, u32)>>,
    presorted_desc_start: Option<Vec<usize>>,
) -> SurvivalResult<PreparedStratum<'a>> {
    let unit_weights = weights.is_none();
    #[allow(clippy::type_complexity)]
    let (start, stop, status): (Option<Cow<'a, [f64]>>, Cow<'a, [f64]>, Cow<'a, [i32]>) = match rows
    {
        StratumRows::All(_) => (
            times.start.as_deref().map(Cow::Borrowed),
            Cow::Borrowed(times.stop.as_ref()),
            Cow::Borrowed(times.status),
        ),
        StratumRows::Indexed(idx_rows) => (
            times
                .start
                .as_deref()
                .map(|s| Cow::Owned(idx_rows.iter().map(|&i| s[i]).collect())),
            Cow::Owned(idx_rows.iter().map(|&i| times.stop[i]).collect()),
            Cow::Owned(idx_rows.iter().map(|&i| times.status[i]).collect()),
        ),
    };
    let nevent = status.iter().filter(|&&s| s == 1).count();
    let timeopt = if merged_events.unwrap_or(nevent) < 2 {
        TimeWeight::N
    } else {
        options.timewt
    };
    let wts: Cow<'a, [f64]> = match (rows, weights) {
        (StratumRows::All(_), Some(w)) => Cow::Borrowed(w),
        (StratumRows::Indexed(idx_rows), Some(w)) => {
            Cow::Owned(idx_rows.iter().map(|&i| w[i]).collect())
        }
        (_, None) => Cow::Borrowed(&[]),
    };
    if nevent == 0 {
        return Ok(PreparedStratum {
            weight: wts,
            unit_weights,
            timewt: Vec::new(),
            sort_start: None,
            sort_stop: Vec::new(),
            stop_sorted: Vec::new(),
            status_sorted: Vec::new(),
            start_sorted: None,
            wt_start_sorted: None,
            nevent: 0,
            predictor_ties: Vec::new(),
            death_times: Vec::new(),
            first_ranks_u32: Vec::new(),
            first_levels: 0,
        });
    }

    // All times and predictors were validated above. The order uses numeric
    // equality for signed zeros, as the sweep does: censors at either zero
    // must precede all deaths at that time, and equal predictors retain their
    // input tie order.
    let (first_ranks_u32, first_levels) =
        precomputed_first_ranks.unwrap_or_else(|| predictor_ranks_for_column_u32(x, rows, 0));
    let ((sort_stop, predictor_ties), sort_start) = if let Some(s) = start.as_deref()
        && presorted_desc_start.is_none()
        && stop.len() >= 2048
    {
        let (so, ss) = rayon::join(
            || {
                sweep_order_with_presorted_u32(
                    &stop,
                    &status,
                    &first_ranks_u32,
                    presorted_desc_stop,
                )
            },
            || descending_time_order(s),
        );
        (so, Some(ss))
    } else {
        (
            sweep_order_with_presorted_u32(&stop, &status, &first_ranks_u32, presorted_desc_stop),
            match presorted_desc_start {
                Some(ss) => Some(ss),
                None => start.as_deref().map(descending_time_order),
            },
        )
    };
    let n_rows = sort_stop.len();
    let (stop_sorted, status_sorted): (Vec<f64>, Vec<u8>) =
        if n_rows >= 16_384 && rayon::current_num_threads() > 1 {
            let mut ss = Vec::with_capacity(n_rows);
            let mut st = Vec::with_capacity(n_rows);
            {
                let ss_dst = &mut ss.spare_capacity_mut()[..n_rows];
                let st_dst = &mut st.spare_capacity_mut()[..n_rows];
                ss_dst
                    .par_chunks_mut(4096)
                    .zip(st_dst.par_chunks_mut(4096))
                    .zip(sort_stop.par_chunks(4096))
                    .for_each(|((sc, tc), ord)| {
                        for ((s_slot, t_slot), &r) in sc.iter_mut().zip(tc).zip(ord) {
                            s_slot.write(stop[r]);
                            t_slot.write(u8::from(status[r] == 1));
                        }
                    });
            }
            // SAFETY: Every slot in `0..n_rows` of `ss` and `st` was initialized above.
            unsafe {
                ss.set_len(n_rows);
                st.set_len(n_rows);
            }
            (ss, st)
        } else {
            let mut ss = Vec::with_capacity(n_rows);
            let mut st = Vec::with_capacity(n_rows);
            for &r in &sort_stop {
                ss.push(stop[r]);
                st.push(u8::from(status[r] == 1));
            }
            (ss, st)
        };
    let start_sorted: Option<Vec<f64>> = start.as_deref().and_then(|s| {
        sort_start
            .as_deref()
            .map(|ord| ord.iter().map(|&r| s[r]).collect())
    });
    let wt_start_sorted: Option<Vec<f64>> = if !unit_weights {
        sort_start
            .as_deref()
            .map(|ord| ord.iter().map(|&r| wts[r]).collect())
    } else {
        None
    };
    let death_times = if ranks {
        let mut dt = Vec::with_capacity(nevent);
        for i in (0..stop_sorted.len()).rev() {
            if status_sorted[i] == 1 {
                dt.push(stop_sorted[i]);
            }
        }
        dt
    } else {
        Vec::new()
    };

    let timewt: Vec<f64> = if timeopt == TimeWeight::N {
        if let Some(ymax) = options.ymax {
            let mut weights_out = Vec::new();
            let mut last: Option<f64> = None;
            for (&t, &st) in stop_sorted.iter().zip(&status_sorted) {
                if st == 1 && last != Some(t) {
                    last = Some(t);
                    weights_out.push(if t > ymax { 0.0 } else { 1.0 });
                }
            }
            weights_out
        } else {
            let mut n_etime = 0usize;
            let mut last: Option<f64> = None;
            for (&t, &st) in stop_sorted.iter().zip(&status_sorted) {
                if st == 1 && last != Some(t) {
                    last = Some(t);
                    n_etime += 1;
                }
            }
            vec![1.0; n_etime]
        }
    } else {
        let FastKm {
            etime,
            surv,
            censor,
            nrisk,
        } = fastkm_sorted(
            start_sorted.as_deref(),
            wt_start_sorted.as_deref(),
            &stop_sorted,
            &status_sorted,
            &wts,
            unit_weights,
            sort_start.as_deref(),
            &sort_stop,
        );
        let total: f64 = if unit_weights {
            n_rows as f64
        } else {
            wts.iter().sum()
        };
        let mut timewt: Vec<f64> = (0..etime.len())
            .map(|k| match timeopt {
                _ if nrisk[k] <= 0.0 => 0.0,
                TimeWeight::S => total * surv[k] / nrisk[k],
                TimeWeight::SOverG => total * surv[k] / (censor[k] * nrisk[k]),
                TimeWeight::NOverG2 => 1.0 / (censor[k] * censor[k]),
                TimeWeight::I => 1.0 / nrisk[k],
                TimeWeight::N => 1.0,
            })
            .collect();
        if timewt.iter().any(|w| !w.is_finite()) {
            return Err(SurvivalError::computation(
                "concordance: non-finite time weight (program error, notify author)",
            ));
        }
        if let Some(ymax) = options.ymax {
            for (weight, &time) in timewt.iter_mut().zip(&etime) {
                if time > ymax {
                    *weight = 0.0;
                }
            }
        }
        timewt.reverse();
        timewt
    };

    Ok(PreparedStratum {
        weight: wts,
        unit_weights,
        timewt,
        sort_start,
        sort_stop,
        stop_sorted,
        status_sorted,
        start_sorted,
        wt_start_sorted,
        nevent,
        predictor_ties,
        death_times,
        first_ranks_u32,
        first_levels,
    })
}

fn docount_into(
    prepared: &PreparedStratum<'_>,
    x: ArrayView2<'_, f64>,
    col_slice: Option<&[f64]>,
    precomputed_ranks: Option<(&[u32], usize)>,
    rows: StratumRows<'_>,
    column: usize,
    std_err: bool,
    ranks: bool,
    full_influence: bool,
    allow_parallel: bool,
    scratch: &mut ColumnScratch,
) -> [f64; 6] {
    if prepared.timewt.is_empty() {
        scratch.sweep.influence.clear();
        scratch.sweep.influence_3.clear();
        scratch.sweep.influence_3_sorted = false;
        if std_err {
            if full_influence {
                scratch.sweep.influence.resize(rows.len(), [0.0; 5]);
            } else {
                scratch
                    .sweep
                    .influence_3
                    .resize(rows.len(), Default::default());
            }
        }
        scratch.sweep.resid.clear();
        return [0.0; 6];
    }
    let first_predictor = column == 0;
    let use_custom_sort = !first_predictor && !prepared.predictor_ties.is_empty();
    let (ranks_slice, ntree): (&[u32], usize) = if first_predictor {
        (&prepared.first_ranks_u32, prepared.first_levels)
    } else if let Some((rank_u32, levels)) = precomputed_ranks {
        if use_custom_sort {
            resort_ties_u32_into(
                &prepared.sort_stop,
                &prepared.predictor_ties,
                rank_u32,
                &mut scratch.sort_stop,
                &mut scratch.order,
            );
        }
        (rank_u32, levels)
    } else {
        let levels = match (rows, col_slice) {
            (StratumRows::All(_), Some(slice)) => PredictorRanks::rank_slice_into_u32_with_scratch(
                slice,
                &mut scratch.nodes_u32,
                &mut scratch.order,
            ),
            (StratumRows::Indexed(idx_rows), Some(slice)) => {
                PredictorRanks::rank_into_u32_with_scratch(
                    idx_rows.len(),
                    idx_rows.iter().map(|&r| slice[r]),
                    &mut scratch.nodes_u32,
                    &mut scratch.order,
                )
            }
            (StratumRows::All(n), None) => PredictorRanks::rank_into_u32_with_scratch(
                n,
                x.column(column).iter().copied(),
                &mut scratch.nodes_u32,
                &mut scratch.order,
            ),
            (StratumRows::Indexed(idx_rows), None) => PredictorRanks::rank_into_u32_with_scratch(
                idx_rows.len(),
                idx_rows.iter().map(|&r| x[[r, column]]),
                &mut scratch.nodes_u32,
                &mut scratch.order,
            ),
        };
        if use_custom_sort {
            resort_ties_u32_into(
                &prepared.sort_stop,
                &prepared.predictor_ties,
                &scratch.nodes_u32,
                &mut scratch.sort_stop,
                &mut scratch.order,
            );
        }
        (&scratch.nodes_u32, levels)
    };
    let sort_stop: &[usize] = if use_custom_sort {
        &scratch.sort_stop
    } else {
        &prepared.sort_stop
    };

    concordance_sweep_prefix_into(
        &SortedSweepInput {
            start_sorted: prepared.start_sorted.as_deref(),
            wt_start_sorted: prepared.wt_start_sorted.as_deref(),
            stop_sorted: &prepared.stop_sorted,
            status_sorted: &prepared.status_sorted,
            node: ranks_slice,
            ntree,
            nevent: prepared.nevent,
            weight: &prepared.weight,
            unit_weights: prepared.unit_weights,
            timewt: &prepared.timewt,
            sort_start: prepared.sort_start.as_deref(),
            sort_stop,
        },
        std_err,
        ranks,
        full_influence,
        allow_parallel,
        &mut scratch.sweep,
    )
}

fn docount(
    prepared: &PreparedStratum<'_>,
    x: ArrayView2<'_, f64>,
    rows: StratumRows<'_>,
    column: usize,
    std_err: bool,
    ranks: bool,
) -> SweepOutput {
    let mut scratch = ColumnScratch::default();
    let count = docount_into(
        prepared,
        x,
        x.column(column).to_slice(),
        None,
        rows,
        column,
        std_err,
        ranks,
        true,
        false,
        &mut scratch,
    );
    SweepOutput {
        count,
        influence: scratch.sweep.influence,
        resid: scratch.sweep.resid,
    }
}

fn empty_ranks() -> ConcordanceRanks {
    ConcordanceRanks {
        time: Vec::new(),
        rank: Vec::new(),
        timewt: Vec::new(),
        casewt: Vec::new(),
    }
}

fn append_ranks_slice(
    table: &mut ConcordanceRanks,
    death_times: &[f64],
    resid_rows: &[[f64; 3]],
    reverse: bool,
) {
    let m = death_times.len().min(resid_rows.len());
    if m == 0 {
        return;
    }
    let maybe_neg = |v: f64| if reverse { -v } else { v };
    if resid_rows[..m].iter().all(|r| r[1] > 0.0) {
        table.time.extend_from_slice(&death_times[..m]);
        let old = table.rank.len();
        table.rank.reserve(m);
        table.timewt.reserve(m);
        table.casewt.reserve(m);
        // SAFETY: `rank`, `timewt`, and `casewt` all had equal length `old` and
        // reserved capacity for `m` additional elements, all written before `set_len`.
        unsafe {
            let rp = table.rank.as_mut_ptr().add(old);
            let tp = table.timewt.as_mut_ptr().add(old);
            let cp = table.casewt.as_mut_ptr().add(old);
            for (k, resid) in resid_rows[..m].iter().enumerate() {
                rp.add(k).write(maybe_neg(resid[0]));
                tp.add(k).write(resid[1]);
                cp.add(k).write(resid[2]);
            }
            table.rank.set_len(old + m);
            table.timewt.set_len(old + m);
            table.casewt.set_len(old + m);
        }
        return;
    }
    table.time.reserve(m);
    table.rank.reserve(m);
    table.timewt.reserve(m);
    table.casewt.reserve(m);
    for (&time, resid) in death_times.iter().zip(resid_rows) {
        if resid[1] > 0.0 {
            table.time.push(time);
            table.rank.push(maybe_neg(resid[0]));
            table.timewt.push(resid[1]);
            table.casewt.push(resid[2]);
        }
    }
}

#[cfg(test)]
#[allow(clippy::excessive_precision)]
mod tests {
    use super::*;
    use crate::internal::typed_inputs::{CountingProcessData, SurvivalData};
    use ndarray::Array2;

    fn right(time: &[f64], status: &[i32]) -> SurvivalData {
        SurvivalData::try_new(time.to_vec(), status.to_vec()).unwrap()
    }

    fn column(values: &[f64]) -> Array2<f64> {
        Array2::from_shape_vec((values.len(), 1), values.to_vec()).unwrap()
    }

    fn fit(
        time: &[f64],
        status: &[i32],
        x: &[f64],
        options: &ConcordanceOptions,
    ) -> ConcordanceFit {
        let data = right(time, status);
        concordancefit(
            SurvResponse::Right(&data),
            column(x).view(),
            None,
            None,
            None,
            options,
        )
        .unwrap()
    }

    fn assert_counts(actual: &ConcordanceCounts, expected: [f64; 5]) {
        let actual = [
            actual.concordant,
            actual.discordant,
            actual.tied_x,
            actual.tied_y,
            actual.tied_xy,
        ];
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-12, "{actual:?} != {expected:?}");
        }
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "{actual} != {expected}"
        );
    }

    const TIME: [f64; 8] = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0];
    const STATUS: [i32; 8] = [1, 1, 0, 1, 1, 1, 0, 1];
    const X: [f64; 8] = [0.5, 0.2, 0.5, 0.9, 0.2, 0.7, 0.1, 0.9];

    #[test]
    fn counts_variances_influence_and_ranks_match_r() {
        let out = fit(
            &TIME,
            &STATUS,
            &X,
            &ConcordanceOptions {
                influence: 3,
                ranks: true,
                ..ConcordanceOptions::default()
            },
        );
        assert_eq!(out.n, 8);
        assert_counts(&out.count[0], [9.0, 9.0, 3.0, 1.0, 0.0]);
        assert_close(out.concordance[0], 0.5);
        assert_close(out.var.as_ref().unwrap()[0][0], 0.029478458049886618);
        assert_close(out.cvar.as_ref().unwrap()[0], 0.03020327178490444);
        let dfbeta = out.dfbeta.as_ref().unwrap();
        let expected = [
            0.0,
            0.047619047619047616,
            0.023809523809523808,
            -0.023809523809523808,
            -0.047619047619047616,
            0.023809523809523808,
            -0.119047619047619041,
            0.095238095238095233,
        ];
        for (row, expected) in dfbeta.iter().zip(expected) {
            assert_close(row[0], expected);
        }
        let influence = &out.influence.as_ref().unwrap()[0];
        let expected = [
            [3.0, 3.0, 1.0, 0.0, 0.0],
            [4.0, 2.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 0.0],
            [2.0, 3.0, 1.0, 0.0, 0.0],
            [1.0, 3.0, 1.0, 1.0, 0.0],
            [3.0, 2.0, 0.0, 1.0, 0.0],
            [0.0, 5.0, 0.0, 0.0, 0.0],
            [4.0, 0.0, 1.0, 0.0, 0.0],
        ];
        for (row, expected) in influence.iter().zip(expected) {
            assert_eq!(row.as_slice(), &expected);
        }
        let ranks = &out.ranks.as_ref().unwrap()[0];
        assert_eq!(ranks.time, vec![1.0, 2.0, 3.0, 4.0, 4.0, 6.0]);
        let expected = [0.0, 0.42857142857142855, -0.6, -0.25, 0.25, 0.0];
        for (actual, expected) in ranks.rank.iter().zip(expected) {
            assert_close(*actual, expected);
        }
        assert_eq!(ranks.timewt, vec![8.0, 7.0, 5.0, 4.0, 4.0, 1.0]);
        assert_eq!(ranks.casewt, vec![1.0; 6]);
    }

    #[test]
    fn signed_zero_event_and_censor_times_match_stock_r() {
        // R survival 3.8-12 concordancefit(Surv(c(0, -0, 1), c(1, 0, 1)),
        // matrix(1:3, ncol=1), influence=3, ranks=TRUE).
        for timefix in [false, true] {
            let out = fit(
                &[0.0, -0.0, 1.0],
                &[1, 0, 1],
                &[1.0, 2.0, 3.0],
                &ConcordanceOptions {
                    timefix,
                    influence: 3,
                    ranks: true,
                    ..ConcordanceOptions::default()
                },
            );
            assert_counts(&out.count[0], [2.0, 0.0, 0.0, 0.0, 0.0]);
            assert_eq!(out.concordance, [1.0]);
            assert_eq!(out.var, Some(vec![vec![0.0]]));
            assert_close(out.cvar.as_ref().unwrap()[0], 1.0 / 6.0);
            assert_eq!(out.dfbeta, Some(vec![vec![0.0]; 3]));
            assert_eq!(
                out.influence,
                Some(vec![vec![
                    vec![2.0, 0.0, 0.0, 0.0, 0.0],
                    vec![1.0, 0.0, 0.0, 0.0, 0.0],
                    vec![1.0, 0.0, 0.0, 0.0, 0.0],
                ]]),
            );
            let ranks = &out.ranks.as_ref().unwrap()[0];
            assert_eq!(ranks.time, [0.0, 1.0]);
            assert_close(ranks.rank[0], 2.0 / 3.0);
            assert_eq!(ranks.rank[1], 0.0);
            assert_eq!(ranks.timewt, [3.0, 1.0]);
            assert_eq!(ranks.casewt, [1.0, 1.0]);
        }
    }

    #[test]
    fn signed_zero_times_preserve_joint_predictors_and_counting_process_results() {
        let stop = [0.0, -0.0, 0.0, -0.0, 1.0, 2.0, 3.0, 3.0];
        let canonical = [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0];
        let status = [1, 1, 1, 1, 1, 0, 1, 1];
        let start = [-1.0, -1.0, -1.0, -1.0, -1.0, -0.0, 1.0, 0.0];
        let x = ndarray::arr2(&[
            [0.0, 1.0],
            [1.0, 0.0],
            [2.0, 1.0],
            [3.0, 0.0],
            [1.0, 2.0],
            [0.0, 1.0],
            [2.0, 0.0],
            [1.0, 1.0],
        ]);
        let weights = [1.0, 0.5, 1.5, 1.0, 2.0, 0.0, 3.0, 1.0];
        for counting in [false, true] {
            for timewt in [
                TimeWeight::N,
                TimeWeight::S,
                TimeWeight::SOverG,
                TimeWeight::NOverG2,
                TimeWeight::I,
            ] {
                if counting && matches!(timewt, TimeWeight::SOverG | TimeWeight::NOverG2) {
                    continue;
                }
                for std_err in [false, true] {
                    for timefix in [false, true] {
                        let options = ConcordanceOptions {
                            timewt,
                            timefix,
                            std_err,
                            influence: 3,
                            ranks: true,
                            ..ConcordanceOptions::default()
                        };
                        let evaluate = |stop: &[f64]| {
                            let right = right(stop, &status);
                            let intervals = CountingProcessData::try_new(
                                start.to_vec(),
                                stop.to_vec(),
                                status.to_vec(),
                            )
                            .unwrap();
                            concordancefit(
                                if counting {
                                    SurvResponse::Counting(&intervals)
                                } else {
                                    SurvResponse::Right(&right)
                                },
                                x.view(),
                                Some(&weights),
                                None,
                                Some(&[0, 0, 1, 1, 2, 2, 3, 3]),
                                &options,
                            )
                            .unwrap()
                        };
                        let actual = evaluate(&stop);
                        let expected = evaluate(&canonical);
                        assert_eq!(
                            actual.count, expected.count,
                            "{counting} {timewt:?} {std_err} {timefix}"
                        );
                        assert_eq!(actual.concordance, expected.concordance);
                        assert_eq!(actual.var, expected.var);
                        assert_eq!(actual.cvar, expected.cvar);
                        assert_eq!(actual.dfbeta, expected.dfbeta);
                        assert_eq!(actual.influence, expected.influence);
                        assert_eq!(actual.ranks, expected.ranks);
                    }
                }
            }
        }
    }

    #[test]
    fn signed_zero_predictors_keep_stock_r_rank_row_order() {
        // For tied event times and equal predictors, R reverses the stable
        // input order when it emits ranks, independently of the zero sign.
        let data = right(&[1.0, 1.0, 2.0], &[1, 1, 1]);
        let x = ndarray::arr2(&[[0.0, 0.0], [-0.0, 0.0], [1.0, 1.0]]);
        let out = concordancefit(
            SurvResponse::Right(&data),
            x.view(),
            Some(&[1.0, 2.0, 1.0]),
            None,
            None,
            &ConcordanceOptions {
                ranks: true,
                ..ConcordanceOptions::default()
            },
        )
        .unwrap();
        for ranks in out.ranks.unwrap() {
            assert_eq!(ranks.casewt, [2.0, 1.0, 1.0]);
            assert_eq!(ranks.rank, [0.25, 0.25, 0.0]);
            assert_eq!(ranks.timewt, [4.0, 4.0, 1.0]);
        }
    }

    #[test]
    fn reverse_flips_the_statistic_and_the_counts() {
        let plain = fit(
            &TIME,
            &STATUS,
            &X,
            &ConcordanceOptions {
                influence: 3,
                ranks: true,
                ..ConcordanceOptions::default()
            },
        );
        let reversed = fit(
            &TIME,
            &STATUS,
            &X,
            &ConcordanceOptions {
                reverse: true,
                influence: 3,
                ranks: true,
                ..ConcordanceOptions::default()
            },
        );
        assert_close(reversed.concordance[0], 1.0 - plain.concordance[0]);
        assert_eq!(reversed.count[0].concordant, plain.count[0].discordant);
        assert_eq!(reversed.count[0].discordant, plain.count[0].concordant);
        assert_eq!(reversed.count[0].tied_x, plain.count[0].tied_x);
        assert_eq!(reversed.var, plain.var);
        assert_eq!(reversed.cvar, plain.cvar);
        let (plain_df, reversed_df) = (plain.dfbeta.unwrap(), reversed.dfbeta.unwrap());
        for (a, b) in plain_df.iter().zip(&reversed_df) {
            assert_eq!(a[0], -b[0]);
        }
        let (plain_inf, reversed_inf) = (plain.influence.unwrap(), reversed.influence.unwrap());
        for (a, b) in plain_inf[0].iter().zip(&reversed_inf[0]) {
            assert_eq!(vec![a[1], a[0], a[2], a[3], a[4]], *b);
        }
        let (plain_ranks, reversed_ranks) = (plain.ranks.unwrap(), reversed.ranks.unwrap());
        for (a, b) in plain_ranks[0].rank.iter().zip(&reversed_ranks[0].rank) {
            assert_eq!(*a, -b);
        }
    }

    #[test]
    fn ymax_zeroes_late_event_times() {
        let out = fit(
            &TIME,
            &STATUS,
            &X,
            &ConcordanceOptions {
                ymax: Some(3.0),
                ..ConcordanceOptions::default()
            },
        );
        assert_counts(&out.count[0], [7.0, 7.0, 3.0, 0.0, 0.0]);
    }

    #[test]
    fn strata_keep_per_stratum_counts_and_pool_the_statistic() {
        let data = right(&TIME, &STATUS);
        let strata = [1, 1, 1, 1, 2, 2, 2, 2];
        let out = concordancefit(
            SurvResponse::Right(&data),
            column(&X).view(),
            None,
            Some(&strata),
            None,
            &ConcordanceOptions::default(),
        )
        .unwrap();
        assert_eq!(out.count.len(), 2);
        assert_eq!(out.count_strata, Some(vec![1, 2]));
        assert_counts(&out.count[0], [3.0, 1.0, 1.0, 0.0, 0.0]);
        assert_counts(&out.count[1], [2.0, 2.0, 0.0, 1.0, 0.0]);
        assert_close(out.concordance[0], 0.61111111111111116);
        assert_close(out.var.as_ref().unwrap()[0][0], 0.037265660722450848);
        let collapsed = concordancefit(
            SurvResponse::Right(&data),
            column(&X).view(),
            None,
            Some(&strata),
            None,
            &ConcordanceOptions {
                keepstrata: 0,
                ..ConcordanceOptions::default()
            },
        )
        .unwrap();
        assert_eq!(collapsed.count.len(), 1);
        assert!(collapsed.count_strata.is_none());
        assert_counts(&collapsed.count[0], [5.0, 3.0, 1.0, 1.0, 0.0]);
        assert_eq!(collapsed.var, out.var);
    }

    fn twelve_strata() -> (SurvivalData, Vec<f64>, Vec<i32>) {
        let time = [
            17.6, 80.9, 39.1, 33.4, 60.6, 60.8, 13.3, 30.2, 58.2, 63.5, 51.7, 51.0, 53.9, 56.2,
            86.9, 83.1, 12.0, 70.7, 89.9, 28.7, 23.6, 2.5, 13.8, 10.2, 24.5, 79.3, 60.4, 91.1,
            56.5, 75.8, 38.5, 38.0, 17.9, 45.9, 26.6, 34.3, 89.1, 21.0, 58.3, 21.6, 28.9, 78.8,
            18.1, 57.5, 42.5, 27.5, 5.7, 11.2, 32.1, 80.3, 23.7, 22.1, 87.8, 99.3, 84.6, 91.1,
            47.7, 23.2, 13.7, 28.7,
        ];
        let status = [
            1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1,
            0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0,
            1, 0,
        ];
        let x = vec![
            0.9, 0.85, 0.73, 0.74, -0.35, 0.71, 1.3, 0.04, -0.98, 0.79, 0.79, -0.31, 1.7, -0.79,
            0.35, -2.27, -0.16, 1.13, -0.46, -0.9, 0.73, -0.81, 0.27, -1.74, -1.41, -0.45, -1.04,
            1.36, 0.92, -0.79, 0.57, 0.92, 0.26, 0.35, 1.17, -0.48, -0.42, 0.96, -1.29, 0.19,
            -0.03, 0.47, 1.02, 0.27, 0.23, 0.75, 1.22, 0.38, -0.99, -0.16, 1.74, -0.35, 0.69, 1.22,
            0.79, -0.01, 0.22, -0.89, 0.44, -0.89,
        ];
        let strata = (1..=12).flat_map(|s| [s; 5]).collect();
        (right(&time, &status), x, strata)
    }

    #[test]
    fn more_than_ten_strata_apply_the_single_event_rule_to_the_total_as_r_merges() {
        let (data, x, strata) = twelve_strata();
        let fit_with = |x: ArrayView2<'_, f64>, keepstrata: usize| {
            concordancefit(
                SurvResponse::Right(&data),
                x,
                None,
                Some(&strata),
                None,
                &ConcordanceOptions {
                    timewt: TimeWeight::I,
                    keepstrata,
                    ..ConcordanceOptions::default()
                },
            )
            .unwrap()
        };
        let merged = fit_with(column(&x).view(), 10);
        assert_close(merged.concordance[0], 0.42081949058693247);
        assert_close(merged.var.as_ref().unwrap()[0][0], 0.013547863894429264);
        assert_close(merged.cvar.as_ref().unwrap()[0], 0.025316129696876);
        assert_counts(
            &merged.count[0],
            [6.3333333333333339, 8.7166666666666668, 0.0, 0.0, 0.0],
        );
        let kept = fit_with(column(&x).view(), usize::MAX);
        assert_close(kept.concordance[0], 0.38200339558573854);
        assert_close(kept.var.as_ref().unwrap()[0][0], 0.01578023129065367);

        let mut two = Array2::zeros((60, 2));
        for (i, time) in data.time.iter().enumerate() {
            two[[i, 0]] = x[i];
            two[[i, 1]] = time % 7.0;
        }
        let pooled = fit_with(two.view(), 10);
        assert_close(pooled.concordance[0], 0.42081949058693247);
        assert_close(pooled.concordance[1], 0.449612403100775);
        let var = pooled.var.as_ref().unwrap();
        assert_close(var[0][0], 0.013547863894429264);
        assert_close(var[0][1], -0.000178919511911112);
        assert_close(var[1][1], 0.014723119736335109);
        assert_close(pooled.cvar.as_ref().unwrap()[1], 0.0254044289430212);

        let mut status = data.status.clone();
        status.iter_mut().for_each(|s| *s = 0);
        status[2] = 1;
        let single = right(&data.time, &status);
        let out = concordancefit(
            SurvResponse::Right(&single),
            column(&x).view(),
            None,
            Some(&strata),
            None,
            &ConcordanceOptions {
                timewt: TimeWeight::I,
                ..ConcordanceOptions::default()
            },
        )
        .unwrap();
        assert_counts(&out.count[0], [1.0, 1.0, 0.0, 0.0, 0.0]);
        assert_close(out.var.as_ref().unwrap()[0][0], 0.125);
    }

    #[test]
    fn time_weights_match_r() {
        let cases = [
            (
                TimeWeight::S,
                [9.4, 10.0, 3.2, 1.2, 0.0],
                0.031057472926532059,
            ),
            (
                TimeWeight::SOverG,
                [9.88, 11.2, 3.44, 1.44, 0.0],
                0.032793061463206923,
            ),
            (
                TimeWeight::NOverG2,
                [9.88, 11.2, 3.44, 1.44, 0.0],
                0.032793061463206943,
            ),
            (
                TimeWeight::I,
                [
                    1.4464285714285714,
                    1.6178571428571429,
                    0.46785714285714286,
                    0.25,
                    0.0,
                ],
                0.036680341889530892,
            ),
        ];
        for (timewt, counts, var) in cases {
            let out = fit(
                &TIME,
                &STATUS,
                &X,
                &ConcordanceOptions {
                    timewt,
                    ..ConcordanceOptions::default()
                },
            );
            assert_counts(&out.count[0], counts);
            assert!(
                (out.var.as_ref().unwrap()[0][0] - var).abs() < 1e-12,
                "{timewt:?} var"
            );
        }
        let out = fit(
            &TIME,
            &STATUS,
            &X,
            &ConcordanceOptions {
                timewt: TimeWeight::S,
                ..ConcordanceOptions::default()
            },
        );
        assert_close(out.cvar.as_ref().unwrap()[0], 0.027801008021659596);
    }

    #[test]
    fn case_weights_and_clusters_match_r() {
        let data = right(&TIME, &STATUS);
        let weights = [1.0, 2.0, 0.5, 1.5, 1.0, 2.0, 0.5, 1.5];
        let options = ConcordanceOptions {
            influence: 1,
            ..ConcordanceOptions::default()
        };
        let weighted = concordancefit(
            SurvResponse::Right(&data),
            column(&X).view(),
            Some(&weights),
            None,
            None,
            &options,
        )
        .unwrap();
        assert_counts(&weighted.count[0], [20.5, 11.25, 4.75, 2.0, 0.0]);
        assert_close(weighted.var.as_ref().unwrap()[0][0], 0.019449795103506584);
        let expected = [
            -0.0106961906549071124,
            0.0540439106774254080,
            0.0084912741602552067,
            -0.0519328204165884835,
            -0.0431131544379808607,
            0.0233627322199286905,
            -0.0643882529555263594,
            0.0842325014073934952,
        ];
        for (row, expected) in weighted.dfbeta.unwrap().iter().zip(expected) {
            assert_close(row[0], expected);
        }

        let cluster = [1, 1, 2, 2, 3, 3, 4, 4];
        let clustered = concordancefit(
            SurvResponse::Right(&data),
            column(&X).view(),
            None,
            None,
            Some(&cluster),
            &options,
        )
        .unwrap();
        assert_close(clustered.var.as_ref().unwrap()[0][0], 0.0034013605442176865);
        let expected = [
            0.047619047619047616,
            0.0,
            -0.023809523809523808,
            -0.023809523809523808,
        ];
        let dfbeta = clustered.dfbeta.unwrap();
        assert_eq!(dfbeta.len(), 4);
        for (row, expected) in dfbeta.iter().zip(expected) {
            assert_close(row[0], expected);
        }
    }

    #[test]
    fn zero_weight_deaths_are_no_ops_for_every_time_weight() {
        let all = [
            TimeWeight::N,
            TimeWeight::S,
            TimeWeight::SOverG,
            TimeWeight::NOverG2,
            TimeWeight::I,
        ];
        let weights = [1.0, 2.0, 0.5, 1.5, 1.0, 2.0, 0.5, 1.5];
        for dropped in [3usize, 7] {
            let mut zeroed = weights;
            zeroed[dropped] = 0.0;
            let keep: Vec<usize> = (0..8).filter(|&i| i != dropped).collect();
            let time: Vec<f64> = keep.iter().map(|&i| TIME[i]).collect();
            let status: Vec<i32> = keep.iter().map(|&i| STATUS[i]).collect();
            let x: Vec<f64> = keep.iter().map(|&i| X[i]).collect();
            let wt: Vec<f64> = keep.iter().map(|&i| weights[i]).collect();
            let full = right(&TIME, &STATUS);
            let reduced = right(&time, &status);
            for timewt in all {
                let options = ConcordanceOptions {
                    timewt,
                    influence: 1,
                    ..ConcordanceOptions::default()
                };
                let with_zero = concordancefit(
                    SurvResponse::Right(&full),
                    column(&X).view(),
                    Some(&zeroed),
                    None,
                    None,
                    &options,
                )
                .unwrap();
                let without = concordancefit(
                    SurvResponse::Right(&reduced),
                    column(&x).view(),
                    Some(&wt),
                    None,
                    None,
                    &options,
                )
                .unwrap();
                assert_eq!(with_zero.n, 8);
                assert_eq!(
                    with_zero.count, without.count,
                    "{timewt:?} dropped {dropped}"
                );
                assert_close(with_zero.concordance[0], without.concordance[0]);
                assert_close(
                    with_zero.var.as_ref().unwrap()[0][0],
                    without.var.as_ref().unwrap()[0][0],
                );
                let dfbeta = with_zero.dfbeta.as_ref().unwrap();
                assert_eq!(dfbeta[dropped][0], 0.0);
                for (&i, row) in keep.iter().zip(without.dfbeta.as_ref().unwrap()) {
                    assert_close(dfbeta[i][0], row[0]);
                }
                assert_close(
                    with_zero.cvar.as_ref().unwrap()[0],
                    without.cvar.as_ref().unwrap()[0],
                );
            }
            let start = vec![0.0; 8];
            let counting =
                CountingProcessData::try_new(start, TIME.to_vec(), STATUS.to_vec()).unwrap();
            for timewt in [TimeWeight::S, TimeWeight::I] {
                let options = ConcordanceOptions {
                    timewt,
                    ..ConcordanceOptions::default()
                };
                let with_zero = concordancefit(
                    SurvResponse::Counting(&counting),
                    column(&X).view(),
                    Some(&zeroed),
                    None,
                    None,
                    &options,
                )
                .unwrap();
                let without = concordancefit(
                    SurvResponse::Right(&reduced),
                    column(&x).view(),
                    Some(&wt),
                    None,
                    None,
                    &options,
                )
                .unwrap();
                assert_eq!(
                    with_zero.count, without.count,
                    "{timewt:?} dropped {dropped}"
                );
                assert_close(
                    with_zero.var.as_ref().unwrap()[0][0],
                    without.var.as_ref().unwrap()[0][0],
                );
                assert_close(
                    with_zero.cvar.as_ref().unwrap()[0],
                    without.cvar.as_ref().unwrap()[0],
                );
            }
        }
    }

    #[test]
    fn several_predictors_give_a_covariance_matrix() {
        let data = right(&TIME, &STATUS);
        let y: Vec<f64> = X.iter().map(|v| 1.0 - v).collect();
        let mut x = Array2::zeros((8, 2));
        for i in 0..8 {
            x[[i, 0]] = X[i];
            x[[i, 1]] = y[i];
        }
        let out = concordancefit(
            SurvResponse::Right(&data),
            x.view(),
            None,
            None,
            None,
            &ConcordanceOptions {
                influence: 1,
                ..ConcordanceOptions::default()
            },
        )
        .unwrap();
        let single = fit(&TIME, &STATUS, &X, &ConcordanceOptions::default());
        assert_eq!(out.concordance.len(), 2);
        assert_close(out.concordance[0], single.concordance[0]);
        assert_close(out.concordance[1], 1.0 - single.concordance[0]);
        let var = out.var.as_ref().unwrap();
        assert_eq!(var.len(), 2);
        assert_close(var[0][0], single.var.as_ref().unwrap()[0][0]);
        assert_close(var[0][1], -var[0][0]);
        assert_eq!(out.dfbeta.as_ref().unwrap()[0].len(), 2);
        assert_eq!(out.cvar.as_ref().unwrap().len(), 2);
    }

    #[test]
    fn shared_preparation_matches_individual_predictor_fits() {
        let n = 48;
        let stop: Vec<f64> = (0..n)
            .map(|i| 1.0 + ((i * 17) % 12) as f64 + if i % 7 == 0 { 1e-10 } else { 0.0 })
            .collect();
        let status: Vec<i32> = (0..n)
            .map(|i| i32::from(i % 5 != 0 && i % 3 != 2))
            .collect();
        let start: Vec<f64> = stop
            .iter()
            .enumerate()
            .map(|(i, &time)| (time - 1.0 - (i % 4) as f64).max(-1.0))
            .collect();
        let right = right(&stop, &status);
        let counting = CountingProcessData::try_new(start, stop, status).unwrap();
        let x = Array2::from_shape_fn((n, 4), |(i, column)| {
            let value = ((i * (7 + 2 * column) + column) % 5) as f64;
            if value == 0.0 && i % 2 == 0 {
                -0.0
            } else {
                value
            }
        });
        let weights: Vec<f64> = (0..n)
            .map(|i| {
                if i % 13 == 0 {
                    0.0
                } else {
                    0.2 + (i % 7) as f64 * 0.1
                }
            })
            .collect();
        let strata: Vec<i32> = (0..n).map(|i| (i % 3) as i32).collect();
        let cluster: Vec<i32> = (0..n).map(|i| (i / 4) as i32).collect();
        for counting_process in [false, true] {
            for timewt in [
                TimeWeight::N,
                TimeWeight::S,
                TimeWeight::SOverG,
                TimeWeight::NOverG2,
                TimeWeight::I,
            ] {
                if counting_process && matches!(timewt, TimeWeight::SOverG | TimeWeight::NOverG2) {
                    continue;
                }
                for std_err in [false, true] {
                    for reverse in [false, true] {
                        for timefix in [false, true] {
                            let options = ConcordanceOptions {
                                timewt,
                                ymin: Some(3.0),
                                ymax: Some(9.0),
                                influence: 3,
                                ranks: true,
                                reverse,
                                timefix,
                                keepstrata: 0,
                                std_err,
                            };
                            let score = |predictor: ArrayView2<'_, f64>| {
                                let response = if counting_process {
                                    SurvResponse::Counting(&counting)
                                } else {
                                    SurvResponse::Right(&right)
                                };
                                concordancefit(
                                    response,
                                    predictor,
                                    Some(&weights),
                                    Some(&strata),
                                    Some(&cluster),
                                    &options,
                                )
                                .unwrap()
                            };
                            let joint = score(x.view());
                            let singles: Vec<ConcordanceFit> = x
                                .axis_iter(ndarray::Axis(1))
                                .map(|values| score(column(&values.to_vec()).view()))
                                .collect();
                            for (index, single) in singles.iter().enumerate() {
                                assert_close(joint.concordance[index], single.concordance[0]);
                                let count = single.count[0];
                                assert_counts(
                                    &joint.count[index],
                                    [
                                        count.concordant,
                                        count.discordant,
                                        count.tied_x,
                                        count.tied_y,
                                        count.tied_xy,
                                    ],
                                );
                                if std_err {
                                    assert_close(
                                        joint.cvar.as_ref().unwrap()[index],
                                        single.cvar.as_ref().unwrap()[0],
                                    );
                                    assert_close(
                                        joint.var.as_ref().unwrap()[index][index],
                                        single.var.as_ref().unwrap()[0][0],
                                    );
                                    for (joint_row, single_row) in joint
                                        .dfbeta
                                        .as_ref()
                                        .unwrap()
                                        .iter()
                                        .zip(single.dfbeta.as_ref().unwrap())
                                    {
                                        assert_close(joint_row[index], single_row[0]);
                                    }
                                    for (joint_row, single_row) in joint.influence.as_ref().unwrap()
                                        [index]
                                        .iter()
                                        .zip(&single.influence.as_ref().unwrap()[0])
                                    {
                                        for (&actual, &expected) in joint_row.iter().zip(single_row)
                                        {
                                            assert_close(actual, expected);
                                        }
                                    }
                                    let actual = &joint.ranks.as_ref().unwrap()[index];
                                    let expected = &single.ranks.as_ref().unwrap()[0];
                                    assert_eq!(actual.time, expected.time);
                                    assert_eq!(actual.casewt, expected.casewt);
                                    for (&actual, &expected) in actual
                                        .rank
                                        .iter()
                                        .chain(&actual.timewt)
                                        .zip(expected.rank.iter().chain(&expected.timewt))
                                    {
                                        assert_close(actual, expected);
                                    }
                                }
                            }
                            if std_err {
                                for first in 0..x.ncols() {
                                    for second in 0..x.ncols() {
                                        let expected = singles[first]
                                            .dfbeta
                                            .as_ref()
                                            .unwrap()
                                            .iter()
                                            .zip(singles[second].dfbeta.as_ref().unwrap())
                                            .map(|(a, b)| a[0] * b[0])
                                            .sum();
                                        assert_close(
                                            joint.var.as_ref().unwrap()[first][second],
                                            expected,
                                        );
                                    }
                                }
                            } else {
                                assert!(joint.var.is_none() && joint.cvar.is_none());
                                assert!(
                                    joint.dfbeta.is_none()
                                        && joint.influence.is_none()
                                        && joint.ranks.is_none()
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn counting_process_data_with_zero_starts_matches_right_censored() {
        let start = vec![0.0; 8];
        let counting = CountingProcessData::try_new(start, TIME.to_vec(), STATUS.to_vec()).unwrap();
        let options = ConcordanceOptions {
            influence: 3,
            ranks: true,
            timewt: TimeWeight::S,
            ..ConcordanceOptions::default()
        };
        let plain = fit(&TIME, &STATUS, &X, &options);
        let counting = concordancefit(
            SurvResponse::Counting(&counting),
            column(&X).view(),
            None,
            None,
            None,
            &options,
        )
        .unwrap();
        assert_close(plain.concordance[0], counting.concordance[0]);
        assert_eq!(plain.count, counting.count);
        assert_close(plain.var.unwrap()[0][0], counting.var.unwrap()[0][0]);
        assert_eq!(plain.influence, counting.influence);
        assert_eq!(plain.ranks, counting.ranks);
    }

    #[test]
    fn std_err_false_returns_counts_only() {
        let out = fit(
            &TIME,
            &STATUS,
            &X,
            &ConcordanceOptions {
                std_err: false,
                influence: 3,
                ranks: true,
                ..ConcordanceOptions::default()
            },
        );
        let full = fit(&TIME, &STATUS, &X, &ConcordanceOptions::default());
        assert_eq!(out.count, full.count);
        assert_eq!(out.concordance, full.concordance);
        assert!(out.var.is_none() && out.cvar.is_none());
        assert!(out.dfbeta.is_none() && out.influence.is_none() && out.ranks.is_none());
    }

    #[test]
    fn rejects_invalid_arguments() {
        let data = right(&TIME, &STATUS);
        let x = column(&X);
        let bad = concordancefit(
            SurvResponse::Right(&data),
            x.view(),
            Some(&[1.0; 7]),
            None,
            None,
            &ConcordanceOptions::default(),
        );
        assert!(bad.is_err());
        let counting =
            CountingProcessData::try_new(vec![0.0; 8], TIME.to_vec(), STATUS.to_vec()).unwrap();
        let bad = concordancefit(
            SurvResponse::Counting(&counting),
            x.view(),
            None,
            None,
            None,
            &ConcordanceOptions {
                timewt: TimeWeight::NOverG2,
                ..ConcordanceOptions::default()
            },
        );
        assert!(bad.unwrap_err().to_string().contains("not supported"));
        assert!(TimeWeight::parse("G").is_err());
        assert_eq!(TimeWeight::parse("S/G").unwrap(), TimeWeight::SOverG);
    }

    #[test]
    fn parallel_multicolumn_and_right_paths_match_single_column_fits() {
        // 1. Multi-column counting-process parallel path (`n >= 2048, nvar > 1`).
        let (n, nvar) = (2500, 10);
        let time: Vec<f64> = (0..n).map(|i| 1.0 + ((i * 397) % 600) as f64).collect();
        let status: Vec<i32> = (0..n).map(|i| i32::from(i % 4 != 0)).collect();
        let start: Vec<f64> = time.iter().map(|&t| (t - 25.0).max(0.0)).collect();
        let x = Array2::from_shape_fn((n, nvar), |(i, c)| {
            ((i * (31 + c * 7) + c * 13) % 89) as f64
        });
        let weights: Vec<f64> = (0..n).map(|i| 0.5 + (i % 7) as f64 * 0.25).collect();
        let counting = CountingProcessData::try_new(start, time, status).unwrap();
        let options = ConcordanceOptions {
            timewt: TimeWeight::I,
            influence: 3,
            ranks: true,
            ..ConcordanceOptions::default()
        };
        let multi = concordancefit(
            SurvResponse::Counting(&counting),
            x.view(),
            Some(&weights),
            None,
            None,
            &options,
        )
        .unwrap();
        for col in [0, 3, 9] {
            let col_mat = x.slice(ndarray::s![.., col..col + 1]).to_owned();
            let single = concordancefit(
                SurvResponse::Counting(&counting),
                col_mat.view(),
                Some(&weights),
                None,
                None,
                &options,
            )
            .unwrap();
            assert_eq!(multi.count[col], single.count[0]);
            assert_eq!(
                multi.concordance[col].to_bits(),
                single.concordance[0].to_bits()
            );
            assert_close(
                multi.var.as_ref().unwrap()[col][col],
                single.var.as_ref().unwrap()[0][0],
            );
            assert_eq!(
                multi.influence.as_ref().unwrap()[col],
                single.influence.as_ref().unwrap()[0]
            );
            assert_eq!(
                multi.ranks.as_ref().unwrap()[col],
                single.ranks.as_ref().unwrap()[0]
            );
        }

        // 2. Large right-censored parallel sweep (`n >= 24_576`) vs multi-col serial sweep.
        let n = 25_000usize;
        let time: Vec<f64> = (0..n).map(|i| 1.0 + ((i * 4999) % 500) as f64).collect();
        let status: Vec<i32> = (0..n).map(|i| i32::from(i % 3 != 0)).collect();
        let x = Array2::from_shape_fn((n, 2), |(i, c)| {
            if c == 0 {
                ((i * 37) % 127) as f64
            } else {
                ((i * 19997 + 13) % n) as f64 * 0.125
            }
        });
        let weights: Vec<f64> = (0..n).map(|i| 0.5 + (i % 7) as f64 / 4.0).collect();
        let data = SurvivalData::try_new(time, status).unwrap();
        let opts = ConcordanceOptions::default();
        let multi = concordancefit(
            SurvResponse::Right(&data),
            x.view(),
            Some(&weights),
            None,
            None,
            &opts,
        )
        .unwrap();
        for col in 0..2 {
            let col_mat = x.slice(ndarray::s![.., col..col + 1]).to_owned();
            let single = concordancefit(
                SurvResponse::Right(&data),
                col_mat.view(),
                Some(&weights),
                None,
                None,
                &opts,
            )
            .unwrap();
            assert_eq!(multi.count[col], single.count[0]);
            assert_eq!(
                multi.concordance[col].to_bits(),
                single.concordance[0].to_bits()
            );
            assert_close(
                multi.var.as_ref().unwrap()[col][col],
                single.var.as_ref().unwrap()[0][0],
            );
            assert_close(
                multi.cvar.as_ref().unwrap()[col],
                single.cvar.as_ref().unwrap()[0],
            );
        }
    }

    #[test]
    fn extreme_weights_avoid_cancellation_nan_and_subnormal_reciprocal_overflow() {
        // Right-censored & overflow (+inf) at rank 0 must not cancel or NaN higher ranks.
        let data = right(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 0, 0]);
        let x = column(&[1.0, 2.0, 0.0, 2.0]);
        for std_err in [false, true] {
            let opts = ConcordanceOptions {
                std_err,
                ..ConcordanceOptions::default()
            };
            let r1 = concordancefit(
                SurvResponse::Right(&data),
                x.view(),
                Some(&[1.0, 1.0, 1e17, 1.0]),
                None,
                None,
                &opts,
            )
            .unwrap();
            assert_eq!((r1.count[0].concordant, r1.count[0].tied_x), (2.0, 1.0));
            let d_inf = right(&[1.0, 2.0, 3.0, 4.0], &[1, 0, 0, 0]);
            let r2 = concordancefit(
                SurvResponse::Right(&d_inf),
                column(&[1.0, 2.0, 0.0, 0.0]).view(),
                Some(&[1.0, 1.0, 1e308, 1e308]),
                None,
                None,
                &opts,
            )
            .unwrap();
            assert_eq!((r2.count[0].concordant, r2.count[0].tied_x), (1.0, 0.0));
        }

        // Counting-process exit of huge weight across L0/L1 block sizes.
        for n_pad in [0usize, 16, 80] {
            let (mut start, mut stop, mut status, mut xv, mut w) = (
                vec![0.0, 0.0, 1.5],
                vec![1.0, 2.0, 3.0],
                vec![1, 0, 0],
                vec![1.0, (n_pad + 2) as f64, 0.0],
                vec![1.0, 1.0, 1e17],
            );
            for k in 0..n_pad {
                start.push(2.0);
                stop.push(2.5);
                status.push(0);
                xv.push((k + 2) as f64);
                w.push(0.0);
            }
            let cdata = CountingProcessData::try_new(start, stop, status).unwrap();
            for std_err in [false, true] {
                let res = concordancefit(
                    SurvResponse::Counting(&cdata),
                    column(&xv).view(),
                    Some(&w),
                    None,
                    None,
                    &ConcordanceOptions {
                        std_err,
                        ..ConcordanceOptions::default()
                    },
                )
                .unwrap();
                assert_eq!((res.count[0].concordant, res.concordance[0]), (1.0, 1.0));
            }
        }

        // SOverG tiny variance & death_walkups with huge rank-0 weight.
        let d5 = right(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1, 1, 0, 1, 0]);
        let v = concordancefit(
            SurvResponse::Right(&d5),
            column(&[1.0, 2.0, 3.0, 0.0, 4.0]).view(),
            Some(&[1.0, 1.0, 1e16, 1.0, 1.0]),
            None,
            None,
            &ConcordanceOptions {
                timewt: TimeWeight::SOverG,
                ..ConcordanceOptions::default()
            },
        )
        .unwrap()
        .var
        .unwrap()[0][0];
        assert!(v.is_finite() && (v - 8.0e-64).abs() <= 1e-74, "var={v}");

        let d5b = right(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1, 1, 1, 1, 0]);
        let infl = concordancefit(
            SurvResponse::Right(&d5b),
            column(&[1.0, 2.0, 2.0, 0.0, 2.0]).view(),
            Some(&[1.0, 1.0, 1.0, 1e17, 1.0]),
            None,
            None,
            &ConcordanceOptions {
                influence: 2,
                ..ConcordanceOptions::default()
            },
        )
        .unwrap()
        .influence
        .unwrap();
        assert_eq!(infl[0][4][2], 2.0);

        // Subnormal denom (`1e-160` weights) must not overflow `1.0 / denom` to NaN.
        let d3 = right(&[1.0, 2.0, 3.0], &[1, 1, 0]);
        for influence in [0u8, 1u8] {
            let res = concordancefit(
                SurvResponse::Right(&d3),
                column(&[1.0, 2.0, 3.0]).view(),
                Some(&[1e-160; 3]),
                None,
                None,
                &ConcordanceOptions {
                    std_err: true,
                    influence,
                    ..ConcordanceOptions::default()
                },
            )
            .unwrap();
            assert_eq!(res.var.unwrap()[0][0], 0.0);
        }
    }
}
