use super::survfitkm::{
    aeq_and_order_right_stratified, aeq_counting_cow, exact_aeq_mean_abs, f64_to_sortable_u64,
    resolve_aeq_mean_abs, sortable_u64_to_f64, strata_index, validate_time_status_par,
};
use crate::core::strata_order::validate_intervals;
use crate::data_prep::DEFAULT_TOLERANCE;
use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::dist::pchisq;
use crate::internal::matrix::LuDecomposition;
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatVec, IntVec};
use crate::internal::validation::{
    validate_binary_i32, validate_finite, validate_length, validate_non_empty,
};
use ndarray::Array2;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU32, Ordering};

const PARALLEL_LOGRANK_THRESHOLD: usize = 2048;

#[derive(Clone, Copy)]
enum RhoWeight {
    Zero,
    One,
    Two,
    Half,
    NegOne,
    NegHalf,
    General(f64),
}

impl RhoWeight {
    #[inline]
    fn from_rho(rho: f64) -> Self {
        if rho == 0.0 {
            Self::Zero
        } else if rho == 1.0 {
            Self::One
        } else if rho == 2.0 {
            Self::Two
        } else if rho == 0.5 {
            Self::Half
        } else if rho == -1.0 {
            Self::NegOne
        } else if rho == -0.5 {
            Self::NegHalf
        } else {
            Self::General(rho)
        }
    }

    #[inline(always)]
    fn eval(self, km: f64) -> f64 {
        match self {
            Self::Zero => 1.0,
            Self::One => km,
            Self::Two => km * km,
            Self::Half => km.sqrt(),
            Self::NegOne => 1.0 / km,
            Self::NegHalf => 1.0 / km.sqrt(),
            Self::General(rho) => km.powf(rho),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SurvdiffData {
    pub start: Option<Vec<f64>>,
    pub time: Vec<f64>,
    pub status: Vec<i32>,
    pub group: Vec<i32>,
    pub strata: Option<Vec<i32>>,
}

impl SurvdiffData {
    pub fn try_new(
        start: Option<Vec<f64>>,
        time: Vec<f64>,
        status: Vec<i32>,
        group: Vec<i32>,
        strata: Option<Vec<i32>>,
    ) -> SurvivalResult<Self> {
        let data = Self {
            start,
            time,
            status,
            group,
            strata,
        };
        data.validate()?;
        Ok(data)
    }

    pub fn validate(&self) -> SurvivalResult<()> {
        validate_non_empty(&self.time, "time")?;
        let n = self.time.len();
        if n >= 16_384
            && rayon::current_num_threads() > 1
            && self.status.len() == n
            && self.group.len() == n
            && self.start.as_ref().is_none_or(|s| s.len() == n)
            && self.strata.as_ref().is_none_or(|s| s.len() == n)
            && validate_time_status_par(&self.time, &self.status, self.start.as_deref(), None, true)
        {
            return Ok(());
        }
        validate_finite(&self.time, "time")?;
        validate_length(self.time.len(), self.status.len(), "status")?;
        validate_binary_i32(&self.status, "status")?;
        validate_length(self.time.len(), self.group.len(), "group")?;
        if let Some(start) = &self.start {
            validate_length(self.time.len(), start.len(), "start")?;
            validate_finite(start, "start")?;
            validate_intervals(start, &self.time)?;
        }
        if let Some(strata) = &self.strata {
            validate_length(self.time.len(), strata.len(), "strata")?;
        }
        Ok(())
    }
}

#[doc = " A `survdiff` object.  `obs` and `exp` are `groups x strata` (one column"]
#[doc = " without strata), `var` is the `groups x groups` covariance of `obs - exp`."]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SurvDiffResult {
    #[doc = " Observations per group (`table(groups)`)."]
    #[pyo3(get)]
    pub n: Vec<usize>,
    #[pyo3(get)]
    pub obs: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub exp: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub var: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub chisq: f64,
    #[pyo3(get)]
    pub pvalue: f64,
    #[pyo3(get)]
    pub df: usize,
    #[doc = " Observations per stratum when strata were given."]
    #[pyo3(get)]
    pub strata: Option<Vec<usize>>,
    #[doc = " The group code of each row of `obs`, in ascending order."]
    #[pyo3(get)]
    pub group_codes: Vec<i32>,
}

impl SurvDiffResult {
    pub fn obs_totals(&self) -> Vec<f64> {
        self.obs.iter().map(|row| row.iter().sum()).collect()
    }

    pub fn exp_totals(&self) -> Vec<f64> {
        self.exp.iter().map(|row| row.iter().sum()).collect()
    }
}

fn left_continuous_km_packed(
    packed: &[(f64, u32)],
    entries_desc: &[(f64, u32)],
    has_start: bool,
) -> Vec<f64> {
    let n = packed.len();
    let mut kaplan = vec![1.0; n];
    let mut km = 1.0;
    let mut entered = 0usize;
    let mut i = 0usize;
    while i < n {
        let current = packed[i].0;
        let nrisk = if has_start {
            while entered < n && entries_desc[n - 1 - entered].0 < current {
                entered += 1;
            }
            entered - i
        } else {
            n - i
        };
        let mut end = i;
        let mut deaths = 0usize;
        while end < n && packed[end].0 == current {
            kaplan[end] = km;
            deaths += (packed[end].1 & 1) as usize;
            end += 1;
        }
        if deaths > 0 {
            let nrisk = nrisk as f64;
            let deaths = deaths as f64;
            km *= (nrisk - deaths) / nrisk;
        }
        i = end;
    }
    kaplan
}

struct StratumOutput {
    stratum: usize,
    local_groups: Vec<usize>,
    obs: Vec<f64>,
    exp: Vec<f64>,
    var: Vec<f64>,
}

fn compact_local_groups(
    ngroup: usize,
    iter: impl Iterator<Item = usize>,
) -> (Vec<usize>, Vec<u32>) {
    if ngroup == 2 {
        let (mut p0, mut p1) = (false, false);
        for g in iter {
            if g == 0 {
                p0 = true;
            } else {
                p1 = true;
            }
            if p0 && p1 {
                return (vec![0, 1], vec![0, 1]);
            }
        }
        return if p0 {
            (vec![0], vec![0, 0])
        } else {
            (vec![1], vec![0, 0])
        };
    }
    let mut present = vec![false; ngroup];
    for g in iter {
        present[g] = true;
    }
    let mut lg = Vec::new();
    let mut map = vec![0u32; ngroup];
    for (g, &is_present) in present.iter().enumerate() {
        if is_present {
            map[g] = lg.len() as u32;
            lg.push(g);
        }
    }
    (lg, map)
}

fn compute_stratum(
    mut rows: Vec<usize>,
    stratum: usize,
    events: usize,
    ngroup: usize,
    start: Option<&[f64]>,
    time: &[f64],
    status: &[i32],
    group: &[usize],
    rho_wt: RhoWeight,
    parallel_sort: bool,
    rows_sorted_by_time: bool,
) -> StratumOutput {
    if events < rows.len() - events {
        if rows_sorted_by_time {
            if let Some(first_pos) = rows.iter().position(|&i| status[i] == 1) {
                let first_event = time[rows[first_pos]];
                let start_pos = rows[..first_pos].partition_point(|&i| time[i] < first_event);
                if start_pos > 0 {
                    rows.drain(..start_pos);
                }
            }
        } else {
            let first_event = rows
                .iter()
                .filter(|&&i| status[i] == 1)
                .map(|&i| time[i])
                .fold(f64::INFINITY, f64::min);
            rows.retain(|&i| time[i] >= first_event);
        }
    }

    let n = rows.len();
    let (local_groups, global_to_local) = if n == time.len() {
        ((0..ngroup).collect(), (0..ngroup as u32).collect())
    } else {
        compact_local_groups(ngroup, rows.iter().map(|&r| group[r]))
    };

    let mut packed: Vec<(f64, u32)> = Vec::with_capacity(n);
    let mut sorted = rows_sorted_by_time;
    let mut prev_t = f64::NEG_INFINITY;
    for &r in &rows {
        let t = time[r];
        if !rows_sorted_by_time && t < prev_t {
            sorted = false;
        }
        prev_t = t;
        packed.push((t, (global_to_local[group[r]] << 1) | (status[r] as u32)));
    }
    if !sorted {
        if parallel_sort && n > 16_384 {
            packed.par_sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        } else {
            packed.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        }
    }

    let entries_desc: Vec<(f64, u32)> = match start {
        Some(start) => {
            let mut entries: Vec<(f64, u32)> = rows
                .iter()
                .map(|&r| (start[r], global_to_local[group[r]]))
                .collect();
            if parallel_sort && n > 16_384 {
                entries.par_sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            } else {
                entries.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            }
            entries
        }
        None => Vec::new(),
    };
    compute_stratum_from_packed(
        stratum,
        local_groups,
        packed,
        entries_desc,
        start.is_some(),
        rho_wt,
    )
}

fn compute_stratum_presorted(
    stratum: usize,
    ngroup: usize,
    mut packed: Vec<(f64, u32)>,
    mut entries_desc: Vec<(f64, u32)>,
    rho_wt: RhoWeight,
) -> StratumOutput {
    let (local_groups, map) =
        compact_local_groups(ngroup, packed.iter().map(|&(_, p)| (p >> 1) as usize));
    if local_groups.len() != ngroup {
        for (_, payload) in &mut packed {
            let g = (*payload >> 1) as usize;
            *payload = (map[g] << 1) | (*payload & 1);
        }
        for (_, g) in &mut entries_desc {
            *g = map[*g as usize];
        }
    }
    compute_stratum_from_packed(stratum, local_groups, packed, entries_desc, true, rho_wt)
}

#[inline(always)]
fn accumulate_event_step(
    risk: &[f64],
    deaths_f: f64,
    nrisk: f64,
    wt: f64,
    ordinary: bool,
    exp: &mut [f64],
    var: &mut [f64],
) {
    let lg = risk.len();
    for j_g in 0..lg {
        let nj = risk[j_g];
        if nj == 0.0 {
            continue;
        }
        let expected = if ordinary {
            wt * deaths_f * nj / nrisk
        } else {
            wt * (deaths_f * nj / nrisk)
        };
        exp[j_g] += expected;
        if deaths_f == nrisk {
            continue;
        }
        let row = &mut var[j_g * lg..(j_g + 1) * lg];
        if ordinary {
            let tmp = wt * wt * deaths_f * nj * (nrisk - deaths_f) / (nrisk * (nrisk - 1.0));
            row[j_g] += tmp;
            for (value, &nk) in row.iter_mut().zip(risk) {
                *value -= tmp * nk / nrisk;
            }
        } else if nj < nrisk {
            let corrected = wt * ((nrisk - deaths_f) / (nrisk - 1.0));
            row[j_g] += expected * (corrected * ((nrisk - nj) / nrisk));
            for (k_g, &nk) in risk.iter().enumerate() {
                if k_g != j_g && nk > 0.0 {
                    row[k_g] -= expected * (corrected * (nk / nrisk));
                }
            }
        }
    }
}

fn compute_stratum_from_packed(
    stratum: usize,
    local_groups: Vec<usize>,
    packed: Vec<(f64, u32)>,
    entries_desc: Vec<(f64, u32)>,
    has_start: bool,
    rho_wt: RhoWeight,
) -> StratumOutput {
    let n = packed.len();
    let lg = local_groups.len();
    let kaplan = (!matches!(rho_wt, RhoWeight::Zero))
        .then(|| left_continuous_km_packed(&packed, &entries_desc, has_start));

    let n_float = n as f64;
    let ordinary_lo = f64::MIN_POSITIVE.sqrt() * n_float;
    let ordinary_hi = (f64::MAX / n_float.powi(3)).sqrt();

    let (mut obs, mut exp, mut var) = (vec![0.0; lg], vec![0.0; lg], vec![0.0; lg * lg]);
    if lg == 2 {
        let (mut r0, mut r1, mut obs0, mut obs1, mut exp0, mut exp1, mut v00) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut left, mut i) = (0usize, n);
        while i > 0 {
            let current = packed[i - 1].0;
            let wt = match &kaplan {
                Some(kaplan) => rho_wt.eval(kaplan[i - 1]),
                None => 1.0,
            };
            let mut deaths = 0usize;
            let mut j = i;
            while j > 0 && packed[j - 1].0 == current {
                let payload = packed[j - 1].1;
                if (payload >> 1) == 0 {
                    r0 += 1.0;
                    if (payload & 1) != 0 {
                        deaths += 1;
                        obs0 += wt;
                    }
                } else {
                    r1 += 1.0;
                    if (payload & 1) != 0 {
                        deaths += 1;
                        obs1 += wt;
                    }
                }
                j -= 1;
            }
            i = j;
            if has_start {
                while left < n && entries_desc[left].0 >= current {
                    if entries_desc[left].1 == 0 {
                        r0 -= 1.0;
                    } else {
                        r1 -= 1.0;
                    }
                    left += 1;
                }
            }
            if deaths == 0 {
                continue;
            }
            let deaths_f = deaths as f64;
            let nrisk = (n - i - left) as f64;
            if wt >= ordinary_lo && wt <= ordinary_hi {
                let w_d_inv_n = wt * deaths_f / nrisk;
                exp0 += w_d_inv_n * r0;
                exp1 += w_d_inv_n * r1;
                if deaths_f < nrisk && r0 > 0.0 && r1 > 0.0 {
                    let tmp =
                        wt * wt * deaths_f * r0 * (nrisk - deaths_f) / (nrisk * (nrisk - 1.0));
                    v00 += tmp * (r1 / nrisk);
                }
            } else {
                let e0 = if r0 > 0.0 {
                    let e = wt * (deaths_f * r0 / nrisk);
                    exp0 += e;
                    e
                } else {
                    0.0
                };
                if r1 > 0.0 {
                    exp1 += wt * (deaths_f * r1 / nrisk);
                }
                if deaths_f < nrisk && r0 > 0.0 && r1 > 0.0 {
                    let corrected = wt * ((nrisk - deaths_f) / (nrisk - 1.0));
                    v00 += e0 * (corrected * (r1 / nrisk));
                }
            }
        }
        obs[0] = obs0;
        obs[1] = obs1;
        exp[0] = exp0;
        exp[1] = exp1;
        var[0] = v00;
        var[1] = -v00;
        var[2] = -v00;
        var[3] = v00;
        return StratumOutput {
            stratum,
            local_groups,
            obs,
            exp,
            var,
        };
    }

    let mut risk_stack = [0.0_f64; 8];
    let mut risk_heap = if lg > 8 { vec![0.0; lg] } else { Vec::new() };
    let risk: &mut [f64] = if lg > 8 {
        &mut risk_heap
    } else {
        &mut risk_stack[..lg]
    };

    let (mut left, mut i) = (0usize, n);
    while i > 0 {
        let current = packed[i - 1].0;
        let wt = match &kaplan {
            Some(kaplan) => rho_wt.eval(kaplan[i - 1]),
            None => 1.0,
        };
        let mut deaths = 0usize;
        let mut j = i;
        while j > 0 && packed[j - 1].0 == current {
            let payload = packed[j - 1].1;
            let k = (payload >> 1) as usize;
            risk[k] += 1.0;
            if (payload & 1) != 0 {
                deaths += 1;
                obs[k] += wt;
            }
            j -= 1;
        }
        i = j;
        if has_start {
            while left < n && entries_desc[left].0 >= current {
                risk[entries_desc[left].1 as usize] -= 1.0;
                left += 1;
            }
        }
        if deaths == 0 {
            continue;
        }
        let deaths_f = deaths as f64;
        let nrisk = (n - i - left) as f64;
        let ordinary = wt >= ordinary_lo && wt <= ordinary_hi;
        accumulate_event_step(risk, deaths_f, nrisk, wt, ordinary, &mut exp, &mut var);
    }

    StratumOutput {
        stratum,
        local_groups,
        obs,
        exp,
        var,
    }
}

fn survdiff_chisq(
    obs_totals: &[f64],
    exp_totals: &[f64],
    var: &Array2<f64>,
    keep: &[usize],
) -> SurvivalResult<f64> {
    if keep.len() < 2 {
        return Ok(0.0);
    }
    let df = keep.len() - 1;
    let contrast: Vec<f64> = keep[1..]
        .iter()
        .map(|&k| obs_totals[k] - exp_totals[k])
        .collect();
    let mut vv = Array2::zeros((df, df));
    for (r, &j) in keep[1..].iter().enumerate() {
        for (c, &k) in keep[1..].iter().enumerate() {
            vv[[r, c]] = var[[j, k]];
        }
    }
    let solution = LuDecomposition::decompose(&vv)?.solve(&contrast)?;
    let chisq = solution
        .iter()
        .zip(&contrast)
        .map(|(s, c)| s * c)
        .sum::<f64>();
    Ok(chisq)
}

type PresortedStratum = (usize, Vec<(f64, u32)>, Vec<(f64, u32)>);

/// Fused single-sort global `aeqSurv` + direct pre-sorted per-stratum `(packed, entries_desc)`
/// construction for counting-process log-rank tests (`start.is_some() && timefix`).
/// Packs `(stratum, group, status)` into the 4 padding bytes of `(u64, u32)` (still 16 bytes)
/// so counting and scattering perform zero random reads of `stratum`, `group`, or `status`.
fn aeq_and_order_counting_stratified(
    start: &[f64],
    stop: &[f64],
    status: &[i32],
    group: &[usize],
    stratum: &[usize],
    nstrat: usize,
    event_counts: &[usize],
    strata_counts: &[usize],
) -> SurvivalResult<Vec<PresortedStratum>> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CountingPair {
        key: u64,
        tag: u32,
        meta: u32,
    }

    let n = stop.len();
    let total = 2 * n;
    let use_par = total >= 16_384 && rayon::current_num_threads() > 1;

    let mut pairs: Vec<CountingPair> = Vec::with_capacity(total);
    let fill_range = |s0: usize, dst: &mut [MaybeUninit<CountingPair>]| {
        for k in 0..dst.len() / 2 {
            let i = s0 + k;
            let idx = (i as u32) << 1;
            let meta = (stratum[i] as u32) | ((group[i] as u32) << 8) | ((status[i] as u32) << 31);
            dst[2 * k].write(CountingPair {
                key: f64_to_sortable_u64(start[i]),
                tag: idx,
                meta,
            });
            dst[2 * k + 1].write(CountingPair {
                key: f64_to_sortable_u64(stop[i]),
                tag: idx | 1,
                meta,
            });
        }
    };
    if use_par {
        let chunk = (n / (rayon::current_num_threads() * 2)).max(4096);
        pairs.spare_capacity_mut()[..total]
            .par_chunks_mut(chunk * 2)
            .enumerate()
            .for_each(|(c, dst)| fill_range(c * chunk, dst));
    } else {
        fill_range(0, &mut pairs.spare_capacity_mut()[..total]);
    }
    // SAFETY: every slot in `0..total` was initialized above.
    unsafe { pairs.set_len(total) };

    if total >= 8192 && rayon::current_num_threads() > 1 {
        pairs.par_sort_unstable_by_key(|p| p.key);
    } else {
        pairs.sort_unstable_by_key(|p| p.key);
    }

    let n_chunks_scatter = if use_par {
        (rayon::current_num_threads() * 2).min(total / 4096).max(2)
    } else {
        1
    };
    let chunk_size_scatter = total.div_ceil(n_chunks_scatter);
    let mut fused_chunk_counts: Option<Vec<([usize; 64], [usize; 64])>> = None;

    let tol = DEFAULT_TOLERANCE;
    let mut snapped = false;
    if let Some((mut mean_abs, stats)) = resolve_aeq_mean_abs(&pairs, |p| p.key) {
        snapped = true;
        if use_par {
            let chunk_size = chunk_size_scatter;
            let actual_chunks = total.div_ceil(chunk_size);
            let v0 = sortable_u64_to_f64(pairs[0].key);

            let scan_chunks = |m_abs: f64| -> (Vec<(u32, Option<f64>, f64)>, bool) {
                let res: Vec<_> = (0..actual_chunks)
                    .into_par_iter()
                    .map(|c| {
                        let s = c * chunk_size;
                        let e = (s + chunk_size).min(total);
                        let prev_bound = if s == 0 {
                            v0
                        } else {
                            sortable_u64_to_f64(pairs[s - 1].key)
                        };
                        let (mut prev, mut new_cuts, mut near_bound) = (prev_bound, 0u32, false);
                        let mut last_cut = (s == 0).then_some(v0);
                        for p in &pairs[s.max(1)..e] {
                            let v = sortable_u64_to_f64(p.key);
                            if v != prev {
                                let dy = v - prev;
                                let ratio = dy / m_abs;
                                if (ratio - tol).abs() <= tol * 1e-10 {
                                    near_bound = true;
                                }
                                if !(dy <= tol || ratio <= tol) {
                                    new_cuts += 1;
                                    last_cut = Some(v);
                                }
                                prev = v;
                            }
                        }
                        (new_cuts, last_cut, prev_bound, near_bound)
                    })
                    .collect();
                let any_near = res.iter().any(|x| x.3);
                (
                    res.into_iter().map(|(a, b, c, _)| (a, b, c)).collect(),
                    any_near,
                )
            };

            let (mut chunk_meta, near_bound) = scan_chunks(mean_abs);
            if near_bound {
                mean_abs = exact_aeq_mean_abs(&pairs, &stats, |p| p.key);
                chunk_meta = scan_chunks(mean_abs).0;
            }

            let mut carry_val = Vec::with_capacity(actual_chunks);
            let mut carry_id = Vec::with_capacity(actual_chunks);
            let (mut cv, mut cid) = (v0, 0u32);
            for &(nc, lc, _) in &chunk_meta {
                carry_val.push(cv);
                carry_id.push(cid);
                cid += nc;
                if let Some(v) = lc {
                    cv = v;
                }
            }

            let (start_cuts, stop_cuts): (Vec<AtomicU32>, Vec<AtomicU32>) = rayon::join(
                || (0..n).into_par_iter().map(|_| AtomicU32::new(0)).collect(),
                || (0..n).into_par_iter().map(|_| AtomicU32::new(0)).collect(),
            );

            let fuse_counts = nstrat > 1 && nstrat <= 64;
            let counts_out: Vec<([usize; 64], [usize; 64])> = pairs
                .par_chunks_mut(chunk_size)
                .enumerate()
                .map(|(c, ch)| {
                    let (mut cur_id, mut prev) = (carry_id[c], chunk_meta[c].2);
                    let mut cur_bits = carry_val[c].to_bits();
                    let (mut stop_c, mut start_c) = ([0usize; 64], [0usize; 64]);
                    for (local_j, slot) in ch.iter_mut().enumerate() {
                        if c > 0 || local_j > 0 {
                            let v = sortable_u64_to_f64(slot.key);
                            if v != prev {
                                let dy = v - prev;
                                if !(dy <= tol || dy / mean_abs <= tol) {
                                    cur_bits = v.to_bits();
                                    cur_id += 1;
                                }
                                prev = v;
                            }
                        }
                        slot.key = cur_bits;
                        let row = (slot.tag >> 1) as usize;
                        let is_stop = (slot.tag & 1) != 0;
                        if is_stop {
                            stop_cuts[row].store(cur_id, Ordering::Relaxed);
                        } else {
                            start_cuts[row].store(cur_id, Ordering::Relaxed);
                        }
                        if fuse_counts {
                            let s = (slot.meta & 0xff) as usize;
                            if event_counts[s] > 0 {
                                if is_stop {
                                    stop_c[s] += 1;
                                } else {
                                    start_c[s] += 1;
                                }
                            }
                        }
                    }
                    (stop_c, start_c)
                })
                .collect();
            if fuse_counts {
                fused_chunk_counts = Some(counts_out);
            }
            if (0..n).into_par_iter().any(|i| {
                start_cuts[i].load(Ordering::Relaxed) == stop_cuts[i].load(Ordering::Relaxed)
            }) {
                return Err(SurvivalError::invalid_input(
                    "aeqSurv exception, an interval has effective length 0",
                ));
            }
        } else {
            let (mut start_cuts, mut stop_cuts) = (vec![0u32; n], vec![0u32; n]);
            let v0 = sortable_u64_to_f64(pairs[0].key);
            let (mut prev, mut cur_bits, mut cur_id) = (v0, v0.to_bits(), 0u32);
            for (j, slot) in pairs.iter_mut().enumerate() {
                if j > 0 {
                    let v = sortable_u64_to_f64(slot.key);
                    if v != prev {
                        let dy = v - prev;
                        if !(dy <= tol || dy / mean_abs <= tol) {
                            cur_bits = v.to_bits();
                            cur_id += 1;
                        }
                        prev = v;
                    }
                }
                slot.key = cur_bits;
                let row = (slot.tag >> 1) as usize;
                if (slot.tag & 1) == 0 {
                    start_cuts[row] = cur_id;
                } else {
                    stop_cuts[row] = cur_id;
                }
            }
            if start_cuts.iter().zip(&stop_cuts).any(|(a, b)| a == b) {
                return Err(SurvivalError::invalid_input(
                    "aeqSurv exception, an interval has effective length 0",
                ));
            }
        }
    }

    let decode_time = |k: u64| {
        if snapped {
            f64::from_bits(k)
        } else {
            sortable_u64_to_f64(k)
        }
    };

    if use_par && nstrat > 1 && nstrat <= 64 {
        let chunk_size = chunk_size_scatter;
        let chunk_counts: Vec<([usize; 64], [usize; 64])> =
            fused_chunk_counts.unwrap_or_else(|| {
                pairs
                    .par_chunks(chunk_size)
                    .map(|ch| {
                        let (mut stop_c, mut start_c) = ([0usize; 64], [0usize; 64]);
                        for p in ch {
                            let s = (p.meta & 0xff) as usize;
                            if event_counts[s] > 0 {
                                if (p.tag & 1) != 0 {
                                    stop_c[s] += 1;
                                } else {
                                    start_c[s] += 1;
                                }
                            }
                        }
                        (stop_c, start_c)
                    })
                    .collect()
            });

        let alloc_per_s = || -> Vec<Vec<(f64, u32)>> {
            (0..nstrat)
                .map(|s| {
                    if event_counts[s] > 0 {
                        Vec::with_capacity(strata_counts[s])
                    } else {
                        Vec::new()
                    }
                })
                .collect()
        };
        let (mut packed_by_s, mut entries_by_s) = (alloc_per_s(), alloc_per_s());
        {
            let mut p_rem: Vec<&mut [MaybeUninit<(f64, u32)>]> = packed_by_s
                .iter_mut()
                .enumerate()
                .map(|(s, v)| {
                    if event_counts[s] > 0 {
                        &mut v.spare_capacity_mut()[..strata_counts[s]]
                    } else {
                        &mut [][..]
                    }
                })
                .collect();
            let mut e_rem: Vec<&mut [MaybeUninit<(f64, u32)>]> = entries_by_s
                .iter_mut()
                .enumerate()
                .map(|(s, v)| {
                    if event_counts[s] > 0 {
                        &mut v.spare_capacity_mut()[..strata_counts[s]]
                    } else {
                        &mut [][..]
                    }
                })
                .collect();

            let mut tasks = Vec::with_capacity(chunk_counts.len());
            for (ch, (stop_c, start_c)) in pairs.chunks(chunk_size).zip(&chunk_counts) {
                let mut p_slices = Vec::with_capacity(nstrat);
                let mut e_slices = Vec::with_capacity(nstrat);
                for s in 0..nstrat {
                    let (ph, pt) = std::mem::take(&mut p_rem[s]).split_at_mut(stop_c[s]);
                    p_rem[s] = pt;
                    p_slices.push(ph);
                    let full_e = std::mem::take(&mut e_rem[s]);
                    let (eh, et) = full_e.split_at_mut(full_e.len() - start_c[s]);
                    e_rem[s] = eh;
                    e_slices.push(et);
                }
                tasks.push((ch, p_slices, e_slices));
            }

            tasks
                .into_par_iter()
                .for_each(|(ch, mut p_slices, mut e_slices)| {
                    let mut p_pos = [0usize; 64];
                    let mut e_pos = [0usize; 64];
                    for s in 0..nstrat {
                        e_pos[s] = e_slices[s].len();
                    }
                    for p in ch {
                        let s = (p.meta & 0xff) as usize;
                        if event_counts[s] == 0 {
                            continue;
                        }
                        let t = decode_time(p.key);
                        let g = (p.meta >> 8) & 0x7f_ffff;
                        if (p.tag & 1) != 0 {
                            p_slices[s][p_pos[s]].write((t, (g << 1) | (p.meta >> 31)));
                            p_pos[s] += 1;
                        } else {
                            e_pos[s] -= 1;
                            e_slices[s][e_pos[s]].write((t, g));
                        }
                    }
                });
        }
        return Ok(packed_by_s
            .into_iter()
            .zip(entries_by_s)
            .enumerate()
            .filter_map(|(s, (mut p, mut e))| {
                (event_counts[s] > 0).then(|| {
                    // SAFETY: all `strata_counts[s]` slots were initialized across the chunks above.
                    unsafe {
                        p.set_len(strata_counts[s]);
                        e.set_len(strata_counts[s]);
                    }
                    (s, p, e)
                })
            })
            .collect());
    }

    let mut packed_by_s: Vec<Vec<(f64, u32)>> = (0..nstrat)
        .map(|s| {
            if event_counts[s] > 0 {
                Vec::with_capacity(strata_counts[s])
            } else {
                Vec::new()
            }
        })
        .collect();
    let mut entries_by_s: Vec<Vec<(f64, u32)>> = (0..nstrat)
        .map(|s| {
            if event_counts[s] > 0 {
                vec![(0.0, 0); strata_counts[s]]
            } else {
                Vec::new()
            }
        })
        .collect();
    let mut e_pos: Vec<usize> = (0..nstrat)
        .map(|s| {
            if event_counts[s] > 0 {
                strata_counts[s]
            } else {
                0
            }
        })
        .collect();
    for p in &pairs {
        let s = (p.meta & 0xff) as usize;
        if event_counts[s] == 0 {
            continue;
        }
        let t = decode_time(p.key);
        let g = (p.meta >> 8) & 0x7f_ffff;
        if (p.tag & 1) != 0 {
            packed_by_s[s].push((t, (g << 1) | (p.meta >> 31)));
        } else {
            e_pos[s] -= 1;
            entries_by_s[s][e_pos[s]] = (t, g);
        }
    }
    Ok(packed_by_s
        .into_iter()
        .zip(entries_by_s)
        .enumerate()
        .filter_map(|(s, (p, e))| (event_counts[s] > 0).then_some((s, p, e)))
        .collect())
}

pub fn survdiff(data: &SurvdiffData, rho: f64, timefix: bool) -> SurvivalResult<SurvDiffResult> {
    data.validate()?;
    if !rho.is_finite() {
        return Err(SurvivalError::invalid_input("rho must be finite"));
    }
    let n = data.time.len();
    let (group_levels, group) = strata_index(Some(&data.group), n);
    let ngroup = group_levels.len();
    if ngroup < 2 {
        return Err(SurvivalError::invalid_input("There is only 1 group"));
    }
    let (strata_levels, stratum) = strata_index(data.strata.as_deref(), n);
    let nstrat = strata_levels.len();

    let mut counts = vec![0usize; ngroup];
    let mut event_counts = vec![0usize; nstrat];
    let mut strata_counts = vec![0usize; nstrat];
    if n >= 16_384 && ngroup <= 64 && nstrat <= 64 && rayon::current_num_threads() > 1 {
        let chunk = (n / (rayon::current_num_threads() * 2)).max(4096);
        let parts: Vec<([usize; 64], [usize; 64], [usize; 64])> = (0..n.div_ceil(chunk))
            .into_par_iter()
            .map(|c| {
                let (s0, e0) = (c * chunk, ((c + 1) * chunk).min(n));
                let (mut gc, mut ec, mut sc) = ([0usize; 64], [0usize; 64], [0usize; 64]);
                for i in s0..e0 {
                    let s = if nstrat == 1 { 0 } else { stratum[i] };
                    gc[group[i]] += 1;
                    ec[s] += data.status[i] as usize;
                    sc[s] += 1;
                }
                (gc, ec, sc)
            })
            .collect();
        for (gc, ec, sc) in parts {
            for g in 0..ngroup {
                counts[g] += gc[g];
            }
            for s in 0..nstrat {
                event_counts[s] += ec[s];
                strata_counts[s] += sc[s];
            }
        }
    } else {
        for i in 0..n {
            let s = if nstrat == 1 { 0 } else { stratum[i] };
            counts[group[i]] += 1;
            event_counts[s] += data.status[i] as usize;
            strata_counts[s] += 1;
        }
    }

    let rho_wt = RhoWeight::from_rho(rho);
    let outputs: Vec<StratumOutput> = if let Some(raw_start) = data.start.as_deref()
        && timefix
        && n <= (u32::MAX as usize) / 2
        && nstrat <= 256
        && ngroup < (1 << 23)
    {
        let presorted = aeq_and_order_counting_stratified(
            raw_start,
            &data.time,
            &data.status,
            &group,
            &stratum,
            nstrat,
            &event_counts,
            &strata_counts,
        )?;
        let run = |(s, packed, entries_desc)| {
            compute_stratum_presorted(s, ngroup, packed, entries_desc, rho_wt)
        };
        if presorted.len() > 1
            && n >= PARALLEL_LOGRANK_THRESHOLD
            && rayon::current_num_threads() > 1
        {
            presorted.into_par_iter().map(run).collect()
        } else {
            presorted.into_iter().map(run).collect()
        }
    } else {
        let fused_right = data.start.is_none() && (nstrat == 1 || (timefix && nstrat <= 256));
        let corrected_cow;
        let (start, time, pre_sorted_buckets) = if fused_right {
            let (t_cow, buckets) = aeq_and_order_right_stratified(
                &data.time,
                (nstrat > 1).then_some(stratum.as_slice()),
                nstrat,
                timefix,
            );
            corrected_cow = (None, t_cow);
            (None, corrected_cow.1.as_ref(), Some(buckets))
        } else if timefix {
            corrected_cow = aeq_counting_cow(data.start.as_deref(), &data.time)?;
            (corrected_cow.0.as_deref(), corrected_cow.1.as_ref(), None)
        } else {
            (data.start.as_deref(), data.time.as_slice(), None)
        };

        let rows_sorted_by_time = pre_sorted_buckets.is_some();
        let active_strata: Vec<(usize, usize, Vec<usize>)> = if let Some(buckets) =
            pre_sorted_buckets
        {
            buckets
                .into_iter()
                .enumerate()
                .filter_map(|(s, rows)| (event_counts[s] > 0).then_some((s, event_counts[s], rows)))
                .collect()
        } else if nstrat == 1 {
            if event_counts[0] > 0 {
                vec![(0, event_counts[0], (0..n).collect())]
            } else {
                Vec::new()
            }
        } else {
            let mut rows_by_stratum: Vec<Vec<usize>> = (0..nstrat)
                .map(|s| {
                    if event_counts[s] > 0 {
                        Vec::with_capacity(strata_counts[s])
                    } else {
                        Vec::new()
                    }
                })
                .collect();
            for (i, &s) in stratum.iter().enumerate() {
                if event_counts[s] > 0 {
                    rows_by_stratum[s].push(i);
                }
            }
            rows_by_stratum
                .into_iter()
                .enumerate()
                .filter_map(|(s, rows)| (event_counts[s] > 0).then_some((s, event_counts[s], rows)))
                .collect()
        };

        let use_parallel = active_strata.len() > 1
            && n >= PARALLEL_LOGRANK_THRESHOLD
            && rayon::current_num_threads() > 1;
        let single_parallel = !use_parallel && active_strata.len() == 1;
        let run = |(s, events, rows)| {
            compute_stratum(
                rows,
                s,
                events,
                ngroup,
                start,
                time,
                &data.status,
                &group,
                rho_wt,
                single_parallel,
                rows_sorted_by_time,
            )
        };
        if use_parallel {
            active_strata.into_par_iter().map(run).collect()
        } else {
            active_strata.into_iter().map(run).collect()
        }
    };

    let mut obs = vec![vec![0.0; nstrat]; ngroup];
    let mut exp = vec![vec![0.0; nstrat]; ngroup];
    let mut var = Array2::zeros((ngroup, ngroup));
    for out in outputs {
        let s = out.stratum;
        let lg = out.local_groups.len();
        for (li, &g) in out.local_groups.iter().enumerate() {
            obs[g][s] = out.obs[li];
            exp[g][s] = out.exp[li];
        }
        for (li, &gi) in out.local_groups.iter().enumerate() {
            let src_row = &out.var[li * lg..(li + 1) * lg];
            for (lj, &gj) in out.local_groups.iter().enumerate() {
                var[[gi, gj]] += src_row[lj];
            }
        }
    }
    let obs_totals: Vec<f64> = obs.iter().map(|row| row.iter().sum()).collect();
    let exp_totals: Vec<f64> = exp.iter().map(|row| row.iter().sum()).collect();
    let keep: Vec<usize> = (0..ngroup).filter(|&k| exp_totals[k] > 0.0).collect();
    let chisq = survdiff_chisq(&obs_totals, &exp_totals, &var, &keep)?;
    Ok(SurvDiffResult {
        n: counts,
        obs,
        exp,
        var: var.outer_iter().map(|row| row.to_vec()).collect(),
        chisq,
        // R evaluates the upper tail with df = -1 when every expected count is zero.
        pvalue: pchisq(chisq, keep.len() as f64 - 1.0, false, false),
        df: keep.len().saturating_sub(1),
        strata: data.strata.is_some().then_some(strata_counts),
        group_codes: group_levels,
    })
}

pub fn survdiff_one_sample(
    status: &[i32],
    expected: &[f64],
    rho: f64,
) -> SurvivalResult<SurvDiffResult> {
    validate_non_empty(status, "status")?;
    validate_binary_i32(status, "status")?;
    validate_length(status.len(), expected.len(), "expected")?;
    if !rho.is_finite() {
        return Err(SurvivalError::invalid_input("rho must be finite"));
    }
    if expected.iter().any(|p| !(0.0..=1.0).contains(p)) {
        return Err(SurvivalError::invalid_input(
            "The offset must be a survival probability",
        ));
    }
    let exp: f64 = expected.iter().map(|p| -p.ln()).sum();
    let obs: f64 = status.iter().map(|&s| f64::from(s)).sum();
    let (num, var) = if rho != 0.0 {
        let num = status
            .iter()
            .zip(expected)
            .map(|(&s, &p)| 1.0 / rho - (1.0 / rho + f64::from(s)) * p.powf(rho))
            .sum::<f64>();
        let var = expected
            .iter()
            .map(|p| 1.0 - p.powf(2.0 * rho))
            .sum::<f64>()
            / (2.0 * rho);
        (num, var)
    } else {
        (obs - exp, exp)
    };
    let chisq = num * num / var;
    Ok(SurvDiffResult {
        n: vec![status.len()],
        obs: vec![vec![obs]],
        exp: vec![vec![exp]],
        var: vec![vec![var]],
        chisq,
        pvalue: pchisq(chisq, 1.0, false, false),
        df: 1,
        strata: None,
        group_codes: vec![1],
    })
}

#[doc = " Python binding of [`survdiff`]."]
#[cfg(feature = "python")]
#[pyfunction(name = "survdiff")]
#[pyo3(signature = (time, status, group, start=None, strata=None, rho=0.0, timefix=true))]
pub(crate) fn survdiff_py(
    py: Python<'_>,
    time: FloatVec,
    status: IntVec,
    group: IntVec,
    start: Option<FloatVec>,
    strata: Option<IntVec>,
    rho: f64,
    timefix: bool,
) -> PyResult<SurvDiffResult> {
    let data = SurvdiffData::try_new(
        start.map(FloatVec::into_inner),
        time.into_inner(),
        status.into_inner(),
        group.into_inner(),
        strata.map(IntVec::into_inner),
    )?;
    Ok(py.detach(|| survdiff(&data, rho, timefix))?)
}

#[doc = " Python binding of [`survdiff_one_sample`]."]
#[cfg(feature = "python")]
#[pyfunction(name = "survdiff_one_sample")]
#[pyo3(signature = (status, expected, rho=0.0))]
pub(crate) fn survdiff_one_sample_py(
    py: Python<'_>,
    status: IntVec,
    expected: FloatVec,
    rho: f64,
) -> PyResult<SurvDiffResult> {
    Ok(py.detach(|| survdiff_one_sample(&status, &expected, rho))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn right(time: Vec<f64>, status: Vec<i32>, group: Vec<i32>) -> SurvdiffData {
        SurvdiffData::try_new(None, time, status, group, None).unwrap()
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn three_group_logrank_matches_r() {
        let result = survdiff(
            &right(
                vec![1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                vec![1, 1, 1, 0, 1, 0, 1, 1, 0],
                vec![1, 1, 2, 1, 3, 2, 3, 2, 3],
            ),
            0.0,
            true,
        )
        .unwrap();
        assert_eq!(result.n, vec![3, 3, 3]);
        assert_eq!(result.df, 2);
        assert_eq!(result.obs_totals(), vec![2.0, 2.0, 2.0]);
        assert_eq!(result.exp_totals(), vec![1.0, 2.25, 2.75]);
        assert!(close(result.var[0][0], 0.6825396825396826));
        assert!(close(result.var[0][1], -0.3273809523809524));
        assert!(close(result.chisq, 1.5105257668985863));
        assert!(result.pvalue > 0.0 && result.pvalue < 1.0);
        assert!(result.strata.is_none());
    }

    #[test]
    fn two_group_test_by_hand() {
        let result = survdiff(
            &right(
                vec![1.0, 1.0 + 5e-10, 2.0, 3.0],
                vec![1, 1, 0, 1],
                vec![1, 2, 1, 2],
            ),
            0.0,
            false,
        )
        .unwrap();
        assert_eq!(result.obs_totals(), vec![1.0, 2.0]);
        assert!(close(result.exp_totals()[0], 5.0 / 6.0));
        assert!(close(result.exp_totals()[1], 13.0 / 6.0));
        assert!(close(result.var[0][0], 17.0 / 36.0));
        assert!(close(result.chisq, 1.0 / 17.0));
        let fixed = survdiff(
            &right(
                vec![1.0, 1.0 + 5e-10, 2.0, 3.0],
                vec![1, 1, 0, 1],
                vec![1, 2, 1, 2],
            ),
            0.0,
            true,
        )
        .unwrap();
        assert_eq!(fixed.chisq, 0.0);
    }

    #[test]
    fn strata_accumulate_per_stratum_columns() {
        let stratified = survdiff(
            &SurvdiffData::try_new(
                None,
                vec![1.0, 2.0, 1.0, 2.0],
                vec![1, 0, 0, 1],
                vec![1, 2, 1, 2],
                Some(vec![7, 7, 9, 9]),
            )
            .unwrap(),
            0.0,
            true,
        )
        .unwrap();
        let first = survdiff(&right(vec![1.0, 2.0], vec![1, 0], vec![1, 2]), 0.0, true).unwrap();
        let second = survdiff(&right(vec![1.0, 2.0], vec![0, 1], vec![1, 2]), 0.0, true).unwrap();
        assert_eq!(stratified.strata, Some(vec![2, 2]));
        for g in 0..2 {
            assert_eq!(stratified.obs[g], vec![first.obs[g][0], second.obs[g][0]]);
            assert!(close(
                stratified.exp[g][0] + stratified.exp[g][1],
                first.exp[g][0] + second.exp[g][0]
            ));
            for k in 0..2 {
                assert!(close(
                    stratified.var[g][k],
                    first.var[g][k] + second.var[g][k]
                ));
            }
        }
    }

    #[test]
    fn rho_weights_by_the_left_continuous_kaplan_meier() {
        let data = right(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![1, 1, 1, 0, 1, 1],
            vec![1, 2, 1, 2, 1, 2],
        );
        let logrank = survdiff(&data, 0.0, true).unwrap();
        let wilcoxon = survdiff(&data, 1.0, true).unwrap();
        assert!(close(logrank.obs[0][0], 3.0));
        assert!(wilcoxon.obs[0][0] < logrank.obs[0][0]);
        assert!(wilcoxon.obs[0][0] > 1.0);
    }

    #[test]
    fn counting_process_intervals_shrink_the_risk_set() {
        let right_censored = survdiff(
            &right(vec![2.0, 4.0, 3.0, 5.0], vec![1, 0, 1, 1], vec![1, 2, 1, 2]),
            0.0,
            true,
        )
        .unwrap();
        let delayed = survdiff(
            &SurvdiffData::try_new(
                Some(vec![0.0, 0.0, 2.5, 0.0]),
                vec![2.0, 4.0, 3.0, 5.0],
                vec![1, 0, 1, 1],
                vec![1, 2, 1, 2],
                None,
            )
            .unwrap(),
            0.0,
            true,
        )
        .unwrap();
        assert!(delayed.exp_totals()[0] < right_censored.exp_totals()[0]);
        assert_eq!(delayed.obs_totals(), right_censored.obs_totals());
    }

    #[test]
    fn all_censored_gives_no_test() {
        let result = survdiff(
            &right(vec![1.0, 2.0, 3.0, 4.0], vec![0, 0, 0, 0], vec![1, 1, 2, 2]),
            0.0,
            true,
        )
        .unwrap();
        assert_eq!(result.chisq, 0.0);
        assert_eq!(result.df, 0);
        assert!(result.pvalue.is_nan());

        let one_expected = survdiff(
            &right(vec![1.0, 2.0, 3.0, 4.0], vec![0, 0, 1, 0], vec![1, 1, 2, 2]),
            0.0,
            true,
        )
        .unwrap();
        assert_eq!(one_expected.chisq, 0.0);
        assert_eq!(one_expected.df, 0);
        assert_eq!(one_expected.pvalue, 1.0);
    }

    #[test]
    fn weighted_covariance_with_different_groups_in_each_stratum_matches_r() {
        let data = SurvdiffData::try_new(
            None,
            [1.0, 2.0, 2.0, 3.0, 4.0].repeat(3),
            [1, 1, 0, 1, 1].repeat(3),
            vec![1, 2, 1, 2, 2, 2, 3, 2, 3, 3, 3, 4, 3, 4, 4],
            Some(vec![1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]),
        )
        .unwrap();
        let fit = survdiff(&data, 0.5, true).unwrap();
        let expected = [
            [0.39, -0.39, 0.0, 0.0],
            [-0.39, 0.78, -0.39, 0.0],
            [0.0, -0.39, 0.78, -0.39],
            [0.0, 0.0, -0.39, 0.39],
        ];
        for (row, expected) in fit.var.iter().zip(expected) {
            assert!(row.iter().zip(expected).all(|(&x, y)| close(x, y)));
        }
        assert!(close(fit.chisq, 1.0897834053848148));
        assert!(close(fit.pvalue, 0.779540965254935));
    }

    #[test]
    fn weighted_tests_ignore_a_stratum_without_events() {
        for counting in [false, true] {
            let event_data = SurvdiffData::try_new(
                counting.then(|| vec![0.0, 0.0, 1.0, 2.0]),
                vec![1.0, 2.0, 3.0, 4.0],
                vec![1, 1, 0, 1],
                vec![0, 1, 0, 1],
                None,
            )
            .unwrap();
            let mixed_data = SurvdiffData::try_new(
                counting.then(|| vec![0.0, 0.0, 1.0, 2.0, 0.0, 1.0]),
                vec![1.0, 2.0, 3.0, 4.0, 2.0, 5.0],
                vec![1, 1, 0, 1, 0, 0],
                vec![0, 1, 0, 1, 0, 1],
                Some(vec![7, 7, 7, 7, 9, 9]),
            )
            .unwrap();
            for rho in [-1.0, 0.25, 1.0] {
                let event = survdiff(&event_data, rho, false).unwrap();
                let mixed = survdiff(&mixed_data, rho, false).unwrap();
                for group in 0..2 {
                    assert_eq!(mixed.obs[group], vec![event.obs[group][0], 0.0]);
                    assert_eq!(mixed.exp[group], vec![event.exp[group][0], 0.0]);
                }
                assert_eq!(mixed.var, event.var);
                assert_eq!(mixed.chisq, event.chisq);
                assert_eq!(mixed.pvalue, event.pvalue);
            }
        }
    }

    #[test]
    fn early_censors_count_toward_samples_and_rounded_event_ties() {
        let data = SurvdiffData::try_new(
            None,
            vec![1.0, 2.0, 2.0 + 1e-12, 3.0, 4.0, 4.0, 5.0, 1.0, 4.0, 2.0],
            vec![0, 0, 1, 1, 0, 1, 0, 0, 0, 0],
            vec![25, 11, 17, 11, 17, 11, 17, 25, 17, 11],
            Some(vec![7, 7, 7, 7, 7, 7, 7, 9, 9, 9]),
        )
        .unwrap();
        // R survival 3.8-11, Surv(time, status) ~ group + strata(s), rho = .5.
        let fit = survdiff(&data, 0.5, true).unwrap();
        assert_eq!(fit.group_codes, vec![11, 17, 25]);
        assert_eq!(fit.n, vec![4, 4, 2]);
        assert_eq!(fit.strata, Some(vec![7, 3]));
        assert!(close(fit.exp[0][0], 1.219958602935));
        assert_eq!(fit.exp[2], vec![0.0, 0.0]);
        assert!(close(fit.chisq, 0.391403041373187));
    }

    #[test]
    fn censored_entry_after_survival_reaches_zero_has_no_weighted_score() {
        let data = SurvdiffData::try_new(
            Some(vec![0.0, 0.0, 3.0]),
            vec![1.0, 2.0, 4.0],
            vec![1, 1, 0],
            vec![0, 1, 1],
            None,
        )
        .unwrap();
        let fit = survdiff(&data, -1.0, false).unwrap();
        assert_eq!(fit.obs_totals(), vec![1.0, 2.0]);
        assert_eq!(fit.exp_totals(), vec![0.5, 2.5]);
        assert_eq!(fit.var, vec![vec![0.25, -0.25], vec![-0.25, 0.25]]);
        assert_eq!(fit.chisq, 1.0);
    }

    #[test]
    fn covariance_stays_finite_when_the_squared_weight_overflows() {
        let data = right(vec![1.0, 1.0, 2.0, 3.0], vec![1, 1, 1, 0], vec![0, 1, 0, 1]);
        let fit = survdiff(&data, -512.0, false).unwrap();
        // At the second event S(t-) = 1/2. Both groups have risk fraction 1/2.
        let half_weight = 2.0_f64.powi(511);
        let variance = half_weight * half_weight;
        assert_eq!(fit.exp_totals(), vec![half_weight, half_weight]);
        assert_eq!(
            fit.var,
            vec![vec![variance, -variance], vec![-variance, variance]]
        );
        assert_eq!(fit.chisq, 1.0);
    }

    #[test]
    fn one_sample_test_matches_r_formulas() {
        let status = [1, 0, 1, 1];
        let expected = [0.9, 0.8, 0.7, 0.95];
        let result = survdiff_one_sample(&status, &expected, 0.0).unwrap();
        let exp: f64 = expected.iter().map(|p| -p.ln()).sum();
        assert_eq!(result.n, vec![4]);
        assert_eq!(result.obs, vec![vec![3.0]]);
        assert!(close(result.exp[0][0], exp));
        assert!(close(result.chisq, (3.0 - exp).powi(2) / exp));
        let rho = survdiff_one_sample(&status, &expected, 0.5).unwrap();
        assert!(rho.chisq.is_finite());
        assert!(survdiff_one_sample(&status, &[1.5, 0.8, 0.7, 0.9], 0.0).is_err());
    }

    #[test]
    fn rejects_bad_inputs() {
        assert!(SurvdiffData::try_new(None, vec![1.0], vec![2], vec![1], None).is_err());
        assert!(SurvdiffData::try_new(None, vec![1.0, 2.0], vec![1, 0], vec![1], None).is_err());
        assert!(
            survdiff(&right(vec![1.0, 2.0], vec![1, 0], vec![1, 1]), 0.0, true)
                .unwrap_err()
                .to_string()
                .contains("only 1 group")
        );
        assert!(
            survdiff(
                &right(vec![1.0, 2.0], vec![1, 0], vec![1, 2]),
                f64::NAN,
                true
            )
            .is_err()
        );
    }

    #[test]
    fn counting_stratified_timefix_parallel_matches_serial_and_detects_collapse() {
        let n = 20_000;
        let mut seed = 0xdead_beef_cafe_babe_u64;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };
        let mut start = Vec::with_capacity(n);
        let mut stop = Vec::with_capacity(n);
        let mut status = Vec::with_capacity(n);
        let mut group = Vec::with_capacity(n);
        let mut strata = Vec::with_capacity(n);
        for i in 0..n {
            let base = (next_u64() % 500) as f64;
            let dur = 1.0 + (next_u64() % 50) as f64;
            // Inject near-ties within tolerance so parallel `aeq` snapping executes.
            let jitter = if i % 7 == 0 { 1e-11 } else { 0.0 };
            start.push(base);
            stop.push(base + dur + jitter);
            status.push(i32::from(next_u64() % 3 != 0));
            group.push((next_u64() % 3) as i32);
            strata.push((next_u64() % 16) as i32);
        }
        let data = SurvdiffData::try_new(
            Some(start.clone()),
            stop.clone(),
            status.clone(),
            group.clone(),
            Some(strata.clone()),
        )
        .unwrap();
        let single_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let (ref_start, ref_stop) = aeq_counting_cow(Some(&start), &stop).unwrap();
        let ref_data = SurvdiffData::try_new(
            Some(ref_start.unwrap().into_owned()),
            ref_stop.into_owned(),
            status.clone(),
            group.clone(),
            Some(strata.clone()),
        )
        .unwrap();

        for rho in [0.0, 0.5, 1.0] {
            let par = survdiff(&data, rho, true).unwrap();
            let ser = single_pool.install(|| survdiff(&data, rho, true)).unwrap();
            let reference = survdiff(&ref_data, rho, false).unwrap();
            assert_eq!(par.n, reference.n);
            assert_eq!(par.strata, reference.strata);
            assert!((par.chisq - ser.chisq).abs() <= 1e-11 * ser.chisq.abs().max(1.0));
            assert!((par.chisq - reference.chisq).abs() <= 1e-11 * reference.chisq.abs().max(1.0));
            for (r_par, r_ref) in par.obs.iter().zip(&reference.obs) {
                for (&a, &b) in r_par.iter().zip(r_ref) {
                    assert!((a - b).abs() <= 1e-11 * b.abs().max(1.0));
                }
            }
        }

        // Inject one near-zero-length interval that must collapse under aeqSurv.
        stop[12_345] = start[12_345] + 1e-12;
        let bad = SurvdiffData::try_new(Some(start), stop, status, group, Some(strata)).unwrap();
        let err = survdiff(&bad, 0.5, true).unwrap_err();
        assert!(err.to_string().contains("aeqSurv exception"));
    }

    #[test]
    fn two_group_infinite_weight_skips_absent_group_without_nan() {
        let out = compute_stratum_from_packed(
            0,
            vec![0, 1],
            vec![(1.0, 1), (2.0, (1 << 1) | 1), (3.0, 1 << 1)],
            Vec::new(),
            false,
            RhoWeight::General(-2000.0),
        );
        assert!((out.exp[0] - 1.0 / 3.0).abs() < 1e-12);
        assert!(out.exp[1].is_infinite() && out.exp[1].is_sign_positive());
        assert!((out.var[0] - 2.0 / 9.0).abs() < 1e-12);
        let swapped = compute_stratum_from_packed(
            0,
            vec![0, 1],
            vec![(1.0, (1 << 1) | 1), (2.0, 1), (3.0, 0)],
            Vec::new(),
            false,
            RhoWeight::General(-2000.0),
        );
        assert!((swapped.exp[1] - 1.0 / 3.0).abs() < 1e-12);
        assert!(swapped.exp[0].is_infinite() && swapped.exp[0].is_sign_positive());
        assert!((swapped.var[0] - 2.0 / 9.0).abs() < 1e-12);
    }
}

crate::internal::pickle::picklable!(SurvDiffResult);
