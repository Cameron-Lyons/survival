use crate::constants::PARALLEL_CELL_THRESHOLD;
use crate::data_prep::aeq_counting;
use crate::data_prep::aeq_surv::DEFAULT_TOLERANCE;
use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::step::step_at;
use crate::internal::validation::{validate_binary_i32, validate_finite, validate_length};
use crate::scoring::f64_total_key;
use crate::surv_analysis::{HazardType, SurvType, SurvfitKMData, SurvfitKMOptions, survfitkm};
use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct BrierInput<'a> {
    pub start: Option<&'a [f64]>,
    pub time: &'a [f64],
    pub status: &'a [i32],
    pub weights: Option<&'a [f64]>,
    pub times: &'a [f64],
    pub phat: Vec<Vec<f64>>,
    pub ties: bool,
    pub efron: bool,
    pub timefix: bool,
}

/// The outcome data and options of a [`BrierInput`], without its predictions.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BrierOutcomes<'a> {
    pub start: Option<&'a [f64]>,
    pub time: &'a [f64],
    pub status: &'a [i32],
    pub weights: Option<&'a [f64]>,
    pub times: &'a [f64],
    pub ties: bool,
    pub efron: bool,
    pub timefix: bool,
}

impl BrierInput<'_> {
    fn outcomes(&self) -> BrierOutcomes<'_> {
        BrierOutcomes {
            start: self.start,
            time: self.time,
            status: self.status,
            weights: self.weights,
            times: self.times,
            ties: self.ties,
            efron: self.efron,
            timefix: self.timefix,
        }
    }
}

#[doc = " Output of [`brier`]: R's `brier` object with `detail = TRUE`."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object, get_all)]
pub struct BrierResult {
    pub times: Vec<f64>,
    pub brier: Vec<f64>,
    pub rsquared: Vec<f64>,
    #[doc = " Null-model event probabilities at `times`."]
    pub p0: Vec<f64>,
    #[doc = " Model event probabilities, one row per time (the `phat` input)."]
    pub phat: Vec<Vec<f64>>,
    #[doc = " Effective sample size `1 / sum(w^2)` at each time."]
    pub eff_n: Vec<f64>,
}

fn survfit_curve(
    start: Option<&[f64]>,
    time: &[f64],
    status: &[i32],
    weights: &[f64],
    efron: bool,
) -> SurvivalResult<(Vec<f64>, Vec<f64>)> {
    let data = SurvfitKMData::try_new(
        start.map(<[f64]>::to_vec),
        time.to_vec(),
        status.to_vec(),
        Some(weights.to_vec()),
        None,
        None,
        None,
    )?;
    let (stype, ctype) = if efron {
        (SurvType::ExpCumhaz, HazardType::FlemingHarrington)
    } else {
        (SurvType::KaplanMeier, HazardType::NelsonAalen)
    };
    let options = SurvfitKMOptions {
        stype,
        ctype,
        se_fit: false,
        ..SurvfitKMOptions::default()
    };
    let fit = survfitkm(&data, &options)?;
    Ok((fit.time, fit.surv))
}

fn validate_outcomes(outcomes: &BrierOutcomes<'_>) -> SurvivalResult<()> {
    let n = outcomes.time.len();
    if n == 0 {
        return Err(SurvivalError::invalid_input("time must not be empty"));
    }
    validate_length(n, outcomes.status.len(), "status")?;
    validate_finite(outcomes.time, "time")?;
    if let Some(start) = outcomes.start {
        validate_length(n, start.len(), "start")?;
        validate_finite(start, "start")?;
    }
    validate_binary_i32(outcomes.status, "status")?;
    if let Some(weights) = outcomes.weights {
        validate_length(n, weights.len(), "weights")?;
        validate_finite(weights, "weights")?;
        if weights.iter().any(|&w| w < 0.0) {
            return Err(SurvivalError::invalid_input("weights must be non-negative"));
        }
    }
    validate_finite(outcomes.times, "times")?;
    Ok(())
}

fn validate(input: &BrierInput<'_>) -> SurvivalResult<()> {
    validate_outcomes(&input.outcomes())?;
    let n = input.time.len();
    validate_length(input.times.len(), input.phat.len(), "phat rows")?;
    for (row, values) in input.phat.iter().enumerate() {
        validate_length(n, values.len(), &format!("phat[{row}]"))?;
    }
    if n.saturating_mul(input.phat.len()) >= 65_536 && input.phat.len() >= 2 {
        input
            .phat
            .par_iter()
            .try_for_each(|values| validate_finite(values, "phat"))?;
    } else {
        for values in &input.phat {
            validate_finite(values, "phat")?;
        }
    }
    Ok(())
}

#[inline]
fn sum_indexed_weighted(
    orig: &[usize],
    weights: &[f64],
    parallel: bool,
    term: impl Fn(usize) -> f64 + Sync,
) -> f64 {
    let n = orig.len();
    if parallel && n >= 8192 {
        const CHUNK: usize = 4096;
        let chunks: Vec<f64> = (0..n.div_ceil(CHUNK))
            .into_par_iter()
            .map(|c| {
                let s = c * CHUNK;
                let e = (s + CHUNK).min(n);
                let mut acc = 0.0;
                for (&idx, &w) in orig[s..e].iter().zip(&weights[s..e]) {
                    acc += w * term(idx);
                }
                acc
            })
            .collect();
        chunks.into_iter().sum()
    } else {
        let mut acc = 0.0;
        for (&idx, &w) in orig.iter().zip(weights) {
            acc += w * term(idx);
        }
        acc
    }
}

/// Right-censored Kaplan-Meier curve on an already time-sorted `(time, status, weight)` sequence.
fn km_from_sorted_keys(
    keys: &[(u64, u32)],
    snapped_time: Option<&[f64]>,
    orig_time: &[f64],
    weights: Option<&[f64]>,
    total_weight: f64,
) -> (Vec<f64>, Vec<f64>, f64) {
    let n = keys.len();
    let mut times = Vec::new();
    let mut surv = Vec::new();
    let mut at_risk = total_weight;
    let mut s = 1.0;
    let mut mindiff = f64::INFINITY;
    let mut prev_t = f64::NAN;
    let mut i = 0;
    while i < n {
        let t = match snapped_time {
            Some(st) => st[i],
            None => orig_time[(keys[i].1 & 0x7fff_ffff) as usize],
        };
        if t > prev_t {
            let diff = t - prev_t;
            if diff < mindiff {
                mindiff = diff;
            }
        }
        prev_t = t;
        let mut d = 0.0;
        let mut group_w = 0.0;
        while i < n {
            let tk = match snapped_time {
                Some(st) => st[i],
                None => orig_time[(keys[i].1 & 0x7fff_ffff) as usize],
            };
            if tk != t {
                break;
            }
            let packed = keys[i].1;
            let orig = (packed & 0x7fff_ffff) as usize;
            let is_event = (packed >> 31) == 0;
            let w = weights.map_or(1.0, |ws| ws[orig]);
            group_w += w;
            if is_event {
                d += w;
            }
            i += 1;
        }
        if at_risk > 0.0 && d > 0.0 {
            s *= (at_risk - d) / at_risk;
        }
        times.push(t);
        surv.push(s);
        at_risk -= group_w;
    }
    (times, surv, mindiff)
}

/// Apply `aeq_surv` single-column tie-snapping directly to already-sorted `keys`.
/// Returns `Some(snapped_in_sorted_order)` if any adjacent distinct times snapped together
/// (re-sorting `keys` to keep events before censored on newly tied times), or `None` if unchanged.
fn aeq_snap_sorted_keys(keys: &mut [(u64, u32)], orig_time: &[f64]) -> Option<Vec<f64>> {
    let n = keys.len();
    if n < 2 {
        return None;
    }
    let mut total_abs = 0.0;
    let mut n_unique = 0usize;
    let mut prev = f64::NAN;
    let mut first_val = 0.0;
    let mut last_val = 0.0;
    for &(_, packed) in keys.iter() {
        let v = orig_time[(packed & 0x7fff_ffff) as usize];
        if n_unique == 0 || v != prev {
            if n_unique == 0 {
                first_val = v;
            }
            last_val = v;
            total_abs += v.abs();
            n_unique += 1;
            prev = v;
        }
    }
    if n_unique < 2 {
        return None;
    }
    let mean_abs = if total_abs.is_finite() {
        total_abs / n_unique as f64
    } else {
        let largest = first_val.abs().max(last_val.abs());
        let mut scaled = 0.0;
        let mut prev_u = f64::NAN;
        let mut seen = 0usize;
        for &(_, packed) in keys.iter() {
            let v = orig_time[(packed & 0x7fff_ffff) as usize];
            if seen == 0 || v != prev_u {
                scaled += v.abs() / largest;
                seen += 1;
                prev_u = v;
            }
        }
        (scaled / n_unique as f64) * largest
    };

    let tol = DEFAULT_TOLERANCE;
    let mut any_tied = false;
    let mut prev_u = first_val;
    for &(_, packed) in keys.iter() {
        let v = orig_time[(packed & 0x7fff_ffff) as usize];
        if v != prev_u {
            let dy = v - prev_u;
            if dy <= tol || dy / mean_abs <= tol {
                any_tied = true;
                break;
            }
            prev_u = v;
        }
    }
    if !any_tied {
        return None;
    }

    // `keys` is already sorted by `orig_time` ascending, and snapping monotonically maps
    // contiguous runs to `cur_cut`. So we only sort `entry.1` (events before censored,
    // then orig index) inside each merged run — O(n) total, ZERO second O(n log n) sort!
    let mut snapped = Vec::with_capacity(n);
    let mut run_start = 0usize;
    let mut cur_cut = first_val;
    let mut cur_key = f64_total_key(cur_cut);
    let mut prev_v = first_val;
    for i in 0..n {
        let v = orig_time[(keys[i].1 & 0x7fff_ffff) as usize];
        if v != prev_v {
            let dy = v - prev_v;
            if dy > tol && dy / mean_abs > tol {
                if i - run_start > 1 {
                    keys[run_start..i].sort_unstable_by_key(|k| k.1);
                }
                run_start = i;
                cur_cut = v;
                cur_key = f64_total_key(cur_cut);
            }
            prev_v = v;
        }
        keys[i].0 = cur_key;
        snapped.push(cur_cut);
    }
    if n - run_start > 1 {
        keys[run_start..n].sort_unstable_by_key(|k| k.1);
    }
    Some(snapped)
}

/// Everything a Brier score reads besides the predictions: the null model at the
/// requested times and the inverse-probability-of-censoring weights, stored in
/// `shifted`-sorted order for branchless contiguous slice scoring with O(1)
/// prefix/suffix sums and zero divisions in the hot loop.
struct BrierScoring {
    p0: Vec<f64>,
    censor_time: Vec<f64>,
    censor_surv: Vec<f64>,
    // Subjects sorted by `shifted` ascending:
    s_shifted: Vec<f64>,
    s_orig: Vec<usize>,
    s_status: Vec<f64>,
    s_case_w: Vec<f64>,
    s_ipcw_at_eq: Vec<f64>,
    // Compact event-only subjects (status == 1) sorted by `shifted` ascending:
    ev_shifted: Vec<f64>,
    ev_orig: Vec<usize>,
    ev_ipcw: Vec<f64>,
    // O(1) prefix sums over events (length ev_shifted.len() + 1):
    pref_ev_w: Vec<f64>,
    pref_ev_w2: Vec<f64>,
    // O(1) suffix sums over all sorted subjects (length n + 1):
    suff_cw: Vec<f64>,
    suff_cw2: Vec<f64>,
}

impl BrierScoring {
    fn new(outcomes: &BrierOutcomes<'_>) -> SurvivalResult<Self> {
        let n = outcomes.time.len();
        let total_weight: f64 = match outcomes.weights {
            Some(w) => w.iter().sum(),
            None => n as f64,
        };
        if total_weight <= 0.0 {
            return Err(SurvivalError::invalid_input(
                "weights must have a positive sum",
            ));
        }
        let inv_total_weight = 1.0 / total_weight;

        // Fast path: right-censored, standard KM null (non-Efron), n < 2^31.
        // Fuses optional `aeq_surv` tie-snapping, null KM, mindiff, shifted order,
        // and censoring KM into a SINGLE 16-byte parallel sort!
        let (p0, censor_time, censor_surv, s_shifted, s_orig, s_status, s_case_w, s_ipcw_at_eq) =
            if outcomes.start.is_none() && !outcomes.efron && n < (1 << 31) {
                let mut keys: Vec<(u64, u32)> = (0..n)
                    .map(|j| {
                        let cens_bit = ((1 - outcomes.status[j]) as u32) << 31;
                        (f64_total_key(outcomes.time[j]), cens_bit | (j as u32))
                    })
                    .collect();
                if n >= 8192 {
                    keys.par_sort_unstable();
                } else {
                    keys.sort_unstable();
                }

                let snapped = if outcomes.timefix {
                    aeq_snap_sorted_keys(&mut keys, outcomes.time)
                } else {
                    None
                };

                let (null_time, null_surv, mindiff) = km_from_sorted_keys(
                    &keys,
                    snapped.as_deref(),
                    outcomes.time,
                    outcomes.weights,
                    total_weight,
                );
                let p0: Vec<f64> = outcomes
                    .times
                    .iter()
                    .map(|&at| 1.0 - step_at(&null_time, &null_surv, at, 1.0))
                    .collect();

                let half = if outcomes.ties { mindiff / 2.0 } else { 0.0 };
                let mut s_shifted = Vec::with_capacity(n);
                let mut s_orig = Vec::with_capacity(n);
                let mut s_status = Vec::with_capacity(n);
                let mut s_case_w = Vec::with_capacity(n);
                for (k, &(_, packed)) in keys.iter().enumerate() {
                    let orig = (packed & 0x7fff_ffff) as usize;
                    let is_event = (packed >> 31) == 0;
                    let base_t = match &snapped {
                        Some(st) => st[k],
                        None => outcomes.time[orig],
                    };
                    let shifted_t = if !is_event && outcomes.ties {
                        base_t + half
                    } else {
                        base_t
                    };
                    let w = outcomes.weights.map_or(1.0, |ws| ws[orig]);
                    s_shifted.push(shifted_t);
                    s_orig.push(orig);
                    s_status.push(if is_event { 1.0 } else { 0.0 });
                    s_case_w.push(w * inv_total_weight);
                }

                // Events preceded censored on ties, so s_shifted is sorted unless overflow reordered a tie.
                if !s_shifted.windows(2).all(|w| w[0] <= w[1]) {
                    let mut perm: Vec<usize> = (0..n).collect();
                    perm.sort_by(|&a, &b| s_shifted[a].total_cmp(&s_shifted[b]));
                    s_shifted = perm.iter().map(|&k| s_shifted[k]).collect();
                    s_orig = perm.iter().map(|&k| s_orig[k]).collect();
                    s_status = perm.iter().map(|&k| s_status[k]).collect();
                    s_case_w = perm.iter().map(|&k| s_case_w[k]).collect();
                }

                // Single linear pass: censoring KM on s_shifted AND s_ipcw_at_eq directly.
                let mut censor_time = Vec::new();
                let mut censor_surv = Vec::new();
                let mut s_ipcw_at_eq = vec![0.0; n];
                let mut at_risk = total_weight;
                let mut cs = 1.0;
                let mut idx = 0;
                while idx < n {
                    let t = s_shifted[idx];
                    let start_idx = idx;
                    let mut cens_w = 0.0;
                    let mut group_w = 0.0;
                    while idx < n && s_shifted[idx] == t {
                        let w = outcomes.weights.map_or(1.0, |ws| ws[s_orig[idx]]);
                        group_w += w;
                        if s_status[idx] == 0.0 {
                            cens_w += w;
                        }
                        idx += 1;
                    }
                    if at_risk > 0.0 && cens_w > 0.0 {
                        cs *= (at_risk - cens_w) / at_risk;
                    }
                    censor_time.push(t);
                    censor_surv.push(cs);
                    let inv_cs = 1.0 / cs;
                    for k in start_idx..idx {
                        s_ipcw_at_eq[k] = if cs == 0.0 {
                            s_case_w[k] / cs
                        } else {
                            s_case_w[k] * inv_cs
                        };
                    }
                    at_risk -= group_w;
                }

                (
                    p0,
                    censor_time,
                    censor_surv,
                    s_shifted,
                    s_orig,
                    s_status,
                    s_case_w,
                    s_ipcw_at_eq,
                )
            } else {
                let (start, time) = if outcomes.timefix {
                    aeq_counting(outcomes.start, outcomes.time)?
                } else {
                    (outcomes.start.map(<[f64]>::to_vec), outcomes.time.to_vec())
                };
                let weights = outcomes
                    .weights
                    .map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
                let (null_time, null_surv) = survfit_curve(
                    start.as_deref(),
                    &time,
                    outcomes.status,
                    &weights,
                    outcomes.efron,
                )?;
                let p0: Vec<f64> = outcomes
                    .times
                    .iter()
                    .map(|&at| 1.0 - step_at(&null_time, &null_surv, at, 1.0))
                    .collect();

                let shifted: Vec<f64> = if outcomes.ties {
                    let mut unique = time.clone();
                    unique.sort_unstable_by(f64::total_cmp);
                    unique.dedup();
                    let mindiff = unique
                        .windows(2)
                        .map(|pair| pair[1] - pair[0])
                        .fold(f64::INFINITY, f64::min);
                    time.iter()
                        .zip(outcomes.status)
                        .map(|(&t, &s)| if s == 0 { t + mindiff / 2.0 } else { t })
                        .collect()
                } else {
                    time
                };
                let censor_status: Vec<i32> = outcomes.status.iter().map(|&s| 1 - s).collect();
                let (censor_time, censor_surv) =
                    survfit_curve(None, &shifted, &censor_status, &weights, false)?;

                let mut order: Vec<(u64, usize)> = shifted
                    .iter()
                    .enumerate()
                    .map(|(j, &t)| (f64_total_key(t), j))
                    .collect();
                if n >= 8192 {
                    order.par_sort_unstable();
                } else {
                    order.sort_unstable();
                }

                let mut s_shifted = Vec::with_capacity(n);
                let mut s_orig = Vec::with_capacity(n);
                let mut s_status = Vec::with_capacity(n);
                let mut s_case_w = Vec::with_capacity(n);
                let mut s_ipcw_at_eq = Vec::with_capacity(n);
                let mut ck = 0usize;
                for &(_, orig) in &order {
                    let t = shifted[orig];
                    while ck < censor_time.len() && censor_time[ck] <= t {
                        ck += 1;
                    }
                    let cs = if ck == 0 { 1.0 } else { censor_surv[ck - 1] };
                    let cw = weights[orig] * inv_total_weight;
                    s_shifted.push(t);
                    s_orig.push(orig);
                    s_status.push(f64::from(outcomes.status[orig]));
                    s_case_w.push(cw);
                    s_ipcw_at_eq.push(cw / cs);
                }

                (
                    p0,
                    censor_time,
                    censor_surv,
                    s_shifted,
                    s_orig,
                    s_status,
                    s_case_w,
                    s_ipcw_at_eq,
                )
            };

        let mut ev_shifted = Vec::new();
        let mut ev_orig = Vec::new();
        let mut ev_ipcw = Vec::new();
        let mut pref_ev_w = vec![0.0];
        let mut pref_ev_w2 = vec![0.0];
        let mut acc_ew = 0.0;
        let mut acc_ew2 = 0.0;

        for k in 0..n {
            if s_status[k] == 1.0 {
                let ipcw = s_ipcw_at_eq[k];
                ev_shifted.push(s_shifted[k]);
                ev_orig.push(s_orig[k]);
                ev_ipcw.push(ipcw);
                acc_ew += ipcw;
                acc_ew2 += ipcw * ipcw;
                pref_ev_w.push(acc_ew);
                pref_ev_w2.push(acc_ew2);
            }
        }

        let mut suff_cw = vec![0.0; n + 1];
        let mut suff_cw2 = vec![0.0; n + 1];
        let mut acc_cw = 0.0;
        let mut acc_cw2 = 0.0;
        for k in (0..n).rev() {
            let w = s_case_w[k];
            acc_cw += w;
            acc_cw2 += w * w;
            suff_cw[k] = acc_cw;
            suff_cw2[k] = acc_cw2;
        }

        Ok(Self {
            p0,
            censor_time,
            censor_surv,
            s_shifted,
            s_orig,
            s_status,
            s_case_w,
            s_ipcw_at_eq,
            ev_shifted,
            ev_orig,
            ev_ipcw,
            pref_ev_w,
            pref_ev_w2,
            suff_cw,
            suff_cw2,
        })
    }

    /// The null and model Brier scores and the effective sample size at the `i`th
    /// time `at`, for event probabilities `phat` there.
    fn score_at(&self, i: usize, at: f64, phat: &[f64], parallel_inner: bool) -> (f64, f64, f64) {
        let n = self.s_shifted.len();
        let p0 = self.p0[i];

        // Partition sorted subjects into (< at), (== at), and (> at).
        let lo = self.s_shifted.partition_point(|&t| t < at);
        let hi = lo + self.s_shifted[lo..].partition_point(|&t| t <= at);
        let ev_lo = self.ev_shifted.partition_point(|&t| t < at);

        // 1. Subjects with dtime < at: only events (status == 1) have nonzero weight.
        let one_minus_p0_sq = (1.0 - p0) * (1.0 - p0);
        let mut weight_sum = self.pref_ev_w[ev_lo];
        let mut weight_square_sum = self.pref_ev_w2[ev_lo];
        let mut null_sum = self.pref_ev_w[ev_lo] * one_minus_p0_sq;

        let mut model_sum = sum_indexed_weighted(
            &self.ev_orig[..ev_lo],
            &self.ev_ipcw[..ev_lo],
            parallel_inner,
            |orig| {
                let d = 1.0 - phat[orig];
                d * d
            },
        );

        // 2. Subjects with dtime == at (typically empty or very small).
        for k in lo..hi {
            let w = self.s_ipcw_at_eq[k];
            let st = self.s_status[k];
            let d0 = st - p0;
            let d1 = st - phat[self.s_orig[k]];
            weight_sum += w;
            weight_square_sum += w * w;
            null_sum += w * d0 * d0;
            model_sum += w * d1 * d1;
        }

        // 3. Subjects with dtime > at: scalar inv_censor_at_time multiply + O(1) suffix sums.
        if hi < n {
            let censor_at_time = step_at(&self.censor_time, &self.censor_surv, at, 1.0);
            let inv_c = 1.0 / censor_at_time;
            let sw = self.suff_cw[hi] * inv_c;
            weight_sum += sw;
            weight_square_sum += self.suff_cw2[hi] * (inv_c * inv_c);
            null_sum += sw * (p0 * p0);

            let after_weighted_sq = sum_indexed_weighted(
                &self.s_orig[hi..n],
                &self.s_case_w[hi..n],
                parallel_inner,
                |orig| {
                    let p = phat[orig];
                    p * p
                },
            );
            model_sum += after_weighted_sq * inv_c;
        }

        (
            null_sum / weight_sum,
            model_sum / weight_sum,
            1.0 / weight_square_sum,
        )
    }

    fn into_result(
        self,
        times: &[f64],
        rows: Vec<(f64, f64, f64)>,
        phat: Vec<Vec<f64>>,
    ) -> BrierResult {
        let mut brier = Vec::with_capacity(rows.len());
        let mut rsquared = Vec::with_capacity(rows.len());
        let mut eff_n = Vec::with_capacity(rows.len());
        for (null_brier, model_brier, effective) in rows {
            brier.push(model_brier);
            rsquared.push(1.0 - model_brier / null_brier);
            eff_n.push(effective);
        }
        BrierResult {
            times: times.to_vec(),
            brier,
            rsquared,
            p0: self.p0,
            phat,
            eff_n,
        }
    }
}

pub fn brier(input: BrierInput<'_>) -> SurvivalResult<BrierResult> {
    validate(&input)?;
    let scoring = BrierScoring::new(&input.outcomes())?;
    let n = input.time.len();
    let n_times = input.times.len();
    let par_inner = n_times <= 8 && n >= 16_384;
    let score = |i: usize| scoring.score_at(i, input.times[i], &input.phat[i], par_inner);
    let rows: Vec<(f64, f64, f64)> =
        if !par_inner && n.saturating_mul(n_times) >= PARALLEL_CELL_THRESHOLD {
            (0..n_times).into_par_iter().map(score).collect()
        } else {
            (0..n_times).map(score).collect()
        };
    Ok(scoring.into_result(input.times, rows, input.phat))
}

/// [`brier`] of predictions that are evaluated rather than stored: `fill(i, row)`
/// writes the `columns` event probabilities at `outcomes.times[i]`. Each row is
/// scored as it is filled, so memory stays one row per thread and the result's
/// `phat` is empty. Errors are those of [`brier`] on the stored rows, in its order.
#[cfg(any(test, feature = "python"))]
pub(crate) fn brier_of_rows<F>(
    outcomes: BrierOutcomes<'_>,
    columns: usize,
    fill: F,
) -> SurvivalResult<BrierResult>
where
    F: Fn(usize, &mut [f64]) + Sync,
{
    validate_outcomes(&outcomes)?;
    let n = outcomes.time.len();
    let n_times = outcomes.times.len();
    if n_times > 0 {
        validate_length(n, columns, "phat[0]")?;
    }
    let evaluate = |i: usize, row: &mut [f64]| -> SurvivalResult<()> {
        fill(i, row);
        validate_finite(row, "phat")?;
        Ok(())
    };
    let scoring = match BrierScoring::new(&outcomes) {
        Ok(scoring) => scoring,
        Err(error) => {
            // `brier` checks every prediction row before this setup can fail.
            let mut row = vec![0.0; n];
            for i in 0..n_times {
                evaluate(i, &mut row)?;
            }
            return Err(error);
        }
    };
    let par_inner = n_times <= 8 && n >= 16_384;
    let score = |row: &mut Vec<f64>, i: usize| -> SurvivalResult<(f64, f64, f64)> {
        evaluate(i, row)?;
        Ok(scoring.score_at(i, outcomes.times[i], row, par_inner))
    };
    let rows: Vec<SurvivalResult<(f64, f64, f64)>> =
        if !par_inner && n.saturating_mul(n_times) >= PARALLEL_CELL_THRESHOLD {
            (0..n_times)
                .into_par_iter()
                .map_init(|| vec![0.0; n], score)
                .collect()
        } else {
            let mut row = vec![0.0; n];
            (0..n_times).map(|i| score(&mut row, i)).collect()
        };
    // The first failing row in time order, as `brier`'s up-front check reports it.
    let rows = rows.into_iter().collect::<SurvivalResult<Vec<_>>>()?;
    Ok(scoring.into_result(outcomes.times, rows, Vec::new()))
}

#[cfg(feature = "python")]
#[doc = " `brier(time, status, times, phat, weights=None, ties=True, efron=False,"]
#[doc = " timefix=True, start=None)`: R's `brier(fit, times, ties, efron)` for a"]
#[doc = " Cox model, `phat[i][j]` being the model's predicted probability that"]
#[doc = " subject `j` has had the event by `times[i]`; `start` holds the entry"]
#[doc = " times of (start, stop] data."]
#[pyfunction(name = "brier")]
#[pyo3(signature = (time, status, times, phat, weights=None, ties=true, efron=false, timefix=true, start=None))]
pub(crate) fn brier_py(
    py: Python<'_>,
    time: crate::data_types::FloatVec,
    status: crate::data_types::IntVec,
    times: crate::data_types::FloatVec,
    phat: crate::data_types::FloatRows,
    weights: Option<crate::data_types::FloatVec>,
    ties: bool,
    efron: bool,
    timefix: bool,
    start: Option<crate::data_types::FloatVec>,
) -> PyResult<BrierResult> {
    Ok(py.detach(|| {
        brier(BrierInput {
            start: start.as_deref(),
            time: &time,
            status: &status,
            weights: weights.as_deref(),
            times: &times,
            phat: phat.into_inner(),
            ties,
            efron,
            timefix,
        })
    })?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_censoring_values_match_direct_ipcw() {
        for copies in [1, 256] {
            let time = [4.0, 1.0, 2.0, 2.0, 6.0, 5.0, 6.0, 3.0].repeat(copies);
            let status = [1, 1, 0, 1, 0, 0, 1, 1].repeat(copies);
            let weights = [0.5, 1.0, 0.0, 1.5, 0.5, 2.0, 1.0, 1.5].repeat(copies);
            let times = [-1.0, 2.0, 2.5, 7.0, 4.0, 2.0, 6.0];
            let phat: Vec<Vec<f64>> = times.iter().map(|_| vec![0.3; time.len()]).collect();
            for ties in [false, true] {
                let shifted: Vec<f64> = time
                    .iter()
                    .zip(&status)
                    .map(|(&t, &s)| if ties && s == 0 { t + 0.5 } else { t })
                    .collect();
                let mut unique = shifted.clone();
                unique.sort_by(f64::total_cmp);
                unique.dedup();
                let censoring: Vec<f64> = unique
                    .iter()
                    .scan(1.0, |survival, &t| {
                        let risk: f64 = (0..time.len())
                            .filter(|&j| shifted[j] >= t)
                            .map(|j| weights[j])
                            .sum();
                        let censored: f64 = (0..time.len())
                            .filter(|&j| shifted[j] == t && status[j] == 0)
                            .map(|j| weights[j])
                            .sum();
                        *survival *= 1.0 - censored / risk;
                        Some(*survival)
                    })
                    .collect();
                let total: f64 = weights.iter().sum();
                for efron in [false, true] {
                    let result = brier(BrierInput {
                        start: None,
                        time: &time,
                        status: &status,
                        weights: Some(&weights),
                        times: &times,
                        phat: phat.clone(),
                        ties,
                        efron,
                        timefix: false,
                    })
                    .unwrap();
                    for (i, &at) in times.iter().enumerate() {
                        let mut weight_sum = 0.0;
                        let mut weight_square_sum = 0.0;
                        let mut null_sum = 0.0;
                        let mut model_sum = 0.0;
                        for j in 0..time.len() {
                            let weight = if shifted[j] < at && status[j] == 0 {
                                0.0
                            } else {
                                weights[j]
                                    / total
                                    / step_at(&unique, &censoring, shifted[j].min(at), 1.0)
                            };
                            let outcome = if shifted[j] > at {
                                0.0
                            } else {
                                f64::from(status[j])
                            };
                            weight_sum += weight;
                            weight_square_sum += weight * weight;
                            null_sum += weight * (outcome - result.p0[i]).powi(2);
                            model_sum += weight * (outcome - phat[i][j]).powi(2);
                        }
                        let expected = [
                            model_sum / weight_sum,
                            1.0 - model_sum / null_sum,
                            1.0 / weight_square_sum,
                        ];
                        let actual = [result.brier[i], result.rsquared[i], result.eff_n[i]];
                        for (actual, expected) in actual.into_iter().zip(expected) {
                            assert!(
                                (actual.is_nan() && expected.is_nan())
                                    || actual == expected
                                    || (actual - expected).abs() <= 1e-11 * expected.abs().max(1.0),
                                "{actual} != {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn matches_a_hand_calculation() {
        let result = brier(BrierInput {
            start: None,
            time: &[1.0, 3.0],
            status: &[1, 1],
            weights: None,
            times: &[2.0],
            phat: vec![vec![0.2, 0.6]],
            ties: true,
            efron: false,
            timefix: true,
        })
        .unwrap();
        assert!((result.p0[0] - 0.5).abs() < 1e-12);
        let expected_null = (0.25 + 0.25) / 2.0;
        let expected_model = ((1.0f64 - 0.2).powi(2) + 0.6f64.powi(2)) / 2.0;
        assert!((result.brier[0] - expected_model).abs() < 1e-12);
        assert!((result.rsquared[0] - (1.0 - expected_model / expected_null)).abs() < 1e-12);
        assert!((result.eff_n[0] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn censoring_weights_follow_the_ipcw_rule() {
        let result = brier(BrierInput {
            start: None,
            time: &[1.0, 2.0, 4.0],
            status: &[1, 0, 1],
            weights: None,
            times: &[3.0],
            phat: vec![vec![0.3; 3]],
            ties: true,
            efron: false,
            timefix: true,
        })
        .unwrap();
        let w1 = 1.0 / 3.0;
        let w3 = 2.0 / 3.0;
        assert!((result.eff_n[0] - 1.0 / (w1 * w1 + w3 * w3)).abs() < 1e-12);
        assert!(result.brier[0].is_finite());
    }

    #[test]
    fn efron_null_model_uses_the_corrected_hazard() {
        let km = brier(BrierInput {
            start: None,
            time: &[1.0, 1.0, 2.0],
            status: &[1, 1, 0],
            weights: None,
            times: &[1.5],
            phat: vec![vec![0.5; 3]],
            ties: true,
            efron: false,
            timefix: true,
        })
        .unwrap();
        let efron = brier(BrierInput {
            start: None,
            time: &[1.0, 1.0, 2.0],
            status: &[1, 1, 0],
            weights: None,
            times: &[1.5],
            phat: vec![vec![0.5; 3]],
            ties: true,
            efron: true,
            timefix: true,
        })
        .unwrap();
        assert!((km.p0[0] - (1.0 - 1.0 / 3.0)).abs() < 1e-12);
        let hazard: f64 = 1.0 / 3.0 + 1.0 / 2.0;
        assert!((efron.p0[0] - (1.0 - (-hazard).exp())).abs() < 1e-12);
    }

    /// `brier` of the stored rows and `brier_of_rows` filling the same rows.
    fn both_paths(
        input: BrierInput<'_>,
        columns: usize,
    ) -> (SurvivalResult<BrierResult>, SurvivalResult<BrierResult>) {
        let outcomes = input.outcomes();
        let rows = input.phat.clone();
        let evaluated = brier_of_rows(outcomes, columns, |i, row| {
            row.copy_from_slice(&rows[i]);
        });
        (brier(input), evaluated)
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    #[test]
    fn evaluated_rows_score_as_the_stored_matrix_bitwise() {
        let mut rng = crate::internal::rng::Rng::with_seed(77);
        for n in [5, 400] {
            let time: Vec<f64> = (0..n).map(|_| (rng.f64() * 40.0).round() / 4.0).collect();
            let status: Vec<i32> = (0..n).map(|_| i32::from(rng.f64() < 0.6)).collect();
            let start: Vec<f64> = time.iter().map(|t| t - 1.0 - rng.f64()).collect();
            let weights: Vec<f64> = (0..n)
                .map(|i| if i % 7 == 3 { 0.0 } else { rng.f64() * 2.0 })
                .collect();
            let times: Vec<f64> = [-1.0, 0.0, 2.5, 2.5, 1e9]
                .into_iter()
                .chain((0..60).map(|_| rng.f64() * 10.0))
                .collect();
            let phat: Vec<Vec<f64>> = times
                .iter()
                .map(|_| (0..n).map(|_| rng.f64()).collect())
                .collect();
            for (ties, efron, timefix) in [
                (true, false, true),
                (false, true, false),
                (true, true, false),
            ] {
                for start in [None, Some(start.as_slice())] {
                    for weights in [None, Some(weights.as_slice())] {
                        let (stored, evaluated) = both_paths(
                            BrierInput {
                                start,
                                time: &time,
                                status: &status,
                                weights,
                                times: &times,
                                phat: phat.clone(),
                                ties,
                                efron,
                                timefix,
                            },
                            n,
                        );
                        let (stored, evaluated) = (stored.unwrap(), evaluated.unwrap());
                        assert_eq!(bits(&evaluated.brier), bits(&stored.brier));
                        assert_eq!(bits(&evaluated.rsquared), bits(&stored.rsquared));
                        assert_eq!(bits(&evaluated.eff_n), bits(&stored.eff_n));
                        assert_eq!(bits(&evaluated.p0), bits(&stored.p0));
                        assert_eq!(evaluated.times, stored.times);
                        assert!(evaluated.phat.is_empty());
                    }
                }
            }
        }
    }

    #[test]
    fn evaluated_rows_report_the_stored_matrix_errors() {
        const TIME: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
        const TIMES: [f64; 4] = [0.5, 1.5, 2.5, 3.5];
        fn input<'a>(
            weights: Option<&'a [f64]>,
            phat: &[Vec<f64>],
            times: &'a [f64],
        ) -> BrierInput<'a> {
            BrierInput {
                start: None,
                time: &TIME,
                status: &[1, 0, 1, 1],
                weights,
                times,
                phat: phat.to_vec(),
                ties: true,
                efron: false,
                timefix: true,
            }
        }
        let mut phat = vec![vec![0.25; 4]; 4];
        phat[1][3] = f64::NAN;
        phat[3][0] = f64::INFINITY;
        let zero = [0.0; 4];
        let finite = vec![vec![0.25; 4]; 4];
        let cases = [
            // The first non-finite row in time order, also before a zero weight sum.
            input(None, &phat, &TIMES),
            input(Some(&zero), &phat, &TIMES),
            input(Some(&zero), &finite, &TIMES),
            input(None, &[], &TIMES[..0]),
        ];
        for input in cases {
            match both_paths(input, 4) {
                (Err(stored), Err(evaluated)) => {
                    assert_eq!(evaluated.to_string(), stored.to_string());
                }
                (Ok(stored), Ok(evaluated)) => assert_eq!(evaluated.brier, stored.brier),
                (stored, evaluated) => panic!("{stored:?} != {evaluated:?}"),
            }
        }
        let wide = brier_of_rows(input(None, &finite, &TIMES).outcomes(), 5, |_, _| {})
            .unwrap_err()
            .to_string();
        let mut long_rows = finite.clone();
        long_rows[0].push(0.25);
        let stored = brier(input(None, &long_rows, &TIMES)).unwrap_err();
        assert_eq!(wide, stored.to_string());
    }

    #[test]
    fn shapes_are_validated() {
        let bad = brier(BrierInput {
            start: None,
            time: &[1.0, 2.0],
            status: &[1, 0],
            weights: None,
            times: &[1.0, 2.0],
            phat: vec![vec![0.1, 0.2], vec![0.3]],
            ties: true,
            efron: false,
            timefix: true,
        });
        assert!(bad.is_err());
    }
}
