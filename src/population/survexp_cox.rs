use super::survexp::SurvExpResult;
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatVec, IntVec};
use crate::internal::validation::{validate_finite, validate_length, validate_non_negative};
use crate::regression::CoxSurvfitCurve;
#[cfg(feature = "python")]
use pyo3::prelude::*;
use rayon::prelude::*;

pub struct CoxExpectedBaseline {
    pub time: Vec<f64>,
    pub cumhaz: Vec<f64>,
}

pub fn survexp_cox_prepared(
    baselines: &[CoxExpectedBaseline],
    risk: &[f64],
    strata: &[usize],
    group: &[usize],
    weights: &[f64],
    y: Option<&[f64]>,
    times: Option<&[f64]>,
    method: &str,
) -> SurvivalResult<SurvExpResult> {
    survexp_cox_evaluated(
        baselines, risk, strata, group, weights, y, times, method, None,
    )
}

/// Optional per-subject evaluator returns cumulative hazard now, before this
/// event, and the log hazard increment. This keeps fitted extreme-risk models
/// on the same cohort grid and validation path as ordinary prepared baselines.
type CoxEventEvaluator<'a> = dyn Fn(usize, usize, usize) -> (f64, f64, f64) + 'a;

pub(crate) fn survexp_cox_evaluated(
    baselines: &[CoxExpectedBaseline],
    risk: &[f64],
    strata: &[usize],
    group: &[usize],
    weights: &[f64],
    y: Option<&[f64]>,
    times: Option<&[f64]>,
    method: &str,
    evaluator: Option<&CoxEventEvaluator<'_>>,
) -> SurvivalResult<SurvExpResult> {
    let n = risk.len();
    if n == 0 {
        return Err(SurvivalError::invalid_input("Data set has 0 rows"));
    }
    validate_finite(risk, "risk")?;
    validate_non_negative(risk, "risk")?;
    validate_length(n, strata.len(), "strata")?;
    validate_length(n, group.len(), "group")?;
    validate_length(n, weights.len(), "weights")?;
    validate_finite(weights, "weights")?;
    validate_non_negative(weights, "weights")?;
    if !matches!(method, "ederer" | "hakulinen" | "conditional") {
        return Err(SurvivalError::invalid_input(
            "invalid cohort survival method",
        ));
    }
    if method != "ederer" && y.is_none() {
        return Err(SurvivalError::invalid_input(
            "a response is required for this method",
        ));
    }
    if let Some(y) = y {
        validate_length(n, y.len(), "y")?;
        validate_finite(y, "y")?;
        validate_non_negative(y, "y")?;
    }
    if let Some(times) = times {
        validate_finite(times, "times")?;
        validate_non_negative(times, "times")?;
        if times.is_empty() || times.windows(2).any(|w| w[1] < w[0]) {
            return Err(SurvivalError::invalid_input(
                "times must be nonempty and increasing",
            ));
        }
    }
    let groups = group
        .iter()
        .max()
        .unwrap()
        .checked_add(1)
        .filter(|&v| v <= n)
        .ok_or_else(|| SurvivalError::invalid_input("group codes must be contiguous"))?;
    let mut totals = vec![0.0; groups];
    let mut counts = vec![0.0; groups];
    let mut used = vec![false; baselines.len()];
    for i in 0..n {
        let present = used
            .get_mut(strata[i])
            .ok_or_else(|| SurvivalError::invalid_input("stratum has no baseline"))?;
        *present = true;
        totals[group[i]] += weights[i];
        counts[group[i]] += 1.0;
    }
    if totals.iter().any(|v| *v <= 0.0 || !v.is_finite()) {
        return Err(SurvivalError::invalid_input(
            "every group must have positive finite total weight",
        ));
    }
    let mut used_strata = Vec::new();
    for (s, (baseline, &is_used)) in baselines.iter().zip(&used).enumerate() {
        validate_length(
            baseline.time.len(),
            baseline.cumhaz.len(),
            "baseline cumulative hazard",
        )?;
        validate_finite(&baseline.time, "baseline time")?;
        validate_finite(&baseline.cumhaz, "baseline cumulative hazard")?;
        validate_non_negative(&baseline.cumhaz, "baseline cumulative hazard")?;
        if baseline.time.windows(2).any(|w| w[1] <= w[0])
            || baseline.cumhaz.windows(2).any(|w| w[1] < w[0])
        {
            return Err(SurvivalError::invalid_input(
                "baseline times must increase and cumulative hazards must not decrease",
            ));
        }
        if is_used {
            used_strata.push(s);
        }
    }

    let method_label: String = if y.is_none() {
        "Ederer"
    } else if method == "conditional" {
        "conditional"
    } else {
        "cohort"
    }
    .into();

    // Fast path 1: Ederer without custom evaluator.
    // Survival at requested time t depends ONLY on cumulative baseline hazard at t,
    // so skip all intermediate baseline grid points, avoid powf, and parallelize over subjects.
    if method == "ederer" && evaluator.is_none() {
        let owned_grid;
        let requested: &[f64] = match times {
            Some(req) => req,
            None => {
                let mut g = Vec::new();
                for &s in &used_strata {
                    g.extend_from_slice(&baselines[s].time);
                }
                g.sort_unstable_by(f64::total_cmp);
                g.dedup();
                owned_grid = g;
                &owned_grid
            }
        };
        let n_used = used_strata.len();
        let mut dense_of = vec![0usize; baselines.len()];
        for (dense, &s) in used_strata.iter().enumerate() {
            dense_of[s] = dense;
        }
        let identity_strata =
            n_used == baselines.len() && used_strata.iter().enumerate().all(|(i, &s)| i == s);
        let mut positions = vec![0usize; n_used];
        let mut current_h = vec![0.0; n_used];
        let mut req_to_snap: Vec<Option<usize>> = Vec::with_capacity(requested.len());
        let mut snapshots: Vec<f64> = Vec::new();
        let mut cur_snap: Option<usize> = None;

        for &req_time in requested {
            let mut changed = false;
            for (ds, &s) in used_strata.iter().enumerate() {
                let b = &baselines[s];
                let pos = positions[ds];
                if pos < b.time.len() && b.time[pos] <= req_time {
                    let rem = b.time.len() - pos;
                    let step = if rem <= 16 {
                        let mut p = pos;
                        while p < b.time.len() && b.time[p] <= req_time {
                            p += 1;
                        }
                        p - pos
                    } else {
                        b.time[pos..].partition_point(|&bt| bt <= req_time)
                    };
                    let new_pos = pos + step;
                    positions[ds] = new_pos;
                    let new_h = b.cumhaz[new_pos - 1];
                    if new_h != current_h[ds] {
                        current_h[ds] = new_h;
                        changed = true;
                    }
                }
            }
            if changed {
                let snap_idx = snapshots.len() / n_used;
                snapshots.extend_from_slice(&current_h);
                cur_snap = Some(snap_idx);
            }
            req_to_snap.push(cur_snap);
        }

        let n_snaps = snapshots.len() / n_used.max(1);
        let mut snap_surv = vec![vec![0.0; groups]; n_snaps];
        if n_snaps > 0 {
            let owned_strata;
            let dense_strata: &[usize] = if n_used <= 1 || identity_strata {
                strata
            } else {
                owned_strata = strata.iter().map(|&s| dense_of[s]).collect::<Vec<_>>();
                &owned_strata
            };
            let block_size = (2048 / groups.max(1)).clamp(1, 16);
            let mut block_h = vec![0.0; n_used * block_size];
            let chunk_size = 4096usize;
            for b0 in (0..n_snaps).step_by(block_size) {
                let b1 = (b0 + block_size).min(n_snaps);
                let blen = b1 - b0;
                // Layout block_h[ds * blen + k] = -h[b0 + k, ds] so inner loop is contiguous.
                for ds in 0..n_used {
                    for k in 0..blen {
                        block_h[ds * blen + k] = -snapshots[(b0 + k) * n_used + ds];
                    }
                }
                let bh = &block_h[..n_used * blen];
                let acc_len = groups * blen;

                let eval_range = |lo: usize, hi: usize, acc: &mut [f64]| {
                    for i in lo..hi {
                        let w = weights[i];
                        let r = risk[i];
                        let hs = if n_used == 1 {
                            bh
                        } else {
                            let ds = dense_strata[i];
                            &bh[ds * blen..(ds + 1) * blen]
                        };
                        let out = if groups == 1 {
                            &mut *acc
                        } else {
                            let g = group[i];
                            &mut acc[g * blen..(g + 1) * blen]
                        };
                        for k in 0..blen {
                            out[k] += w * (hs[k] * r).exp();
                        }
                    }
                };

                let acc = if n >= 4096 && n.saturating_mul(blen) >= 8192 {
                    let n_chunks = n.div_ceil(chunk_size);
                    (0..n_chunks)
                        .into_par_iter()
                        .fold(
                            || vec![0.0; acc_len],
                            |mut local, c| {
                                let lo = c * chunk_size;
                                let hi = (lo + chunk_size).min(n);
                                eval_range(lo, hi, &mut local);
                                local
                            },
                        )
                        .reduce(
                            || vec![0.0; acc_len],
                            |mut a, b| {
                                for (x, y) in a.iter_mut().zip(b) {
                                    *x += y;
                                }
                                a
                            },
                        )
                } else {
                    let mut local = vec![0.0; acc_len];
                    eval_range(0, n, &mut local);
                    local
                };

                for k in 0..blen {
                    for g in 0..groups {
                        snap_surv[b0 + k][g] = acc[g * blen + k] / totals[g];
                    }
                }
            }
        }

        let ones = vec![1.0; groups];
        let mut surv = Vec::with_capacity(requested.len());
        let mut n_risk = Vec::with_capacity(requested.len());
        for snap in req_to_snap {
            surv.push(match snap {
                None => ones.clone(),
                Some(idx) => snap_surv[idx].clone(),
            });
            n_risk.push(counts.clone());
        }
        return Ok(SurvExpResult {
            time: requested.to_vec(),
            surv,
            n_risk,
            method: method_label,
        });
    }

    let mut grid = Vec::new();
    for &s in &used_strata {
        grid.extend_from_slice(&baselines[s].time);
    }
    grid.sort_unstable_by(f64::total_cmp);
    grid.dedup();
    let requested = times.unwrap_or(&grid);

    struct GridEmitter<'a> {
        requested: &'a [f64],
        surv: Vec<Vec<f64>>,
        n_risk: Vec<Vec<f64>>,
        output: usize,
    }
    impl<'a> GridEmitter<'a> {
        fn new(requested: &'a [f64]) -> Self {
            Self {
                requested,
                surv: Vec::with_capacity(requested.len()),
                n_risk: Vec::with_capacity(requested.len()),
                output: 0,
            }
        }
        fn done(&self) -> bool {
            self.output == self.requested.len()
        }
        fn emit_before(
            &mut self,
            time: f64,
            is_first: bool,
            survival: &[f64],
            at_risk: &[f64],
            counts: &[f64],
        ) {
            let risk_row = if is_first { at_risk } else { counts };
            while self.output < self.requested.len() && self.requested[self.output] < time {
                self.surv.push(survival.to_vec());
                self.n_risk.push(risk_row.to_vec());
                self.output += 1;
            }
        }
        fn emit_at(&mut self, time: f64, survival: &[f64], at_risk: &[f64]) {
            while self.output < self.requested.len() && self.requested[self.output] == time {
                self.surv.push(survival.to_vec());
                self.n_risk.push(at_risk.to_vec());
                self.output += 1;
            }
        }
        fn finish(mut self, survival: &[f64], counts: &[f64], method: String) -> SurvExpResult {
            while self.output < self.requested.len() {
                self.surv.push(survival.to_vec());
                self.n_risk.push(counts.to_vec());
                self.output += 1;
            }
            SurvExpResult {
                time: self.requested.to_vec(),
                surv: self.surv,
                n_risk: self.n_risk,
                method,
            }
        }
    }

    // Fast path 2: Conditional without custom evaluator.
    // Subject i with follow-up y[i] is at risk for grid[0..b] where b = partition_point(gt <= y[i]).
    // Suffix sums over b avoid O(n * |grid|) scanning and have zero cancellation.
    if method == "conditional" && evaluator.is_none() && !grid.is_empty() {
        let n_grid = grid.len();
        let n_used = used_strata.len();
        let gs = groups.saturating_mul(n_used);
        if n_grid.saturating_mul(gs) <= 4_000_000 {
            let y_slice = y.unwrap();
            let mut dense_of = vec![0usize; baselines.len()];
            for (dense, &s) in used_strata.iter().enumerate() {
                dense_of[s] = dense;
            }
            let mut bin_wr = vec![0.0; n_grid * gs];
            let mut bin_w = vec![0.0; n_grid * groups];
            let mut bin_c = vec![0.0; n_grid * groups];
            for i in 0..n {
                let b = grid.partition_point(|&gt| gt <= y_slice[i]);
                if b > 0 {
                    let t = b - 1;
                    let g = group[i];
                    let ds = dense_of[strata[i]];
                    bin_wr[t * gs + g * n_used + ds] += weights[i] * risk[i];
                    bin_w[t * groups + g] += weights[i];
                    bin_c[t * groups + g] += 1.0;
                }
            }
            for t in (0..n_grid - 1).rev() {
                let (cur_wr, next_wr) = (t * gs, (t + 1) * gs);
                for k in 0..gs {
                    bin_wr[cur_wr + k] += bin_wr[next_wr + k];
                }
                let (cur_g, next_g) = (t * groups, (t + 1) * groups);
                for g in 0..groups {
                    bin_w[cur_g + g] += bin_w[next_g + g];
                    bin_c[cur_g + g] += bin_c[next_g + g];
                }
            }

            let mut emit = GridEmitter::new(requested);
            let mut positions = vec![0usize; n_used];
            let mut current_h = vec![0.0; n_used];
            let mut delta_h = vec![0.0; n_used];
            let mut cumulative = vec![0.0; groups];
            let mut survival = vec![1.0; groups];
            let mut at_risk = counts.clone();

            for (t, &time) in grid.iter().enumerate() {
                if emit.done() {
                    break;
                }
                for (ds, &s) in used_strata.iter().enumerate() {
                    let b = &baselines[s];
                    let prev_h = current_h[ds];
                    while positions[ds] < b.time.len() && b.time[positions[ds]] <= time {
                        current_h[ds] = b.cumhaz[positions[ds]];
                        positions[ds] += 1;
                    }
                    delta_h[ds] = current_h[ds] - prev_h;
                }
                at_risk.copy_from_slice(&bin_c[t * groups..(t + 1) * groups]);
                emit.emit_before(time, t == 0, &survival, &at_risk, &counts);
                for g in 0..groups {
                    let wr_base = t * gs + g * n_used;
                    let mut num = 0.0;
                    for ds in 0..n_used {
                        num += delta_h[ds] * bin_wr[wr_base + ds];
                    }
                    cumulative[g] += num / bin_w[t * groups + g];
                    survival[g] = (-cumulative[g]).exp();
                }
                counts.copy_from_slice(&at_risk);
                emit.emit_at(time, &survival, &at_risk);
            }
            return Ok(emit.finish(&survival, &counts, method_label));
        }
    }

    // Fast path 3: Hakulinen (or large conditional fallback) without custom evaluator.
    // Sort subjects by follow-up y descending so inactive subjects drop off the tail,
    // use exp(-previous_h * risk) instead of powf, and parallelize subject sweeps.
    if evaluator.is_none() {
        let y_slice = y.unwrap();
        let is_hakulinen = method == "hakulinen";
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| y_slice[b].total_cmp(&y_slice[a]));
        let mut y_desc = Vec::with_capacity(n);
        let mut w_desc = Vec::with_capacity(n);
        let mut r_desc = Vec::with_capacity(n);
        let mut s_desc = Vec::with_capacity(n);
        let mut g_desc = Vec::with_capacity(n);
        for &i in &order {
            y_desc.push(y_slice[i]);
            w_desc.push(weights[i]);
            r_desc.push(risk[i]);
            s_desc.push(strata[i]);
            g_desc.push(group[i]);
        }

        let mut emit = GridEmitter::new(requested);
        let mut positions = vec![0usize; baselines.len()];
        let mut current_h = vec![0.0; baselines.len()];
        let mut previous_h = vec![0.0; baselines.len()];
        let mut delta_h = vec![0.0; baselines.len()];
        let mut cumulative = vec![0.0; groups];
        let mut survival = vec![1.0; groups];
        let mut at_risk = counts.clone();
        let mut numerator = vec![0.0; groups];
        let mut denominator = vec![0.0; groups];
        let mut active_len = n;

        for (t_idx, &time) in grid.iter().enumerate() {
            if emit.done() {
                break;
            }
            while active_len > 0 && y_desc[active_len - 1] < time {
                active_len -= 1;
            }
            for &s in &used_strata {
                previous_h[s] = current_h[s];
                let b = &baselines[s];
                while positions[s] < b.time.len() && b.time[positions[s]] <= time {
                    current_h[s] = b.cumhaz[positions[s]];
                    positions[s] += 1;
                }
                delta_h[s] = current_h[s] - previous_h[s];
            }

            let accum_range =
                |lo: usize, hi: usize, l_num: &mut [f64], l_den: &mut [f64], l_ar: &mut [f64]| {
                    for idx in lo..hi {
                        let g = g_desc[idx];
                        let s = s_desc[idx];
                        let r = r_desc[idx];
                        let w = if is_hakulinen {
                            w_desc[idx] * (-previous_h[s] * r).exp()
                        } else {
                            w_desc[idx]
                        };
                        l_num[g] += w * (delta_h[s] * r);
                        l_den[g] += w;
                        l_ar[g] += 1.0;
                    }
                };
            if active_len >= 4096 {
                let chunk_size = 2048usize;
                let n_chunks = active_len.div_ceil(chunk_size);
                let (num, den, ar) = (0..n_chunks)
                    .into_par_iter()
                    .fold(
                        || (vec![0.0; groups], vec![0.0; groups], vec![0.0; groups]),
                        |(mut l_num, mut l_den, mut l_ar), c| {
                            let lo = c * chunk_size;
                            let hi = (lo + chunk_size).min(active_len);
                            accum_range(lo, hi, &mut l_num, &mut l_den, &mut l_ar);
                            (l_num, l_den, l_ar)
                        },
                    )
                    .reduce(
                        || (vec![0.0; groups], vec![0.0; groups], vec![0.0; groups]),
                        |(mut a_n, mut a_d, mut a_r), (b_n, b_d, b_r)| {
                            for g in 0..groups {
                                a_n[g] += b_n[g];
                                a_d[g] += b_d[g];
                                a_r[g] += b_r[g];
                            }
                            (a_n, a_d, a_r)
                        },
                    );
                numerator = num;
                denominator = den;
                at_risk = ar;
            } else {
                numerator.fill(0.0);
                denominator.fill(0.0);
                at_risk.fill(0.0);
                accum_range(
                    0,
                    active_len,
                    &mut numerator,
                    &mut denominator,
                    &mut at_risk,
                );
            }

            emit.emit_before(time, t_idx == 0, &survival, &at_risk, &counts);
            for g in 0..groups {
                cumulative[g] += numerator[g] / denominator[g];
                survival[g] = (-cumulative[g]).exp();
            }
            counts.copy_from_slice(&at_risk);
            emit.emit_at(time, &survival, &at_risk);
        }
        return Ok(emit.finish(&survival, &counts, method_label));
    }

    // Custom evaluator path (extreme-risk models using log-scale hazard integrals).
    let evaluate = evaluator.unwrap();
    let mut emit = GridEmitter::new(requested);
    let mut positions = vec![0; baselines.len()];
    let mut previous_positions = positions.clone();
    let mut cumulative = vec![0.0; groups];
    let mut survival = vec![1.0; groups];
    let mut at_risk = counts.clone();
    let mut numerator = vec![0.0; groups];
    let mut denominator = vec![0.0; groups];
    for (t_idx, &time) in grid.iter().enumerate() {
        if emit.done() {
            break;
        }
        previous_positions.copy_from_slice(&positions);
        for &s in &used_strata {
            let baseline = &baselines[s];
            while positions[s] < baseline.time.len() && baseline.time[positions[s]] <= time {
                positions[s] += 1;
            }
        }
        let init = if method != "ederer" {
            f64::NEG_INFINITY
        } else {
            0.0
        };
        numerator.fill(init);
        denominator.fill(init);
        at_risk.fill(0.0);
        for i in 0..n {
            let g = group[i];
            let s = strata[i];
            let (hazard, previous, log_increment) =
                evaluate(i, previous_positions[s], positions[s]);
            if method == "ederer" {
                numerator[g] += weights[i] * (-hazard).exp();
                denominator[g] += weights[i];
                at_risk[g] += 1.0;
            } else if y.unwrap()[i] >= time {
                let log_weight =
                    weights[i].ln() - if method == "hakulinen" { previous } else { 0.0 };
                if log_weight != f64::NEG_INFINITY {
                    numerator[g] = log_sum(numerator[g], log_weight + log_increment);
                    denominator[g] = log_sum(denominator[g], log_weight);
                }
                at_risk[g] += 1.0;
            }
        }
        emit.emit_before(time, t_idx == 0, &survival, &at_risk, &counts);
        for g in 0..groups {
            survival[g] = if method == "ederer" {
                numerator[g] / denominator[g]
            } else if method == "hakulinen"
                && denominator[g] == f64::NEG_INFINITY
                && survival[g] == 0.0
            {
                // Once every cohort survival is numerically zero, subsequent
                // conditional survival weights must not turn extinction into NaN.
                0.0
            } else {
                cumulative[g] += (numerator[g] - denominator[g]).exp();
                (-cumulative[g]).exp()
            };
        }
        counts.copy_from_slice(&at_risk);
        emit.emit_at(time, &survival, &at_risk);
    }
    Ok(emit.finish(&survival, &counts, method_label))
}

fn log_sum(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

#[doc = " Numeric entry point for baselines prepared outside a fitted Rust model."]
#[cfg(feature = "python")]
#[pyfunction(name = "survexp_cox_prepared")]
#[pyo3(signature=(time, cumhaz, lengths, risk, strata, group, weights, y=None, times=None, method="ederer"))]
pub(crate) fn survexp_cox_prepared_py(
    py: Python<'_>,
    time: FloatVec,
    cumhaz: FloatVec,
    lengths: IntVec,
    risk: FloatVec,
    strata: IntVec,
    group: IntVec,
    weights: FloatVec,
    y: Option<FloatVec>,
    times: Option<FloatVec>,
    method: &str,
) -> PyResult<SurvExpResult> {
    let codes = |values: &[i32]| -> SurvivalResult<Vec<usize>> {
        values
            .iter()
            .map(|&v| {
                usize::try_from(v).map_err(|_| {
                    SurvivalError::invalid_input("codes and lengths must be nonnegative")
                })
            })
            .collect()
    };
    let (lengths, strata, group) = (codes(&lengths)?, codes(&strata)?, codes(&group)?);
    Ok(py.detach(|| {
        validate_length(time.len(), cumhaz.len(), "cumhaz")?;
        let mut baselines = Vec::with_capacity(lengths.len());
        let mut start: usize = 0;
        for length in lengths {
            let end = start
                .checked_add(length)
                .filter(|&v| v <= time.len())
                .ok_or_else(|| {
                    SurvivalError::invalid_input("baseline lengths do not match time")
                })?;
            baselines.push(CoxExpectedBaseline {
                time: time[start..end].to_vec(),
                cumhaz: cumhaz[start..end].to_vec(),
            });
            start = end;
        }
        validate_length(time.len(), start, "baseline lengths")?;
        survexp_cox_prepared(
            &baselines,
            &risk,
            &strata,
            &group,
            &weights,
            y.as_deref(),
            times.as_deref(),
            method,
        )
    })?)
}

pub fn survexp_cox(
    curves: &[CoxSurvfitCurve],
    group: &[usize],
    weights: &[f64],
    y: Option<&[f64]>,
    times: Option<&[f64]>,
    method: &str,
) -> SurvivalResult<SurvExpResult> {
    let n = group.len();
    if n == 0 {
        return Err(SurvivalError::invalid_input("Data set has 0 rows"));
    }
    validate_length(n, weights.len(), "weights")?;
    validate_finite(weights, "weights")?;
    validate_non_negative(weights, "weights")?;
    if !matches!(method, "ederer" | "hakulinen" | "conditional") {
        return Err(SurvivalError::invalid_input(
            "invalid cohort survival method",
        ));
    }
    if method != "ederer" && y.is_none() {
        return Err(SurvivalError::invalid_input(
            "a response is required for this method",
        ));
    }
    if let Some(y) = y {
        validate_length(n, y.len(), "y")?;
        validate_finite(y, "y")?;
        validate_non_negative(y, "y")?;
    }
    let Some(groups) = group
        .iter()
        .max()
        .unwrap()
        .checked_add(1)
        .filter(|&groups| groups <= n)
    else {
        return Err(SurvivalError::invalid_input(
            "group codes must be contiguous",
        ));
    };
    let mut totals = vec![0.0; groups];
    let mut counts = vec![0.0; groups];
    for (&g, &w) in group.iter().zip(weights) {
        totals[g] += w;
        counts[g] += 1.0;
    }
    if totals.iter().any(|&w| w <= 0.0 || !w.is_finite()) {
        return Err(SurvivalError::invalid_input(
            "every group must have positive finite total weight",
        ));
    }
    let mut subjects = Vec::with_capacity(n);
    let mut grid = Vec::new();
    for curve in curves {
        validate_finite(&curve.time, "curve time")?;
        if curve.time.windows(2).any(|pair| pair[1] < pair[0]) {
            return Err(SurvivalError::invalid_input(
                "curve times must be increasing",
            ));
        }
        validate_length(curve.time.len(), curve.surv.len(), "surv")?;
        validate_length(curve.time.len(), curve.cumhaz.len(), "cumhaz")?;
        let width = curve.surv.first().map_or(0, Vec::len);
        for row in curve.surv.iter().chain(&curve.cumhaz) {
            validate_length(width, row.len(), "curve row")?;
        }
        subjects.extend((0..width).map(|column| (curve, column)));
        grid.extend_from_slice(&curve.time);
    }
    validate_length(n, subjects.len(), "predicted curves")?;
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    let mut survival = vec![vec![0.0; groups]; grid.len()];
    let mut risk = vec![vec![0.0; groups]; grid.len()];
    let mut cumulative = vec![0.0; groups];
    let mut previous_h = vec![0.0; n];
    let mut previous_s = vec![1.0; n];
    let mut positions = vec![0; n];
    for (t, &time) in grid.iter().enumerate() {
        let mut numerator = vec![0.0; groups];
        let mut denominator = vec![0.0; groups];
        for (i, &(curve, col)) in subjects.iter().enumerate() {
            while positions[i] < curve.time.len() && curve.time[positions[i]] <= time {
                positions[i] += 1;
            }
            let (s, h) = if positions[i] == 0 {
                (1.0, 0.0)
            } else {
                (
                    curve.surv[positions[i] - 1][col],
                    curve.cumhaz[positions[i] - 1][col],
                )
            };
            let g = group[i];
            if method == "ederer" {
                numerator[g] += weights[i] * s;
                denominator[g] += weights[i];
                risk[t][g] += 1.0;
            } else if y.unwrap()[i] >= time {
                let weight = weights[i]
                    * if method == "hakulinen" {
                        previous_s[i]
                    } else {
                        1.0
                    };
                numerator[g] += weight * (h - previous_h[i]);
                denominator[g] += weight;
                risk[t][g] += 1.0;
            }
            previous_s[i] = s;
            previous_h[i] = h;
        }
        for g in 0..groups {
            survival[t][g] = if method == "ederer" {
                numerator[g] / denominator[g]
            } else {
                cumulative[g] += numerator[g] / denominator[g];
                (-cumulative[g]).exp()
            };
        }
    }
    let requested = times.unwrap_or(&grid);
    validate_finite(requested, "times")?;
    validate_non_negative(requested, "times")?;
    if requested.is_empty() || requested.windows(2).any(|pair| pair[1] < pair[0]) {
        return Err(SurvivalError::invalid_input(
            "times must be nonempty and increasing",
        ));
    }
    let mut surv = Vec::with_capacity(requested.len());
    let mut n_risk = Vec::with_capacity(requested.len());
    for &time in requested {
        let index = grid.partition_point(|&observed| observed <= time);
        surv.push(if index == 0 {
            vec![1.0; groups]
        } else {
            survival[index - 1].clone()
        });
        n_risk.push(if index == 0 {
            risk.first().cloned().unwrap_or_else(|| counts.clone())
        } else {
            risk[index - 1].clone()
        });
    }
    Ok(SurvExpResult {
        time: requested.to_vec(),
        surv,
        n_risk,
        method: if y.is_none() {
            "Ederer"
        } else if method == "conditional" {
            "conditional"
        } else {
            "cohort"
        }
        .into(),
    })
}

#[cfg(feature = "python")]
#[pyfunction(name = "survexp_cox")]
#[pyo3(signature=(curves, group, weights, y=None, times=None, method="ederer"))]
pub(crate) fn survexp_cox_py(
    py: Python<'_>,
    curves: Vec<CoxSurvfitCurve>,
    group: IntVec,
    weights: FloatVec,
    y: Option<FloatVec>,
    times: Option<FloatVec>,
    method: &str,
) -> PyResult<SurvExpResult> {
    let group: Vec<usize> = group
        .iter()
        .map(|&v| {
            usize::try_from(v)
                .map_err(|_| SurvivalError::invalid_input("group codes must be nonnegative"))
        })
        .collect::<SurvivalResult<Vec<usize>>>()?;
    py.detach(|| {
        survexp_cox(
            &curves,
            &group,
            &weights,
            y.as_deref(),
            times.as_deref(),
            method,
        )
    })
    .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_curves_match_expansion_with_interleaved_strata() {
        let baselines = vec![
            CoxExpectedBaseline {
                time: vec![1., 3., 4.],
                cumhaz: vec![0.1, 0.5, 0.8],
            },
            CoxExpectedBaseline {
                time: vec![2., 3., 5.],
                cumhaz: vec![0.2, 0.6, 1.2],
            },
            CoxExpectedBaseline {
                time: vec![1.5],
                cumhaz: vec![0.3],
            },
        ];
        let risk = [0.5, 1.2, 2., 0., 3.];
        let strata = [1, 0, 1, 0, 1];
        let group = [0, 1, 1, 0, 1];
        let weights = [0.5, 2., 0., 1., 3.];
        let y = [4., 5., 0., 3., 5.];
        let expanded = risk
            .iter()
            .zip(strata)
            .map(|(&risk, stratum)| {
                let b = &baselines[stratum];
                CoxSurvfitCurve {
                    stratum: stratum as i32,
                    n: 1,
                    time: b.time.clone(),
                    n_risk: vec![],
                    n_event: vec![],
                    n_censor: vec![],
                    surv: b
                        .cumhaz
                        .iter()
                        .map(|&h| vec![(-h).exp().powf(risk)])
                        .collect(),
                    cumhaz: b.cumhaz.iter().map(|&h| vec![h * risk]).collect(),
                    std_err: None,
                }
            })
            .collect::<Vec<_>>();
        let requested = [0., 0.5, 1., 1., 1.5, 2., 3., 5., 8.];
        for method in ["ederer", "hakulinen", "conditional"] {
            for times in [None, Some(requested.as_slice())] {
                let actual = survexp_cox_prepared(
                    &baselines,
                    &risk,
                    &strata,
                    &group,
                    &weights,
                    Some(&y),
                    times,
                    method,
                )
                .unwrap();
                let expected =
                    survexp_cox(&expanded, &group, &weights, Some(&y), times, method).unwrap();
                assert_eq!(actual.time, expected.time);
                assert_eq!(actual.n_risk, expected.n_risk);
                for (actual, expected) in actual
                    .surv
                    .iter()
                    .flatten()
                    .zip(expected.surv.iter().flatten())
                {
                    assert!(
                        (actual - expected).abs() <= 1e-14
                            || (actual.is_nan() && expected.is_nan()),
                        "method={method} actual={actual} expected={expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn empty_baseline_keeps_survival_one_and_invalid_inputs_fail() {
        let baselines = [CoxExpectedBaseline {
            time: vec![],
            cumhaz: vec![],
        }];
        let out = survexp_cox_prepared(
            &baselines,
            &[1., 2.],
            &[0, 0],
            &[0, 0],
            &[1., 1.],
            None,
            Some(&[0., 1.]),
            "ederer",
        )
        .unwrap();
        assert_eq!(out.surv, vec![vec![1.], vec![1.]]);
        assert_eq!(out.n_risk, vec![vec![2.], vec![2.]]);
        for (risk, strata, group, weights) in [
            (vec![f64::NAN], vec![0], vec![0], vec![1.]),
            (vec![1.], vec![1], vec![0], vec![1.]),
            (vec![1.], vec![0], vec![usize::MAX], vec![1.]),
            (vec![1.], vec![0], vec![0], vec![0.]),
        ] {
            assert!(
                survexp_cox_prepared(
                    &baselines,
                    &risk,
                    &strata,
                    &group,
                    &weights,
                    None,
                    Some(&[1.]),
                    "ederer"
                )
                .is_err()
            );
        }
    }

    fn curve(cumhaz: [[f64; 2]; 3]) -> CoxSurvfitCurve {
        CoxSurvfitCurve {
            stratum: 0,
            n: 2,
            time: vec![1.0, 2.0, 3.0],
            n_risk: vec![2.0, 1.0, 1.0],
            n_event: vec![1.0, 0.0, 1.0],
            n_censor: vec![0.0, 1.0, 0.0],
            surv: cumhaz
                .iter()
                .map(|row| row.iter().map(|h| (-h).exp()).collect())
                .collect(),
            cumhaz: cumhaz.iter().map(|row| row.to_vec()).collect(),
            std_err: None,
        }
    }

    #[test]
    fn a_group_with_nobody_at_risk_turns_missing_like_r() {
        let curves = [curve([[0.1, 0.2], [0.3, 0.4], [0.6, 0.9]])];
        for method in ["conditional", "hakulinen"] {
            let out = survexp_cox(
                &curves,
                &[0, 1],
                &[1.0, 1.0],
                Some(&[1.0, 3.0]),
                None,
                method,
            )
            .unwrap();
            assert!((out.surv[0][0] - (-0.1f64).exp()).abs() < 1e-15);
            assert!(out.surv[1][0].is_nan() && out.surv[2][0].is_nan());
            let group1: Vec<f64> = out.surv.iter().map(|row| row[1]).collect();
            for (value, expected) in group1.iter().zip([0.2f64, 0.4, 0.9]) {
                assert!((value - (-expected).exp()).abs() < 1e-15, "{method}");
            }
        }
    }

    #[test]
    fn hakulinen_extinction_stays_zero_instead_of_turning_nan() {
        let baselines = [CoxExpectedBaseline {
            time: vec![1., 2., 3.],
            cumhaz: vec![0.1, 0.2, 0.3],
        }];
        let cumhaz = |position: usize| {
            if position == 0 { 0.0 } else { f64::INFINITY }
        };
        let evaluator = |_: usize, previous: usize, current: usize| {
            let log_increment = if current > previous {
                1000.0
            } else {
                f64::NEG_INFINITY
            };
            (cumhaz(current), cumhaz(previous), log_increment)
        };
        let out = survexp_cox_evaluated(
            &baselines,
            &[1.0],
            &[0],
            &[0],
            &[1.0],
            Some(&[5.0]),
            None,
            "hakulinen",
            Some(&evaluator),
        )
        .unwrap();
        assert_eq!(out.time, vec![1., 2., 3.]);
        assert_eq!(out.surv, vec![vec![0.0]; 3]);
    }
}
