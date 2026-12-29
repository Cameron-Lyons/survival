#[cfg(feature = "python")]
use super::survfit_summary::survfit0_aj_rows;
use super::survfit_summary::{RmeanOption, survfit0_aj};
use super::survfitaj::{SurvfitAJInfluence, SurvfitAJResult};
use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::validation::{validate_finite, validate_no_nan};
use rayon::prelude::*;

pub type AJMeanTable = (Vec<Vec<f64>>, Vec<f64>, Vec<String>);

pub fn survmean_aj(
    fit: &SurvfitAJResult,
    scale: f64,
    rmean: RmeanOption,
) -> SurvivalResult<AJMeanTable> {
    let fit0 = survfit0_aj(fit);
    survmean_table(
        &fit0,
        1,
        |i, _, state| fit0.pstate[i][state],
        fit.influence_pstate.as_deref(),
        scale,
        rmean,
    )
}

#[cfg(feature = "python")]
pub(crate) fn survmean_coxms(
    fit: &SurvfitAJResult,
    ndata: usize,
    pstate: impl Fn(usize, usize, usize) -> f64,
    p0: &[Vec<f64>],
    scale: f64,
    rmean: RmeanOption,
) -> SurvivalResult<AJMeanTable> {
    let rows = survfit0_aj_rows(fit);
    let fit0 = survfit0_aj(fit);
    survmean_table(
        &fit0,
        ndata,
        |i, j, state| match usize::try_from(rows[i]) {
            Ok(row) => pstate(row, j, state),
            Err(_) => p0[(-1 - rows[i]) as usize][state],
        },
        None,
        scale,
        rmean,
    )
}

fn survmean_table(
    fit0: &SurvfitAJResult,
    ndata: usize,
    pstate: impl Fn(usize, usize, usize) -> f64,
    influence: Option<&[SurvfitAJInfluence]>,
    scale: f64,
    rmean: RmeanOption,
) -> SurvivalResult<AJMeanTable> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(SurvivalError::invalid_input(
            "scale must be finite and positive",
        ));
    }
    if let RmeanOption::At(time) = rmean {
        validate_no_nan(&[time], "rmean")?;
    }
    let fit = fit0;
    let ranges = fit.curve_ranges();
    let max_time = fit.time.iter().copied().fold(fit.t0, f64::max);
    let ends: Vec<f64> = ranges
        .iter()
        .map(|range| match rmean {
            RmeanOption::None => f64::NAN,
            RmeanOption::Common => max_time,
            RmeanOption::Individual => fit.time[range.end - 1],
            RmeanOption::At(time) => time,
        })
        .collect();
    if ends
        .iter()
        .any(|&end| end < fit.start_time.unwrap_or(fit.t0))
    {
        return Err(SurvivalError::invalid_input(
            "truncation time precedes the start of the curve",
        ));
    }
    let mut columns = vec!["n".into(), "nevent".into()];
    let mean = !matches!(rmean, RmeanOption::None);
    if mean {
        columns.push("rmean".into());
        if influence.is_some() || fit.std_auc.is_some() {
            columns.push("se(rmean)".into());
        }
    }
    let influence_se = if mean {
        influence
            .map(|curves| {
                if curves.len() != ranges.len() {
                    return Err(SurvivalError::invalid_input(
                        "influence must have one array per curve",
                    ));
                }
                curves
                    .iter()
                    .zip(&ranges)
                    .zip(&ends)
                    .map(|((curve, range), &end)| {
                        integrated_influence_se(
                            curve,
                            &fit.time[range.clone()],
                            end,
                            fit.states.len(),
                        )
                    })
                    .collect::<SurvivalResult<Vec<_>>>()
            })
            .transpose()?
    } else {
        None
    };
    let mut rows = Vec::with_capacity(ranges.len() * ndata * fit.states.len());
    for state in 0..fit.states.len() {
        for data in 0..ndata {
            for (curve, range) in ranges.iter().enumerate() {
                let mut row = vec![
                    fit.n[curve] as f64,
                    range.clone().map(|i| fit.n_event[i][state]).sum(),
                ];
                if mean {
                    let end = ends[curve];
                    let area = area_to(&fit.time, range.clone(), end, |i| pstate(i, data, state));
                    row.push(area / scale);
                    if let Some(se) = &influence_se {
                        row.push(se[curve][state] / scale);
                    } else if let Some(auc) = &fit.std_auc {
                        let se = interpolate_auc(
                            &fit.time[range.clone()],
                            &auc[range.clone()],
                            state,
                            end,
                        )?;
                        row.push(se / scale);
                    }
                }
                rows.push(row);
            }
        }
    }
    let mut ends = if mean {
        ends.into_iter().map(|end| end / scale).collect()
    } else {
        Vec::new()
    };
    if ends
        .first()
        .is_some_and(|first| ends.iter().all(|end| end == first))
    {
        ends.truncate(1);
    }
    Ok((rows, ends, columns))
}

/// R's `approx(..., rule=2)` drops missing ordinates and returns an exact
/// knot's value, including when that knot is at infinity.
fn interpolate_auc(times: &[f64], auc: &[Vec<f64>], state: usize, end: f64) -> SurvivalResult<f64> {
    let mut points = times
        .iter()
        .zip(auc)
        .enumerate()
        .filter(|(_, (_, values))| !values[state].is_nan());
    let (Some((first, _)), Some(_)) = (points.next(), points.next()) else {
        return Err(SurvivalError::invalid_input(
            "need at least two non-NA values to interpolate",
        ));
    };
    if end <= times[first] {
        return Ok(auc[first][state]);
    }
    let last = auc
        .iter()
        .rposition(|values| !values[state].is_nan())
        .unwrap();
    if end >= times[last] {
        return Ok(auc[last][state]);
    }
    let hi = times.partition_point(|&time| time < end);
    let right = hi
        + auc[hi..]
            .iter()
            .position(|values| !values[state].is_nan())
            .unwrap();
    if end == times[right] {
        return Ok(auc[right][state]);
    }
    let left = auc[..right]
        .iter()
        .rposition(|values| !values[state].is_nan())
        .unwrap();
    let fraction = (end - times[left]) / (times[right] - times[left]);
    Ok(auc[left][state] + fraction * (auc[right][state] - auc[left][state]))
}

/// R's `survmean2` integrates each cluster's probability influence before
/// taking its norm. Interpolating the norms loses their covariance over time.
fn integrated_influence_se(
    influence: &SurvfitAJInfluence,
    times: &[f64],
    end: f64,
    states: usize,
) -> SurvivalResult<Vec<f64>> {
    let (clusters, observed_times, observed_states) = influence.values.dim();
    let initial = times.len().checked_sub(observed_times);
    if observed_states != states
        || !matches!(initial, Some(0 | 1))
        || influence
            .i0
            .as_ref()
            .is_some_and(|i0| i0.dim() != (clusters, states))
    {
        return Err(SurvivalError::invalid_input(
            "influence dimensions do not match the curve's times and states",
        ));
    }
    let initial = initial.expect("checked");
    let mut area = vec![vec![0.0; clusters]; states];
    for (time, width) in integration_widths(times, end).enumerate() {
        for (state, area) in area.iter_mut().enumerate() {
            for (cluster, total) in area.iter_mut().enumerate() {
                // survfit0 keeps the large influence arrays shared. Its added
                // origin row is represented by i0, or by a zero derivative.
                let value = if time < initial {
                    influence.i0.as_ref().map_or(0.0, |i0| i0[[cluster, state]])
                } else {
                    influence.values[[cluster, time - initial, state]]
                };
                *total += width * value;
            }
        }
    }
    Ok(area
        .iter()
        .map(|values| values.iter().map(|value| value * value).sum::<f64>().sqrt())
        .collect())
}

/// Lengths of the intervals before `end`, with zero padding after it. In
/// particular a terminal row at infinity has width zero, not Inf - Inf.
fn integration_widths(times: &[f64], end: f64) -> impl Iterator<Item = f64> + '_ {
    times.iter().enumerate().map(move |(i, &time)| {
        if time >= end {
            0.0
        } else {
            times.get(i + 1).copied().unwrap_or(end).min(end) - time
        }
    })
}

fn area_to(
    time: &[f64],
    range: std::ops::Range<usize>,
    end: f64,
    value: impl Fn(usize) -> f64,
) -> f64 {
    integration_widths(&time[range.clone()], end)
        .zip(range)
        .map(|(width, i)| width * value(i))
        .sum()
}

#[derive(Clone, Copy)]
enum SummaryRow {
    Observed(usize),
    Initial(usize),
}

struct SummaryIndex {
    selection: Vec<SummaryRow>,
    risk_selection: Vec<Option<usize>>,
    intervals: Vec<std::ops::Range<usize>>,
    output_times: Vec<f64>,
    sizes: Vec<usize>,
}

fn summary_times(times: Option<&[f64]>) -> SurvivalResult<Option<Vec<f64>>> {
    times
        .map(|times| {
            if times.is_empty() {
                return Err(SurvivalError::invalid_input("no values in times vector"));
            }
            validate_finite(times, "times")?;
            let mut values = times.to_vec();
            values.sort_by(f64::total_cmp);
            values.dedup();
            Ok(values)
        })
        .transpose()
}

fn summary_index(
    source: &SurvfitAJResult,
    requested: Option<&[f64]>,
    censored: bool,
    extend: bool,
) -> SummaryIndex {
    let ranges = source.curve_ranges();
    let est_cap = match requested {
        Some(times) => ranges.len().saturating_mul(times.len()),
        None if censored => source.time.len(),
        None => source.time.len() / 2,
    };
    let mut index = SummaryIndex {
        selection: Vec::with_capacity(est_cap),
        risk_selection: Vec::with_capacity(est_cap),
        intervals: Vec::with_capacity(est_cap),
        output_times: Vec::with_capacity(est_cap),
        sizes: Vec::with_capacity(ranges.len()),
    };
    for (curve, range) in ranges.into_iter().enumerate() {
        let before = index.selection.len();
        let mut previous = range.start;
        if let Some(times) = requested {
            let observed = &source.time[range.clone()];
            let initial = observed.first().is_none_or(|&time| time != source.t0);
            let last = observed.last().copied().unwrap_or(source.t0);
            for &time in times {
                if !extend && time > last {
                    continue;
                }
                let right = range.start + observed.partition_point(|&value| value <= time);
                index.selection.push(if right > range.start {
                    SummaryRow::Observed(right - 1)
                } else if initial {
                    SummaryRow::Initial(curve)
                } else {
                    SummaryRow::Observed(range.start)
                });
                let risk = range.start + observed.partition_point(|&value| value < time);
                index
                    .risk_selection
                    .push((risk < range.end).then_some(risk));
                index.intervals.push(previous..right);
                previous = right;
                index.output_times.push(time);
            }
        } else if censored {
            for i in range {
                index.selection.push(SummaryRow::Observed(i));
                index.risk_selection.push(Some(i));
                index.intervals.push(previous..i + 1);
                previous = i + 1;
                index.output_times.push(source.time[i]);
            }
        } else {
            for i in range {
                let ev = &source.n_event[i];
                let has_event = match ev.as_slice() {
                    [a, b] => *a > 0.0 || *b > 0.0,
                    [a, b, c] => *a > 0.0 || *b > 0.0 || *c > 0.0,
                    _ => ev.iter().any(|&value| value > 0.0),
                };
                if has_event {
                    index.selection.push(SummaryRow::Observed(i));
                    index.risk_selection.push(Some(i));
                    index.intervals.push(previous..i + 1);
                    previous = i + 1;
                    index.output_times.push(source.time[i]);
                }
            }
        }
        index.sizes.push(index.selection.len() - before);
    }
    index
}

fn gather_pick(selection: &[SummaryRow], values: &[Vec<f64>], width: usize) -> Vec<Vec<f64>> {
    selection
        .iter()
        .map(|&row| match row {
            SummaryRow::Observed(i) => values[i].clone(),
            SummaryRow::Initial(_) => vec![0.0; width],
        })
        .collect()
}

fn gather_pick_obs_const<const W: usize>(indices: &[usize], values: &[Vec<f64>]) -> Vec<Vec<f64>> {
    indices
        .iter()
        .map(|&i| {
            let r = &values[i];
            let mut arr = [0.0; W];
            arr.copy_from_slice(&r[..W]);
            arr.to_vec()
        })
        .collect()
}

fn gather_pick_obs(indices: &[usize], values: &[Vec<f64>], width: usize) -> Vec<Vec<f64>> {
    match width {
        0 => vec![Vec::new(); indices.len()],
        1 => gather_pick_obs_const::<1>(indices, values),
        2 => gather_pick_obs_const::<2>(indices, values),
        3 => gather_pick_obs_const::<3>(indices, values),
        _ => indices.iter().map(|&i| values[i].clone()).collect(),
    }
}

#[inline]
fn sum_rows_const<const W: usize>(rows: &[Vec<f64>]) -> [f64; W] {
    let mut s = [0.0; W];
    for r in rows {
        for (acc, &v) in s.iter_mut().zip(&r[..W]) {
            *acc += v;
        }
    }
    s
}

fn sum_rows_serial(rows: &[Vec<f64>], width: usize) -> Vec<f64> {
    if rows.is_empty() {
        return vec![0.0; width];
    }
    if rows.len() == 1 {
        return rows[0].clone();
    }
    match width {
        1 => sum_rows_const::<1>(rows).to_vec(),
        2 => sum_rows_const::<2>(rows).to_vec(),
        3 => sum_rows_const::<3>(rows).to_vec(),
        _ => {
            let mut totals = rows[0].clone();
            for row in &rows[1..] {
                for (total, &value) in totals.iter_mut().zip(row) {
                    *total += value;
                }
            }
            totals
        }
    }
}

fn sum_rows_par_const<const W: usize>(rows: &[Vec<f64>], chunk: usize) -> Vec<f64> {
    rows.par_chunks(chunk)
        .map(sum_rows_const::<W>)
        .reduce(
            || [0.0; W],
            |mut a, b| {
                for k in 0..W {
                    a[k] += b[k];
                }
                a
            },
        )
        .to_vec()
}

fn sum_rows_slice(rows: &[Vec<f64>], width: usize, allow_parallel: bool) -> Vec<f64> {
    if allow_parallel && rows.len() >= 16_384 && width > 0 && rayon::current_num_threads() > 1 {
        let chunk = (rows.len() / (rayon::current_num_threads() * 2)).max(4096);
        return match width {
            1 => sum_rows_par_const::<1>(rows, chunk),
            2 => sum_rows_par_const::<2>(rows, chunk),
            3 => sum_rows_par_const::<3>(rows, chunk),
            _ => rows
                .par_chunks(chunk)
                .map(|ch| sum_rows_serial(ch, width))
                .reduce(
                    || vec![0.0; width],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b) {
                            *x += y;
                        }
                        a
                    },
                ),
        };
    }
    sum_rows_serial(rows, width)
}

fn gather_sum(
    intervals: &[std::ops::Range<usize>],
    values: &[Vec<f64>],
    width: usize,
    allow_parallel: bool,
) -> Vec<Vec<f64>> {
    intervals
        .iter()
        .map(|range| sum_rows_slice(&values[range.clone()], width, allow_parallel))
        .collect()
}

fn gather_sum_obs_by_curve(
    indices: &[usize],
    curve_ranges: &[std::ops::Range<usize>],
    sizes: &[usize],
    values: &[Vec<f64>],
    width: usize,
) -> Vec<Vec<f64>> {
    let mut out = Vec::with_capacity(indices.len());
    let mut pos = 0usize;
    for (range, &count) in curve_ranges.iter().zip(sizes) {
        let mut prev = range.start;
        for &idx in &indices[pos..pos + count] {
            out.push(sum_rows_serial(&values[prev..=idx], width));
            prev = idx + 1;
        }
        pos += count;
    }
    out
}

fn build_summary_result(
    fit: &SurvfitAJResult,
    time: Vec<f64>,
    n_risk: Vec<Vec<f64>>,
    n_event: Vec<Vec<f64>>,
    n_censor: Vec<Vec<f64>>,
    n_enter: Option<Vec<Vec<f64>>>,
    n_transition: Vec<Vec<f64>>,
    pstate: Vec<Vec<f64>>,
    cumhaz: Vec<Vec<f64>>,
    std_err: Option<Vec<Vec<f64>>>,
    std_chaz: Option<Vec<Vec<f64>>>,
    std_auc: Option<Vec<Vec<f64>>>,
    lower: Option<Vec<Vec<f64>>>,
    upper: Option<Vec<Vec<f64>>>,
    sizes: Vec<usize>,
) -> SurvfitAJResult {
    SurvfitAJResult {
        n: fit.n.clone(),
        time,
        n_risk,
        n_event,
        n_censor,
        n_enter,
        n_transition,
        counts: None,
        pstate,
        cumhaz,
        std_err,
        std_chaz,
        std_auc,
        se0: fit.se0.clone(),
        lower,
        upper,
        p0: fit.p0.clone(),
        strata: fit.strata.as_ref().map(|_| sizes),
        strata_codes: fit.strata_codes.clone(),
        n_id: fit.n_id.clone(),
        states: fit.states.clone(),
        transitions: fit.transitions.clone(),
        hazard_from: fit.hazard_from.clone(),
        hazard_to: fit.hazard_to.clone(),
        logse: fit.logse,
        conf_int: fit.conf_int,
        conf_type: fit.conf_type.clone(),
        type_: fit.type_.clone(),
        t0: fit.t0,
        start_time: fit.start_time,
        influence_pstate: None,
    }
}

#[cfg(feature = "python")]
pub(crate) fn summary_rows(
    fit: &SurvfitAJResult,
    times: Option<&[f64]>,
    censored: bool,
    extend: bool,
) -> SurvivalResult<Vec<i64>> {
    let requested = summary_times(times)?;
    Ok(summary_index(fit, requested.as_deref(), censored, extend)
        .selection
        .into_iter()
        .map(|row| match row {
            SummaryRow::Observed(i) => i as i64,
            SummaryRow::Initial(curve) => -1 - curve as i64,
        })
        .collect())
}

pub fn summary_survfit_aj(
    fit: &SurvfitAJResult,
    times: Option<&[f64]>,
    censored: bool,
    extend: bool,
) -> SurvivalResult<SurvfitAJResult> {
    summary_survfit_aj_with_counts(fit, times, censored, extend, true)
}

pub fn summary_survfit_aj_with_counts(
    fit: &SurvfitAJResult,
    times: Option<&[f64]>,
    censored: bool,
    extend: bool,
    dosum: bool,
) -> SurvivalResult<SurvfitAJResult> {
    let requested = summary_times(times)?;
    let ns = fit.states.len();
    let nh = fit.hazard_from.len();

    if requested.is_none() {
        if censored {
            let sizes: Vec<usize> = fit.curve_ranges().into_iter().map(|r| r.len()).collect();
            return Ok(build_summary_result(
                fit,
                fit.time.clone(),
                fit.n_risk.clone(),
                fit.n_event.clone(),
                fit.n_censor.clone(),
                fit.n_enter.clone(),
                fit.n_transition.clone(),
                fit.pstate.clone(),
                fit.cumhaz.clone(),
                fit.std_err.clone(),
                fit.std_chaz.clone(),
                fit.std_auc.clone(),
                fit.lower.clone(),
                fit.upper.clone(),
                sizes,
            ));
        }
        let ranges = fit.curve_ranges();
        let n_total = fit.time.len();
        let has_ev = |ev: &[f64]| match ns {
            2 => ev[0] > 0.0 || ev[1] > 0.0,
            3 => ev[0] > 0.0 || ev[1] > 0.0 || ev[2] > 0.0,
            _ => ev.iter().any(|&v| v > 0.0),
        };
        let (obs_indices, output_times, sizes) =
            if n_total >= 32_768 && ranges.len() == 1 && rayon::current_num_threads() > 1 {
                let range = &ranges[0];
                let chunk = (range.len() / (rayon::current_num_threads() * 2)).max(4096);
                let parts: Vec<(Vec<usize>, Vec<f64>)> = fit.n_event[range.clone()]
                    .par_chunks(chunk)
                    .enumerate()
                    .map(|(c, ev_chunk)| {
                        let base = range.start + c * chunk;
                        let mut idxs = Vec::with_capacity(ev_chunk.len() / 2);
                        let mut ts = Vec::with_capacity(ev_chunk.len() / 2);
                        for (k, ev) in ev_chunk.iter().enumerate() {
                            if has_ev(ev) {
                                let i = base + k;
                                idxs.push(i);
                                ts.push(fit.time[i]);
                            }
                        }
                        (idxs, ts)
                    })
                    .collect();
                let count: usize = parts.iter().map(|(i, _)| i.len()).sum();
                let mut obs_indices = Vec::with_capacity(count);
                let mut output_times = Vec::with_capacity(count);
                for (idxs, ts) in parts {
                    obs_indices.extend_from_slice(&idxs);
                    output_times.extend_from_slice(&ts);
                }
                (obs_indices, output_times, vec![count])
            } else {
                let mut obs_indices = Vec::with_capacity((n_total / 2).max(16));
                let mut output_times = Vec::with_capacity((n_total / 2).max(16));
                let mut sizes = Vec::with_capacity(ranges.len());
                for range in &ranges {
                    let before = obs_indices.len();
                    for i in range.clone() {
                        if has_ev(&fit.n_event[i]) {
                            obs_indices.push(i);
                            output_times.push(fit.time[i]);
                        }
                    }
                    sizes.push(obs_indices.len() - before);
                }
                (obs_indices, output_times, sizes)
            };

        let pick = |v: &[Vec<f64>], w: usize| gather_pick_obs(&obs_indices, v, w);
        let sum_c =
            |v: &[Vec<f64>], w: usize| gather_sum_obs_by_curve(&obs_indices, &ranges, &sizes, v, w);

        let mut n_risk = Vec::new();
        let mut n_event = Vec::new();
        let mut n_censor = Vec::new();
        let mut n_enter = None;
        let mut n_transition = Vec::new();
        let mut pstate = Vec::new();
        let mut cumhaz = Vec::new();
        let mut std_err = None;
        let mut std_chaz = None;
        let mut std_auc = None;
        let mut lower = None;
        let mut upper = None;

        if obs_indices.len() >= 4096 && rayon::current_num_threads() > 1 {
            rayon::scope(|s| {
                s.spawn(|_| n_risk = pick(&fit.n_risk, ns));
                s.spawn(|_| n_event = pick(&fit.n_event, ns));
                s.spawn(|_| n_censor = sum_c(&fit.n_censor, ns));
                if let Some(v) = fit.n_enter.as_deref() {
                    s.spawn(|_| n_enter = Some(sum_c(v, ns)));
                }
                s.spawn(|_| n_transition = sum_c(&fit.n_transition, nh));
                s.spawn(|_| pstate = pick(&fit.pstate, ns));
                s.spawn(|_| cumhaz = pick(&fit.cumhaz, nh));
                if let Some(v) = fit.std_err.as_deref() {
                    s.spawn(|_| std_err = Some(pick(v, ns)));
                }
                if let Some(v) = fit.std_chaz.as_deref() {
                    s.spawn(|_| std_chaz = Some(pick(v, nh)));
                }
                if let Some(v) = fit.std_auc.as_deref() {
                    s.spawn(|_| std_auc = Some(pick(v, ns)));
                }
                if let Some(v) = fit.lower.as_deref() {
                    s.spawn(|_| lower = Some(pick(v, ns)));
                }
                if let Some(v) = fit.upper.as_deref() {
                    s.spawn(|_| upper = Some(pick(v, ns)));
                }
            });
        } else {
            n_risk = pick(&fit.n_risk, ns);
            n_event = pick(&fit.n_event, ns);
            n_censor = sum_c(&fit.n_censor, ns);
            n_enter = fit.n_enter.as_deref().map(|v| sum_c(v, ns));
            n_transition = sum_c(&fit.n_transition, nh);
            pstate = pick(&fit.pstate, ns);
            cumhaz = pick(&fit.cumhaz, nh);
            std_err = fit.std_err.as_deref().map(|v| pick(v, ns));
            std_chaz = fit.std_chaz.as_deref().map(|v| pick(v, nh));
            std_auc = fit.std_auc.as_deref().map(|v| pick(v, ns));
            lower = fit.lower.as_deref().map(|v| pick(v, ns));
            upper = fit.upper.as_deref().map(|v| pick(v, ns));
        }

        return Ok(build_summary_result(
            fit,
            output_times,
            n_risk,
            n_event,
            n_censor,
            n_enter,
            n_transition,
            pstate,
            cumhaz,
            std_err,
            std_chaz,
            std_auc,
            lower,
            upper,
            sizes,
        ));
    }

    let SummaryIndex {
        selection,
        risk_selection,
        intervals,
        output_times,
        sizes,
    } = summary_index(fit, requested.as_deref(), censored, extend);
    let par_sum = dosum
        && fit.time.len() >= 16_384
        && selection.len() <= 256
        && rayon::current_num_threads() > 1;
    let do_counts = |values: &[Vec<f64>], width: usize, inner_par: bool| {
        if dosum {
            gather_sum(&intervals, values, width, inner_par)
        } else {
            gather_pick(&selection, values, width)
        }
    };

    let n_risk: Vec<Vec<f64>> = risk_selection
        .iter()
        .map(|&idx| idx.map_or_else(|| vec![0.0; ns], |i| fit.n_risk[i].clone()))
        .collect();
    let pstate: Vec<Vec<f64>> = selection
        .iter()
        .map(|&row| match row {
            SummaryRow::Observed(i) => fit.pstate[i].clone(),
            SummaryRow::Initial(curve) => fit.p0[curve].clone(),
        })
        .collect();
    let (n_event, n_censor, n_enter, n_transition) = if par_sum {
        let (mut ev, mut ce, mut en, mut tr) = (Vec::new(), Vec::new(), None, Vec::new());
        rayon::scope(|s| {
            s.spawn(|_| ev = do_counts(&fit.n_event, ns, true));
            s.spawn(|_| ce = do_counts(&fit.n_censor, ns, true));
            if let Some(values) = fit.n_enter.as_deref() {
                s.spawn(|_| en = Some(do_counts(values, ns, true)));
            }
            s.spawn(|_| tr = do_counts(&fit.n_transition, nh, true));
        });
        (ev, ce, en, tr)
    } else {
        (
            do_counts(&fit.n_event, ns, false),
            do_counts(&fit.n_censor, ns, false),
            fit.n_enter
                .as_deref()
                .map(|values| do_counts(values, ns, false)),
            do_counts(&fit.n_transition, nh, false),
        )
    };
    let pick_opt = |opt: Option<&[Vec<f64>]>, w: usize| opt.map(|v| gather_pick(&selection, v, w));

    Ok(build_summary_result(
        fit,
        output_times,
        n_risk,
        n_event,
        n_censor,
        n_enter,
        n_transition,
        pstate,
        gather_pick(&selection, &fit.cumhaz, nh),
        pick_opt(fit.std_err.as_deref(), ns),
        pick_opt(fit.std_chaz.as_deref(), nh),
        pick_opt(fit.std_auc.as_deref(), ns),
        pick_opt(fit.lower.as_deref(), ns),
        pick_opt(fit.upper.as_deref(), ns),
        sizes,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surv_analysis::{SurvfitAJData, SurvfitAJOptions, survfitaj};

    fn counting_fit() -> SurvfitAJResult {
        let data = SurvfitAJData::try_new(
            Some(vec![0., 1., 0., 2., 0., 0., 3., 0.]),
            vec![1., 4., 2., 5., 3., 6., 6., 7.],
            vec![1, 2, 1, 0, 2, 0, 1, 0],
            vec!["a".into(), "b".into()],
            None,
            Some(vec![0, 0, 1, 1, 0, 1, 0, 1]),
            Some(vec![1, 1, 2, 2, 3, 4, 5, 6]),
            Some(
                [
                    "healthy", "a", "healthy", "a", "healthy", "healthy", "healthy", "healthy",
                ]
                .map(String::from)
                .to_vec(),
            ),
            None,
            None,
        )
        .unwrap();
        survfitaj(
            &data,
            &SurvfitAJOptions {
                entry: true,
                ..Default::default()
            },
        )
        .unwrap()
    }

    fn rows<const N: usize>(values: [[f64; 3]; N]) -> Vec<Vec<f64>> {
        values.map(Vec::from).to_vec()
    }

    #[test]
    fn requested_multistate_counts_sample_preceding_rows_when_dosum_is_false() {
        let fit = counting_fit();
        let out =
            summary_survfit_aj_with_counts(&fit, Some(&[0., 2., 6., 8., 2.]), false, true, false)
                .unwrap();
        assert_eq!(out.time, vec![0., 2., 6., 8., 0., 2., 6., 8.]);
        assert_eq!(out.strata, Some(vec![4, 4]));
        assert_eq!(
            out.n_risk,
            rows([
                [0., 0., 0.],
                [1., 1., 0.],
                [1., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [3., 0., 0.],
                [2., 0., 0.],
                [0., 0., 0.],
            ])
        );
        assert_eq!(
            out.n_event,
            rows([
                [0., 0., 0.],
                [0., 1., 0.],
                [0., 1., 0.],
                [0., 1., 0.],
                [0., 0., 0.],
                [0., 1., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
            ])
        );
        assert_eq!(
            out.n_censor,
            rows([
                [0., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [1., 0., 0.],
                [1., 0., 0.],
            ])
        );
        assert_eq!(
            out.n_enter,
            Some(rows([
                [2., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [3., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
            ]))
        );
        assert_eq!(
            out.n_transition,
            rows([
                [0., 0., 0.],
                [1., 0., 0.],
                [1., 0., 0.],
                [1., 0., 0.],
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
            ])
        );
        let accumulated =
            summary_survfit_aj(&fit, Some(&[0., 2., 6., 8., 2.]), false, true).unwrap();
        assert_eq!(out.pstate, accumulated.pstate);
        assert_eq!(out.cumhaz, accumulated.cumhaz);
        assert_eq!(out.std_err, accumulated.std_err);
        assert_eq!(out.lower, accumulated.lower);
        assert_eq!(out.upper, accumulated.upper);
    }

    #[test]
    fn requested_multistate_counts_accumulate_by_default() {
        let fit = counting_fit();
        let out = summary_survfit_aj(&fit, Some(&[0., 2., 6., 8.]), false, true).unwrap();
        assert_eq!(
            out.n_event,
            rows([
                [0., 0., 0.],
                [0., 1., 0.],
                [0., 1., 2.],
                [0., 0., 0.],
                [0., 0., 0.],
                [0., 1., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
            ])
        );
        assert_eq!(
            out.n_censor,
            rows([
                [0., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [1., 1., 0.],
                [1., 0., 0.],
            ])
        );
        assert_eq!(
            out.n_enter,
            Some(rows([
                [2., 0., 0.],
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 0., 0.],
                [3., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
            ]))
        );
        assert_eq!(
            out.n_transition,
            rows([
                [0., 0., 0.],
                [1., 0., 0.],
                [1., 1., 1.],
                [0., 0., 0.],
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
            ])
        );
    }

    #[test]
    fn dosum_does_not_change_multistate_summaries_without_requested_times() {
        let fit = counting_fit();
        for censored in [false, true] {
            let accumulated = summary_survfit_aj(&fit, None, censored, false).unwrap();
            let sampled =
                summary_survfit_aj_with_counts(&fit, None, censored, false, false).unwrap();
            assert_eq!(sampled.time, accumulated.time);
            assert_eq!(sampled.n_event, accumulated.n_event);
            assert_eq!(sampled.n_censor, accumulated.n_censor);
            assert_eq!(sampled.n_enter, accumulated.n_enter);
            assert_eq!(sampled.n_transition, accumulated.n_transition);
        }
    }

    #[test]
    fn requested_summaries_match_explicit_origins_without_changing_the_fit() {
        let data = SurvfitAJData::try_new(
            None,
            vec![1., 2., 3., 4., 5., 6., 7., 8.],
            vec![1, 0, 2, 0, 2, 1, 0, 0],
            vec!["a".into(), "b".into()],
            Some(vec![0.5, 1., 2., 1., 1.5, 1., 0.5, 1.]),
            Some(vec![-2, 7, -2, 7, -2, 7, -2, 7]),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        for se_fit in [false, true] {
            let fit = survfitaj(
                &data,
                &SurvfitAJOptions {
                    start_time: Some(0.5),
                    se_fit,
                    influence: se_fit,
                    ..Default::default()
                },
            )
            .unwrap();
            let selected = fit.select_curves(&[1, 0, 1]).unwrap();
            for source in [&fit, &selected, &fit.select_states(&[2, 0]).unwrap()] {
                let original = source.clone();
                let with_origin = survfit0_aj(source);
                for extend in [false, true] {
                    for dosum in [false, true] {
                        let times = [9., 0., 0.5, 1., 2.5, 7., 9.];
                        let summary = summary_survfit_aj_with_counts(
                            source,
                            Some(&times),
                            false,
                            extend,
                            dosum,
                        )
                        .unwrap();
                        let explicit = summary_survfit_aj_with_counts(
                            &with_origin,
                            Some(&times),
                            false,
                            extend,
                            dosum,
                        )
                        .unwrap();
                        assert_eq!(summary, explicit);
                        assert!(summary.influence_pstate.is_none());
                        assert!(summary.counts.is_none());
                        assert_eq!(*source, original);
                    }
                }
            }
        }
    }

    #[test]
    fn requested_summaries_of_empty_curves_keep_the_initial_state_and_dimensions() {
        let data = SurvfitAJData::try_new(
            None,
            vec![1., 2.],
            vec![0, 0],
            vec!["a".into()],
            None,
            Some(vec![0, 1]),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let fit = survfitaj(&data, &SurvfitAJOptions::default()).unwrap();
        let empty = summary_survfit_aj(&fit, None, false, false).unwrap();
        assert!(empty.time.is_empty());
        assert_eq!(empty.strata, Some(vec![0, 0]));
        for extend in [false, true] {
            for dosum in [false, true] {
                let times = [-1., 0., 1.];
                let summary =
                    summary_survfit_aj_with_counts(&empty, Some(&times), false, extend, dosum)
                        .unwrap();
                let explicit = summary_survfit_aj_with_counts(
                    &survfit0_aj(&empty),
                    Some(&times),
                    false,
                    extend,
                    dosum,
                )
                .unwrap();
                assert_eq!(summary, explicit);
                for state in &summary.pstate {
                    assert_eq!(state, &empty.p0[0]);
                }
                assert!(summary.n_risk.iter().all(|row| row == &[0., 0.]));
                assert!(summary.n_event.iter().all(|row| row == &[0., 0.]));
            }
        }
    }
}
