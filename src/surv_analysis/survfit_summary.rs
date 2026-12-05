use super::survfitaj::{SurvfitAJCounts, SurvfitAJResult};
use super::survfitkm::{SurvfitCounts, SurvfitInfluence, SurvfitKMResult};
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::FloatVec;
use crate::internal::step::find_interval;
use crate::internal::validation::validate_no_nan;
use ndarray::{Array2, ShapeBuilder};
use pyo3::prelude::*;
use std::sync::Arc;

fn r_tolerance() -> f64 {
    f64::EPSILON.sqrt()
}

pub fn survfit0(fit: &SurvfitKMResult) -> SurvfitKMResult {
    survfit0_with(fit, true)
}

pub(crate) fn survfit0_with(fit: &SurvfitKMResult, keep_influence: bool) -> SurvfitKMResult {
    let t0 = fit.t0;
    let ranges = fit.curve_ranges();
    let inserts: Vec<bool> = ranges
        .iter()
        .map(|range| range.is_empty() || fit.time[range.start] != t0)
        .collect();
    if inserts.iter().all(|&insert| !insert) {
        return if keep_influence {
            fit.clone()
        } else {
            fit.clone_without_influence()
        };
    }
    let n_new: usize = fit.time.len() + inserts.iter().filter(|&&insert| insert).count();
    let addto = |values: &[f64], zero: f64, first: bool| -> Vec<f64> {
        let mut out = Vec::with_capacity(n_new);
        for (range, &insert) in ranges.iter().zip(&inserts) {
            if insert {
                out.push(if first {
                    values[range.clone()].first().copied().unwrap_or(zero)
                } else {
                    zero
                });
            }
            out.extend_from_slice(&values[range.clone()]);
        }
        out
    };
    let add_option = |values: &Option<Vec<f64>>, zero: f64| -> Option<Vec<f64>> {
        values.as_ref().map(|values| addto(values, zero, false))
    };
    let add_influence = |list: &Option<Vec<SurvfitInfluence>>| -> Option<Vec<SurvfitInfluence>> {
        let list = list.as_ref().filter(|_| keep_influence)?;
        let with_zero_column = |influence: &SurvfitInfluence| {
            let (nid, ntime) = influence.values.dim();
            let mut values = Vec::with_capacity(nid * (ntime + 1));
            values.resize(nid, 0.0);
            values.extend(influence.values.t().iter());
            SurvfitInfluence {
                cluster: influence.cluster.clone(),
                values: Arc::new(
                    Array2::from_shape_vec((nid, ntime + 1).f(), values)
                        .expect("one column of nid values per time"),
                ),
            }
        };
        Some(
            list.iter()
                .zip(&inserts)
                .map(|(influence, &insert)| {
                    if insert {
                        with_zero_column(influence)
                    } else {
                        influence.clone()
                    }
                })
                .collect(),
        )
    };
    SurvfitKMResult {
        n: fit.n.clone(),
        time: addto(&fit.time, t0, false),
        n_risk: addto(&fit.n_risk, 0.0, true),
        n_event: addto(&fit.n_event, 0.0, false),
        n_censor: addto(&fit.n_censor, 0.0, false),
        n_enter: add_option(&fit.n_enter, 0.0),
        counts: fit.counts.as_ref().map(|counts| SurvfitCounts {
            n_risk: addto(&counts.n_risk, 0.0, true),
            n_event: addto(&counts.n_event, 0.0, false),
            n_censor: addto(&counts.n_censor, 0.0, false),
            n_enter: add_option(&counts.n_enter, 0.0),
        }),
        surv: addto(&fit.surv, 1.0, false),
        std_err: add_option(&fit.std_err, 0.0),
        cumhaz: addto(&fit.cumhaz, 0.0, false),
        std_chaz: add_option(&fit.std_chaz, 0.0),
        lower: add_option(&fit.lower, 1.0),
        upper: add_option(&fit.upper, 1.0),
        strata: fit.strata.as_ref().map(|strata| {
            strata
                .iter()
                .zip(&inserts)
                .map(|(&count, &insert)| count + usize::from(insert))
                .collect()
        }),
        strata_codes: fit.strata_codes.clone(),
        n_id: fit.n_id.clone(),
        logse: fit.logse,
        conf_int: fit.conf_int,
        conf_type: fit.conf_type.clone(),
        conf_lower: fit.conf_lower.clone(),
        type_: fit.type_.clone(),
        t0,
        influence_surv: add_influence(&fit.influence_surv),
        influence_chaz: add_influence(&fit.influence_chaz),
    }
}

pub(crate) fn survfit0_aj_rows(fit: &SurvfitAJResult) -> Vec<i64> {
    let mut rows = Vec::with_capacity(fit.time.len() + fit.n_curves());
    for (curve, range) in fit.curve_ranges().into_iter().enumerate() {
        if range.is_empty() || fit.time[range.start] != fit.t0 {
            rows.push(-1 - curve as i64);
        }
        rows.extend(range.map(|i| i as i64));
    }
    rows
}

pub fn survfit0_aj(fit: &SurvfitAJResult) -> SurvfitAJResult {
    let t0 = fit.t0;
    let rows = survfit0_aj_rows(fit);
    if rows.len() == fit.time.len() {
        return fit.clone();
    }
    let ranges = fit.curve_ranges();
    let addrows = |values: &[Vec<f64>], row: &dyn Fn(usize) -> Vec<f64>| -> Vec<Vec<f64>> {
        rows.iter()
            .map(|&r| match usize::try_from(r) {
                Ok(r) => values[r].clone(),
                Err(_) => row((-1 - r) as usize),
            })
            .collect()
    };
    let nstate = fit.states.len();
    let nhaz = fit.hazard_from.len();
    let zeros_state = |_: usize| vec![0.0; nstate];
    let zeros_haz = |_: usize| vec![0.0; nhaz];
    let first_risk = |curve: usize| {
        let range = &ranges[curve];
        if range.is_empty() {
            vec![0.0; nstate]
        } else {
            fit.n_risk[range.start].clone()
        }
    };
    let add_option = |values: &Option<Vec<Vec<f64>>>, row: &dyn Fn(usize) -> Vec<f64>| {
        values.as_ref().map(|values| addrows(values, row))
    };
    let time: Vec<f64> = rows
        .iter()
        .map(|&r| usize::try_from(r).map_or(t0, |r| fit.time[r]))
        .collect();
    SurvfitAJResult {
        n: fit.n.clone(),
        time,
        n_risk: addrows(&fit.n_risk, &first_risk),
        n_event: addrows(&fit.n_event, &zeros_state),
        n_censor: addrows(&fit.n_censor, &zeros_state),
        n_enter: add_option(&fit.n_enter, &zeros_state),
        n_transition: addrows(&fit.n_transition, &zeros_haz),
        counts: fit.counts.as_ref().map(|counts| SurvfitAJCounts {
            n_risk: addrows(&counts.n_risk, &|curve| {
                let range = &ranges[curve];
                if range.is_empty() {
                    vec![0.0; nstate]
                } else {
                    counts.n_risk[range.start].clone()
                }
            }),
            n_transition: addrows(&counts.n_transition, &zeros_haz),
            n_censor: addrows(&counts.n_censor, &zeros_state),
            n_enter: add_option(&counts.n_enter, &zeros_state),
        }),
        pstate: addrows(&fit.pstate, &|curve| fit.p0[curve].clone()),
        cumhaz: addrows(&fit.cumhaz, &zeros_haz),
        std_err: add_option(&fit.std_err, &zeros_state),
        std_chaz: add_option(&fit.std_chaz, &zeros_haz),
        std_auc: add_option(&fit.std_auc, &zeros_state),
        se0: fit.se0.clone(),
        lower: add_option(&fit.lower, &zeros_state),
        upper: add_option(&fit.upper, &zeros_state),
        p0: fit.p0.clone(),
        strata: fit.strata.as_ref().map(|strata| {
            let mut sizes = strata.clone();
            for &r in rows.iter().filter(|&&r| r < 0) {
                sizes[(-1 - r) as usize] += 1;
            }
            sizes
        }),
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
        t0,
        start_time: fit.start_time,
        influence_pstate: fit.influence_pstate.clone(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RmeanOption {
    None,
    Common,
    Individual,
    At(f64),
}

impl RmeanOption {
    pub fn parse(value: &str) -> SurvivalResult<Self> {
        match value.to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "common" => Ok(Self::Common),
            "individual" => Ok(Self::Individual),
            other => other
                .parse::<f64>()
                .map(Self::At)
                .map_err(|_| SurvivalError::invalid_input("Invalid value for rmean option")),
        }
    }
}

#[doc = " The per-curve table of `survmean` (`summary(fit)$table`).  Every vector"]
#[doc = " has one entry per curve; `rmean`/`se_rmean` are absent for"]
#[doc = " `RmeanOption::None` and the median limits are absent when the fit has no"]
#[doc = " confidence limits."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SurvmeanTable {
    #[pyo3(get)]
    pub records: Vec<f64>,
    #[doc = " `n.max`, or `n.id` when subjects were identified."]
    #[pyo3(get)]
    pub n_max: Vec<f64>,
    #[pyo3(get)]
    pub n_start: Vec<f64>,
    #[pyo3(get)]
    pub events: Vec<f64>,
    #[pyo3(get)]
    pub rmean: Option<Vec<f64>>,
    #[pyo3(get)]
    pub se_rmean: Option<Vec<f64>>,
    #[pyo3(get)]
    pub median: Vec<f64>,
    #[pyo3(get)]
    pub lower: Option<Vec<f64>>,
    #[pyo3(get)]
    pub upper: Option<Vec<f64>>,
    #[doc = " The truncation time of each curve's restricted mean (`NaN` without)."]
    #[pyo3(get)]
    pub end_time: Vec<f64>,
}

fn minmin(y: &[f64], x: &[f64], scale: f64) -> f64 {
    let tolerance = r_tolerance();
    let Some(first) = y.iter().position(|&value| value < 0.5 + tolerance) else {
        return f64::NAN;
    };
    if (y[first] - 0.5).abs() < tolerance
        && let Some(below) = y[first..].iter().position(|&value| value < y[first])
    {
        return (x[first] / scale + x[first + below] / scale) / 2.0;
    }
    x[first] / scale
}

#[allow(clippy::too_many_arguments)]
fn survmean_row(
    nused: f64,
    time: &[f64],
    surv: &[f64],
    n_risk: &[f64],
    n_event: &[f64],
    limits: Option<(&[f64], &[f64])>,
    scale: f64,
    start_time: f64,
    end_time: f64,
    nid: Option<f64>,
) -> [f64; 9] {
    let (mean, varmean) = if end_time.is_nan() {
        (0.0, 0.0)
    } else {
        let hh = |i: usize| -> f64 {
            if n_risk[i] - n_event[i] == 0.0 {
                0.0
            } else {
                n_event[i] / (n_risk[i] * (n_risk[i] - n_event[i]))
            }
        };
        let keep = time.partition_point(|&t| t / scale <= end_time);
        let rectangle = |i: usize| {
            let current = if i == keep { end_time } else { time[i] / scale };
            let previous = if i == 0 {
                start_time
            } else {
                time[i - 1] / scale
            };
            let height = if i == 0 { 1.0 } else { surv[i - 1] };
            (current - previous) * height
        };
        let mean: f64 = (0..=keep).map(rectangle).sum();
        let mut varmean = 0.0;
        let mut tail = 0.0;
        for i in (1..=keep).rev() {
            tail += rectangle(i);
            varmean += tail * tail * hh(i - 1);
        }
        (mean, varmean)
    };
    let maxn = nid.unwrap_or_else(|| n_risk.iter().copied().fold(f64::NAN, f64::max));
    let med = minmin(surv, time, scale);
    let (lower, upper) = match limits {
        Some((lower, upper)) => (minmin(lower, time, scale), minmin(upper, time, scale)),
        None => (0.0, 0.0),
    };
    [
        nused,
        maxn,
        n_risk.first().copied().unwrap_or(f64::NAN),
        n_event.iter().sum(),
        mean,
        varmean.sqrt(),
        med,
        lower,
        upper,
    ]
}

pub fn survmean(
    fit: &SurvfitKMResult,
    scale: f64,
    rmean: RmeanOption,
) -> SurvivalResult<SurvmeanTable> {
    if !(scale.is_finite() && scale > 0.0) {
        return Err(SurvivalError::invalid_input(
            "scale must be a positive number",
        ));
    }
    if let RmeanOption::At(value) = rmean {
        if !value.is_finite() {
            return Err(SurvivalError::invalid_input(
                "Invalid value for rmean option",
            ));
        }
        let smallest = fit.time.iter().copied().fold(f64::INFINITY, f64::min);
        if value < smallest {
            return Err(SurvivalError::invalid_input(
                "Truncation point for the mean time in state is < smallest survival",
            ));
        }
    }
    let start_time = fit.t0;
    let ranges = fit.curve_ranges();
    let last_time: Vec<f64> = ranges
        .iter()
        .map(|range| {
            fit.time[..range.end]
                .last()
                .map_or(f64::NAN, |time| time / scale)
        })
        .collect();
    let end_time: Vec<f64> = match rmean {
        RmeanOption::None => vec![f64::NAN; ranges.len()],
        RmeanOption::At(value) => vec![value / scale; ranges.len()],
        RmeanOption::Common => {
            let common = last_time.iter().copied().fold(f64::NAN, f64::max);
            vec![common; ranges.len()]
        }
        RmeanOption::Individual => last_time,
    };
    let n_curves = ranges.len();
    let mut table = SurvmeanTable {
        records: Vec::with_capacity(n_curves),
        n_max: Vec::with_capacity(n_curves),
        n_start: Vec::with_capacity(n_curves),
        events: Vec::with_capacity(n_curves),
        rmean: (rmean != RmeanOption::None).then(|| Vec::with_capacity(n_curves)),
        se_rmean: (rmean != RmeanOption::None).then(|| Vec::with_capacity(n_curves)),
        median: Vec::with_capacity(n_curves),
        lower: fit.lower.as_ref().map(|_| Vec::with_capacity(n_curves)),
        upper: fit.upper.as_ref().map(|_| Vec::with_capacity(n_curves)),
        end_time: end_time.clone(),
    };
    for (curve, range) in ranges.iter().enumerate() {
        let limits = match (&fit.lower, &fit.upper) {
            (Some(lower), Some(upper)) => Some((&lower[range.clone()], &upper[range.clone()])),
            _ => None,
        };
        let row = survmean_row(
            fit.n[curve] as f64,
            &fit.time[range.clone()],
            &fit.surv[range.clone()],
            &fit.n_risk[range.clone()],
            &fit.n_event[range.clone()],
            limits,
            scale,
            start_time,
            end_time[curve],
            fit.n_id.as_ref().map(|n_id| n_id[curve] as f64),
        );
        table.records.push(row[0]);
        table.n_max.push(row[1]);
        table.n_start.push(row[2]);
        table.events.push(row[3]);
        if let (Some(rmean), Some(se_rmean)) = (&mut table.rmean, &mut table.se_rmean) {
            rmean.push(row[4]);
            se_rmean.push(row[5]);
        }
        table.median.push(row[6]);
        if let (Some(lower), Some(upper)) = (&mut table.lower, &mut table.upper) {
            lower.push(row[7]);
            upper.push(row[8]);
        }
    }
    Ok(table)
}

pub fn summary_survfit(fit: &SurvfitKMResult, censored: bool) -> SurvfitKMResult {
    let mut out = fit.clone_without_influence();
    if !censored {
        let ranges = fit.curve_ranges();
        let keep: Vec<usize> = (0..fit.time.len())
            .filter(|&i| fit.n_event[i] > 0.0)
            .collect();
        let kept_ranges: Vec<std::ops::Range<usize>> = ranges
            .iter()
            .map(|range| {
                keep.partition_point(|&i| i < range.start)..keep.partition_point(|&i| i < range.end)
            })
            .collect();
        let pick = |values: &[f64]| -> Vec<f64> { keep.iter().map(|&i| values[i]).collect() };
        let delta = |values: &[f64]| -> Vec<f64> {
            let mut out = Vec::with_capacity(keep.len());
            for (range, kept) in ranges.iter().zip(&kept_ranges) {
                let mut next = range.start;
                for &i in &keep[kept.clone()] {
                    out.push(values[next..=i].iter().sum());
                    next = i + 1;
                }
            }
            out
        };
        out.time = pick(&fit.time);
        out.n_risk = pick(&fit.n_risk);
        out.n_event = pick(&fit.n_event);
        out.surv = pick(&fit.surv);
        out.cumhaz = pick(&fit.cumhaz);
        out.std_err = fit.std_err.as_deref().map(pick);
        out.std_chaz = fit.std_chaz.as_deref().map(pick);
        out.lower = fit.lower.as_deref().map(pick);
        out.upper = fit.upper.as_deref().map(pick);
        out.n_censor = delta(&fit.n_censor);
        out.n_enter = fit.n_enter.as_deref().map(delta);
        out.counts = fit.counts.as_ref().map(|counts| SurvfitCounts {
            n_risk: pick(&counts.n_risk),
            n_event: pick(&counts.n_event),
            n_censor: delta(&counts.n_censor),
            n_enter: counts.n_enter.as_deref().map(delta),
        });
        out.strata = fit
            .strata
            .as_ref()
            .map(|_| kept_ranges.iter().map(ExactSizeIterator::len).collect());
    }
    out.std_err = out.std_err_surv_scale();
    out.logse = false;
    out
}

pub fn summary_survfit_times(
    fit: &SurvfitKMResult,
    times: &[f64],
    extend: bool,
) -> SurvivalResult<SurvfitKMResult> {
    summary_survfit_times_with_counts(fit, times, extend, None)
}

pub fn summary_survfit_times_with_counts(
    fit: &SurvfitKMResult,
    times: &[f64],
    extend: bool,
    dosum: Option<bool>,
) -> SurvivalResult<SurvfitKMResult> {
    if times.is_empty() {
        return Err(SurvivalError::invalid_input("no values in times vector"));
    }
    validate_no_nan(times, "times")?;
    let increasing = times.windows(2).all(|pair| pair[1] > pair[0]);
    let dosum = dosum.unwrap_or(increasing);
    if dosum && !increasing {
        return Err(SurvivalError::invalid_input(
            "dosum=TRUE requires the times to be increasing",
        ));
    }
    let ordered = increasing || times.windows(2).all(|pair| pair[1] >= pair[0]);
    let ranges = fit.curve_ranges();
    let mut out = SurvfitKMResult {
        n: fit.n.clone(),
        time: Vec::new(),
        n_risk: Vec::new(),
        n_event: Vec::new(),
        n_censor: Vec::new(),
        n_enter: fit.n_enter.as_ref().map(|_| Vec::new()),
        counts: None,
        surv: Vec::new(),
        std_err: fit.std_err.as_ref().map(|_| Vec::new()),
        cumhaz: Vec::new(),
        std_chaz: fit.std_chaz.as_ref().map(|_| Vec::new()),
        lower: fit.lower.as_ref().map(|_| Vec::new()),
        upper: fit.upper.as_ref().map(|_| Vec::new()),
        strata: fit.strata.as_ref().map(|_| Vec::new()),
        strata_codes: fit.strata_codes.clone(),
        n_id: fit.n_id.clone(),
        logse: false,
        conf_int: fit.conf_int,
        conf_type: fit.conf_type.clone(),
        conf_lower: fit.conf_lower.clone(),
        type_: fit.type_.clone(),
        t0: fit.t0,
        influence_surv: None,
        influence_chaz: None,
    };
    for range in ranges {
        // Look up observed rows directly. A prepended survfit0 row has survival
        // and limits of one, zero counts and hazards, and the first risk count.
        let observed = &fit.time[range.clone()];
        let has_origin = observed.first() == Some(&fit.t0);
        if observed.first().is_some_and(|&first| first < fit.t0)
            || (has_origin && observed.get(1).is_some_and(|&second| second < fit.t0))
        {
            return Err(SurvivalError::invalid_input(
                "'vec' must be sorted non-decreasingly and not contain NAs",
            ));
        }
        let start = out.time.len();
        if extend {
            out.time.extend_from_slice(times);
        } else {
            let last = observed.last().copied().unwrap_or(fit.t0);
            out.time
                .extend(times.iter().copied().filter(|&t| t <= last));
        }
        let queries = &out.time[start..];
        let (closed, open) = summary_time_indices(observed, queries, ordered);
        let select = |out: &mut Vec<f64>, values: &[f64], initial: f64| {
            let values = &values[range.clone()];
            // R's ssub clamps an index before the first row to that row. It can
            // already contain events when the first observed time equals t0.
            let first = if has_origin { values[0] } else { initial };
            out.extend(
                closed
                    .iter()
                    .map(|&i| if i == 0 { first } else { values[i - 1] }),
            );
        };
        select(&mut out.surv, &fit.surv, 1.0);
        select(&mut out.cumhaz, &fit.cumhaz, 0.0);
        for (target, source, initial) in [
            (&mut out.std_err, &fit.std_err, 0.0),
            (&mut out.std_chaz, &fit.std_chaz, 0.0),
            (&mut out.lower, &fit.lower, 1.0),
            (&mut out.upper, &fit.upper, 1.0),
        ] {
            if let (Some(target), Some(source)) = (target, source) {
                select(target, source, initial);
            }
        }
        let risk = &fit.n_risk[range.clone()];
        out.n_risk.extend(
            open.iter()
                .map(|&i| risk.get(i - 1).copied().unwrap_or(0.0)),
        );
        let counts = |target: &mut Vec<f64>, values: &[f64]| {
            if dosum {
                let values = &values[range.clone()];
                let mut previous = 0;
                let mut total = 0.0;
                target.extend(closed.iter().map(|&i| {
                    let before = total;
                    for &value in &values[previous..i] {
                        total += value;
                    }
                    previous = i;
                    total - before
                }));
            } else {
                select(target, values, 0.0);
            }
        };
        counts(&mut out.n_event, &fit.n_event);
        counts(&mut out.n_censor, &fit.n_censor);
        if let (Some(target), Some(source)) = (&mut out.n_enter, &fit.n_enter) {
            counts(target, source);
        }
        if let Some(strata) = &mut out.strata {
            strata.push(queries.len());
        }
    }
    if fit.logse
        && let Some(std_err) = &mut out.std_err
    {
        for (se, surv) in std_err.iter_mut().zip(&out.surv) {
            *se *= surv;
        }
    }
    Ok(out)
}

fn summary_time_indices(
    observed: &[f64],
    times: &[f64],
    ordered: bool,
) -> (Vec<usize>, Vec<usize>) {
    let mut closed = Vec::with_capacity(times.len());
    let mut open = Vec::with_capacity(times.len());
    let depth = observed.len().max(2).ilog2() as usize;
    if ordered && times.len() > observed.len() / depth {
        let mut right = 0;
        let mut left = 0;
        let mut previous = None;
        for &time in times {
            if previous != Some(time) {
                while right < observed.len() && observed[right] < time {
                    right += 1;
                }
                left = right;
                while right < observed.len() && observed[right] == time {
                    right += 1;
                }
                previous = Some(time);
            }
            closed.push(right);
            open.push(left + 1);
        }
    } else {
        for &time in times {
            closed.push(find_interval(observed, time, false));
            open.push(1 + find_interval(observed, time, true));
        }
    }
    (closed, open)
}

#[doc = " Quantiles of one or more survival curves with the quantiles of the"]
#[doc = " confidence bands (`quantile.survfit`).  Rows are curves, columns"]
#[doc = " `probs`; `NaN` where the curve never reaches the probability."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SurvfitQuantiles {
    #[pyo3(get)]
    pub probs: Vec<f64>,
    #[pyo3(get)]
    pub quantile: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub lower: Option<Vec<Vec<f64>>>,
    #[pyo3(get)]
    pub upper: Option<Vec<Vec<f64>>>,
}

fn approx_constant_index(points: &[(f64, usize)], shift: f64, v: f64) -> Option<usize> {
    if v < points.first()?.0 + shift {
        return None;
    }
    let k = points.partition_point(|&(x, _)| x + shift < v);
    let &(x, index) = points.get(k)?;
    let target = x + shift;
    let mut end = k + 1;
    let mut sum = index as f64;
    while end < points.len() && points[end].0 + shift == target {
        sum += points[end].1 as f64;
        end += 1;
    }
    Some((sum / (end - k) as f64) as usize)
}

fn approximation_points(values: &[f64]) -> Vec<(f64, usize)> {
    let mut points = Vec::with_capacity(values.len());
    points.extend(
        values
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (!v.is_nan()).then_some((v, i))),
    );
    if !points.windows(2).all(|w| w[0].0 <= w[1].0) {
        points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    }
    points
}

fn findq(x: &[f64], y: &[f64], probs: &[f64], tol: f64) -> Vec<f64> {
    let ymax = y
        .iter()
        .copied()
        .filter(|v| !v.is_nan())
        .fold(f64::NAN, f64::max);
    let pmin = probs.iter().copied().fold(f64::INFINITY, f64::min);
    if ymax.is_nan() || ymax < pmin {
        return vec![f64::NAN; probs.len()];
    }
    let xmax = x[x.len() - 1];
    let mut xs = Vec::with_capacity(x.len());
    let mut ys = Vec::with_capacity(y.len());
    let monotone = y.iter().filter(|v| !v.is_nan()).is_sorted();
    let mut seen = (!monotone).then(|| std::collections::HashSet::with_capacity(y.len()));
    let mut last_finite = None;
    let mut seen_nan = false;
    for (&xi, &yi) in x.iter().zip(y) {
        let keep = if let Some(seen) = seen.as_mut() {
            let key = if yi.is_nan() {
                f64::NAN.to_bits()
            } else {
                (yi + 0.0).to_bits()
            };
            seen.insert(key)
        } else if yi.is_nan() {
            let keep = !seen_nan;
            seen_nan = true;
            keep
        } else {
            let keep = last_finite != Some(yi);
            last_finite = Some(yi);
            keep
        };
        if keep {
            xs.push(xi);
            ys.push(yi);
        }
    }
    let n = ys.len();
    let points = approximation_points(&ys);
    probs
        .iter()
        .map(|&p| {
            let indx1 = approx_constant_index(&points, tol, p);
            let indx2 = approx_constant_index(&points, -tol, p);
            let mut quant = match (indx1, indx2) {
                (Some(i1), Some(i2)) => (xs[i1] + xs[i2]) / 2.0,
                _ => f64::NAN,
            };
            if p == 0.0 {
                quant = xs[0];
            }
            if !ys[n - 1].is_nan() && (p - ys[n - 1]).abs() < tol {
                quant = indx1.map_or(f64::NAN, |i1| (xs[i1] + xmax) / 2.0);
            }
            quant
        })
        .collect()
}

pub fn quantile_survfit(
    fit: &SurvfitKMResult,
    probs: &[f64],
    conf_int: bool,
    scale: f64,
    tolerance: Option<f64>,
) -> SurvivalResult<SurvfitQuantiles> {
    quantile_survfit_from(fit, probs, conf_int, 0.0, scale, tolerance)
}

pub fn quantile_survfit_from(
    fit: &SurvfitKMResult,
    probs: &[f64],
    conf_int: bool,
    origin: f64,
    scale: f64,
    tolerance: Option<f64>,
) -> SurvivalResult<SurvfitQuantiles> {
    if probs.iter().any(|p| p.is_nan()) {
        return Err(SurvivalError::invalid_input("invalid probability"));
    }
    if probs.iter().any(|p| !(0.0..=1.0).contains(p)) {
        return Err(SurvivalError::invalid_input("Invalid probability"));
    }
    if !origin.is_finite() {
        return Err(SurvivalError::invalid_input("start time must be finite"));
    }
    let tol = tolerance.unwrap_or_else(r_tolerance);
    if tol.is_nan() {
        return Err(SurvivalError::invalid_input("tolerance must not be NaN"));
    }
    let conf_int = conf_int && fit.lower.is_some() && fit.upper.is_some();
    let xmin = origin;
    let doquant = |time: &[f64], surv: &[f64]| -> Vec<f64> {
        let mut x = Vec::with_capacity(time.len() + 1);
        x.push(xmin);
        x.extend_from_slice(time);
        let mut y = Vec::with_capacity(surv.len() + 1);
        y.push(0.0);
        y.extend(surv.iter().map(|s| 1.0 - s));
        findq(&x, &y, probs, tol)
            .into_iter()
            .map(|q| q / scale)
            .collect()
    };
    let mut out = SurvfitQuantiles {
        probs: probs.to_vec(),
        quantile: Vec::new(),
        lower: conf_int.then(Vec::new),
        upper: conf_int.then(Vec::new),
    };
    for range in fit.curve_ranges() {
        let time = &fit.time[range.clone()];
        out.quantile.push(doquant(time, &fit.surv[range.clone()]));
        if let (Some(lower), Some(upper)) = (&mut out.lower, &mut out.upper) {
            let band_lower = fit.lower.as_ref().expect("checked above");
            let band_upper = fit.upper.as_ref().expect("checked above");
            lower.push(doquant(time, &band_lower[range.clone()]));
            upper.push(doquant(time, &band_upper[range.clone()]));
        }
    }
    Ok(out)
}

#[doc = " Python binding of [`survfit0`]."]
#[cfg(feature = "python")]
#[pyfunction(name = "survfit0")]
pub(crate) fn survfit0_py(py: Python<'_>, fit: &SurvfitKMResult) -> SurvfitKMResult {
    py.detach(|| survfit0(fit))
}

#[doc = " Python binding of [`survfit0_aj`]."]
#[cfg(feature = "python")]
#[pyfunction(name = "survfit0_aj")]
pub(crate) fn survfit0_aj_py(py: Python<'_>, fit: &SurvfitAJResult) -> SurvfitAJResult {
    py.detach(|| survfit0_aj(fit))
}

#[doc = " Python binding of [`survmean`]; `rmean` is `\"none\"`, `\"common\"`,"]
#[doc = " `\"individual\"` or a number."]
#[cfg(feature = "python")]
#[pyfunction(name = "survmean")]
#[pyo3(signature = (fit, scale=1.0, rmean="common"))]
pub(crate) fn survmean_py(
    py: Python<'_>,
    fit: &SurvfitKMResult,
    scale: f64,
    rmean: &str,
) -> PyResult<SurvmeanTable> {
    let rmean = RmeanOption::parse(rmean)?;
    Ok(py.detach(|| survmean(fit, scale, rmean))?)
}

#[doc = " Python binding of [`summary_survfit`] and [`summary_survfit_times`]."]
#[cfg(feature = "python")]
#[pyfunction(name = "summary_survfit")]
#[pyo3(signature = (fit, times=None, censored=false, extend=false, dosum=None))]
pub(crate) fn summary_survfit_py(
    py: Python<'_>,
    fit: &SurvfitKMResult,
    times: Option<FloatVec>,
    censored: bool,
    extend: bool,
    dosum: Option<bool>,
) -> PyResult<SurvfitKMResult> {
    let times = times.map(FloatVec::into_inner);
    Ok(py.detach(|| match times {
        Some(times) => summary_survfit_times_with_counts(fit, &times, extend, dosum),
        None => Ok(summary_survfit(fit, censored)),
    })?)
}

#[doc = " Python binding of [`quantile_survfit_from`]; `probs` defaults to the"]
#[doc = " quartiles and `start_time` (R's `x$start.time`) to 0."]
#[cfg(feature = "python")]
#[pyfunction(name = "quantile_survfit")]
#[pyo3(signature = (fit, probs=None, conf_int=true, scale=1.0, tolerance=None, start_time=0.0))]
pub(crate) fn quantile_survfit_py(
    py: Python<'_>,
    fit: &SurvfitKMResult,
    probs: Option<FloatVec>,
    conf_int: bool,
    scale: f64,
    tolerance: Option<f64>,
    start_time: f64,
) -> PyResult<SurvfitQuantiles> {
    let probs = probs.map_or_else(|| vec![0.25, 0.5, 0.75], FloatVec::into_inner);
    Ok(py.detach(|| quantile_survfit_from(fit, &probs, conf_int, start_time, scale, tolerance))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surv_analysis::survfitkm::{
        InfluenceRequest, SurvfitKMData, SurvfitKMOptions, survfitkm,
    };
    use ndarray::array;

    fn aml_maintained() -> SurvfitKMResult {
        let time = vec![
            9.0, 13.0, 13.0, 18.0, 23.0, 28.0, 31.0, 34.0, 45.0, 48.0, 161.0,
        ];
        let status = vec![1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0];
        survfitkm(
            &SurvfitKMData::right_censored(time, status).unwrap(),
            &SurvfitKMOptions::default(),
        )
        .unwrap()
    }

    fn aml_by_x() -> SurvfitKMResult {
        let time = vec![
            9.0, 13.0, 13.0, 18.0, 23.0, 28.0, 31.0, 34.0, 45.0, 48.0, 161.0, 5.0, 5.0, 8.0, 8.0,
            12.0, 16.0, 23.0, 27.0, 30.0, 33.0, 43.0, 45.0,
        ];
        let status = vec![
            1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1,
        ];
        let strata = vec![1; 11].into_iter().chain(vec![2; 12]).collect();
        survfitkm(
            &SurvfitKMData::try_new(None, time, status, None, Some(strata), None, None).unwrap(),
            &SurvfitKMOptions::default(),
        )
        .unwrap()
    }

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs().max(1.0)
    }

    #[test]
    fn survfit0_prepends_a_time_zero_row() {
        let fit = aml_by_x();
        let fit0 = survfit0(&fit);
        assert_eq!(fit0.strata, Some(vec![11, 11]));
        assert_eq!(fit0.time[0], 0.0);
        assert_eq!(fit0.surv[0], 1.0);
        assert_eq!(fit0.n_risk[0], 11.0);
        assert_eq!(fit0.n_event[0], 0.0);
        assert_eq!(fit0.lower.as_ref().unwrap()[0], 1.0);
        assert_eq!(fit0.std_err.as_ref().unwrap()[0], 0.0);
        assert_eq!(fit0.time[11], 0.0);
        assert_eq!(fit0.n_risk[11], 12.0);
        let again = survfit0(&fit0);
        assert_eq!(again.time, fit0.time);
        assert_eq!(again.strata, fit0.strata);
    }

    #[test]
    fn survfit0_adds_a_zero_influence_column_where_it_adds_a_row() {
        let fit = survfitkm(
            &SurvfitKMData::try_new(
                None,
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                vec![1, 1, 1, 0, 1, 1, 0, 1],
                None,
                Some(vec![1, 1, 2, 2, 1, 2, 1, 2]),
                None,
                None,
            )
            .unwrap(),
            &SurvfitKMOptions {
                start_time: Some(2.0),
                influence: InfluenceRequest::Both,
                ..SurvfitKMOptions::default()
            },
        )
        .unwrap();
        let fit0 = survfit0(&fit);
        assert_eq!(fit0.strata, Some(vec![3, 5]));
        let surv = fit.influence_surv.as_ref().unwrap();
        let chaz = fit.influence_chaz.as_ref().unwrap();
        let surv0 = fit0.influence_surv.as_ref().unwrap();
        let chaz0 = fit0.influence_chaz.as_ref().unwrap();
        assert!(Arc::ptr_eq(&surv0[0].values, &surv[0].values));
        assert!(Arc::ptr_eq(&chaz0[0].values, &chaz[0].values));
        let expected_surv = array![
            [0.0, -6.0, -6.0, -3.0, 0.0],
            [0.0, 2.0, 2.0, 1.0, 0.0],
            [0.0, 2.0, 2.0, -5.0, 0.0],
            [0.0, 2.0, 2.0, 7.0, 0.0],
        ] / 32.0;
        let expected_chaz = array![
            [0.0, 3.0, 3.0, 3.0, 3.0],
            [0.0, -1.0, -1.0, -1.0, -1.0],
            [0.0, -1.0, -1.0, 3.0, 3.0],
            [0.0, -1.0, -1.0, -5.0, -5.0],
        ] / 16.0;
        for (values, expected) in [
            (&surv0[1].values, expected_surv),
            (&chaz0[1].values, expected_chaz),
        ] {
            assert_eq!(values.dim(), (4, 5));
            assert!(values.t().is_standard_layout());
            assert!(
                values
                    .iter()
                    .zip(&expected)
                    .all(|(&a, &b)| close(a, b, 1e-12))
            );
        }
        let again = survfit0(&fit0);
        let again_surv = again.influence_surv.as_ref().unwrap();
        assert!(
            again_surv
                .iter()
                .zip(surv0)
                .all(|(a, b)| Arc::ptr_eq(&a.values, &b.values))
        );
        for fit in [&fit, &fit0] {
            let bare = survfit0_with(fit, false);
            assert!(bare.influence_surv.is_none() && bare.influence_chaz.is_none());
            assert_eq!(bare.time, survfit0(fit).time);
        }
    }

    #[test]
    fn survmean_matches_r_summary_table() {
        let table = survmean(&survfit0(&aml_by_x()), 1.0, RmeanOption::Common).unwrap();
        assert_eq!(table.records, vec![11.0, 12.0]);
        assert_eq!(table.n_max, vec![11.0, 12.0]);
        assert_eq!(table.n_start, vec![11.0, 12.0]);
        assert_eq!(table.events, vec![7.0, 11.0]);
        let rmean = table.rmean.as_ref().unwrap();
        assert!(close(rmean[0], 52.6454545454545, 1e-12));
        assert!(close(rmean[1], 22.7083333333333, 1e-12));
        let se = table.se_rmean.as_ref().unwrap();
        assert!(close(se[0], 19.8286027955626, 1e-10));
        assert!(close(se[1], 4.18094198103315, 1e-10));
        assert_eq!(table.median, vec![31.0, 23.0]);
        assert_eq!(table.lower.as_ref().unwrap(), &[18.0, 8.0]);
        assert!(table.upper.as_ref().unwrap().iter().all(|v| v.is_nan()));
        assert_eq!(table.end_time, vec![161.0, 161.0]);
        let none = survmean(&aml_by_x(), 1.0, RmeanOption::None).unwrap();
        assert!(none.rmean.is_none());
        assert!(none.end_time.iter().all(|v| v.is_nan()));
        let individual = survmean(&aml_by_x(), 1.0, RmeanOption::Individual).unwrap();
        assert_eq!(individual.end_time, vec![161.0, 45.0]);
        assert!(survmean(&aml_by_x(), 1.0, RmeanOption::At(1.0)).is_err());
    }

    #[test]
    fn survmean_with_a_truncation_time_matches_r() {
        let table = survmean(&survfit0(&aml_maintained()), 1.0, RmeanOption::At(24.0)).unwrap();
        let rmean = table.rmean.as_ref().unwrap()[0];
        assert!(close(
            rmean,
            9.0 + 40.0 / 11.0 + 45.0 / 11.0 + 5.0 * 0.715909090909091 + 0.613636363636364,
            1e-10
        ));
        assert_eq!(table.end_time, vec![24.0]);
    }

    #[test]
    fn summary_at_times_matches_r() {
        let out = summary_survfit_times(
            &aml_by_x(),
            &[0.0, 10.0, 20.0, 30.0, 50.0, 100.0, 200.0],
            true,
        )
        .unwrap();
        assert_eq!(out.strata, Some(vec![7, 7]));
        assert_eq!(&out.time[..7], &[0.0, 10.0, 20.0, 30.0, 50.0, 100.0, 200.0]);
        assert_eq!(&out.n_risk[..7], &[11.0, 10.0, 7.0, 5.0, 1.0, 1.0, 0.0]);
        assert_eq!(&out.n_event[..7], &[0.0, 1.0, 2.0, 1.0, 3.0, 0.0, 0.0]);
        assert_eq!(&out.n_censor[..7], &[0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0]);
        assert!(close(out.surv[1], 0.909090909090909, 1e-12));
        assert!(close(out.surv[4], 0.184090909090909, 1e-12));
        assert!(!out.logse);
        let std_err = out.std_err.as_ref().unwrap();
        assert_eq!(std_err[0], 0.0);
        assert!(close(std_err[1], 0.0866784172041448, 1e-10));
        assert!(std_err[11].is_nan());
        assert_eq!(&out.n_risk[7..], &[12.0, 8.0, 6.0, 4.0, 0.0, 0.0, 0.0]);
        let short = summary_survfit_times(&aml_by_x(), &[10.0, 200.0], false).unwrap();
        assert_eq!(short.strata, Some(vec![1, 1]));
        assert!(summary_survfit_times(&aml_by_x(), &[], true).is_err());
    }

    #[test]
    fn summary_without_times_keeps_event_rows() {
        let fit = aml_maintained();
        let out = summary_survfit(&fit, false);
        assert_eq!(out.time, vec![9.0, 13.0, 18.0, 23.0, 31.0, 34.0, 48.0]);
        assert_eq!(out.n_censor, vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0]);
        let se = out.std_err.as_ref().unwrap();
        assert!(close(se[0], 0.0866784172041448, 1e-10));
        assert!(!out.logse);
        let all = summary_survfit(&fit, true);
        assert_eq!(all.time, fit.time);
    }

    #[test]
    fn summary_explicit_count_selection_matches_r() {
        let fit = aml_maintained();
        let times = [13.0, 34.0, 60.0];
        let summed = summary_survfit_times_with_counts(&fit, &times, false, Some(true)).unwrap();
        let lookup = summary_survfit_times_with_counts(&fit, &times, false, Some(false)).unwrap();
        assert_eq!(summed.n_event, [2.0, 4.0, 1.0]);
        assert_eq!(summed.n_censor, [1.0, 1.0, 1.0]);
        assert_eq!(lookup.n_event, [1.0, 1.0, 1.0]);
        assert_eq!(lookup.n_censor, [1.0, 0.0, 0.0]);
        assert_eq!(lookup.surv, summed.surv);
        assert_eq!(lookup.n_risk, summed.n_risk);
        for times in [[34.0, 13.0], [13.0, 13.0]] {
            assert!(summary_survfit_times_with_counts(&fit, &times, false, Some(true)).is_err());
            assert_eq!(
                summary_survfit_times(&fit, &times, false).unwrap().n_event,
                summary_survfit_times_with_counts(&fit, &times, false, Some(false))
                    .unwrap()
                    .n_event,
            );
        }
    }

    #[test]
    fn summaries_keep_empty_strata_and_distinguish_observed_and_inserted_origins() {
        use crate::surv_analysis::survfitkm::StackedCurves;

        let fit = SurvfitKMResult::from_stacked(StackedCurves::new(
            vec![0.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
            vec![4.0, 3.0, 2.0, 1.0, 4.0, 3.0, 2.0, 1.0],
            vec![1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            vec![0.75, 0.75, 0.375, 0.375, 0.75, 0.5, 0.5, 0.5],
            Some(vec![0, 4, 0, 4]),
            vec![0, 4, 0, 4],
        ))
        .unwrap();
        let with_origin = survfit0(&fit);
        assert_eq!(
            with_origin.n_risk,
            [0., 4., 3., 2., 1., 0., 4., 4., 3., 2., 1.]
        );

        let times = [-1., 0., 0.5, 2., 5.];
        for dosum in [true, false] {
            let summary =
                |fit| summary_survfit_times_with_counts(fit, &times, true, Some(dosum)).unwrap();
            let out = summary(&fit);
            assert_eq!(out, summary(&with_origin));
            assert_eq!(out.strata, Some(vec![5; 4]));
            for i in [0, 10] {
                assert_eq!(&out.n_risk[i..i + 5], &[0.; 5]);
                assert_eq!(&out.n_event[i..i + 5], &[0.; 5]);
                assert_eq!(&out.surv[i..i + 5], &[1.; 5]);
            }
            // Stock summary.survfit with the two populated strata.
            assert_eq!(&out.n_risk[5..10], &[4., 4., 3., 3., 0.]);
            assert_eq!(&out.n_risk[15..20], &[4., 4., 4., 3., 0.]);
            assert_eq!(&out.surv[5..10], &[0.75, 0.75, 0.75, 0.75, 0.375]);
            assert_eq!(&out.surv[15..20], &[1., 1., 1., 0.5, 0.5]);
            let events = if dosum {
                [0., 1., 0., 0., 1.]
            } else {
                [1., 1., 1., 0., 0.]
            };
            assert_eq!(&out.n_event[5..10], &events);
            assert_eq!(
                &out.n_event[15..20],
                &[0., 0., 0., if dosum { 2. } else { 1. }, 0.]
            );
        }
    }

    #[test]
    fn summary_sweep_matches_interval_search_for_ties_and_query_order() {
        for observed in [
            vec![],
            vec![0.0],
            vec![-2.0, -2.0, 0.0, 1.0, 1.0, 1.0, 4.0],
            (0..1000).map(|i| (i / 3) as f64).collect(),
        ] {
            let times: Vec<f64> = (-10..2020).map(|i| i as f64 / 6.0).collect();
            let mut repeated = times.clone();
            repeated.extend(&times);
            repeated.sort_by(f64::total_cmp);
            let mut reversed = times.clone();
            reversed.reverse();
            for (times, ordered) in [
                (&times, true),
                (&repeated, true),
                (&reversed, false),
                (&vec![-4.0, 0.0, 10000.0], true),
            ] {
                let (closed, open) = summary_time_indices(&observed, times, ordered);
                for ((&time, &closed), &open) in times.iter().zip(&closed).zip(&open) {
                    assert_eq!(closed, find_interval(&observed, time, false));
                    assert_eq!(open, 1 + find_interval(&observed, time, true));
                }
            }
        }
    }

    #[test]
    fn quantiles_match_r() {
        let q = quantile_survfit(&aml_by_x(), &[0.25, 0.5, 0.75], true, 1.0, None).unwrap();
        assert_eq!(
            q.quantile,
            vec![vec![18.0, 31.0, 48.0], vec![8.0, 23.0, 33.0]]
        );
        assert_eq!(
            q.lower.as_ref().unwrap(),
            &vec![vec![13.0, 18.0, 34.0], vec![5.0, 8.0, 27.0]]
        );
        let upper = q.upper.as_ref().unwrap();
        assert!(upper[0].iter().all(|v| v.is_nan()));
        assert_eq!(upper[1][0], 30.0);
        assert!(upper[1][1].is_nan());
        let plain = quantile_survfit(&aml_by_x(), &[0.0, 0.5], false, 2.0, None).unwrap();
        assert!(plain.lower.is_none());
        assert_eq!(plain.quantile[0], vec![0.0, 15.5]);
        assert!(quantile_survfit(&aml_by_x(), &[1.5], true, 1.0, None).is_err());
    }

    #[test]
    fn quantile_midpoint_rule_for_a_flat_at_the_probability() {
        let fit = survfitkm(
            &SurvfitKMData::right_censored(vec![1.0, 2.0, 4.0, 5.0], vec![1, 1, 1, 1]).unwrap(),
            &SurvfitKMOptions::default(),
        )
        .unwrap();
        let q = quantile_survfit(&fit, &[0.5, 0.75, 0.9, 1.0], false, 1.0, None).unwrap();
        assert_eq!(q.quantile[0][0], 3.0);
        assert_eq!(q.quantile[0][1], 4.5);
        assert_eq!(q.quantile[0][2], 5.0);
        assert_eq!(q.quantile[0][3], 5.0);
        let table = survmean(&survfit0(&fit), 1.0, RmeanOption::None).unwrap();
        assert_eq!(table.median, vec![3.0]);
    }

    #[test]
    fn quantile_search_matches_r_for_bands_missing_values_and_rounded_ties() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../python/tests/fixtures/surv_quantile_reference.json"
        ))
        .unwrap();
        let numbers = |value: &serde_json::Value| -> Vec<f64> {
            value
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap_or(f64::NAN))
                .collect()
        };
        for case in reference["findq"].as_array().unwrap() {
            let actual = findq(
                &numbers(&case["x"]),
                &numbers(&case["y"]),
                &numbers(&case["p"]),
                case["tol"].as_f64().unwrap(),
            );
            let expected = numbers(&case["expected"]);
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(expected) {
                assert!(
                    (*a - b).abs() < 1e-14 || (a.is_nan() && b.is_nan()),
                    "{}: {a} != {b}",
                    case["name"]
                );
            }
        }
    }

    #[test]
    fn native_quantiles_reject_nan_tolerance() {
        assert!(quantile_survfit(&aml_maintained(), &[0.5], false, 1.0, Some(f64::NAN)).is_err());
    }

    #[test]
    fn native_quantile_scalar_scales_match_stock_r() {
        let fit = aml_by_x();
        let probs = [0.0, 0.25, 0.5, 0.75];
        let negative = quantile_survfit(&fit, &probs, true, -2.0, None).unwrap();
        assert_eq!(
            negative.quantile,
            vec![
                vec![-0.0, -9.0, -15.5, -24.0],
                vec![-0.0, -4.0, -11.5, -16.5]
            ]
        );
        assert_eq!(
            negative.lower.as_ref().unwrap()[0],
            [-0.0, -6.5, -9.0, -17.0]
        );
        assert!(
            negative.upper.as_ref().unwrap()[0][1..]
                .iter()
                .all(|q| q.is_nan())
        );
        for scale in [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let result = quantile_survfit(&fit, &probs, true, scale, None).unwrap();
            if scale == 0.0 {
                assert!(result.quantile[0][0].is_nan());
                for &q in &result.quantile[0][1..] {
                    assert!(q.is_infinite());
                    assert_eq!(q.is_sign_negative(), scale.is_sign_negative());
                }
            } else if scale.is_nan() {
                assert!(result.quantile.iter().flatten().all(|q| q.is_nan()));
            } else {
                for &q in result.quantile.iter().flatten() {
                    assert_eq!(q, 0.0);
                    assert_eq!(q.is_sign_negative(), scale.is_sign_negative());
                }
            }
            assert!(
                result.upper.as_ref().unwrap()[0][1..]
                    .iter()
                    .all(|q| q.is_nan())
            );
            assert!(
                quantile_survfit(&fit, &[], true, scale, None)
                    .unwrap()
                    .quantile
                    .iter()
                    .all(Vec::is_empty)
            );
        }
        assert!(survmean(&fit, 0.0, RmeanOption::None).is_err());
    }

    #[test]
    fn native_quantiles_with_infinite_tolerance_match_stock_r() {
        for tolerance in [f64::INFINITY, f64::NEG_INFINITY] {
            let result = quantile_survfit(
                &aml_maintained(),
                &[0.0, 0.5, 1.0],
                true,
                1.0,
                Some(tolerance),
            )
            .unwrap();
            for values in [Some(result.quantile), result.lower, result.upper]
                .into_iter()
                .flatten()
            {
                for row in values {
                    if tolerance.is_sign_negative() {
                        assert_eq!(row[0], 0.0);
                    } else {
                        assert!(row[0].is_nan());
                    }
                    assert!(row[1..].iter().all(|value| value.is_nan()));
                }
            }
        }
    }
}
