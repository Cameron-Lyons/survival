#[cfg(feature = "python")]
use super::id_value::IdValue;
use super::id_value::{SubjectId, SubjectLookup};
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{BoolVec, FloatVec};
use crate::internal::validation::{validate_finite, validate_length};
use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TmergeKind {
    Tdc,
    Cumtdc,
    Event,
    Cumevent,
}

impl TmergeKind {
    pub fn parse(value: &str) -> SurvivalResult<Self> {
        match value {
            "tdc" => Ok(Self::Tdc),
            "cumtdc" => Ok(Self::Cumtdc),
            "event" => Ok(Self::Event),
            "cumevent" => Ok(Self::Cumevent),
            other => Err(SurvivalError::invalid_input(format!(
                "argument(s) {other} not a recognized type"
            ))),
        }
    }
}

pub struct TmergeBase<'a, I> {
    pub id: &'a [I],
    pub start: &'a [f64],
    pub stop: &'a [f64],
}

pub struct TmergeUpdate<'a, I> {
    pub id: &'a [I],
    pub time: &'a [f64],
    pub value: Option<&'a [f64]>,
    pub missing: Option<&'a [bool]>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TmergeOptions {
    pub delay: f64,
    pub na_rm: bool,
    pub check_ids: bool,
}

impl Default for TmergeOptions {
    fn default() -> Self {
        Self {
            delay: 0.0,
            na_rm: true,
            check_ids: true,
        }
    }
}

pub const TCOUNT_NAMES: [&str; 9] = [
    "early", "late", "gap", "within", "boundary", "leading", "trailing", "tied", "missid",
];

#[doc = " The outcome of one `tmerge` argument."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct TmergeStep {
    #[doc = " Zero-based row of the input data set behind each output row; rows"]
    #[doc = " split by an event time appear several times."]
    #[pyo3(get)]
    pub row: Vec<usize>,
    #[pyo3(get)]
    pub start: Vec<f64>,
    #[pyo3(get)]
    pub stop: Vec<f64>,
    #[doc = " Output rows created as the earlier part of a split, whose existing"]
    #[doc = " event variables must be reset to their censoring value."]
    #[pyo3(get)]
    pub censor_rows: Vec<usize>,
    #[doc = " R's `tcount` row for this argument, in [`TCOUNT_NAMES`] order."]
    #[pyo3(get)]
    pub tcount: Vec<usize>,
    #[doc = " `tdc`: for each output row, the zero-based update row whose value"]
    #[doc = " applies (`None` when no value precedes the interval)."]
    #[pyo3(get)]
    pub source: Vec<Option<usize>>,
    #[doc = " `cumtdc`: the new variable."]
    #[pyo3(get)]
    pub cumulative: Vec<f64>,
    #[doc = " `event`/`cumevent`: output rows receiving an event, the update row"]
    #[doc = " each came from, and its numeric value (`1` without values, the"]
    #[doc = " running count for `cumevent`)."]
    #[pyo3(get)]
    pub event_row: Vec<usize>,
    #[pyo3(get)]
    pub event_source: Vec<usize>,
    #[pyo3(get)]
    pub event_value: Vec<f64>,
}

pub fn tmerge_cumulative(
    id: &[usize],
    time1: &[f64],
    newx: &[f64],
    nid: &[usize],
    ntime: &[f64],
    x: &[f64],
) -> SurvivalResult<Vec<f64>> {
    validate_length(id.len(), time1.len(), "time1")?;
    validate_length(id.len(), newx.len(), "newx")?;
    validate_length(nid.len(), ntime.len(), "ntime")?;
    validate_length(nid.len(), x.len(), "x")?;
    let mut result = newx.to_vec();
    let mut k = 0;
    let mut previous: Option<usize> = None;
    let mut csum = 0.0;
    let mut has_one = false;
    for i in 0..id.len() {
        if previous != Some(id[i]) {
            csum = 0.0;
            previous = Some(id[i]);
            has_one = false;
        }
        while k < nid.len() && nid[k] < id[i] {
            k += 1;
        }
        while k < nid.len() && nid[k] == id[i] && ntime[k] <= time1[i] {
            csum += x[k];
            has_one = true;
            k += 1;
        }
        if has_one {
            result[i] = if result[i].is_nan() {
                csum
            } else {
                result[i] + csum
            };
        }
    }
    Ok(result)
}

pub fn tmerge_lookup(
    id: &[usize],
    time1: &[f64],
    nid: &[usize],
    ntime: &[f64],
) -> SurvivalResult<Vec<Option<usize>>> {
    validate_length(id.len(), time1.len(), "time1")?;
    validate_length(nid.len(), ntime.len(), "ntime")?;
    let mut index = vec![None; id.len()];
    let mut k = 0;
    for i in 0..id.len() {
        while k < nid.len() && nid[k] < id[i] {
            k += 1;
        }
        while k < nid.len() && nid[k] == id[i] && ntime[k] <= time1[i] {
            index[i] = Some(k);
            k += 1;
        }
        if let Some(last) = index[i] {
            k = last;
        }
    }
    Ok(index)
}

pub fn tmerge_carry_forward(id: &[usize], missing: &[bool]) -> SurvivalResult<Vec<Option<usize>>> {
    validate_length(id.len(), missing.len(), "missing")?;
    let mut index = vec![None; id.len()];
    let mut last_good = None;
    let mut previous: Option<usize> = None;
    for i in 0..id.len() {
        if previous != Some(id[i]) {
            last_good = None;
            previous = Some(id[i]);
        }
        if missing[i] {
            index[i] = last_good;
        } else {
            index[i] = Some(i);
            last_good = Some(i);
        }
    }
    Ok(index)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Placement {
    Early,
    Late,
    Gap,
    Within(usize),
    Boundary(usize),
    Leading,
    Trailing(usize),
}

impl Placement {
    fn tcount_column(self) -> usize {
        match self {
            Self::Early => 0,
            Self::Late => 1,
            Self::Gap => 2,
            Self::Within(_) => 3,
            Self::Boundary(_) => 4,
            Self::Leading => 5,
            Self::Trailing(_) => 6,
        }
    }
}

#[inline]
fn place_event(
    i1: Option<usize>,
    i2: Option<usize>,
    t: f64,
    start: &[f64],
    stop: &[f64],
) -> Placement {
    match (i1, i2) {
        (None, _) => Placement::Early,
        (_, None) => Placement::Late,
        (Some(i1), Some(i2)) if i2 > i1 => Placement::Gap,
        (Some(i1), Some(i2)) if t == start[i1] || t == stop[i2] => {
            if i1 == i2 + 1 {
                Placement::Boundary(i2)
            } else if t == start[i1] {
                Placement::Leading
            } else {
                Placement::Trailing(i2)
            }
        }
        (Some(i1), Some(_)) => Placement::Within(i1),
    }
}

/// Flat CSR subject offsets + single two-pointer sweep over already-sorted
/// `(event_codes, etime)` — replaces double `neardate` calls and HashMap builds.
fn classify(
    n_subjects: usize,
    base_codes: &[usize],
    start: &[f64],
    stop: &[f64],
    event_codes: &[usize],
    etime: &[f64],
) -> Vec<Placement> {
    let m = etime.len();
    if m == 0 {
        return Vec::new();
    }
    let n = base_codes.len();

    // Build flat CSR of base rows per subject code in O(n).
    let mut counts = vec![0usize; n_subjects];
    for &c in base_codes {
        counts[c] += 1;
    }
    let mut offsets = Vec::with_capacity(n_subjects + 1);
    let mut total = 0usize;
    for &c in &counts {
        offsets.push(total);
        total += c;
    }
    offsets.push(total);
    let mut cursor = offsets[..n_subjects].to_vec();
    let mut base_rows = vec![0usize; n];
    for (row, &c) in base_codes.iter().enumerate() {
        let pos = cursor[c];
        cursor[c] = pos + 1;
        base_rows[pos] = row;
    }

    let mut placements = Vec::with_capacity(m);
    let mut by_start_buf: Vec<(f64, usize)> = Vec::new();
    let mut by_stop_buf: Vec<(f64, usize)> = Vec::new();

    let mut ev = 0usize;
    while ev < m {
        let subj = event_codes[ev];
        let mut ev_end = ev + 1;
        while ev_end < m && event_codes[ev_end] == subj {
            ev_end += 1;
        }
        let rows = &base_rows[offsets[subj]..offsets[subj + 1]];
        if rows.len() == 1 {
            let r = rows[0];
            let s0 = start[r];
            let e0 = stop[r];
            for &t in &etime[ev..ev_end] {
                let i1 = (s0 <= t).then_some(r);
                let i2 = (e0 >= t).then_some(r);
                placements.push(place_event(i1, i2, t, start, stop));
            }
        } else {
            let nr = rows.len();
            let (mut p1, mut p2) = (0usize, 0usize);
            if rows
                .windows(2)
                .all(|w| start[w[0]] <= start[w[1]] && stop[w[0]] <= stop[w[1]])
            {
                for &t in &etime[ev..ev_end] {
                    while p1 < nr && start[rows[p1]] <= t {
                        p1 += 1;
                    }
                    while p2 < nr && stop[rows[p2]] < t {
                        p2 += 1;
                    }
                    placements.push(place_event(
                        p1.checked_sub(1).map(|idx| rows[idx]),
                        (p2 < nr).then(|| rows[p2]),
                        t,
                        start,
                        stop,
                    ));
                }
            } else {
                by_start_buf.clear();
                by_stop_buf.clear();
                for &r in rows {
                    by_start_buf.push((start[r], r));
                    by_stop_buf.push((stop[r], r));
                }
                by_start_buf.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                by_stop_buf.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                for &t in &etime[ev..ev_end] {
                    while p1 < nr && by_start_buf[p1].0 <= t {
                        p1 += 1;
                    }
                    while p2 < nr && by_stop_buf[p2].0 < t {
                        p2 += 1;
                    }
                    placements.push(place_event(
                        p1.checked_sub(1).map(|idx| by_start_buf[idx].1),
                        (p2 < nr).then(|| by_stop_buf[p2].1),
                        t,
                        start,
                        stop,
                    ));
                }
            }
        }
        ev = ev_end;
    }
    placements
}

pub fn tmerge_step<I: SubjectId>(
    base: &TmergeBase<'_, I>,
    update: &TmergeUpdate<'_, I>,
    kind: TmergeKind,
    options: &TmergeOptions,
    prior: Option<&[f64]>,
    default: f64,
) -> SurvivalResult<TmergeStep> {
    let n = base.id.len();
    validate_length(n, base.start.len(), "tstart")?;
    validate_length(n, base.stop.len(), "tstop")?;
    validate_finite(base.start, "tstart")?;
    validate_finite(base.stop, "tstop")?;
    let n2 = update.id.len();
    validate_length(n2, update.time.len(), "time")?;
    if let Some(value) = update.value {
        validate_length(n2, value.len(), "value")?;
    }
    if let Some(missing) = update.missing {
        validate_length(n2, missing.len(), "missing")?;
    }
    if let Some(prior) = prior {
        validate_length(n, prior.len(), "prior")?;
    }
    if options.delay.is_nan() || options.delay < 0.0 {
        return Err(SurvivalError::invalid_input(
            "delay option must be a number >= 0",
        ));
    }
    if matches!(kind, TmergeKind::Cumtdc | TmergeKind::Cumevent)
        && update
            .value
            .is_some_and(|v| v.iter().any(|x| x.is_infinite()))
    {
        return Err(SurvivalError::invalid_input(
            "invalid increment for cumtdc or cumevent",
        ));
    }

    let (base_codes, n_subjects, lookup) = SubjectLookup::build(base.id);

    let mut missid = 0;
    let mut kept: Vec<(usize, f64, usize)> = Vec::with_capacity(n2);
    let mut already_sorted = true;
    let mut prev_code = 0usize;
    let mut prev_time = f64::NEG_INFINITY;
    for row in 0..n2 {
        let Some(code) = lookup.get(&update.id[row]) else {
            if options.check_ids {
                missid += 1;
                continue;
            }
            return Err(SurvivalError::invalid_input(
                "setting the range, and data2 has id values not in data1",
            ));
        };
        let t = update.time[row];
        if t.is_nan() {
            continue;
        }
        let value_missing =
            update.value.is_some_and(|v| v[row].is_nan()) || update.missing.is_some_and(|m| m[row]);
        if options.na_rm && value_missing {
            continue;
        }
        if !kept.is_empty() && (code < prev_code || (code == prev_code && t < prev_time)) {
            already_sorted = false;
        }
        prev_code = code;
        prev_time = t;
        kept.push((code, t, row));
    }
    if !already_sorted {
        // Missing times were removed. Numeric order with row index tie-break
        // keeps tied updates in input order, including +0.0 and -0.0.
        let cmp = |a: &(usize, f64, usize), b: &(usize, f64, usize)| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.partial_cmp(&b.1).unwrap())
                .then_with(|| a.2.cmp(&b.2))
        };
        if kept.len() >= 16_384 {
            kept.par_sort_unstable_by(cmp);
        } else {
            kept.sort_unstable_by(cmp);
        }
    }
    let m = kept.len();
    let mut event_codes = Vec::with_capacity(m);
    let mut etime = Vec::with_capacity(m);
    let mut event_rows = Vec::with_capacity(m);
    for (code, t, row) in kept {
        event_codes.push(code);
        etime.push(t);
        event_rows.push(row);
    }

    if options.delay > 0.0 && matches!(kind, TmergeKind::Tdc | TmergeKind::Cumtdc) {
        let mut min_start = vec![f64::INFINITY; n_subjects];
        for (i, &code) in base_codes.iter().enumerate() {
            min_start[code] = min_start[code].min(base.start[i]);
        }
        for (t, &code) in etime.iter_mut().zip(&event_codes) {
            if *t > min_start[code] {
                *t += options.delay;
            }
        }
    }

    let placement = classify(
        n_subjects,
        &base_codes,
        base.start,
        base.stop,
        &event_codes,
        &etime,
    );

    let mut tcount = vec![0; 9];
    for p in &placement {
        tcount[p.tcount_column()] += 1;
    }
    tcount[7] = event_codes
        .windows(2)
        .zip(etime.windows(2))
        .filter(|(codes, times)| codes[0] == codes[1] && times[0] == times[1])
        .count();
    tcount[8] = missid;

    // A stable sort by base row keeps its cuts chronological.
    let mut cuts: Vec<(usize, f64)> = placement
        .iter()
        .zip(&etime)
        .filter_map(|(p, &t)| match p {
            Placement::Within(row) => Some((*row, t)),
            _ => None,
        })
        .collect();
    if !cuts.windows(2).all(|w| w[0].0 <= w[1].0) {
        cuts.sort_by_key(|&(row, _)| row);
    }
    cuts.dedup();
    let n_out = n + cuts.len();
    let mut row = Vec::with_capacity(n_out);
    let mut start = Vec::with_capacity(n_out);
    let mut stop = Vec::with_capacity(n_out);
    let mut censor_rows = Vec::with_capacity(cuts.len());
    let mut cut_idx = 0usize;
    let n_cuts = cuts.len();
    for i in 0..n {
        let mut left = base.start[i];
        while cut_idx < n_cuts && cuts[cut_idx].0 == i {
            let t = cuts[cut_idx].1;
            censor_rows.push(row.len());
            row.push(i);
            start.push(left);
            stop.push(t);
            left = t;
            cut_idx += 1;
        }
        row.push(i);
        start.push(left);
        stop.push(base.stop[i]);
    }
    let mut step = TmergeStep {
        row,
        start,
        stop,
        censor_rows,
        tcount,
        source: Vec::new(),
        cumulative: Vec::new(),
        event_row: Vec::new(),
        event_source: Vec::new(),
        event_value: Vec::new(),
    };
    match kind {
        TmergeKind::Tdc => {
            let mut source = vec![None; n_out];
            let mut k = 0usize;
            for i in 0..n_out {
                let code = base_codes[step.row[i]];
                let t = step.start[i];
                while k < m && event_codes[k] < code {
                    k += 1;
                }
                let mut last = None;
                while k < m && event_codes[k] == code && etime[k] <= t {
                    last = Some(k);
                    k += 1;
                }
                if let Some(found) = last {
                    source[i] = Some(event_rows[found]);
                    k = found;
                }
            }
            step.source = source;
        }
        TmergeKind::Cumtdc => {
            let keep: Vec<usize> = (0..etime.len())
                .filter(|&k| placement[k] != Placement::Late)
                .collect();
            let nid: Vec<usize> = keep.iter().map(|&k| event_codes[k]).collect();
            let ntime: Vec<f64> = keep.iter().map(|&k| etime[k]).collect();
            let increments: Vec<f64> = keep
                .iter()
                .map(|&k| update.value.map_or(1.0, |v| v[event_rows[k]]))
                .collect();
            let newvar: Vec<f64> = match prior {
                Some(prior) => step.row.iter().map(|&i| prior[i]).collect(),
                None if update.value.is_none() => vec![0.0; n_out],
                None => vec![default; n_out],
            };
            let out_codes: Vec<usize> = step.row.iter().map(|&i| base_codes[i]).collect();
            step.cumulative =
                tmerge_cumulative(&out_codes, &step.start, &newvar, &nid, &ntime, &increments)?;
        }
        TmergeKind::Event | TmergeKind::Cumevent => {
            let mut running = (kind == TmergeKind::Cumevent).then(|| vec![0.0; n_subjects]);
            for (k, &source) in event_rows.iter().enumerate() {
                let mut value = update.value.map_or(1.0, |v| v[source]);
                if let Some(totals) = &mut running {
                    if value == 0.0 {
                        continue;
                    }
                    totals[event_codes[k]] += value;
                    value = totals[event_codes[k]];
                }
                let base_row = match placement[k] {
                    Placement::Within(row)
                    | Placement::Boundary(row)
                    | Placement::Trailing(row) => row,
                    _ => continue,
                };
                // Each earlier cut inserted one row before this endpoint.
                // An event on the cut itself belongs to the interval it ends.
                let earlier = cuts.partition_point(|&(row, t)| {
                    row < base_row || (row == base_row && t < etime[k])
                });
                step.event_row.push(base_row + earlier);
                step.event_source.push(source);
                step.event_value.push(value);
            }
        }
    }
    Ok(step)
}

#[doc = " Python entry point of [`tmerge_step`].  `prior` is the existing numeric"]
#[doc = " variable for `cumtdc` and `default` its value for rows without an"]
#[doc = " update (`NaN` for `NA`)."]
#[cfg(feature = "python")]
#[pyfunction(name = "tmerge_step")]
#[pyo3(signature = (id, start, stop, update_id, update_time, kind, value=None, missing=None, prior=None, default=f64::NAN, delay=0.0, na_rm=true, check_ids=true))]
pub(crate) fn tmerge_step_py(
    py: Python<'_>,
    id: Vec<IdValue>,
    start: FloatVec,
    stop: FloatVec,
    update_id: Vec<IdValue>,
    update_time: FloatVec,
    kind: &str,
    value: Option<FloatVec>,
    missing: Option<BoolVec>,
    prior: Option<FloatVec>,
    default: f64,
    delay: f64,
    na_rm: bool,
    check_ids: bool,
) -> PyResult<TmergeStep> {
    if id.iter().chain(&update_id).any(IdValue::is_missing) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "id variable cannot have missing values",
        ));
    }
    let base = TmergeBase {
        id: &id,
        start: &start,
        stop: &stop,
    };
    let update = TmergeUpdate {
        id: &update_id,
        time: &update_time,
        value: value.as_deref(),
        missing: missing.as_deref(),
    };
    let options = TmergeOptions {
        delay,
        na_rm,
        check_ids,
    };
    let kind = TmergeKind::parse(kind)?;
    Ok(py.detach(|| tmerge_step(&base, &update, kind, &options, prior.as_deref(), default))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(
        base: (&[i64], &[f64], &[f64]),
        update: (&[i64], &[f64], Option<&[f64]>),
        kind: TmergeKind,
    ) -> TmergeStep {
        tmerge_step(
            &TmergeBase {
                id: base.0,
                start: base.1,
                stop: base.2,
            },
            &TmergeUpdate {
                id: update.0,
                time: update.1,
                value: update.2,
                missing: None,
            },
            kind,
            &TmergeOptions::default(),
            None,
            f64::NAN,
        )
        .unwrap()
    }

    #[test]
    fn kernels_follow_tmerge_c() {
        let sums = tmerge_cumulative(
            &[0, 0, 1, 1, 1],
            &[1.0, 3.0, 0.5, 1.5, 3.0],
            &[f64::NAN, 10.0, f64::NAN, 1.0, f64::NAN],
            &[0, 0, 1, 1, 1],
            &[0.5, 2.5, 0.25, 1.0, 2.0],
            &[2.0, 3.0, 5.0, 7.0, 11.0],
        )
        .unwrap();
        assert_eq!(sums, vec![2.0, 15.0, 5.0, 13.0, 23.0]);

        let index = tmerge_lookup(
            &[0, 0, 1, 1],
            &[1.0, 3.0, 0.5, 3.0],
            &[0, 0, 1, 1, 1],
            &[0.5, 2.5, 0.25, 1.0, 2.0],
        )
        .unwrap();
        assert_eq!(index, vec![Some(0), Some(1), Some(2), Some(4)]);
        assert_eq!(
            tmerge_lookup(&[0], &[0.0], &[1], &[1.0]).unwrap(),
            vec![None]
        );

        let carried =
            tmerge_carry_forward(&[0, 0, 1, 1, 1], &[false, true, true, false, true]).unwrap();
        assert_eq!(carried, vec![Some(0), Some(0), None, Some(3), Some(3)]);
        assert!(tmerge_carry_forward(&[0], &[]).is_err());
    }

    #[test]
    fn lookup_carries_the_last_value_forward() {
        assert_eq!(
            tmerge_lookup(&[0, 0, 0], &[0.0, 5.0, 10.0], &[0, 0], &[-1.0, 7.0]).unwrap(),
            vec![Some(0), Some(0), Some(1)]
        );
        assert_eq!(
            tmerge_lookup(
                &[0, 0, 0],
                &[0.0, 5.0, 15.0],
                &[0, 0, 0, 0],
                &[-1.0, 5.0, 11.0, 12.0]
            )
            .unwrap(),
            vec![Some(0), Some(1), Some(3)]
        );
        assert_eq!(
            tmerge_lookup(
                &[0, 0, 1, 1, 1, 2, 2],
                &[0.0, 5.0, 0.0, 5.0, 10.0, 0.0, 5.0],
                &[1, 2],
                &[-1.0, 5.0]
            )
            .unwrap(),
            vec![None, None, Some(0), Some(0), Some(0), None, Some(1)]
        );

        let out = step(
            (
                &[1i64, 1, 1][..],
                &[0.0, 5.0, 10.0][..],
                &[5.0, 10.0, 15.0][..],
            ),
            (&[1i64, 1], &[-1.0, 7.0], Some(&[7.0, 8.0])),
            TmergeKind::Tdc,
        );
        assert_eq!(out.start, vec![0.0, 5.0, 7.0, 10.0]);
        assert_eq!(out.stop, vec![5.0, 7.0, 10.0, 15.0]);
        assert_eq!(out.source, vec![Some(0), Some(0), Some(1), Some(1)]);
        assert_eq!(out.tcount, vec![1, 0, 0, 1, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn events_split_intervals_and_land_on_their_end() {
        let base = (
            &[1i64, 2, 3, 4][..],
            &[0.0, 0.0, 0.0, 0.0][..],
            &[10.0, 20.0, 15.0, 30.0][..],
        );
        let long_id = [1i64, 1, 2, 2, 2, 3, 4, 4, 4, 4];
        let long_time = [2.0, 5.0, 3.0, 8.0, 21.0, 4.0, 5.0, 10.0, 15.0, 25.0];
        let lab = [1.1, 1.5, 0.9, 1.2, 1.8, 2.0, 0.5, 0.7, 1.4, 1.9];
        let out = step(base, (&long_id, &long_time, Some(&lab)), TmergeKind::Tdc);
        assert_eq!(out.row, vec![0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3]);
        assert_eq!(
            out.start,
            vec![
                0.0, 2.0, 5.0, 0.0, 3.0, 8.0, 0.0, 4.0, 0.0, 5.0, 10.0, 15.0, 25.0
            ]
        );
        assert_eq!(
            out.stop,
            vec![
                2.0, 5.0, 10.0, 3.0, 8.0, 20.0, 4.0, 15.0, 5.0, 10.0, 15.0, 25.0, 30.0
            ]
        );
        assert_eq!(out.censor_rows, vec![0, 1, 3, 4, 6, 8, 9, 10, 11]);
        assert_eq!(out.tcount, vec![0, 1, 0, 9, 0, 0, 0, 0, 0]);
        assert_eq!(
            out.source,
            vec![
                None,
                Some(0),
                Some(1),
                None,
                Some(2),
                Some(3),
                None,
                Some(5),
                None,
                Some(6),
                Some(7),
                Some(8),
                Some(9)
            ]
        );

        let split = (
            &[1i64, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 4, 4][..],
            &out.start[..],
            &out.stop[..],
        );
        let counts = step(split, (&long_id, &long_time, None), TmergeKind::Cumtdc);
        assert_eq!(counts.row.len(), 13);
        assert_eq!(
            counts.cumulative,
            vec![
                0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0
            ]
        );
        assert_eq!(counts.tcount, vec![0, 1, 0, 0, 9, 0, 0, 0, 0]);

        let infection = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0];
        let events = step(
            split,
            (&long_id, &long_time, Some(&infection)),
            TmergeKind::Event,
        );
        assert_eq!(events.event_row, vec![0, 1, 3, 4, 6, 8, 9, 10, 11]);
        assert_eq!(
            events.event_value,
            vec![1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
        );
        let cumulative = step(
            split,
            (&long_id, &long_time, Some(&infection)),
            TmergeKind::Cumevent,
        );
        assert_eq!(cumulative.event_row, vec![0, 3, 4, 6, 9, 10, 11]);
        assert_eq!(
            cumulative.event_value,
            vec![1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn placements_are_counted_like_r() {
        let base = (&[1i64, 1][..], &[0.0, 7.0][..], &[5.0, 10.0][..]);
        let times = [-1.0, 0.0, 3.0, 5.0, 6.0, 7.0, 8.0, 8.0, 10.0, 11.0];
        let out = step(base, (&[1i64; 10], &times, None), TmergeKind::Event);
        assert_eq!(out.tcount, vec![1, 1, 1, 3, 0, 2, 2, 1, 0]);
        assert_eq!(out.row, vec![0, 0, 1, 1]);
        assert_eq!(out.stop, vec![3.0, 5.0, 8.0, 10.0]);
        assert_eq!(out.event_row, vec![0, 1, 2, 2, 3]);

        let shared = (&[1i64, 1][..], &[0.0, 5.0][..], &[5.0, 10.0][..]);
        let out = step(shared, (&[1i64], &[5.0], None), TmergeKind::Event);
        assert_eq!(out.tcount, vec![0, 0, 0, 0, 1, 0, 0, 0, 0]);
        assert_eq!(out.event_row, vec![0]);
    }

    #[test]
    fn missing_ids_times_and_values_are_dropped_or_rejected() {
        let base = (&[1i64][..], &[0.0][..], &[10.0][..]);
        let out = tmerge_step(
            &TmergeBase {
                id: base.0,
                start: base.1,
                stop: base.2,
            },
            &TmergeUpdate {
                id: &[1, 2, 1, 1],
                time: &[3.0, 4.0, f64::NAN, 6.0],
                value: Some(&[1.0, 1.0, 1.0, f64::NAN]),
                missing: None,
            },
            TmergeKind::Tdc,
            &TmergeOptions::default(),
            None,
            f64::NAN,
        )
        .unwrap();
        assert_eq!(out.tcount[8], 1);
        assert_eq!(out.row, vec![0, 0]);
        assert_eq!(out.source, vec![None, Some(0)]);

        let first_call = tmerge_step(
            &TmergeBase {
                id: base.0,
                start: base.1,
                stop: base.2,
            },
            &TmergeUpdate {
                id: &[2],
                time: &[1.0],
                value: None,
                missing: None,
            },
            TmergeKind::Event,
            &TmergeOptions {
                check_ids: false,
                ..TmergeOptions::default()
            },
            None,
            f64::NAN,
        );
        assert!(first_call.is_err());
        assert!(TmergeKind::parse("cumtdc").is_ok());
        assert!(TmergeKind::parse("other").is_err());
    }

    #[test]
    fn delay_moves_covariate_changes_after_entry() {
        let base = (&[1i64][..], &[0.0][..], &[10.0][..]);
        let out = tmerge_step(
            &TmergeBase {
                id: base.0,
                start: base.1,
                stop: base.2,
            },
            &TmergeUpdate {
                id: &[1, 1],
                time: &[0.0, 4.0],
                value: Some(&[1.0, 2.0]),
                missing: None,
            },
            TmergeKind::Tdc,
            &TmergeOptions {
                delay: 3.0,
                ..TmergeOptions::default()
            },
            None,
            f64::NAN,
        )
        .unwrap();
        assert_eq!(out.stop, vec![7.0, 10.0]);
        assert_eq!(out.source, vec![Some(0), Some(1)]);
    }

    #[test]
    fn cumtdc_uses_prior_values_and_defaults() {
        let base = (&[1i64, 1][..], &[0.0, 5.0][..], &[5.0, 10.0][..]);
        let update = TmergeUpdate {
            id: &[1, 1],
            time: &[5.0, 12.0],
            value: Some(&[2.0, 100.0]),
            missing: None,
        };
        let with_prior = tmerge_step(
            &TmergeBase {
                id: base.0,
                start: base.1,
                stop: base.2,
            },
            &update,
            TmergeKind::Cumtdc,
            &TmergeOptions::default(),
            Some(&[1.0, f64::NAN]),
            f64::NAN,
        )
        .unwrap();
        assert_eq!(with_prior.cumulative, vec![1.0, 2.0]);
        let with_default = tmerge_step(
            &TmergeBase {
                id: base.0,
                start: base.1,
                stop: base.2,
            },
            &update,
            TmergeKind::Cumtdc,
            &TmergeOptions::default(),
            None,
            -1.0,
        )
        .unwrap();
        assert_eq!(with_default.cumulative, vec![-1.0, 1.0]);
    }
}
