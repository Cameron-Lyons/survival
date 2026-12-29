use crate::core::risk_sweep::{sort_rows_by_time, sort_rows_by_u64_key};
use crate::core::strata_order::DenseGroups;
use crate::core::time_order::total_order_key;
use crate::error::SurvivalResult;
use crate::internal::typed_inputs::{AndersenGillInput, CountingProcessData, Weights};
use crate::internal::validation::{
    validate_binary_i32, validate_finite, validate_length, validate_non_negative,
};
use crate::regression::TieMethod;
use rayon::prelude::*;

pub fn agmart(input: &AndersenGillInput, method: TieMethod) -> SurvivalResult<Vec<f64>> {
    let n = input.counting.len();
    CountingProcessData::validate_parts(
        &input.counting.start,
        &input.counting.stop,
        &input.counting.event,
    )?;
    validate_binary_i32(&input.counting.event, "event")?;
    validate_length(n, input.score.len(), "score")?;
    validate_finite(&input.score, "score")?;
    validate_non_negative(&input.score, "score")?;
    if let Some(weights) = &input.weights {
        validate_length(n, weights.values.len(), "weights")?;
        Weights::validate_values(&weights.values)?;
    }
    if let Some(strata) = &input.strata {
        validate_length(n, strata.len(), "strata")?;
    }
    let weights = input.weights_or_unit_cow();
    if super::martingale_log::needs_log_space(&input.score, &weights) {
        let strata = input.strata_or_default_cow();
        return super::martingale_log::martingale_log(
            Some(&input.counting.start),
            &input.counting.stop,
            &input.counting.event,
            &input.score,
            &weights,
            &strata,
            method,
        );
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let start = &input.counting.start;
    let stop = &input.counting.stop;
    let event = &input.counting.event;
    let score = &input.score;
    match &input.strata {
        None => Ok(agmart_single(
            start,
            stop,
            event,
            score,
            &weights,
            method.is_efron(),
        )),
        Some(strata) => Ok(agmart_rows(
            start, stop, event, score, &weights, strata, method,
        )),
    }
}

fn agmart_single(
    start: &[f64],
    stop: &[f64],
    event: &[i32],
    score: &[f64],
    weights: &[f64],
    efron: bool,
) -> Vec<f64> {
    let n = stop.len();
    let asc = sort_rows_by_time(stop, &(0..n).collect::<Vec<_>>());
    let mut resid = vec![0.0; n];
    for (row, val) in agmart_stratum(&asc, start, stop, event, score, weights, efron) {
        resid[row] = val;
    }
    resid
}

pub(crate) fn agmart_rows(
    start: &[f64],
    stop: &[f64],
    event: &[i32],
    score: &[f64],
    weights: &[f64],
    strata: &[i32],
    method: TieMethod,
) -> Vec<f64> {
    let n = start.len();
    if n == 0 {
        return Vec::new();
    }
    let efron = method.is_efron();
    let groups = DenseGroups::new(strata);
    if groups.count == 1 {
        return agmart_single(start, stop, event, score, weights, efron);
    }
    let mut counts = vec![0usize; groups.count];
    for &g in &groups.ids {
        counts[g] += 1;
    }
    let mut buckets: Vec<Vec<usize>> = counts.into_iter().map(Vec::with_capacity).collect();
    for (row, &g) in groups.ids.iter().enumerate() {
        buckets[g].push(row);
    }
    let run_bucket = |rows: &[usize]| {
        let asc = sort_rows_by_time(stop, rows);
        agmart_stratum(&asc, start, stop, event, score, weights, efron)
    };
    let parts: Vec<Vec<(usize, f64)>> = if n >= 8192 {
        buckets.par_iter().map(|b| run_bucket(b)).collect()
    } else {
        buckets.iter().map(|b| run_bucket(b)).collect()
    };
    let mut resid = vec![0.0; n];
    for part in parts {
        for (row, val) in part {
            resid[row] = val;
        }
    }
    resid
}

/// [`agmart_rows`] for rows whose (stratum, stop, row) order is known, as a
/// fit's sorted rows are.  Walking that order gives the used rows (those with
/// an event time of their stratum in `(start, stop]`) and their descending
/// stop order without a sort; only the start order is sorted, per stratum.
pub(crate) fn agmart_rows_ordered(
    order: &[usize],
    start: &[f64],
    stop: &[f64],
    event: &[i32],
    score: &[f64],
    weights: &[f64],
    strata: &[i32],
    method: TieMethod,
) -> Vec<f64> {
    let n = start.len();
    if n == 0 {
        return Vec::new();
    }
    let efron = method.is_efron();
    let mut spans = Vec::new();
    let mut first = 0;
    while first < order.len() {
        let label = strata[order[first]];
        let end = first + order[first..].partition_point(|&row| strata[row] == label);
        spans.push((first, end));
        first = end;
    }
    let mut resid = vec![0.0; n];
    if spans.len() >= 2 && n >= 8192 {
        let parts: Vec<Vec<(usize, f64)>> = spans
            .par_iter()
            .map(|&(s, e)| agmart_stratum(&order[s..e], start, stop, event, score, weights, efron))
            .collect();
        for part in parts {
            for (row, val) in part {
                resid[row] = val;
            }
        }
    } else {
        for (s, e) in spans {
            for (row, val) in
                agmart_stratum(&order[s..e], start, stop, event, score, weights, efron)
            {
                resid[row] = val;
            }
        }
    }
    resid
}

/// Computes Andersen-Gill martingale residuals for one stratum whose `rows` are in
/// stable ascending `(stop, row)` order. Uses compact local indexing for cache locality
/// and is shared by `agmart_rows` and `agmart_rows_ordered` for exact bitwise parity.
fn agmart_stratum(
    rows: &[usize],
    start: &[f64],
    stop: &[f64],
    event: &[i32],
    score: &[f64],
    weights: &[f64],
    efron: bool,
) -> Vec<(usize, f64)> {
    let used = spans_an_event(rows, start, stop, event);

    // Compact used rows in descending `stop` order (ties in ascending input row order).
    let mut orig_rows = Vec::with_capacity(rows.len());
    let mut run_end = rows.len();
    while run_end > 0 {
        let bits = stop[rows[run_end - 1]].to_bits();
        let run_start = rows[..run_end]
            .iter()
            .rposition(|&row| stop[row].to_bits() != bits)
            .map_or(0, |position| position + 1);
        for p in run_start..run_end {
            if used[p] {
                orig_rows.push(rows[p]);
            }
        }
        run_end = run_start;
    }
    let m = orig_rows.len();
    if m == 0 {
        return Vec::new();
    }

    // Build compact per-stratum arrays indexed by `0..m` (already in descending stop order!).
    let mut loc_start = Vec::with_capacity(m);
    let mut loc_stop = Vec::with_capacity(m);
    let mut loc_event = Vec::with_capacity(m);
    let mut loc_score = Vec::with_capacity(m);
    let mut loc_weight = Vec::with_capacity(m);
    for &row in &orig_rows {
        loc_start.push(start[row]);
        loc_stop.push(stop[row]);
        loc_event.push(event[row]);
        loc_score.push(score[row]);
        loc_weight.push(weights[row]);
    }

    // Sort local indices `0..m` by descending `start`, preserving input order on ties.
    let sort1: Vec<usize> = if u32::try_from(m).is_ok() {
        let mut keyed: Vec<(u64, u32)> = (0..m)
            .map(|i| (!total_order_key(loc_start[i]), i as u32))
            .collect();
        sort_rows_by_u64_key(&mut keyed);
        keyed.into_iter().map(|(_, i)| i as usize).collect()
    } else {
        let mut s: Vec<usize> = (0..m).collect();
        s.sort_unstable_by(|&a, &b| {
            loc_start[b]
                .total_cmp(&loc_start[a])
                .then(orig_rows[a].cmp(&orig_rows[b]))
        });
        s
    };

    let mut loc_resid = vec![0.0; m];
    let mut atrisk = vec![false; m];
    let mut person1 = 0usize;
    let mut denom = 0.0;
    let mut cumhaz = 0.0;
    let mut person2 = 0usize;

    while person2 < m {
        let mut k = person2;
        while k < m && loc_event[k] <= 0 {
            k += 1;
        }
        if k == m {
            break;
        }
        let dtime = loc_stop[k];

        while person1 < m {
            let p1 = sort1[person1];
            if loc_start[p1] < dtime {
                break;
            }
            if atrisk[p1] {
                denom -= loc_score[p1] * loc_weight[p1];
                loc_resid[p1] -= cumhaz * loc_score[p1];
            }
            person1 += 1;
        }

        let mut deaths = 0.0;
        let mut e_denom = 0.0;
        let mut wtsum = 0.0;
        k = person2;
        while k < m && loc_stop[k] >= dtime {
            let sw = loc_score[k] * loc_weight[k];
            if loc_event[k] == 1 {
                atrisk[k] = true;
                loc_resid[k] = 1.0 + cumhaz * loc_score[k];
                deaths += 1.0;
                denom += sw;
                e_denom += sw;
                wtsum += loc_weight[k];
            } else if loc_start[k] < dtime {
                denom += sw;
                atrisk[k] = true;
                loc_resid[k] = cumhaz * loc_score[k];
            }
            k += 1;
        }

        let hazard;
        if !efron || deaths == 1.0 {
            hazard = wtsum / denom;
            person2 = k;
        } else {
            let mut total = 0.0;
            let mut e_hazard = 0.0;
            let wt = wtsum / deaths;
            for i in 0..deaths as usize {
                let temp = i as f64 / deaths;
                let step_h = wt / (denom - temp * e_denom);
                total += step_h;
                e_hazard += step_h * (1.0 - temp);
            }
            hazard = total;
            let temp = hazard - e_hazard;
            while person2 < k {
                if loc_event[person2] > 0 {
                    loc_resid[person2] += temp * loc_score[person2];
                }
                person2 += 1;
            }
        }
        cumhaz += hazard;
    }

    while person1 < m {
        let p1 = sort1[person1];
        if atrisk[p1] {
            loc_resid[p1] -= cumhaz * loc_score[p1];
        }
        person1 += 1;
    }

    orig_rows.into_iter().zip(loc_resid).collect()
}

/// Whether each of a stratum's `rows`, in ascending stop order, has an event
/// time in `(start, stop]`: the latest event time up to its stop exceeds its
/// start.  Times compare as IEEE values, as the event-time search of
/// [`agmart_rows`] does.
fn spans_an_event(rows: &[usize], start: &[f64], stop: &[f64], event: &[i32]) -> Vec<bool> {
    let mut used = vec![false; rows.len()];
    let mut last_event = f64::NEG_INFINITY;
    let mut first = 0;
    while first < rows.len() {
        let time = stop[rows[first]];
        let mut end = first + 1;
        while end < rows.len() && stop[rows[end]] == time {
            end += 1;
        }
        if rows[first..end].iter().any(|&row| event[row] == 1) {
            last_event = time;
        }
        for position in first..end {
            used[position] = start[rows[position]] < last_event;
        }
        first = end;
    }
    used
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::internal::typed_inputs::{CountingProcessData, CoxMartInput, SurvivalData, Weights};
    use crate::residuals::coxmart;

    fn ag_input(
        start: Vec<f64>,
        stop: Vec<f64>,
        event: Vec<i32>,
        score: Vec<f64>,
        weights: Option<Vec<f64>>,
        strata: Option<Vec<i32>>,
    ) -> AndersenGillInput {
        AndersenGillInput::try_new(
            CountingProcessData::try_new(start, stop, event).unwrap(),
            score,
            weights.map(|w| Weights::try_new(w).unwrap()),
            strata,
        )
        .unwrap()
    }

    #[test]
    fn zero_start_times_reduce_to_coxmart() {
        let time = vec![5.0, 3.0, 3.0, 8.0, 1.0, 3.0, 8.0];
        let status = vec![1, 1, 0, 1, 0, 1, 0];
        let score = vec![1.0, 0.5, 2.0, 1.5, 0.7, 1.1, 0.3];
        let weights = vec![1.0, 2.0, 1.0, 0.5, 1.0, 1.0, 3.0];
        let strata = vec![1, 1, 1, 2, 2, 2, 2];
        for method in [TieMethod::Breslow, TieMethod::Efron] {
            let right = coxmart(
                &CoxMartInput::try_new(
                    SurvivalData::try_new(time.clone(), status.clone()).unwrap(),
                    score.clone(),
                    Some(Weights::try_new(weights.clone()).unwrap()),
                    Some(strata.clone()),
                )
                .unwrap(),
                method,
            )
            .unwrap();
            let counting = agmart(
                &ag_input(
                    vec![0.0; 7],
                    time.clone(),
                    status.clone(),
                    score.clone(),
                    Some(weights.clone()),
                    Some(strata.clone()),
                ),
                method,
            )
            .unwrap();
            for (a, b) in right.iter().zip(&counting) {
                assert!((a - b).abs() < 1e-12, "{a} != {b} ({method:?})");
            }
        }
    }

    #[test]
    fn delayed_entry_subtracts_the_hazard_before_entry() {
        let resid = agmart(
            &ag_input(
                vec![0.0, 2.0, 0.0],
                vec![1.0, 4.0, 4.0],
                vec![1, 1, 0],
                vec![1.0; 3],
                None,
                None,
            ),
            TieMethod::Breslow,
        )
        .unwrap();
        let h1 = 1.0 / 2.0;
        let h4 = 1.0 / 2.0;
        assert!((resid[0] - (1.0 - h1)).abs() < 1e-12);
        assert!((resid[1] - (1.0 - h4)).abs() < 1e-12);
        assert!((resid[2] - (0.0 - h1 - h4)).abs() < 1e-12);
    }

    #[test]
    fn interval_without_events_has_zero_residual() {
        let resid = agmart(
            &ag_input(
                vec![0.0, 5.0, 0.0],
                vec![2.0, 9.0, 3.0],
                vec![1, 0, 1],
                vec![1.0, 1e300, 1.0],
                None,
                None,
            ),
            TieMethod::Efron,
        )
        .unwrap();
        assert_eq!(resid[1], 0.0);
        assert!((resid[0] - 0.5).abs() < 1e-12);
        assert!((resid[2] - (1.0 - 0.5 - 1.0)).abs() < 1e-12);
    }
}
