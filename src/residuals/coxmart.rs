use crate::core::risk_sweep::sort_rows_by_time;
use crate::core::strata_order::{DenseGroups, last_of_run};
use crate::error::SurvivalResult;
use crate::internal::typed_inputs::{CoxMartInput, SurvivalData, Weights};
use crate::internal::validation::{
    validate_binary_i32, validate_finite, validate_length, validate_non_negative,
};
use crate::regression::TieMethod;
use rayon::prelude::*;

pub fn coxmart(input: &CoxMartInput, method: TieMethod) -> SurvivalResult<Vec<f64>> {
    let n = input.survival.len();
    SurvivalData::validate_parts(&input.survival.time, &input.survival.status)?;
    validate_binary_i32(&input.survival.status, "status")?;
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
    let time = &input.survival.time;
    let status = &input.survival.status;
    let score = &input.score;
    if super::martingale_log::needs_log_space(score, &weights) {
        let strata = input.strata_or_default_cow();
        return super::martingale_log::martingale_log(
            None, time, status, score, &weights, &strata, method,
        );
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let efron = method.is_efron();

    let run_single = || {
        let order = sort_rows_by_time(time, &(0..n).collect::<Vec<_>>());
        let mut resid = vec![0.0; n];
        for (&row, val) in order.iter().zip(coxmart_stratum(
            &order, time, status, score, &weights, efron,
        )) {
            resid[row] = val;
        }
        resid
    };
    let Some(strata) = &input.strata else {
        return Ok(run_single());
    };
    let groups = DenseGroups::new(strata);
    if groups.count == 1 {
        return Ok(run_single());
    }
    let mut counts = vec![0usize; groups.count];
    for &g in &groups.ids {
        counts[g] += 1;
    }
    let mut buckets: Vec<Vec<usize>> = counts.into_iter().map(Vec::with_capacity).collect();
    for (row, &g) in groups.ids.iter().enumerate() {
        buckets[g].push(row);
    }
    let run_bucket = |rows: &[usize]| -> (Vec<usize>, Vec<f64>) {
        let order = sort_rows_by_time(time, rows);
        let vals = coxmart_stratum(&order, time, status, score, &weights, efron);
        (order, vals)
    };
    let parts: Vec<(Vec<usize>, Vec<f64>)> = if n >= 16_384 {
        buckets.par_iter().map(|b| run_bucket(b)).collect()
    } else {
        buckets.iter().map(|b| run_bucket(b)).collect()
    };
    let mut resid = vec![0.0; n];
    for (order, vals) in parts {
        for (row, val) in order.into_iter().zip(vals) {
            resid[row] = val;
        }
    }
    Ok(resid)
}

/// Computes martingale residuals for one stratum's rows in ascending `time` order,
/// without allocating sorted copies of time/status/score/weights/strata.
fn coxmart_stratum(
    order: &[usize],
    time: &[f64],
    status: &[i32],
    score: &[f64],
    weights: &[f64],
    efron: bool,
) -> Vec<f64> {
    let m = order.len();
    let mut expect = vec![0.0; m];
    if m == 0 {
        return expect;
    }

    let mut denom = 0.0;
    for i in (0..m).rev() {
        let row = order[i];
        denom += score[row] * weights[row];
        expect[i] = if i == 0 || time[order[i - 1]] != time[row] {
            denom
        } else {
            0.0
        };
    }

    let mut deaths = 0.0;
    let mut wtsum = 0.0;
    let mut e_denom = 0.0;
    let mut hazard = 0.0;
    let mut lastone = 0;
    for i in 0..m {
        if expect[i] != 0.0 {
            denom = expect[i];
        }
        let row = order[i];
        let s = status[row];
        let status_i = f64::from(s);
        expect[i] = status_i;
        if s != 0 {
            deaths += status_i;
            wtsum += status_i * weights[row];
            e_denom += score[row] * status_i * weights[row];
        }
        let end_tie = i + 1 == m || time[order[i + 1]] != time[row];
        if end_tie {
            if deaths < 2.0 || !efron {
                hazard += wtsum / denom;
                for j in lastone..=i {
                    expect[j] -= score[order[j]] * hazard;
                }
            } else {
                let mut temp = hazard;
                let wt = wtsum / deaths;
                for j in 0..deaths as usize {
                    let downwt = j as f64 / deaths;
                    let step_h = wt / (denom - e_denom * downwt);
                    hazard += step_h;
                    temp += step_h * (1.0 - downwt);
                }
                for j in lastone..=i {
                    let rj = order[j];
                    if status[rj] == 0 {
                        expect[j] = -score[rj] * hazard;
                    } else {
                        expect[j] -= score[rj] * temp;
                    }
                }
            }
            lastone = i + 1;
            deaths = 0.0;
            wtsum = 0.0;
            e_denom = 0.0;
        }
    }
    expect
}

pub(crate) fn coxmart_rows(
    order: &[usize],
    time: &[f64],
    status: &[i32],
    score: &[f64],
    weights: &[f64],
    strata: &[i32],
    method: TieMethod,
) -> Vec<f64> {
    let n = order.len();
    let mut resid = vec![0.0; n];
    if n == 0 {
        return resid;
    }
    if n < 16 {
        let sorted = coxmart_sorted(
            &order.iter().map(|&i| time[i]).collect::<Vec<_>>(),
            &order.iter().map(|&i| status[i]).collect::<Vec<_>>(),
            &order.iter().map(|&i| score[i]).collect::<Vec<_>>(),
            &order.iter().map(|&i| weights[i]).collect::<Vec<_>>(),
            &order.iter().map(|&i| strata[i]).collect::<Vec<_>>(),
            method,
        );
        for (&row, val) in order.iter().zip(sorted) {
            resid[row] = val;
        }
        return resid;
    }
    let efron = method.is_efron();
    let mut spans = Vec::new();
    let mut first = 0;
    while first < n {
        let label = strata[order[first]];
        let end = first + order[first..].partition_point(|&row| strata[row] == label);
        spans.push((first, end));
        first = end;
    }
    if spans.len() >= 2 && n >= 16_384 {
        let parts: Vec<(&[usize], Vec<f64>)> = spans
            .par_iter()
            .map(|&(s, e)| {
                let slice = &order[s..e];
                (
                    slice,
                    coxmart_stratum(slice, time, status, score, weights, efron),
                )
            })
            .collect();
        for (slice, vals) in parts {
            for (&row, val) in slice.iter().zip(vals) {
                resid[row] = val;
            }
        }
    } else {
        for (s, e) in spans {
            let slice = &order[s..e];
            let vals = coxmart_stratum(slice, time, status, score, weights, efron);
            for (&row, val) in slice.iter().zip(vals) {
                resid[row] = val;
            }
        }
    }
    resid
}

pub(crate) fn coxmart_sorted(
    time: &[f64],
    status: &[i32],
    score: &[f64],
    weights: &[f64],
    strata: &[i32],
    method: TieMethod,
) -> Vec<f64> {
    let n = time.len();
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let last = last_of_run(strata);
    let efron = method.is_efron();
    let order: Vec<usize> = (0..n).collect();
    let mut start = 0;
    for (i, &is_last) in last.iter().enumerate() {
        if is_last {
            out.extend(coxmart_stratum(
                &order[start..=i],
                time,
                status,
                score,
                weights,
                efron,
            ));
            start = i + 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::internal::typed_inputs::{SurvivalData, Weights};

    fn input(
        time: Vec<f64>,
        status: Vec<i32>,
        score: Vec<f64>,
        weights: Option<Vec<f64>>,
        strata: Option<Vec<i32>>,
    ) -> CoxMartInput {
        CoxMartInput::try_new(
            SurvivalData::try_new(time, status).unwrap(),
            score,
            weights.map(|w| Weights::try_new(w).unwrap()),
            strata,
        )
        .unwrap()
    }

    #[test]
    fn null_model_matches_nelson_aalen() {
        let resid = coxmart(
            &input(
                vec![1.0, 2.0, 3.0, 4.0],
                vec![1, 1, 0, 1],
                vec![1.0; 4],
                None,
                None,
            ),
            TieMethod::Breslow,
        )
        .unwrap();
        let cumhaz = [1.0 / 4.0, 1.0 / 4.0 + 1.0 / 3.0, 1.0 / 4.0 + 1.0 / 3.0];
        let expected = [
            1.0 - cumhaz[0],
            1.0 - cumhaz[1],
            -cumhaz[2],
            1.0 - (cumhaz[2] + 1.0),
        ];
        for (actual, expected) in resid.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
        }
    }

    #[test]
    fn residuals_are_returned_in_input_order() {
        let sorted = coxmart(
            &input(
                vec![1.0, 2.0, 3.0],
                vec![1, 0, 1],
                vec![1.0, 2.0, 0.5],
                None,
                None,
            ),
            TieMethod::Efron,
        )
        .unwrap();
        let shuffled = coxmart(
            &input(
                vec![3.0, 1.0, 2.0],
                vec![1, 1, 0],
                vec![0.5, 1.0, 2.0],
                None,
                None,
            ),
            TieMethod::Efron,
        )
        .unwrap();
        assert_eq!(shuffled, vec![sorted[2], sorted[0], sorted[1]]);
    }

    #[test]
    fn strata_are_independent_risk_sets() {
        let two = coxmart(
            &input(
                vec![1.0, 2.0, 1.0, 2.0],
                vec![1, 0, 1, 1],
                vec![1.0, 3.0, 2.0, 1.0],
                None,
                Some(vec![1, 1, 2, 2]),
            ),
            TieMethod::Breslow,
        )
        .unwrap();
        let first = coxmart(
            &input(vec![1.0, 2.0], vec![1, 0], vec![1.0, 3.0], None, None),
            TieMethod::Breslow,
        )
        .unwrap();
        let second = coxmart(
            &input(vec![1.0, 2.0], vec![1, 1], vec![2.0, 1.0], None, None),
            TieMethod::Breslow,
        )
        .unwrap();
        assert_eq!(two, [first, second].concat());
    }

    #[test]
    fn tied_deaths_efron_differs_from_breslow() {
        let data = input(
            vec![1.0, 1.0, 1.0, 2.0],
            vec![1, 1, 0, 1],
            vec![1.0, 2.0, 3.0, 0.5],
            Some(vec![1.0, 2.0, 1.0, 1.0]),
            None,
        );
        let breslow = coxmart(&data, TieMethod::Breslow).unwrap();
        let efron = coxmart(&data, TieMethod::Efron).unwrap();
        assert!(
            breslow
                .iter()
                .zip(&efron)
                .any(|(a, b)| (a - b).abs() > 1e-9)
        );
        let weights = [1.0, 2.0, 1.0, 1.0];
        for resid in [&breslow, &efron] {
            let total: f64 = resid.iter().zip(weights).map(|(r, w)| r * w).sum();
            assert!(total.abs() < 1e-12, "weighted sum {total}");
        }
    }

    #[test]
    fn rejects_multi_state_status() {
        let err = coxmart(
            &input(vec![1.0, 2.0], vec![1, 2], vec![1.0, 1.0], None, None),
            TieMethod::Breslow,
        )
        .unwrap_err();
        assert!(err.to_string().contains("status"));
    }
}
