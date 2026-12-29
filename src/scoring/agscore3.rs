use crate::error::SurvivalResult;
use crate::internal::typed_inputs::CountingProcessData;
use crate::internal::validation::validate_binary_i32;
use crate::regression::TieMethod;
use crate::scoring::{
    apply_score_death_group, bucket_rows_by_strata, f64_total_key, gather_rows,
    order_by_stratum_time_status, scatter_rows, scatter_stratum_blocks, sorted_strata_ranges,
    validate_score_inputs,
};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

pub fn agscore3(
    counting: &CountingProcessData,
    covariates: ArrayView2<'_, f64>,
    score: &[f64],
    weights: Option<&[f64]>,
    strata: Option<&[i32]>,
    method: TieMethod,
) -> SurvivalResult<Array2<f64>> {
    let n = counting.len();
    CountingProcessData::validate_parts(&counting.start, &counting.stop, &counting.event)?;
    validate_binary_i32(&counting.event, "event")?;
    validate_score_inputs(n, covariates, score, weights, strata)?;
    method.reject_exact("score")?;
    let unit = vec![1.0; n];
    let zero = vec![0; n];
    Ok(agscore3_rows(
        &counting.start,
        &counting.stop,
        &counting.event,
        covariates,
        score,
        weights.unwrap_or(&unit),
        strata.unwrap_or(&zero),
        method,
    ))
}

pub(crate) fn agscore3_rows(
    start: &[f64],
    stop: &[f64],
    event: &[i32],
    covariates: ArrayView2<'_, f64>,
    score: &[f64],
    weights: &[f64],
    strata: &[i32],
    method: TieMethod,
) -> Array2<f64> {
    let n = stop.len();
    let nvar = covariates.ncols();
    if (4096..(1 << 31)).contains(&n)
        && let Some(groups) = bucket_rows_by_strata(strata)
    {
        let covar_std = covariates.as_standard_layout();
        let covar_src = covar_std.as_slice().expect("standard layout is contiguous");
        let per_stratum: Vec<(Vec<usize>, Vec<f64>)> = groups
            .into_par_iter()
            .map(|rows| {
                let m = rows.len();
                let mut stop_keys: Vec<(u64, u32)> = rows
                    .iter()
                    .map(|&r| {
                        let cens_bit = ((1 - event[r]) as u32) << 31;
                        (f64_total_key(stop[r]), cens_bit | (r as u32))
                    })
                    .collect();
                if m >= 8192 {
                    stop_keys.par_sort_unstable();
                } else {
                    stop_keys.sort_unstable();
                }
                let ord_s: Vec<usize> = stop_keys
                    .into_iter()
                    .map(|(_, packed)| (packed & 0x7fff_ffff) as usize)
                    .collect();
                let res_s = run_agscore3_subset(
                    &ord_s, None, 0, start, stop, event, covar_src, score, weights, nvar, method,
                );
                (ord_s, res_s)
            })
            .collect();
        return scatter_stratum_blocks(n, nvar, per_stratum);
    }

    let order = order_by_stratum_time_status(strata, stop, event);
    let sort1 = agscore3_start_order(&order, start, strata);
    agscore3_rows_ordered(
        &order, &sort1, start, stop, event, covariates, score, weights, strata, method,
    )
}

fn run_agscore3_subset(
    ord_s: &[usize],
    sort1_slice: Option<&[usize]>,
    offset: usize,
    start: &[f64],
    stop: &[f64],
    event: &[i32],
    covar_src: &[f64],
    score: &[f64],
    weights: &[f64],
    nvar: usize,
    method: TieMethod,
) -> Vec<f64> {
    let m = ord_s.len();
    let mut start_s = Vec::with_capacity(m);
    let mut stop_s = Vec::with_capacity(m);
    let mut ev_s = Vec::with_capacity(m);
    let mut sc_s = Vec::with_capacity(m);
    let mut w_s = Vec::with_capacity(m);
    let mut x_s = vec![0.0; m * nvar];
    for (pos, &row) in ord_s.iter().enumerate() {
        start_s.push(start[row]);
        stop_s.push(stop[row]);
        ev_s.push(event[row]);
        sc_s.push(score[row]);
        w_s.push(weights[row]);
        x_s[pos * nvar..(pos + 1) * nvar].copy_from_slice(&covar_src[row * nvar..(row + 1) * nvar]);
    }
    let owned_sort1;
    let sort1_ref = match sort1_slice {
        Some(slice) => slice,
        None => {
            let mut start_keys: Vec<(u64, u32)> = start_s
                .iter()
                .enumerate()
                .map(|(pos, &ts)| (f64_total_key(ts), pos as u32))
                .collect();
            if m >= 8192 {
                start_keys.par_sort_unstable();
            } else {
                start_keys.sort_unstable();
            }
            owned_sort1 = start_keys
                .into_iter()
                .map(|(_, pos)| pos as usize)
                .collect::<Vec<_>>();
            &owned_sort1
        }
    };
    let mut res_s = vec![0.0; m * nvar];
    agscore3_stratum(
        &start_s, &stop_s, &ev_s, &x_s, &sc_s, &w_s, nvar, method, sort1_ref, offset, &mut res_s,
    );
    res_s
}

/// The positions of `order` sorted by (stratum, start): the order in which
/// [`agscore3_stratum`] drops rows from the risk set.  It depends only on the
/// row order, so a fit computes it once for every score-residual call.
pub(crate) fn agscore3_start_order(order: &[usize], start: &[f64], strata: &[i32]) -> Vec<usize> {
    let n = order.len();
    let mut keys: Vec<(i32, u64, usize)> = order
        .iter()
        .enumerate()
        .map(|(pos, &i)| (strata[i], f64_total_key(start[i]), pos))
        .collect();
    if n >= 8192 {
        keys.par_sort_unstable();
    } else {
        keys.sort_unstable();
    }
    keys.into_iter().map(|(_, _, pos)| pos).collect()
}

/// [`agscore3_rows`] for rows already in its (stratum, stop, event
/// descending, row) order, with `sort1` from [`agscore3_start_order`].
pub(crate) fn agscore3_rows_ordered(
    order: &[usize],
    sort1: &[usize],
    start: &[f64],
    stop: &[f64],
    event: &[i32],
    covariates: ArrayView2<'_, f64>,
    score: &[f64],
    weights: &[f64],
    strata: &[i32],
    method: TieMethod,
) -> Array2<f64> {
    let n = order.len();
    let nvar = covariates.ncols();
    if n == 0 {
        return Array2::zeros((0, nvar));
    }
    let sorted_strata: Vec<i32> = order.iter().map(|&i| strata[i]).collect();
    let ranges = sorted_strata_ranges(&sorted_strata);
    if ranges.len() >= 2 && n >= 4096 {
        let covar_std = covariates.as_standard_layout();
        let covar_src = covar_std.as_slice().expect("standard layout is contiguous");
        let per_stratum: Vec<(&[usize], Vec<f64>)> = ranges
            .into_par_iter()
            .map(|range| {
                let (s, e) = (range.start, range.end);
                let ord_s = &order[s..e];
                let res_s = run_agscore3_subset(
                    ord_s,
                    Some(&sort1[s..e]),
                    s,
                    start,
                    stop,
                    event,
                    covar_src,
                    score,
                    weights,
                    nvar,
                    method,
                );
                (ord_s, res_s)
            })
            .collect();
        return scatter_stratum_blocks(n, nvar, per_stratum);
    }

    let sorted_start: Vec<f64> = order.iter().map(|&i| start[i]).collect();
    let sorted_stop: Vec<f64> = order.iter().map(|&i| stop[i]).collect();
    let sorted_event: Vec<i32> = order.iter().map(|&i| event[i]).collect();
    let sorted_score: Vec<f64> = order.iter().map(|&i| score[i]).collect();
    let sorted_weights: Vec<f64> = order.iter().map(|&i| weights[i]).collect();
    let sorted_covar = gather_rows(covariates, order);
    let sorted = agscore3_sorted(
        &sorted_start,
        &sorted_stop,
        &sorted_event,
        sorted_covar.view(),
        &sorted_strata,
        &sorted_score,
        &sorted_weights,
        method,
        sort1,
    );
    scatter_rows(&sorted, order)
}

pub(crate) fn agscore3_sorted(
    tstart: &[f64],
    tstop: &[f64],
    event: &[i32],
    covar: ArrayView2<'_, f64>,
    strata: &[i32],
    score: &[f64],
    weights: &[f64],
    method: TieMethod,
    sort1: &[usize],
) -> Array2<f64> {
    let n = tstart.len();
    let nvar = covar.ncols();
    let mut resid = Array2::zeros((n, nvar));
    if n == 0 {
        return resid;
    }
    let covar_std = covar.as_standard_layout();
    let covar_flat = covar_std.as_slice().expect("standard layout is contiguous");
    let resid_flat = resid.as_slice_mut().expect("zeros are contiguous");
    for range in sorted_strata_ranges(strata) {
        let (s, e) = (range.start, range.end);
        agscore3_stratum(
            &tstart[s..e],
            &tstop[s..e],
            &event[s..e],
            &covar_flat[s * nvar..e * nvar],
            &score[s..e],
            &weights[s..e],
            nvar,
            method,
            &sort1[s..e],
            s,
            &mut resid_flat[s * nvar..e * nvar],
        );
    }
    resid
}

fn agscore3_stratum(
    tstart: &[f64],
    tstop: &[f64],
    event: &[i32],
    covar_flat: &[f64],
    score: &[f64],
    weights: &[f64],
    nvar: usize,
    method: TieMethod,
    sort1_slice: &[usize],
    offset: usize,
    resid_flat: &mut [f64],
) {
    let n = tstart.len();
    if n == 0 {
        return;
    }
    let mut a = vec![0.0; nvar];
    let mut a2 = vec![0.0; nvar];
    let mut mean = vec![0.0; nvar];
    let mut mh2 = vec![0.0; nvar];
    let mut mh3 = vec![0.0; nvar];
    let mut xhaz = vec![0.0; nvar];
    let mut cumhaz = 0.0;
    let mut denom = 0.0;
    let mut i1 = n;
    let mut person = n;

    while person > 0 {
        let dtime = tstop[person - 1];
        while i1 > 0 {
            let k = sort1_slice[i1 - 1] - offset;
            if tstart[k] < dtime {
                break;
            }
            let sc = score[k];
            let risk = sc * weights[k];
            denom -= risk;
            let c_row = &covar_flat[k * nvar..(k + 1) * nvar];
            let r_row = &mut resid_flat[k * nvar..(k + 1) * nvar];
            for j in 0..nvar {
                let x = c_row[j];
                r_row[j] -= sc * (cumhaz * x - xhaz[j]);
                a[j] -= risk * x;
            }
            i1 -= 1;
        }

        let mut e_denom = 0.0;
        let mut meanwt = 0.0;
        let mut deaths = 0usize;
        let group_end = person;
        a2.fill(0.0);
        while person > 0 && tstop[person - 1] == dtime {
            person -= 1;
            let row = person;
            let sc = score[row];
            let risk = sc * weights[row];
            denom += risk;
            let c_row = &covar_flat[row * nvar..(row + 1) * nvar];
            let r_row = &mut resid_flat[row * nvar..(row + 1) * nvar];
            for j in 0..nvar {
                let x = c_row[j];
                r_row[j] = (x * cumhaz - xhaz[j]) * sc;
                a[j] += risk * x;
            }
            if event[row] == 1 {
                deaths += 1;
                e_denom += risk;
                meanwt += weights[row];
                for j in 0..nvar {
                    a2[j] += risk * c_row[j];
                }
            }
        }
        let group_start = person;

        if deaths > 0 {
            apply_score_death_group(
                group_start,
                group_end,
                deaths,
                meanwt,
                denom,
                e_denom,
                method,
                event,
                covar_flat,
                score,
                nvar,
                &a,
                &a2,
                &mut cumhaz,
                &mut xhaz,
                &mut mean,
                &mut mh2,
                &mut mh3,
                resid_flat,
            );
        }
    }

    while i1 > 0 {
        i1 -= 1;
        let k = sort1_slice[i1] - offset;
        let sc = score[k];
        let c_row = &covar_flat[k * nvar..(k + 1) * nvar];
        let r_row = &mut resid_flat[k * nvar..(k + 1) * nvar];
        for j in 0..nvar {
            r_row[j] -= sc * (c_row[j] * cumhaz - xhaz[j]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::internal::typed_inputs::SurvivalData;
    use crate::scoring::coxscore2;
    use ndarray::array;

    fn counting(start: Vec<f64>, stop: Vec<f64>, event: Vec<i32>) -> CountingProcessData {
        CountingProcessData::try_new(start, stop, event).unwrap()
    }

    #[test]
    fn zero_start_times_reduce_to_coxscore2() {
        let time = vec![5.0, 3.0, 3.0, 8.0, 1.0, 3.0, 8.0, 2.0];
        let status = vec![1, 1, 1, 1, 0, 0, 0, 1];
        let covar = array![
            [0.3, 1.0],
            [-1.2, 0.0],
            [2.0, 1.0],
            [0.7, 0.0],
            [-0.4, 1.0],
            [1.5, 0.0],
            [0.1, 1.0],
            [0.9, 0.0]
        ];
        let score: Vec<f64> = covar
            .rows()
            .into_iter()
            .map(|r| f64::exp(0.3 * r[0]))
            .collect();
        let weights = vec![1.0, 2.0, 1.0, 0.5, 1.0, 1.0, 3.0, 1.0];
        let strata = vec![1, 1, 1, 1, 2, 2, 2, 2];
        for method in [TieMethod::Breslow, TieMethod::Efron] {
            let right = coxscore2(
                &SurvivalData::try_new(time.clone(), status.clone()).unwrap(),
                covar.view(),
                &score,
                Some(&weights),
                Some(&strata),
                method,
            )
            .unwrap();
            let start_stop = agscore3(
                &counting(vec![0.0; 8], time.clone(), status.clone()),
                covar.view(),
                &score,
                Some(&weights),
                Some(&strata),
                method,
            )
            .unwrap();
            for (a, b) in right.iter().zip(start_stop.iter()) {
                assert!((a - b).abs() < 1e-12, "{a} != {b} ({method:?})");
            }
        }
    }

    #[test]
    fn row_zero_is_processed() {
        let resid = agscore3(
            &counting(vec![0.0, 0.0], vec![1.0, 2.0], vec![1, 0]),
            array![[1.0], [3.0]].view(),
            &[1.0, 1.0],
            None,
            None,
            TieMethod::Breslow,
        )
        .unwrap();
        assert!((resid[[0, 0]] - (1.0 - 2.0) * 0.5).abs() < 1e-12);
        assert!((resid[[1, 0]] - (3.0 - 2.0) * -0.5).abs() < 1e-12);
    }

    #[test]
    fn delayed_entry_excludes_earlier_risk_sets() {
        let resid = agscore3(
            &counting(vec![0.0, 2.0, 0.0], vec![1.0, 4.0, 4.0], vec![1, 1, 0]),
            array![[1.0], [2.0], [0.0]].view(),
            &[1.0; 3],
            None,
            None,
            TieMethod::Breslow,
        )
        .unwrap();
        assert!((resid[[0, 0]] - (1.0 - 0.5) * (1.0 - 0.5)).abs() < 1e-12);
        assert!((resid[[1, 0]] - (2.0 - 1.0) * (1.0 - 0.5)).abs() < 1e-12);
        let expected2 = (0.0 - 0.5) * (-0.5) + (0.0 - 1.0) * (-0.5);
        assert!((resid[[2, 0]] - expected2).abs() < 1e-12);
    }
}
