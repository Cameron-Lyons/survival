use crate::error::SurvivalResult;
use crate::internal::typed_inputs::SurvivalData;
use crate::internal::validation::validate_binary_i32;
use crate::regression::TieMethod;
use crate::scoring::{
    apply_score_death_group, bucket_rows_by_strata, f64_total_key, gather_rows,
    order_by_stratum_time_status, scatter_rows, scatter_stratum_blocks, sorted_strata_ranges,
    validate_score_inputs,
};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

pub fn coxscore2(
    survival: &SurvivalData,
    covariates: ArrayView2<'_, f64>,
    score: &[f64],
    weights: Option<&[f64]>,
    strata: Option<&[i32]>,
    method: TieMethod,
) -> SurvivalResult<Array2<f64>> {
    let n = survival.len();
    SurvivalData::validate_parts(&survival.time, &survival.status)?;
    validate_binary_i32(&survival.status, "status")?;
    validate_score_inputs(n, covariates, score, weights, strata)?;
    method.reject_exact("score")?;
    let unit = vec![1.0; n];
    let zero = vec![0; n];
    Ok(coxscore2_rows(
        &survival.time,
        &survival.status,
        covariates,
        score,
        weights.unwrap_or(&unit),
        strata.unwrap_or(&zero),
        method,
    ))
}

pub(crate) fn coxscore2_rows(
    time: &[f64],
    status: &[i32],
    covariates: ArrayView2<'_, f64>,
    score: &[f64],
    weights: &[f64],
    strata: &[i32],
    method: TieMethod,
) -> Array2<f64> {
    let n = time.len();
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
                let mut keys: Vec<(u64, u32)> = rows
                    .iter()
                    .map(|&r| {
                        let cens_bit = ((1 - status[r]) as u32) << 31;
                        (f64_total_key(time[r]), cens_bit | (r as u32))
                    })
                    .collect();
                if m >= 8192 {
                    keys.par_sort_unstable();
                } else {
                    keys.sort_unstable();
                }
                let ord_s: Vec<usize> = keys
                    .into_iter()
                    .map(|(_, packed)| (packed & 0x7fff_ffff) as usize)
                    .collect();
                let res_s = run_coxscore2_subset(
                    &ord_s, time, status, covar_src, score, weights, nvar, method,
                );
                (ord_s, res_s)
            })
            .collect();
        return scatter_stratum_blocks(n, nvar, per_stratum);
    }

    let order = order_by_stratum_time_status(strata, time, status);
    coxscore2_rows_ordered(
        &order, time, status, covariates, score, weights, strata, method,
    )
}

fn run_coxscore2_subset(
    ord_s: &[usize],
    time: &[f64],
    status: &[i32],
    covar_src: &[f64],
    score: &[f64],
    weights: &[f64],
    nvar: usize,
    method: TieMethod,
) -> Vec<f64> {
    let m = ord_s.len();
    let mut t_s = Vec::with_capacity(m);
    let mut st_s = Vec::with_capacity(m);
    let mut sc_s = Vec::with_capacity(m);
    let mut w_s = Vec::with_capacity(m);
    let mut x_s = vec![0.0; m * nvar];
    for (pos, &row) in ord_s.iter().enumerate() {
        t_s.push(time[row]);
        st_s.push(status[row]);
        sc_s.push(score[row]);
        w_s.push(weights[row]);
        x_s[pos * nvar..(pos + 1) * nvar].copy_from_slice(&covar_src[row * nvar..(row + 1) * nvar]);
    }
    let mut res_s = vec![0.0; m * nvar];
    coxscore2_stratum(&t_s, &st_s, &x_s, &sc_s, &w_s, nvar, method, &mut res_s);
    res_s
}

/// [`coxscore2_rows`] for rows already in its (stratum, time, status
/// descending, row) order, which a fit derives from its sorted rows with
/// [`crate::core::strata_order::events_first_within_ties`] instead of sorting.
pub(crate) fn coxscore2_rows_ordered(
    order: &[usize],
    time: &[f64],
    status: &[i32],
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
                let ord_s = &order[range];
                let res_s = run_coxscore2_subset(
                    ord_s, time, status, covar_src, score, weights, nvar, method,
                );
                (ord_s, res_s)
            })
            .collect();
        return scatter_stratum_blocks(n, nvar, per_stratum);
    }

    let sorted_time: Vec<f64> = order.iter().map(|&i| time[i]).collect();
    let sorted_status: Vec<i32> = order.iter().map(|&i| status[i]).collect();
    let sorted_score: Vec<f64> = order.iter().map(|&i| score[i]).collect();
    let sorted_weights: Vec<f64> = order.iter().map(|&i| weights[i]).collect();
    let sorted_covar = gather_rows(covariates, order);
    let sorted = coxscore2_sorted(
        &sorted_time,
        &sorted_status,
        sorted_covar.view(),
        &sorted_strata,
        &sorted_score,
        &sorted_weights,
        method,
    );
    scatter_rows(&sorted, order)
}

pub(crate) fn coxscore2_sorted(
    time: &[f64],
    status: &[i32],
    covar: ArrayView2<'_, f64>,
    strata: &[i32],
    score: &[f64],
    weights: &[f64],
    method: TieMethod,
) -> Array2<f64> {
    let n = time.len();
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
        coxscore2_stratum(
            &time[s..e],
            &status[s..e],
            &covar_flat[s * nvar..e * nvar],
            &score[s..e],
            &weights[s..e],
            nvar,
            method,
            &mut resid_flat[s * nvar..e * nvar],
        );
    }
    resid
}

fn coxscore2_stratum(
    time: &[f64],
    status: &[i32],
    covar_flat: &[f64],
    score: &[f64],
    weights: &[f64],
    nvar: usize,
    method: TieMethod,
    resid_flat: &mut [f64],
) {
    let n = time.len();
    if n == 0 {
        return;
    }
    let mut a = vec![0.0; nvar];
    let mut a2 = vec![0.0; nvar];
    let mut xhaz = vec![0.0; nvar];
    let mut xbar = vec![0.0; nvar];
    let mut mh2 = vec![0.0; nvar];
    let mut mh3 = vec![0.0; nvar];
    let mut denom = 0.0;
    let mut cumhaz = 0.0;

    let mut i = n;
    while i > 0 {
        let newtime = time[i - 1];
        let mut deaths = 0usize;
        let mut e_denom = 0.0;
        let mut meanwt = 0.0;
        let group_end = i;
        a2.fill(0.0);
        while i > 0 && time[i - 1] == newtime {
            i -= 1;
            let row = i;
            let sc = score[row];
            let risk = sc * weights[row];
            denom += risk;
            let c_row = &covar_flat[row * nvar..(row + 1) * nvar];
            let r_row = &mut resid_flat[row * nvar..(row + 1) * nvar];
            for j in 0..nvar {
                let x = c_row[j];
                r_row[j] = sc * (x * cumhaz - xhaz[j]);
                a[j] += risk * x;
            }
            if status[row] == 1 {
                deaths += 1;
                e_denom += risk;
                meanwt += weights[row];
                for j in 0..nvar {
                    a2[j] += risk * c_row[j];
                }
            }
        }
        let group_start = i;

        if deaths > 0 {
            apply_score_death_group(
                group_start,
                group_end,
                deaths,
                meanwt,
                denom,
                e_denom,
                method,
                status,
                covar_flat,
                score,
                nvar,
                &a,
                &a2,
                &mut cumhaz,
                &mut xhaz,
                &mut xbar,
                &mut mh2,
                &mut mh3,
                resid_flat,
            );
        }
    }

    for k in 0..n {
        let sc = score[k];
        let c_row = &covar_flat[k * nvar..(k + 1) * nvar];
        let r_row = &mut resid_flat[k * nvar..(k + 1) * nvar];
        for j in 0..nvar {
            r_row[j] += sc * (xhaz[j] - c_row[j] * cumhaz);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn survival(time: Vec<f64>, status: Vec<i32>) -> SurvivalData {
        SurvivalData::try_new(time, status).unwrap()
    }

    fn naive_breslow(time: &[f64], status: &[i32], x: &[f64], score: &[f64]) -> Vec<f64> {
        let n = time.len();
        let mut resid = vec![0.0; n];
        for t in 0..n {
            if status[t] != 1 {
                continue;
            }
            let at_risk: Vec<usize> = (0..n).filter(|&k| time[k] >= time[t]).collect();
            let denom: f64 = at_risk.iter().map(|&k| score[k]).sum();
            let xbar: f64 = at_risk.iter().map(|&k| score[k] * x[k]).sum::<f64>() / denom;
            let hazard = 1.0 / denom;
            for &k in &at_risk {
                let dn = if k == t { 1.0 } else { 0.0 };
                resid[k] += (x[k] - xbar) * (dn - score[k] * hazard);
            }
        }
        resid
    }

    #[test]
    fn matches_direct_definition_without_ties() {
        let time = vec![4.0, 1.0, 6.0, 3.0, 5.0, 2.0];
        let status = vec![1, 1, 0, 1, 1, 0];
        let x = vec![0.3, -1.2, 2.0, 0.7, -0.4, 1.5];
        let score: Vec<f64> = x.iter().map(|v| f64::exp(0.4 * v)).collect();
        let covar = Array2::from_shape_vec((6, 1), x.clone()).unwrap();
        let resid = coxscore2(
            &survival(time.clone(), status.clone()),
            covar.view(),
            &score,
            None,
            None,
            TieMethod::Efron,
        )
        .unwrap();
        let expected = naive_breslow(&time, &status, &x, &score);
        for (row, expected) in expected.iter().enumerate() {
            assert!(
                (resid[[row, 0]] - expected).abs() < 1e-12,
                "row {row}: {} != {expected}",
                resid[[row, 0]]
            );
        }
    }

    #[test]
    fn score_residuals_sum_to_the_score_vector() {
        let time = vec![1.0, 1.0, 2.0, 3.0, 3.0, 4.0];
        let status = vec![1, 1, 0, 1, 1, 1];
        let covar = array![
            [1.0, 0.5],
            [0.0, 2.0],
            [1.0, 1.0],
            [0.0, 0.0],
            [1.0, 3.0],
            [0.0, 1.5]
        ];
        let resid = coxscore2(
            &survival(time.clone(), status.clone()),
            covar.view(),
            &[1.0; 6],
            None,
            None,
            TieMethod::Breslow,
        )
        .unwrap();
        for j in 0..2 {
            let mut u = 0.0;
            for t in 0..6 {
                if status[t] != 1 {
                    continue;
                }
                let at_risk: Vec<usize> = (0..6).filter(|&k| time[k] >= time[t]).collect();
                let xbar =
                    at_risk.iter().map(|&k| covar[[k, j]]).sum::<f64>() / at_risk.len() as f64;
                u += covar[[t, j]] - xbar;
            }
            let total: f64 = resid.column(j).sum();
            assert!((total - u).abs() < 1e-12, "column {j}: {total} != {u}");
        }
    }

    #[test]
    fn efron_ties_match_r_with_weights() {
        let time = vec![2.0, 2.0, 2.0, 2.0, 3.0, 5.0, 5.0, 5.0, 7.0, 8.0];
        let status = vec![1, 1, 0, 1, 1, 1, 0, 1, 1, 0];
        let x1: [f64; 10] = [0.5, -1.2, 0.3, 1.1, -0.4, 0.8, 1.5, -0.7, 0.2, -1.0];
        let x2 = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let weights = [1.0, 2.0, 1.5, 0.5, 1.0, 1.0, 2.0, 1.0, 0.8, 1.2];
        let covar = Array2::from_shape_fn((10, 2), |(i, j)| if j == 0 { x1[i] } else { x2[i] });
        let score: Vec<f64> = (0..10).map(|i| (0.3 * x1[i] - 0.2 * x2[i]).exp()).collect();
        let resid = coxscore2(
            &survival(time, status),
            covar.view(),
            &score,
            Some(&weights),
            None,
            TieMethod::Efron,
        )
        .unwrap();
        let expected = [
            [0.12880443708929956, 0.2991707894699495],
            [-1.297937692648438, -0.5245704049725539],
            [0.011135712838710593, -0.11674529985902629],
            [0.5697089245772788, 0.2832545990082292],
            [-0.5456835256343971, -0.3112239236232024],
            [-0.16583014045179723, -0.11155647160376048],
            [-1.0949377353459728, -0.3712761645748478],
            [-0.6387207314797603, -0.3339168631913795],
            [0.5338335395247131, -0.25137507956271266],
            [0.9725493803037063, -0.1753784419751265],
        ];
        for (row, expected) in expected.iter().enumerate() {
            for (j, &value) in expected.iter().enumerate() {
                assert!(
                    (resid[[row, j]] - value).abs() < 1e-13,
                    "[{row}, {j}]: {} != {value}",
                    resid[[row, j]]
                );
            }
        }
    }

    #[test]
    fn strata_and_order_are_respected() {
        let time = vec![3.0, 1.0, 2.0, 2.0];
        let status = vec![1, 1, 1, 0];
        let covar = array![[1.0], [2.0], [3.0], [4.0]];
        let score = vec![1.0, 2.0, 0.5, 1.5];
        let pooled_a = coxscore2(
            &survival(time[..2].to_vec(), status[..2].to_vec()),
            covar.slice(ndarray::s![..2, ..]),
            &score[..2],
            None,
            None,
            TieMethod::Efron,
        )
        .unwrap();
        let pooled_b = coxscore2(
            &survival(time[2..].to_vec(), status[2..].to_vec()),
            covar.slice(ndarray::s![2.., ..]),
            &score[2..],
            None,
            None,
            TieMethod::Efron,
        )
        .unwrap();
        let stratified = coxscore2(
            &survival(time.clone(), status.clone()),
            covar.view(),
            &score,
            None,
            Some(&[2, 2, 1, 1]),
            TieMethod::Efron,
        )
        .unwrap();
        assert!((stratified[[0, 0]] - pooled_a[[0, 0]]).abs() < 1e-12);
        assert!((stratified[[1, 0]] - pooled_a[[1, 0]]).abs() < 1e-12);
        assert!((stratified[[2, 0]] - pooled_b[[0, 0]]).abs() < 1e-12);
        assert!((stratified[[3, 0]] - pooled_b[[1, 0]]).abs() < 1e-12);
    }

    #[test]
    fn rejects_mismatched_inputs() {
        let covar = array![[1.0], [2.0]];
        assert!(
            coxscore2(
                &survival(vec![1.0, 2.0, 3.0], vec![1, 0, 1]),
                covar.view(),
                &[1.0; 3],
                None,
                None,
                TieMethod::Breslow,
            )
            .is_err()
        );
        assert!(
            coxscore2(
                &survival(vec![1.0, 2.0], vec![1, 0]),
                covar.view(),
                &[1.0, -1.0],
                None,
                None,
                TieMethod::Breslow,
            )
            .is_err()
        );
    }
}
