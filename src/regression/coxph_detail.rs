use crate::core::risk_sweep::StratumSweep;
use crate::core::strata_order::validate_intervals;
use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::validation::{validate_binary_i32, validate_finite, validate_positive};
use crate::regression::cox_optimizer::TieMethod;
use crate::regression::coxph::CoxPHFit;
use crate::regression::log_risk_sweep::{LogMoments, LogRiskSweep, needs_log_risk};
use crate::regression::log_scale::LogScale;
use ndarray::Array2;
use pyo3::prelude::*;

#[doc = " `coxph.detail(fit)`: one entry per unique death time."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CoxphDetail {
    #[pyo3(get)]
    pub time: Vec<f64>,
    #[doc = " Number of deaths (unweighted)."]
    #[pyo3(get)]
    pub nevent: Vec<usize>,
    #[doc = " Number of subjects at risk (unweighted)."]
    #[pyo3(get)]
    pub nrisk: Vec<usize>,
    #[doc = " Hazard increment."]
    #[pyo3(get)]
    pub hazard: Vec<f64>,
    #[doc = " Increment of the variance of the cumulative hazard."]
    #[pyo3(get)]
    pub varhaz: Vec<f64>,
    #[doc = " Weighted risk-set size `sum w * exp(lp)` (`wtrisk`)."]
    #[pyo3(get)]
    pub wtrisk: Vec<f64>,
    #[doc = " Weighted number of deaths (`nevent.wt`)."]
    #[pyo3(get)]
    pub nevent_wt: Vec<f64>,
    #[doc = " Weighted risk-set means of the covariates (`ntime x nvar`)."]
    #[pyo3(get)]
    pub means: Vec<Vec<f64>>,
    #[doc = " Score-vector contribution of each death time (`ntime x nvar`)."]
    #[pyo3(get)]
    pub score: Vec<Vec<f64>>,
    #[doc = " Information-matrix contribution of each death time"]
    #[doc = " (`ntime x nvar x nvar`)."]
    #[pyo3(get)]
    pub imat: Vec<Vec<Vec<f64>>>,
    #[doc = " Stratum code of each death time (absent for an unstratified fit)."]
    #[pyo3(get)]
    pub strata: Option<Vec<i32>>,
    #[doc = " `riskmat = TRUE`: `n x ntime`, 1 when the row is at risk at the"]
    #[doc = " death time (rows in the fit's order)."]
    #[pyo3(get)]
    pub riskmat: Option<Vec<Vec<i32>>>,
}

#[allow(clippy::needless_range_loop)]
pub fn coxph_detail(fit: &CoxPHFit, riskmat: bool) -> SurvivalResult<CoxphDetail> {
    if fit.method == TieMethod::Exact {
        return Err(SurvivalError::invalid_input(
            "Detailed output is not available for the exact method",
        ));
    }
    fit.check_prediction_dimensions()?;
    for (values, name) in [
        (fit.time.as_slice(), "fit time"),
        (fit.weights.as_slice(), "fit weights"),
        (fit.linear_predictors.as_slice(), "fit linear predictors"),
        (fit.means.as_slice(), "fit means"),
    ] {
        validate_finite(values, name)?;
    }
    validate_positive(&fit.weights, "fit weights")?;
    validate_binary_i32(&fit.status, "fit status")?;
    if fit.x.iter().any(|value| !value.is_finite()) {
        return Err(SurvivalError::invalid_input(
            "fit design contains non-finite values",
        ));
    }
    if let Some(entry) = &fit.entry {
        validate_finite(entry, "fit entry")?;
        validate_intervals(entry, &fit.time)?;
    }
    for (&(start, end), &code) in fit.sorted.bounds.iter().zip(&fit.sorted.codes) {
        let rows = &fit.sorted.order[start..end];
        if rows
            .windows(2)
            .any(|pair| fit.time[pair[0]] > fit.time[pair[1]])
        {
            return Err(SurvivalError::invalid_input(
                "fit times no longer match the stored row order",
            ));
        }
        if fit
            .strata
            .as_ref()
            .is_some_and(|strata| rows.iter().any(|&row| strata[row] != code))
        {
            return Err(SurvivalError::invalid_input(
                "fit strata no longer match the stored row order",
            ));
        }
    }
    let nvar = fit.nvar();
    let efron = fit.method == TieMethod::Efron;
    let mut x = Array2::zeros((fit.n, nvar));
    if nvar > 0 {
        let fit_x_layout = fit.x.as_standard_layout();
        let src = fit_x_layout.as_slice().expect("standard layout");
        let dst = x.as_slice_mut().expect("new array is contiguous");
        for (dst_row, src_row) in dst.chunks_exact_mut(nvar).zip(src.chunks_exact(nvar)) {
            for ((out, &val), &center) in dst_row.iter_mut().zip(src_row).zip(&fit.means) {
                *out = val - center;
            }
        }
    }
    if fit.diagnostic_risk_scales().is_some()
        || needs_log_risk(&fit.linear_predictors, &fit.weights)
    {
        return log_detail(fit, riskmat, &x);
    }
    let mut risk = vec![0.0; fit.n];
    let shift: Vec<f64> = fit
        .sorted
        .bounds
        .iter()
        .map(|&(start, end)| {
            let rows = &fit.sorted.order[start..end];
            let top = rows
                .iter()
                .map(|&row| fit.linear_predictors[row])
                .fold(f64::NEG_INFINITY, f64::max);
            let shift = if top.abs() > 200.0 { top } else { 0.0 };
            for &row in rows {
                risk[row] = (fit.linear_predictors[row] - shift).exp();
            }
            shift
        })
        .collect();
    let mut time = Vec::new();
    let mut nevent = Vec::new();
    let mut nrisk = Vec::new();
    let mut hazard = Vec::new();
    let mut varhaz = Vec::new();
    let mut wtrisk = Vec::new();
    let mut nevent_wt = Vec::new();
    let mut means = Vec::new();
    let mut score = Vec::new();
    let mut imat = Vec::new();
    let mut strata = Vec::new();
    let x_slice = x.as_slice().expect("contiguous");
    let mut xbar = vec![0.0; nvar];
    for stratum in 0..fit.sorted.nstrata() {
        let (start, end) = fit.sorted.bounds[stratum];
        let sweep = StratumSweep {
            stop: &fit.time,
            entry: fit.entry.as_deref(),
            status: &fit.status,
            x: x.view(),
            weights: &fit.weights,
            risk: &risk,
            rows: &fit.sorted.order[start..end],
            second_moments: true,
        };
        let risk_scale = shift[stratum].exp();
        let first = time.len();
        sweep.for_each_death_time_opts(efron, |death| {
            let d = death.ndead();
            let d_f = d as f64;
            // Breslow uses the same risk set for every tied death, so its
            // identical moment contributions can be evaluated once.
            let steps = if efron { d } else { 1 };
            let steps_f = steps as f64;
            let step_weight = death.tied.weight / steps_f;
            let mut haz = 0.0;
            let mut var = 0.0;
            let mut mean = vec![0.0; nvar];
            let mut u = vec![0.0; nvar];
            for &row in death.deaths {
                let w = fit.weights[row];
                let xr = &x_slice[row * nvar..(row + 1) * nvar];
                for (ui, &xi) in u.iter_mut().zip(xr) {
                    *ui += w * xi;
                }
            }
            let mut info = vec![vec![0.0; nvar]; nvar];
            // A risk set of one subject has no covariate variance; its moment
            // difference would leave only the rounding of `(r x) / r`.
            let lone = death.risk_set.count == 1;
            if steps == 1 {
                let d2 = death.risk_set.denom;
                let increment = step_weight / d2;
                haz = increment;
                var = increment * (increment / d_f);
                let inv_d2 = 1.0 / d2;
                let a = &death.risk_set.a;
                let cmat = &death.risk_set.cmat;
                for i in 0..nvar {
                    let xb = a[i] * inv_d2;
                    xbar[i] = xb;
                    mean[i] = fit.means[i] + xb;
                    u[i] -= step_weight * xb;
                }
                if !lone {
                    for i in 0..nvar {
                        let xb_i = xbar[i];
                        let c_row = &cmat[i * nvar..i * nvar + i + 1];
                        for k in 0..=i {
                            let value = increment * (c_row[k] - xb_i * a[k]);
                            info[i][k] = value;
                            if k < i {
                                info[k][i] = value;
                            }
                        }
                    }
                }
            } else {
                for step in 0..steps {
                    let d2 = death.efron_denom(step);
                    let increment = step_weight / d2;
                    haz += increment;
                    var += increment * (increment * (steps_f / d_f));
                    for (i, value) in xbar.iter_mut().enumerate() {
                        *value = death.efron_a(step, i) / d2;
                    }
                    for i in 0..nvar {
                        mean[i] += (fit.means[i] + xbar[i]) / steps_f;
                        u[i] -= step_weight * xbar[i];
                        if lone {
                            continue;
                        }
                        for k in 0..=i {
                            // Normalize the weight first: a tied death weight can
                            // overflow the raw moment even when information is finite.
                            let value = increment
                                * (death.efron_cmat(step, i, k) - xbar[i] * death.efron_a(step, k));
                            info[i][k] += value;
                            if k < i {
                                info[k][i] += value;
                            }
                        }
                    }
                }
            }
            time.push(death.time);
            nevent.push(d);
            nrisk.push(death.risk_set.count);
            hazard.push(haz / risk_scale);
            varhaz.push(var / risk_scale / risk_scale);
            wtrisk.push(death.risk_set.denom * risk_scale);
            nevent_wt.push(death.tied.weight);
            means.push(mean);
            score.push(u);
            imat.push(info);
            strata.push(fit.sorted.codes[stratum]);
        });
        time[first..].reverse();
        nevent[first..].reverse();
        nrisk[first..].reverse();
        hazard[first..].reverse();
        varhaz[first..].reverse();
        wtrisk[first..].reverse();
        nevent_wt[first..].reverse();
        means[first..].reverse();
        score[first..].reverse();
        imat[first..].reverse();
    }
    let riskmat = riskmat.then(|| {
        let mut matrix = vec![vec![0i32; time.len()]; fit.n];
        for (g, &t) in time.iter().enumerate() {
            let code = strata[g];
            for row in 0..fit.n {
                let same_stratum = fit.strata.as_ref().is_none_or(|s| s[row] == code);
                let entered = fit.entry.as_ref().is_none_or(|entry| entry[row] < t);
                if same_stratum && entered && fit.time[row] >= t {
                    matrix[row][g] = 1;
                }
            }
        }
        matrix
    });
    Ok(CoxphDetail {
        time,
        nevent,
        nrisk,
        hazard,
        varhaz,
        wtrisk,
        nevent_wt,
        means,
        score,
        imat,
        strata: fit.strata.as_ref().map(|_| strata),
        riskmat,
    })
}

fn log_detail(fit: &CoxPHFit, riskmat: bool, x: &Array2<f64>) -> SurvivalResult<CoxphDetail> {
    let p = fit.nvar();
    let lp = fit.diagnostic_predictors();
    let scales = fit.diagnostic_risk_scales();
    let origins = fit.diagnostic_origin_scales();
    let mut detail = CoxphDetail {
        time: Vec::new(),
        nevent: Vec::new(),
        nrisk: Vec::new(),
        hazard: Vec::new(),
        varhaz: Vec::new(),
        wtrisk: Vec::new(),
        nevent_wt: Vec::new(),
        means: Vec::new(),
        score: Vec::new(),
        imat: Vec::new(),
        strata: fit.strata.as_ref().map(|_| Vec::new()),
        riskmat: None,
    };
    let mut codes = Vec::new();
    let x_slice = x.as_slice().expect("contiguous");
    let mut info = Array2::zeros((p, p));
    let mut covariance = Array2::zeros((p, p));
    let mut xbar = vec![0.; p];
    let efron = fit.method.is_efron();
    for (stratum, &(start, end)) in fit.sorted.bounds.iter().enumerate() {
        let rows = &fit.sorted.order[start..end];
        let origin = origins.map_or_else(|| LogScale::from_log(0.), |values| values[stratum]);
        let sweep = LogRiskSweep {
            stop: &fit.time,
            entry: fit.entry.as_deref(),
            status: &fit.status,
            x: x.view(),
            weights: &fit.weights,
            log_risk: lp,
            rows,
        };
        let callback = |event: crate::regression::log_risk_sweep::LogRiskTime<'_>| {
            let d = event.deaths.len();
            if d == 0 {
                return Ok(());
            }
            let steps = if efron { d } else { 1 };
            let steps_f = steps as f64;
            let step_weight = event.death_weight / steps_f;
            let log_steps = steps_f.ln();
            let log_variance_weight = log_steps - (d as f64).ln();
            let mut hazard = LogMoments::new(0);
            let mut variance = LogMoments::new_with_degree(0, 2.0);
            let mut mean = vec![0.; p];
            let mut score = vec![0.; p];
            for &row in event.deaths {
                let w = fit.weights[row];
                let xr = &x_slice[row * p..(row + 1) * p];
                for (s, &xv) in score.iter_mut().zip(xr) {
                    *s += w * xv;
                }
            }
            info.fill(0.0);
            for step in 0..steps {
                let increment = event
                    .efron_denom(step)
                    .reciprocal(event.log_death_weight - log_steps);
                if increment.origin.is_nan()
                    || increment.origin_correction.is_nan()
                    || increment.log_mass.is_nan()
                {
                    return Err(SurvivalError::computation("Cox detail hazard is undefined"));
                }
                hazard.add(increment, &[]);
                variance.add(
                    LogScale::new_parts(
                        increment.origin,
                        increment.origin_correction,
                        2. * increment.log_mass + log_variance_weight,
                    ),
                    &[],
                );
                event.efron_mean(step, &mut xbar);
                event.efron_covariance(step, &mut covariance);
                for i in 0..p {
                    mean[i] += (fit.means[i] + xbar[i]) / steps_f;
                    score[i] -= step_weight * xbar[i];
                    for j in 0..p {
                        info[(i, j)] += step_weight * covariance[(i, j)];
                    }
                }
            }
            if mean
                .iter()
                .chain(&score)
                .chain(info.iter())
                .any(|value| !value.is_finite())
            {
                return Err(SurvivalError::computation(
                    "Cox detail moments are not finite",
                ));
            }
            detail.time.push(event.time);
            detail.nevent.push(d);
            detail.nrisk.push(event.nrisk);
            let inverse_origin =
                LogScale::new_parts(-origin.origin, -origin.origin_correction, -origin.log_mass);
            detail
                .hazard
                .push(hazard.weight.exp_at_scale(inverse_origin));
            detail
                .varhaz
                .push(variance.weight.exp_at_scale_degree(inverse_origin, 2.));
            detail.wtrisk.push(event.denom.exp_at_scale(origin));
            detail.nevent_wt.push(event.death_weight);
            detail.means.push(mean);
            detail.score.push(score);
            detail
                .imat
                .push(info.rows().into_iter().map(|row| row.to_vec()).collect());
            codes.push(fit.sorted.codes[stratum]);
            Ok(())
        };
        sweep.for_each_time_with_covariance_mode(scales, efron, callback)?;
    }
    if riskmat {
        detail.riskmat = Some(
            (0..fit.n)
                .map(|row| {
                    detail
                        .time
                        .iter()
                        .zip(&codes)
                        .map(|(&time, &code)| {
                            i32::from(
                                fit.strata.as_ref().is_none_or(|strata| strata[row] == code)
                                    && fit.entry.as_ref().is_none_or(|entry| entry[row] < time)
                                    && fit.time[row] >= time,
                            )
                        })
                        .collect()
                })
                .collect(),
        );
    }
    if let Some(strata) = &mut detail.strata {
        *strata = codes;
    }
    Ok(detail)
}

#[doc = " `coxph.detail(fit, riskmat)` on a fitted model."]
#[cfg(feature = "python")]
#[pyfunction(name = "coxph_detail")]
#[pyo3(signature = (fit, riskmat = false))]
pub(crate) fn coxph_detail_py(
    py: Python<'_>,
    fit: &CoxPHFit,
    riskmat: bool,
) -> PyResult<CoxphDetail> {
    Ok(py.detach(|| coxph_detail(fit, riskmat))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regression::coxph::{CoxphData, CoxphOptions};
    use ndarray::Array2;

    fn fitted(method: TieMethod) -> CoxPHFit {
        let time = vec![1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0];
        let status = vec![1, 1, 1, 0, 1, 1, 0, 1];
        let x = Array2::from_shape_vec(
            (8, 2),
            vec![
                0.0, 0.2, 0.4, 0.16, 0.8, 0.62, 0.2, -0.07, 1.0, 0.95, 1.4, 0.61, 0.6, 0.49, 1.2,
                0.68,
            ],
        )
        .unwrap();
        let weights = vec![1.0, 2.0, 1.0, 1.5, 1.0, 0.5, 1.0, 1.0];
        let data = CoxphData::try_new(time, None, status, x, Some(weights), None, None).unwrap();
        let options = CoxphOptions {
            method,
            ..CoxphOptions::default()
        };
        CoxPHFit::fit(data, options).unwrap()
    }

    #[test]
    fn a_lone_subject_at_risk_has_exactly_zero_information() {
        for scale in [1.0, 31.7, -58.3, 1e3] {
            for method in [TieMethod::Breslow, TieMethod::Efron] {
                let time = vec![1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0];
                let status = vec![1, 1, 1, 0, 1, 1, 0, 1];
                let x = Array2::from_shape_fn((8, 2), |(i, j)| {
                    scale * (0.37 * i as f64 - 0.11 * j as f64).sin()
                });
                let data = CoxphData::try_new(time, None, status, x, None, None, None).unwrap();
                let options = CoxphOptions {
                    method,
                    ..CoxphOptions::default()
                };
                let fit = CoxPHFit::fit(data, options).unwrap();
                let detail = coxph_detail(&fit, false).unwrap();
                assert_eq!(detail.nrisk.last(), Some(&1));
                let lone = detail.imat.last().unwrap();
                assert!(
                    lone.iter().flatten().all(|&value| value == 0.0),
                    "{scale} {method:?}: {lone:?}"
                );
            }
        }
    }

    #[test]
    fn detail_sums_reproduce_the_score_and_information() {
        for method in [TieMethod::Breslow, TieMethod::Efron] {
            let fit = fitted(method);
            let detail = coxph_detail(&fit, true).unwrap();
            assert_eq!(detail.time, vec![1.0, 2.0, 4.0, 6.0]);
            assert_eq!(detail.nevent, vec![1, 2, 2, 1]);
            assert_eq!(detail.nrisk, vec![8, 7, 4, 1]);
            for i in 0..2 {
                let total: f64 = detail.score.iter().map(|row| row[i]).sum();
                assert!((total - fit.first[i]).abs() < 1e-8, "{method:?}: {total}");
            }
            let mut info = [[0.0; 2]; 2];
            for block in &detail.imat {
                for i in 0..2 {
                    for k in 0..2 {
                        info[i][k] += block[i][k];
                    }
                }
            }
            let det = info[0][0] * info[1][1] - info[0][1] * info[1][0];
            let inverse = [
                [info[1][1] / det, -info[0][1] / det],
                [-info[1][0] / det, info[0][0] / det],
            ];
            let model_variance = fit.naive_var.as_ref().unwrap();
            for (i, row) in inverse.iter().enumerate() {
                for (k, value) in row.iter().enumerate() {
                    assert!((value - model_variance[(i, k)]).abs() < 1e-8);
                }
            }
            let basehaz = fit.basehaz(true).unwrap();
            let mut cumulative = 0.0;
            for (g, h) in detail.hazard.iter().enumerate() {
                cumulative += h;
                let position = basehaz
                    .time
                    .iter()
                    .position(|&t| t == detail.time[g])
                    .unwrap();
                assert!((basehaz.hazard[position] - cumulative).abs() < 1e-12);
            }
            let riskmat = detail.riskmat.unwrap();
            assert_eq!(riskmat[3], vec![1, 1, 0, 0]);
            assert_eq!(detail.wtrisk.len(), 4);
            assert_eq!(detail.nevent_wt[1], 3.0);
        }
    }

    #[test]
    fn breslow_ties_keep_weighted_moments_and_per_death_hazard_variance() {
        // Three tied deaths have weight 6, while all four risk-set rows have
        // weight 10. At beta=0 the hazard is 6/10, but its variance is
        // 3 * (2/10)^2, not (6/10)^2. The second stratum doubles the weights
        // and shifts both covariates without changing either hazard quantity.
        for counting in [false, true] {
            let data = CoxphData::try_new(
                vec![1.; 8],
                counting.then(|| vec![-1., -2., 0., -3., -1., -2., 0., -3.]),
                vec![1, 1, 1, 0, 1, 1, 1, 0],
                ndarray::arr2(&[
                    [0., 0.],
                    [1., 2.],
                    [0., 1.],
                    [1., 0.],
                    [10., 10.],
                    [11., 12.],
                    [10., 11.],
                    [11., 10.],
                ]),
                Some(vec![1., 2., 3., 4., 2., 4., 6., 8.]),
                Some(vec![7, 7, 7, 7, 19, 19, 19, 19]),
                None,
            )
            .unwrap();
            let fit = CoxPHFit::fit(
                data,
                CoxphOptions {
                    method: TieMethod::Breslow,
                    init: Some(vec![0., 0.]),
                    iter_max: 0,
                    ..CoxphOptions::default()
                },
            )
            .unwrap();
            let mut x = fit.x.clone();
            for (mut column, &center) in x.columns_mut().into_iter().zip(&fit.means) {
                column -= center;
            }
            for detail in [
                coxph_detail(&fit, true).unwrap(),
                log_detail(&fit, true, &x).unwrap(),
            ] {
                assert_eq!(detail.time, vec![1., 1.]);
                assert_eq!(detail.nevent, vec![3, 3]);
                assert_eq!(detail.nrisk, vec![4, 4]);
                assert_eq!(detail.strata, Some(vec![7, 19]));
                assert_eq!(
                    detail.riskmat,
                    Some(vec![
                        vec![1, 0],
                        vec![1, 0],
                        vec![1, 0],
                        vec![1, 0],
                        vec![0, 1],
                        vec![0, 1],
                        vec![0, 1],
                        vec![0, 1],
                    ])
                );
                for group in 0..2 {
                    let weight = (group + 1) as f64;
                    assert_close(detail.hazard[group], 0.6, 1e-12);
                    assert_close(detail.varhaz[group], 0.12, 1e-12);
                    assert_close(detail.wtrisk[group], 10. * weight, 1e-12);
                    assert_close(detail.nevent_wt[group], 6. * weight, 1e-12);
                    for (j, mean) in [0.6, 0.7].iter().enumerate() {
                        assert_close(detail.means[group][j], mean + 10. * group as f64, 1e-12);
                        assert_close(detail.score[group][j], [-1.6, 2.8][j] * weight, 1e-12);
                        for k in 0..2 {
                            let information = [[1.44, -0.12], [-0.12, 3.66]][j][k];
                            assert_close(detail.imat[group][j][k], information * weight, 1e-11);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn breslow_ties_preserve_finite_information_for_large_covariates() {
        let n = 1000;
        for (magnitude, weight) in [(1e152, 1.0), (1e190, 1e-80)] {
            let data =
                CoxphData::try_new(
                    vec![1.0; n],
                    None,
                    vec![1; n],
                    Array2::from_shape_fn((n, 1), |(row, _)| {
                        if row % 2 == 0 { magnitude } else { -magnitude }
                    }),
                    Some(vec![weight; n]),
                    None,
                    None,
                )
                .unwrap();
            let fit = CoxPHFit::fit(
                data,
                CoxphOptions {
                    method: TieMethod::Breslow,
                    init: Some(vec![0.0]),
                    iter_max: 0,
                    ..Default::default()
                },
            )
            .unwrap();
            let detail = coxph_detail(&fit, false).unwrap();
            let expected = (weight * magnitude) * magnitude * n as f64;
            assert!(detail.imat[0][0][0].is_finite());
            assert_close(detail.imat[0][0][0] / expected, 1.0, 1e-12);
            assert_close(detail.hazard[0], 1.0, 1e-12);
            assert_close(detail.varhaz[0], 1.0 / n as f64, 1e-12);
        }
    }

    fn counting_fit_at_r_coefficients(shift: f64) -> CoxPHFit {
        let time = vec![15.0, 4.0, 25.0, 8.0, 18.0, 6.0, 9.0, 14.0, 11.0, 64.0, 19.0];
        let entry = vec![9.0, 2.0, 5.0, 1.0, 14.0, 3.0, 7.0, 6.0, 3.0, 39.0, 2.0];
        let status = vec![1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1];
        let x1 = [
            -3.397587783734524,
            -4.001456275604981,
            1.2485501179741572,
            -1.922243349085923,
            -0.6191833991904704,
            0.9541844726560894,
            0.9722226187833938,
            -2.083451024212451,
            -0.557594058080056,
            -6.582305367737362,
            0.9175209607015593,
        ];
        let x2 = [
            -1.2399609396099633,
            -0.9612195837228918,
            -0.36802848351666784,
            -0.29505277170923994,
            -0.432759419947449,
            3.636570321763567,
            -1.5241526403027048,
            1.3906982107759198,
            1.1836246992905952,
            2.3943458650099303,
            -1.2770581196683075,
        ];
        let x = Array2::from_shape_fn((11, 2), |(i, j)| if j == 0 { x1[i] + shift } else { x2[i] });
        let data = CoxphData::try_new(time, Some(entry), status, x, None, None, None).unwrap();
        let options = CoxphOptions {
            init: Some(vec![-2.729510672, 2.391046607]),
            iter_max: 0,
            ..CoxphOptions::default()
        };
        CoxPHFit::fit(data, options).unwrap()
    }

    fn assert_close(actual: f64, expected: f64, rtol: f64) {
        assert!(
            (actual - expected).abs() <= rtol * expected.abs(),
            "{actual} vs {expected}"
        );
    }

    #[test]
    fn detail_of_counting_data_keeps_small_risk_sets_exact() {
        let detail = coxph_detail(&counting_fit_at_r_coefficients(0.0), false).unwrap();
        assert_eq!(
            detail.time,
            vec![4.0, 6.0, 14.0, 15.0, 18.0, 19.0, 25.0, 64.0]
        );
        let hazard = [
            0.0117538131278798,
            0.118360346872988,
            0.00829441948728503,
            0.131628388009271,
            37.3485109236605,
            4126.13694309023,
            5284.90450618274,
            3.73036555845107e-09,
        ];
        let mean_x1 = [
            -3.57205179183823,
            0.322744313035974,
            -2.16596152280981,
            -3.38773850910569,
            -0.60293423955203,
            1.17596870246578,
            1.24855011797416,
            -6.58230536773736,
        ];
        let wtrisk = [
            85.0787730858182,
            8.44877550986816,
            120.562988348124,
            7.59714538120428,
            0.0267748291770983,
            0.000242357443243525,
            0.000189218177704084,
            268070242.535486,
        ];
        for g in 0..8 {
            assert_close(detail.hazard[g], hazard[g], 1e-12);
            assert_close(detail.means[g][0], mean_x1[g], 1e-12);
            assert_close(detail.wtrisk[g], wtrisk[g], 1e-12);
        }
        assert_close(detail.varhaz[5], 17025006.073134, 1e-12);
    }

    #[test]
    fn detail_centres_the_covariates_at_the_fit_means() {
        let detail = coxph_detail(&counting_fit_at_r_coefficients(1e6), false).unwrap();
        let imat = &detail.imat[4];
        assert_close(imat[0][0], 0.029075474044559, 1e-8);
        assert_close(imat[1][0], -0.00170079031707362, 1e-8);
        assert_close(imat[0][1], -0.00170079031707362, 1e-8);
        assert_close(imat[1][1], 0.00144288193816428, 1e-8);
        assert_close(detail.means[4][0], 999999.397065761, 1e-14);
        let total: f64 = detail.imat.iter().flatten().flatten().sum();
        assert_close(total, 14.3540251466645, 1e-8);
    }

    #[test]
    fn exact_fits_have_no_detail() {
        let fit = {
            let data = CoxphData::try_new(
                vec![1.0, 2.0, 3.0],
                None,
                vec![1, 1, 0],
                Array2::from_shape_vec((3, 1), vec![0.1, 0.5, 0.9]).unwrap(),
                None,
                None,
                None,
            )
            .unwrap();
            CoxPHFit::fit(
                data,
                CoxphOptions {
                    method: TieMethod::Exact,
                    ..CoxphOptions::default()
                },
            )
            .unwrap()
        };
        assert!(coxph_detail(&fit, false).is_err());
    }
}
