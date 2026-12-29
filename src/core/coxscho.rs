use crate::core::risk_sweep::{StratumSweep, sort_rows_by_time};
use crate::core::strata_order::{DenseGroups, SurvResponse};
use crate::error::SurvivalResult;
use crate::internal::typed_inputs::{CountingProcessData, SurvivalData};
use crate::internal::validation::validate_binary_i32;
use crate::regression::TieMethod;
use crate::scoring::validate_score_inputs;
use ndarray::ArrayView2;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::borrow::Cow;

#[doc = " Schoenfeld residuals, one row per event in order of (stratum, time)."]
#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CoxschoResiduals {
    #[doc = " Event time of each row."]
    #[pyo3(get)]
    pub time: Vec<f64>,
    #[doc = " Row index into the input data of each event."]
    #[pyo3(get)]
    pub index: Vec<usize>,
    #[doc = " Stratum label of each event."]
    #[pyo3(get)]
    pub strata: Vec<i32>,
    #[doc = " `n_events x p` residual matrix `x - xbar(t)` (unweighted)."]
    #[pyo3(get)]
    pub residuals: Vec<Vec<f64>>,
}

pub fn schoenfeld_residuals(
    response: SurvResponse<'_>,
    covariates: ArrayView2<'_, f64>,
    score: &[f64],
    weights: Option<&[f64]>,
    strata: Option<&[i32]>,
    method: TieMethod,
) -> SurvivalResult<CoxschoResiduals> {
    match response {
        SurvResponse::Right(data) => SurvivalData::validate_parts(&data.time, &data.status)?,
        SurvResponse::Counting(data) => {
            CountingProcessData::validate_parts(&data.start, &data.stop, &data.event)?;
        }
    }
    let start = response.start();
    let stop = response.stop();
    let event = response.status();
    let n = stop.len();
    validate_binary_i32(event, "event")?;
    validate_score_inputs(n, covariates, score, weights, strata)?;
    method.reject_exact("schoenfeld")?;
    let weights = match weights {
        Some(w) => Cow::Borrowed(w),
        None => Cow::Owned(vec![1.0; n]),
    };
    let strata = match strata {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(vec![0; n]),
    };
    Ok(coxscho(
        start, stop, event, covariates, score, &weights, &strata, method,
    ))
}

struct StratumScho {
    time: Vec<f64>,
    index: Vec<usize>,
    strata: Vec<i32>,
    residuals: Vec<Vec<f64>>,
}

fn coxscho_stratum(
    rows: &[usize],
    start: Option<&[f64]>,
    stop: &[f64],
    event: &[i32],
    covariates: ArrayView2<'_, f64>,
    x_flat: &[f64],
    score: &[f64],
    weights: &[f64],
    strata: &[i32],
    efron: bool,
) -> StratumScho {
    let nvar = covariates.ncols();
    let nevents = rows.iter().filter(|&&r| event[r] == 1).count();
    let mut time = Vec::with_capacity(nevents);
    let mut index = Vec::with_capacity(nevents);
    let mut strata_out = Vec::with_capacity(nevents);
    let mut residuals = Vec::with_capacity(nevents);
    if nevents == 0 {
        return StratumScho {
            time,
            index,
            strata: strata_out,
            residuals,
        };
    }
    let sweep = StratumSweep {
        stop,
        entry: start,
        status: event,
        x: covariates,
        weights,
        risk: score,
        rows,
        second_moments: false,
    };
    let mut mean = vec![0.0; nvar];
    sweep.for_each_death_time_opts(efron, |death| {
        let ndead = death.ndead();
        let steps = if efron { ndead } else { 1 };
        if steps == 1 {
            let inv = 1.0 / death.risk_set.denom;
            for (m, &a) in mean.iter_mut().zip(&death.risk_set.a) {
                *m = a * inv;
            }
        } else {
            let d = ndead as f64;
            let mut sum_inv = 0.0;
            let mut sum_share_inv = 0.0;
            for j in 0..steps {
                let frac = j as f64 / d;
                let inv = 1.0 / (death.risk_set.denom - death.tied.denom * frac);
                sum_inv += inv;
                sum_share_inv += (1.0 - frac) * inv;
            }
            let inv_steps = 1.0 / d;
            for ((m, &a), &a2) in mean.iter_mut().zip(&death.risk_set.a).zip(&death.tied.a) {
                *m = ((a - a2) * sum_inv + a2 * sum_share_inv) * inv_steps;
            }
        }
        for &row in death.deaths.iter().rev() {
            let xr = &x_flat[row * nvar..(row + 1) * nvar];
            let mut res = Vec::with_capacity(nvar);
            for (&xv, &mv) in xr.iter().zip(&mean) {
                res.push(xv - mv);
            }
            time.push(stop[row]);
            index.push(row);
            strata_out.push(strata[row]);
            residuals.push(res);
        }
    });
    time.reverse();
    index.reverse();
    strata_out.reverse();
    residuals.reverse();
    StratumScho {
        time,
        index,
        strata: strata_out,
        residuals,
    }
}

fn concat_strata(parts: Vec<StratumScho>) -> CoxschoResiduals {
    if parts.len() == 1 {
        let p = parts.into_iter().next().expect("one stratum");
        return CoxschoResiduals {
            time: p.time,
            index: p.index,
            strata: p.strata,
            residuals: p.residuals,
        };
    }
    let total: usize = parts.iter().map(|p| p.time.len()).sum();
    let mut time = Vec::with_capacity(total);
    let mut index = Vec::with_capacity(total);
    let mut strata = Vec::with_capacity(total);
    let mut residuals = Vec::with_capacity(total);
    for p in parts {
        time.extend(p.time);
        index.extend(p.index);
        strata.extend(p.strata);
        residuals.extend(p.residuals);
    }
    CoxschoResiduals {
        time,
        index,
        strata,
        residuals,
    }
}
pub(crate) fn coxscho(
    start: Option<&[f64]>,
    stop: &[f64],
    event: &[i32],
    covariates: ArrayView2<'_, f64>,
    score: &[f64],
    weights: &[f64],
    strata: &[i32],
    method: TieMethod,
) -> CoxschoResiduals {
    let n = stop.len();
    if n == 0 {
        return CoxschoResiduals {
            time: Vec::new(),
            index: Vec::new(),
            strata: Vec::new(),
            residuals: Vec::new(),
        };
    }
    let efron = method.is_efron();
    let x_layout = covariates.as_standard_layout();
    let x_flat = x_layout.as_slice().expect("standard layout");
    let groups = DenseGroups::new(strata);
    if groups.count == 1 {
        let rows = sort_rows_by_time(stop, &(0..n).collect::<Vec<_>>());
        return concat_strata(vec![coxscho_stratum(
            &rows, start, stop, event, covariates, x_flat, score, weights, strata, efron,
        )]);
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
        let sorted = sort_rows_by_time(stop, rows);
        coxscho_stratum(
            &sorted, start, stop, event, covariates, x_flat, score, weights, strata, efron,
        )
    };
    let parts: Vec<StratumScho> = if n >= 16_384 {
        buckets.par_iter().map(|b| run_bucket(b)).collect()
    } else {
        buckets.iter().map(|b| run_bucket(b)).collect()
    };
    concat_strata(parts)
}

/// [`coxscho`] for rows already in its stable (stratum, stop) order: the
/// order a fit's sorted rows keep, so a fit passes them instead of sorting.
pub(crate) fn coxscho_ordered(
    order: &[usize],
    start: Option<&[f64]>,
    stop: &[f64],
    event: &[i32],
    covariates: ArrayView2<'_, f64>,
    score: &[f64],
    weights: &[f64],
    strata: &[i32],
    method: TieMethod,
) -> CoxschoResiduals {
    let n = order.len();
    if n == 0 {
        return CoxschoResiduals {
            time: Vec::new(),
            index: Vec::new(),
            strata: Vec::new(),
            residuals: Vec::new(),
        };
    }
    let efron = method.is_efron();
    let x_layout = covariates.as_standard_layout();
    let x_flat = x_layout.as_slice().expect("standard layout");
    let mut spans = Vec::new();
    let mut first = 0;
    while first < n {
        let label = strata[order[first]];
        let last = first + order[first..].partition_point(|&row| strata[row] == label);
        spans.push((first, last));
        first = last;
    }
    let run_span = |&(s, e): &(usize, usize)| {
        coxscho_stratum(
            &order[s..e],
            start,
            stop,
            event,
            covariates,
            x_flat,
            score,
            weights,
            strata,
            efron,
        )
    };
    let parts: Vec<StratumScho> = if spans.len() >= 2 && n >= 16_384 {
        spans.par_iter().map(run_span).collect()
    } else {
        spans.iter().map(run_span).collect()
    };
    concat_strata(parts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::internal::typed_inputs::{CountingProcessData, SurvivalData};
    use ndarray::array;

    #[test]
    fn residual_is_covariate_minus_risk_weighted_mean() {
        let stop = [3.0, 1.0, 2.0, 2.0];
        let event = [1, 1, 0, 1];
        let covar = array![[1.0], [2.0], [3.0], [4.0]];
        let score = [1.0, 2.0, 0.5, 1.5];
        let data = SurvivalData::try_new(stop.to_vec(), event.to_vec()).unwrap();
        let out = schoenfeld_residuals(
            SurvResponse::Right(&data),
            covar.view(),
            &score,
            None,
            None,
            TieMethod::Breslow,
        )
        .unwrap();
        assert_eq!(out.time, vec![1.0, 2.0, 3.0]);
        assert_eq!(out.index, vec![1, 3, 0]);
        let xbar1 = (1.0 + 4.0 + 1.5 + 6.0) / 5.0;
        let xbar2 = (1.0 + 1.5 + 6.0) / 3.0;
        let expected = [2.0 - xbar1, 4.0 - xbar2, 1.0 - 1.0];
        for (row, expected) in expected.iter().enumerate() {
            assert!((out.residuals[row][0] - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn efron_averages_the_tied_pseudo_risk_sets() {
        let stop = [1.0, 1.0, 2.0];
        let event = [1, 1, 0];
        let covar = array![[0.0], [1.0], [2.0]];
        let score = [1.0, 1.0, 1.0];
        let data = SurvivalData::try_new(stop.to_vec(), event.to_vec()).unwrap();
        let out = schoenfeld_residuals(
            SurvResponse::Right(&data),
            covar.view(),
            &score,
            None,
            None,
            TieMethod::Efron,
        )
        .unwrap();
        let mean = (1.0 + 1.25) / 2.0;
        assert!((out.residuals[0][0] - (0.0 - mean)).abs() < 1e-12);
        assert!((out.residuals[1][0] - (1.0 - mean)).abs() < 1e-12);
    }

    #[test]
    fn strata_and_weights_enter_the_means() {
        let stop = [1.0, 2.0, 1.0, 2.0];
        let event = [1, 0, 1, 0];
        let covar = array![[1.0], [3.0], [10.0], [20.0]];
        let score = [1.0; 4];
        let weights = [1.0, 3.0, 1.0, 1.0];
        let data = SurvivalData::try_new(stop.to_vec(), event.to_vec()).unwrap();
        let out = schoenfeld_residuals(
            SurvResponse::Right(&data),
            covar.view(),
            &score,
            Some(&weights),
            Some(&[1, 1, 2, 2]),
            TieMethod::Breslow,
        )
        .unwrap();
        assert_eq!(out.strata, vec![1, 2]);
        assert!((out.residuals[0][0] - (1.0 - (1.0 + 9.0) / 4.0)).abs() < 1e-12);
        assert!((out.residuals[1][0] - (10.0 - 15.0)).abs() < 1e-12);
    }

    #[test]
    fn counting_process_start_times_limit_the_risk_set() {
        let start = [0.0, 1.5, 0.0];
        let stop = [1.0, 3.0, 3.0];
        let event = [1, 1, 0];
        let covar = array![[0.0], [2.0], [4.0]];
        let data =
            CountingProcessData::try_new(start.to_vec(), stop.to_vec(), event.to_vec()).unwrap();
        let out = schoenfeld_residuals(
            SurvResponse::Counting(&data),
            covar.view(),
            &[1.0; 3],
            None,
            None,
            TieMethod::Breslow,
        )
        .unwrap();
        assert!((out.residuals[0][0] - (0.0 - 2.0)).abs() < 1e-12);
        assert!((out.residuals[1][0] - (2.0 - 3.0)).abs() < 1e-12);
    }
}
