use crate::constants::{COX_CONVERGENCE_TOLERANCE, COX_RANK_TOLERANCE};
use crate::core::strata_order::{DenseGroups, validate_intervals, weighted_rowsum};
use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::matrix::matrix_rows;
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatMatrix, FloatVec, IntVec};
use crate::regression::cox_optimizer::{CoxFitBuilder, TieMethod};
use crate::regression::coxph::{CoxPHFit, CoxphData, CoxphOptions};
use ndarray::{Array2, ArrayView2, Axis};
use pyo3::prelude::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UnstratifiedMethod {
    Prentice,
    SelfPrentice,
    LinYing,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BorganMethod {
    I,
    II,
}

fn normalized(value: &str) -> String {
    value
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

impl UnstratifiedMethod {
    #[cfg(feature = "python")]
    fn parse(value: &str) -> SurvivalResult<Self> {
        match normalized(value).as_str() {
            "prentice" => Ok(Self::Prentice),
            "selfprentice" => Ok(Self::SelfPrentice),
            "linying" => Ok(Self::LinYing),
            _ => Err(SurvivalError::invalid_input(
                "method must be 'Prentice', 'SelfPrentice', or 'LinYing'",
            )),
        }
    }

    fn r_name(self) -> &'static str {
        match self {
            Self::Prentice => "Prentice",
            Self::SelfPrentice => "SelfPrentice",
            Self::LinYing => "LinYing",
        }
    }
}

impl BorganMethod {
    #[cfg(feature = "python")]
    fn parse(value: &str) -> SurvivalResult<Self> {
        match normalized(value).as_str() {
            "iborgan" => Ok(Self::I),
            "iiborgan" => Ok(Self::II),
            _ => Err(SurvivalError::invalid_input(
                "method must be 'I.Borgan' or 'II.Borgan'",
            )),
        }
    }

    fn r_name(self) -> &'static str {
        match self {
            Self::I => "I.Borgan",
            Self::II => "II.Borgan",
        }
    }
}

#[doc = " `cch`'s estimation method, R's `method`."]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CchMethod {
    Prentice,
    SelfPrentice,
    LinYing,
    IBorgan,
    IIBorgan,
}

impl CchMethod {
    #[doc = " The method R names `value` (`\"Prentice\"`, `\"I.Borgan\"`, ...), ignoring case"]
    #[doc = " and punctuation."]
    pub fn parse(value: &str) -> SurvivalResult<Self> {
        match normalized(value).as_str() {
            "prentice" => Ok(Self::Prentice),
            "selfprentice" => Ok(Self::SelfPrentice),
            "linying" => Ok(Self::LinYing),
            "iborgan" => Ok(Self::IBorgan),
            "iiborgan" => Ok(Self::IIBorgan),
            _ => Err(SurvivalError::invalid_input(
                "method must be 'Prentice', 'SelfPrentice', 'LinYing', 'I.Borgan' or 'II.Borgan'",
            )),
        }
    }

    #[doc = " R's spelling of the method."]
    pub fn r_name(self) -> &'static str {
        match self {
            Self::Prentice => "Prentice",
            Self::SelfPrentice => "SelfPrentice",
            Self::LinYing => "LinYing",
            Self::IBorgan => "I.Borgan",
            Self::IIBorgan => "II.Borgan",
        }
    }
}

#[doc = " The case-cohort sample [`cch`] fits."]
#[derive(Debug, Clone)]
pub struct CchData {
    pub stop: Vec<f64>,
    pub status: Vec<i32>,
    pub covariates: Array2<f64>,
    #[doc = " 1 for the rows of the random subcohort, 0 for the cases outside it."]
    pub subcohort: Vec<i32>,
    pub id: Vec<i64>,
    pub start: Option<Vec<f64>>,
    #[doc = " The 0-based stratum of each row, which the Borgan methods require."]
    pub stratum: Option<Vec<usize>>,
}

#[doc = " The options of [`cch`]."]
#[derive(Debug, Clone)]
pub struct CchOptions {
    #[doc = " The size of the full cohort, or of each stratum's cohort for the Borgan"]
    #[doc = " methods."]
    pub cohort_size: Vec<usize>,
    pub method: CchMethod,
    #[doc = " The robust variance of the LinYing method."]
    pub robust: bool,
}

#[doc = " R's `cch` object: the underlying Cox fit plus the case-cohort variance"]
#[doc = " pieces."]
#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", skip_from_py_object)]
pub struct CchFitResult {
    #[pyo3(get)]
    pub coefficients: Vec<f64>,
    #[doc = " `var`: the case-cohort variance (`naive_var`, or the robust"]
    #[doc = " Lin-Ying variance)."]
    #[pyo3(get)]
    pub var: Vec<Vec<f64>>,
    #[doc = " Model-based variance of the Cox fit plus `phase2var`."]
    #[pyo3(get)]
    pub naive_var: Vec<Vec<f64>>,
    #[doc = " Variance from the phase-two (subcohort) sampling."]
    #[pyo3(get)]
    pub phase2var: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub method: String,
    #[doc = " Cohort size per stratum (one entry when unstratified)."]
    #[pyo3(get)]
    pub cohort_size: Vec<usize>,
    #[doc = " Subcohort size per stratum."]
    #[pyo3(get)]
    pub subcohort_size: Vec<usize>,
    #[pyo3(get)]
    pub stratified: bool,
    #[doc = " Stratum of each input row (Borgan methods)."]
    #[pyo3(get)]
    pub stratum: Option<Vec<usize>>,
    #[pyo3(get)]
    pub robust: bool,
    #[doc = " Borgan's per-stratum optimal allocation fractions (`opt`)."]
    #[pyo3(get)]
    pub opt: Option<Vec<Vec<f64>>>,
    #[doc = " Borgan's phase-two score matrix (`delta`)."]
    #[pyo3(get)]
    pub delta: Option<Vec<Vec<f64>>>,
    #[doc = " Borgan's weighted score residuals collapsed by `id` (`sc`), one row"]
    #[doc = " per id in ascending id order as R's `rowsum` gives them."]
    #[pyo3(get)]
    pub sc: Option<Vec<Vec<f64>>>,
    #[doc = " The Cox fit the estimator is built on.  For Prentice it is the fit"]
    #[doc = " to the augmented data set with its coefficients replaced by the"]
    #[doc = " point estimate, as R does (`fit$coefficients <- fit1$coefficients`)."]
    #[pyo3(get)]
    pub fit: CoxPHFit,
}

fn validate_cch_inputs(
    stop: &[f64],
    status: &[i32],
    covariates: ArrayView2<'_, f64>,
    start: Option<&[f64]>,
    subcohort: &[i32],
    id: &[i64],
    cohort_size: usize,
) -> SurvivalResult<usize> {
    let n = stop.len();
    if n == 0 {
        return Err(SurvivalError::invalid_input("stop must not be empty"));
    }
    for (name, len) in [
        ("status", status.len()),
        ("covariates", covariates.nrows()),
        ("subcohort", subcohort.len()),
        ("id", id.len()),
    ] {
        if len != n {
            return Err(SurvivalError::invalid_input(format!(
                "{name} has {len} rows but stop has {n}"
            )));
        }
    }
    if let Some(values) = start
        && values.len() != n
    {
        return Err(SurvivalError::invalid_input(format!(
            "start has {} rows but stop has {n}",
            values.len()
        )));
    }
    if cohort_size < n {
        return Err(SurvivalError::invalid_input(
            "Number of records greater than cohort size",
        ));
    }
    if status.iter().any(|&value| value != 0 && value != 1) {
        return Err(SurvivalError::invalid_input(
            "status must contain only 0/1 values",
        ));
    }
    if subcohort.iter().any(|&value| value != 0 && value != 1) {
        return Err(SurvivalError::invalid_input(
            "Permissible values for subcohort indicator are 0/1 or TRUE/FALSE",
        ));
    }
    let outside_censored = status
        .iter()
        .zip(subcohort)
        .filter(|&(&event, &sampled)| event == 0 && sampled == 0)
        .count();
    if outside_censored > 0 {
        return Err(SurvivalError::invalid_input(format!(
            "{outside_censored} censored observations not in subcohort"
        )));
    }
    if !id.windows(2).all(|pair| pair[0] < pair[1]) {
        let mut sorted = id.to_vec();
        sorted.sort_unstable();
        if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(SurvivalError::invalid_input(
                "Multiple records per id not allowed",
            ));
        }
    }
    if stop.iter().any(|value| !value.is_finite()) {
        return Err(SurvivalError::invalid_input(
            "stop must contain only finite values",
        ));
    }
    if let Some(values) = start {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(SurvivalError::invalid_input(
                "start must contain only finite values",
            ));
        }
        if values.iter().zip(stop).any(|(&entry, &exit)| entry >= exit) {
            return Err(SurvivalError::invalid_input(
                "every start value must be less than stop",
            ));
        }
    }
    let width = covariates.ncols();
    if width == 0 {
        return Err(SurvivalError::invalid_input(
            "covariates must contain at least one column",
        ));
    }
    if covariates.iter().any(|value| !value.is_finite()) {
        return Err(SurvivalError::invalid_input(
            "covariates must contain only finite values",
        ));
    }
    Ok(width)
}

fn validate_borgan_inputs(
    stop: &[f64],
    status: &[i32],
    covariates: ArrayView2<'_, f64>,
    start: Option<&[f64]>,
    subcohort: &[i32],
    id: &[i64],
    stratum: &[usize],
    cohort_sizes: &[usize],
) -> SurvivalResult<usize> {
    let cohort_size = cohort_sizes.iter().try_fold(0usize, |total, &size| {
        total
            .checked_add(size)
            .ok_or_else(|| SurvivalError::invalid_input("cohort_sizes sum is too large"))
    })?;
    let width = validate_cch_inputs(stop, status, covariates, start, subcohort, id, cohort_size)?;
    if cohort_sizes.is_empty() {
        return Err(SurvivalError::invalid_input(
            "cohort_sizes must not be empty",
        ));
    }
    if cohort_sizes.contains(&0) {
        return Err(SurvivalError::invalid_input(
            "cohort_sizes must contain only positive values",
        ));
    }
    if stratum.len() != stop.len() {
        return Err(SurvivalError::invalid_input(format!(
            "stratum has {} rows but stop has {}",
            stratum.len(),
            stop.len()
        )));
    }
    if stratum.iter().any(|&value| value >= cohort_sizes.len()) {
        return Err(SurvivalError::invalid_input(
            "stratum codes must index every value in cohort_sizes",
        ));
    }
    let mut observed_sizes = vec![0usize; cohort_sizes.len()];
    for &code in stratum {
        observed_sizes[code] += 1;
    }
    if observed_sizes.contains(&0) {
        return Err(SurvivalError::invalid_input(
            "cohort.size and stratum do not match",
        ));
    }
    if observed_sizes
        .iter()
        .zip(cohort_sizes)
        .any(|(&observed, &population)| observed > population)
    {
        return Err(SurvivalError::invalid_input(
            "Population smaller than sample in some strata",
        ));
    }
    Ok(width)
}

fn event_time_delta(stop: &[f64], status: &[i32]) -> f64 {
    let mut prev: Option<f64> = None;
    let mut non_decreasing = true;
    let mut min_diff = f64::INFINITY;
    for (&time, &event) in stop.iter().zip(status) {
        if event != 1 {
            continue;
        }
        if let Some(last) = prev {
            if time < last {
                non_decreasing = false;
                break;
            }
            if time > last {
                let diff = time - last;
                if diff < min_diff {
                    min_diff = diff;
                }
            }
        }
        prev = Some(time);
    }
    if non_decreasing {
        return if min_diff.is_finite() {
            min_diff / 2.0
        } else {
            1.0
        };
    }
    let mut times: Vec<f64> = stop
        .iter()
        .zip(status)
        .filter_map(|(&time, &event)| (event == 1).then_some(time))
        .collect();
    times.sort_unstable_by(f64::total_cmp);
    let mut min_diff = f64::INFINITY;
    for pair in times.windows(2) {
        let diff = pair[1] - pair[0];
        if diff > 0.0 && diff < min_diff {
            min_diff = diff;
        }
    }
    if min_diff.is_finite() {
        min_diff / 2.0
    } else {
        1.0
    }
}

fn gather_rows(covariates: ArrayView2<'_, f64>, rows: &[usize]) -> Array2<f64> {
    let ncols = covariates.ncols();
    if let Some(src) = covariates.as_slice() {
        let mut out = Vec::with_capacity(rows.len() * ncols);
        for &row in rows {
            let start = row * ncols;
            out.extend_from_slice(&src[start..start + ncols]);
        }
        Array2::from_shape_vec((rows.len(), ncols), out).expect("gathered covariate matrix")
    } else {
        covariates.select(Axis(0), rows)
    }
}

fn fit_prentice_coefficients(
    stop: &[f64],
    status: &[i32],
    covariates: ArrayView2<'_, f64>,
    entry: &[f64],
    has_events: bool,
) -> SurvivalResult<Vec<f64>> {
    validate_intervals(entry, stop)?;
    let nvar = covariates.ncols();
    if !has_events {
        return Ok(vec![0.0; nvar]);
    }
    let doscale: Vec<bool> = if let Some(flat) = covariates.as_slice() {
        let mut skip = vec![true; nvar];
        let mut remaining = nvar;
        for row in flat.chunks_exact(nvar) {
            for (flag, &v) in skip.iter_mut().zip(row) {
                if *flag && v != -1.0 && v != 0.0 && v != 1.0 {
                    *flag = false;
                    remaining -= 1;
                }
            }
            if remaining == 0 {
                break;
            }
        }
        skip.into_iter().map(|s| !s).collect()
    } else {
        (0..nvar)
            .map(|col| {
                !covariates
                    .column(col)
                    .iter()
                    .all(|&v| v == -1.0 || v == 0.0 || v == 1.0)
            })
            .collect()
    };
    let mut engine = CoxFitBuilder::new(stop, status, covariates)
        .entry_times(entry)
        .method(TieMethod::Efron)
        .max_iter(20)
        .iterate_empty(false)
        .eps(COX_CONVERGENCE_TOLERANCE)
        .toler(COX_RANK_TOLERANCE)
        .doscale(doscale)
        .initial_beta(vec![0.0; nvar])
        .build()?;
    engine.fit()?;
    let results = engine.results();
    let mut coefficients = results.coefficients;
    let rank = results.info.map_or(results.flag, |info| info[0]);
    if i64::from(rank) < nvar as i64 {
        for (j, coefficient) in coefficients.iter_mut().enumerate() {
            if results.var[(j, j)] == 0.0 {
                *coefficient = f64::NAN;
            }
        }
    }
    Ok(coefficients)
}

struct CoxInput {
    stop: Vec<f64>,
    status: Vec<i32>,
    x: Array2<f64>,
    start: Option<Vec<f64>>,
    offset: Vec<f64>,
    weights: Option<Vec<f64>>,
}

fn fit_cox_with_scores_and<T: Send>(
    input: CoxInput,
    init: Option<Vec<f64>>,
    iter_max: usize,
    post: impl FnOnce(&CoxPHFit, Array2<f64>) -> T + Send,
) -> SurvivalResult<(CoxPHFit, T)> {
    let data = CoxphData::try_new(
        input.stop,
        input.start,
        input.status,
        input.x,
        input.weights,
        None,
        Some(input.offset),
    )?;
    let options = CoxphOptions {
        method: TieMethod::Efron,
        init,
        iter_max,
        // Case-cohort variance corrections use the inverse information from this fit.
        robust: Some(false),
        ..CoxphOptions::default()
    };
    CoxPHFit::fit_with_scores_and(data, options, post)
}

fn validate_positive_stop_for_zero_entry(stop: &[f64]) -> SurvivalResult<()> {
    if let Some(index) = stop.iter().position(|&t| t <= 0.0) {
        return Err(SurvivalError::invalid_input(format!(
            "Stop time must be > start time (row {index}: 0 >= {})",
            stop[index]
        )));
    }
    Ok(())
}

struct CchComputation {
    fit: CoxPHFit,
    phase2var: Array2<f64>,
    naive_var: Array2<f64>,
    var: Array2<f64>,
    robust: bool,
}

fn augmented_fit(
    stop: &[f64],
    status: &[i32],
    covariates: ArrayView2<'_, f64>,
    start: Option<&[f64]>,
    subcohort: &[i32],
    cohort_size: usize,
    prentice: bool,
) -> SurvivalResult<CchComputation> {
    if start.is_none() {
        validate_positive_stop_for_zero_entry(stop)?;
    }
    let case_indices: Vec<usize> = (0..stop.len()).filter(|&i| status[i] == 1).collect();
    let subcohort_indices: Vec<usize> = (0..stop.len()).filter(|&i| subcohort[i] == 1).collect();

    let build_augmented_input = || {
        let total_rows = case_indices.len() + subcohort_indices.len();
        let mut rows = Vec::with_capacity(total_rows);
        rows.extend_from_slice(&case_indices);
        rows.extend_from_slice(&subcohort_indices);
        let mut input = CoxInput {
            stop: Vec::with_capacity(total_rows),
            status: Vec::with_capacity(total_rows),
            x: gather_rows(covariates, &rows),
            start: start.map(|_| Vec::with_capacity(total_rows)),
            offset: Vec::with_capacity(total_rows),
            weights: None,
        };
        for &idx in &case_indices {
            input.stop.push(stop[idx]);
            input.status.push(1);
            if let (Some(dst), Some(src)) = (&mut input.start, start) {
                dst.push(src[idx]);
            }
            input.offset.push(-100.0);
        }
        for &idx in &subcohort_indices {
            input.stop.push(stop[idx]);
            input.status.push(0);
            if let (Some(dst), Some(src)) = (&mut input.start, start) {
                dst.push(src[idx]);
            }
            input.offset.push(0.0);
        }
        input
    };

    let (initial_coefficients, input) = if prentice {
        let run_prentice = || -> SurvivalResult<Vec<f64>> {
            let delta = event_time_delta(stop, status);
            let mut entry = start.map_or_else(|| vec![0.0; stop.len()], |s| s.to_vec());
            for idx in 0..stop.len() {
                if status[idx] == 1 && subcohort[idx] == 0 {
                    let candidate = stop[idx] - delta;
                    entry[idx] = if candidate < stop[idx] {
                        candidate
                    } else {
                        stop[idx].next_down()
                    };
                }
            }
            fit_prentice_coefficients(stop, status, covariates, &entry, !case_indices.is_empty())
        };
        if stop.len() >= 4096 {
            let (coef_res, input) = rayon::join(run_prentice, build_augmented_input);
            (Some(coef_res?), input)
        } else {
            (Some(run_prentice()?), build_augmented_input())
        }
    } else {
        (None, build_augmented_input())
    };

    let n_cases = case_indices.len();
    let phase2_scale = 1.0 - subcohort_indices.len() as f64 / cohort_size as f64;
    let (mut fit, phase2var) = fit_cox_with_scores_and(
        input,
        initial_coefficients.clone(),
        if prentice { 35 } else { 20 },
        |fit, scores| {
            let phase2_scores = scores.slice(ndarray::s![n_cases.., ..]);
            let phase2_rows = phase2_scores.dot(&fit.var);
            phase2_rows.t().dot(&phase2_rows) * phase2_scale
        },
    )?;
    if start.is_none() {
        fit.entry = Some(vec![0.0; fit.n]);
    }
    let naive_var = &fit.var + &phase2var;
    if let Some(coefficients) = initial_coefficients {
        fit.coefficients = coefficients;
    }
    Ok(CchComputation {
        fit,
        phase2var,
        var: naive_var.clone(),
        naive_var,
        robust: false,
    })
}

#[inline]
fn add_upper_outer(gram: &mut [f64], row: &[f64], scale: f64) {
    let width = row.len();
    for i in 0..width {
        let ri = row[i] * scale;
        let gram_row = &mut gram[i * width..(i + 1) * width];
        for j in i..width {
            gram_row[j] += ri * row[j];
        }
    }
}

fn symmetric_from_upper(upper: &[f64], width: usize, scale: f64) -> Array2<f64> {
    let mut mat = vec![0.0; width * width];
    for i in 0..width {
        mat[i * width + i] = upper[i * width + i] * scale;
        for j in (i + 1)..width {
            let v = upper[i * width + j] * scale;
            mat[i * width + j] = v;
            mat[j * width + i] = v;
        }
    }
    Array2::from_shape_vec((width, width), mat).expect("symmetric matrix")
}

fn lin_ying_fit(
    stop: &[f64],
    status: &[i32],
    covariates: ArrayView2<'_, f64>,
    start: Option<&[f64]>,
    subcohort: &[i32],
    cohort_size: usize,
    robust: bool,
) -> SurvivalResult<CchComputation> {
    if start.is_none() {
        validate_positive_stop_for_zero_entry(stop)?;
    }
    let n_events = status.iter().filter(|&&event| event == 1).count();
    let subcohort_size = subcohort.iter().filter(|&&sampled| sampled == 1).count();
    let subcohort_events = (0..stop.len())
        .filter(|&i| status[i] == 1 && subcohort[i] == 1)
        .count();
    let sampled_noncases = subcohort_size - subcohort_events;
    let cohort_noncases = cohort_size - n_events;
    if sampled_noncases == 0 || cohort_noncases == 0 {
        return Err(SurvivalError::invalid_input(
            "LinYing requires at least one sampled noncase and one cohort noncase",
        ));
    }
    let sampling_inverse = cohort_noncases as f64 / sampled_noncases as f64;
    let offsets: Vec<f64> = status
        .iter()
        .map(|&event| {
            if event == 1 {
                0.0
            } else {
                sampling_inverse.ln()
            }
        })
        .collect();
    let (mut fit, (phase2var, robust_gram)) = fit_cox_with_scores_and(
        CoxInput {
            stop: stop.to_vec(),
            status: status.to_vec(),
            x: covariates.to_owned(),
            start: start.map(|s| s.to_vec()),
            offset: offsets,
            weights: None,
        },
        None,
        20,
        |fit, scores| {
            let dfbeta = scores.dot(&fit.var);
            let width = dfbeta.ncols();
            let mut means = vec![0.0; width];
            let mut noncase_count = 0usize;
            let dfbeta_layout = dfbeta.as_standard_layout();
            let dfbeta_flat = dfbeta_layout.as_slice().expect("standard layout");
            for (idx, &event) in status.iter().enumerate() {
                if event == 0 {
                    noncase_count += 1;
                    let row = &dfbeta_flat[idx * width..(idx + 1) * width];
                    for (mean, &val) in means.iter_mut().zip(row) {
                        *mean += val;
                    }
                }
            }
            let inv_noncases = 1.0 / noncase_count as f64;
            for mean in &mut means {
                *mean *= inv_noncases;
            }
            let mut centered_gram = vec![0.0; width * width];
            let mut robust_gram = if robust {
                vec![0.0; width * width]
            } else {
                Vec::new()
            };
            let inv_sampling = 1.0 / sampling_inverse;
            let mut diff = vec![0.0; width];
            for (idx, &event) in status.iter().enumerate() {
                let row = &dfbeta_flat[idx * width..(idx + 1) * width];
                if event == 0 {
                    for k in 0..width {
                        diff[k] = row[k] - means[k];
                    }
                    add_upper_outer(&mut centered_gram, &diff, 1.0);
                }
                if robust {
                    add_upper_outer(
                        &mut robust_gram,
                        row,
                        if event == 0 { inv_sampling } else { 1.0 },
                    );
                }
            }
            let phase2_scale = 1.0 - sampled_noncases as f64 / cohort_noncases as f64;
            let phase2var = symmetric_from_upper(&centered_gram, width, phase2_scale);
            let robust_mat = robust.then(|| symmetric_from_upper(&robust_gram, width, 1.0));
            (phase2var, robust_mat)
        },
    )?;
    if start.is_none() {
        fit.entry = Some(vec![0.0; fit.n]);
    }
    let naive_var = &fit.var + &phase2var;
    let var = match robust_gram {
        Some(rg) => rg + &phase2var,
        None => naive_var.clone(),
    };
    Ok(CchComputation {
        fit,
        phase2var,
        naive_var,
        var,
        robust,
    })
}

struct BorganPhaseTwo {
    variance: Array2<f64>,
    delta: Array2<f64>,
    opt: Vec<Vec<f64>>,
}

fn borgan_phase_two(
    score_rows: ArrayView2<'_, f64>,
    phase2_rows: &[usize],
    row_strata: &[usize],
    sample_sizes: &[usize],
    population_sizes: &[usize],
    sampling_inverse: &[f64],
    model_var: &Array2<f64>,
) -> BorganPhaseTwo {
    let stratum_count = sample_sizes.len();
    let width = model_var.nrows();
    let score_layout = score_rows.as_standard_layout();
    let score_flat = score_layout.as_slice().expect("standard layout");
    let mut means = vec![0.0; stratum_count * width];
    for (&row_idx, &stratum) in phase2_rows.iter().zip(row_strata) {
        let row = &score_flat[row_idx * width..(row_idx + 1) * width];
        let mean = &mut means[stratum * width..(stratum + 1) * width];
        for (m, &value) in mean.iter_mut().zip(row) {
            *m += value;
        }
    }
    for (stratum, &sample_size) in sample_sizes.iter().enumerate() {
        let inv = 1.0 / sample_size as f64;
        for value in &mut means[stratum * width..(stratum + 1) * width] {
            *value *= inv;
        }
    }
    let mat_len = width * width;
    let mut crossproducts = vec![0.0; stratum_count * mat_len];
    let mut diff = vec![0.0; width];
    for (&row_idx, &stratum) in phase2_rows.iter().zip(row_strata) {
        let row = &score_flat[row_idx * width..(row_idx + 1) * width];
        let mean = &means[stratum * width..(stratum + 1) * width];
        for k in 0..width {
            diff[k] = row[k] - mean[k];
        }
        let cp = &mut crossproducts[stratum * mat_len..(stratum + 1) * mat_len];
        add_upper_outer(cp, &diff, 1.0);
    }
    let mut delta = Array2::zeros((width, width));
    let mut opt = vec![vec![0.0; width]; stratum_count];
    for stratum in 0..stratum_count {
        let inv_df = 1.0 / (sample_sizes[stratum] - 1) as f64;
        let cp = &crossproducts[stratum * mat_len..(stratum + 1) * mat_len];
        let crossproduct = symmetric_from_upper(cp, width, inv_df);
        let scale = (sampling_inverse[stratum] - 1.0) * population_sizes[stratum] as f64;
        delta.scaled_add(scale, &crossproduct);
        let stratum_variance = model_var.dot(&crossproduct).dot(model_var);
        for column in 0..width {
            opt[stratum][column] = population_sizes[stratum] as f64
                * stratum_variance[(column, column)].max(0.0).sqrt();
        }
    }
    for column in 0..width {
        let total: f64 = opt.iter().map(|row| row[column]).sum();
        if total > 0.0 {
            for row in opt.iter_mut() {
                row[column] /= total;
            }
        }
    }
    BorganPhaseTwo {
        variance: model_var.dot(&delta).dot(model_var),
        delta,
        opt,
    }
}

struct BorganComputation {
    computation: CchComputation,
    opt: Vec<Vec<f64>>,
    delta: Array2<f64>,
    sc: Vec<Vec<f64>>,
}

fn borgan_fit(
    stop: &[f64],
    status: &[i32],
    covariates: ArrayView2<'_, f64>,
    start: Option<&[f64]>,
    subcohort: &[i32],
    id: &[i64],
    stratum: &[usize],
    cohort_sizes: &[usize],
    method: BorganMethod,
) -> SurvivalResult<BorganComputation> {
    if start.is_none() {
        validate_positive_stop_for_zero_entry(stop)?;
    }
    let observed_n = stop.len();
    let stratum_count = cohort_sizes.len();
    let mut event_counts = vec![0usize; stratum_count];
    let mut sampled_counts = vec![0usize; stratum_count];
    let mut sampled_noncase_counts = vec![0usize; stratum_count];
    for idx in 0..observed_n {
        let s = stratum[idx];
        if status[idx] == 1 {
            event_counts[s] += 1;
        }
        if subcohort[idx] == 1 {
            sampled_counts[s] += 1;
            if status[idx] == 0 {
                sampled_noncase_counts[s] += 1;
            }
        }
    }
    let (sample_sizes, population_sizes) = match method {
        BorganMethod::I => (sampled_counts.clone(), cohort_sizes.to_vec()),
        BorganMethod::II => {
            let noncase_population = cohort_sizes
                .iter()
                .zip(&event_counts)
                .map(|(&population, &events)| population.checked_sub(events))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| {
                    SurvivalError::invalid_input("a stratum has more events than cohort members")
                })?;
            (sampled_noncase_counts.clone(), noncase_population)
        }
    };
    if sample_sizes.iter().any(|&size| size < 2) {
        return Err(SurvivalError::invalid_input(
            "each Borgan sampling stratum requires at least two phase-two rows",
        ));
    }
    if sample_sizes
        .iter()
        .zip(&population_sizes)
        .any(|(&sample, &population)| sample > population)
    {
        return Err(SurvivalError::invalid_input(
            "Population smaller than sample in some strata",
        ));
    }
    let sampling_inverse: Vec<f64> = population_sizes
        .iter()
        .zip(&sample_sizes)
        .map(|(&population, &sample)| population as f64 / sample as f64)
        .collect();

    let (source_indices, cases): (Vec<usize>, Vec<bool>) = match method {
        BorganMethod::I => (0..observed_n)
            .filter(|&i| status[i] == 1)
            .map(|i| (i, true))
            .chain(
                (0..observed_n)
                    .filter(|&i| subcohort[i] == 1)
                    .map(|i| (i, false)),
            )
            .unzip(),
        BorganMethod::II => (0..observed_n).map(|i| (i, status[i] == 1)).unzip(),
    };
    let case_offset = match method {
        BorganMethod::I => -100.0,
        BorganMethod::II => 0.0,
    };
    let input = CoxInput {
        stop: source_indices.iter().map(|&i| stop[i]).collect(),
        status: cases.iter().map(|&case| i32::from(case)).collect(),
        x: gather_rows(covariates, &source_indices),
        start: start.map(|src| source_indices.iter().map(|&i| src[i]).collect()),
        offset: cases
            .iter()
            .map(|&case| if case { case_offset } else { 0.0 })
            .collect(),
        weights: Some(
            source_indices
                .iter()
                .zip(&cases)
                .map(|(&i, &case)| {
                    if case {
                        1.0
                    } else {
                        sampling_inverse[stratum[i]]
                    }
                })
                .collect(),
        ),
    };
    let n_total_rows = source_indices.len();
    let phase2_rows: Vec<usize> = match method {
        BorganMethod::I => (cases.iter().filter(|&&case| case).count()..n_total_rows).collect(),
        BorganMethod::II => (0..observed_n).filter(|&i| status[i] == 0).collect(),
    };
    let phase2_strata: Vec<usize> = phase2_rows
        .iter()
        .map(|&row| stratum[source_indices[row]])
        .collect();
    let id_groups = if id.windows(2).all(|pair| pair[0] < pair[1]) {
        DenseGroups {
            ids: source_indices,
            count: observed_n,
        }
    } else {
        let mut order: Vec<usize> = (0..observed_n).collect();
        order.sort_unstable_by_key(|&i| id[i]);
        let mut rank_of = vec![0usize; observed_n];
        for (rank, &idx) in order.iter().enumerate() {
            rank_of[idx] = rank;
        }
        let ids: Vec<usize> = source_indices.iter().map(|&idx| rank_of[idx]).collect();
        DenseGroups {
            ids,
            count: observed_n,
        }
    };
    let (mut fit, (phase_two, sc_rows)) =
        fit_cox_with_scores_and(input, None, 25, |fit, score_rows| {
            let compute_phase2 = || {
                borgan_phase_two(
                    score_rows.view(),
                    &phase2_rows,
                    &phase2_strata,
                    &sample_sizes,
                    &population_sizes,
                    &sampling_inverse,
                    &fit.var,
                )
            };
            let compute_sc = || {
                let sc = weighted_rowsum(score_rows.view(), Some(&fit.weights), &id_groups);
                matrix_rows(&sc)
            };
            if score_rows.nrows() >= 32_768 {
                rayon::join(compute_phase2, compute_sc)
            } else {
                (compute_phase2(), compute_sc())
            }
        })?;
    if start.is_none() {
        fit.entry = Some(vec![0.0; fit.n]);
    }
    let naive_var = &fit.var + &phase_two.variance;
    Ok(BorganComputation {
        computation: CchComputation {
            fit,
            phase2var: phase_two.variance,
            var: naive_var.clone(),
            naive_var,
            robust: false,
        },
        opt: phase_two.opt,
        delta: phase_two.delta,
        sc: sc_rows,
    })
}

struct CchMetadata {
    method: String,
    subcohort_size: Vec<usize>,
    cohort_size: Vec<usize>,
    stratum: Option<Vec<usize>>,
    opt: Option<Vec<Vec<f64>>>,
    delta: Option<Array2<f64>>,
    sc: Option<Vec<Vec<f64>>>,
}

fn finish(computation: CchComputation, metadata: CchMetadata) -> CchFitResult {
    CchFitResult {
        coefficients: computation.fit.coefficients.clone(),
        var: matrix_rows(&computation.var),
        naive_var: matrix_rows(&computation.naive_var),
        phase2var: matrix_rows(&computation.phase2var),
        method: metadata.method,
        cohort_size: metadata.cohort_size,
        subcohort_size: metadata.subcohort_size,
        stratified: metadata.stratum.is_some(),
        stratum: metadata.stratum,
        robust: computation.robust,
        opt: metadata.opt,
        delta: metadata.delta.as_ref().map(matrix_rows),
        sc: metadata.sc,
        fit: computation.fit,
    }
}

#[doc = " R's `cch`: a Cox model fitted to case-cohort data, with the variance of the"]
#[doc = " chosen method."]
pub fn cch(data: CchData, options: CchOptions) -> SurvivalResult<CchFitResult> {
    let CchData {
        stop,
        status,
        covariates,
        subcohort,
        id,
        start,
        stratum,
    } = data;
    let unstratified = match options.method {
        CchMethod::Prentice => UnstratifiedMethod::Prentice,
        CchMethod::SelfPrentice => UnstratifiedMethod::SelfPrentice,
        CchMethod::LinYing => UnstratifiedMethod::LinYing,
        CchMethod::IBorgan | CchMethod::IIBorgan => {
            let stratum = stratum.ok_or_else(|| {
                SurvivalError::invalid_input("the Borgan methods require a stratum")
            })?;
            let borgan = if options.method == CchMethod::IBorgan {
                BorganMethod::I
            } else {
                BorganMethod::II
            };
            return cch_stratified(
                stop,
                status,
                covariates,
                subcohort,
                id,
                stratum,
                options.cohort_size,
                start,
                borgan,
            );
        }
    };
    if stratum.is_some() {
        return Err(SurvivalError::invalid_input(
            "a stratum is used only by the Borgan methods",
        ));
    }
    let [cohort_size] = options.cohort_size[..] else {
        return Err(SurvivalError::invalid_input(
            "cohort_size must be one size without strata",
        ));
    };
    cch_unstratified(
        stop,
        status,
        covariates,
        subcohort,
        id,
        cohort_size,
        start,
        unstratified,
        options.robust,
    )
}

fn cch_unstratified(
    stop: Vec<f64>,
    status: Vec<i32>,
    covariates: Array2<f64>,
    subcohort: Vec<i32>,
    id: Vec<i64>,
    cohort_size: usize,
    start: Option<Vec<f64>>,
    method: UnstratifiedMethod,
    robust: bool,
) -> SurvivalResult<CchFitResult> {
    let covariates = covariates.view();
    validate_cch_inputs(
        &stop,
        &status,
        covariates,
        start.as_deref(),
        &subcohort,
        &id,
        cohort_size,
    )?;
    let subcohort_size = subcohort.iter().filter(|&&sampled| sampled == 1).count();
    let computation = match method {
        UnstratifiedMethod::Prentice => augmented_fit(
            &stop,
            &status,
            covariates,
            start.as_deref(),
            &subcohort,
            cohort_size,
            true,
        )?,
        UnstratifiedMethod::SelfPrentice => augmented_fit(
            &stop,
            &status,
            covariates,
            start.as_deref(),
            &subcohort,
            cohort_size,
            false,
        )?,
        UnstratifiedMethod::LinYing => lin_ying_fit(
            &stop,
            &status,
            covariates,
            start.as_deref(),
            &subcohort,
            cohort_size,
            robust,
        )?,
    };
    Ok(finish(
        computation,
        CchMetadata {
            method: method.r_name().to_string(),
            subcohort_size: vec![subcohort_size],
            cohort_size: vec![cohort_size],
            stratum: None,
            opt: None,
            delta: None,
            sc: None,
        },
    ))
}

fn cch_stratified(
    stop: Vec<f64>,
    status: Vec<i32>,
    covariates: Array2<f64>,
    subcohort: Vec<i32>,
    id: Vec<i64>,
    stratum: Vec<usize>,
    cohort_sizes: Vec<usize>,
    start: Option<Vec<f64>>,
    method: BorganMethod,
) -> SurvivalResult<CchFitResult> {
    let covariates = covariates.view();
    validate_borgan_inputs(
        &stop,
        &status,
        covariates,
        start.as_deref(),
        &subcohort,
        &id,
        &stratum,
        &cohort_sizes,
    )?;
    let mut subcohort_size = vec![0usize; cohort_sizes.len()];
    for &s in &stratum {
        subcohort_size[s] += 1;
    }
    let borgan = borgan_fit(
        &stop,
        &status,
        covariates,
        start.as_deref(),
        &subcohort,
        &id,
        &stratum,
        &cohort_sizes,
        method,
    )?;
    Ok(finish(
        borgan.computation,
        CchMetadata {
            method: method.r_name().to_string(),
            subcohort_size,
            cohort_size: cohort_sizes,
            stratum: Some(stratum),
            opt: Some(borgan.opt),
            delta: Some(borgan.delta),
            sc: Some(borgan.sc),
        },
    ))
}

#[doc = " Python binding of [`cch`]."]
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (stop, status, covariates, subcohort, id, cohort_size, start=None, method="Prentice", robust=false))]
pub(crate) fn cch_fit(
    py: Python<'_>,
    stop: FloatVec,
    status: IntVec,
    covariates: FloatMatrix,
    subcohort: IntVec,
    id: Vec<i64>,
    cohort_size: usize,
    start: Option<FloatVec>,
    method: &str,
    robust: bool,
) -> PyResult<CchFitResult> {
    let method = UnstratifiedMethod::parse(method)?;
    Ok(py.detach(|| {
        cch_unstratified(
            stop.into_inner(),
            status.into_inner(),
            covariates.into_inner(),
            subcohort.into_inner(),
            id,
            cohort_size,
            start.map(FloatVec::into_inner),
            method,
            robust,
        )
    })?)
}

#[doc = " Python binding of [`cch`] for the Borgan methods."]
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (stop, status, covariates, subcohort, id, stratum, cohort_sizes, start=None, method="I.Borgan"))]
pub(crate) fn cch_borgan_fit(
    py: Python<'_>,
    stop: FloatVec,
    status: IntVec,
    covariates: FloatMatrix,
    subcohort: IntVec,
    id: Vec<i64>,
    stratum: Vec<usize>,
    cohort_sizes: Vec<usize>,
    start: Option<FloatVec>,
    method: &str,
) -> PyResult<CchFitResult> {
    let method = BorganMethod::parse(method)?;
    Ok(py.detach(|| {
        cch_stratified(
            stop.into_inner(),
            status.into_inner(),
            covariates.into_inner(),
            subcohort.into_inner(),
            id,
            stratum,
            cohort_sizes,
            start.map(FloatVec::into_inner),
            method,
        )
    })?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit(
        stop: Vec<f64>,
        status: Vec<i32>,
        covariates: Array2<f64>,
        subcohort: Vec<i32>,
        id: Vec<i64>,
        cohort_size: usize,
        start: Option<Vec<f64>>,
        method: &str,
        robust: bool,
    ) -> SurvivalResult<CchFitResult> {
        cch(
            CchData {
                stop,
                status,
                covariates,
                subcohort,
                id,
                start,
                stratum: None,
            },
            CchOptions {
                cohort_size: vec![cohort_size],
                method: CchMethod::parse(method)?,
                robust,
            },
        )
    }

    fn fit_borgan(
        stop: Vec<f64>,
        status: Vec<i32>,
        covariates: Array2<f64>,
        subcohort: Vec<i32>,
        id: Vec<i64>,
        stratum: Vec<usize>,
        cohort_sizes: Vec<usize>,
        start: Option<Vec<f64>>,
        method: &str,
    ) -> SurvivalResult<CchFitResult> {
        cch(
            CchData {
                stop,
                status,
                covariates,
                subcohort,
                id,
                start,
                stratum: Some(stratum),
            },
            CchOptions {
                cohort_size: cohort_sizes,
                method: CchMethod::parse(method)?,
                robust: false,
            },
        )
    }

    type CchFixture = (Vec<f64>, Vec<i32>, Array2<f64>, Vec<i32>, Vec<i64>);
    type CountingCchFixture = (
        Vec<f64>,
        Vec<f64>,
        Vec<i32>,
        Array2<f64>,
        Vec<i32>,
        Vec<i64>,
    );

    fn fixture() -> CchFixture {
        (
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            vec![1, 0, 1, 0, 1, 0, 1, 1],
            Array2::from_shape_vec((8, 1), vec![-0.8, -0.2, 0.3, 0.9, -0.5, 0.6, 1.2, -1.0])
                .unwrap(),
            vec![1, 1, 1, 1, 1, 1, 0, 0],
            (1..=8).collect(),
        )
    }

    fn r_parity_fixture() -> CountingCchFixture {
        let start = vec![
            0.0, 2.0, 1.0, 5.0, 4.0, 0.0, 10.0, 3.0, 12.0, 1.0, 5.0, 9.0, 0.0, 6.0, 2.0, 4.0, 7.0,
            2.0, 11.0, 13.0,
        ];
        let stop = vec![
            5.0, 12.0, 3.0, 18.0, 9.0, 1.0, 15.0, 7.0, 20.0, 4.0, 11.0, 16.0, 2.0, 14.0, 6.0, 10.0,
            13.0, 8.0, 17.0, 19.0,
        ];
        let status = vec![1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1];
        let x = [
            -1.2, 0.4, 0.9, -0.3, 1.4, -0.8, 0.2, 1.1, -0.5, 0.7, -1.0, 0.1, 1.7, -0.6, 0.5, -1.5,
            1.0, -0.1, 0.8, -0.9,
        ];
        let z = [
            0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
            0.0, 0.0, 1.0,
        ];
        let covariates = Array2::from_shape_fn((20, 2), |(i, j)| if j == 0 { x[i] } else { z[i] });
        let subcohort = (0..20).map(|idx| i32::from(idx < 14)).collect();
        (
            start,
            stop,
            status,
            covariates,
            subcohort,
            (1..=20).collect(),
        )
    }

    fn assert_close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (&actual, &expected) in actual.iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-10,
                "expected {expected:.17}, got {actual:.17}"
            );
        }
    }

    fn assert_matrix_close(actual: &[Vec<f64>], expected: &[Vec<f64>]) {
        assert_eq!(actual.len(), expected.len());
        for (actual_row, expected_row) in actual.iter().zip(expected) {
            assert_close(actual_row, expected_row);
        }
    }

    #[test]
    fn unstratified_methods_fit_real_survival_times() {
        let (stop, status, covariates, subcohort, id) = fixture();
        for method in ["Prentice", "SelfPrentice", "LinYing"] {
            let result = fit(
                stop.clone(),
                status.clone(),
                covariates.clone(),
                subcohort.clone(),
                id.clone(),
                20,
                None,
                method,
                method == "LinYing",
            )
            .expect("case-cohort fit should succeed");
            assert_eq!(result.coefficients.len(), 1);
            assert!(result.coefficients[0].is_finite());
            assert!(result.var[0][0].is_finite());
            assert!(result.var[0][0] >= 0.0);
            assert_eq!(result.subcohort_size, vec![6]);
            assert_eq!(result.cohort_size, vec![20]);
            assert_eq!(result.method, method);
            assert!(!result.stratified);
        }
    }

    #[test]
    fn right_censored_results_match_r_survival() {
        let (_start, stop, status, covariates, subcohort, id) = r_parity_fixture();
        let expected = [
            (
                "Prentice",
                vec![-0.750_094_296_490_168, 0.832_850_534_909_300_8],
                vec![
                    vec![0.522_605_963_504_727_5, -0.202_211_481_196_043_4],
                    vec![-0.202_211_481_196_043_4, 1.276_498_083_276_546_7],
                ],
            ),
            (
                "SelfPrentice",
                vec![-0.763_491_690_039_069_1, 1.399_231_426_827_849],
                vec![
                    vec![0.522_605_963_398_621_8, -0.202_211_481_261_028_25],
                    vec![-0.202_211_481_261_028_25, 1.276_498_083_557_965],
                ],
            ),
            (
                "LinYing",
                vec![-1.351_125_060_104_277_7, 0.008_608_309_135_789_173],
                vec![
                    vec![0.350_099_414_059_607_9, 0.067_152_079_586_968_41],
                    vec![0.067_152_079_586_968_41, 0.631_459_031_713_116_3],
                ],
            ),
        ];
        for (method, expected_coefficients, expected_variance) in expected {
            let result = fit(
                stop.clone(),
                status.clone(),
                covariates.clone(),
                subcohort.clone(),
                id.clone(),
                80,
                None,
                method,
                method == "LinYing",
            )
            .expect("R parity fit should succeed");
            assert_close(&result.coefficients, &expected_coefficients);
            assert_matrix_close(&result.var, &expected_variance);
            assert_close(&result.fit.coefficients, &expected_coefficients);
        }
    }

    #[test]
    fn counting_process_results_match_r_survival() {
        let (start, stop, status, covariates, subcohort, id) = r_parity_fixture();
        let expected = [
            (
                "Prentice",
                vec![-0.681_977_258_256_422_5, 0.629_799_094_589_367_8],
                vec![
                    vec![0.447_042_884_028_085_7, -0.395_965_103_654_998_26],
                    vec![-0.395_965_103_654_998_26, 1.771_738_748_947_702_6],
                ],
            ),
            (
                "SelfPrentice",
                vec![-0.787_643_185_183_800_9, 1.285_919_285_286_706],
                vec![
                    vec![0.447_042_884_333_092_25, -0.395_965_108_933_706_8],
                    vec![-0.395_965_108_933_706_8, 1.771_738_774_081_835_6],
                ],
            ),
            (
                "LinYing",
                vec![-1.166_298_764_457_855_3, -0.042_048_877_306_928_675],
                vec![
                    vec![0.191_775_299_232_715_6, -0.165_361_540_520_821_66],
                    vec![-0.165_361_540_520_821_66, 0.671_840_729_765_241_5],
                ],
            ),
        ];
        for (method, expected_coefficients, expected_variance) in expected {
            let result = fit(
                stop.clone(),
                status.clone(),
                covariates.clone(),
                subcohort.clone(),
                id.clone(),
                80,
                Some(start.clone()),
                method,
                method == "LinYing",
            )
            .expect("R parity fit should succeed");
            assert_close(&result.coefficients, &expected_coefficients);
            assert_matrix_close(&result.var, &expected_variance);
        }
    }

    #[test]
    fn stratified_borgan_results_match_r_survival() {
        let (start, stop, status, covariates, subcohort, id) = r_parity_fixture();
        let stratum = (0..stop.len()).map(|idx| idx % 2).collect::<Vec<_>>();
        let expected = [
            (
                "I.Borgan",
                vec![-0.763_491_690_039_068, 1.399_231_426_827_85],
                vec![
                    vec![0.532_806_143_623_19, -0.207_366_276_403_962],
                    vec![-0.207_366_276_403_962, 1.339_426_794_016_54],
                ],
                vec![
                    vec![0.697_261_201_213_853, 0.649_936_772_854_918],
                    vec![0.302_738_798_786_147, 0.350_063_227_145_082],
                ],
            ),
            (
                "II.Borgan",
                vec![-1.351_125_060_104_28, 0.008_608_309_135_789_29],
                vec![
                    vec![0.282_233_396_842_156, 0.001_531_832_828_161_97],
                    vec![0.001_531_832_828_161_97, 0.542_554_720_451_637],
                ],
                vec![
                    vec![0.524_014_328_275_41, 0.356_352_324_777_529],
                    vec![0.475_985_671_724_59, 0.643_647_675_222_471],
                ],
            ),
        ];
        for (method, expected_coefficients, expected_variance, expected_opt) in expected {
            let result = fit_borgan(
                stop.clone(),
                status.clone(),
                covariates.clone(),
                subcohort.clone(),
                id.clone(),
                stratum.clone(),
                vec![40, 40],
                None,
                method,
            )
            .expect("right-censored Borgan fit should succeed");
            assert_close(&result.coefficients, &expected_coefficients);
            assert_matrix_close(&result.var, &expected_variance);
            assert_matrix_close(
                result.opt.as_ref().expect("allocation fractions"),
                &expected_opt,
            );
            assert!(result.stratified);
            assert_eq!(result.cohort_size, vec![40, 40]);
            assert_eq!(result.subcohort_size, vec![10, 10]);
            assert_eq!(result.sc.as_ref().unwrap().len(), 20);
        }

        let expected = [
            (
                "I.Borgan",
                vec![-0.787_643_185_183_801, 1.285_919_285_286_71],
                vec![
                    vec![0.446_615_040_566_727, -0.379_274_338_369_315],
                    vec![-0.379_274_338_369_315, 1.792_883_479_688_41],
                ],
            ),
            (
                "II.Borgan",
                vec![-1.166_298_764_457_86, -0.042_048_877_306_928_8],
                vec![
                    vec![0.220_569_751_476_77, -0.100_625_898_088_698],
                    vec![-0.100_625_898_088_698, 0.619_445_707_012_408],
                ],
            ),
        ];
        for (method, expected_coefficients, expected_variance) in expected {
            let result = fit_borgan(
                stop.clone(),
                status.clone(),
                covariates.clone(),
                subcohort.clone(),
                id.clone(),
                stratum.clone(),
                vec![40, 40],
                Some(start.clone()),
                method,
            )
            .expect("counting-process Borgan fit should succeed");
            assert_close(&result.coefficients, &expected_coefficients);
            assert_matrix_close(&result.var, &expected_variance);
        }
    }

    #[test]
    fn borgan_score_rows_follow_sorted_ids() {
        let (_start, stop, status, covariates, subcohort, _id) = r_parity_fixture();
        let id: Vec<i64> = (0..20).map(|idx| 5_000_000_000 + (idx * 7) % 20).collect();
        let stratum = (0..stop.len()).map(|idx| idx % 2).collect::<Vec<_>>();
        let expected = [
            (
                "I.Borgan",
                vec![
                    vec![-0.664_965_487_606_828_2, -0.511_831_438_511_137_3],
                    vec![-0.021_142_928_162_665_442, 0.241_456_711_550_872_4],
                    vec![-0.284_542_592_959_238_7, 0.164_834_899_484_085_2],
                    vec![-0.065_345_843_492_456_98, -0.026_156_179_000_141_73],
                ],
                vec![0.283_422_987_062_024_6, -0.682_247_044_321_936_2],
            ),
            (
                "II.Borgan",
                vec![
                    vec![-0.665_163_480_465_053_3, -0.260_030_146_485_725_5],
                    vec![0.237_892_654_174_453_6, -0.197_349_688_612_477_04],
                    vec![-0.636_184_351_176_586_9, 0.396_514_009_933_732_54],
                    vec![-0.052_836_343_597_766_29, -0.034_247_919_710_438_06],
                ],
                vec![0.228_970_883_533_036_96, -0.292_637_611_338_951_3],
            ),
        ];
        for (method, expected_head, expected_last) in expected {
            let result = fit_borgan(
                stop.clone(),
                status.clone(),
                covariates.clone(),
                subcohort.clone(),
                id.clone(),
                stratum.clone(),
                vec![40, 40],
                None,
                method,
            )
            .expect("Borgan fit should succeed");
            let sc = result.sc.expect("Borgan score residuals");
            assert_eq!(sc.len(), 20);
            assert_matrix_close(&sc[..4], &expected_head);
            assert_close(&sc[19], &expected_last);
        }
    }

    #[test]
    fn rejects_censored_rows_outside_subcohort() {
        let (stop, status, covariates, mut subcohort, id) = fixture();
        subcohort[1] = 0;
        let error = fit(
            stop, status, covariates, subcohort, id, 20, None, "Prentice", false,
        )
        .expect_err("invalid sampling should fail");
        assert!(error.to_string().contains("censored observations"));
    }

    #[test]
    fn accepts_benchmark_style_case_cohort_sample() {
        let p = 4;
        for n in [100usize, 5000usize] {
            let stop = (0..n)
                .map(|i| 1.0 + (i % 80) as f64 * 0.25 + (i / 80) as f64 * 0.01)
                .collect::<Vec<_>>();
            let mut status = (0..n)
                .map(|i| if i % 4 == 0 { 0 } else { 1 })
                .collect::<Vec<_>>();
            let subcohort = (0..n)
                .map(|idx| i32::from(idx % 5 != 0))
                .collect::<Vec<_>>();
            for idx in 0..n {
                if subcohort[idx] == 0 {
                    status[idx] = 1;
                }
            }
            let covariates = Array2::from_shape_fn((n, p), |(i, j)| {
                let centered_i = (i % 17) as f64 - 8.0;
                let centered_j = (j % 5) as f64 - 2.0;
                centered_i * 0.03 + centered_j * 0.1 + ((i * (j + 3)) % 11) as f64 * 0.01
            });
            let id = (0..n).map(|idx| idx as i64).collect::<Vec<_>>();
            for method in ["Prentice", "LinYing"] {
                fit(
                    stop.clone(),
                    status.clone(),
                    covariates.clone(),
                    subcohort.clone(),
                    id.clone(),
                    n * 4,
                    None,
                    method,
                    method == "LinYing",
                )
                .unwrap_or_else(|err| {
                    panic!("{method} benchmark-style fit failed for n={n}: {err}")
                });
            }
        }
    }

    #[test]
    fn fused_cch_martingale_and_scores_match_log_risk_including_late_cases() {
        // Place tied cases strictly AFTER the last subcohort observation so
        // backward-cumhaz sweeps would cancel while our forward-hazard fused
        // sweep must match LogRiskSweep to high precision.
        let n = 60usize;
        let p = 3usize;
        let stop: Vec<f64> = (0..n)
            .map(|i| {
                if i < 54 {
                    1.0 + (i / 3) as f64
                } else {
                    100.0 + ((i - 54) / 2) as f64
                }
            })
            .collect();
        let subcohort: Vec<i32> = (0..n).map(|i| i32::from(i < 54 && i % 4 != 0)).collect();
        let status: Vec<i32> = (0..n)
            .map(|i| i32::from(subcohort[i] == 0 || i % 3 == 0))
            .collect();
        let covariates =
            Array2::from_shape_fn((n, p), |(i, j)| ((i * (j + 2)) % 13) as f64 * 0.15 - 0.9);
        let id: Vec<i64> = (0..n).map(|i| i as i64).collect();
        let stratum: Vec<usize> = (0..n).map(|i| i % 2).collect();

        let assert_matches_ref = |fit_ref: &CoxPHFit, method: &str| {
            let mut ref_fit = fit_ref.clone();
            ref_fit.entry = None;
            let ref_mart = crate::regression::coxph_diagnostics::martingale_residuals_at(
                &ref_fit,
                &ref_fit.linear_predictors,
            )
            .unwrap();
            let ref_scores = ref_fit.score_residuals(false, None).unwrap();
            for (i, (&actual, &expected)) in fit_ref.residuals.iter().zip(&ref_mart).enumerate() {
                assert!(
                    (actual - expected).abs() <= 1e-11 * expected.abs().max(1.0),
                    "{method} mart[{i}]: {actual} vs {expected}"
                );
            }
            let fused = ref_fit
                .fused_mart_and_score()
                .expect("fused path should activate for ordinary case-cohort fit");
            for ((i, j), &expected) in ref_scores.indexed_iter() {
                let actual = fused.1[(i, j)];
                assert!(
                    (actual - expected).abs() <= 1e-10 * expected.abs().max(1.0),
                    "{method} score[{i},{j}]: {actual} vs {expected}"
                );
            }
        };

        for method in ["Prentice", "SelfPrentice", "LinYing"] {
            let res = fit(
                stop.clone(),
                status.clone(),
                covariates.clone(),
                subcohort.clone(),
                id.clone(),
                n * 4,
                None,
                method,
                method == "LinYing",
            )
            .unwrap();
            assert_matches_ref(&res.fit, method);
        }
        for method in ["I.Borgan", "II.Borgan"] {
            let res = fit_borgan(
                stop.clone(),
                status.clone(),
                covariates.clone(),
                subcohort.clone(),
                id.clone(),
                stratum.clone(),
                vec![n * 2, n * 2],
                None,
                method,
            )
            .unwrap();
            assert_matches_ref(&res.fit, method);
        }
    }
}
