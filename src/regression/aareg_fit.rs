use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatMatrix, FloatVec, IntVec};
use crate::internal::qr::LinpackLeastSquares;
use ndarray::{Array2, ArrayView2};
use pyo3::prelude::*;

const CONSTANT_TOLERANCE: f64 = 1e-10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AaregTest {
    Aalen,
    Variance,
    Nrisk,
}

impl AaregTest {
    pub fn parse(name: &str) -> SurvivalResult<Self> {
        match name.to_ascii_lowercase().as_str() {
            "aalen" => Ok(Self::Aalen),
            "variance" => Ok(Self::Variance),
            "nrisk" => Ok(Self::Nrisk),
            _ => Err(SurvivalError::invalid_input(
                "test must be one of aalen, variance, or nrisk",
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Aalen => "aalen",
            Self::Variance => "variance",
            Self::Nrisk => "nrisk",
        }
    }
}

#[derive(Debug, Clone)]
pub struct AaregData {
    pub stop: Vec<f64>,
    pub status: Vec<i32>,
    pub covariates: Array2<f64>,
    pub start: Option<Vec<f64>>,
    pub weights: Option<Vec<f64>>,
    pub cluster: Option<Vec<i32>>,
    pub test_cluster: Option<Vec<i32>>,
}

#[derive(Debug, Clone)]
pub struct AaregOptions {
    pub qrtol: f64,
    pub nmin: Option<usize>,
    pub dfbeta: bool,
    pub taper: Vec<f64>,
    pub test: AaregTest,
}

impl Default for AaregOptions {
    fn default() -> Self {
        Self {
            qrtol: 1e-7,
            nmin: None,
            dfbeta: false,
            taper: vec![1.0],
            test: AaregTest::Aalen,
        }
    }
}

#[derive(Clone, Debug)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct AaregFitResult {
    #[pyo3(get)]
    pub n: Vec<usize>,
    #[pyo3(get)]
    pub times: Vec<f64>,
    #[pyo3(get)]
    pub n_risk: Vec<f64>,
    #[pyo3(get)]
    pub coefficient: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub test_statistic: Vec<f64>,
    #[pyo3(get)]
    pub test_variance: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub test: String,
    #[pyo3(get)]
    pub time_weights: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub dfbeta: Option<Vec<Vec<Vec<f64>>>>,
    #[pyo3(get)]
    pub robust_test_variance: Option<Vec<Vec<f64>>>,
}

#[pymethods]
impl AaregFitResult {
    fn __repr__(&self) -> String {
        format!(
            "AaregFitResult(n_obs={}, n_times={}, n_coefficients={})",
            self.n.first().copied().unwrap_or(0),
            self.n.get(1).copied().unwrap_or(0),
            self.coefficient.first().map_or(0, Vec::len),
        )
    }
}

#[derive(Clone, Debug)]
struct RiskMoment {
    time: f64,
    events: Vec<usize>,
    risk: f64,
    mean: Vec<f64>,
    covariance: Vec<f64>,
    inverse: Vec<f64>,
    time_weight: Vec<f64>,
}

fn validate_inputs(
    stop: &[f64],
    status: &[i32],
    covariates: ArrayView2<'_, f64>,
    start: Option<&[f64]>,
    weights: Option<&[f64]>,
    cluster: Option<&[i32]>,
    test_cluster: Option<&[i32]>,
) -> SurvivalResult<usize> {
    let n = stop.len();
    if n == 0 {
        return Err(SurvivalError::invalid_input("stop must not be empty"));
    }
    if status.len() != n || covariates.nrows() != n {
        return Err(SurvivalError::invalid_input(
            "stop, status, and covariates must have the same length",
        ));
    }
    let nvar = covariates.ncols();
    for (idx, &value) in stop.iter().enumerate() {
        if !value.is_finite() {
            return Err(SurvivalError::invalid_input(format!(
                "stop contains non-finite value at index {idx}"
            )));
        }
    }
    for (idx, &value) in status.iter().enumerate() {
        if value != 0 && value != 1 {
            return Err(SurvivalError::invalid_input(format!(
                "status must contain only 0 and 1; got {value} at index {idx}"
            )));
        }
    }
    if let Some(((row_idx, column_idx), _)) = covariates
        .indexed_iter()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(SurvivalError::invalid_input(format!(
            "covariates contains non-finite value at row {row_idx}, column {column_idx}"
        )));
    }
    if let Some(values) = start {
        if values.len() != n {
            return Err(SurvivalError::invalid_input(
                "start must have the same length as stop",
            ));
        }
        for (idx, &value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(SurvivalError::invalid_input(format!(
                    "start contains non-finite value at index {idx}"
                )));
            }
            if value >= stop[idx] {
                return Err(SurvivalError::invalid_input(format!(
                    "start[{idx}] must be less than stop[{idx}]"
                )));
            }
        }
    }
    if let Some(values) = weights {
        if values.len() != n {
            return Err(SurvivalError::invalid_input(
                "weights must have the same length as stop",
            ));
        }
        for (idx, &value) in values.iter().enumerate() {
            if !value.is_finite() || value <= 0.0 {
                return Err(SurvivalError::invalid_input(format!(
                    "weights must contain positive finite values; got {value} at index {idx}"
                )));
            }
        }
    }
    if let Some(values) = cluster {
        if values.len() != n {
            return Err(SurvivalError::invalid_input(
                "cluster must have the same length as stop",
            ));
        }
        if let Some((idx, value)) = values.iter().enumerate().find(|(_, value)| **value < 0) {
            return Err(SurvivalError::invalid_input(format!(
                "cluster codes must be non-negative; got {value} at index {idx}"
            )));
        }
    }
    if let Some(values) = test_cluster {
        if values.len() != n {
            return Err(SurvivalError::invalid_input(
                "test_cluster must have the same length as stop",
            ));
        }
        if let Some((idx, value)) = values.iter().enumerate().find(|(_, value)| **value < 0) {
            return Err(SurvivalError::invalid_input(format!(
                "test_cluster codes must be non-negative; got {value} at index {idx}"
            )));
        }
    }
    if !status.contains(&1) {
        return Err(SurvivalError::invalid_input(
            "aareg requires at least one event",
        ));
    }
    Ok(nvar)
}

fn validate_fit_options(qrtol: f64, taper: &[f64]) -> SurvivalResult<()> {
    if !qrtol.is_finite() || qrtol <= 0.0 {
        return Err(SurvivalError::invalid_input(
            "qrtol must be finite and positive",
        ));
    }
    if taper.is_empty()
        || taper
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(SurvivalError::invalid_input(
            "taper must contain positive finite values",
        ));
    }
    Ok(())
}

fn event_groups(stop: &[f64], status: &[i32]) -> Vec<(f64, Vec<usize>)> {
    let mut events: Vec<usize> = (0..stop.len()).filter(|&idx| status[idx] == 1).collect();
    events.sort_by(|&left, &right| stop[left].total_cmp(&stop[right]).then(left.cmp(&right)));
    let mut groups: Vec<(f64, Vec<usize>)> = Vec::new();
    for idx in events {
        if let Some((time, members)) = groups.last_mut()
            && *time == stop[idx]
        {
            members.push(idx);
        } else {
            groups.push((stop[idx], vec![idx]));
        }
    }
    groups
}

#[allow(clippy::too_many_arguments)]
fn update_risk_sums(
    idx: usize,
    sign: f64,
    covariates: ArrayView2<'_, f64>,
    center: &[f64],
    weights: Option<&[f64]>,
    s0: &mut f64,
    s1: &mut [f64],
    s2: &mut [f64],
) {
    let weight = sign * weights.map_or(1.0, |values| values[idx]);
    *s0 += weight;
    let row = covariates.row(idx);
    let nvar = row.len();
    for column in 0..nvar {
        let x = row[column] - center[column];
        s1[column] += weight * x;
        for inner in 0..nvar {
            s2[column * nvar + inner] += weight * x * (row[inner] - center[inner]);
        }
    }
}

fn risk_moments(
    stop: &[f64],
    status: &[i32],
    covariates: ArrayView2<'_, f64>,
    start: Option<&[f64]>,
    weights: Option<&[f64]>,
    nvar: usize,
) -> Vec<RiskMoment> {
    let groups = event_groups(stop, status);
    let n = stop.len();
    let mut stop_order: Vec<usize> = (0..n).collect();
    stop_order.sort_by(|&left, &right| stop[left].total_cmp(&stop[right]).then(left.cmp(&right)));
    let mut start_order: Vec<usize> = (0..n).collect();
    if let Some(values) = start {
        start_order.sort_by(|&left, &right| {
            values[left]
                .total_cmp(&values[right])
                .then(left.cmp(&right))
        });
    }

    let center: Vec<f64> = (0..nvar)
        .map(|column| {
            if n == 0 {
                0.0
            } else {
                covariates.column(column).sum() / n as f64
            }
        })
        .collect();
    let mut s0 = 0.0;
    let mut s1 = vec![0.0; nvar];
    let mut s2 = vec![0.0; nvar * nvar];
    let mut start_pos = 0;
    if start.is_none() {
        for idx in 0..n {
            update_risk_sums(
                idx, 1.0, covariates, &center, weights, &mut s0, &mut s1, &mut s2,
            );
        }
        start_pos = n;
    }
    let mut stop_pos = 0;
    let mut moments = Vec::with_capacity(groups.len());

    for (time, events) in groups {
        if let Some(values) = start {
            while start_pos < n && values[start_order[start_pos]] < time {
                update_risk_sums(
                    start_order[start_pos],
                    1.0,
                    covariates,
                    &center,
                    weights,
                    &mut s0,
                    &mut s1,
                    &mut s2,
                );
                start_pos += 1;
            }
        }
        while stop_pos < n && stop[stop_order[stop_pos]] < time {
            update_risk_sums(
                stop_order[stop_pos],
                -1.0,
                covariates,
                &center,
                weights,
                &mut s0,
                &mut s1,
                &mut s2,
            );
            stop_pos += 1;
        }

        let mut mean = vec![0.0; nvar];
        let mut covariance = vec![0.0; nvar * nvar];
        if s0 > 0.0 {
            let centered: Vec<f64> = s1.iter().map(|value| value / s0).collect();
            for row in 0..nvar {
                for column in 0..nvar {
                    covariance[row * nvar + column] =
                        s2[row * nvar + column] / s0 - centered[row] * centered[column];
                }
            }
            for column in 0..nvar {
                let square = s2[column * nvar + column] / s0;
                if covariance[column * nvar + column] <= CONSTANT_TOLERANCE * square {
                    for other in 0..nvar {
                        covariance[column * nvar + other] = 0.0;
                        covariance[other * nvar + column] = 0.0;
                    }
                }
                mean[column] = centered[column] + center[column];
            }
        }
        moments.push(RiskMoment {
            time,
            events,
            risk: s0,
            mean,
            covariance,
            inverse: Vec::new(),
            time_weight: Vec::new(),
        });
    }
    moments
}

fn taper_covariances(moments: &mut [RiskMoment], taper: &[f64], nvar: usize) {
    if taper.len() == 1 || moments.is_empty() || nvar == 0 {
        return;
    }
    let original: Vec<Vec<f64>> = moments
        .iter()
        .map(|moment| moment.covariance.clone())
        .collect();
    for (time_idx, moment) in moments.iter_mut().enumerate() {
        let window = taper.len().min(time_idx + 1);
        let first_time = time_idx + 1 - window;
        let first_weight = taper.len() - window;
        let denominator: f64 = taper[first_weight..].iter().sum();
        moment.covariance.fill(0.0);
        for offset in 0..window {
            let weight = taper[first_weight + offset] / denominator;
            for (value, original_value) in moment
                .covariance
                .iter_mut()
                .zip(&original[first_time + offset])
            {
                *value += original_value * weight;
            }
        }
    }
}

fn pseudo_inverse(values: &[f64], n: usize, tolerance: f64) -> Option<(Vec<f64>, usize)> {
    if n == 0 {
        return Some((Vec::new(), 0));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let columns: Vec<Vec<f64>> = (0..n)
        .map(|column| (0..n).map(|row| values[row * n + column]).collect())
        .collect();
    let qr = LinpackLeastSquares::with_tolerance(columns, n, tolerance);
    let mut inverse = vec![0.0; n * n];
    let mut unit = vec![0.0; n];
    for column in 0..n {
        unit.fill(0.0);
        unit[column] = 1.0;
        for (row, value) in qr.coefficients(&unit).into_iter().enumerate() {
            if !value.is_nan() {
                inverse[row * n + column] = value;
            }
        }
    }
    Some((inverse, qr.rank()))
}

fn matrix_vector_product(matrix: &[f64], vector: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .map(|row| {
            (0..n)
                .map(|column| matrix[row * n + column] * vector[column])
                .sum()
        })
        .collect()
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(x, y)| x * y).sum()
}

fn prepare_retained_moments(
    moments: &mut [RiskMoment],
    nvar: usize,
    nmin: Option<usize>,
    qrtol: f64,
) -> SurvivalResult<usize> {
    let threshold = nmin.unwrap_or(3 * nvar) as f64;
    let mut retained = moments
        .iter()
        .filter(|moment| {
            moment.risk >= threshold
                && (nvar != 1 || moment.covariance.first().is_some_and(|value| *value > 0.0))
        })
        .count();
    let mut last_inverse = None;
    if nvar > 1 {
        while retained > 0 {
            if let Some((inv, rank)) =
                pseudo_inverse(&moments[retained - 1].covariance, nvar, qrtol)
                && rank == nvar
            {
                last_inverse = Some(inv);
                break;
            }
            retained -= 1;
        }
    }
    if retained <= 1 {
        return Err(SurvivalError::invalid_input(
            "the nmin threshold is too high; no Aalen model can be fit",
        ));
    }
    let finish_moment = |time_idx: usize,
                         moment: &mut RiskMoment,
                         precomputed: Option<Vec<f64>>|
     -> SurvivalResult<()> {
        moment.inverse = match precomputed {
            Some(inv) => inv,
            None => {
                pseudo_inverse(&moment.covariance, nvar, qrtol)
                    .ok_or_else(|| {
                        SurvivalError::invalid_input(format!(
                            "risk covariance is not finite at event time {} (index {time_idx})",
                            moment.time
                        ))
                    })?
                    .0
            }
        };
        moment.time_weight = if nvar == 0 {
            vec![moment.risk]
        } else {
            let inverse_mean = matrix_vector_product(&moment.inverse, &moment.mean, nvar);
            let mut weights = Vec::with_capacity(nvar + 1);
            weights.push(moment.risk / (1.0 + dot(&moment.mean, &inverse_mean)));
            for column in 0..nvar {
                let diagonal = moment.inverse[column * nvar + column];
                weights.push(if diagonal == 0.0 {
                    0.0
                } else {
                    moment.risk / diagonal
                });
            }
            weights
        };
        Ok(())
    };
    if retained >= 64 && nvar >= 2 {
        use rayon::prelude::*;
        let (head, tail) = moments[..retained].split_at_mut(retained - 1);
        head.par_iter_mut()
            .enumerate()
            .try_for_each(|(time_idx, moment)| finish_moment(time_idx, moment, None))?;
        finish_moment(retained - 1, &mut tail[0], last_inverse)?;
    } else {
        for (time_idx, moment) in moments.iter_mut().take(retained).enumerate() {
            let precomputed = if time_idx + 1 == retained {
                last_inverse.take()
            } else {
                None
            };
            finish_moment(time_idx, moment, precomputed)?;
        }
    }
    Ok(retained)
}

fn coefficient_row(
    moment: &RiskMoment,
    event_idx: usize,
    covariates: ArrayView2<'_, f64>,
    weights: Option<&[f64]>,
) -> Vec<f64> {
    let nvar = moment.mean.len();
    let event_weight = weights.map_or(1.0, |values| values[event_idx]);
    if nvar == 0 {
        return vec![event_weight / moment.risk];
    }
    let rhs: Vec<f64> = (0..nvar)
        .map(|column| {
            event_weight * (covariates[[event_idx, column]] - moment.mean[column]) / moment.risk
        })
        .collect();
    let slopes = matrix_vector_product(&moment.inverse, &rhs, nvar);
    let mut row = Vec::with_capacity(nvar + 1);
    row.push(event_weight / moment.risk - dot(&moment.mean, &slopes));
    row.extend(slopes);
    row
}

fn add_outer_product(matrix: &mut [f64], values: &[f64]) {
    let width = values.len();
    for row in 0..width {
        for column in 0..width {
            matrix[row * width + column] += values[row] * values[column];
        }
    }
}

fn nested_square(values: Vec<f64>, width: usize) -> Vec<Vec<f64>> {
    if width == 0 {
        return Vec::new();
    }
    values.chunks(width).map(<[f64]>::to_vec).collect()
}

fn model_test(
    moments: &[RiskMoment],
    coefficients: &[Vec<Vec<f64>>],
    covariates: ArrayView2<'_, f64>,
    weights: Option<&[f64]>,
    test: AaregTest,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let nvar = covariates.ncols();
    if test == AaregTest::Variance && nvar > 1 {
        let mut statistic = vec![0.0; nvar];
        let mut variance = vec![0.0; nvar * nvar];
        for (moment, group_coefficients) in moments.iter().zip(coefficients) {
            for (&event_idx, _) in moment.events.iter().zip(group_coefficients) {
                let event_weight = weights.map_or(1.0, |values| values[event_idx]);
                let contribution: Vec<f64> = (0..nvar)
                    .map(|column| {
                        event_weight * (covariates[[event_idx, column]] - moment.mean[column])
                    })
                    .collect();
                for column in 0..nvar {
                    statistic[column] += contribution[column];
                }
                add_outer_product(&mut variance, &contribution);
            }
        }
        return (statistic, nested_square(variance, nvar));
    }

    let width = nvar + 1;
    let mut statistic = vec![0.0; width];
    let mut variance = vec![0.0; width * width];
    for (moment, group_coefficients) in moments.iter().zip(coefficients) {
        for coefficient in group_coefficients {
            let contribution: Vec<f64> = coefficient
                .iter()
                .enumerate()
                .map(|(column, value)| {
                    value
                        * if test == AaregTest::Nrisk {
                            moment.risk
                        } else {
                            moment.time_weight[column]
                        }
                })
                .collect();
            for column in 0..width {
                statistic[column] += contribution[column];
            }
            add_outer_product(&mut variance, &contribution);
        }
    }
    (statistic, nested_square(variance, width))
}

fn row_at_risk(start: Option<&[f64]>, stop: &[f64], idx: usize, time: f64) -> bool {
    stop[idx] >= time && start.is_none_or(|values| values[idx] < time)
}

/// Whether rows outside the risk set at `moment` may be skipped. Such a row has zero
/// weight and residual, so with a finite, nonzero risk and finite moments each of its
/// influence and test contributions is a signed zero, which leaves every sum (seeded
/// with +0 and never -0) unchanged. Otherwise its contributions carry NaN and are kept.
/// The row's own `x - mean` stays finite too: covariates are validated finite, and a
/// mean far enough from them to overflow would leave the moment without variance.
fn outside_rows_add_zero(moment: &RiskMoment) -> bool {
    moment.risk != 0.0
        && moment.risk.is_finite()
        && moment
            .mean
            .iter()
            .chain(&moment.inverse)
            .chain(&moment.time_weight)
            .all(|value| value.is_finite())
}

/// `values` laid out as `[cluster][column][time]`, split into one vector per column.
fn nested_influence(
    values: &[f64],
    clusters: usize,
    width: usize,
    times: usize,
) -> Vec<Vec<Vec<f64>>> {
    (0..clusters)
        .map(|cluster| {
            (0..width)
                .map(|column| {
                    let first = (cluster * width + column) * times;
                    values[first..first + times].to_vec()
                })
                .collect()
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn influence_values_rowwise(
    moments: &[RiskMoment],
    covariates: ArrayView2<'_, f64>,
    start: Option<&[f64]>,
    stop: &[f64],
    weights: Option<&[f64]>,
    cluster: Option<&[i32]>,
    test_cluster: Option<&[i32]>,
    test: AaregTest,
) -> (Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>) {
    let n = stop.len();
    let nvar = covariates.ncols();
    let width = nvar + 1;
    let cluster_count = cluster
        .and_then(|values| values.iter().max().copied())
        .map_or(n, |value| value as usize + 1);
    let test_cluster = test_cluster.or(cluster);
    let test_cluster_count = test_cluster
        .and_then(|values| values.iter().max().copied())
        .map_or(n, |value| value as usize + 1);
    let times = moments.len();
    // One buffer, `[cluster][column][time]`, keeps each update a single indexed add.
    let mut dfbeta = vec![0.0; cluster_count * width * times];
    let mut test_influence = vec![vec![0.0; width]; test_cluster_count];
    let mut event_rows = vec![false; n];
    let mut event_rhs = vec![0.0; nvar];
    let mut summed_slopes = vec![0.0; nvar];
    let mut row_slopes = vec![0.0; nvar];

    for (time_idx, moment) in moments.iter().enumerate() {
        for &event_idx in &moment.events {
            event_rows[event_idx] = true;
        }
        let total_event_weight: f64 = moment
            .events
            .iter()
            .map(|&idx| weights.map_or(1.0, |values| values[idx]))
            .sum();
        summed_slopes.fill(0.0);
        for &event_idx in &moment.events {
            let event_weight = weights.map_or(1.0, |values| values[event_idx]);
            let event_covariates = covariates.row(event_idx);
            for column in 0..nvar {
                event_rhs[column] =
                    event_weight * (event_covariates[column] - moment.mean[column]) / moment.risk;
            }
            for (row, slope) in summed_slopes.iter_mut().enumerate() {
                *slope += (0..nvar)
                    .map(|column| moment.inverse[row * nvar + column] * event_rhs[column])
                    .sum::<f64>();
            }
        }

        let skip_outside = outside_rows_add_zero(moment);
        for row_idx in 0..n {
            let at_risk = row_at_risk(start, stop, row_idx, moment.time);
            if !at_risk && !event_rows[row_idx] && skip_outside {
                continue;
            }
            let row_covariates = covariates.row(row_idx);
            let event_indicator = usize::from(event_rows[row_idx]) as f64;
            let row_weight = if at_risk {
                weights.map_or(1.0, |values| values[row_idx])
            } else {
                0.0
            };
            let predicted = if at_risk {
                total_event_weight / moment.risk
                    + (0..nvar)
                        .map(|column| {
                            (row_covariates[column] - moment.mean[column]) * summed_slopes[column]
                        })
                        .sum::<f64>()
            } else {
                0.0
            };
            let residual = event_indicator - predicted;
            let normalized_score = residual * row_weight / moment.risk;
            let intercept = if nvar == 0 {
                normalized_score
            } else {
                for (row, slope) in row_slopes.iter_mut().enumerate() {
                    *slope = (0..nvar)
                        .map(|column| {
                            moment.inverse[row * nvar + column]
                                * normalized_score
                                * (row_covariates[column] - moment.mean[column])
                        })
                        .sum();
                }
                normalized_score - dot(&row_slopes, &moment.mean)
            };
            let cluster_idx = cluster.map_or(row_idx, |values| values[row_idx] as usize);
            let test_cluster_idx = test_cluster.map_or(row_idx, |values| values[row_idx] as usize);
            for column in 0..width {
                let influence = if column == 0 {
                    intercept
                } else {
                    row_slopes[column - 1]
                };
                dfbeta[(cluster_idx * width + column) * times + time_idx] += influence;
                let test_value = if test == AaregTest::Nrisk {
                    influence * moment.risk
                } else if test == AaregTest::Variance && nvar > 1 && column > 0 {
                    residual * row_weight * (row_covariates[column - 1] - moment.mean[column - 1])
                } else {
                    influence * moment.time_weight[column]
                };
                test_influence[test_cluster_idx][column] += test_value;
            }
        }
        for &event_idx in &moment.events {
            event_rows[event_idx] = false;
        }
    }

    let mut robust = vec![0.0; width * width];
    for row in &test_influence {
        add_outer_product(&mut robust, row);
    }
    (
        nested_influence(&dfbeta, cluster_count, width, times),
        nested_square(robust, width),
    )
}

#[derive(Debug)]
struct ClusterRiskSums {
    nvar: usize,
    weight: Vec<f64>,
    covariate: Vec<f64>,
    outer: Vec<f64>,
}

impl ClusterRiskSums {
    fn new(cluster_count: usize, nvar: usize) -> Self {
        Self {
            nvar,
            weight: vec![0.0; cluster_count],
            covariate: vec![0.0; cluster_count * nvar],
            outer: vec![0.0; cluster_count * nvar * nvar],
        }
    }

    fn update(
        &mut self,
        row_idx: usize,
        sign: f64,
        clusters: &[i32],
        covariates: ArrayView2<'_, f64>,
        weights: Option<&[f64]>,
    ) {
        let cluster_idx = clusters[row_idx] as usize;
        let weight = sign * weights.map_or(1.0, |values| values[row_idx]);
        self.weight[cluster_idx] += weight;
        let covariate_base = cluster_idx * self.nvar;
        let outer_base = cluster_idx * self.nvar * self.nvar;
        let row_covariates = covariates.row(row_idx);
        for (row, &row_value) in row_covariates.iter().enumerate() {
            self.covariate[covariate_base + row] += weight * row_value;
            for (column, &column_value) in row_covariates.iter().enumerate() {
                self.outer[outer_base + row * self.nvar + column] +=
                    weight * row_value * column_value;
            }
        }
    }
}

#[derive(Debug)]
struct ClusterInfluence {
    dfbeta: Vec<f64>,
    centered_score: Vec<f64>,
}

fn cluster_count(clusters: &[i32]) -> usize {
    clusters.iter().max().map_or(0, |value| *value as usize + 1)
}

fn cluster_influence_at_time(
    moment: &RiskMoment,
    covariates: ArrayView2<'_, f64>,
    weights: Option<&[f64]>,
    clusters: &[i32],
    risk_sums: &ClusterRiskSums,
    total_event_weight: f64,
) -> Vec<ClusterInfluence> {
    let nvar = moment.mean.len();
    let width = nvar + 1;
    let cluster_count = risk_sums.weight.len();
    let mut event_weight = vec![0.0; cluster_count];
    let mut event_covariate = vec![0.0; cluster_count * nvar];
    for &event_idx in &moment.events {
        let cluster_idx = clusters[event_idx] as usize;
        let weight = weights.map_or(1.0, |values| values[event_idx]);
        event_weight[cluster_idx] += weight;
        let base = cluster_idx * nvar;
        for column in 0..nvar {
            event_covariate[base + column] += weight * covariates[[event_idx, column]];
        }
    }

    let mut summed_slopes = vec![0.0; nvar];
    for &event_idx in &moment.events {
        let coefficient = coefficient_row(moment, event_idx, covariates, weights);
        for column in 0..nvar {
            summed_slopes[column] += coefficient[column + 1];
        }
    }
    let event_rate = total_event_weight / moment.risk;

    (0..cluster_count)
        .map(|cluster_idx| {
            let cluster_weight = risk_sums.weight[cluster_idx];
            let covariate_base = cluster_idx * nvar;
            let outer_base = cluster_idx * nvar * nvar;
            let mut centered_sum = vec![0.0; nvar];
            let mut centered_event_sum = vec![0.0; nvar];
            for column in 0..nvar {
                centered_sum[column] = risk_sums.covariate[covariate_base + column]
                    - moment.mean[column] * cluster_weight;
                centered_event_sum[column] = event_covariate[covariate_base + column]
                    - moment.mean[column] * event_weight[cluster_idx];
            }

            let mut centered_score = vec![0.0; nvar];
            for row in 0..nvar {
                let mut projected_second_moment = 0.0;
                for (column, &slope) in summed_slopes.iter().enumerate() {
                    let centered_outer = risk_sums.outer[outer_base + row * nvar + column]
                        - moment.mean[row] * risk_sums.covariate[covariate_base + column]
                        - risk_sums.covariate[covariate_base + row] * moment.mean[column]
                        + cluster_weight * moment.mean[row] * moment.mean[column];
                    projected_second_moment += centered_outer * slope;
                }
                centered_score[row] = centered_event_sum[row]
                    - event_rate * centered_sum[row]
                    - projected_second_moment;
            }

            let projected_mean = dot(&centered_sum, &summed_slopes);
            let intercept_score =
                event_weight[cluster_idx] - event_rate * cluster_weight - projected_mean;
            let normalized_score: Vec<f64> = centered_score
                .iter()
                .map(|value| value / moment.risk)
                .collect();
            let slopes = matrix_vector_product(&moment.inverse, &normalized_score, nvar);
            let mut dfbeta = vec![0.0; width];
            dfbeta[0] = intercept_score / moment.risk - dot(&slopes, &moment.mean);
            dfbeta[1..].copy_from_slice(&slopes);
            ClusterInfluence {
                dfbeta,
                centered_score,
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn update_cluster_risk_sums(
    row_idx: usize,
    sign: f64,
    covariates: ArrayView2<'_, f64>,
    weights: Option<&[f64]>,
    clusters: &[i32],
    risk_sums: &mut ClusterRiskSums,
    test_clusters: &[i32],
    test_risk_sums: Option<&mut ClusterRiskSums>,
) {
    risk_sums.update(row_idx, sign, clusters, covariates, weights);
    if let Some(values) = test_risk_sums {
        values.update(row_idx, sign, test_clusters, covariates, weights);
    }
}

#[allow(clippy::too_many_arguments)]
fn influence_values_clustered(
    moments: &[RiskMoment],
    covariates: ArrayView2<'_, f64>,
    start: Option<&[f64]>,
    stop: &[f64],
    weights: Option<&[f64]>,
    clusters: &[i32],
    test_cluster: Option<&[i32]>,
    test: AaregTest,
) -> (Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>) {
    let n = stop.len();
    let nvar = covariates.ncols();
    let width = nvar + 1;
    let test_clusters = test_cluster.unwrap_or(clusters);
    let same_clusters = clusters == test_clusters;
    let mut risk_sums = ClusterRiskSums::new(cluster_count(clusters), nvar);
    let mut test_risk_sums =
        (!same_clusters).then(|| ClusterRiskSums::new(cluster_count(test_clusters), nvar));
    let mut dfbeta = vec![vec![vec![0.0; moments.len()]; width]; risk_sums.weight.len()];
    let mut test_influence =
        vec![
            vec![0.0; width];
            test_risk_sums
                .as_ref()
                .map_or(risk_sums.weight.len(), |values| { values.weight.len() })
        ];

    let mut stop_order: Vec<usize> = (0..n).collect();
    stop_order.sort_by(|&left, &right| stop[left].total_cmp(&stop[right]).then(left.cmp(&right)));
    let mut start_order: Vec<usize> = (0..n).collect();
    if let Some(values) = start {
        start_order.sort_by(|&left, &right| {
            values[left]
                .total_cmp(&values[right])
                .then(left.cmp(&right))
        });
    }
    let mut start_pos = 0;
    if start.is_none() {
        for row_idx in 0..n {
            update_cluster_risk_sums(
                row_idx,
                1.0,
                covariates,
                weights,
                clusters,
                &mut risk_sums,
                test_clusters,
                test_risk_sums.as_mut(),
            );
        }
        start_pos = n;
    }
    let mut stop_pos = 0;

    for (time_idx, moment) in moments.iter().enumerate() {
        if let Some(values) = start {
            while start_pos < n && values[start_order[start_pos]] < moment.time {
                update_cluster_risk_sums(
                    start_order[start_pos],
                    1.0,
                    covariates,
                    weights,
                    clusters,
                    &mut risk_sums,
                    test_clusters,
                    test_risk_sums.as_mut(),
                );
                start_pos += 1;
            }
        }
        while stop_pos < n && stop[stop_order[stop_pos]] < moment.time {
            update_cluster_risk_sums(
                stop_order[stop_pos],
                -1.0,
                covariates,
                weights,
                clusters,
                &mut risk_sums,
                test_clusters,
                test_risk_sums.as_mut(),
            );
            stop_pos += 1;
        }

        let total_event_weight: f64 = moment
            .events
            .iter()
            .map(|&idx| weights.map_or(1.0, |values| values[idx]))
            .sum();
        let cluster_values = cluster_influence_at_time(
            moment,
            covariates,
            weights,
            clusters,
            &risk_sums,
            total_event_weight,
        );
        for (cluster_idx, values) in cluster_values.iter().enumerate() {
            for (column_values, &value) in dfbeta[cluster_idx].iter_mut().zip(&values.dfbeta) {
                column_values[time_idx] = value;
            }
        }

        let test_values = if let Some(test_sums) = &test_risk_sums {
            cluster_influence_at_time(
                moment,
                covariates,
                weights,
                test_clusters,
                test_sums,
                total_event_weight,
            )
        } else {
            cluster_values
        };
        for (cluster_idx, values) in test_values.iter().enumerate() {
            for (column, (test_influence, &dfbeta)) in test_influence[cluster_idx]
                .iter_mut()
                .zip(&values.dfbeta)
                .enumerate()
            {
                let test_value = if test == AaregTest::Nrisk {
                    dfbeta * moment.risk
                } else if test == AaregTest::Variance && nvar > 1 && column > 0 {
                    values.centered_score[column - 1]
                } else {
                    dfbeta * moment.time_weight[column]
                };
                *test_influence += test_value;
            }
        }
    }

    let mut robust = vec![0.0; width * width];
    for row in &test_influence {
        add_outer_product(&mut robust, row);
    }
    (dfbeta, nested_square(robust, width))
}

#[allow(clippy::too_many_arguments)]
fn influence_values(
    moments: &[RiskMoment],
    covariates: ArrayView2<'_, f64>,
    start: Option<&[f64]>,
    stop: &[f64],
    weights: Option<&[f64]>,
    cluster: Option<&[i32]>,
    test_cluster: Option<&[i32]>,
    test: AaregTest,
) -> (Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>) {
    if let Some(clusters) = cluster {
        influence_values_clustered(
            moments,
            covariates,
            start,
            stop,
            weights,
            clusters,
            test_cluster,
            test,
        )
    } else {
        influence_values_rowwise(
            moments,
            covariates,
            start,
            stop,
            weights,
            None,
            test_cluster,
            test,
        )
    }
}

pub fn aareg_fit(data: &AaregData, options: &AaregOptions) -> SurvivalResult<AaregFitResult> {
    let AaregData {
        stop,
        status,
        covariates,
        start,
        weights,
        cluster,
        test_cluster,
    } = data;
    let covariates = covariates.view();
    let nvar = validate_inputs(
        stop,
        status,
        covariates,
        start.as_deref(),
        weights.as_deref(),
        cluster.as_deref(),
        test_cluster.as_deref(),
    )?;
    validate_fit_options(options.qrtol, &options.taper)?;

    let mut moments = risk_moments(
        stop,
        status,
        covariates,
        start.as_deref(),
        weights.as_deref(),
        nvar,
    );
    let total_times = moments.len();
    taper_covariances(&mut moments, &options.taper, nvar);
    let retained = prepare_retained_moments(&mut moments, nvar, options.nmin, options.qrtol)?;
    moments.truncate(retained);

    let grouped_coefficients: Vec<Vec<Vec<f64>>> = moments
        .iter()
        .map(|moment| {
            moment
                .events
                .iter()
                .map(|&event_idx| {
                    coefficient_row(moment, event_idx, covariates, weights.as_deref())
                })
                .collect()
        })
        .collect();
    let (test_statistic, test_variance) = model_test(
        &moments,
        &grouped_coefficients,
        covariates,
        weights.as_deref(),
        options.test,
    );
    let (dfbeta_values, robust_test_variance) = if options.dfbeta {
        let (values, variance) = influence_values(
            &moments,
            covariates,
            start.as_deref(),
            stop,
            weights.as_deref(),
            cluster.as_deref(),
            test_cluster.as_deref(),
            options.test,
        );
        (Some(values), Some(variance))
    } else {
        (None, None)
    };

    let mut times = Vec::new();
    let mut n_risk = Vec::new();
    let mut coefficient = Vec::new();
    let mut time_weights = Vec::new();
    for (moment, rows) in moments.iter().zip(grouped_coefficients) {
        for row in rows {
            times.push(moment.time);
            n_risk.push(moment.risk);
            coefficient.push(row);
            time_weights.push(moment.time_weight.clone());
        }
    }

    Ok(AaregFitResult {
        n: vec![stop.len(), retained, total_times],
        times,
        n_risk,
        coefficient,
        test_statistic,
        test_variance,
        test: options.test.name().to_string(),
        time_weights,
        dfbeta: dfbeta_values,
        robust_test_variance,
    })
}

#[doc = " [`aareg_fit`] for Python; `taper` defaults to `[1]`."]
#[cfg(feature = "python")]
#[pyfunction(name = "aareg_fit")]
#[pyo3(signature = (
    stop,
    status,
    covariates,
    start=None,
    weights=None,
    cluster=None,
    qrtol=1e-7,
    nmin=None,
    dfbeta=false,
    taper=None,
    test="aalen",
    test_cluster=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn aareg_fit_py(
    py: Python<'_>,
    stop: FloatVec,
    status: IntVec,
    covariates: FloatMatrix,
    start: Option<FloatVec>,
    weights: Option<FloatVec>,
    cluster: Option<IntVec>,
    qrtol: f64,
    nmin: Option<usize>,
    dfbeta: bool,
    taper: Option<Vec<f64>>,
    test: &str,
    test_cluster: Option<IntVec>,
) -> PyResult<AaregFitResult> {
    let data = AaregData {
        stop: stop.into_inner(),
        status: status.into_inner(),
        covariates: covariates.into_inner(),
        start: start.map(FloatVec::into_inner),
        weights: weights.map(FloatVec::into_inner),
        cluster: cluster.map(IntVec::into_inner),
        test_cluster: test_cluster.map(IntVec::into_inner),
    };
    let options = AaregOptions {
        qrtol,
        nmin,
        dfbeta,
        taper: taper.unwrap_or_else(|| vec![1.0]),
        test: AaregTest::parse(test)?,
    };
    Ok(py.detach(|| aareg_fit(&data, &options))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-11,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn right_censored_fit_matches_reference_values() {
        let result = aareg_fit(
            &AaregData {
                stop: vec![1.0, 2.0, 2.0, 3.0, 4.0, 4.0],
                status: vec![1, 1, 1, 1, 0, 1],
                covariates: array![
                    [0.0, 1.0],
                    [1.0, 0.0],
                    [2.0, 1.0],
                    [1.0, 2.0],
                    [3.0, -1.0],
                    [-1.0, 0.0],
                ],
                start: None,
                weights: None,
                cluster: None,
                test_cluster: None,
            },
            &AaregOptions {
                nmin: Some(1),
                ..AaregOptions::default()
            },
        )
        .expect("fit should succeed");

        assert_eq!(result.n, vec![6, 3, 4]);
        assert_eq!(result.times, vec![1.0, 2.0, 2.0, 3.0]);
        assert_eq!(result.n_risk, vec![6.0, 5.0, 5.0, 3.0]);
        let expected = [
            [0.225490196078431, -0.088235294117647, 0.0588235294117647],
            [0.278538812785388, -0.0365296803652968, -0.0867579908675799],
            [0.00456621004566216, 0.114155251141552, 0.146118721461187],
            [0.1, 0.1, 0.4],
        ];
        for (actual, expected_row) in result.coefficient.iter().zip(expected) {
            for (&actual_value, expected_value) in actual.iter().zip(expected_row) {
                assert_close(actual_value, expected_value);
            }
        }
        let expected_statistic = [1.45943838575418, 0.549950049950051, 2.26212121212121];
        for (&actual, expected) in result.test_statistic.iter().zip(expected_statistic) {
            assert_close(actual, expected);
        }
    }

    #[test]
    fn counting_weighted_fit_matches_reference_values() {
        let result = aareg_fit(
            &AaregData {
                stop: vec![1.0, 3.0, 3.0, 4.0, 4.0, 2.0],
                status: vec![1, 1, 0, 1, 0, 1],
                covariates: array![
                    [0.0, 1.0],
                    [1.0, 0.0],
                    [2.0, 1.0],
                    [1.0, 2.0],
                    [3.0, -1.0],
                    [-1.0, 0.0],
                ],
                start: Some(vec![0.0, 0.0, 1.0, 0.0, 2.0, 1.0]),
                weights: Some(vec![1.0, 2.0, 0.5, 1.5, 1.0, 3.0]),
                cluster: None,
                test_cluster: None,
            },
            &AaregOptions {
                nmin: Some(1),
                ..AaregOptions::default()
            },
        )
        .expect("fit should succeed");

        assert_eq!(result.n, vec![6, 3, 4]);
        assert_eq!(result.times, vec![1.0, 2.0, 3.0]);
        assert_eq!(result.n_risk, vec![4.5, 7.0, 5.0]);
        let expected = [
            [1.0, -1.0, 0.0],
            [0.53030303030303, -0.439393939393939, -0.0151515151515152],
            [1.69411764705882, -0.705882352941176, -0.470588235294118],
        ];
        for (actual, expected_row) in result.coefficient.iter().zip(expected) {
            for (&actual_value, expected_value) in actual.iter().zip(expected_row) {
                assert_close(actual_value, expected_value);
            }
        }
    }

    #[test]
    fn clustered_influence_matches_reference_values() {
        let result = aareg_fit(
            &AaregData {
                stop: vec![1.0, 2.0, 2.0, 3.0, 4.0, 4.0],
                status: vec![1, 1, 1, 1, 0, 1],
                covariates: array![[0.0], [1.0], [2.0], [1.0], [3.0], [-1.0],],
                start: Some(vec![0.0; 6]),
                weights: None,
                cluster: Some(vec![0, 0, 1, 1, 2, 2]),
                test_cluster: None,
            },
            &AaregOptions {
                nmin: Some(1),
                dfbeta: true,
                ..AaregOptions::default()
            },
        )
        .expect("fit should succeed");

        let dfbeta = result.dfbeta.expect("dfbeta should be present");
        let expected = [
            [
                [0.167777777777778, 0.139462809917355, 0.0, 0.0],
                [-0.0733333333333333, -0.0139462809917355, 0.0, 0.0],
            ],
            [
                [
                    -0.0322222222222222,
                    -0.0382231404958678,
                    0.222222222222222,
                    0.0,
                ],
                [-0.00666666666666667, 0.0583677685950413, 0.0, 0.0],
            ],
            [
                [
                    -0.135555555555556,
                    -0.101239669421488,
                    -0.222222222222222,
                    0.0,
                ],
                [0.08, -0.0444214876033058, 0.0, 0.0],
            ],
        ];
        for (actual_cluster, expected_cluster) in dfbeta.iter().zip(expected) {
            for (actual_column, expected_column) in actual_cluster.iter().zip(expected_cluster) {
                for (&actual, expected) in actual_column.iter().zip(expected_column) {
                    assert_close(actual, expected);
                }
            }
        }
        let robust = result
            .robust_test_variance
            .expect("robust test variance should be present");
        let expected_robust = [
            [2.70951324322773, -1.27139864554637],
            [-1.27139864554637, 1.09997704315886],
        ];
        for (actual_row, expected_row) in robust.iter().zip(expected_robust) {
            for (&actual, expected) in actual_row.iter().zip(expected_row) {
                assert_close(actual, expected);
            }
        }
    }

    #[test]
    fn tapered_fit_matches_reference_values() {
        let result = aareg_fit(
            &AaregData {
                stop: vec![1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0],
                status: vec![1, 1, 1, 1, 0, 1, 1, 1],
                covariates: array![
                    [0.0, 1.0],
                    [1.0, 0.0],
                    [2.0, 1.0],
                    [1.0, 2.0],
                    [3.0, -1.0],
                    [-1.0, 0.0],
                    [0.25, 0.5],
                    [1.5, -0.5],
                ],
                start: None,
                weights: Some(vec![1.0, 2.0, 0.5, 1.5, 1.0, 3.0, 1.25, 0.75]),
                cluster: None,
                test_cluster: None,
            },
            &AaregOptions {
                nmin: Some(1),
                taper: vec![1.0, 2.0, 4.0],
                ..AaregOptions::default()
            },
        )
        .expect("tapered fit should succeed");

        assert_eq!(result.n, vec![8, 5, 6]);
        let expected_statistic = [6.03082880188496, -1.10314578979036, 3.14780371938323];
        for (&actual, expected) in result.test_statistic.iter().zip(expected_statistic) {
            assert_close(actual, expected);
        }
        let expected_last_coefficient = [0.590576698540064, -0.0637179490991195, 0.641764618999422];
        for (&actual, expected) in result
            .coefficient
            .last()
            .expect("fit should retain coefficients")
            .iter()
            .zip(expected_last_coefficient)
        {
            assert_close(actual, expected);
        }
    }

    #[test]
    fn variance_test_matches_reference_values() {
        let result = aareg_fit(
            &AaregData {
                stop: vec![1.0, 2.0, 2.0, 3.0, 4.0, 4.0],
                status: vec![1, 1, 1, 1, 0, 1],
                covariates: array![
                    [0.0, 1.0],
                    [1.0, 0.0],
                    [2.0, 1.0],
                    [1.0, 2.0],
                    [3.0, -1.0],
                    [-1.0, 0.0],
                ],
                start: None,
                weights: Some(vec![1.0, 2.0, 0.5, 1.5, 1.0, 3.0]),
                cluster: None,
                test_cluster: None,
            },
            &AaregOptions {
                nmin: Some(1),
                test: AaregTest::Variance,
                ..AaregOptions::default()
            },
        )
        .expect("variance test should succeed");

        let expected_statistic = [2.18465909090909, 2.78440656565657];
        for (&actual, expected) in result.test_statistic.iter().zip(expected_statistic) {
            assert_close(actual, expected);
        }
        let expected_variance = [
            [2.72230920712810, 2.07232570735767],
            [2.07232570735767, 6.90703924105321],
        ];
        for (actual_row, expected_row) in result.test_variance.iter().zip(expected_variance) {
            for (&actual, expected) in actual_row.iter().zip(expected_row) {
                assert_close(actual, expected);
            }
        }
    }

    #[test]
    fn distinct_test_clusters_match_counting_process_reference_order() {
        let result = aareg_fit(
            &AaregData {
                stop: vec![1.0, 3.0, 3.0, 4.0, 4.0, 2.0],
                status: vec![1, 1, 0, 1, 0, 1],
                covariates: array![
                    [0.0, 1.0],
                    [1.0, 0.0],
                    [2.0, 1.0],
                    [1.0, 2.0],
                    [3.0, -1.0],
                    [-1.0, 0.0],
                ],
                start: Some(vec![0.0, 0.0, 1.0, 0.0, 2.0, 1.0]),
                weights: Some(vec![1.0, 2.0, 0.5, 1.5, 1.0, 3.0]),
                cluster: Some(vec![0, 0, 1, 1, 2, 2]),
                test_cluster: Some(vec![0, 1, 1, 2, 2, 0]),
            },
            &AaregOptions {
                nmin: Some(1),
                dfbeta: true,
                taper: vec![1.0, 2.0],
                ..AaregOptions::default()
            },
        )
        .expect("fit should succeed");

        let robust = result
            .robust_test_variance
            .expect("robust test variance should be present");
        let expected = [
            [0.637362888575849, -0.223925492768809, -0.320475445723996],
            [-0.223925492768809, 0.41881161043852, -0.107835817285858],
            [-0.320475445723996, -0.107835817285858, 0.305063630729396],
        ];
        for (actual_row, expected_row) in robust.iter().zip(expected) {
            for (&actual, expected) in actual_row.iter().zip(expected_row) {
                assert_close(actual, expected);
            }
        }
    }

    #[test]
    fn clustered_risk_sweep_matches_rowwise_influence() {
        let n = 180;
        let nvar = 3;
        let stop: Vec<f64> = (0..n)
            .map(|row| 1.0 + (row % 31) as f64 * 0.4 + (row / 31) as f64 * 0.003)
            .collect();
        let status: Vec<i32> = (0..n)
            .map(|row| i32::from(row % 4 != 0 && row % 9 != 0))
            .collect();
        let covariates = Array2::from_shape_fn((n, nvar), |(row, column)| {
            (row % (13 + column)) as f64 * 0.07 + (row * (column + 3) % 17) as f64 * 0.013
                - column as f64 * 0.2
        });
        let covariates = covariates.view();
        let weights: Vec<f64> = (0..n).map(|row| 0.6 + (row % 7) as f64 * 0.15).collect();
        let clusters: Vec<i32> = (0..n).map(|row| (row % 11) as i32).collect();
        let test_clusters: Vec<i32> = (0..n).map(|row| (row % 7) as i32).collect();
        let counting_start: Vec<f64> = stop
            .iter()
            .enumerate()
            .map(|(row, value)| value - 0.5 - (row % 6) as f64 * 0.2)
            .collect();

        for start in [None, Some(counting_start.as_slice())] {
            let mut moments = risk_moments(&stop, &status, covariates, start, Some(&weights), nvar);
            let retained = prepare_retained_moments(&mut moments, nvar, Some(12), 1e-7)
                .expect("deterministic input should retain full-rank moments");
            moments.truncate(retained);

            for test in [AaregTest::Aalen, AaregTest::Variance, AaregTest::Nrisk] {
                for test_cluster in [None, Some(test_clusters.as_slice())] {
                    let expected = influence_values_rowwise(
                        &moments,
                        covariates,
                        start,
                        &stop,
                        Some(&weights),
                        Some(&clusters),
                        test_cluster,
                        test,
                    );
                    let actual = influence_values_clustered(
                        &moments,
                        covariates,
                        start,
                        &stop,
                        Some(&weights),
                        &clusters,
                        test_cluster,
                        test,
                    );

                    for (actual_cluster, expected_cluster) in actual.0.iter().zip(&expected.0) {
                        for (actual_column, expected_column) in
                            actual_cluster.iter().zip(expected_cluster)
                        {
                            for (&actual_value, &expected_value) in
                                actual_column.iter().zip(expected_column)
                            {
                                let tolerance = 1e-9 * expected_value.abs().max(1.0);
                                assert!(
                                    (actual_value - expected_value).abs() <= tolerance,
                                    "{test:?} dfbeta mismatch: expected {expected_value}, got {actual_value}"
                                );
                            }
                        }
                    }
                    for (actual_row, expected_row) in actual.1.iter().zip(&expected.1) {
                        for (&actual_value, &expected_value) in actual_row.iter().zip(expected_row)
                        {
                            let tolerance = 1e-9 * expected_value.abs().max(1.0);
                            assert!(
                                (actual_value - expected_value).abs() <= tolerance,
                                "{test:?} variance mismatch: expected {expected_value}, got {actual_value}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The row-by-row influence sweep before rows outside the risk set were skipped and
    /// the influences moved to one buffer: the bitwise reference for that change.
    #[allow(clippy::too_many_arguments)]
    fn influence_values_rowwise_reference(
        moments: &[RiskMoment],
        covariates: ArrayView2<'_, f64>,
        start: Option<&[f64]>,
        stop: &[f64],
        weights: Option<&[f64]>,
        cluster: Option<&[i32]>,
        test_cluster: Option<&[i32]>,
        test: AaregTest,
    ) -> (Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>) {
        let n = stop.len();
        let nvar = covariates.ncols();
        let width = nvar + 1;
        let cluster_count = cluster
            .and_then(|values| values.iter().max().copied())
            .map_or(n, |value| value as usize + 1);
        let test_cluster = test_cluster.or(cluster);
        let test_cluster_count = test_cluster
            .and_then(|values| values.iter().max().copied())
            .map_or(n, |value| value as usize + 1);
        let mut dfbeta = vec![vec![vec![0.0; moments.len()]; width]; cluster_count];
        let mut test_influence = vec![vec![0.0; width]; test_cluster_count];
        let mut event_rows = vec![false; n];
        let mut event_rhs = vec![0.0; nvar];
        let mut summed_slopes = vec![0.0; nvar];
        let mut row_slopes = vec![0.0; nvar];
        for (time_idx, moment) in moments.iter().enumerate() {
            for &event_idx in &moment.events {
                event_rows[event_idx] = true;
            }
            let total_event_weight: f64 = moment
                .events
                .iter()
                .map(|&idx| weights.map_or(1.0, |values| values[idx]))
                .sum();
            summed_slopes.fill(0.0);
            for &event_idx in &moment.events {
                let event_weight = weights.map_or(1.0, |values| values[event_idx]);
                let event_covariates = covariates.row(event_idx);
                for column in 0..nvar {
                    event_rhs[column] = event_weight
                        * (event_covariates[column] - moment.mean[column])
                        / moment.risk;
                }
                for (row, slope) in summed_slopes.iter_mut().enumerate() {
                    *slope += (0..nvar)
                        .map(|column| moment.inverse[row * nvar + column] * event_rhs[column])
                        .sum::<f64>();
                }
            }
            for row_idx in 0..n {
                let row_covariates = covariates.row(row_idx);
                let at_risk = row_at_risk(start, stop, row_idx, moment.time);
                let event_indicator = usize::from(event_rows[row_idx]) as f64;
                let row_weight = if at_risk {
                    weights.map_or(1.0, |values| values[row_idx])
                } else {
                    0.0
                };
                let predicted = if at_risk {
                    total_event_weight / moment.risk
                        + (0..nvar)
                            .map(|column| {
                                (row_covariates[column] - moment.mean[column])
                                    * summed_slopes[column]
                            })
                            .sum::<f64>()
                } else {
                    0.0
                };
                let residual = event_indicator - predicted;
                let normalized_score = residual * row_weight / moment.risk;
                let intercept = if nvar == 0 {
                    normalized_score
                } else {
                    for (row, slope) in row_slopes.iter_mut().enumerate() {
                        *slope = (0..nvar)
                            .map(|column| {
                                moment.inverse[row * nvar + column]
                                    * normalized_score
                                    * (row_covariates[column] - moment.mean[column])
                            })
                            .sum();
                    }
                    normalized_score - dot(&row_slopes, &moment.mean)
                };
                let cluster_idx = cluster.map_or(row_idx, |values| values[row_idx] as usize);
                let test_cluster_idx =
                    test_cluster.map_or(row_idx, |values| values[row_idx] as usize);
                for column in 0..width {
                    let influence = if column == 0 {
                        intercept
                    } else {
                        row_slopes[column - 1]
                    };
                    dfbeta[cluster_idx][column][time_idx] += influence;
                    let test_value = if test == AaregTest::Nrisk {
                        influence * moment.risk
                    } else if test == AaregTest::Variance && nvar > 1 && column > 0 {
                        residual
                            * row_weight
                            * (row_covariates[column - 1] - moment.mean[column - 1])
                    } else {
                        influence * moment.time_weight[column]
                    };
                    test_influence[test_cluster_idx][column] += test_value;
                }
            }
            for &event_idx in &moment.events {
                event_rows[event_idx] = false;
            }
        }
        let mut robust = vec![0.0; width * width];
        for row in &test_influence {
            add_outer_product(&mut robust, row);
        }
        (dfbeta, nested_square(robust, width))
    }

    type Influence = (Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>);

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    fn assert_same_influence(actual: &Influence, expected: &Influence, context: &str) {
        assert_eq!(actual.0.len(), expected.0.len(), "{context}");
        for (actual, expected) in actual.0.iter().zip(&expected.0) {
            assert_eq!(actual.len(), expected.len(), "{context}");
            for (actual, expected) in actual.iter().zip(expected) {
                assert_eq!(bits(actual), bits(expected), "{context}: dfbeta");
            }
        }
        assert_eq!(actual.1.len(), expected.1.len(), "{context}");
        for (actual, expected) in actual.1.iter().zip(&expected.1) {
            assert_eq!(bits(actual), bits(expected), "{context}: robust variance");
        }
    }

    #[test]
    fn rowwise_influence_matches_the_full_sweep_bitwise() {
        let mut rng = crate::internal::rng::Rng::with_seed(20_261_115);
        for (n, nvar) in [(60, 0), (90, 1), (150, 3), (240, 2)] {
            // Coarse times give tied stops and tied event times.
            let stop: Vec<f64> = (0..n)
                .map(|_| 1.0 + rng.usize(0..25) as f64 * 0.5)
                .collect();
            let status: Vec<i32> = (0..n).map(|_| i32::from(rng.f64() < 0.65)).collect();
            let covariates = Array2::from_shape_fn((n, nvar), |_| rng.f64() * 4.0 - 2.0);
            let weights: Vec<f64> = (0..n).map(|_| 0.25 + rng.f64() * 2.0).collect();
            let entry: Vec<f64> = stop
                .iter()
                .map(|value| value - 0.25 - rng.f64() * 6.0)
                .collect();
            let clusters: Vec<i32> = (0..n).map(|_| rng.usize(0..n / 3) as i32).collect();
            let test_clusters: Vec<i32> = (0..n).map(|_| rng.usize(0..n / 5) as i32).collect();
            for start in [None, Some(entry.as_slice())] {
                for weights in [None, Some(weights.as_slice())] {
                    let mut moments =
                        risk_moments(&stop, &status, covariates.view(), start, weights, nvar);
                    let retained = prepare_retained_moments(&mut moments, nvar, Some(2), 1e-7)
                        .expect("random data should retain full-rank moments");
                    moments.truncate(retained);
                    let cases = [AaregTest::Aalen, AaregTest::Variance, AaregTest::Nrisk]
                        .into_iter()
                        .flat_map(|test| {
                            [None, Some(clusters.as_slice())]
                                .into_iter()
                                .map(move |cluster| (test, cluster))
                        });
                    for (test, cluster) in cases {
                        for test_cluster in [None, Some(test_clusters.as_slice())] {
                            let context = format!(
                                "n {n}, nvar {nvar}, start {}, weights {}, {test:?}, \
                                 cluster {}, test cluster {}",
                                start.is_some(),
                                weights.is_some(),
                                cluster.is_some(),
                                test_cluster.is_some()
                            );
                            let sweep = |reference: bool| {
                                let run = if reference {
                                    influence_values_rowwise_reference
                                } else {
                                    influence_values_rowwise
                                };
                                run(
                                    &moments,
                                    covariates.view(),
                                    start,
                                    &stop,
                                    weights,
                                    cluster,
                                    test_cluster,
                                    test,
                                )
                            };
                            assert_same_influence(&sweep(false), &sweep(true), &context);
                        }
                    }
                    // Non-finite moments keep the NaN their rows outside the risk set add.
                    let mut broken = moments.clone();
                    let last = broken.len() - 1;
                    broken[last].time_weight[0] = f64::INFINITY;
                    broken[0].risk = 0.0;
                    let sweep = |reference: bool| {
                        let run = if reference {
                            influence_values_rowwise_reference
                        } else {
                            influence_values_rowwise
                        };
                        run(
                            &broken,
                            covariates.view(),
                            start,
                            &stop,
                            weights,
                            None,
                            None,
                            AaregTest::Aalen,
                        )
                    };
                    let actual = sweep(false);
                    assert_same_influence(&actual, &sweep(true), "non-finite moments");
                    assert!(actual.1.iter().flatten().any(|value| value.is_nan()));
                }
            }
        }
    }

    #[test]
    fn rejects_invalid_survival_inputs() {
        let error = aareg_fit(
            &AaregData {
                stop: vec![1.0],
                status: vec![2],
                covariates: array![[0.0]],
                start: None,
                weights: None,
                cluster: None,
                test_cluster: None,
            },
            &AaregOptions {
                ..AaregOptions::default()
            },
        )
        .expect_err("non-binary status should fail");
        assert!(
            error
                .to_string()
                .contains("status must contain only 0 and 1")
        );
    }
}
