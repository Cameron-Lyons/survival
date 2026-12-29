use crate::core::risk_sweep::sort_rows_by_u64_key;
use crate::core::time_order::total_order_key;
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatMatrix, FloatVec, IntVec};
use crate::internal::qr::LinpackLeastSquares;
use ndarray::{Array2, ArrayView2};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::ops::Range;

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
    if let Some(slice) = covariates.as_slice() {
        if let Some(pos) = slice.iter().position(|value| !value.is_finite()) {
            let (row_idx, column_idx) = if covariates.is_standard_layout() {
                (pos / nvar, pos % nvar)
            } else {
                (pos % n, pos / n)
            };
            return Err(SurvivalError::invalid_input(format!(
                "covariates contains non-finite value at row {row_idx}, column {column_idx}"
            )));
        }
    } else if let Some(((row_idx, column_idx), _)) = covariates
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

fn sort_time_order(times: &[f64]) -> Vec<usize> {
    let n = times.len();
    if u32::try_from(n).is_ok() {
        let mut keyed: Vec<(u64, u32)> = times
            .iter()
            .enumerate()
            .map(|(row, &t)| (total_order_key(t), row as u32))
            .collect();
        sort_rows_by_u64_key(&mut keyed);
        keyed.into_iter().map(|(_, row)| row as usize).collect()
    } else {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&left, &right| times[left].total_cmp(&times[right]));
        order
    }
}

/// Flat contiguous storage for all risk-set moments, eliminating tens of
/// thousands of tiny per-moment heap allocations during `aareg_fit`.
struct FlatMoments {
    nvar: usize,
    times: Vec<f64>,
    risks: Vec<f64>,
    event_indices: Vec<usize>,
    event_ranges: Vec<Range<usize>>,
    means: Vec<f64>,
    covs: Vec<f64>,
    invs: Vec<f64>,
    twts: Vec<f64>,
}

impl FlatMoments {
    fn len(&self) -> usize {
        self.times.len()
    }

    fn truncate(&mut self, retained: usize) {
        let nvar = self.nvar;
        let n2 = nvar * nvar;
        let width = nvar + 1;
        self.times.truncate(retained);
        self.risks.truncate(retained);
        self.event_ranges.truncate(retained);
        self.means.truncate(retained * nvar);
        self.covs.truncate(retained * n2);
        self.invs.truncate(retained * n2);
        self.twts.truncate(retained * width);
    }

    fn to_risk_moments(&self) -> Vec<RiskMoment> {
        let nvar = self.nvar;
        let n2 = nvar * nvar;
        let width = nvar + 1;
        (0..self.len())
            .map(|m| RiskMoment {
                time: self.times[m],
                events: self.event_indices[self.event_ranges[m].clone()].to_vec(),
                risk: self.risks[m],
                mean: self.means[m * nvar..(m + 1) * nvar].to_vec(),
                inverse: self.invs[m * n2..(m + 1) * n2].to_vec(),
                time_weight: self.twts[m * width..(m + 1) * width].to_vec(),
            })
            .collect()
    }
}

fn build_flat_moments(
    stop: &[f64],
    status: &[i32],
    covariates: ArrayView2<'_, f64>,
    start: Option<&[f64]>,
    weights: Option<&[f64]>,
    nvar: usize,
    stop_order: &[usize],
    start_order: Option<&[usize]>,
) -> FlatMoments {
    let n = stop.len();
    let mut event_indices = Vec::new();
    let mut event_ranges: Vec<Range<usize>> = Vec::new();
    let mut group_times: Vec<f64> = Vec::new();
    for &idx in stop_order {
        if status[idx] != 1 {
            continue;
        }
        let t = stop[idx];
        if group_times.last().is_some_and(|&prev| prev == t) {
            event_indices.push(idx);
            event_ranges.last_mut().unwrap().end = event_indices.len();
        } else {
            let start_e = event_indices.len();
            event_indices.push(idx);
            group_times.push(t);
            event_ranges.push(start_e..event_indices.len());
        }
    }

    let m = group_times.len();
    let n2 = nvar * nvar;
    let x_std = covariates.as_standard_layout();
    let x_slice = x_std.as_slice().expect("standard layout");

    let mut center = vec![0.0; nvar];
    if n > 0 && nvar > 0 {
        for row in x_slice.chunks_exact(nvar) {
            for c in 0..nvar {
                center[c] += row[c];
            }
        }
        let inv_n = 1.0 / n as f64;
        for c in &mut center {
            *c *= inv_n;
        }
    }

    let mut s0 = 0.0;
    let mut s1 = vec![0.0; nvar];
    let mut s2 = vec![0.0; n2];
    let mut dx_buf = vec![0.0; nvar];
    let mut start_pos = 0;
    if start.is_none() {
        for idx in 0..n {
            let x_row = &x_slice[idx * nvar..(idx + 1) * nvar];
            update_risk_sums_flat(
                idx,
                1.0,
                x_row,
                &center,
                weights,
                &mut s0,
                &mut s1,
                &mut s2,
                &mut dx_buf,
            );
        }
        start_pos = n;
    }
    let mut stop_pos = 0;
    let mut risks = Vec::with_capacity(m);
    let mut means = vec![0.0; m * nvar];
    let mut covs = vec![0.0; m * n2];
    let mut centered = vec![0.0; nvar];

    for (t_idx, &time) in group_times.iter().enumerate() {
        if let (Some(values), Some(s_order)) = (start, start_order) {
            while start_pos < n && values[s_order[start_pos]] < time {
                let idx = s_order[start_pos];
                let x_row = &x_slice[idx * nvar..(idx + 1) * nvar];
                update_risk_sums_flat(
                    idx,
                    1.0,
                    x_row,
                    &center,
                    weights,
                    &mut s0,
                    &mut s1,
                    &mut s2,
                    &mut dx_buf,
                );
                start_pos += 1;
            }
        }
        while stop_pos < n && stop[stop_order[stop_pos]] < time {
            let idx = stop_order[stop_pos];
            let x_row = &x_slice[idx * nvar..(idx + 1) * nvar];
            update_risk_sums_flat(
                idx,
                -1.0,
                x_row,
                &center,
                weights,
                &mut s0,
                &mut s1,
                &mut s2,
                &mut dx_buf,
            );
            stop_pos += 1;
        }
        risks.push(s0);
        if s0 > 0.0 && nvar > 0 {
            let inv_s0 = 1.0 / s0;
            for c in 0..nvar {
                centered[c] = s1[c] * inv_s0;
            }
            let cov = &mut covs[t_idx * n2..(t_idx + 1) * n2];
            for row in 0..nvar {
                let cr = centered[row];
                let base = row * nvar;
                for col in row..nvar {
                    let val = s2[base + col] * inv_s0 - cr * centered[col];
                    cov[base + col] = val;
                    cov[col * nvar + row] = val;
                }
            }
            let mean = &mut means[t_idx * nvar..(t_idx + 1) * nvar];
            for column in 0..nvar {
                let square = s2[column * nvar + column] * inv_s0;
                if cov[column * nvar + column] <= CONSTANT_TOLERANCE * square {
                    for other in 0..nvar {
                        cov[column * nvar + other] = 0.0;
                        cov[other * nvar + column] = 0.0;
                    }
                }
                mean[column] = centered[column] + center[column];
            }
        }
    }

    FlatMoments {
        nvar,
        times: group_times,
        risks,
        event_indices,
        event_ranges,
        means,
        covs,
        invs: Vec::new(),
        twts: Vec::new(),
    }
}

fn taper_flat_covariances(moments: &mut FlatMoments, taper: &[f64]) {
    let m = moments.len();
    let nvar = moments.nvar;
    if taper.len() == 1 || m == 0 || nvar == 0 {
        return;
    }
    let n2 = nvar * nvar;
    let original = moments.covs.clone();
    for time_idx in 0..m {
        let window = taper.len().min(time_idx + 1);
        let first_time = time_idx + 1 - window;
        let first_weight = taper.len() - window;
        let denominator: f64 = taper[first_weight..].iter().sum();
        let dst = &mut moments.covs[time_idx * n2..(time_idx + 1) * n2];
        dst.fill(0.0);
        for offset in 0..window {
            let weight = taper[first_weight + offset] / denominator;
            let src = &original[(first_time + offset) * n2..(first_time + offset + 1) * n2];
            for (value, &orig) in dst.iter_mut().zip(src) {
                *value += orig * weight;
            }
        }
    }
}

#[inline(always)]
fn update_risk_sums_flat(
    idx: usize,
    sign: f64,
    x_row: &[f64],
    center: &[f64],
    weights: Option<&[f64]>,
    s0: &mut f64,
    s1: &mut [f64],
    s2: &mut [f64],
    dx_buf: &mut [f64],
) {
    let weight = sign * weights.map_or(1.0, |values| values[idx]);
    *s0 += weight;
    let nvar = x_row.len();
    for c in 0..nvar {
        let x = x_row[c] - center[c];
        dx_buf[c] = x;
        s1[c] += weight * x;
    }
    for row in 0..nvar {
        let wx = weight * dx_buf[row];
        let base = row * nvar;
        for col in row..nvar {
            s2[base + col] += wx * dx_buf[col];
        }
    }
}

/// Generic stack-allocated Cholesky inverse for symmetric positive definite
/// `n x n` matrices with compile-time buffer cap `CAP` (so `n <= 4` uses only
/// 128 bytes instead of zeroing 4 KiB).
#[inline]
fn try_spd_inverse_cap<const CAP: usize, const CAP2: usize>(
    values: &[f64],
    inv_out: &mut [f64],
    n: usize,
    tolerance: f64,
) -> bool {
    let mut l = [0.0f64; CAP2];
    let mut diag_orig = [0.0f64; CAP];
    for i in 0..n {
        let d = values[i * n + i];
        if !d.is_finite() || d <= 0.0 {
            return false;
        }
        diag_orig[i] = d;
    }
    for i in 0..n {
        for j in 0..i {
            let mut sum = values[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = sum / l[j * n + j];
        }
        let mut diag = diag_orig[i];
        for k in 0..i {
            let v = l[i * n + k];
            diag -= v * v;
        }
        if !diag.is_finite() || diag <= 1e-12 * diag_orig[i] {
            return false;
        }
        l[i * n + i] = diag.sqrt();
    }
    let mut linv = [0.0f64; CAP2];
    for i in 0..n {
        let inv_diag = 1.0 / l[i * n + i];
        if !inv_diag.is_finite() {
            return false;
        }
        linv[i * n + i] = inv_diag;
        for j in 0..i {
            let mut sum = 0.0;
            for k in j..i {
                sum -= l[i * n + k] * linv[k * n + j];
            }
            linv[i * n + j] = sum * inv_diag;
        }
    }
    for i in 0..n {
        for j in i..n {
            let mut sum = 0.0;
            for k in j..n {
                sum += linv[k * n + i] * linv[k * n + j];
            }
            if !sum.is_finite() {
                return false;
            }
            inv_out[i * n + j] = sum;
            inv_out[j * n + i] = sum;
        }
    }
    // Exact sufficient condition guaranteeing `LinpackLeastSquares::with_tolerance`
    // cannot drop any column in any pivot order:
    //   dist(cov[:, j], span_{k != j} cov[:, k]) == 1 / ||inv[j, :]||_2,
    // so requiring `||cov[:, j]||_2 * ||inv[j, :]||_2 * (10 * tol) < 1` ensures
    // `qraux[j] > 10 * tol * original[j]` regardless of column scale or order.
    let tol_sq = (10.0 * tolerance) * (10.0 * tolerance);
    for j in 0..n {
        let mut col_norm_sq = 0.0;
        let mut row_norm_sq = 0.0;
        let base = j * n;
        for i in 0..n {
            let v = values[i * n + j];
            let r = inv_out[base + i];
            col_norm_sq += v * v;
            row_norm_sq += r * r;
        }
        let lhs = col_norm_sq * row_norm_sq * tol_sq;
        if !(col_norm_sq > 0.0 && row_norm_sq > 0.0 && lhs.is_finite() && lhs < 1.0) {
            return false;
        }
    }
    true
}

/// Fast zero-allocation stack Cholesky inverse for well-conditioned symmetric
/// positive definite `n x n` covariance matrices (`1 <= n <= 16`), writing
/// directly into `inv_out` (`len == n * n`). Returns `false` if borderline or
/// singular so callers fall back to exact Linpack QR.
fn try_spd_inverse_into(values: &[f64], inv_out: &mut [f64], n: usize, tolerance: f64) -> bool {
    if !tolerance.is_finite() || tolerance >= 0.1 {
        return false;
    }
    match n {
        0 => false,
        1 => {
            let d = values[0];
            if d.is_finite() && d > 0.0 {
                let inv = 1.0 / d;
                if inv.is_finite() {
                    inv_out[0] = inv;
                    return true;
                }
            }
            false
        }
        2..=4 => try_spd_inverse_cap::<4, 16>(values, inv_out, n, tolerance),
        5..=8 => try_spd_inverse_cap::<8, 64>(values, inv_out, n, tolerance),
        9..=16 => try_spd_inverse_cap::<16, 256>(values, inv_out, n, tolerance),
        _ => false,
    }
}

fn pseudo_inverse_into(
    values: &[f64],
    inv_out: &mut [f64],
    n: usize,
    tolerance: f64,
) -> Option<usize> {
    if n == 0 {
        return Some(0);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    if try_spd_inverse_into(values, inv_out, n, tolerance) {
        return Some(n);
    }
    let columns: Vec<Vec<f64>> = (0..n)
        .map(|column| (0..n).map(|row| values[row * n + column]).collect())
        .collect();
    let qr = LinpackLeastSquares::with_tolerance(columns, n, tolerance);
    inv_out.fill(0.0);
    let mut unit = vec![0.0; n];
    for column in 0..n {
        unit.fill(0.0);
        unit[column] = 1.0;
        for (row, value) in qr.coefficients(&unit).into_iter().enumerate() {
            if !value.is_nan() {
                inv_out[row * n + column] = value;
            }
        }
    }
    Some(qr.rank())
}

#[cfg(test)]
fn pseudo_inverse(values: &[f64], n: usize, tolerance: f64) -> Option<(Vec<f64>, usize)> {
    if n == 0 {
        return Some((Vec::new(), 0));
    }
    let mut inverse = vec![0.0; n * n];
    let rank = pseudo_inverse_into(values, &mut inverse, n, tolerance)?;
    Some((inverse, rank))
}

fn prepare_retained_flat_moments(
    moments: &mut FlatMoments,
    nmin: Option<usize>,
    qrtol: f64,
) -> SurvivalResult<usize> {
    let nvar = moments.nvar;
    let n2 = nvar * nvar;
    let width = nvar + 1;
    let threshold = nmin.unwrap_or(3 * nvar) as f64;
    let mut retained = (0..moments.len())
        .filter(|&m| moments.risks[m] >= threshold && (nvar != 1 || moments.covs[m] > 0.0))
        .count();
    let mut last_inverse: Option<Vec<f64>> = None;
    if nvar > 1 {
        let mut tmp_inv = vec![0.0; n2];
        while retained > 0 {
            let cov = &moments.covs[(retained - 1) * n2..retained * n2];
            if pseudo_inverse_into(cov, &mut tmp_inv, nvar, qrtol).is_some_and(|rank| rank == nvar)
            {
                last_inverse = Some(tmp_inv);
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
    moments.times.truncate(retained);
    moments.risks.truncate(retained);
    moments.event_ranges.truncate(retained);
    moments.means.truncate(retained * nvar);
    moments.covs.truncate(retained * n2);
    moments.invs = vec![0.0; retained * n2];
    moments.twts = vec![0.0; retained * width];

    if nvar == 0 {
        for m in 0..retained {
            moments.twts[m] = moments.risks[m];
        }
        return Ok(retained);
    }

    let times = &moments.times;
    let risks = &moments.risks;
    let means = &moments.means;
    let covs = &moments.covs;
    let last_inverse_ref = last_inverse.as_deref();
    let compute_one = |m: usize, inv: &mut [f64], twt: &mut [f64]| -> SurvivalResult<()> {
        if m + 1 == retained
            && let Some(pre) = last_inverse_ref
        {
            inv.copy_from_slice(pre);
        } else {
            let cov = &covs[m * n2..(m + 1) * n2];
            pseudo_inverse_into(cov, inv, nvar, qrtol).ok_or_else(|| {
                SurvivalError::invalid_input(format!(
                    "risk covariance is not finite at event time {} (index {m})",
                    times[m]
                ))
            })?;
        }
        let mean = &means[m * nvar..(m + 1) * nvar];
        let risk = risks[m];
        let mut mean_inv_mean = 0.0;
        for row in 0..nvar {
            let mut acc = 0.0;
            let base = row * nvar;
            for col in 0..nvar {
                acc += inv[base + col] * mean[col];
            }
            mean_inv_mean += mean[row] * acc;
        }
        twt[0] = risk / (1.0 + mean_inv_mean);
        for col in 0..nvar {
            let diagonal = inv[col * nvar + col];
            twt[col + 1] = if diagonal == 0.0 {
                0.0
            } else {
                risk / diagonal
            };
        }
        Ok(())
    };

    if retained >= 512 {
        let threads = rayon::current_num_threads().clamp(2, 16);
        let chunk_moments = retained.div_ceil(threads).max(128);
        moments
            .invs
            .par_chunks_mut(chunk_moments * n2)
            .zip(moments.twts.par_chunks_mut(chunk_moments * width))
            .enumerate()
            .try_for_each(|(chunk_idx, (inv_chunk, twt_chunk))| {
                let base_m = chunk_idx * chunk_moments;
                for (local, (inv, twt)) in inv_chunk
                    .chunks_exact_mut(n2)
                    .zip(twt_chunk.chunks_exact_mut(width))
                    .enumerate()
                {
                    compute_one(base_m + local, inv, twt)?;
                }
                SurvivalResult::Ok(())
            })?;
    } else {
        for (m, (inv, twt)) in moments
            .invs
            .chunks_exact_mut(n2)
            .zip(moments.twts.chunks_exact_mut(width))
            .enumerate()
        {
            compute_one(m, inv, twt)?;
        }
    }
    Ok(retained)
}

#[inline(always)]
fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(x, y)| x * y).sum()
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

type FlatCoefficientsResult = (
    Vec<f64>,
    Vec<f64>,
    Vec<Vec<f64>>,
    Vec<Vec<f64>>,
    Vec<f64>,
    Vec<Vec<f64>>,
);

type FlatRangeChunk = (
    Vec<f64>,
    Vec<f64>,
    Vec<Vec<f64>>,
    Vec<Vec<f64>>,
    Vec<f64>,
    Vec<f64>,
);

/// Computes coefficients, `times`, `n_risk`, `time_weights`, `test_statistic`,
/// and `test_variance` directly from `FlatMoments` with minimal allocations.
fn flat_coefficients_and_test(
    moments: &FlatMoments,
    covariates: ArrayView2<'_, f64>,
    weights: Option<&[f64]>,
    test: AaregTest,
) -> FlatCoefficientsResult {
    let nvar = moments.nvar;
    let n2 = nvar * nvar;
    let width = nvar + 1;
    let total_events: usize = moments.event_ranges.iter().map(|r| r.end - r.start).sum();
    let x_std = covariates.as_standard_layout();
    let x_slice = x_std.as_slice().expect("standard layout");

    let test_width = if test == AaregTest::Variance && nvar > 1 {
        nvar
    } else {
        width
    };

    let run_range = |m_range: Range<usize>| -> FlatRangeChunk {
        let cap: usize = moments.event_ranges[m_range.clone()]
            .iter()
            .map(|r| r.end - r.start)
            .sum();
        let mut out_times = Vec::with_capacity(cap);
        let mut out_nrisk = Vec::with_capacity(cap);
        let mut out_coeffs = Vec::with_capacity(cap);
        let mut out_twts = Vec::with_capacity(cap);
        let mut statistic = vec![0.0; test_width];
        let mut variance = vec![0.0; test_width * test_width];
        let mut rhs_stack = [0.0f64; 16];
        let mut rhs_heap = Vec::new();
        let mut contrib_stack = [0.0f64; 17];
        let mut contrib_heap = Vec::new();

        for m in m_range {
            let time = moments.times[m];
            let risk = moments.risks[m];
            let inv_risk_base = 1.0 / risk;
            let mean = &moments.means[m * nvar..(m + 1) * nvar];
            let inv = &moments.invs[m * n2..(m + 1) * n2];
            let twt = &moments.twts[m * width..(m + 1) * width];
            let range = moments.event_ranges[m].clone();

            for &event_idx in &moments.event_indices[range] {
                let ew = weights.map_or(1.0, |ws| ws[event_idx]);
                let inv_risk = ew * inv_risk_base;
                let row = if nvar == 0 {
                    vec![inv_risk]
                } else {
                    let x_row = &x_slice[event_idx * nvar..(event_idx + 1) * nvar];
                    let rhs: &mut [f64] = if nvar <= rhs_stack.len() {
                        &mut rhs_stack[..nvar]
                    } else {
                        rhs_heap.resize(nvar, 0.0);
                        &mut rhs_heap[..nvar]
                    };
                    for c in 0..nvar {
                        rhs[c] = inv_risk * (x_row[c] - mean[c]);
                    }
                    let mut r_vec = Vec::with_capacity(width);
                    r_vec.push(0.0);
                    let mut mean_dot = 0.0;
                    for (r, &mean_r) in mean.iter().enumerate().take(nvar) {
                        let base = r * nvar;
                        let mut slope = 0.0;
                        for c in 0..nvar {
                            slope += inv[base + c] * rhs[c];
                        }
                        mean_dot += mean_r * slope;
                        r_vec.push(slope);
                    }
                    r_vec[0] = inv_risk - mean_dot;
                    r_vec
                };

                let contrib: &mut [f64] = if test_width <= contrib_stack.len() {
                    &mut contrib_stack[..test_width]
                } else {
                    contrib_heap.resize(test_width, 0.0);
                    &mut contrib_heap[..test_width]
                };
                if test == AaregTest::Variance && nvar > 1 {
                    let x_row = &x_slice[event_idx * nvar..(event_idx + 1) * nvar];
                    for c in 0..nvar {
                        contrib[c] = ew * (x_row[c] - mean[c]);
                    }
                } else if test == AaregTest::Nrisk {
                    for c in 0..width {
                        contrib[c] = row[c] * risk;
                    }
                } else {
                    for c in 0..width {
                        contrib[c] = row[c] * twt[c];
                    }
                }
                for c in 0..test_width {
                    statistic[c] += contrib[c];
                }
                add_outer_product(&mut variance, contrib);

                out_times.push(time);
                out_nrisk.push(risk);
                out_coeffs.push(row);
                out_twts.push(twt.to_vec());
            }
        }
        (
            out_times, out_nrisk, out_coeffs, out_twts, statistic, variance,
        )
    };

    let m_len = moments.len();
    if total_events >= 1024 && m_len >= 64 {
        let threads = rayon::current_num_threads().clamp(2, 16);
        let chunk = m_len.div_ceil(threads).max(32);
        let parts: Vec<_> = (0..m_len)
            .into_par_iter()
            .step_by(chunk)
            .map(|start| run_range(start..(start + chunk).min(m_len)))
            .collect();
        let mut out_times = Vec::with_capacity(total_events);
        let mut out_nrisk = Vec::with_capacity(total_events);
        let mut out_coeffs = Vec::with_capacity(total_events);
        let mut out_twts = Vec::with_capacity(total_events);
        let mut statistic = vec![0.0; test_width];
        let mut variance = vec![0.0; test_width * test_width];
        for (pt, pn, pc, pw, ps, pv) in parts {
            out_times.extend(pt);
            out_nrisk.extend(pn);
            out_coeffs.extend(pc);
            out_twts.extend(pw);
            for (a, b) in statistic.iter_mut().zip(&ps) {
                *a += b;
            }
            for (a, b) in variance.iter_mut().zip(&pv) {
                *a += b;
            }
        }
        (
            out_times,
            out_nrisk,
            out_coeffs,
            out_twts,
            statistic,
            nested_square(variance, test_width),
        )
    } else {
        let (out_times, out_nrisk, out_coeffs, out_twts, statistic, variance) = run_range(0..m_len);
        (
            out_times,
            out_nrisk,
            out_coeffs,
            out_twts,
            statistic,
            nested_square(variance, test_width),
        )
    }
}

/// Precomputed per-moment global terms shared by every cluster in parallel
/// clustered influence sweeps.
struct MomentGlobals<'a> {
    nvar: usize,
    times: &'a [f64],
    risks: &'a [f64],
    inv_risks: Vec<f64>,
    event_rates: Vec<f64>,
    means: &'a [f64],
    invs: &'a [f64],
    twts: &'a [f64],
    summed_slopes: Vec<f64>,
    ms_dots: Vec<f64>,
    outside_zero: Vec<bool>,
    all_finite: bool,
}

impl<'a> MomentGlobals<'a> {
    fn from_flat(moments: &'a FlatMoments, x_slice: &[f64], weights: Option<&[f64]>) -> Self {
        let m = moments.len();
        let nvar = moments.nvar;
        let n2 = nvar * nvar;
        let width = nvar + 1;
        let mut inv_risks = Vec::with_capacity(m);
        let mut event_rates = Vec::with_capacity(m);
        let mut summed_slopes = vec![0.0; m * nvar];
        let mut ms_dots = Vec::with_capacity(m);
        let mut outside_zero = Vec::with_capacity(m);
        let mut all_finite = true;
        let mut rhs = vec![0.0; nvar];

        for t in 0..m {
            let risk = moments.risks[t];
            let inv_risk = 1.0 / risk;
            inv_risks.push(inv_risk);
            let mean = &moments.means[t * nvar..(t + 1) * nvar];
            let inv = &moments.invs[t * n2..(t + 1) * n2];
            let twt = &moments.twts[t * width..(t + 1) * width];
            let mut total_ew = 0.0;
            rhs.fill(0.0);
            for &ev in &moments.event_indices[moments.event_ranges[t].clone()] {
                let ew = weights.map_or(1.0, |ws| ws[ev]);
                total_ew += ew;
                let e_scale = ew * inv_risk;
                let xr = &x_slice[ev * nvar..(ev + 1) * nvar];
                for c in 0..nvar {
                    rhs[c] += e_scale * (xr[c] - mean[c]);
                }
            }
            let event_rate = total_ew * inv_risk;
            event_rates.push(event_rate);
            let slopes = &mut summed_slopes[t * nvar..(t + 1) * nvar];
            let mut ms = 0.0;
            for r in 0..nvar {
                let base = r * nvar;
                let mut acc = 0.0;
                for c in 0..nvar {
                    acc += inv[base + c] * rhs[c];
                }
                slopes[r] = acc;
                ms += mean[r] * acc;
            }
            ms_dots.push(ms);
            let finite = risk.is_finite()
                && inv_risk.is_finite()
                && event_rate.is_finite()
                && ms.is_finite()
                && mean.iter().all(|v| v.is_finite())
                && inv.iter().all(|v| v.is_finite())
                && twt.iter().all(|v| v.is_finite())
                && slopes.iter().all(|v| v.is_finite());
            outside_zero.push(finite);
            all_finite &= finite;
        }

        Self {
            nvar,
            times: &moments.times,
            risks: &moments.risks,
            inv_risks,
            event_rates,
            means: &moments.means,
            invs: &moments.invs,
            twts: &moments.twts,
            summed_slopes,
            ms_dots,
            outside_zero,
            all_finite,
        }
    }
}

fn sweep_one_cluster<const FIXED: usize>(
    globals: &MomentGlobals<'_>,
    x_slice: &[f64],
    start: Option<&[f64]>,
    stop: &[f64],
    weights: Option<&[f64]>,
    c_stops: &[usize],
    c_events: &[usize],
    c_starts: &[usize],
    test: AaregTest,
    need_dfbeta: bool,
    need_test: bool,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let nvar = if FIXED > 0 { FIXED } else { globals.nvar };
    let n2 = nvar * nvar;
    let width = nvar + 1;
    let m = globals.times.len();

    let mut dfb_cols = if need_dfbeta {
        vec![vec![0.0; m]; width]
    } else {
        Vec::new()
    };
    let mut ti = if need_test {
        vec![0.0; width]
    } else {
        Vec::new()
    };

    let mut active_count = 0usize;
    let mut w_sum = 0.0f64;

    let mut cov_stack = [0.0f64; 16];
    let mut outer_stack = [0.0f64; 256];
    let mut cov_heap = Vec::new();
    let mut outer_heap = Vec::new();
    let (cov_sum, outer_sum): (&mut [f64], &mut [f64]) = if nvar <= 16 {
        (&mut cov_stack[..nvar], &mut outer_stack[..n2])
    } else {
        cov_heap.resize(nvar, 0.0);
        outer_heap.resize(n2, 0.0);
        (&mut cov_heap[..nvar], &mut outer_heap[..n2])
    };

    let add_row =
        |row_idx: usize, sign: f64, w_sum: &mut f64, cov_sum: &mut [f64], outer_sum: &mut [f64]| {
            let w = sign * weights.map_or(1.0, |ws| ws[row_idx]);
            *w_sum += w;
            let xr = &x_slice[row_idx * nvar..(row_idx + 1) * nvar];
            for r in 0..nvar {
                let wr = w * xr[r];
                cov_sum[r] += wr;
                let base = r * nvar;
                for col in r..nvar {
                    outer_sum[base + col] += wr * xr[col];
                }
            }
        };

    if start.is_none() {
        for &row_idx in c_stops {
            add_row(row_idx, 1.0, &mut w_sum, cov_sum, outer_sum);
        }
        active_count = c_stops.len();
    }

    let mut s_ptr = 0usize;
    let mut d_ptr = 0usize;
    let mut e_ptr = 0usize;

    let mut ev_cov_stack = [0.0f64; 16];
    let mut csum_stack = [0.0f64; 16];
    let mut cscore_stack = [0.0f64; 16];
    let mut slopes_stack = [0.0f64; 16];
    let mut scratch_heap = if nvar > 16 {
        vec![0.0; 4 * nvar]
    } else {
        Vec::new()
    };
    let (ev_cov, centered_sum, centered_score, slopes): (
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
    ) = if nvar <= 16 {
        (
            &mut ev_cov_stack[..nvar],
            &mut csum_stack[..nvar],
            &mut cscore_stack[..nvar],
            &mut slopes_stack[..nvar],
        )
    } else {
        let (a, rest) = scratch_heap.split_at_mut(nvar);
        let (b, rest) = rest.split_at_mut(nvar);
        let (c, d) = rest.split_at_mut(nvar);
        (a, b, c, d)
    };

    for (t, &time) in globals.times[..m].iter().enumerate() {
        if let Some(starts) = start {
            while s_ptr < c_starts.len() && starts[c_starts[s_ptr]] < time {
                add_row(c_starts[s_ptr], 1.0, &mut w_sum, cov_sum, outer_sum);
                active_count += 1;
                s_ptr += 1;
            }
        }
        while d_ptr < c_stops.len() && stop[c_stops[d_ptr]] < time {
            add_row(c_stops[d_ptr], -1.0, &mut w_sum, cov_sum, outer_sum);
            active_count -= 1;
            d_ptr += 1;
        }
        if active_count == 0 {
            w_sum = 0.0;
            cov_sum.fill(0.0);
            outer_sum.fill(0.0);
        }
        while e_ptr < c_events.len() && stop[c_events[e_ptr]] < time {
            e_ptr += 1;
        }
        let has_event = e_ptr < c_events.len() && stop[c_events[e_ptr]] == time;
        let mut ev_weight = 0.0;
        if has_event {
            ev_cov.fill(0.0);
            while e_ptr < c_events.len() && stop[c_events[e_ptr]] == time {
                let ev = c_events[e_ptr];
                let ew = weights.map_or(1.0, |ws| ws[ev]);
                ev_weight += ew;
                let xr = &x_slice[ev * nvar..(ev + 1) * nvar];
                for c in 0..nvar {
                    ev_cov[c] += ew * xr[c];
                }
                e_ptr += 1;
            }
        } else if active_count == 0 {
            if d_ptr == c_stops.len() && globals.all_finite {
                break;
            }
            if globals.outside_zero[t] {
                continue;
            }
        }

        let inv_risk = globals.inv_risks[t];
        let event_rate = globals.event_rates[t];
        let mean = &globals.means[t * nvar..(t + 1) * nvar];
        let inv = &globals.invs[t * n2..(t + 1) * n2];
        let s_slopes = &globals.summed_slopes[t * nvar..(t + 1) * nvar];
        let ms = globals.ms_dots[t];

        let mut cs = 0.0;
        for col in 0..nvar {
            let cv = cov_sum[col];
            cs += cv * s_slopes[col];
            centered_sum[col] = cv - mean[col] * w_sum;
        }
        for row in 0..nvar {
            let mut os_row = 0.0;
            for col in 0..row {
                os_row += outer_sum[col * nvar + row] * s_slopes[col];
            }
            let base = row * nvar;
            for col in row..nvar {
                os_row += outer_sum[base + col] * s_slopes[col];
            }
            let proj = os_row - mean[row] * cs - centered_sum[row] * ms;
            let c_ev = if has_event {
                ev_cov[row] - mean[row] * ev_weight
            } else {
                0.0
            };
            centered_score[row] = c_ev - event_rate * centered_sum[row] - proj;
        }

        let projected_mean = cs - w_sum * ms;
        let intercept_score = ev_weight - event_rate * w_sum - projected_mean;

        let mut slopes_dot_mean = 0.0;
        for row in 0..nvar {
            let base = row * nvar;
            let mut acc = 0.0;
            for col in 0..nvar {
                acc += inv[base + col] * centered_score[col];
            }
            let s_val = acc * inv_risk;
            slopes[row] = s_val;
            slopes_dot_mean += s_val * mean[row];
        }
        let dfb0 = intercept_score * inv_risk - slopes_dot_mean;

        if need_dfbeta {
            dfb_cols[0][t] = dfb0;
            for col in 0..nvar {
                dfb_cols[col + 1][t] = slopes[col];
            }
        }
        if need_test {
            let risk = globals.risks[t];
            let twt = &globals.twts[t * width..(t + 1) * width];
            ti[0] += if test == AaregTest::Nrisk {
                dfb0 * risk
            } else {
                dfb0 * twt[0]
            };
            if test == AaregTest::Nrisk {
                for col in 0..nvar {
                    ti[col + 1] += slopes[col] * risk;
                }
            } else if test == AaregTest::Variance && nvar > 1 {
                for col in 0..nvar {
                    ti[col + 1] += centered_score[col];
                }
            } else {
                for col in 0..nvar {
                    ti[col + 1] += slopes[col] * twt[col + 1];
                }
            }
        }
    }
    (dfb_cols, ti)
}

/// Evaluates clustered `dfbeta` and/or `test_influence` by inverting the loop
/// to parallelize independently across clusters: each cluster keeps its tiny
/// risk sums in registers/L1 and writes sequentially to only `nvar + 1` streams.
fn clustered_influence_sweep(
    globals: &MomentGlobals<'_>,
    x_slice: &[f64],
    start: Option<&[f64]>,
    stop: &[f64],
    weights: Option<&[f64]>,
    clusters: &[i32],
    stop_order: &[usize],
    start_order: Option<&[usize]>,
    event_flags: &[bool],
    test: AaregTest,
    need_dfbeta: bool,
    need_test: bool,
) -> (Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>) {
    let nvar = globals.nvar;
    let m = globals.times.len();
    let n_clusters = clusters
        .iter()
        .max()
        .copied()
        .map_or(0, |value| value as usize + 1);

    // Bucket rows by cluster preserving ascending stop/start order.
    let mut stop_by_cluster: Vec<Vec<usize>> = vec![Vec::new(); n_clusters];
    let mut events_by_cluster: Vec<Vec<usize>> = vec![Vec::new(); n_clusters];
    for &idx in stop_order {
        let c = clusters[idx] as usize;
        stop_by_cluster[c].push(idx);
        if event_flags[idx] {
            events_by_cluster[c].push(idx);
        }
    }
    let start_by_cluster: Vec<Vec<usize>> = if let Some(s_order) = start_order {
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n_clusters];
        for &idx in s_order {
            buckets[clusters[idx] as usize].push(idx);
        }
        buckets
    } else {
        Vec::new()
    };

    let run_cluster = |c_idx: usize| -> (Vec<Vec<f64>>, Vec<f64>) {
        let c_stops = &stop_by_cluster[c_idx];
        let c_events = &events_by_cluster[c_idx];
        let c_starts: &[usize] = if start.is_some() {
            &start_by_cluster[c_idx]
        } else {
            &[]
        };
        macro_rules! run_fixed {
            ($p:expr) => {
                sweep_one_cluster::<$p>(
                    globals,
                    x_slice,
                    start,
                    stop,
                    weights,
                    c_stops,
                    c_events,
                    c_starts,
                    test,
                    need_dfbeta,
                    need_test,
                )
            };
        }
        match nvar {
            1 => run_fixed!(1),
            2 => run_fixed!(2),
            3 => run_fixed!(3),
            4 => run_fixed!(4),
            _ => run_fixed!(0),
        }
    };

    let per_cluster: Vec<(Vec<Vec<f64>>, Vec<f64>)> = if n_clusters >= 4 && n_clusters * m >= 4096 {
        (0..n_clusters).into_par_iter().map(run_cluster).collect()
    } else {
        (0..n_clusters).map(run_cluster).collect()
    };

    let mut dfbeta = if need_dfbeta {
        Vec::with_capacity(n_clusters)
    } else {
        Vec::new()
    };
    let mut test_influence = if need_test {
        Vec::with_capacity(n_clusters)
    } else {
        Vec::new()
    };
    for (dfb, ti) in per_cluster {
        if need_dfbeta {
            dfbeta.push(dfb);
        }
        if need_test {
            test_influence.push(ti);
        }
    }
    (dfbeta, test_influence)
}

fn influence_values_clustered_with_globals(
    globals: &MomentGlobals<'_>,
    x_slice: &[f64],
    start: Option<&[f64]>,
    stop: &[f64],
    weights: Option<&[f64]>,
    clusters: &[i32],
    test_cluster: Option<&[i32]>,
    test: AaregTest,
    stop_order: &[usize],
    start_order: Option<&[usize]>,
    event_flags: &[bool],
) -> (Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>) {
    let width = globals.nvar + 1;
    let test_clusters = test_cluster.unwrap_or(clusters);
    let same_clusters = clusters == test_clusters;
    let (dfbeta, test_influence) = if same_clusters {
        clustered_influence_sweep(
            globals,
            x_slice,
            start,
            stop,
            weights,
            clusters,
            stop_order,
            start_order,
            event_flags,
            test,
            true,
            true,
        )
    } else {
        let (dfbeta, _) = clustered_influence_sweep(
            globals,
            x_slice,
            start,
            stop,
            weights,
            clusters,
            stop_order,
            start_order,
            event_flags,
            test,
            true,
            false,
        );
        let (_, test_influence) = clustered_influence_sweep(
            globals,
            x_slice,
            start,
            stop,
            weights,
            test_clusters,
            stop_order,
            start_order,
            event_flags,
            test,
            false,
            true,
        );
        (dfbeta, test_influence)
    };
    let mut robust = vec![0.0; width * width];
    for row in &test_influence {
        add_outer_product(&mut robust, row);
    }
    (dfbeta, nested_square(robust, width))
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

    // Sort `stop` (and `start`) ONCE and reuse across moment computation and
    // clustered influence sweeps.
    let stop_order = sort_time_order(stop);
    let start_order = start.as_deref().map(sort_time_order);
    let mut flat = build_flat_moments(
        stop,
        status,
        covariates,
        start.as_deref(),
        weights.as_deref(),
        nvar,
        &stop_order,
        start_order.as_deref(),
    );
    let total_times = flat.len();
    taper_flat_covariances(&mut flat, &options.taper);
    let retained = prepare_retained_flat_moments(&mut flat, options.nmin, options.qrtol)?;
    flat.truncate(retained);

    let (times, n_risk, coefficient, time_weights, test_statistic, test_variance) =
        flat_coefficients_and_test(&flat, covariates, weights.as_deref(), options.test);

    let (dfbeta_values, robust_test_variance) = if options.dfbeta {
        let (values, variance) = if let Some(clusters) = cluster.as_deref() {
            let x_std = covariates.as_standard_layout();
            let x_slice = x_std.as_slice().expect("standard layout");
            let mut event_flags = vec![false; stop.len()];
            for r in &flat.event_ranges {
                for &ev in &flat.event_indices[r.clone()] {
                    event_flags[ev] = true;
                }
            }
            let globals = MomentGlobals::from_flat(&flat, x_slice, weights.as_deref());
            influence_values_clustered_with_globals(
                &globals,
                x_slice,
                start.as_deref(),
                stop,
                weights.as_deref(),
                clusters,
                test_cluster.as_deref(),
                options.test,
                &stop_order,
                start_order.as_deref(),
                &event_flags,
            )
        } else {
            let moments = flat.to_risk_moments();
            influence_values_rowwise(
                &moments,
                covariates,
                start.as_deref(),
                stop,
                weights.as_deref(),
                None,
                test_cluster.as_deref(),
                options.test,
            )
        };
        (Some(values), Some(variance))
    } else {
        (None, None)
    };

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
            let stop_order = sort_time_order(&stop);
            let start_order = start.map(sort_time_order);
            let mut flat = build_flat_moments(
                &stop,
                &status,
                covariates,
                start,
                Some(&weights),
                nvar,
                &stop_order,
                start_order.as_deref(),
            );
            let retained = prepare_retained_flat_moments(&mut flat, Some(12), 1e-7)
                .expect("deterministic input should retain full-rank moments");
            flat.truncate(retained);
            let moments = flat.to_risk_moments();
            let x_std = covariates.as_standard_layout();
            let x_slice = x_std.as_slice().unwrap();
            let mut event_flags = vec![false; n];
            for r in &flat.event_ranges {
                for &ev in &flat.event_indices[r.clone()] {
                    event_flags[ev] = true;
                }
            }
            let globals = MomentGlobals::from_flat(&flat, x_slice, Some(&weights));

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
                    let actual = influence_values_clustered_with_globals(
                        &globals,
                        x_slice,
                        start,
                        &stop,
                        Some(&weights),
                        &clusters,
                        test_cluster,
                        test,
                        &stop_order,
                        start_order.as_deref(),
                        &event_flags,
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
                    let stop_order = sort_time_order(&stop);
                    let start_order = start.map(sort_time_order);
                    let mut flat = build_flat_moments(
                        &stop,
                        &status,
                        covariates.view(),
                        start,
                        weights,
                        nvar,
                        &stop_order,
                        start_order.as_deref(),
                    );
                    let retained = prepare_retained_flat_moments(&mut flat, Some(2), 1e-7)
                        .expect("random data should retain full-rank moments");
                    flat.truncate(retained);
                    let moments = flat.to_risk_moments();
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

    #[test]
    fn large_flat_and_clustered_paths_match_rowwise_reference() {
        for (nvar, with_start, test) in [
            (3, false, AaregTest::Aalen),
            (3, true, AaregTest::Variance),
            (4, false, AaregTest::Nrisk),
            (4, true, AaregTest::Aalen),
        ] {
            let n = 1200; // triggers radix sort, parallel prepare_retained_flat_moments, parallel flat_coefficients_and_test, and parallel clustered_influence_sweep
            let stop: Vec<f64> = (0..n)
                .map(|i| 2.0 + (i % 60) as f64 * 0.25 + (i / 60) as f64 * 0.01)
                .collect();
            let start: Option<Vec<f64>> = with_start.then(|| {
                stop.iter()
                    .enumerate()
                    .map(|(i, &s)| s * ((i * 19 + 7) % 50) as f64 / 100.0)
                    .collect()
            });
            let status: Vec<i32> = (0..n).map(|i| i32::from(i % 4 != 0)).collect();
            let covariates = Array2::from_shape_fn((n, nvar), |(i, j)| {
                ((i * (j + 5) + j * 3) % 23) as f64 * 0.1 - 1.0
            });
            let weights: Vec<f64> = (0..n).map(|i| 0.7 + (i % 7) as f64 * 0.1).collect();
            let clusters: Vec<i32> = (0..n).map(|i| (i % 40) as i32).collect();

            let data = AaregData {
                stop: stop.clone(),
                status: status.clone(),
                covariates: covariates.clone(),
                start: start.clone(),
                weights: Some(weights.clone()),
                cluster: Some(clusters.clone()),
                test_cluster: None,
            };
            let options = AaregOptions {
                nmin: Some(12),
                dfbeta: true,
                test,
                ..AaregOptions::default()
            };
            let fit = aareg_fit(&data, &options).unwrap();
            let stop_order = sort_time_order(&stop);
            let start_order = start.as_deref().map(sort_time_order);
            let mut flat = build_flat_moments(
                &stop,
                &status,
                covariates.view(),
                start.as_deref(),
                Some(&weights),
                nvar,
                &stop_order,
                start_order.as_deref(),
            );
            let retained =
                prepare_retained_flat_moments(&mut flat, Some(12), options.qrtol).unwrap();
            flat.truncate(retained);
            let moments = flat.to_risk_moments();
            let (ref_dfb, ref_rob) = influence_values_rowwise(
                &moments,
                covariates.view(),
                start.as_deref(),
                &stop,
                Some(&weights),
                Some(&clusters),
                None,
                test,
            );
            let check = |a: f64, r: f64| assert!((a - r).abs() <= 1e-9 * r.abs().max(1.0));
            for (ac, rc) in fit.dfbeta.as_ref().unwrap().iter().zip(&ref_dfb) {
                for (a_col, r_col) in ac.iter().zip(rc) {
                    for (&a, &r) in a_col.iter().zip(r_col) {
                        check(a, r);
                    }
                }
            }
            for (ar, rr) in fit
                .robust_test_variance
                .as_ref()
                .unwrap()
                .iter()
                .zip(&ref_rob)
            {
                for (&a, &r) in ar.iter().zip(rr) {
                    check(a, r);
                }
            }
        }
    }

    #[test]
    fn spd_inverse_falls_back_to_linpack_qr_for_borderline_and_scaled_cases() {
        let qr_ref = |values: &[f64], n: usize, tol: f64| -> (Vec<f64>, usize) {
            let columns: Vec<Vec<f64>> = (0..n)
                .map(|c| (0..n).map(|r| values[r * n + c]).collect())
                .collect();
            let qr = LinpackLeastSquares::with_tolerance(columns, n, tol);
            let mut inv = vec![0.0; n * n];
            let mut unit = vec![0.0; n];
            for c in 0..n {
                unit.fill(0.0);
                unit[c] = 1.0;
                for (r, v) in qr.coefficients(&unit).into_iter().enumerate() {
                    if !v.is_nan() {
                        inv[r * n + c] = v;
                    }
                }
            }
            (inv, qr.rank())
        };

        // 1. Near-collinear matrix in the 1000x band below qrtol = 1e-7.
        let near_collinear = [1.0, 1.0 - 1e-8, 1.0 - 1e-8, 1.0];
        let (inv1, rank1) = pseudo_inverse(&near_collinear, 2, 1e-7).unwrap();
        let (ref_inv1, ref_rank1) = qr_ref(&near_collinear, 2, 1e-7);
        assert_eq!(rank1, ref_rank1);
        assert_eq!(rank1, 1);
        assert_eq!(inv1, ref_inv1);

        // 2. Disparate column scales with ordinary correlation (rho = 0.5).
        let disparate = [1e16, 5e7, 5e7, 1.0];
        let (inv2, rank2) = pseudo_inverse(&disparate, 2, 1e-7).unwrap();
        let (ref_inv2, ref_rank2) = qr_ref(&disparate, 2, 1e-7);
        assert_eq!(rank2, ref_rank2);
        assert_eq!(rank2, 1);
        assert_eq!(inv2, ref_inv2);

        // 3. n == 1 with qrtol > 1.0 must drop the sole column just like LinpackQr.
        let scalar = [2.5];
        let (inv3, rank3) = pseudo_inverse(&scalar, 1, 2.0).unwrap();
        let (ref_inv3, ref_rank3) = qr_ref(&scalar, 1, 2.0);
        assert_eq!(rank3, ref_rank3);
        assert_eq!(rank3, 0);
        assert_eq!(inv3, ref_inv3);
    }
}
