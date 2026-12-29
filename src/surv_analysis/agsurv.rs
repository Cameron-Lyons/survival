mod log_kp;

use crate::core::risk_sweep::sort_rows_by_u64_key;
use crate::core::strata_order::validate_intervals;
use crate::core::time_order::total_order_key;
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::matrix::matrix_rows;
use crate::internal::numpy_utils::{FloatMatrix, FloatVec};
use crate::internal::step::{sort_unique, step_at};
use crate::internal::validation::{
    ValidationError, validate_binary_f64, validate_binary_i32, validate_finite, validate_length,
    validate_non_negative, validate_positive, validate_sorted,
};
use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, ArrayView2};
use pyo3::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoxSurvType {
    KalbfleischPrentice,
    Breslow,
    Efron,
}

impl CoxSurvType {
    pub fn from_code(code: i32) -> Option<Self> {
        match code {
            1 => Some(Self::KalbfleischPrentice),
            2 => Some(Self::Breslow),
            3 => Some(Self::Efron),
            _ => None,
        }
    }

    pub fn from_stype_ctype(stype: u8, ctype: u8) -> SurvivalResult<Self> {
        match (stype, ctype) {
            (1, 1 | 2) => Ok(Self::KalbfleischPrentice),
            (2, 1) => Ok(Self::Breslow),
            (2, 2) => Ok(Self::Efron),
            _ => Err(SurvivalError::invalid_input(
                "stype must be 1 or 2 and ctype must be 1 or 2",
            )),
        }
    }
}

#[derive(Clone, Copy)]
pub struct AgsurvData<'a> {
    pub start: Option<&'a [f64]>,
    pub stop: &'a [f64],
    pub status: &'a [i32],
    pub x: ArrayView2<'a, f64>,
    pub means: Option<&'a [f64]>,
    pub weights: &'a [f64],
    pub risk: &'a [f64],
}

impl AgsurvData<'_> {
    fn validate(&self) -> SurvivalResult<()> {
        let n = self.stop.len();
        if n == 0 {
            return Err(SurvivalError::invalid_input("agsurv: no observations"));
        }
        let check = |name: &str, len: usize, expected: usize| {
            if len != expected {
                Err(SurvivalError::invalid_input(format!(
                    "agsurv: {name} has {len} entries, expected {expected}"
                )))
            } else {
                Ok(())
            }
        };
        if let Some(start) = self.start {
            check("start", start.len(), n)?;
        }
        check("status", self.status.len(), n)?;
        check("x", self.x.nrows(), n)?;
        if let Some(means) = self.means {
            check("means", means.len(), self.x.ncols())?;
        }
        check("weights", self.weights.len(), n)?;
        check("risk", self.risk.len(), n)?;
        Ok(())
    }

    fn validate_values(&self) -> SurvivalResult<()> {
        validate_finite(self.stop, "stop")?;
        validate_binary_i32(self.status, "status")?;
        if let Some(start) = self.start {
            validate_finite(start, "start")?;
            validate_intervals(start, self.stop)?;
        }
        if self.x.iter().any(|value| !value.is_finite()) {
            return Err(SurvivalError::invalid_input("x must be finite"));
        }
        if let Some(means) = self.means {
            validate_finite(means, "means")?;
        }
        validate_finite(self.weights, "weights")?;
        validate_non_negative(self.weights, "weights")?;
        validate_finite(self.risk, "risk")?;
        validate_positive(self.risk, "risk")?;
        Ok(())
    }
}

#[doc = " The pieces of one stratum's curve (R's `agsurv()` list)."]
#[pyclass(module = "survival._survival", skip_from_py_object)]
#[derive(Debug, Clone, PartialEq)]
pub struct AgsurvCurve {
    #[doc = " Number of observations in the stratum."]
    #[pyo3(get)]
    pub n: usize,
    #[doc = " Sorted unique stop times (events and censorings)."]
    #[pyo3(get)]
    pub time: Vec<f64>,
    #[doc = " Weighted number of events at each time."]
    #[pyo3(get)]
    pub n_event: Vec<f64>,
    #[doc = " Weighted number at risk at each time."]
    #[pyo3(get)]
    pub n_risk: Vec<f64>,
    #[doc = " Weighted number censored at each time."]
    #[pyo3(get)]
    pub n_censor: Vec<f64>,
    #[doc = " Hazard increment at each time."]
    #[pyo3(get)]
    pub hazard: Vec<f64>,
    #[doc = " Cumulative hazard."]
    #[pyo3(get)]
    pub cumhaz: Vec<f64>,
    #[doc = " Increment of the variance of the cumulative hazard at each time,"]
    #[doc = " the part that would remain if the coefficients were known."]
    #[pyo3(get)]
    pub varhaz: Vec<f64>,
    #[doc = " Unweighted number of deaths at each time."]
    #[pyo3(get)]
    pub ndeath: Vec<usize>,
    pub xbar: Array2<f64>,
    #[doc = " Kalbfleisch-Prentice survival increments (`survtype == 1` only)."]
    #[pyo3(get)]
    pub surv: Option<Vec<f64>>,
}

impl AgsurvCurve {
    fn validate(&self) -> SurvivalResult<()> {
        let ntime = self.time.len();
        for (name, length) in [
            ("n_event", self.n_event.len()),
            ("n_risk", self.n_risk.len()),
            ("n_censor", self.n_censor.len()),
            ("hazard", self.hazard.len()),
            ("cumhaz", self.cumhaz.len()),
            ("varhaz", self.varhaz.len()),
            ("ndeath", self.ndeath.len()),
            ("xbar", self.xbar.nrows()),
        ] {
            validate_length(ntime, length, name)?;
        }
        if let Some(surv) = &self.surv {
            validate_length(ntime, surv.len(), "surv")?;
        }
        validate_finite(&self.time, "time")?;
        validate_sorted(&self.time, "time")?;
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl AgsurvCurve {
    #[doc = " `xbar`, one list per time."]
    #[getter(xbar)]
    fn xbar_rows(&self) -> Vec<Vec<f64>> {
        matrix_rows(&self.xbar)
    }
}

fn reverse_cumsum(values: &mut [f64]) {
    let mut total = 0.0;
    for value in values.iter_mut().rev() {
        total += *value;
        *value = total;
    }
}

fn reverse_cumsum_columns(values: &mut Array2<f64>) {
    if values.ncols() <= 1 {
        reverse_cumsum(values.as_slice_mut().expect("contiguous risk sums"));
        return;
    }
    let mut totals = vec![0.0; values.ncols()];
    for mut row in values.rows_mut().into_iter().rev() {
        for (value, total) in row.iter_mut().zip(&mut totals) {
            *total += *value;
            *value = *total;
        }
    }
}

fn group_index(keys: &[f64], value: f64) -> usize {
    keys.partition_point(|&key| key < value)
}

fn agsurv4(ndeath: &[usize], risk: &[f64], weights: &[f64], denom: &[f64]) -> Vec<f64> {
    let mut km = vec![1.0; ndeath.len()];
    let mut j = 0;
    for (i, &deaths) in ndeath.iter().enumerate() {
        if deaths == 1 {
            km[i] = (1.0 - weights[j] * risk[j] / denom[i])
                .clamp(0.0, 1.0)
                .powf(1.0 / risk[j]);
        } else if deaths > 1 {
            let mut guess: f64 = 0.5;
            let mut inc = 0.25;
            for _ in 0..35 {
                let sum: f64 = (j..j + deaths)
                    .map(|k| weights[k] * risk[k] / (1.0 - guess.powf(risk[k])))
                    .sum();
                if sum < denom[i] {
                    guess += inc;
                } else {
                    guess -= inc;
                }
                inc /= 2.0;
            }
            km[i] = guess;
        }
        j += deaths;
    }
    km
}

fn efron_sums(
    deaths: usize,
    risk: f64,
    death_risk: f64,
    risk_x: &[f64],
    death_x: &[f64],
    xbar: &mut [f64],
) -> (f64, f64) {
    if deaths == 0 {
        xbar.fill(0.0);
        return (0.0, 0.0);
    }
    if deaths == 1 {
        let inv = 1.0 / risk;
        let inv2 = inv * inv;
        for (out, &x) in xbar.iter_mut().zip(risk_x) {
            *out = x * inv2;
        }
        return (inv, inv2);
    }
    let mut sum1 = 0.0;
    let mut sum2 = 0.0;
    let mut sum_rem2 = 0.0;
    let d = deaths as f64;
    let inv_d = 1.0 / d;
    for j in 0..deaths {
        let frac = j as f64 * inv_d;
        let inv = 1.0 / (risk - death_risk * frac);
        let inv2_d = inv * inv * inv_d;
        sum1 += inv * inv_d;
        sum2 += inv2_d;
        sum_rem2 += (1.0 - frac) * inv2_d;
    }
    for ((out, &x), &dx) in xbar.iter_mut().zip(risk_x).zip(death_x) {
        *out = (x - dx) * sum2 + dx * sum_rem2;
    }
    (sum1, sum2)
}

pub fn agsurv(
    data: &AgsurvData<'_>,
    survtype: CoxSurvType,
    vartype: CoxSurvType,
) -> SurvivalResult<AgsurvCurve> {
    data.validate()?;
    data.validate_values()?;
    let rows: Vec<usize> = (0..data.stop.len()).collect();
    Ok(agsurv_of_rows(data, &rows, survtype, vartype, None, None))
}

pub fn agsurv_rows(
    data: &AgsurvData<'_>,
    rows: &[usize],
    survtype: CoxSurvType,
    vartype: CoxSurvType,
) -> SurvivalResult<AgsurvCurve> {
    data.validate()?;
    if let Some(&row) = rows.iter().find(|&&row| row >= data.stop.len()) {
        return Err(SurvivalError::invalid_input(format!(
            "agsurv: row {row} is out of range"
        )));
    }
    Ok(agsurv_of_rows(data, rows, survtype, vartype, None, None))
}

/// Fitted curves retry with the log sweep if removing future entrants loses
/// precision in an event risk set. Raw public agsurv keeps its original sums.
pub(crate) fn agsurv_rows_checked(
    data: &AgsurvData<'_>,
    rows: &[usize],
    survtype: CoxSurvType,
    vartype: CoxSurvType,
) -> SurvivalResult<Option<AgsurvCurve>> {
    data.validate()?;
    if let Some(&row) = rows.iter().find(|&&row| row >= data.stop.len()) {
        return Err(SurvivalError::invalid_input(format!(
            "agsurv: row {row} is out of range"
        )));
    }
    let mut stable = true;
    let curve = agsurv_of_rows(data, rows, survtype, vartype, None, Some(&mut stable));
    Ok(stable.then_some(curve))
}

/// Fitted-only K-P path: keep ordinary hazard/variance arithmetic, replacing
/// the rounded survival root with retained log increments. None asks the caller
/// to use the active log-risk sweep when counting-set subtraction is unsafe.
pub(crate) fn agsurv_rows_log_kp(
    data: &AgsurvData<'_>,
    rows: &[usize],
    log_risk: &[f64],
) -> SurvivalResult<Option<(AgsurvCurve, Vec<f64>)>> {
    data.validate()?;
    if let Some(&row) = rows.iter().find(|&&row| row >= data.stop.len()) {
        return Err(SurvivalError::invalid_input(format!(
            "agsurv: row {row} is out of range"
        )));
    }
    let mut logs = None;
    let mut stable = true;
    let curve = agsurv_of_rows(
        data,
        rows,
        CoxSurvType::KalbfleischPrentice,
        CoxSurvType::KalbfleischPrentice,
        Some((log_risk, &mut logs)),
        Some(&mut stable),
    );
    Ok(logs.filter(|_| stable).map(|logs| (curve, logs)))
}

#[inline]
fn accumulate_centered_x(
    dst: &mut [f64],
    weighted_risk: f64,
    x_flat: Option<&[f64]>,
    x: ArrayView2<'_, f64>,
    means: Option<&[f64]>,
    row: usize,
    ncols: usize,
) {
    if ncols == 0 {
        return;
    }
    match (x_flat, means) {
        (Some(flat), Some(m)) => {
            let xr = &flat[row * ncols..row * ncols + ncols];
            for k in 0..ncols {
                dst[k] += weighted_risk * (xr[k] - m[k]);
            }
        }
        (Some(flat), None) => {
            let xr = &flat[row * ncols..row * ncols + ncols];
            for k in 0..ncols {
                dst[k] += weighted_risk * xr[k];
            }
        }
        (None, Some(m)) => {
            for k in 0..ncols {
                dst[k] += weighted_risk * (x[(row, k)] - m[k]);
            }
        }
        (None, None) => {
            for k in 0..ncols {
                dst[k] += weighted_risk * x[(row, k)];
            }
        }
    }
}

fn agsurv_of_rows(
    data: &AgsurvData<'_>,
    rows: &[usize],
    survtype: CoxSurvType,
    vartype: CoxSurvType,
    log_kp: Option<(&[f64], &mut Option<Vec<f64>>)>,
    mut stable: Option<&mut bool>,
) -> AgsurvCurve {
    let n = rows.len();
    let nvar = data.x.ncols();
    let death_columns = if vartype == CoxSurvType::Efron {
        nvar
    } else {
        0
    };
    if n == 0 {
        return AgsurvCurve {
            n: 0,
            time: Vec::new(),
            n_event: Vec::new(),
            n_risk: Vec::new(),
            n_censor: Vec::new(),
            hazard: Vec::new(),
            cumhaz: Vec::new(),
            varhaz: Vec::new(),
            ndeath: Vec::new(),
            xbar: Array2::zeros((0, nvar)),
            surv: (survtype == CoxSurvType::KalbfleischPrentice).then(Vec::new),
        };
    }

    let x_flat = data.x.as_slice();
    let stop_sorted = rows
        .windows(2)
        .all(|pair| data.stop[pair[0]].total_cmp(&data.stop[pair[1]]).is_le());

    let time = if stop_sorted {
        let mut time = Vec::with_capacity(n);
        for &i in rows {
            let t = data.stop[i];
            if time.last() != Some(&t) {
                time.push(t);
            }
        }
        time
    } else {
        sort_unique(rows.iter().map(|&i| data.stop[i]))
    };
    let ntime = time.len();
    let mut n_event = vec![0.0; ntime];
    let mut n_censor = vec![0.0; ntime];
    let mut nrisk = vec![0.0; ntime];
    let mut irisk = vec![0.0; ntime];
    let mut ndeath = vec![0usize; ntime];
    let mut erisk = vec![0.0; ntime];
    let mut xsum = Array2::zeros((ntime, nvar));
    let mut xsum2 = Array2::zeros((ntime, death_columns));
    let xsum_slice = xsum.as_slice_mut().expect("contiguous xsum");
    let xsum2_slice = xsum2.as_slice_mut().expect("contiguous xsum2");
    let mut g = 0usize;
    for &i in rows {
        let t = data.stop[i];
        if stop_sorted {
            if time[g] != t {
                g += 1;
            }
        } else {
            g = group_index(&time, t);
        }
        let w = data.weights[i];
        let weighted_risk = w * data.risk[i];
        if data.status[i] == 1 {
            n_event[g] += w;
            ndeath[g] += 1;
            erisk[g] += weighted_risk;
            accumulate_centered_x(
                &mut xsum2_slice[g * death_columns..(g + 1) * death_columns],
                weighted_risk,
                x_flat,
                data.x,
                data.means,
                i,
                death_columns,
            );
        } else {
            n_censor[g] += w;
        }
        nrisk[g] += weighted_risk;
        irisk[g] += w;
        accumulate_centered_x(
            &mut xsum_slice[g * nvar..(g + 1) * nvar],
            weighted_risk,
            x_flat,
            data.x,
            data.means,
            i,
            nvar,
        );
    }

    reverse_cumsum(&mut nrisk);
    reverse_cumsum(&mut irisk);
    reverse_cumsum_columns(&mut xsum);

    if let Some(start) = data.start {
        let first_stop = time[0];
        let has_delayed_entry = rows.iter().any(|&i| start[i] >= first_stop);
        if has_delayed_entry {
            let mut start_keys: Vec<(u64, u32)> = rows
                .iter()
                .enumerate()
                .map(|(pos, &i)| (total_order_key(start[i]), pos as u32))
                .collect();
            sort_rows_by_u64_key(&mut start_keys);
            let mut etime = Vec::with_capacity(n);
            let mut esum = Vec::with_capacity(n);
            let mut ewt = Vec::with_capacity(n);
            let mut xout_flat = Vec::with_capacity(n * nvar);
            let mut eg = 0usize;
            for (k_pos, &(_, pos)) in start_keys.iter().enumerate() {
                let i = rows[pos as usize];
                let s = start[i];
                if k_pos == 0 || s != etime[eg] {
                    etime.push(s);
                    esum.push(0.0);
                    ewt.push(0.0);
                    xout_flat.resize(xout_flat.len() + nvar, 0.0);
                    eg = etime.len() - 1;
                }
                let w = data.weights[i];
                let weighted_risk = w * data.risk[i];
                esum[eg] += weighted_risk;
                ewt[eg] += w;
                accumulate_centered_x(
                    &mut xout_flat[eg * nvar..(eg + 1) * nvar],
                    weighted_risk,
                    x_flat,
                    data.x,
                    data.means,
                    i,
                    nvar,
                );
            }
            let netime = etime.len();
            let mut xout = Array2::from_shape_vec((netime, nvar), xout_flat).expect("xout");
            reverse_cumsum(&mut esum);
            reverse_cumsum(&mut ewt);
            reverse_cumsum_columns(&mut xout);
            let xsum_slice = xsum.as_slice_mut().expect("contiguous xsum");
            let xout_slice = xout.as_slice().expect("contiguous xout");
            let mut indx = 0usize;
            for (g, &t) in time.iter().enumerate() {
                while indx < netime && etime[indx] < t {
                    indx += 1;
                }
                if indx < netime {
                    let before = nrisk[g];
                    nrisk[g] -= esum[indx];
                    if let Some(stable) = stable.as_deref_mut()
                        && n_event[g] > 0.0
                        && nrisk[g] <= before * 1e-6
                    {
                        *stable = false;
                    }
                    irisk[g] -= ewt[indx];
                    let dst = &mut xsum_slice[g * nvar..(g + 1) * nvar];
                    let src = &xout_slice[indx * nvar..(indx + 1) * nvar];
                    for k in 0..nvar {
                        dst[k] -= src[k];
                    }
                }
            }
        }
    }

    let surv = (survtype == CoxSurvType::KalbfleischPrentice).then(|| {
        let mut deaths: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|&i| data.status[i] == 1)
            .collect();
        let deaths_sorted = deaths.windows(2).all(|pair| {
            data.stop[pair[0]]
                .total_cmp(&data.stop[pair[1]])
                .then(pair[0].cmp(&pair[1]))
                .is_le()
        });
        if !deaths_sorted {
            deaths.sort_by(|&a, &b| data.stop[a].total_cmp(&data.stop[b]).then(a.cmp(&b)));
        }
        if let Some((log_risk, output)) = log_kp {
            if stable.as_deref().is_some_and(|value| !*value) {
                return vec![1.0; ntime];
            }
            *output = log_kp::increments(
                data, rows, &deaths, &time, &ndeath, &nrisk, &erisk, log_risk,
            );
            return output.as_ref().map_or_else(
                || vec![1.0; ntime],
                |logs| logs.iter().map(|log| (-log.exp()).exp()).collect(),
            );
        }
        let risk: Vec<f64> = deaths.iter().map(|&i| data.risk[i]).collect();
        let weights: Vec<f64> = deaths.iter().map(|&i| data.weights[i]).collect();
        agsurv4(&ndeath, &risk, &weights, &nrisk)
    });

    let use_efron = survtype == CoxSurvType::Efron || vartype == CoxSurvType::Efron;
    let mut tied_xbar = vec![0.0; death_columns];
    let mut hazard = Vec::with_capacity(ntime);
    let mut varhaz = Vec::with_capacity(ntime);
    let mut xbar = xsum;
    let xsum2_slice = xsum2.as_slice().expect("contiguous xsum2");
    for (g, mut row) in xbar.rows_mut().into_iter().enumerate() {
        let row = row.as_slice_mut().expect("contiguous risk sums");
        if ndeath[g] == 0 {
            hazard.push(0.0);
            varhaz.push(0.0);
            row.fill(0.0);
            continue;
        }
        let (sum1, sum2) = if use_efron {
            let death_x = &xsum2_slice[g * death_columns..(g + 1) * death_columns];
            efron_sums(ndeath[g], nrisk[g], erisk[g], row, death_x, &mut tied_xbar)
        } else {
            (0.0, 0.0)
        };
        let h = if survtype == CoxSurvType::Efron {
            n_event[g] * sum1
        } else {
            n_event[g] / nrisk[g]
        };
        hazard.push(h);
        varhaz.push(match vartype {
            CoxSurvType::KalbfleischPrentice => {
                let denom = if n_event[g] >= nrisk[g] {
                    nrisk[g]
                } else {
                    nrisk[g] - n_event[g]
                };
                n_event[g] / (nrisk[g] * denom)
            }
            CoxSurvType::Efron => n_event[g] * sum2,
            CoxSurvType::Breslow => n_event[g] / (nrisk[g] * nrisk[g]),
        });
        if vartype == CoxSurvType::Efron {
            let ev = n_event[g];
            for (out, &tied) in row.iter_mut().zip(&tied_xbar) {
                *out = ev * tied;
            }
        } else {
            let factor = h / nrisk[g];
            for value in row {
                *value *= factor;
            }
        }
    }
    let mut cumhaz = hazard.clone();
    let mut running = 0.0;
    for value in cumhaz.iter_mut() {
        running += *value;
        *value = running;
    }

    AgsurvCurve {
        n,
        time,
        n_event,
        n_risk: irisk,
        n_censor,
        hazard,
        cumhaz,
        varhaz,
        ndeath,
        xbar,
        surv,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CoxSurvCurve {
    pub n: usize,
    pub time: Vec<f64>,
    pub n_risk: Vec<f64>,
    pub n_event: Vec<f64>,
    pub n_censor: Vec<f64>,
    pub surv: Array2<f64>,
    pub cumhaz: Array2<f64>,
    pub std_err: Option<Array2<f64>>,
}

fn kp_increments(curve: &AgsurvCurve, survtype: CoxSurvType) -> SurvivalResult<Option<&[f64]>> {
    match (survtype, &curve.surv) {
        (CoxSurvType::KalbfleischPrentice, Some(increments)) => Ok(Some(increments)),
        (CoxSurvType::KalbfleischPrentice, None) => Err(SurvivalError::invalid_input(
            "Kalbfleisch-Prentice curves need survival increments (build them with survtype KP)",
        )),
        _ => Ok(None),
    }
}

fn baseline_survival(curve: &AgsurvCurve, survtype: CoxSurvType) -> SurvivalResult<Vec<f64>> {
    Ok(match kp_increments(curve, survtype)? {
        Some(increments) => {
            let mut running = 1.0;
            increments
                .iter()
                .map(|&value| {
                    running *= value;
                    running
                })
                .collect()
        }
        None => curve.cumhaz.iter().map(|&h| (-h).exp()).collect(),
    })
}

struct CurveVariance<'a> {
    varmat: &'a Array2<f64>,
    dt: Vec<f64>,
    baseline: f64,
}

impl<'a> CurveVariance<'a> {
    fn new(varmat: &'a Array2<f64>, nvar: usize) -> SurvivalResult<Self> {
        if varmat.dim() != (nvar, nvar) {
            return Err(SurvivalError::invalid_input(format!(
                "varmat must have shape ({nvar}, {nvar})"
            )));
        }
        Ok(Self {
            varmat,
            dt: vec![0.0; nvar],
            baseline: 0.0,
        })
    }

    fn accumulate(&mut self, varhaz: f64, increments: impl Iterator<Item = f64>) -> f64 {
        self.baseline += varhaz;
        for (total, increment) in self.dt.iter_mut().zip(increments) {
            *total += increment;
        }
        let mut coefficient = 0.0;
        for (i, &left) in self.dt.iter().enumerate() {
            for (j, &right) in self.dt.iter().enumerate() {
                coefficient += left * self.varmat[(i, j)] * right;
            }
        }
        self.baseline + coefficient
    }
}

pub fn expand_curve(
    curve: &AgsurvCurve,
    survtype: CoxSurvType,
    x2: ArrayView2<'_, f64>,
    risk2: &[f64],
    varmat: Option<&Array2<f64>>,
) -> SurvivalResult<CoxSurvCurve> {
    curve.validate()?;
    if x2.iter().any(|value| !value.is_finite()) {
        return Err(SurvivalError::invalid_input("newdata must be finite"));
    }
    validate_finite(risk2, "risk2")?;
    validate_non_negative(risk2, "risk2")?;
    validate_variance_values(varmat)?;
    expand_curve_validated(curve, survtype, x2, risk2, varmat)
}

pub(crate) fn expand_curve_validated(
    curve: &AgsurvCurve,
    survtype: CoxSurvType,
    x2: ArrayView2<'_, f64>,
    risk2: &[f64],
    varmat: Option<&Array2<f64>>,
) -> SurvivalResult<CoxSurvCurve> {
    expand_curve_impl(curve, survtype, x2, risk2, varmat, None)
}

pub(crate) fn expand_curve_log_kp(
    curve: &AgsurvCurve,
    x2: ArrayView2<'_, f64>,
    risk2: &[f64],
    log_risk: &[f64],
    log_kp: &[f64],
    varmat: Option<&Array2<f64>>,
) -> SurvivalResult<CoxSurvCurve> {
    expand_curve_impl(
        curve,
        CoxSurvType::KalbfleischPrentice,
        x2,
        risk2,
        varmat,
        Some((log_kp, log_risk)),
    )
}

#[inline]
fn quad_form_flat(v_flat: &[f64], dt: &[f64]) -> f64 {
    let p = dt.len();
    let mut sum = 0.0;
    for i in 0..p {
        let di = dt[i];
        let vr = &v_flat[i * p..(i + 1) * p];
        for j in 0..p {
            sum += di * vr[j] * dt[j];
        }
    }
    sum
}

fn mul_right_sym(a: ArrayView2<'_, f64>, v_sym: &Array2<f64>) -> Array2<f64> {
    let (rows, nvar) = a.dim();
    let mut out = Array2::zeros((rows, nvar));
    if nvar >= 8 && rows >= 8 {
        general_mat_mul(1.0, &a, v_sym, 0.0, &mut out);
    } else {
        let a_std = a.as_standard_layout();
        let af = a_std.as_slice().expect("standard layout");
        let vs = v_sym.as_slice().expect("contiguous v_sym");
        let of = out.as_slice_mut().expect("contiguous out");
        for r in 0..rows {
            let ar = &af[r * nvar..(r + 1) * nvar];
            let or = &mut of[r * nvar..(r + 1) * nvar];
            for k in 0..nvar {
                let ak = ar[k];
                let vr = &vs[k * nvar..(k + 1) * nvar];
                for j in 0..nvar {
                    or[j] += ak * vr[j];
                }
            }
        }
    }
    out
}

fn row_dots(a: &[f64], b: &[f64], rows: usize, nvar: usize) -> Vec<f64> {
    (0..rows)
        .map(|r| {
            a[r * nvar..(r + 1) * nvar]
                .iter()
                .zip(&b[r * nvar..(r + 1) * nvar])
                .map(|(&u, &v)| u * v)
                .sum()
        })
        .collect()
}

fn compute_expanded_std_err(
    curve: &AgsurvCurve,
    x2: ArrayView2<'_, f64>,
    risk2: &[f64],
    varmat: &Array2<f64>,
) -> SurvivalResult<Array2<f64>> {
    let m = x2.nrows();
    let nvar = curve.xbar.ncols();
    let ntime = curve.time.len();
    if varmat.dim() != (nvar, nvar) {
        return Err(SurvivalError::invalid_input(format!(
            "varmat must have shape ({nvar}, {nvar})"
        )));
    }
    let mut std_err = Array2::zeros((ntime, m));
    if m == 0 || ntime == 0 {
        return Ok(std_err);
    }
    let out = std_err.as_slice_mut().expect("contiguous std_err");
    if nvar == 0 {
        let mut baseline = 0.0;
        for g in 0..ntime {
            baseline += curve.varhaz[g];
            let row = &mut out[g * m..(g + 1) * m];
            for (dst, &r) in row.iter_mut().zip(risk2) {
                *dst = (baseline * r * r).sqrt();
            }
        }
        return Ok(std_err);
    }

    let xbar_layout = curve.xbar.as_standard_layout();
    let xbar_flat = xbar_layout.as_slice().expect("standard layout");
    let v_layout = varmat.as_standard_layout();
    let v_flat = v_layout.as_slice().expect("standard layout");

    if m == 1 && nvar < 12 {
        let r2 = risk2[0] * risk2[0];
        let x2_row: Vec<f64> = (0..nvar).map(|k| x2[(0, k)]).collect();
        let mut dt = vec![0.0; nvar];
        let mut baseline = 0.0;
        let mut prev_se = 0.0;
        for g in 0..ntime {
            let h = curve.hazard[g];
            let vh = curve.varhaz[g];
            let xb = &xbar_flat[g * nvar..(g + 1) * nvar];
            if h == 0.0 && vh == 0.0 && xb.iter().all(|&v| v == 0.0) {
                out[g] = prev_se;
                continue;
            }
            baseline += vh;
            for k in 0..nvar {
                dt[k] += h * x2_row[k] - xb[k];
            }
            prev_se = ((baseline + quad_form_flat(v_flat, &dt)) * r2).sqrt();
            out[g] = prev_se;
        }
        return Ok(std_err);
    }

    // Factor dt(g, i)^T V dt(g, i) where dt(g, i) = H_g * x2_i - B_g across
    // active (non-censoring) times: O((m + n_active) * p^2 + m * n_active * p).
    let v_sym = Array2::from_shape_fn((nvar, nvar), |(i, j)| {
        0.5 * (v_flat[i * nvar + j] + v_flat[j * nvar + i])
    });

    let mut active_cum_h = Vec::with_capacity(ntime);
    let mut active_cum_vh = Vec::with_capacity(ntime);
    let mut b_flat = Vec::new();
    let mut running_h = 0.0;
    let mut running_vh = 0.0;
    let mut running_b = vec![0.0; nvar];
    let mut time_to_active = vec![usize::MAX; ntime];
    for g in 0..ntime {
        let h = curve.hazard[g];
        let vh = curve.varhaz[g];
        let xb = &xbar_flat[g * nvar..(g + 1) * nvar];
        if h == 0.0 && vh == 0.0 && xb.iter().all(|&v| v == 0.0) {
            continue;
        }
        running_h += h;
        running_vh += vh;
        for k in 0..nvar {
            running_b[k] += xb[k];
        }
        time_to_active[g] = active_cum_h.len();
        active_cum_h.push(running_h);
        active_cum_vh.push(running_vh);
        b_flat.extend_from_slice(&running_b);
    }
    let n_active = active_cum_h.len();
    if n_active == 0 {
        return Ok(std_err);
    }

    let b_mat = Array2::from_shape_vec((n_active, nvar), b_flat).expect("cum_xbar");
    let x2_owned = x2.as_standard_layout();
    let x2_flat = x2_owned.as_slice().expect("standard layout");
    let vb = mul_right_sym(b_mat.view(), &v_sym);
    let vx2 = mul_right_sym(x2_owned.view(), &v_sym);
    let bf = b_mat.as_slice().expect("contiguous B");
    let vbf = vb.as_slice().expect("contiguous VB");
    let vx2f = vx2.as_slice().expect("contiguous VX2");
    let q_bar = row_dots(bf, vbf, n_active, nvar);
    let q_x = row_dots(x2_flat, vx2f, m, nvar);

    let mut cross = Array2::zeros((n_active, m));
    if nvar >= 8 && m >= 4 && n_active >= 16 {
        general_mat_mul(1.0, &vb, &x2_owned.t(), 0.0, &mut cross);
    } else {
        let cf = cross.as_slice_mut().expect("contiguous cross");
        for a in 0..n_active {
            let vbr = &vbf[a * nvar..(a + 1) * nvar];
            let cr = &mut cf[a * m..(a + 1) * m];
            for i in 0..m {
                let xr = &x2_flat[i * nvar..(i + 1) * nvar];
                cr[i] = vbr.iter().zip(xr).map(|(&u, &v)| u * v).sum();
            }
        }
    }
    let cf = cross.as_slice().expect("contiguous cross");
    let mut dt = vec![0.0; nvar];

    for g in 0..ntime {
        let a = time_to_active[g];
        if a == usize::MAX {
            if g > 0 {
                let (prev_part, cur_part) = out.split_at_mut(g * m);
                cur_part[..m].copy_from_slice(&prev_part[(g - 1) * m..g * m]);
            }
            continue;
        }
        let h = active_cum_h[a];
        let h2 = h * h;
        let vh = active_cum_vh[a];
        let qb = q_bar[a];
        let cr = &cf[a * m..(a + 1) * m];
        let dst = &mut out[g * m..(g + 1) * m];
        for i in 0..m {
            let term_x = h2 * q_x[i];
            let mut quad = term_x - 2.0 * h * cr[i] + qb;
            let scale = term_x.abs() + qb.abs();
            if !quad.is_finite() || quad < 1e-6 * scale {
                let br = &bf[a * nvar..(a + 1) * nvar];
                let xr = &x2_flat[i * nvar..(i + 1) * nvar];
                for k in 0..nvar {
                    dt[k] = h * xr[k] - br[k];
                }
                quad = quad_form_flat(v_flat, &dt);
            }
            let r = risk2[i];
            dst[i] = ((vh + quad) * r * r).sqrt();
        }
    }
    Ok(std_err)
}

#[inline]
fn kp_surv_power(bs: f64, lbg: Option<f64>, r: f64) -> f64 {
    if r == 0.0 || bs == 1.0 {
        1.0
    } else if r == 1.0 {
        bs
    } else if r.is_nan() {
        r
    } else if bs <= 0.0 && r > 0.0 {
        0.0
    } else if let Some(lbg) = lbg {
        (lbg * r).exp()
    } else {
        bs.powf(r)
    }
}

fn expand_curve_impl(
    curve: &AgsurvCurve,
    survtype: CoxSurvType,
    x2: ArrayView2<'_, f64>,
    risk2: &[f64],
    varmat: Option<&Array2<f64>>,
    log_kp: Option<(&[f64], &[f64])>,
) -> SurvivalResult<CoxSurvCurve> {
    let m = x2.nrows();
    let nvar = curve.xbar.ncols();
    if x2.ncols() != nvar {
        return Err(SurvivalError::invalid_input(format!(
            "newdata has {} columns but the curve has {nvar}",
            x2.ncols()
        )));
    }
    if risk2.len() != m {
        return Err(SurvivalError::invalid_input(
            "risk2 must have one value per newdata row",
        ));
    }
    let ntime = curve.time.len();
    let mut surv = Array2::zeros((ntime, m));
    let mut cumhaz = Array2::zeros((ntime, m));
    let surv_flat = surv.as_slice_mut().expect("contiguous surv");
    let cumhaz_flat = cumhaz.as_slice_mut().expect("contiguous cumhaz");

    if let Some((increments, log_risk)) = log_kp {
        let mut base_surv = Vec::with_capacity(ntime);
        let mut total = f64::NEG_INFINITY;
        for &log in increments {
            total = if total == f64::NEG_INFINITY {
                log
            } else if log == f64::NEG_INFINITY {
                total
            } else if total == f64::INFINITY || log == f64::INFINITY {
                f64::INFINITY
            } else {
                total.max(log) + (-(total - log).abs()).exp().ln_1p()
            };
            base_surv.push(total);
        }
        for g in 0..ntime {
            let bs = base_surv[g];
            let ch = curve.cumhaz[g];
            let s_row = &mut surv_flat[g * m..(g + 1) * m];
            let c_row = &mut cumhaz_flat[g * m..(g + 1) * m];
            for i in 0..m {
                s_row[i] = if log_risk[i].is_nan() {
                    log_risk[i]
                } else if bs == f64::INFINITY {
                    0.0
                } else if bs == f64::NEG_INFINITY {
                    1.0
                } else {
                    (-(bs + log_risk[i]).exp()).exp()
                };
                c_row[i] = ch * risk2[i];
            }
        }
    } else if kp_increments(curve, survtype)?.is_some() {
        let base_surv = baseline_survival(curve, survtype)?;
        let log_base: Option<Vec<f64>> = (m > 1).then(|| {
            base_surv
                .iter()
                .map(|&s| if s > 0.0 { s.ln() } else { f64::NEG_INFINITY })
                .collect()
        });
        for g in 0..ntime {
            let bs = base_surv[g];
            let ch = curve.cumhaz[g];
            let lbg = log_base.as_deref().map(|lb| lb[g]);
            let s_row = &mut surv_flat[g * m..(g + 1) * m];
            let c_row = &mut cumhaz_flat[g * m..(g + 1) * m];
            for i in 0..m {
                let r = risk2[i];
                s_row[i] = kp_surv_power(bs, lbg, r);
                c_row[i] = ch * r;
            }
        }
    } else {
        for g in 0..ntime {
            let ch = curve.cumhaz[g];
            let base = (-ch).exp();
            let s_row = &mut surv_flat[g * m..(g + 1) * m];
            let c_row = &mut cumhaz_flat[g * m..(g + 1) * m];
            for i in 0..m {
                let r = risk2[i];
                c_row[i] = ch * r;
                s_row[i] = if r == 1.0 {
                    base
                } else if r == 0.0 {
                    1.0
                } else if base == 0.0 && ch.is_finite() {
                    (-ch * r).exp()
                } else {
                    base.powf(r)
                };
            }
        }
    }

    let std_err = varmat
        .map(|v| compute_expanded_std_err(curve, x2, risk2, v))
        .transpose()?;
    Ok(CoxSurvCurve {
        n: curve.n,
        time: curve.time.clone(),
        n_risk: curve.n_risk.clone(),
        n_event: curve.n_event.clone(),
        n_censor: curve.n_censor.clone(),
        surv,
        cumhaz,
        std_err,
    })
}

#[derive(Debug, Clone)]
pub struct IndividualInterval<'a> {
    pub start: f64,
    pub stop: f64,
    pub stratum: usize,
    pub x2: &'a [f64],
    pub risk2: f64,
}

pub fn individual_curve(
    curves: &[AgsurvCurve],
    survtype: CoxSurvType,
    intervals: &[IndividualInterval<'_>],
    varmat: Option<&Array2<f64>>,
) -> SurvivalResult<CoxSurvCurve> {
    validate_variance_values(varmat)?;
    let mut checked = vec![false; curves.len()];
    for interval in intervals {
        let curve = curves.get(interval.stratum).ok_or_else(|| {
            SurvivalError::invalid_input(format!(
                "interval stratum {} is not a fitted stratum",
                interval.stratum
            ))
        })?;
        if !checked[interval.stratum] {
            curve.validate()?;
            checked[interval.stratum] = true;
        }
        if !interval.start.is_finite()
            || !interval.stop.is_finite()
            || interval.start > interval.stop
        {
            return Err(SurvivalError::invalid_input(
                "interval requires finite start <= stop",
            ));
        }
        validate_finite(interval.x2, "interval covariates")?;
        validate_finite(&[interval.risk2], "risk2")?;
        validate_non_negative(&[interval.risk2], "risk2")?;
    }
    individual_curve_validated(curves, survtype, intervals, varmat)
}

pub(crate) fn individual_curve_validated(
    curves: &[AgsurvCurve],
    survtype: CoxSurvType,
    intervals: &[IndividualInterval<'_>],
    varmat: Option<&Array2<f64>>,
) -> SurvivalResult<CoxSurvCurve> {
    let Some(first) = intervals.first() else {
        return Err(SurvivalError::invalid_input(
            "individual curve needs at least one interval",
        ));
    };
    let nvar = curves.first().map_or(0, |curve| curve.xbar.ncols());
    let mut time = Vec::new();
    let mut n_risk = Vec::new();
    let mut n_event = Vec::new();
    let mut n_censor = Vec::new();
    let mut cumhaz = Vec::new();
    let mut surv = Vec::new();
    let mut std_err = varmat.map(|_| Vec::new());
    let mut variance = varmat.map(|v| CurveVariance::new(v, nvar)).transpose()?;
    let mut running_hazard = 0.0;
    let mut running_surv = 1.0;
    let mut toffset = 0.0;
    for (position, interval) in intervals.iter().enumerate() {
        if position > 0 {
            toffset += intervals[position - 1].stop - interval.start;
        }
        let curve = curves.get(interval.stratum).ok_or_else(|| {
            SurvivalError::invalid_input(format!(
                "interval stratum {} is not a fitted stratum",
                interval.stratum
            ))
        })?;
        if curve.xbar.ncols() != nvar {
            return Err(SurvivalError::invalid_input(
                "all strata must have the same number of covariates",
            ));
        }
        if interval.x2.len() != nvar {
            return Err(SurvivalError::invalid_input(format!(
                "interval covariates have {} values but the model has {nvar}",
                interval.x2.len()
            )));
        }
        let increments = kp_increments(curve, survtype)?;
        let first = curve.time.partition_point(|&t| t <= interval.start);
        let end = curve.time.partition_point(|&t| t <= interval.stop);
        for g in first..end {
            time.push(toffset + curve.time[g]);
            n_event.push(curve.n_event[g]);
            n_risk.push(curve.n_risk[g]);
            n_censor.push(curve.n_censor[g]);
            running_hazard += curve.hazard[g] * interval.risk2;
            cumhaz.push(running_hazard);
            surv.push(if let Some(increments) = increments {
                running_surv *= increments[g].powf(interval.risk2);
                running_surv
            } else {
                (-running_hazard).exp()
            });
            if let (Some(variance), Some(std_err)) = (variance.as_mut(), std_err.as_mut()) {
                let increments = (0..nvar).map(|k| {
                    (curve.hazard[g] * interval.x2[k] - curve.xbar[(g, k)]) * interval.risk2
                });
                let var = variance.accumulate(
                    curve.varhaz[g] * interval.risk2 * interval.risk2,
                    increments,
                );
                std_err.push(var.sqrt());
            }
        }
    }
    let ntime = time.len();
    let column = |values| Array2::from_shape_vec((ntime, 1), values).expect("one value per time");
    Ok(CoxSurvCurve {
        n: curves[first.stratum].n,
        time,
        n_risk,
        n_event,
        n_censor,
        surv: column(surv),
        cumhaz: column(cumhaz),
        std_err: std_err.map(column),
    })
}

fn validate_variance_values(varmat: Option<&Array2<f64>>) -> SurvivalResult<()> {
    if varmat.is_some_and(|matrix| matrix.iter().any(|value| !value.is_finite())) {
        return Err(SurvivalError::invalid_input("varmat must be finite"));
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct IntegratedCurve {
    pub cum_varhaz: Vec<f64>,
    pub cum_xbar: Array2<f64>,
}

pub fn integrate_curve(curve: &AgsurvCurve) -> IntegratedCurve {
    let mut cum_varhaz = curve.varhaz.clone();
    let mut running = 0.0;
    for value in cum_varhaz.iter_mut() {
        running += *value;
        *value = running;
    }
    let mut cum_xbar = curve.xbar.clone();
    for k in 0..cum_xbar.ncols() {
        let mut running = 0.0;
        for g in 0..cum_xbar.nrows() {
            running += cum_xbar[(g, k)];
            cum_xbar[(g, k)] = running;
        }
    }
    IntegratedCurve {
        cum_varhaz,
        cum_xbar,
    }
}

pub(super) fn prepare_baseline(
    y: ArrayView2<'_, f64>,
    x: ArrayView2<'_, f64>,
    weights: &[f64],
    risk: &[f64],
) -> SurvivalResult<PreparedBaseline> {
    let (n, ycols) = y.dim();
    if n == 0 {
        return Err(ValidationError::Empty {
            name: "y".to_string(),
        }
        .into());
    }
    if ycols != 2 && ycols != 3 {
        return Err(SurvivalError::invalid_input("y must have 2 or 3 columns"));
    }
    if let Some(((i, _), value)) = y.indexed_iter().find(|(_, value)| !value.is_finite()) {
        return Err(SurvivalError::invalid_input(format!(
            "y row {i} contains non-finite value {value}"
        )));
    }
    let start: Option<Vec<f64>> = (ycols == 3).then(|| y.column(0).to_vec());
    let stop: Vec<f64> = y.column(ycols - 2).to_vec();
    let status: Vec<f64> = y.column(ycols - 1).to_vec();
    validate_binary_f64(&status, "y status")?;
    if let Some(i) = start
        .as_deref()
        .and_then(|start| (0..n).find(|&i| start[i] >= stop[i]))
    {
        return Err(SurvivalError::invalid_input(format!(
            "y start must be less than stop at row {i}"
        )));
    }
    validate_length(n, x.nrows(), "x")?;
    if let Some(((i, _), value)) = x.indexed_iter().find(|(_, value)| !value.is_finite()) {
        return Err(SurvivalError::invalid_input(format!(
            "x row {i} contains non-finite value {value}"
        )));
    }
    validate_length(n, weights.len(), "weights")?;
    validate_finite(weights, "weights")?;
    validate_non_negative(weights, "weights")?;
    validate_length(n, risk.len(), "risk")?;
    validate_finite(risk, "risk")?;
    validate_positive(risk, "risk")?;
    Ok(PreparedBaseline {
        start,
        stop,
        status: status.iter().map(|&value| value as i32).collect(),
    })
}

pub(super) struct PreparedBaseline {
    pub start: Option<Vec<f64>>,
    pub stop: Vec<f64>,
    pub status: Vec<i32>,
}

impl PreparedBaseline {
    pub fn data<'a>(
        &'a self,
        x: ArrayView2<'a, f64>,
        weights: &'a [f64],
        risk: &'a [f64],
    ) -> AgsurvData<'a> {
        AgsurvData {
            start: self.start.as_deref(),
            stop: &self.stop,
            status: &self.status,
            x,
            means: None,
            weights,
            risk,
        }
    }
}

pub(super) fn check_baseline(curve: &AgsurvCurve) -> SurvivalResult<()> {
    if let Some(g) = curve.hazard.iter().position(|h| h.is_nan()) {
        return Err(SurvivalError::invalid_input(format!(
            "risk-set denominator must be positive at time {}",
            curve.time[g]
        )));
    }
    Ok(())
}

fn baseline_curve(
    y: ArrayView2<'_, f64>,
    x: ArrayView2<'_, f64>,
    weights: &[f64],
    risk: &[f64],
    survtype: i32,
    vartype: i32,
) -> SurvivalResult<AgsurvCurve> {
    let prepared = prepare_baseline(y, x, weights, risk)?;
    let code = |name: &str, code: i32| {
        CoxSurvType::from_code(code)
            .ok_or_else(|| SurvivalError::invalid_input(format!("{name} must be 1, 2, or 3")))
    };
    let survtype = code("survtype", survtype)?;
    let vartype = code("vartype", vartype)?;

    let curve = agsurv(&prepared.data(x, weights, risk), survtype, vartype)?;
    check_baseline(&curve)?;
    Ok(curve)
}

#[doc = " `agsurv(y, x, wt, risk, survtype, vartype)` for one stratum, as"]
#[doc = " `coxsurv.fit` calls it: the unique times with their weighted counts, the"]
#[doc = " hazard, cumulative hazard and hazard variance increments, the number of"]
#[doc = " deaths, the `xbar` rows and (survtype 1) the Kalbfleisch-Prentice"]
#[doc = " increments."]
#[pyfunction]
pub fn cox_survfit_baseline(
    py: Python<'_>,
    y: FloatMatrix,
    x: FloatMatrix,
    weights: FloatVec,
    risk: FloatVec,
    survtype: i32,
    vartype: i32,
) -> PyResult<AgsurvCurve> {
    Ok(py.detach(|| baseline_curve(y.view(), x.view(), &weights, &risk, survtype, vartype))?)
}

#[doc = " `step_at` at each of `requested_times`, the way `summary.survfit(fit,"]
#[doc = " times, extend = TRUE)` reads a curve (`initial` is the value before the"]
#[doc = " first time)."]
#[pyfunction]
pub fn step_values_at(
    times: Vec<f64>,
    values: Vec<f64>,
    requested_times: Vec<f64>,
    initial: f64,
) -> PyResult<Vec<f64>> {
    validate_length(times.len(), values.len(), "values")?;
    validate_finite(&times, "times")?;
    validate_sorted(&times, "times")?;
    validate_finite(&values, "values")?;
    validate_finite(&requested_times, "requested_times")?;
    validate_finite(&[initial], "initial")?;
    Ok(requested_times
        .iter()
        .map(|&t| step_at(&times, &values, t, initial))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn right_censored_breslow_matches_hand_computation() {
        let stop = [1.0, 2.0, 3.0, 3.0];
        let status = [1, 0, 1, 1];
        let x = arr2(&[[0.0], [1.0], [2.0], [3.0]]);
        let weights = [1.0; 4];
        let risk = [1.0; 4];
        let data = AgsurvData {
            start: None,
            stop: &stop,
            status: &status,
            x: x.view(),
            means: None,
            weights: &weights,
            risk: &risk,
        };
        let curve = agsurv(&data, CoxSurvType::Breslow, CoxSurvType::Breslow).unwrap();
        assert_eq!(curve.time, vec![1.0, 2.0, 3.0]);
        assert_eq!(curve.n_risk, vec![4.0, 3.0, 2.0]);
        assert_eq!(curve.n_event, vec![1.0, 0.0, 2.0]);
        assert_eq!(curve.n_censor, vec![0.0, 1.0, 0.0]);
        assert_eq!(curve.ndeath, vec![1, 0, 2]);
        assert_close(curve.hazard[0], 0.25);
        assert_close(curve.hazard[2], 1.0);
        assert_close(curve.cumhaz[2], 1.25);
        assert_close(curve.varhaz[0], 1.0 / 16.0);
        assert_close(curve.varhaz[2], 2.0 / 4.0);
        assert_close(curve.xbar[(0, 0)], 6.0 / 4.0 * 0.25);
        assert_close(curve.xbar[(2, 0)], 5.0 / 2.0 * 1.0);
    }

    #[test]
    fn efron_hazard_averages_the_tied_denominators() {
        let stop = [1.0, 1.0, 2.0];
        let status = [1, 1, 0];
        let x = arr2(&[[0.0], [1.0], [2.0]]);
        let weights = [1.0; 3];
        let risk = [1.0, 2.0, 3.0];
        let data = AgsurvData {
            start: None,
            stop: &stop,
            status: &status,
            x: x.view(),
            means: None,
            weights: &weights,
            risk: &risk,
        };
        let curve = agsurv(&data, CoxSurvType::Efron, CoxSurvType::Efron).unwrap();
        let sum1 = (1.0 / 6.0 + 1.0 / 4.5) / 2.0;
        assert_close(curve.hazard[0], 2.0 * sum1);
        let sum2 = (1.0 / 36.0 + 1.0 / (4.5 * 4.5)) / 2.0;
        assert_close(curve.varhaz[0], 2.0 * sum2);

        let efron_xbar = 8.0 / 36.0 + 7.0 / (4.5 * 4.5);
        let mixed = agsurv(&data, CoxSurvType::Breslow, CoxSurvType::Efron).unwrap();
        assert_close(mixed.hazard[0], 2.0 / 6.0);
        assert_eq!(mixed.varhaz, curve.varhaz);
        assert_close(mixed.xbar[(0, 0)], efron_xbar);
        assert_eq!(mixed.xbar[(1, 0)], 0.0);
        let mixed = agsurv(&data, CoxSurvType::Efron, CoxSurvType::Breslow).unwrap();
        assert_eq!(mixed.hazard, curve.hazard);
        assert_close(mixed.varhaz[0], 2.0 / 36.0);
        assert_close(mixed.xbar[(0, 0)], 8.0 / 6.0 * mixed.hazard[0]);

        let empty_design = Array2::zeros((3, 0));
        let null = agsurv(
            &AgsurvData {
                x: empty_design.view(),
                ..data
            },
            CoxSurvType::Efron,
            CoxSurvType::Efron,
        )
        .unwrap();
        assert_eq!(null.hazard, curve.hazard);
        assert_eq!(null.varhaz, curve.varhaz);
        assert_eq!(null.xbar.dim(), (2, 0));
    }

    #[test]
    fn counting_process_risk_sets_respect_entry_times() {
        let start = [0.0, 0.0, 1.5, 0.0];
        let stop = [1.0, 2.0, 3.0, 3.0];
        let status = [1, 0, 1, 1];
        let x = arr2(&[[0.0], [1.0], [2.0], [3.0]]);
        let weights = [1.0; 4];
        let risk = [1.0; 4];
        let data = AgsurvData {
            start: Some(&start),
            stop: &stop,
            status: &status,
            x: x.view(),
            means: None,
            weights: &weights,
            risk: &risk,
        };
        let curve = agsurv(&data, CoxSurvType::Breslow, CoxSurvType::Breslow).unwrap();
        assert_eq!(curve.n_risk, vec![3.0, 3.0, 2.0]);
        assert_close(curve.hazard[0], 1.0 / 3.0);
        assert_close(curve.xbar[(0, 0)], 4.0 / 3.0 / 3.0);
    }

    #[test]
    fn kalbfleisch_prentice_single_death_is_closed_form() {
        let stop = [1.0, 2.0];
        let status = [1, 0];
        let x = arr2(&[[0.0], [1.0]]);
        let weights = [1.0; 2];
        let risk = [2.0, 1.0];
        let data = AgsurvData {
            start: None,
            stop: &stop,
            status: &status,
            x: x.view(),
            means: None,
            weights: &weights,
            risk: &risk,
        };
        let curve = agsurv(
            &data,
            CoxSurvType::KalbfleischPrentice,
            CoxSurvType::KalbfleischPrentice,
        )
        .unwrap();
        let surv = curve.surv.unwrap();
        assert_close(surv[0], (1.0 - 2.0 / 3.0_f64).powf(0.5));
        assert_eq!(surv[1], 1.0);
        assert_close(curve.varhaz[0], 1.0 / (3.0 * 2.0));
    }

    #[test]
    fn terminal_kp_death_is_zero_after_risk_set_roundoff() {
        let risk: f64 = 0.7;
        let rounded_below = f64::from_bits(risk.to_bits() - 1);
        assert_eq!(agsurv4(&[1], &[risk], &[1.0], &[rounded_below]), vec![0.0]);
        assert!(agsurv4(&[1], &[risk], &[1.0], &[f64::NAN])[0].is_nan());
    }

    #[test]
    fn expansion_scales_by_the_relative_risk_and_reports_standard_errors() {
        let stop = [1.0, 2.0, 3.0];
        let status = [1, 1, 0];
        let x = arr2(&[[0.0], [1.0], [2.0]]);
        let weights = [1.0; 3];
        let risk = [1.0; 3];
        let data = AgsurvData {
            start: None,
            stop: &stop,
            status: &status,
            x: x.view(),
            means: None,
            weights: &weights,
            risk: &risk,
        };
        let curve = agsurv(&data, CoxSurvType::Breslow, CoxSurvType::Breslow).unwrap();
        let x2 = arr2(&[[1.0], [2.0]]);
        let varmat = arr2(&[[0.5]]);
        let expanded = expand_curve(
            &curve,
            CoxSurvType::Breslow,
            x2.view(),
            &[1.0, 2.0],
            Some(&varmat),
        )
        .unwrap();
        assert_close(expanded.surv[(1, 0)], (-curve.cumhaz[1]).exp());
        assert_close(expanded.surv[(1, 1)], (-2.0 * curve.cumhaz[1]).exp());
        assert_close(expanded.cumhaz[(1, 1)], 2.0 * curve.cumhaz[1]);
        let std_err = expanded.std_err.unwrap();
        let dt = curve.hazard[0] * 1.0 - curve.xbar[(0, 0)];
        assert_close(std_err[(0, 0)], (curve.varhaz[0] + dt * 0.5 * dt).sqrt());
    }

    fn example_curves() -> [AgsurvCurve; 2] {
        [
            AgsurvCurve {
                n: 5,
                time: vec![1.0, 2.0, 4.0],
                n_event: vec![1.0, 2.0, 1.0],
                n_risk: vec![5.0, 4.0, 2.0],
                n_censor: vec![0.0, 0.0, 1.0],
                hazard: vec![0.1, 0.2, 0.3],
                cumhaz: vec![0.1, 0.3, 0.6],
                varhaz: vec![0.01, 0.04, 0.09],
                ndeath: vec![1, 2, 1],
                xbar: arr2(&[[0.01, 0.02], [0.01, 0.03], [0.04, 0.05]]),
                surv: Some(vec![0.9, 0.8, 0.7]),
            },
            AgsurvCurve {
                n: 8,
                time: vec![0.5, 2.0, 3.0, 6.0],
                n_event: vec![1.0, 2.0, 3.0, 1.0],
                n_risk: vec![8.0, 7.0, 5.0, 2.0],
                n_censor: vec![0.0, 0.0, 0.0, 1.0],
                hazard: vec![0.2, 0.3, 0.4, 0.5],
                cumhaz: vec![0.2, 0.5, 0.9, 1.4],
                varhaz: vec![0.04, 0.09, 0.16, 0.25],
                ndeath: vec![1, 2, 3, 1],
                xbar: arr2(&[[0.01, 0.02], [0.08, 0.02], [0.1, 0.06], [0.1, 0.2]]),
                surv: Some(vec![0.8, 0.7, 0.6, 0.5]),
            },
        ]
    }

    #[test]
    fn individual_intervals_keep_boundaries_offsets_and_covariance_across_strata() {
        let curves = example_curves();
        let varmat = arr2(&[[0.5, 0.1], [0.1, 0.25]]);
        let intervals = [
            IndividualInterval {
                start: 1.0,
                stop: 2.0,
                stratum: 0,
                x2: &[0.5, -1.0],
                risk2: 1.0,
            },
            IndividualInterval {
                start: 10.0,
                stop: 11.0,
                stratum: 1,
                x2: &[100.0, -100.0],
                risk2: 10.0,
            },
            IndividualInterval {
                start: 1.0,
                stop: 3.0,
                stratum: 1,
                x2: &[1.0, 0.5],
                risk2: 2.0,
            },
        ];
        for survtype in [
            CoxSurvType::KalbfleischPrentice,
            CoxSurvType::Breslow,
            CoxSurvType::Efron,
        ] {
            for se_fit in [false, true] {
                let result =
                    individual_curve(&curves, survtype, &intervals, se_fit.then_some(&varmat))
                        .unwrap();
                assert_eq!(result.n, 5);
                assert_eq!(result.time, vec![2.0, 4.0, 5.0]);
                assert_eq!(result.n_risk, vec![4.0, 7.0, 5.0]);
                assert_eq!(result.n_event, vec![2.0, 2.0, 3.0]);
                assert_eq!(result.n_censor, vec![0.0; 3]);
                let expected_dt = [(0.09, -0.23), (0.53, 0.03), (1.13, 0.31)];
                let baseline_variance = [0.04, 0.4, 1.04];
                let hazard: [f64; 3] = [0.2, 0.8, 1.6];
                let kp = [0.8, 0.8 * 0.49, 0.8 * 0.49 * 0.36];
                assert_eq!(result.std_err.is_some(), se_fit);
                for g in 0..3 {
                    assert_close(result.cumhaz[(g, 0)], hazard[g]);
                    assert_close(
                        result.surv[(g, 0)],
                        if survtype == CoxSurvType::KalbfleischPrentice {
                            kp[g]
                        } else {
                            (-hazard[g]).exp()
                        },
                    );
                    if let Some(se) = &result.std_err {
                        let (a, b) = expected_dt[g];
                        let var: f64 =
                            baseline_variance[g] + 0.5 * a * a + 0.2 * a * b + 0.25 * b * b;
                        assert_close(se[(g, 0)], var.sqrt());
                    }
                }
            }
        }
    }

    #[test]
    fn expansion_resets_coefficient_uncertainty_for_each_prediction_row() {
        let curve = &example_curves()[0];
        let x2 = arr2(&[[0.5, -1.0], [1.0, 0.5], [0.5, -1.0]]);
        let varmat = arr2(&[[0.5, 0.1], [0.1, 0.25]]);
        let result = expand_curve(
            curve,
            CoxSurvType::Efron,
            x2.view(),
            &[1.0, 2.0, 1.0],
            Some(&varmat),
        )
        .unwrap();
        let se = result.std_err.unwrap();
        for (col, a, b, risk) in [(0, 0.24, -0.70, 1.0), (1, 0.54, 0.20, 2.0)] {
            let variance: f64 = (0.14 + 0.5 * a * a + 0.2 * a * b + 0.25 * b * b) * risk * risk;
            assert_close(se[(2, col)], variance.sqrt());
        }
        assert_eq!(se.column(0), se.column(2));
    }

    #[test]
    fn curve_variance_supports_zero_covariates_and_empty_outputs() {
        let mut curves = example_curves();
        for curve in &mut curves {
            curve.xbar = Array2::zeros((curve.time.len(), 0));
        }
        let covariance = Array2::zeros((0, 0));
        let x2 = Array2::zeros((1, 0));
        let breslow = CoxSurvType::Breslow;
        let expanded =
            expand_curve(&curves[0], breslow, x2.view(), &[2.0], Some(&covariance)).unwrap();
        assert_close(expanded.std_err.unwrap()[(2, 0)], (0.14_f64 * 4.0).sqrt());
        let interval = IndividualInterval {
            start: 1.0,
            stop: 2.0,
            stratum: 1,
            x2: &[],
            risk2: 2.0,
        };
        let selected = individual_curve(
            &curves,
            breslow,
            std::slice::from_ref(&interval),
            Some(&covariance),
        )
        .unwrap();
        assert_eq!(selected.time, vec![2.0]);
        assert_close(selected.std_err.unwrap()[(0, 0)], 0.6);
        for (start, stop) in [(7.0, 8.0), (-2.0, -1.0), (3.0, 3.0)] {
            let empty = individual_curve(
                &curves,
                breslow,
                &[IndividualInterval {
                    start,
                    stop,
                    ..interval.clone()
                }],
                Some(&covariance),
            )
            .unwrap();
            assert_eq!(empty.n, 8);
            assert_eq!(empty.surv.dim(), (0, 1));
            assert_eq!(empty.cumhaz.dim(), (0, 1));
            assert_eq!(empty.std_err.unwrap().dim(), (0, 1));
        }
        let no_newdata = Array2::zeros((0, 0));
        let empty = expand_curve(
            &curves[0],
            breslow,
            no_newdata.view(),
            &[],
            Some(&covariance),
        )
        .unwrap();
        assert_eq!(empty.surv.dim(), (3, 0));
        assert_eq!(empty.std_err.unwrap().dim(), (3, 0));
    }

    #[test]
    fn curve_variance_rejects_wrong_dimensions_without_panicking() {
        let mut curves = example_curves();
        let breslow = CoxSurvType::Breslow;
        let bad = Array2::zeros((1, 2));
        let x2 = arr2(&[[0.0, 0.0]]);
        let interval = IndividualInterval {
            start: 0.0,
            stop: 6.0,
            stratum: 1,
            x2: &[0.0, 0.0],
            risk2: 1.0,
        };
        for error in [
            expand_curve(&curves[0], breslow, x2.view(), &[1.0], Some(&bad)).unwrap_err(),
            individual_curve(
                &curves,
                breslow,
                std::slice::from_ref(&interval),
                Some(&bad),
            )
            .unwrap_err(),
        ] {
            assert!(error.to_string().contains("varmat must have shape (2, 2)"));
        }
        curves[1].xbar = Array2::zeros((4, 1));
        assert!(
            individual_curve(&curves, breslow, &[interval], None)
                .unwrap_err()
                .to_string()
                .contains("all strata must have the same number of covariates")
        );
    }

    #[test]
    fn a_stratum_without_rows_has_an_empty_curve() {
        let stop = [1.0, 2.0];
        let status = [1, 0];
        let x = arr2(&[[0.0], [1.0]]);
        let weights = [1.0; 2];
        let risk = [1.0; 2];
        let data = AgsurvData {
            start: None,
            stop: &stop,
            status: &status,
            x: x.view(),
            means: None,
            weights: &weights,
            risk: &risk,
        };
        let kp = CoxSurvType::KalbfleischPrentice;
        let curve = agsurv_rows(&data, &[], kp, kp).unwrap();
        assert_eq!(curve.n, 0);
        assert!(curve.time.is_empty() && curve.cumhaz.is_empty());
        assert_eq!(curve.xbar.dim(), (0, 1));
        assert_eq!(curve.surv, Some(Vec::new()));
        let expanded = expand_curve(&curve, kp, x.view(), &[1.0, 2.0], None).unwrap();
        assert_eq!(expanded.surv.dim(), (0, 2));
        assert!(agsurv_rows(&data, &[2], kp, kp).is_err());
    }

    #[test]
    fn kalbfleisch_prentice_curves_need_their_increments() {
        let stop = [1.0, 2.0, 3.0];
        let status = [1, 1, 0];
        let x = arr2(&[[0.0], [1.0], [2.0]]);
        let weights = [1.0; 3];
        let risk = [1.0; 3];
        let data = AgsurvData {
            start: None,
            stop: &stop,
            status: &status,
            x: x.view(),
            means: None,
            weights: &weights,
            risk: &risk,
        };
        let kp = CoxSurvType::KalbfleischPrentice;
        let breslow = agsurv(&data, CoxSurvType::Breslow, CoxSurvType::Breslow).unwrap();
        let x2 = [0.5];
        let interval = IndividualInterval {
            start: 0.0,
            stop: 3.0,
            stratum: 0,
            x2: &x2,
            risk2: 2.0,
        };
        let message = "Kalbfleisch-Prentice curves need survival increments";
        let intervals = [interval];
        let error =
            individual_curve(std::slice::from_ref(&breslow), kp, &intervals, None).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
        let x2_rows = arr2(&[[0.5]]);
        let error = expand_curve(&breslow, kp, x2_rows.view(), &[2.0], None).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");

        let curve = agsurv(&data, kp, kp).unwrap();
        let increments = curve.surv.clone().unwrap();
        let stitched = individual_curve(&[curve], kp, &intervals, None).unwrap();
        assert_close(stitched.surv[(0, 0)], increments[0].powf(2.0));
        assert_close(
            stitched.surv[(1, 0)],
            (increments[0] * increments[1]).powf(2.0),
        );
    }

    #[test]
    fn step_functions_are_right_continuous() {
        let times = [1.0, 3.0, 5.0];
        let values = [10.0, 30.0, 50.0];
        let read = |t| step_at(&times, &values, t, -1.0);
        assert_eq!(
            [read(0.5), read(1.0), read(4.0), read(6.0)],
            [-1.0, 10.0, 30.0, 50.0]
        );
        assert_eq!(
            step_values_at(times.to_vec(), values.to_vec(), vec![6.0, 0.5, 3.0], 1.0).unwrap(),
            vec![50.0, 1.0, 30.0]
        );
        assert!(step_values_at(vec![3.0, 1.0], vec![1.0, 2.0], vec![2.0], 0.0).is_err());
        assert!(step_values_at(vec![1.0], vec![1.0, 2.0], vec![2.0], 0.0).is_err());
        assert!(step_values_at(vec![1.0], vec![1.0], vec![f64::NAN], 0.0).is_err());
    }

    #[test]
    fn baseline_binding_matches_weighted_risk_sets() {
        let curve = baseline_curve(
            arr2(&[[1.0, 1.0], [2.0, 1.0], [2.0, 0.0], [3.0, 1.0]]).view(),
            arr2(&[[0.0], [1.0], [2.0], [3.0]]).view(),
            &[1.0, 2.0, 1.0, 1.0],
            &[1.0, 2.0, 1.0, 0.5],
            2,
            2,
        )
        .unwrap();
        assert_eq!(curve.time, vec![1.0, 2.0, 3.0]);
        assert_eq!(curve.n_event, vec![1.0, 2.0, 1.0]);
        assert_eq!(curve.n_censor, vec![0.0, 1.0, 0.0]);
        assert_eq!(curve.n_risk, vec![5.0, 4.0, 1.0]);
        assert_eq!(curve.ndeath, vec![1, 1, 1]);
        assert_close(curve.hazard[0], 1.0 / 6.5);
        assert_close(curve.hazard[1], 2.0 / 5.5);
        assert_close(curve.hazard[2], 2.0);
        assert_close(curve.xbar[(0, 0)], 7.5 / 6.5_f64.powi(2));

        let counting = baseline_curve(
            arr2(&[[0.0, 2.0, 1.0], [1.0, 3.0, 1.0], [2.0, 4.0, 0.0]]).view(),
            arr2(&[[0.0], [1.0], [2.0]]).view(),
            &[1.0; 3],
            &[1.0, 2.0, 4.0],
            3,
            3,
        )
        .unwrap();
        assert_eq!(counting.n_risk, vec![2.0, 2.0, 1.0]);
        assert_close(counting.hazard[0], 1.0 / 3.0);
        assert_close(counting.hazard[1], 1.0 / 6.0);
        assert_eq!(counting.hazard[2], 0.0);
    }

    #[test]
    fn baseline_binding_rejects_invalid_inputs() {
        let message = |y: &[f64], weights: &[f64], survtype: i32| {
            let y = ArrayView2::from_shape((1, y.len()), y).unwrap();
            baseline_curve(y, arr2(&[[0.0]]).view(), weights, &[1.0], survtype, 2)
                .unwrap_err()
                .to_string()
        };
        assert!(message(&[1.0, 1.0, 0.0], &[1.0], 2).contains("start must be less than stop"));
        assert!(message(&[1.0, 2.0], &[1.0], 2).contains("y status must contain only 0/1 values"));
        assert!(message(&[1.0, 1.0], &[1.0], 4).contains("survtype must be 1, 2, or 3"));
        assert!(message(&[1.0, 1.0], &[-1.0], 2).contains("weights contains negative"));
        assert!(message(&[1.0, 1.0], &[0.0], 2).contains("risk-set denominator must be positive"));
        assert!(message(&[1.0], &[1.0], 2).contains("y must have 2 or 3 columns"));
    }

    #[test]
    fn kp_expansion_matches_powf_for_zero_unit_and_nan_risks() {
        let curve = AgsurvCurve {
            n: 3,
            time: vec![1.0, 2.0, 3.0],
            n_event: vec![0.0, 1.0, 1.0],
            n_risk: vec![3.0, 2.0, 1.0],
            n_censor: vec![1.0, 0.0, 0.0],
            hazard: vec![0.0, 0.5, 1.0],
            cumhaz: vec![0.0, 0.5, 1.5],
            varhaz: vec![0.0, 0.25, 1.0],
            ndeath: vec![0, 1, 1],
            xbar: Array2::zeros((3, 1)),
            surv: Some(vec![1.0, 0.5, 0.0]),
        };
        let base_surv = [1.0_f64, 0.5, 0.0];
        let risks = [0.0, 1.0, f64::NAN, 2.0];
        // Multi-row path (m > 1, uses log_base).
        let x2_multi = Array2::zeros((risks.len(), 1));
        let expanded_multi = expand_curve_validated(
            &curve,
            CoxSurvType::KalbfleischPrentice,
            x2_multi.view(),
            &risks,
            None,
        )
        .unwrap();
        for (g, &bs) in base_surv.iter().enumerate() {
            for (i, &r) in risks.iter().enumerate() {
                let expected = bs.powf(r);
                let actual = expanded_multi.surv[(g, i)];
                if expected.is_nan() {
                    assert!(actual.is_nan(), "g={g}, i={i}: expected NaN, got {actual}");
                } else if r == 0.0 || r == 1.0 || bs == 1.0 || bs == 0.0 {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                } else {
                    assert_close(actual, expected);
                }
            }
        }
        // Single-row path (m == 1) for each risk value.
        let x2_single = Array2::zeros((1, 1));
        for &r in &risks {
            let expanded = expand_curve_validated(
                &curve,
                CoxSurvType::KalbfleischPrentice,
                x2_single.view(),
                &[r],
                None,
            )
            .unwrap();
            for (g, &bs) in base_surv.iter().enumerate() {
                let expected = bs.powf(r);
                let actual = expanded.surv[(g, 0)];
                if expected.is_nan() {
                    assert!(actual.is_nan(), "g={g}, r={r}: expected NaN, got {actual}");
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }
        }
    }
}
