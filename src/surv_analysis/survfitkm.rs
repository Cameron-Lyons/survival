use super::survfit_confint::{ConfLower, ConfType, survfit_confint, validate_conf_int};
use crate::constants::PARALLEL_THRESHOLD_LARGE;
use crate::core::strata_order::validate_intervals;
use crate::data_prep::{SubsetRenumbering, aeq_counting_cow, first_appearance_codes};
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::readonly_view;
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatMatrix, FloatVec, IntVec};
use crate::internal::risk_weight;
use crate::internal::sorting::{ordered_subset, sorted_indices_by};
use crate::internal::validation::{
    validate_binary_i32, validate_finite, validate_length, validate_no_nan, validate_non_empty,
    validate_non_negative,
};
use ndarray::{Array2, ShapeBuilder};
use pyo3::prelude::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::sync::Arc;

mod robust;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurvType {
    #[default]
    KaplanMeier,
    ExpCumhaz,
}

impl SurvType {
    pub fn from_code(code: i32) -> SurvivalResult<Self> {
        match code {
            1 => Ok(Self::KaplanMeier),
            2 => Ok(Self::ExpCumhaz),
            _ => Err(SurvivalError::invalid_input("stype must be 1 or 2")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HazardType {
    #[default]
    NelsonAalen,
    FlemingHarrington,
}

impl HazardType {
    pub fn from_code(code: i32) -> SurvivalResult<Self> {
        match code {
            1 => Ok(Self::NelsonAalen),
            2 => Ok(Self::FlemingHarrington),
            _ => Err(SurvivalError::invalid_input("ctype must be 1 or 2")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InfluenceRequest {
    #[default]
    None,
    Survival,
    Cumhaz,
    Both,
}

impl InfluenceRequest {
    pub fn from_code(code: i32) -> SurvivalResult<Self> {
        match code {
            0 => Ok(Self::None),
            1 => Ok(Self::Survival),
            2 => Ok(Self::Cumhaz),
            3 => Ok(Self::Both),
            _ => Err(SurvivalError::invalid_input(
                "influence argument must be 0, 1, 2, or 3",
            )),
        }
    }

    fn survival(self) -> bool {
        matches!(self, Self::Survival | Self::Both)
    }

    fn cumhaz(self) -> bool {
        matches!(self, Self::Cumhaz | Self::Both)
    }
}

#[derive(Debug, Clone)]
pub struct SurvfitKMOptions {
    pub stype: SurvType,
    pub ctype: HazardType,
    pub se_fit: bool,
    pub conf_int: f64,
    pub conf_type: ConfType,
    pub conf_lower: ConfLower,
    pub start_time: Option<f64>,
    pub robust: Option<bool>,
    pub influence: InfluenceRequest,
    pub entry: bool,
    pub timefix: bool,
    pub reverse: bool,
}

impl Default for SurvfitKMOptions {
    fn default() -> Self {
        Self {
            stype: SurvType::KaplanMeier,
            ctype: HazardType::NelsonAalen,
            se_fit: true,
            conf_int: 0.95,
            conf_type: ConfType::Log,
            conf_lower: ConfLower::Usual,
            start_time: None,
            robust: None,
            influence: InfluenceRequest::None,
            entry: false,
            timefix: true,
            reverse: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SurvfitKMData {
    pub start: Option<Vec<f64>>,
    pub time: Vec<f64>,
    pub status: Vec<i32>,
    pub weights: Option<Vec<f64>>,
    pub strata: Option<Vec<i32>>,
    pub id: Option<Vec<i64>>,
    pub cluster: Option<Vec<i64>>,
}

impl SurvfitKMData {
    pub fn right_censored(time: Vec<f64>, status: Vec<i32>) -> SurvivalResult<Self> {
        Self::try_new(None, time, status, None, None, None, None)
    }

    pub fn try_new(
        start: Option<Vec<f64>>,
        time: Vec<f64>,
        status: Vec<i32>,
        weights: Option<Vec<f64>>,
        strata: Option<Vec<i32>>,
        id: Option<Vec<i64>>,
        cluster: Option<Vec<i64>>,
    ) -> SurvivalResult<Self> {
        let data = Self {
            start,
            time,
            status,
            weights,
            strata,
            id,
            cluster,
        };
        data.validate()?;
        Ok(data)
    }

    pub fn validate(&self) -> SurvivalResult<()> {
        validate_non_empty(&self.time, "time")?;
        validate_no_nan(&self.time, "time")?;
        validate_length(self.time.len(), self.status.len(), "status")?;
        validate_binary_i32(&self.status, "status")?;
        if let Some(start) = &self.start {
            validate_length(self.time.len(), start.len(), "start")?;
            validate_no_nan(start, "start")?;
            validate_intervals(start, &self.time)?;
        }
        if let Some(weights) = &self.weights {
            validate_length(self.time.len(), weights.len(), "weights")?;
            validate_finite(weights, "weights")?;
            validate_non_negative(weights, "weights")?;
        }
        if let Some(strata) = &self.strata {
            validate_length(self.time.len(), strata.len(), "strata")?;
        }
        if let Some(id) = &self.id {
            validate_length(self.time.len(), id.len(), "id")?;
        }
        if let Some(cluster) = &self.cluster {
            validate_length(self.time.len(), cluster.len(), "cluster")?;
        }
        Ok(())
    }

    fn n(&self) -> usize {
        self.time.len()
    }
}

#[doc = " Unweighted counts, reported alongside the weighted ones when case"]
#[doc = " weights are present (R's `counts` component)."]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SurvfitCounts {
    #[pyo3(get)]
    pub n_risk: Vec<f64>,
    #[pyo3(get)]
    pub n_event: Vec<f64>,
    #[pyo3(get)]
    pub n_censor: Vec<f64>,
    #[pyo3(get)]
    pub n_enter: Option<Vec<f64>>,
}

#[cfg(feature = "python")]
#[pymethods]
impl SurvfitCounts {
    #[doc = " Pickle and copy support (see `internal::pickle`)."]
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<crate::internal::pickle::Reduced<'py>> {
        crate::internal::pickle::reduce(py, self)
    }

    #[doc = " The counts of one stratum, for callers that split a curve set."]
    #[new]
    #[pyo3(signature = (n_risk, n_event, n_censor, n_enter = None))]
    fn py_new(
        n_risk: Vec<f64>,
        n_event: Vec<f64>,
        n_censor: Vec<f64>,
        n_enter: Option<Vec<f64>>,
    ) -> Self {
        Self {
            n_risk,
            n_event,
            n_censor,
            n_enter,
        }
    }
}

#[doc = " One curve's influence matrix: `values[[k, t]]` is the influence of"]
#[doc = " cluster `cluster[k]` on the estimate at the curve's `t`-th time.  The"]
#[doc = " labels are R's row names `clname`: the `cluster` (else `id`) value of the"]
#[doc = " cluster, or the observation number 1, 2, ... when the observations are"]
#[doc = " the clusters."]
#[doc = ""]
#[doc = " The matrix is column-major, one contiguous column per time as"]
#[doc = " `survfitkm.c` writes it (R's layout), and shared: clones of the fit and"]
#[doc = " the NumPy array Python reads (a read-only view) do not copy it."]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[pyclass(module = "survival._survival", frozen, from_py_object)]
pub struct SurvfitInfluence {
    #[pyo3(get)]
    pub cluster: Vec<i64>,
    #[serde(with = "crate::internal::pickle::memory_order")]
    pub values: Arc<Array2<f64>>,
}

#[cfg(feature = "python")]
#[pymethods]
impl SurvfitInfluence {
    #[doc = " Pickle and copy support (see `internal::pickle`)."]
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<crate::internal::pickle::Reduced<'py>> {
        crate::internal::pickle::reduce(py, self)
    }

    #[doc = " The `clusters x times` matrix as a read-only NumPy array."]
    #[getter(values)]
    fn values_array<'py>(this: &Bound<'py, Self>) -> Bound<'py, numpy::PyArray2<f64>> {
        unsafe { readonly_view(&this.get().values, this.as_any()) }
    }
}

#[doc = " A `survfit` object for single-endpoint survival, curves stacked one"]
#[doc = " after the other as in R."]
#[doc = ""]
#[doc = " `std_err` is the standard error of `log(surv)` when `logse` is true (the"]
#[doc = " Greenwood variance) and of `surv` itself otherwise (robust variance);"]
#[doc = " `std_chaz` is always the standard error of `cumhaz`."]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SurvfitKMResult {
    #[doc = " Observations used by each curve."]
    #[pyo3(get)]
    pub n: Vec<usize>,
    #[pyo3(get)]
    pub time: Vec<f64>,
    #[pyo3(get)]
    pub n_risk: Vec<f64>,
    #[pyo3(get)]
    pub n_event: Vec<f64>,
    #[pyo3(get)]
    pub n_censor: Vec<f64>,
    #[pyo3(get)]
    pub n_enter: Option<Vec<f64>>,
    #[pyo3(get)]
    pub counts: Option<SurvfitCounts>,
    #[pyo3(get)]
    pub surv: Vec<f64>,
    #[pyo3(get)]
    pub std_err: Option<Vec<f64>>,
    #[pyo3(get)]
    pub cumhaz: Vec<f64>,
    #[pyo3(get)]
    pub std_chaz: Option<Vec<f64>>,
    #[pyo3(get)]
    pub lower: Option<Vec<f64>>,
    #[pyo3(get)]
    pub upper: Option<Vec<f64>>,
    #[doc = " Rows per curve; `None` for a single curve without strata."]
    #[pyo3(get)]
    pub strata: Option<Vec<usize>>,
    #[doc = " The strata code of each curve, in curve order."]
    #[pyo3(get)]
    pub strata_codes: Option<Vec<i32>>,
    #[doc = " Subjects per curve when an `id` was given."]
    #[pyo3(get)]
    pub n_id: Option<Vec<usize>>,
    #[pyo3(get)]
    pub logse: bool,
    #[pyo3(get)]
    pub conf_int: f64,
    #[pyo3(get)]
    pub conf_type: String,
    #[pyo3(get)]
    pub conf_lower: String,
    #[doc = " The survival type: `\"right\"` or `\"counting\"`, `\"interval\"` for a"]
    #[doc = " Turnbull curve."]
    #[pyo3(get, name = "type")]
    pub type_: String,
    #[doc = " The starting time of the curves."]
    #[pyo3(get)]
    pub t0: f64,
    #[doc = " One entry per curve when requested."]
    #[pyo3(get)]
    pub influence_surv: Option<Vec<SurvfitInfluence>>,
    #[pyo3(get)]
    pub influence_chaz: Option<Vec<SurvfitInfluence>>,
}

impl SurvfitKMResult {
    pub fn n_curves(&self) -> usize {
        self.strata.as_ref().map_or(1, Vec::len)
    }

    pub fn curve_ranges(&self) -> Vec<std::ops::Range<usize>> {
        curve_ranges(self.strata.as_deref(), self.time.len())
    }

    pub fn std_err_surv_scale(&self) -> Option<Vec<f64>> {
        self.std_err.as_ref().map(|se| {
            if self.logse {
                se.iter().zip(&self.surv).map(|(s, p)| s * p).collect()
            } else {
                se.clone()
            }
        })
    }

    pub fn clone_without_influence(&self) -> Self {
        Self {
            influence_surv: None,
            influence_chaz: None,
            ..self.clone()
        }
    }

    pub fn select_curves(&self, curves: &[usize]) -> SurvivalResult<Self> {
        let ranges = self.curve_ranges();
        check_curve_indices(curves, ranges.len())?;
        let fitted = self.fitted_levels(ranges.len())?;
        let rows: Vec<usize> = curves
            .iter()
            .flat_map(|&curve| ranges[curve].clone())
            .collect();
        let pick = |values: &[f64]| select_items(values, &rows);
        let per_level = |values: &[usize]| -> Vec<usize> {
            curves.iter().map(|&curve| values[fitted[curve]]).collect()
        };
        let several = curves.len() > 1;
        Ok(Self {
            n: per_level(&self.n),
            time: pick(&self.time),
            n_risk: pick(&self.n_risk),
            n_event: pick(&self.n_event),
            n_censor: pick(&self.n_censor),
            n_enter: self.n_enter.as_deref().map(pick),
            counts: self.counts.as_ref().map(|counts| SurvfitCounts {
                n_risk: pick(&counts.n_risk),
                n_event: pick(&counts.n_event),
                n_censor: pick(&counts.n_censor),
                n_enter: counts.n_enter.as_deref().map(pick),
            }),
            surv: pick(&self.surv),
            std_err: self.std_err.as_deref().map(pick),
            cumhaz: pick(&self.cumhaz),
            std_chaz: self.std_chaz.as_deref().map(pick),
            lower: self.lower.as_deref().map(pick),
            upper: self.upper.as_deref().map(pick),
            strata: several.then(|| curves.iter().map(|&curve| ranges[curve].len()).collect()),
            strata_codes: self
                .strata_codes
                .as_deref()
                .filter(|_| several)
                .map(|codes| select_items(codes, curves)),
            n_id: self.n_id.as_deref().map(per_level),
            logse: self.logse,
            conf_int: self.conf_int,
            conf_type: self.conf_type.clone(),
            conf_lower: self.conf_lower.clone(),
            type_: self.type_.clone(),
            t0: self.t0,
            influence_surv: self
                .influence_surv
                .as_deref()
                .map(|list| select_items(list, curves)),
            influence_chaz: self
                .influence_chaz
                .as_deref()
                .map(|list| select_items(list, curves)),
        })
    }

    fn fitted_levels(&self, n_curves: usize) -> SurvivalResult<Vec<usize>> {
        if let Some(n_id) = &self.n_id {
            validate_length(self.n.len(), n_id.len(), "n_id")?;
        }
        if self.n.len() == n_curves {
            return Ok((0..n_curves).collect());
        }
        let fitted: Vec<usize> = (0..self.n.len()).filter(|&k| self.n[k] > 0).collect();
        validate_length(n_curves, fitted.len(), "fitted curve counts")?;
        Ok(fitted)
    }

    pub fn from_stacked(curves: StackedCurves) -> SurvivalResult<Self> {
        let n_rows = curves.time.len();
        validate_length(n_rows, curves.n_risk.len(), "n_risk")?;
        validate_length(n_rows, curves.n_event.len(), "n_event")?;
        validate_length(n_rows, curves.surv.len(), "surv")?;
        let optional = [
            (&curves.n_censor, "n_censor"),
            (&curves.std_err, "std_err"),
            (&curves.cumhaz, "cumhaz"),
            (&curves.std_chaz, "std_chaz"),
            (&curves.lower, "lower"),
            (&curves.upper, "upper"),
        ];
        for (values, name) in optional {
            if let Some(values) = values {
                validate_length(n_rows, values.len(), name)?;
            }
        }
        if curves.lower.is_some() != curves.upper.is_some() {
            return Err(SurvivalError::invalid_input(
                "lower and upper limits must be given together",
            ));
        }
        validate_no_nan(&curves.time, "time")?;
        if curves.t0.is_nan() {
            return Err(SurvivalError::invalid_input("start time must not be NaN"));
        }
        validate_conf_int(curves.conf_int)?;
        let conf_type = ConfType::parse(&curves.conf_type)?;
        let sizes = curves.strata.clone().unwrap_or_else(|| vec![n_rows]);
        if sizes.is_empty() {
            return Err(SurvivalError::invalid_input("no curves to summarise"));
        }
        validate_length(n_rows, sizes.iter().sum(), "time")?;
        validate_length(sizes.len(), curves.n.len(), "n")?;
        if let Some(n_id) = &curves.n_id {
            validate_length(sizes.len(), n_id.len(), "n_id")?;
        }
        let mut start = 0;
        for &size in &sizes {
            if curves.time[start..start + size]
                .windows(2)
                .any(|pair| pair[1] < pair[0])
            {
                return Err(SurvivalError::invalid_input(
                    "curve times must be non-decreasing",
                ));
            }
            start += size;
        }
        let cumhaz = curves
            .cumhaz
            .unwrap_or_else(|| curves.surv.iter().map(|&s| -s.ln()).collect());
        Ok(Self {
            n: curves.n,
            time: curves.time,
            n_risk: curves.n_risk,
            n_event: curves.n_event,
            n_censor: curves.n_censor.unwrap_or_else(|| vec![0.0; n_rows]),
            n_enter: None,
            counts: None,
            surv: curves.surv,
            std_err: curves.std_err,
            cumhaz,
            std_chaz: curves.std_chaz,
            lower: curves.lower,
            upper: curves.upper,
            strata_codes: curves
                .strata
                .as_ref()
                .map(|sizes| (0..sizes.len() as i32).collect()),
            strata: curves.strata,
            n_id: curves.n_id,
            logse: curves.logse,
            conf_int: curves.conf_int,
            conf_type: conf_type.as_str().to_string(),
            conf_lower: ConfLower::Usual.as_str().to_string(),
            type_: curves.type_,
            t0: curves.t0,
            influence_surv: None,
            influence_chaz: None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct StackedCurves {
    pub time: Vec<f64>,
    pub n_risk: Vec<f64>,
    pub n_event: Vec<f64>,
    pub surv: Vec<f64>,
    pub strata: Option<Vec<usize>>,
    pub n: Vec<usize>,
    pub n_id: Option<Vec<usize>>,
    pub n_censor: Option<Vec<f64>>,
    pub std_err: Option<Vec<f64>>,
    pub cumhaz: Option<Vec<f64>>,
    pub std_chaz: Option<Vec<f64>>,
    pub lower: Option<Vec<f64>>,
    pub upper: Option<Vec<f64>>,
    pub logse: bool,
    pub conf_int: f64,
    pub conf_type: String,
    pub type_: String,
    pub t0: f64,
}

/// The `ntime x ncurve` matrices of `survfit.coxph` curves for several new subjects: each
/// column is one curve set beside the times and counts the columns share.
#[cfg(any(test, feature = "python"))]
#[derive(Debug, Clone)]
struct CurveColumns {
    surv: Array2<f64>,
    std_err: Option<Array2<f64>>,
    cumhaz: Option<Array2<f64>>,
    std_chaz: Option<Array2<f64>>,
    lower: Option<Array2<f64>>,
    upper: Option<Array2<f64>>,
}

#[cfg(any(test, feature = "python"))]
impl CurveColumns {
    /// One copy of `shared` per column, holding that column's vectors (its own `surv`
    /// and optional curve vectors are replaced).  An empty `surv` is one empty column.
    fn split(self, shared: &StackedCurves) -> SurvivalResult<Vec<StackedCurves>> {
        let shape = self.surv.dim();
        let ncurve = if shape.0 == 0 { 1 } else { shape.1 };
        let columns = |matrix: Array2<f64>| -> Vec<Vec<f64>> {
            if shape.0 == 0 {
                return vec![Vec::new()];
            }
            let by_column = matrix.reversed_axes();
            by_column
                .as_standard_layout()
                .rows()
                .into_iter()
                .map(|column| column.to_vec())
                .collect()
        };
        let optional = |matrix: Option<Array2<f64>>, name: &str| {
            matrix
                .map(|matrix| {
                    if matrix.dim() == shape {
                        Ok(columns(matrix).into_iter().map(Some).collect())
                    } else {
                        Err(SurvivalError::invalid_input(format!(
                            "{name} must have the same shape as surv"
                        )))
                    }
                })
                .unwrap_or_else(|| Ok(vec![None; ncurve]))
        };
        let parts: [Vec<Option<Vec<f64>>>; 5] = [
            optional(self.std_err, "std_err")?,
            optional(self.cumhaz, "cumhaz")?,
            optional(self.std_chaz, "std_chaz")?,
            optional(self.lower, "lower")?,
            optional(self.upper, "upper")?,
        ];
        let [mut std_err, mut cumhaz, mut std_chaz, mut lower, mut upper] =
            parts.map(Vec::into_iter);
        Ok(columns(self.surv)
            .into_iter()
            .map(|surv| StackedCurves {
                surv,
                std_err: std_err.next().flatten(),
                cumhaz: cumhaz.next().flatten(),
                std_chaz: std_chaz.next().flatten(),
                lower: lower.next().flatten(),
                upper: upper.next().flatten(),
                ..shared.clone()
            })
            .collect())
    }
}

impl StackedCurves {
    pub fn new(
        time: Vec<f64>,
        n_risk: Vec<f64>,
        n_event: Vec<f64>,
        surv: Vec<f64>,
        strata: Option<Vec<usize>>,
        n: Vec<usize>,
    ) -> Self {
        Self {
            time,
            n_risk,
            n_event,
            surv,
            strata,
            n,
            n_id: None,
            n_censor: None,
            std_err: None,
            cumhaz: None,
            std_chaz: None,
            lower: None,
            upper: None,
            logse: true,
            conf_int: 0.95,
            conf_type: ConfType::Log.as_str().to_string(),
            type_: "right".to_string(),
            t0: 0.0,
        }
    }
}

pub(crate) fn check_curve_indices(curves: &[usize], n_curves: usize) -> SurvivalResult<()> {
    if curves.is_empty() {
        return Err(SurvivalError::invalid_input("select at least one curve"));
    }
    match curves.iter().find(|&&curve| curve >= n_curves) {
        Some(curve) => Err(SurvivalError::invalid_input(format!(
            "curve {curve} is out of bounds for a fit with {n_curves} curves"
        ))),
        None => Ok(()),
    }
}

pub(crate) fn select_items<T: Clone>(values: &[T], indices: &[usize]) -> Vec<T> {
    indices.iter().map(|&i| values[i].clone()).collect()
}

fn retained_rows<'a, T: Clone>(values: &'a [T], rows: Option<&[usize]>) -> Cow<'a, [T]> {
    match rows {
        Some(rows) => Cow::Owned(select_items(values, rows)),
        None => Cow::Borrowed(values),
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl SurvfitKMResult {
    #[doc = " Pickle and copy support (see `internal::pickle`)."]
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<crate::internal::pickle::Reduced<'py>> {
        crate::internal::pickle::reduce(py, self)
    }

    #[doc = " `fit[curves]`: see [`SurvfitKMResult::select_curves`]."]
    #[pyo3(name = "select_curves")]
    fn py_select_curves(&self, curves: Vec<usize>) -> PyResult<Self> {
        Ok(self.select_curves(&curves)?)
    }

    #[doc = " See [`SurvfitKMResult::from_stacked`]; `type` is the survival type."]
    #[staticmethod]
    #[pyo3(name = "from_stacked", signature = (
        time, n_risk, n_event, surv, n, *, strata=None, n_id=None, n_censor=None, std_err=None,
        cumhaz=None, std_chaz=None, lower=None, upper=None, logse=true, conf_int=0.95,
        conf_type="log", r#type="right", t0=0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_from_stacked(
        time: Vec<f64>,
        n_risk: Vec<f64>,
        n_event: Vec<f64>,
        surv: Vec<f64>,
        n: Vec<usize>,
        strata: Option<Vec<usize>>,
        n_id: Option<Vec<usize>>,
        n_censor: Option<Vec<f64>>,
        std_err: Option<Vec<f64>>,
        cumhaz: Option<Vec<f64>>,
        std_chaz: Option<Vec<f64>>,
        lower: Option<Vec<f64>>,
        upper: Option<Vec<f64>>,
        logse: bool,
        conf_int: f64,
        conf_type: &str,
        r#type: &str,
        t0: f64,
    ) -> PyResult<Self> {
        Ok(Self::from_stacked(StackedCurves {
            time,
            n_risk,
            n_event,
            surv,
            strata,
            n,
            n_id,
            n_censor,
            std_err,
            cumhaz,
            std_chaz,
            lower,
            upper,
            logse,
            conf_int,
            conf_type: conf_type.to_string(),
            type_: r#type.to_string(),
            t0,
        })?)
    }

    #[doc = " [`SurvfitKMResult::from_stacked`] of each column of `surv`, an `ntime x ncurve`"]
    #[doc = " matrix (or one vector), with the matching columns of the other matrices: the"]
    #[doc = " curves of `survfit.coxph` for several new subjects, one curve set each."]
    #[staticmethod]
    #[pyo3(name = "_from_stacked_columns", signature = (
        time, n_risk, n_event, surv, n, *, strata=None, n_censor=None, std_err=None,
        cumhaz=None, std_chaz=None, lower=None, upper=None, logse=true, conf_int=0.95,
        conf_type="log", r#type="right", t0=0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_from_stacked_columns(
        time: FloatVec,
        n_risk: FloatVec,
        n_event: FloatVec,
        surv: FloatMatrix,
        n: Vec<usize>,
        strata: Option<Vec<usize>>,
        n_censor: Option<FloatVec>,
        std_err: Option<FloatMatrix>,
        cumhaz: Option<FloatMatrix>,
        std_chaz: Option<FloatMatrix>,
        lower: Option<FloatMatrix>,
        upper: Option<FloatMatrix>,
        logse: bool,
        conf_int: f64,
        conf_type: &str,
        r#type: &str,
        t0: f64,
    ) -> PyResult<Vec<Self>> {
        let shared = StackedCurves {
            n_censor: n_censor.map(FloatVec::into_inner),
            logse,
            conf_int,
            conf_type: conf_type.to_string(),
            type_: r#type.to_string(),
            t0,
            ..StackedCurves::new(
                time.into_inner(),
                n_risk.into_inner(),
                n_event.into_inner(),
                Vec::new(),
                strata,
                n,
            )
        };
        let columns = CurveColumns {
            surv: surv.into_inner(),
            std_err: std_err.map(FloatMatrix::into_inner),
            cumhaz: cumhaz.map(FloatMatrix::into_inner),
            std_chaz: std_chaz.map(FloatMatrix::into_inner),
            lower: lower.map(FloatMatrix::into_inner),
            upper: upper.map(FloatMatrix::into_inner),
        };
        Ok(columns
            .split(&shared)?
            .into_iter()
            .map(Self::from_stacked)
            .collect::<SurvivalResult<_>>()?)
    }
}

struct CurveRows {
    sort1: Option<Vec<usize>>,
    sort2: Vec<usize>,
}

struct KernelData<'a> {
    time1: Option<&'a [f64]>,
    time2: &'a [f64],
    status: &'a [i32],
    wt: Option<&'a [f64]>,
    position: Option<&'a [u8]>,
    cluster: Option<(&'a [usize], usize)>,
}

impl KernelData<'_> {
    #[inline]
    pub(super) fn weight(&self, row: usize) -> f64 {
        self.wt.map_or(1.0, |w| w[row])
    }

    #[inline]
    fn pos(&self, row: usize) -> u8 {
        self.position.map_or(3, |p| p[row])
    }
}

#[derive(Clone, Copy)]
struct KernelOptions {
    stype: SurvType,
    ctype: HazardType,
    influence: InfluenceRequest,
    reverse: bool,
    entry: bool,
}

struct CurveFit {
    time: Vec<f64>,
    n_risk: Vec<f64>,
    n_event: Vec<f64>,
    n_censor: Vec<f64>,
    n_enter: Option<Vec<f64>>,
    wt_risk: Vec<f64>,
    wt_event: Vec<f64>,
    wt_censor: Vec<f64>,
    wt_enter: Option<Vec<f64>>,
    surv: Vec<f64>,
    cumhaz: Vec<f64>,
    std_surv: Vec<f64>,
    std_chaz: Vec<f64>,
    influence_surv: Option<Array2<f64>>,
    influence_chaz: Option<Array2<f64>>,
}

fn kernel_unique_times(data: &KernelData<'_>, rows: &CurveRows, entry: bool) -> Vec<f64> {
    let sort2 = &rows.sort2;
    let mut dtime = Vec::new();
    match (entry, data.time1, &rows.sort1) {
        (true, Some(time1), Some(sort1)) => {
            let mut temp = time1[sort1[0]];
            dtime.push(temp);
            let mut j = 1;
            for &i2 in sort2 {
                while j < sort1.len() && time1[sort1[j]] < data.time2[i2] {
                    let i1 = sort1[j];
                    if time1[i1] != temp && data.pos(i1) & 1 == 1 {
                        temp = time1[i1];
                        dtime.push(temp);
                    }
                    j += 1;
                }
                if data.time2[i2] != temp && (data.pos(i2) > 1 || data.status[i2] > 0) {
                    temp = data.time2[i2];
                    dtime.push(temp);
                }
            }
        }
        _ if data.position.is_none() => {
            for &i2 in sort2 {
                let t = data.time2[i2];
                if dtime.last() != Some(&t) {
                    dtime.push(t);
                }
            }
        }
        _ => {
            for &i2 in sort2 {
                if (data.pos(i2) > 1 || data.status[i2] > 0)
                    && dtime.last() != Some(&data.time2[i2])
                {
                    dtime.push(data.time2[i2]);
                }
            }
        }
    }
    dtime
}

fn kernel(data: &KernelData<'_>, rows: &CurveRows, options: KernelOptions) -> CurveFit {
    let nused = rows.sort2.len();
    let sort2 = &rows.sort2;
    let dtime = kernel_unique_times(data, rows, options.entry);
    let ntime = dtime.len();
    let counting = data.time1.is_some();
    let weighted = data.wt.is_some();
    let subtracts_weights = counting || data.cluster.is_some_and(|(_, nid)| nid < nused);
    let exact_weights = data.wt.is_some_and(|wt| {
        subtracts_weights && risk_weight::needs_exact_updates(sort2, wt, counting)
    });

    let mut n_risk = if weighted {
        vec![0.0; ntime]
    } else {
        Vec::new()
    };
    let mut n_event = if weighted {
        vec![0.0; ntime]
    } else {
        Vec::new()
    };
    let mut n_censor = if weighted {
        vec![0.0; ntime]
    } else {
        Vec::new()
    };
    let mut wt_risk = vec![0.0; ntime];
    let mut reverse_risk = options.reverse.then(|| vec![0.0; ntime]);
    let mut wt_event = vec![0.0; ntime];
    let mut wt_censor = vec![0.0; ntime];
    let mut n_enter = (weighted && options.entry && counting).then(|| vec![0.0; ntime]);
    let mut wt_enter = (options.entry && counting).then(|| vec![0.0; ntime]);
    if let Some(wt) = data.wt {
        let mut person1 = nused;
        let mut person2 = nused;
        let mut n1 = 0.0;
        let mut wt1 = 0.0;
        let mut active_weight = (counting && exact_weights).then(risk_weight::RiskWeight::default);
        for k in (0..ntime).rev() {
            let (mut n2, mut n3, mut wt2, mut wt3) = (0.0, 0.0, 0.0, 0.0);
            // Deaths leave before tied censorings. Accumulate the weight at that
            // point directly: subtracting tied deaths from wt1 can erase it.
            let mut censor_risk = wt1;
            let end2 = person2;
            while person2 > 0 {
                let i2 = sort2[person2 - 1];
                if data.time2[i2] < dtime[k] {
                    break;
                }
                let w = wt[i2];
                n1 += 1.0;
                wt1 += w;
                if let Some(sum) = &mut active_weight {
                    sum.add(w);
                }
                if data.status[i2] == 1 {
                    n2 += 1.0;
                    wt2 += w;
                } else {
                    censor_risk += w;
                    if data.pos(i2) & 2 != 0 {
                        n3 += 1.0;
                        wt3 += w;
                    }
                }
                person2 -= 1;
            }
            if let (Some(time1), Some(sort1)) = (data.time1, &rows.sort1) {
                let (mut n4, mut wt4) = (0.0, 0.0);
                while person1 > 0 {
                    let i1 = sort1[person1 - 1];
                    if time1[i1] < dtime[k] {
                        break;
                    }
                    let w = wt[i1];
                    n1 -= 1.0;
                    wt1 -= w;
                    censor_risk -= w;
                    if let Some(sum) = &mut active_weight {
                        sum.add(-w);
                    }
                    if options.entry && data.pos(i1) & 1 != 0 && time1[i1] == dtime[k] {
                        n4 += 1.0;
                        wt4 += w;
                    }
                    person1 -= 1;
                }
                if let (Some(n_enter), Some(wt_enter)) = (&mut n_enter, &mut wt_enter) {
                    n_enter[k] = n4;
                    wt_enter[k] = wt4;
                }
            }
            if let Some(sum) = &mut active_weight {
                wt1 = sum.total();
                // Use the same rounding for both sides of the hazard fraction,
                // including a tied block that exhausts the risk set.
                let mut events = risk_weight::RiskWeight::default();
                let mut censors = risk_weight::RiskWeight::default();
                for &row in &sort2[person2..end2] {
                    if data.status[row] == 1 {
                        events.add(wt[row]);
                    } else if data.pos(row) & 2 != 0 {
                        censors.add(wt[row]);
                    }
                }
                wt2 = events.total();
                wt3 = censors.total();
                if options.reverse {
                    // sort2 puts tied deaths first. The bins can remove even a
                    // dominant death and restore it exactly for the next time.
                    let deaths = &sort2[person2..end2];
                    let tied = deaths
                        .iter()
                        .take_while(|&&row| data.time2[row] == dtime[k] && data.status[row] == 1);
                    for &row in tied.clone() {
                        sum.add(-wt[row]);
                    }
                    censor_risk = sum.total();
                    for &row in tied {
                        sum.add(wt[row]);
                    }
                }
            }
            n_risk[k] = n1;
            n_event[k] = n2;
            n_censor[k] = n3;
            wt_risk[k] = wt1;
            if let Some(risk) = &mut reverse_risk {
                risk[k] = censor_risk;
            }
            wt_event[k] = wt2;
            wt_censor[k] = wt3;
        }
    } else {
        let mut person1 = nused;
        let mut person2 = nused;
        let mut n1 = 0.0;
        let pos = data.position;
        for k in (0..ntime).rev() {
            let (mut n2, mut n3) = (0.0, 0.0);
            let mut censor_risk = n1;
            let tk = dtime[k];
            while person2 > 0 {
                let i2 = sort2[person2 - 1];
                if data.time2[i2] < tk {
                    break;
                }
                n1 += 1.0;
                if data.status[i2] == 1 {
                    n2 += 1.0;
                } else {
                    censor_risk += 1.0;
                    if pos.is_none_or(|p| p[i2] & 2 != 0) {
                        n3 += 1.0;
                    }
                }
                person2 -= 1;
            }
            if let (Some(time1), Some(sort1)) = (data.time1, &rows.sort1) {
                let mut n4 = 0.0;
                while person1 > 0 {
                    let i1 = sort1[person1 - 1];
                    if time1[i1] < tk {
                        break;
                    }
                    n1 -= 1.0;
                    censor_risk -= 1.0;
                    if options.entry && pos.is_none_or(|p| p[i1] & 1 != 0) && time1[i1] == tk {
                        n4 += 1.0;
                    }
                    person1 -= 1;
                }
                if let Some(wt_enter) = &mut wt_enter {
                    wt_enter[k] = n4;
                }
            }
            wt_risk[k] = n1;
            if let Some(risk) = &mut reverse_risk {
                risk[k] = censor_risk;
            }
            wt_event[k] = n2;
            wt_censor[k] = n3;
        }
    }

    let event_terms = |i: usize| -> (f64, f64, f64) {
        if let Some(risk) = &reverse_risk {
            let d0 = if weighted { n_censor[i] } else { wt_censor[i] };
            (d0, wt_censor[i], risk[i])
        } else {
            let d0 = if weighted { n_event[i] } else { wt_event[i] };
            (d0, wt_event[i], wt_risk[i])
        }
    };

    let mut surv = vec![0.0; ntime];
    let mut cumhaz = vec![0.0; ntime];
    let mut std_surv = vec![0.0; ntime];
    let mut std_chaz = vec![0.0; ntime];
    {
        let mut nelson = 0.0;
        let mut km = 1.0;
        let mut v1 = 0.0;
        let mut v2 = 0.0;
        for i in 0..ntime {
            let (d0, d1, nrisk) = event_terms(i);
            match options.ctype {
                HazardType::NelsonAalen => {
                    if d0 > 0.0 && d1 > 0.0 {
                        nelson += d1 / nrisk;
                        v2 += d1 / (nrisk * nrisk);
                    }
                }
                HazardType::FlemingHarrington => {
                    let mut j = 0.0;
                    while j < d0 {
                        let dtemp = nrisk - j * d1 / d0;
                        nelson += d1 / (d0 * dtemp);
                        v2 += d1 / (d0 * dtemp * dtemp);
                        j += 1.0;
                    }
                }
            }
            cumhaz[i] = nelson;
            std_chaz[i] = v2.sqrt();
            match options.stype {
                SurvType::KaplanMeier => {
                    if d0 > 0.0 && d1 > 0.0 {
                        km *= (nrisk - d1) / nrisk;
                        v1 += d1 / (nrisk * (nrisk - d1));
                    }
                    surv[i] = km;
                    std_surv[i] = v1.sqrt();
                }
                SurvType::ExpCumhaz => {
                    surv[i] = (-nelson).exp();
                    std_surv[i] = std_chaz[i];
                }
            }
        }
    }

    let mut influence_surv = None;
    let mut influence_chaz = None;
    let summable = !counting && options.influence == InfluenceRequest::None;
    if summable && data.cluster.is_some_and(|(_, nid)| nid == nused) {
        robust::independent_variance(
            data,
            rows,
            options,
            &dtime,
            event_terms,
            &mut std_surv,
            &mut std_chaz,
        );
    } else if summable
        && !exact_weights
        && data.cluster.is_some_and(|(cluster, nid)| {
            robust::use_cluster_sums(nid, ntime, nused, || {
                let rows = rows
                    .sort2
                    .iter()
                    .map(|&row| (cluster[row], data.weight(row)));
                robust::cluster_concentration(rows, nid)
            })
        })
    {
        robust::cluster_variance(
            data,
            rows,
            options,
            &dtime,
            event_terms,
            &mut std_surv,
            &mut std_chaz,
        );
    } else if let Some((cluster, nid)) = data.cluster {
        let want_surv_matrix =
            options.influence.survival() && options.stype == SurvType::KaplanMeier;
        let want_chaz_matrix = options.influence.cumhaz()
            || (options.influence.survival() && options.stype == SurvType::ExpCumhaz);
        let mut imat1 = want_surv_matrix.then(|| Vec::with_capacity(nid * ntime));
        let mut imat2 = want_chaz_matrix.then(|| Vec::with_capacity(nid * ntime));
        let mut gcount = vec![0i64; nid];
        let mut gwt = vec![0.0; nid];
        let mut cluster_weights = exact_weights.then(|| {
            risk_weight::cluster_weights(
                sort2,
                data.wt.expect("exact_weights requires weights"),
                cluster,
                nid,
                counting,
            )
        });
        let mut inf1 = vec![0.0; nid];
        let mut inf2 = vec![0.0; nid];
        let mut person1 = 0;
        let mut person2 = 0;
        let is_event = |i2: usize| -> bool {
            if options.reverse {
                data.status[i2] == 0 && data.pos(i2) & 2 != 0
            } else {
                data.status[i2] == 1
            }
        };
        let mut change_risk = |i2: usize, enter: bool, gcount: &mut [i64], gwt: &mut [f64]| {
            let g = cluster[i2];
            let w = data.weight(i2);
            let change = if enter { w } else { -w };
            gcount[g] += if enter { 1 } else { -1 };
            if let Some(sum) = cluster_weights.as_mut().and_then(|sums| sums[g].as_mut()) {
                sum.add(change);
                gwt[g] = sum.total();
            } else if !enter && gcount[g] == 0 {
                gwt[g] = 0.0;
            } else {
                gwt[g] += change;
            }
        };
        if !counting {
            for &row in sort2 {
                change_risk(row, true, &mut gcount, &mut gwt);
            }
        }
        let mut km = 1.0;
        let mut v1 = 0.0;
        let mut v2 = 0.0;
        for i in 0..ntime {
            // An entire interval may fall between two output times. Register
            // entries first so its departure removes an active cluster member.
            if let (Some(time1), Some(sort1)) = (data.time1, &rows.sort1) {
                while person1 < nused {
                    let i1 = sort1[person1];
                    if time1[i1] >= dtime[i] {
                        break;
                    }
                    change_risk(i1, true, &mut gcount, &mut gwt);
                    person1 += 1;
                }
            }
            while person2 < nused {
                let row = sort2[person2];
                let gone = data.time2[row] < dtime[i]
                    || (options.reverse && data.time2[row] == dtime[i] && data.status[row] == 1);
                if !gone {
                    break;
                }
                change_risk(row, false, &mut gcount, &mut gwt);
                person2 += 1;
            }
            let (d0, d1, nrisk) = event_terms(i);
            if d0 > 0.0 && d1 > 0.0 {
                let haz = d1 / nrisk;
                let (dn_term, risk_term) =
                    robust::hazard_influence_terms(d0, d1, nrisk, options.ctype);
                if options.stype == SurvType::KaplanMeier {
                    for (value, &weight) in inf1.iter_mut().zip(&gwt) {
                        *value = *value * (1.0 - haz) + weight * km * haz / nrisk;
                    }
                }
                if options.ctype == HazardType::NelsonAalen {
                    for (value, &weight) in inf2.iter_mut().zip(&gwt) {
                        *value -= weight * risk_term;
                    }
                } else {
                    for ((value, &weight), &count) in inf2.iter_mut().zip(&gwt).zip(&gcount) {
                        if count > 0 {
                            *value -= weight * risk_term;
                        }
                    }
                }
                while person2 < nused {
                    let i2 = sort2[person2];
                    if data.time2[i2] > dtime[i] {
                        break;
                    }
                    if is_event(i2) {
                        let g = cluster[i2];
                        let w = data.weight(i2);
                        if options.stype == SurvType::KaplanMeier {
                            inf1[g] -= km * w / nrisk;
                        }
                        inf2[g] += w * dn_term;
                    }
                    change_risk(i2, false, &mut gcount, &mut gwt);
                    person2 += 1;
                }
                km *= 1.0 - haz;
                (v1, v2) = inf1
                    .iter()
                    .zip(&inf2)
                    .fold((0.0, 0.0), |(a, b), (x, y)| (a + x * x, b + y * y));
            }
            match options.stype {
                SurvType::KaplanMeier => {
                    std_surv[i] = v1.sqrt();
                    std_chaz[i] = v2.sqrt();
                }
                SurvType::ExpCumhaz => {
                    std_surv[i] = v2.sqrt();
                    std_chaz[i] = v2.sqrt();
                }
            }
            if let Some(imat1) = &mut imat1 {
                imat1.extend_from_slice(&inf1);
            }
            if let Some(imat2) = &mut imat2 {
                imat2.extend_from_slice(&inf2);
            }
        }
        let column_major = |values: Vec<f64>| {
            Array2::from_shape_vec((nid, ntime).f(), values)
                .expect("one column of nid values per time")
        };
        influence_surv = imat1.map(column_major);
        influence_chaz = imat2.map(column_major);
    }

    CurveFit {
        time: dtime,
        n_risk,
        n_event,
        n_censor,
        n_enter,
        wt_risk,
        wt_event,
        wt_censor,
        wt_enter,
        surv,
        cumhaz,
        std_surv,
        std_chaz,
        influence_surv,
        influence_chaz,
    }
}

pub(crate) fn survflag(start: &[f64], stop: &[f64], id: &[usize], group: &[usize]) -> Vec<u8> {
    let n = stop.len();
    let mut indx: Vec<usize> = (0..n).collect();
    indx.sort_by(|&a, &b| {
        group[a]
            .cmp(&group[b])
            .then_with(|| id[a].cmp(&id[b]))
            .then_with(|| stop[a].total_cmp(&stop[b]))
            .then_with(|| a.cmp(&b))
    });
    let mut flag = vec![0u8; n];
    for (k, &row) in indx.iter().enumerate() {
        let breaks_before = k == 0 || {
            let prev = indx[k - 1];
            id[prev] != id[row] || group[prev] != group[row] || stop[prev] < start[row]
        };
        let breaks_after = k + 1 == n || {
            let next = indx[k + 1];
            id[next] != id[row] || group[next] != group[row] || stop[row] < start[next]
        };
        flag[row] = u8::from(breaks_before) + 2 * u8::from(breaks_after);
    }
    flag
}

pub(crate) fn curve_ranges(strata: Option<&[usize]>, len: usize) -> Vec<std::ops::Range<usize>> {
    match strata {
        Some(counts) => {
            let mut start = 0;
            counts
                .iter()
                .map(|&count| {
                    let range = start..start + count;
                    start += count;
                    range
                })
                .collect()
        }
        None => std::iter::once(0..len).collect(),
    }
}

pub(crate) fn strata_index(strata: Option<&[i32]>, n: usize) -> (Vec<i32>, Vec<usize>) {
    let Some(codes) = strata else {
        return (vec![0], vec![0; n]);
    };
    let mut levels = codes.to_vec();
    levels.sort_unstable();
    levels.dedup();
    let index = codes
        .iter()
        .map(|code| {
            levels
                .binary_search(code)
                .expect("strata code is one of its own levels")
        })
        .collect();
    (levels, index)
}

pub(crate) fn rows_by_curve(x: &[usize], n_curves: usize) -> Vec<Vec<usize>> {
    let mut rows = vec![Vec::new(); n_curves];
    for (i, &curve) in x.iter().enumerate() {
        rows[curve].push(i);
    }
    rows
}

struct CurveInput {
    keep: Option<Vec<usize>>,
    rows: CurveRows,
}

fn curve_inputs(
    x: Option<&[usize]>,
    n: usize,
    n_curves: usize,
    start: Option<&[f64]>,
    time: &[f64],
    status: &[i32],
    reverse: bool,
) -> Vec<CurveInput> {
    let Some(x) = x else {
        let sort1 = start.map(sorted_indices_by);
        let sort2 = if reverse {
            let mut sort2: Vec<usize> = (0..n).collect();
            sort2.sort_by(|&a, &b| {
                time[a]
                    .partial_cmp(&time[b])
                    .expect("validated times contain no NaNs")
                    .then_with(|| status[b].cmp(&status[a]))
            });
            sort2
        } else {
            sorted_indices_by(time)
        };
        return vec![CurveInput {
            keep: None,
            rows: CurveRows { sort1, sort2 },
        }];
    };
    let buckets = rows_by_curve(x, n_curves);
    let single = n_curves == 1;
    let prepare = |keep: Vec<usize>| {
        let sort1 = start.map(|start| ordered_subset(&keep, start, single));
        let sort2 = if reverse {
            let mut sort2 = keep.clone();
            sort2.sort_by(|&a, &b| {
                time[a]
                    .partial_cmp(&time[b])
                    .expect("validated times contain no NaNs")
                    .then_with(|| status[b].cmp(&status[a]))
            });
            sort2
        } else {
            ordered_subset(&keep, time, single)
        };
        CurveInput {
            keep: Some(keep),
            rows: CurveRows { sort1, sort2 },
        }
    };
    // Small stratified fits cannot repay dispatching their row sorts to workers.
    // Match the threshold used when fitting the prepared curves below.
    if single || x.len() <= PARALLEL_THRESHOLD_LARGE {
        buckets.into_iter().map(prepare).collect()
    } else {
        buckets.into_par_iter().map(prepare).collect()
    }
}

fn count_unique(values: impl Iterator<Item = usize>) -> usize {
    let mut seen: Vec<usize> = values.collect();
    seen.sort_unstable();
    seen.dedup();
    seen.len()
}

fn has_nonunit_weights(weights: &[f64]) -> bool {
    let n = weights.iter().filter(|&&weight| weight != 1.0).count();
    if n == 0 {
        return false;
    }
    let n = n as f64;
    let tolerance = f64::EPSILON.sqrt();
    let scale: f64 = weights
        .iter()
        .filter(|&&weight| weight != 1.0)
        .map(|weight| weight.abs() / n)
        .sum();
    let scale = if scale.is_finite() && scale > tolerance {
        scale
    } else {
        1.0
    };
    let difference: f64 = weights
        .iter()
        .filter(|&&weight| weight != 1.0)
        .map(|weight| ((weight - 1.0).abs() / scale) / n)
        .sum();
    difference.is_nan() || difference > tolerance
}

/// A common power of two preserves the relative weights exactly. Keep the
/// original units for broadly spread weights if scaling would underflow their
/// squared risk totals after larger subjects leave.
fn curve_weight_scale(rows: Option<&[usize]>, weights: &[f64]) -> f64 {
    let (count, largest) = match rows {
        Some(rows) => (
            rows.len(),
            rows.iter().map(|&row| weights[row]).fold(0.0, f64::max),
        ),
        None => (weights.len(), weights.iter().copied().fold(0.0, f64::max)),
    };
    let n = count as f64;
    // A tied hazard variance can multiply a squared risk total by n.
    let largest_safe = (f64::MAX / n).sqrt() / n;
    let smallest_safe = f64::MIN_POSITIVE.sqrt();
    if largest == 0.0 || (smallest_safe..=largest_safe).contains(&largest) {
        return 1.0;
    }
    let smallest = match rows {
        Some(rows) => rows
            .iter()
            .map(|&row| weights[row])
            .filter(|&weight| weight > 0.0)
            .fold(f64::INFINITY, f64::min),
        None => weights
            .iter()
            .copied()
            .filter(|&weight| weight > 0.0)
            .fold(f64::INFINITY, f64::min),
    };
    // Pick the largest power of two that keeps the smallest squared risk normal.
    // Dividing subnormal inputs by MIN_POSITIVE yields at least 2^-52.
    let limit = largest.max(f64::MIN_POSITIVE).min(smallest / smallest_safe);
    let scale = f64::from_bits(limit.to_bits() & (0x7ff_u64 << 52));
    if scale > 0.0 && largest / scale <= largest_safe {
        scale
    } else {
        1.0
    }
}

pub fn survfitkm(
    data: &SurvfitKMData,
    options: &SurvfitKMOptions,
) -> SurvivalResult<SurvfitKMResult> {
    fit_with_counts(data, options, false)
}

/// Derived estimators need separate counts for any weight other than one.
/// The public KM result follows R's tolerance for near-unit weights.
pub(super) fn fit_with_counts(
    data: &SurvfitKMData,
    options: &SurvfitKMOptions,
    require_counts: bool,
) -> SurvivalResult<SurvfitKMResult> {
    data.validate()?;
    fit_with_counts_validated(data, options, require_counts)
}

fn fit_with_counts_validated(
    data: &SurvfitKMData,
    options: &SurvfitKMOptions,
    require_counts: bool,
) -> SurvivalResult<SurvfitKMResult> {
    validate_conf_int(options.conf_int)?;
    let n_all = data.n();
    let counting = data.start.is_some();
    let (start_cow, time_cow) = if options.timefix {
        aeq_counting_cow(data.start.as_deref(), &data.time)?
    } else {
        (
            data.start.as_deref().map(Cow::Borrowed),
            Cow::Borrowed(data.time.as_slice()),
        )
    };
    let start = start_cow.as_deref();
    let time = time_cow.as_ref();

    let t0 = match options.start_time {
        Some(start_time) => {
            if start_time.is_nan() {
                return Err(SurvivalError::invalid_input(
                    "start.time must be a single numeric value",
                ));
            }
            start_time
        }
        None => start
            .into_iter()
            .flatten()
            .chain(time)
            .fold(0.0_f64, |acc, &t| acc.min(t)),
    };
    let rows = options.start_time.and_then(|_| {
        let kept: Vec<_> = (0..n_all).filter(|&i| time[i] >= t0).collect();
        (kept.len() < n_all).then_some(kept)
    });
    let n = rows.as_ref().map_or(n_all, Vec::len);
    if n == 0 {
        return Err(SurvivalError::invalid_input(
            "all observations removed by start.time",
        ));
    }
    let rows = rows.as_deref();
    let time = retained_rows(time, rows);
    let start = start.map(|s| retained_rows(s, rows));
    let status = retained_rows(&data.status, rows);
    let mut weights: Option<Cow<'_, [f64]>> =
        data.weights.as_deref().map(|w| retained_rows(w, rows));
    let (strata_levels, curve_of_buf);
    let x: Option<Cow<'_, [usize]>> = if data.strata.is_some() {
        let (levels, curve_of) = strata_index(data.strata.as_deref(), n_all);
        strata_levels = levels;
        curve_of_buf = curve_of;
        Some(retained_rows(&curve_of_buf, rows))
    } else {
        strata_levels = vec![0];
        None
    };

    let ids = data
        .id
        .as_deref()
        .map(|id| first_appearance_codes(&retained_rows(id, rows)));
    let mut influence = options.influence;
    let entry = options.entry && ids.is_some() && counting;
    if options.robust == Some(true) && counting && ids.is_none() && data.cluster.is_none() {
        return Err(SurvivalError::invalid_input(
            "id or cluster option required",
        ));
    }
    let robust = options.se_fit
        && options.robust.unwrap_or_else(|| {
            influence != InfluenceRequest::None
                || data.cluster.is_some()
                || weights
                    .as_deref()
                    .is_some_and(|w| w.iter().any(|w| *w != w.floor()))
                || ids.as_ref().is_some_and(|(codes, labels)| {
                    let mut seen = vec![false; labels.len()];
                    codes
                        .iter()
                        .zip(status.iter())
                        .any(|(&id, &event)| event == 1 && std::mem::replace(&mut seen[id], true))
                })
        });
    let cluster_data;
    let cluster = if !robust {
        influence = InfluenceRequest::None;
        None
    } else if let Some(source) = &data.cluster {
        cluster_data = first_appearance_codes(&retained_rows(source, rows));
        Some(&cluster_data)
    } else if ids.is_some() {
        ids.as_ref()
    } else {
        cluster_data = ((0..n).collect(), (1..=n as i64).collect());
        Some(&cluster_data)
    };
    let position: Option<Vec<u8>> = match (&start, &ids) {
        (Some(start), Some((codes, _))) => {
            let default_group;
            let group = match &x {
                Some(x) => x.as_ref(),
                None => {
                    default_group = vec![0usize; n];
                    &default_group
                }
            };
            Some(survflag(start, &time, codes, group))
        }
        _ => None,
    };

    let kernel_options = KernelOptions {
        stype: options.stype,
        ctype: options.ctype,
        influence,
        reverse: options.reverse,
        entry,
    };
    let n_curves = strata_levels.len();
    let inputs = curve_inputs(
        x.as_deref(),
        n,
        n_curves,
        start.as_deref(),
        &time,
        &status,
        options.reverse,
    );
    let n_used: Vec<usize> = inputs
        .iter()
        .map(|input| input.keep.as_ref().map_or(n, Vec::len))
        .collect();
    let mut n_id = ids.as_ref().map(|_| vec![0usize; n_curves]);
    let mut ctemp: Cow<'_, [usize]> = match cluster {
        Some((codes, _)) if n_curves == 1 => Cow::Borrowed(codes),
        Some(_) => Cow::Owned(vec![0; n]),
        None => Cow::Borrowed(&[]),
    };
    let mut renumbering = cluster
        .filter(|_| n_curves > 1)
        .map(|(_, labels)| SubsetRenumbering::new(labels.len()));
    let addcounts = weights.as_deref().is_some_and(|w| {
        if require_counts {
            w.iter().any(|&weight| weight != 1.0)
        } else {
            has_nonunit_weights(w)
        }
    });
    let mut weight_scales = Vec::new();
    let mut curves = Vec::with_capacity(n_curves);
    for (curve, CurveInput { keep, rows }) in inputs.into_iter().enumerate() {
        let curve_n = keep.as_ref().map_or(n, Vec::len);
        if curve_n == 0 {
            continue;
        }
        if let Some(weights) = &mut weights {
            let scale = curve_weight_scale(keep.as_deref(), weights);
            if scale != 1.0 {
                weight_scales.resize(n_curves, 1.0);
                weight_scales[curve] = scale;
                let weights = weights.to_mut();
                match &keep {
                    Some(keep) => {
                        for &row in keep {
                            weights[row] /= scale;
                        }
                    }
                    None => {
                        for weight in weights.iter_mut() {
                            *weight /= scale;
                        }
                    }
                }
            }
        }
        if let (Some(n_id), Some((codes, labels))) = (&mut n_id, &ids) {
            n_id[curve] = if n_curves == 1 {
                labels.len()
            } else {
                let keep = keep.as_deref().expect("multi-curve input has row indices");
                count_unique(keep.iter().map(|&i| codes[i]))
            };
        }
        let curve_clusters = match (cluster, &mut renumbering) {
            (Some((codes, labels)), Some(renumbering)) => {
                let keep = keep.as_deref().expect("multi-curve input has row indices");
                let (renumbered, unique) = renumbering.renumber(keep.iter().map(|&i| codes[i]));
                let ctemp = ctemp.to_mut();
                for (&i, code) in keep.iter().zip(renumbered) {
                    ctemp[i] = code;
                }
                Some(Cow::Owned(select_items(labels, &unique)))
            }
            (Some((_, labels)), None) => Some(Cow::Borrowed(labels.as_slice())),
            (None, _) => None,
        };
        curves.push((curve, rows, curve_clusters));
    }
    // A curve's kernel reads only its own rows of `ctemp`, so the curves are fitted in
    // parallel once every curve's clusters are numbered (unless the fit is too small to
    // repay waking the threads).
    let fit_curve = |(curve, rows, curve_clusters): (usize, CurveRows, Option<Cow<'_, [i64]>>)| {
        let kernel_data = KernelData {
            time1: start.as_deref(),
            time2: &time,
            status: &status,
            wt: weights.as_deref(),
            position: position.as_deref(),
            cluster: curve_clusters
                .as_ref()
                .map(|names| (ctemp.as_ref(), names.len())),
        };
        let fit = kernel(&kernel_data, &rows, kernel_options);
        (
            curve,
            fit,
            curve_clusters
                .filter(|_| influence != InfluenceRequest::None)
                .map(Cow::into_owned)
                .unwrap_or_default(),
        )
    };
    let parallel = curves.len() > 1 && n > PARALLEL_THRESHOLD_LARGE;
    let fits: Vec<(usize, CurveFit, Vec<i64>)> = if parallel {
        curves.into_par_iter().map(fit_curve).collect()
    } else {
        curves.into_iter().map(fit_curve).collect()
    };

    let adjust_fit = |curve: usize,
                      fit: &mut CurveFit,
                      curve_clusters: Vec<i64>,
                      std_low: &mut Option<Vec<f64>>,
                      influence_surv: &mut Option<Vec<SurvfitInfluence>>,
                      influence_chaz: &mut Option<Vec<SurvfitInfluence>>| {
        let scale = weight_scales.get(curve).copied().unwrap_or(1.0);
        if scale != 1.0 && !robust {
            // Model variances are inversely proportional to case weight.
            let root_scale = scale.sqrt();
            for se in fit.std_surv.iter_mut().chain(&mut fit.std_chaz) {
                *se /= root_scale;
            }
        }
        if let Some(lower) = std_low {
            match options.conf_lower {
                ConfLower::Peto => {
                    let root_scale = scale.sqrt();
                    lower.extend(
                        fit.surv
                            .iter()
                            .zip(&fit.wt_risk)
                            .map(|(s, n)| ((1.0 - s) / n).sqrt() / root_scale),
                    );
                }
                ConfLower::Modified => {
                    let mut lag = f64::NAN;
                    for i in 0..fit.time.len() {
                        if i == 0 || fit.wt_event[i] > 0.0 {
                            lag = fit.wt_risk[i];
                        }
                        lower.push(fit.std_surv[i] * (lag / fit.wt_risk[i]).sqrt());
                    }
                }
                ConfLower::Usual => unreachable!(),
            }
        }
        if scale != 1.0 {
            for count in fit
                .wt_risk
                .iter_mut()
                .chain(&mut fit.wt_event)
                .chain(&mut fit.wt_censor)
                .chain(fit.wt_enter.iter_mut().flatten())
            {
                *count *= scale;
            }
        }
        let (surv_matrix, chaz_matrix) =
            match (fit.influence_surv.take(), fit.influence_chaz.take()) {
                (None, Some(chaz)) if influence.survival() => {
                    let (mut surv, chaz) = if influence.cumhaz() {
                        (chaz.clone(), Some(chaz))
                    } else {
                        (chaz, None)
                    };
                    for (mut column, &s) in surv.columns_mut().into_iter().zip(&fit.surv) {
                        column *= -s;
                    }
                    (Some(surv), chaz)
                }
                matrices => matrices,
            };
        for (list, matrix) in [(influence_surv, surv_matrix), (influence_chaz, chaz_matrix)] {
            if let (Some(list), Some(matrix)) = (list, matrix) {
                list.push(SurvfitInfluence {
                    cluster: curve_clusters.clone(),
                    values: Arc::new(matrix),
                });
            }
        }
    };

    let total: usize = fits.iter().map(|(_, fit, _)| fit.time.len()).sum();
    let mut influence_surv = influence.survival().then(Vec::new);
    let mut influence_chaz = influence.cumhaz().then(Vec::new);
    let mut std_low = (options.se_fit
        && options.conf_type != ConfType::None
        && options.conf_lower != ConfLower::Usual)
        .then(|| Vec::with_capacity(total));
    let logse = cluster.is_none() || options.ctype == HazardType::FlemingHarrington;
    let mut result = if fits.len() == 1 {
        let (curve, mut fit, curve_clusters) = fits.into_iter().next().unwrap();
        adjust_fit(
            curve,
            &mut fit,
            curve_clusters,
            &mut std_low,
            &mut influence_surv,
            &mut influence_chaz,
        );
        let fit_len = fit.time.len();
        let counts = addcounts.then_some(SurvfitCounts {
            n_risk: fit.n_risk,
            n_event: fit.n_event,
            n_censor: fit.n_censor,
            n_enter: if entry { fit.n_enter } else { None },
        });
        SurvfitKMResult {
            n: n_used,
            time: fit.time,
            n_risk: fit.wt_risk,
            n_event: fit.wt_event,
            n_censor: fit.wt_censor,
            n_enter: if entry { fit.wt_enter } else { None },
            counts,
            surv: fit.surv,
            std_err: options.se_fit.then_some(fit.std_surv),
            cumhaz: fit.cumhaz,
            std_chaz: options.se_fit.then_some(fit.std_chaz),
            lower: None,
            upper: None,
            strata: (n_curves > 1).then(|| vec![fit_len]),
            strata_codes: (n_curves > 1).then(|| vec![strata_levels[curve]]),
            n_id,
            logse,
            conf_int: options.conf_int,
            conf_type: options.conf_type.as_str().to_string(),
            conf_lower: options.conf_lower.as_str().to_string(),
            type_: if counting { "counting" } else { "right" }.to_string(),
            t0,
            influence_surv,
            influence_chaz,
        }
    } else {
        let mut result = SurvfitKMResult {
            n: n_used,
            time: Vec::with_capacity(total),
            n_risk: Vec::with_capacity(total),
            n_event: Vec::with_capacity(total),
            n_censor: Vec::with_capacity(total),
            n_enter: entry.then(|| Vec::with_capacity(total)),
            counts: None,
            surv: Vec::with_capacity(total),
            std_err: options.se_fit.then(|| Vec::with_capacity(total)),
            cumhaz: Vec::with_capacity(total),
            std_chaz: options.se_fit.then(|| Vec::with_capacity(total)),
            lower: None,
            upper: None,
            strata: None,
            strata_codes: None,
            n_id,
            logse,
            conf_int: options.conf_int,
            conf_type: options.conf_type.as_str().to_string(),
            conf_lower: options.conf_lower.as_str().to_string(),
            type_: if counting { "counting" } else { "right" }.to_string(),
            t0,
            influence_surv: None,
            influence_chaz: None,
        };
        let mut counts = addcounts.then(|| SurvfitCounts {
            n_risk: Vec::with_capacity(total),
            n_event: Vec::with_capacity(total),
            n_censor: Vec::with_capacity(total),
            n_enter: entry.then(|| Vec::with_capacity(total)),
        });
        let mut strata_rows = Vec::with_capacity(fits.len());
        let mut strata_codes = Vec::with_capacity(fits.len());
        for (curve, mut fit, curve_clusters) in fits {
            adjust_fit(
                curve,
                &mut fit,
                curve_clusters,
                &mut std_low,
                &mut influence_surv,
                &mut influence_chaz,
            );
            strata_rows.push(fit.time.len());
            strata_codes.push(strata_levels[curve]);
            result.time.extend_from_slice(&fit.time);
            result.n_risk.extend_from_slice(&fit.wt_risk);
            result.n_event.extend_from_slice(&fit.wt_event);
            result.n_censor.extend_from_slice(&fit.wt_censor);
            if let (Some(n_enter), Some(wt_enter)) = (&mut result.n_enter, &fit.wt_enter) {
                n_enter.extend_from_slice(wt_enter);
            }
            if let Some(counts) = &mut counts {
                counts.n_risk.extend_from_slice(&fit.n_risk);
                counts.n_event.extend_from_slice(&fit.n_event);
                counts.n_censor.extend_from_slice(&fit.n_censor);
                if let (Some(n_enter), Some(fit_enter)) = (&mut counts.n_enter, &fit.n_enter) {
                    n_enter.extend_from_slice(fit_enter);
                }
            }
            result.surv.extend_from_slice(&fit.surv);
            result.cumhaz.extend_from_slice(&fit.cumhaz);
            if let Some(std_err) = &mut result.std_err {
                std_err.extend_from_slice(&fit.std_surv);
            }
            if let Some(std_chaz) = &mut result.std_chaz {
                std_chaz.extend_from_slice(&fit.std_chaz);
            }
        }
        result.counts = counts;
        if n_curves > 1 {
            result.strata = Some(strata_rows);
            result.strata_codes = Some(strata_codes);
        }
        result.influence_surv = influence_surv;
        result.influence_chaz = influence_chaz;
        result
    };

    if options.se_fit && options.conf_type != ConfType::None {
        let std_err = result.std_err.as_deref().expect("se.fit keeps std.err");
        let bands = survfit_confint(
            &result.surv,
            std_err,
            result.logse,
            options.conf_type,
            options.conf_int,
            std_low.as_deref(),
            true,
        )?;
        result.lower = Some(bands.lower);
        result.upper = Some(bands.upper);
    }
    Ok(result)
}

#[doc = " Python binding of [`survfitkm`]; the keyword arguments mirror"]
#[doc = " `survfit.formula` and `survfitKM`."]
#[cfg(feature = "python")]
#[pyfunction(name = "survfitkm")]
#[pyo3(signature = (time, status, start=None, weights=None, strata=None, id=None, cluster=None, stype=1, ctype=1, se_fit=true, conf_int=0.95, conf_type="log", conf_lower="usual", start_time=None, robust=None, influence=0, entry=false, timefix=true, reverse=false))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn survfitkm_py(
    py: Python<'_>,
    time: FloatVec,
    status: IntVec,
    start: Option<FloatVec>,
    weights: Option<FloatVec>,
    strata: Option<IntVec>,
    id: Option<Vec<i64>>,
    cluster: Option<Vec<i64>>,
    stype: i32,
    ctype: i32,
    se_fit: bool,
    conf_int: f64,
    conf_type: &str,
    conf_lower: &str,
    start_time: Option<f64>,
    robust: Option<bool>,
    influence: i32,
    entry: bool,
    timefix: bool,
    reverse: bool,
) -> PyResult<SurvfitKMResult> {
    let data = SurvfitKMData::try_new(
        start.map(FloatVec::into_inner),
        time.into_inner(),
        status.into_inner(),
        weights.map(FloatVec::into_inner),
        strata.map(IntVec::into_inner),
        id,
        cluster,
    )?;
    let options = SurvfitKMOptions {
        stype: SurvType::from_code(stype)?,
        ctype: HazardType::from_code(ctype)?,
        se_fit,
        conf_int,
        conf_type: ConfType::parse(conf_type)?,
        conf_lower: ConfLower::parse(conf_lower)?,
        start_time,
        robust,
        influence: InfluenceRequest::from_code(influence)?,
        entry,
        timefix,
        reverse,
    };
    Ok(py.detach(|| fit_with_counts_validated(&data, &options, false))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_vec_approx(actual: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(actual.len(), expected.len());
        for (idx, (&left, &right)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (left - right).abs() <= tol,
                "index {idx}: actual {left} differs from expected {right}"
            );
        }
    }

    #[test]
    fn count_table_uses_r_relative_weight_comparison() {
        assert!(!has_nonunit_weights(&[1.0; 8]));
        assert!(!has_nonunit_weights(&[1.0 + 1e-10; 8]));
        assert!(has_nonunit_weights(&[1.0, 1.0, 1.0, 1.0, 1.0 + 2e-8]));
        assert!(!has_nonunit_weights(&[1.0, 1.0 + 1e-8]));
        assert!(has_nonunit_weights(&[0.0, 1.0]));
        assert!(has_nonunit_weights(&[2.0; 8]));
        assert!(has_nonunit_weights(&[f64::MAX; 8]));
    }

    fn fit(data: SurvfitKMData, options: SurvfitKMOptions) -> SurvfitKMResult {
        survfitkm(&data, &options).expect("survfitkm should succeed")
    }

    #[test]
    fn matches_r_aml_maintained() {
        let time = vec![
            9.0, 13.0, 13.0, 18.0, 23.0, 28.0, 31.0, 34.0, 45.0, 48.0, 161.0,
        ];
        let status = vec![1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0];
        let result = fit(
            SurvfitKMData::right_censored(time, status).unwrap(),
            SurvfitKMOptions::default(),
        );
        assert_eq!(result.n, vec![11]);
        assert_eq!(
            result.time,
            vec![9.0, 13.0, 18.0, 23.0, 28.0, 31.0, 34.0, 45.0, 48.0, 161.0]
        );
        assert_eq!(
            result.n_risk,
            vec![11.0, 10.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
        );
        assert_vec_approx(
            &result.surv[..6],
            &[
                0.909090909090909,
                0.818181818181818,
                0.715909090909091,
                0.613636363636364,
                0.613636363636364,
                0.490909090909091,
            ],
            1e-12,
        );
        assert!(result.logse);
        assert_vec_approx(
            &result.std_err.as_ref().unwrap()[..3],
            &[0.0953462589245592, 0.14213381090374, 0.195087577921207],
            1e-12,
        );
        assert_vec_approx(
            &result.lower.as_ref().unwrap()[..2],
            &[0.754133845081525, 0.619248987399364],
            1e-12,
        );
        assert_eq!(result.upper.as_ref().unwrap()[0], 1.0);
        assert!(result.strata.is_none());
        assert!(result.counts.is_none());
        assert_eq!(result.type_, "right");
    }

    #[test]
    fn robust_cluster_variance_matches_r() {
        let data = SurvfitKMData::try_new(
            None,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![1, 1, 0, 1, 0, 1],
            None,
            None,
            None,
            Some(vec![1, 1, 2, 2, 3, 3]),
        )
        .unwrap();
        let result = fit(data, SurvfitKMOptions::default());
        assert!(!result.logse);
        assert_vec_approx(
            result.std_err.as_ref().unwrap(),
            &[0.1360828, 0.2721655, 0.2721655, 0.2771598, 0.2771598, 0.0],
            1e-6,
        );
        assert_vec_approx(
            result.std_chaz.as_ref().unwrap(),
            &[
                0.1360828, 0.3320419, 0.3320419, 0.4571841, 0.4571841, 0.4571841,
            ],
            1e-6,
        );
    }

    #[test]
    fn robust_variance_follows_r_default_rule() {
        let data = SurvfitKMData::try_new(
            None,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![1, 1, 0, 1, 0, 1],
            Some(vec![1.0, 2.0, 1.0, 1.0, 1.0, 1.0]),
            None,
            None,
            None,
        )
        .unwrap();
        let integer = fit(data.clone(), SurvfitKMOptions::default());
        assert!(integer.logse);
        assert!(integer.counts.is_some());
        let mut half = data.clone();
        half.weights = Some(vec![1.0, 2.0, 1.0, 1.0, 1.0, 0.5]);
        assert!(!fit(half, SurvfitKMOptions::default()).logse);
        let mut repeated = data.clone();
        repeated.id = Some(vec![1, 1, 2, 2, 3, 3]);
        assert!(!fit(repeated, SurvfitKMOptions::default()).logse);
        let mut forced = data;
        forced.cluster = Some(vec![1, 1, 2, 2, 3, 3]);
        let plain = fit(
            forced,
            SurvfitKMOptions {
                robust: Some(false),
                ..Default::default()
            },
        );
        assert!(plain.logse);
    }

    #[test]
    fn counting_data_with_id_matches_r() {
        let data = SurvfitKMData::try_new(
            Some(vec![0.0, 2.0, 0.0, 3.0, 0.0, 4.0]),
            vec![2.0, 5.0, 3.0, 6.0, 4.0, 7.0],
            vec![0, 1, 1, 0, 0, 1],
            None,
            None,
            Some(vec![1, 1, 2, 2, 3, 3]),
            None,
        )
        .unwrap();
        let result = fit(data, SurvfitKMOptions::default());
        assert_eq!(result.type_, "counting");
        assert_eq!(result.time, vec![3.0, 5.0, 6.0, 7.0]);
        assert_eq!(result.n_risk, vec![3.0, 3.0, 2.0, 1.0]);
        assert_eq!(result.n_censor, vec![0.0, 0.0, 1.0, 0.0]);
        assert_vec_approx(&result.surv, &[2.0 / 3.0, 4.0 / 9.0, 4.0 / 9.0, 0.0], 1e-12);
        assert_eq!(result.n_id, Some(vec![3]));
        assert!(result.logse);
    }

    #[test]
    fn entry_counts_match_r() {
        let data = SurvfitKMData::try_new(
            Some(vec![0.0, 2.0, 1.0, 3.0, 0.0, 4.0, 2.0]),
            vec![2.0, 5.0, 3.0, 6.0, 4.0, 7.0, 9.0],
            vec![0, 1, 1, 0, 0, 1, 1],
            None,
            None,
            Some(vec![1, 1, 2, 2, 3, 3, 4]),
            None,
        )
        .unwrap();
        let result = fit(
            data,
            SurvfitKMOptions {
                entry: true,
                influence: InfluenceRequest::Survival,
                ..Default::default()
            },
        );
        assert_eq!(result.time, vec![0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 9.0]);
        assert_eq!(result.n_risk, vec![0.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0]);
        assert_eq!(result.n_event, vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]);
        assert_eq!(
            result.n_censor,
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(
            result.n_enter,
            Some(vec![2.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        );
        assert_vec_approx(
            &result.surv,
            &[1.0, 1.0, 1.0, 0.75, 0.5625, 0.5625, 0.28125, 0.0],
            1e-12,
        );
        assert_eq!(result.n_id, Some(vec![4]));
        assert!(!result.logse);
        let influence = &result.influence_surv.as_ref().unwrap()[0];
        assert_eq!(influence.cluster, vec![1, 2, 3, 4]);
        assert_eq!(influence.values.dim(), (4, 8));
        assert!(influence.values.t().is_standard_layout(), "column-major");
        assert_vec_approx(
            &influence.values.row(0).to_vec(),
            &[0.0, 0.0, 0.0, 0.0625, -0.09375, -0.09375, -0.046875, 0.0],
            1e-12,
        );
        assert_vec_approx(
            &influence.values.row(1).to_vec(),
            &[0.0, 0.0, 0.0, -0.1875, -0.09375, -0.09375, -0.046875, 0.0],
            1e-12,
        );
        assert_vec_approx(
            &influence.values.row(3).to_vec(),
            &[0.0, 0.0, 0.0, 0.0625, 0.09375, 0.09375, 0.1875, 0.0],
            1e-12,
        );
    }

    #[test]
    fn strata_are_stacked_in_level_order() {
        let data = SurvfitKMData::try_new(
            None,
            vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
            vec![1, 0, 0, 1, 1, 1, 0, 0],
            None,
            Some(vec![4, 2, 4, 2, 4, 2, 4, 2]),
            None,
            None,
        )
        .unwrap();
        let result = fit(data.clone(), SurvfitKMOptions::default());
        assert_eq!(result.strata, Some(vec![4, 4]));
        assert_eq!(result.strata_codes, Some(vec![2, 4]));
        assert_eq!(result.n, vec![4, 4]);
        let ranges = result.curve_ranges();
        assert_eq!(ranges, vec![0..4, 4..8]);
        let mut own = data;
        own.strata = None;
        own.time = vec![1.5, 2.5, 3.5, 4.5];
        own.status = vec![0, 1, 1, 0];
        let single = fit(own, SurvfitKMOptions::default());
        assert_eq!(&result.time[0..4], single.time.as_slice());
        assert_eq!(&result.surv[0..4], single.surv.as_slice());
    }

    #[test]
    fn stratified_fits_match_separate_curves_across_parallel_threshold() {
        let bits = |values: &[f64]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        for n in [12, PARALLEL_THRESHOLD_LARGE, PARALLEL_THRESHOLD_LARGE + 1] {
            let time: Vec<f64> = (0..n)
                .map(|i| 1.0 + ((i * 37) % (n / 6).max(2)) as f64)
                .collect();
            let status: Vec<i32> = (0..n).map(|i| i32::from(i % 4 != 0)).collect();
            let weights: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64).collect();
            let strata: Vec<i32> = (0..n).map(|i| [7, -2, 11][i % 3]).collect();
            for counting in [false, true] {
                let start = counting.then(|| time.iter().map(|time| time - 1.0).collect());
                let data = SurvfitKMData::try_new(
                    start,
                    time.clone(),
                    status.clone(),
                    Some(weights.clone()),
                    Some(strata.clone()),
                    None,
                    None,
                )
                .unwrap();
                for reverse in [false, true] {
                    for ctype in [HazardType::NelsonAalen, HazardType::FlemingHarrington] {
                        let options = SurvfitKMOptions {
                            reverse,
                            ctype,
                            timefix: false,
                            ..Default::default()
                        };
                        let grouped = survfitkm(&data, &options).unwrap();
                        for (curve, code) in [-2, 7, 11].into_iter().enumerate() {
                            let rows: Vec<usize> = (0..n).filter(|&i| strata[i] == code).collect();
                            let pick = |values: &[f64]| select_items(values, &rows);
                            let alone = SurvfitKMData::try_new(
                                data.start.as_deref().map(pick),
                                pick(&time),
                                select_items(&status, &rows),
                                Some(pick(&weights)),
                                None,
                                None,
                                None,
                            )
                            .unwrap();
                            let expected = survfitkm(&alone, &options).unwrap();
                            let actual = grouped.select_curves(&[curve]).unwrap();
                            assert_eq!(actual.n, expected.n);
                            for (actual, expected) in [
                                (&actual.time, &expected.time),
                                (&actual.n_risk, &expected.n_risk),
                                (&actual.n_event, &expected.n_event),
                                (&actual.n_censor, &expected.n_censor),
                                (&actual.surv, &expected.surv),
                                (&actual.cumhaz, &expected.cumhaz),
                                (
                                    actual.std_err.as_ref().unwrap(),
                                    expected.std_err.as_ref().unwrap(),
                                ),
                                (
                                    actual.std_chaz.as_ref().unwrap(),
                                    expected.std_chaz.as_ref().unwrap(),
                                ),
                                (
                                    actual.lower.as_ref().unwrap(),
                                    expected.lower.as_ref().unwrap(),
                                ),
                                (
                                    actual.upper.as_ref().unwrap(),
                                    expected.upper.as_ref().unwrap(),
                                ),
                            ] {
                                assert_eq!(bits(actual), bits(expected));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn from_stacked_checks_the_curves() {
        let base = StackedCurves::new(
            vec![1.0, 2.0, 1.0, 3.0],
            vec![2.0, 1.0, 4.0, 2.0],
            vec![1.0; 4],
            vec![0.5, 0.25, 0.75, 0.5],
            Some(vec![2, 2]),
            vec![2, 4],
        );
        let fit = SurvfitKMResult::from_stacked(base.clone()).unwrap();
        assert_eq!(fit.curve_ranges(), vec![0..2, 2..4]);
        assert_eq!(fit.n, vec![2, 4]);
        assert_eq!(fit.strata_codes, Some(vec![0, 1]));
        assert_eq!(fit.n_censor, vec![0.0; 4]);
        let log = f64::ln;
        assert_vec_approx(
            &fit.cumhaz,
            &[log(2.0), log(4.0), -log(0.75), log(2.0)],
            1e-15,
        );

        let bad_sizes = StackedCurves {
            strata: Some(vec![3, 2]),
            ..base.clone()
        };
        assert!(SurvfitKMResult::from_stacked(bad_sizes).is_err());
        let one_limit = StackedCurves {
            lower: Some(vec![0.1; 4]),
            ..base.clone()
        };
        assert!(SurvfitKMResult::from_stacked(one_limit).is_err());
        let short_se = StackedCurves {
            std_err: Some(vec![0.1; 3]),
            ..base.clone()
        };
        assert!(SurvfitKMResult::from_stacked(short_se).is_err());
        let decreasing = StackedCurves {
            strata: None,
            n: vec![4],
            ..base.clone()
        };
        assert!(
            SurvfitKMResult::from_stacked(decreasing)
                .unwrap_err()
                .to_string()
                .contains("non-decreasing")
        );
        let wrong_n = StackedCurves { n: vec![4], ..base };
        assert!(SurvfitKMResult::from_stacked(wrong_n).is_err());
    }

    #[test]
    fn curve_columns_split_into_one_curve_set_per_column() {
        let shared = StackedCurves {
            n_censor: Some(vec![0.0, 1.0, 0.0]),
            logse: false,
            ..StackedCurves::new(
                vec![1.0, 2.0, 4.0],
                vec![5.0, 4.0, 2.0],
                vec![1.0, 0.0, 1.0],
                Vec::new(),
                None,
                vec![5],
            )
        };
        let matrix = |offset: f64| {
            Array2::from_shape_fn((3, 2), |(t, j)| offset + (t * 2 + j) as f64 / 10.0)
        };
        let columns = CurveColumns {
            surv: matrix(0.0),
            std_err: Some(matrix(1.0)),
            cumhaz: None,
            std_chaz: Some(matrix(2.0)),
            lower: Some(matrix(3.0)),
            upper: Some(matrix(4.0)),
        };
        let split = columns.clone().split(&shared).unwrap();
        assert_eq!(split.len(), 2);
        for (j, curves) in split.iter().enumerate() {
            let column = |m: &Array2<f64>| m.column(j).to_vec();
            assert_eq!(curves.surv, column(&columns.surv));
            assert_eq!(curves.std_err, columns.std_err.as_ref().map(column));
            assert_eq!(curves.cumhaz, None);
            assert_eq!(curves.std_chaz, columns.std_chaz.as_ref().map(column));
            assert_eq!(curves.lower, columns.lower.as_ref().map(column));
            assert_eq!(curves.upper, columns.upper.as_ref().map(column));
            assert_eq!(
                (&curves.time, &curves.n_censor),
                (&shared.time, &shared.n_censor)
            );
            assert!(!curves.logse);
        }
        let ragged = CurveColumns {
            lower: Some(Array2::zeros((3, 1))),
            ..columns
        };
        assert!(
            ragged
                .split(&shared)
                .unwrap_err()
                .to_string()
                .contains("lower")
        );
        let empty = CurveColumns {
            surv: Array2::zeros((0, 0)),
            std_err: None,
            cumhaz: None,
            std_chaz: None,
            lower: None,
            upper: None,
        };
        let split = empty.split(&shared).unwrap();
        assert_eq!(split.len(), 1);
        assert!(split[0].surv.is_empty() && split[0].std_err.is_none());
    }

    #[test]
    fn select_curves_keeps_each_curve_whole() {
        let data = SurvfitKMData::try_new(
            None,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            vec![1, 1, 0, 1, 1, 0, 1],
            None,
            Some(vec![1, 1, 1, 2, 2, 2, 2]),
            Some(vec![10, 11, 12, 13, 14, 15, 16]),
            None,
        )
        .unwrap();
        let options = SurvfitKMOptions {
            influence: InfluenceRequest::Both,
            ..Default::default()
        };
        let result = fit(data.clone(), options.clone());
        let second = result.select_curves(&[1]).unwrap();
        let mut own = data.clone();
        own.strata = None;
        own.time.drain(..3);
        own.status.drain(..3);
        own.id = Some(vec![13, 14, 15, 16]);
        let alone = fit(own, options);
        assert_eq!(second, alone);
        assert_eq!(
            second.influence_surv.as_ref().unwrap()[0].cluster,
            vec![13, 14, 15, 16]
        );
        let both = result.select_curves(&[1, 0]).unwrap();
        assert_eq!(both.strata, Some(vec![4, 3]));
        assert_eq!(both.strata_codes, Some(vec![2, 1]));
        assert_eq!(both.n, vec![4, 3]);
        assert_eq!(&both.time[..4], alone.time.as_slice());

        let late = fit(
            data,
            SurvfitKMOptions {
                start_time: Some(3.5),
                ..Default::default()
            },
        );
        assert_eq!(late.n, vec![0, 4]);
        let only = late.select_curves(&[0]).unwrap();
        assert_eq!(
            (only.n, only.n_id, only.strata),
            (vec![4], Some(vec![4]), None)
        );
        assert!(late.select_curves(&[1]).is_err());
        assert!(late.select_curves(&[]).is_err());
    }

    #[test]
    fn select_stacked_zero_counts_keeps_single_curve_payloads() {
        for n in [0, 3] {
            for empty in [false, true] {
                let rows = usize::from(!empty);
                let mut stacked = StackedCurves::new(
                    vec![1.0; rows],
                    vec![0.0; rows],
                    vec![0.0; rows],
                    vec![1.0; rows],
                    None,
                    vec![n],
                );
                stacked.n_id = Some(vec![n]);
                stacked.n_censor = Some(vec![0.0; rows]);
                stacked.std_err = Some(vec![0.0; rows]);
                stacked.cumhaz = Some(vec![0.0; rows]);
                stacked.std_chaz = Some(vec![0.0; rows]);
                stacked.lower = Some(vec![1.0; rows]);
                stacked.upper = Some(vec![1.0; rows]);
                stacked.logse = false;
                stacked.conf_int = 0.8;
                stacked.conf_type = "plain".into();
                stacked.type_ = "counting".into();
                stacked.t0 = -0.5;
                let result = SurvfitKMResult::from_stacked(stacked).unwrap();
                let selected = result.select_curves(&[0]).unwrap();
                assert_eq!(selected, result);
                assert_eq!(selected.n, vec![n]);
                assert_eq!(selected.n_id, Some(vec![n]));
                assert_eq!(selected.time.len(), rows);
            }
        }
    }

    #[test]
    fn select_stacked_mixed_zero_counts_keeps_repeated_curves_whole() {
        let stacked = StackedCurves {
            n_id: Some(vec![0, 1, 0, 0]),
            n_censor: Some(vec![0.0, 1.0, 0.0]),
            std_err: Some(vec![0.125, 0.25, 0.0]),
            cumhaz: Some(vec![0.5, 0.75, 0.0]),
            std_chaz: Some(vec![0.0625, 0.125, 0.0]),
            lower: Some(vec![0.25, 0.25, 1.0]),
            upper: Some(vec![0.75, 0.75, 1.0]),
            logse: false,
            conf_int: 0.8,
            conf_type: "plain".into(),
            type_: "counting".into(),
            t0: -0.5,
            ..StackedCurves::new(
                vec![1.0, 2.0, 3.0],
                vec![2.0, 1.0, 0.0],
                vec![1.0, 0.0, 0.0],
                vec![0.5, 0.5, 1.0],
                Some(vec![0, 2, 0, 1]),
                vec![0, 2, 0, 0],
            )
        };
        let result = SurvfitKMResult::from_stacked(stacked).unwrap();
        let before = result.clone();
        let selected = result.select_curves(&[3, 0, 1, 2, 3]).unwrap();
        let mut expected = SurvfitKMResult::from_stacked(StackedCurves {
            n_id: Some(vec![0, 0, 1, 0, 0]),
            n_censor: Some(vec![0.0, 0.0, 1.0, 0.0]),
            std_err: Some(vec![0.0, 0.125, 0.25, 0.0]),
            cumhaz: Some(vec![0.0, 0.5, 0.75, 0.0]),
            std_chaz: Some(vec![0.0, 0.0625, 0.125, 0.0]),
            lower: Some(vec![1.0, 0.25, 0.25, 1.0]),
            upper: Some(vec![1.0, 0.75, 0.75, 1.0]),
            logse: false,
            conf_int: 0.8,
            conf_type: "plain".into(),
            type_: "counting".into(),
            t0: -0.5,
            ..StackedCurves::new(
                vec![3.0, 1.0, 2.0, 3.0],
                vec![0.0, 2.0, 1.0, 0.0],
                vec![0.0, 1.0, 0.0, 0.0],
                vec![1.0, 0.5, 0.5, 1.0],
                Some(vec![1, 0, 2, 0, 1]),
                vec![0, 0, 2, 0, 0],
            )
        })
        .unwrap();
        expected.strata_codes = Some(vec![3, 0, 1, 2, 3]);
        assert_eq!(selected, expected);
        assert_eq!(result, before);
        for curve in [0, 2] {
            let empty = result.select_curves(&[curve]).unwrap();
            assert_eq!(empty.n, vec![0]);
            assert_eq!(empty.n_id, Some(vec![0]));
            assert!(empty.time.is_empty());
            assert_eq!(empty.select_curves(&[0]).unwrap(), empty);
        }
    }

    #[test]
    fn select_conditional_curves_maps_additional_original_levels() {
        let data = SurvfitKMData::try_new(
            None,
            vec![1.0, 2.0, 5.0, 6.0, 1.0, 2.0, 7.0, 8.0],
            vec![1, 0, 1, 0, 1, 0, 1, 0],
            None,
            Some(vec![1, 1, 2, 2, 3, 3, 4, 4]),
            Some((0..8).collect()),
            None,
        )
        .unwrap();
        let options = SurvfitKMOptions {
            start_time: Some(5.0),
            conf_type: ConfType::Plain,
            influence: InfluenceRequest::Both,
            ..Default::default()
        };
        let result = fit(data, options.clone());
        assert_eq!(result.n, vec![0, 2, 0, 2]);
        assert_eq!(result.n_id, Some(vec![0, 2, 0, 2]));
        for (curve, (times, ids)) in [(vec![5.0, 6.0], vec![2, 3]), (vec![7.0, 8.0], vec![6, 7])]
            .into_iter()
            .enumerate()
        {
            let alone = fit(
                SurvfitKMData::try_new(None, times, vec![1, 0], None, None, Some(ids), None)
                    .unwrap(),
                options.clone(),
            );
            assert_eq!(result.select_curves(&[curve]).unwrap(), alone);
        }
        let repeated = result.select_curves(&[1, 0, 1]).unwrap();
        assert_eq!(repeated.n, vec![2, 2, 2]);
        assert_eq!(repeated.n_id, Some(vec![2, 2, 2]));
    }

    #[test]
    fn select_curves_rejects_incompatible_count_metadata_before_indexing() {
        let base = SurvfitKMResult::from_stacked(StackedCurves::new(
            vec![1.0, 2.0],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            Some(vec![1, 1]),
            vec![1, 1],
        ))
        .unwrap();
        for n in [vec![], vec![1], vec![0, 1, 1, 1], vec![0, 0, 1]] {
            let inconsistent = SurvfitKMResult { n, ..base.clone() };
            assert!(
                inconsistent
                    .select_curves(&[0])
                    .unwrap_err()
                    .to_string()
                    .contains("fitted curve counts")
            );
        }
        for n_id in [vec![1], vec![1, 1, 1]] {
            let inconsistent = SurvfitKMResult {
                n_id: Some(n_id),
                ..base.clone()
            };
            assert!(
                inconsistent
                    .select_curves(&[0])
                    .unwrap_err()
                    .to_string()
                    .contains("n_id")
            );
            assert!(
                inconsistent
                    .select_curves(&[2])
                    .unwrap_err()
                    .to_string()
                    .contains("out of bounds")
            );
            assert!(
                inconsistent
                    .select_curves(&[])
                    .unwrap_err()
                    .to_string()
                    .contains("select at least one curve")
            );
        }
    }

    #[test]
    fn start_time_drops_early_observations() {
        let data =
            SurvfitKMData::right_censored(vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![1, 1, 1, 0, 1])
                .unwrap();
        let options = SurvfitKMOptions {
            start_time: Some(2.5),
            ..Default::default()
        };
        let result = fit(data.clone(), options);
        assert_eq!(result.n, vec![3]);
        assert_eq!(result.time, vec![3.0, 4.0, 5.0]);
        assert_eq!(result.t0, 2.5);
        let err = survfitkm(
            &data,
            &SurvfitKMOptions {
                start_time: Some(10.0),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("start.time"));
    }

    #[test]
    fn reverse_estimates_the_censoring_distribution() {
        let data =
            SurvfitKMData::right_censored(vec![1.0, 2.0, 2.0, 3.0, 4.0], vec![1, 1, 0, 0, 1])
                .unwrap();
        let options = SurvfitKMOptions {
            reverse: true,
            ..Default::default()
        };
        let result = fit(data, options);
        assert_eq!(result.time, vec![1.0, 2.0, 3.0, 4.0]);
        assert_vec_approx(&result.surv, &[1.0, 2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], 1e-12);
    }

    #[test]
    fn conf_lower_options_widen_only_the_lower_limit() {
        let data = SurvfitKMData::right_censored(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![1, 0, 1, 0, 1, 0],
        )
        .unwrap();
        let usual = fit(data.clone(), SurvfitKMOptions::default());
        for conf_lower in [ConfLower::Peto, ConfLower::Modified] {
            let widened = fit(
                data.clone(),
                SurvfitKMOptions {
                    conf_lower,
                    ..Default::default()
                },
            );
            assert_eq!(widened.upper, usual.upper);
            assert_eq!(widened.conf_lower, conf_lower.as_str());
            assert_ne!(widened.lower, usual.lower);
        }
    }

    #[test]
    fn se_fit_false_and_conf_type_none_drop_components() {
        let data = SurvfitKMData::right_censored(vec![1.0, 2.0, 3.0], vec![1, 1, 0]).unwrap();
        let no_se = fit(
            data.clone(),
            SurvfitKMOptions {
                se_fit: false,
                ..Default::default()
            },
        );
        assert!(no_se.std_err.is_none() && no_se.lower.is_none());
        let no_ci = fit(
            data,
            SurvfitKMOptions {
                conf_type: ConfType::None,
                ..Default::default()
            },
        );
        assert!(no_ci.std_err.is_some() && no_ci.lower.is_none());
    }

    #[test]
    fn influence_matrices_reproduce_the_robust_variance() {
        let data = SurvfitKMData::try_new(
            None,
            vec![1.0, 2.0, 2.0, 3.0, 4.0, 5.0],
            vec![1, 1, 1, 0, 1, 0],
            Some(vec![1.0, 0.5, 1.5, 1.0, 2.0, 0.75]),
            None,
            None,
            Some(vec![1, 1, 2, 2, 3, 3]),
        )
        .unwrap();
        for (stype, ctype) in [
            (SurvType::KaplanMeier, HazardType::NelsonAalen),
            (SurvType::KaplanMeier, HazardType::FlemingHarrington),
            (SurvType::ExpCumhaz, HazardType::NelsonAalen),
            (SurvType::ExpCumhaz, HazardType::FlemingHarrington),
        ] {
            let result = fit(
                data.clone(),
                SurvfitKMOptions {
                    stype,
                    ctype,
                    influence: InfluenceRequest::Both,
                    ..Default::default()
                },
            );
            let surv = &result.influence_surv.as_ref().unwrap()[0];
            let chaz = &result.influence_chaz.as_ref().unwrap()[0];
            assert_eq!(surv.cluster, vec![1, 2, 3]);
            let column_norm = |matrix: &Array2<f64>, col: usize| -> f64 {
                matrix.column(col).iter().map(|v| v * v).sum::<f64>().sqrt()
            };
            let std_chaz = result.std_chaz.as_ref().unwrap();
            for (col, expected) in std_chaz.iter().enumerate() {
                assert!((column_norm(&chaz.values, col) - expected).abs() < 1e-12);
            }
            if stype == SurvType::KaplanMeier {
                let std_err = result.std_err.as_ref().unwrap();
                for (col, expected) in std_err.iter().enumerate() {
                    assert!((column_norm(&surv.values, col) - expected).abs() < 1e-12);
                }
            } else {
                for ((k, col), value) in surv.values.indexed_iter() {
                    let chaz_value = chaz.values[[k, col]];
                    assert!((value + chaz_value * result.surv[col]).abs() < 1e-12);
                }
                let alone = fit(
                    data.clone(),
                    SurvfitKMOptions {
                        stype,
                        ctype,
                        influence: InfluenceRequest::Survival,
                        ..Default::default()
                    },
                );
                assert!(alone.influence_chaz.is_none());
                assert_eq!(alone.influence_surv.as_ref().unwrap()[0], *surv);
            }
        }
    }

    #[test]
    fn independent_robust_variance_matches_explicit_influences() {
        for seed in 0..12usize {
            let n = 61;
            let data = SurvfitKMData::try_new(
                None,
                (0..n).map(|i| ((i * 17 + seed) % 23) as f64).collect(),
                (0..n).map(|i| i32::from((i + seed) % 3 != 0)).collect(),
                Some((0..n).map(|i| ((i * 7 + seed) % 13) as f64 / 4.0).collect()),
                (seed % 2 == 0).then(|| (0..n).map(|i| (i % 3) as i32).collect()),
                None,
                Some((0..n).map(|i| 1000 - 7 * i as i64).collect()),
            )
            .unwrap();
            for stype in [SurvType::KaplanMeier, SurvType::ExpCumhaz] {
                for ctype in [HazardType::NelsonAalen, HazardType::FlemingHarrington] {
                    for reverse in [false, true] {
                        let mut options = SurvfitKMOptions {
                            stype,
                            ctype,
                            reverse,
                            start_time: Some(2.0),
                            ..Default::default()
                        };
                        let fast = survfitkm(&data, &options).unwrap();
                        options.influence = InfluenceRequest::Both;
                        let reference = survfitkm(&data, &options).unwrap();
                        assert_eq!(fast.time, reference.time);
                        assert!(
                            fast.surv
                                .iter()
                                .zip(&reference.surv)
                                .all(|(a, b)| { a == b || (a.is_nan() && b.is_nan()) })
                        );
                        for (actual, expected) in [
                            (&fast.std_err, &reference.std_err),
                            (&fast.std_chaz, &reference.std_chaz),
                            (&fast.lower, &reference.lower),
                            (&fast.upper, &reference.upper),
                        ] {
                            for (&a, &b) in actual
                                .as_ref()
                                .unwrap()
                                .iter()
                                .zip(expected.as_ref().unwrap())
                            {
                                assert!(
                                    (a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-11,
                                    "{a} != {b}: seed={seed}, {stype:?}, {ctype:?}, reverse={reverse}"
                                );
                            }
                        }
                        assert!(fast.influence_surv.is_none());
                        assert!(fast.influence_chaz.is_none());
                    }
                }
            }
        }
    }

    #[test]
    fn independent_robust_variance_handles_terminal_events_and_zero_weights() {
        for status in [vec![0, 0, 0], vec![1, 1, 1], vec![0, 1, 1]] {
            for weights in [vec![0.0; 3], vec![1.0; 3], vec![0.5, 1.5, 2.0]] {
                let data = SurvfitKMData::try_new(
                    None,
                    vec![1.0, 2.0, 2.0],
                    status.clone(),
                    Some(weights),
                    None,
                    None,
                    None,
                )
                .unwrap();
                let mut options = SurvfitKMOptions {
                    robust: Some(true),
                    ..Default::default()
                };
                let fast = survfitkm(&data, &options).unwrap();
                options.influence = InfluenceRequest::Both;
                let reference = survfitkm(&data, &options).unwrap();
                assert_vec_approx(
                    fast.std_err.as_ref().unwrap(),
                    reference.std_err.as_ref().unwrap(),
                    1e-12,
                );
                assert_vec_approx(
                    fast.std_chaz.as_ref().unwrap(),
                    reference.std_chaz.as_ref().unwrap(),
                    1e-12,
                );
            }
        }
    }

    #[test]
    fn independent_robust_variance_is_invariant_to_weight_scale() {
        let mut data = SurvfitKMData::try_new(
            None,
            vec![1.0, 2.0, 2.0, 3.0, 4.0],
            vec![1, 1, 0, 1, 0],
            Some(vec![0.5, 1.5, 0.75, 2.0, 1.0]),
            None,
            None,
            None,
        )
        .unwrap();
        for ctype in [HazardType::NelsonAalen, HazardType::FlemingHarrington] {
            let options = SurvfitKMOptions {
                robust: Some(true),
                ctype,
                ..Default::default()
            };
            data.weights = Some(vec![0.5, 1.5, 0.75, 2.0, 1.0]);
            let reference = survfitkm(&data, &options).unwrap();
            for scale in [1e-100, 1e100, 1e200] {
                data.weights = Some([0.5, 1.5, 0.75, 2.0, 1.0].map(|w| w * scale).to_vec());
                let actual = survfitkm(&data, &options).unwrap();
                assert_vec_approx(
                    actual.std_err.as_ref().unwrap(),
                    reference.std_err.as_ref().unwrap(),
                    1e-12,
                );
                assert_vec_approx(
                    actual.std_chaz.as_ref().unwrap(),
                    reference.std_chaz.as_ref().unwrap(),
                    1e-12,
                );
            }
        }
    }

    #[test]
    fn overflowing_case_weight_totals_preserve_curves_and_variance_units() {
        let scale: f64 = 8e307;
        let time = [1., 2., 2., 3., 4.].repeat(2);
        let event = [1, 1, 1, 0, 0].repeat(2);
        let mut unit = SurvfitKMData::right_censored(time, event).unwrap();
        unit.strata = Some(vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1]);
        let mut weighted = unit.clone();
        weighted.weights = Some([vec![scale; 5], vec![1.; 5]].concat());
        for robust in [false, true] {
            for ctype in [HazardType::NelsonAalen, HazardType::FlemingHarrington] {
                let options = SurvfitKMOptions {
                    robust: Some(robust),
                    ctype,
                    conf_lower: ConfLower::Modified,
                    ..Default::default()
                };
                let reference = survfitkm(&unit, &options).unwrap();
                let actual = survfitkm(&weighted, &options).unwrap();
                assert_vec_approx(&actual.surv, &reference.surv, 1e-14);
                assert_vec_approx(&actual.cumhaz, &reference.cumhaz, 1e-14);
                for (i, &risk) in reference.n_risk.iter().enumerate() {
                    let weight = if i < 4 { scale } else { 1.0 };
                    assert_eq!(actual.n_risk[i], risk * weight);
                    assert_eq!(actual.n_event[i], reference.n_event[i] * weight);
                    assert_eq!(actual.n_censor[i], reference.n_censor[i] * weight);
                    let se_scale = if robust { 1.0 } else { weight.sqrt() };
                    for (observed, expected) in [
                        (&actual.std_err, &reference.std_err),
                        (&actual.std_chaz, &reference.std_chaz),
                    ] {
                        assert!(
                            (observed.as_ref().unwrap()[i] * se_scale
                                - expected.as_ref().unwrap()[i])
                                .abs()
                                < 1e-14
                        );
                    }
                    assert!(actual.lower.as_ref().unwrap()[i].is_finite());
                }
            }
        }
    }

    #[test]
    fn a_large_departing_weight_does_not_rescale_away_small_later_weights() {
        let mut data = SurvfitKMData::right_censored(vec![1., 2., 3.], vec![0, 1, 0]).unwrap();
        data.weights = Some(vec![8e307, 1e-200, 1e-200]);
        let fit = survfitkm(&data, &SurvfitKMOptions::default()).unwrap();
        assert_eq!(fit.n_risk, [8e307, 2e-200, 1e-200]);
        assert_eq!(fit.surv, [1., 0.5, 0.5]);
    }

    #[test]
    fn rescaling_respects_both_extremes_of_the_risk_sets() {
        let mut data =
            SurvfitKMData::right_censored(vec![1., 1., 2., 3., 4.], vec![1, 0, 0, 1, 0]).unwrap();
        data.weights = Some(vec![8e307, 8e307, 8e307, 1e100, 1e100]);
        let fit = survfitkm(&data, &SurvfitKMOptions::default()).unwrap();
        assert_eq!(fit.n_risk, [f64::INFINITY, 8e307, 2e100, 1e100]);
        assert_vec_approx(&fit.surv, &[2. / 3., 2. / 3., 1. / 3., 1. / 3.], 1e-14);
    }

    #[test]
    fn tiny_case_weights_preserve_model_and_direct_robust_variance() {
        let unit =
            SurvfitKMData::right_censored(vec![1., 2., 2., 3., 4.], vec![1, 1, 1, 0, 0]).unwrap();
        let mut weighted = unit.clone();
        for robust in [false, true] {
            let options = SurvfitKMOptions {
                robust: Some(robust),
                ctype: HazardType::FlemingHarrington,
                influence: if robust {
                    InfluenceRequest::Both
                } else {
                    InfluenceRequest::None
                },
                ..Default::default()
            };
            let reference = survfitkm(&unit, &options).unwrap();
            for weight in [1e-200_f64, f64::from_bits(1)] {
                weighted.weights = Some(vec![weight; 5]);
                let actual = survfitkm(&weighted, &options).unwrap();
                assert_vec_approx(&actual.surv, &reference.surv, 1e-14);
                assert_vec_approx(&actual.cumhaz, &reference.cumhaz, 1e-14);
                for (i, &risk) in reference.n_risk.iter().enumerate() {
                    assert_eq!(actual.n_risk[i], risk * weight);
                    let se_scale = if robust { 1.0 } else { weight.sqrt() };
                    for (observed, expected) in [
                        (&actual.std_err, &reference.std_err),
                        (&actual.std_chaz, &reference.std_chaz),
                    ] {
                        assert!(
                            (observed.as_ref().unwrap()[i] * se_scale
                                - expected.as_ref().unwrap()[i])
                                .abs()
                                < 1e-14
                        );
                    }
                }
            }
        }
    }

    /// Clustered data the running-sum variance takes: a giant cluster, a few medium ones
    /// and hundreds of singletons, ties, zero weights, and a final tied block in which
    /// everyone at risk has the event (censoring, for `reverse`), so the curve ends at zero.
    fn many_clusters(seed: usize, weighted: bool, strata: bool, reverse: bool) -> SurvfitKMData {
        let n = 1600;
        let mut data = SurvfitKMData::try_new(
            None,
            (0..n)
                .map(|i| match i % 97 {
                    5 => 200.0,
                    _ => ((i * 37 + seed * 11) % 157 + 1) as f64,
                })
                .collect(),
            (0..n)
                .map(|i| match i % 97 {
                    5 => i32::from(!reverse),
                    _ => i32::from(!(i * 7 + seed).is_multiple_of(3)),
                })
                .collect(),
            None,
            strata.then(|| (0..n).map(|i| (i % 2) as i32).collect()),
            None,
            Some(
                (0..n)
                    .map(|i| match i % 10 {
                        0 => 0,
                        1..=3 => 1 + ((i / 10 + seed) % 7) as i64,
                        _ => 100 + i as i64,
                    })
                    .collect(),
            ),
        )
        .unwrap();
        data.weights = weighted.then(|| {
            (0..n)
                .map(|i| ((i * 13 + seed) % 11) as f64 / 4.0)
                .collect()
        });
        data
    }

    fn assert_close_or_both_nan(actual: &[f64], expected: &[f64], tol: f64, what: &str) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a.is_nan() && b.is_nan()) || (a - b).abs() <= tol,
                "{what}[{i}]: {a} != {b}"
            );
        }
    }

    /// Whether every curve of `fit` has enough clusters and times, and balanced enough
    /// clusters, for the running-sum variance.
    fn takes_cluster_sums(
        data: &SurvfitKMData,
        options: &SurvfitKMOptions,
        fit: &SurvfitKMResult,
    ) -> bool {
        fit.curve_ranges()
            .into_iter()
            .enumerate()
            .all(|(curve, range)| {
                let code = fit.strata_codes.as_ref().map_or(0, |c| c[curve]);
                let rows: Vec<usize> = (0..data.time.len())
                    .filter(|&i| {
                        data.strata.as_ref().is_none_or(|s| s[i] == code)
                            && options.start_time.is_none_or(|t| data.time[i] >= t)
                    })
                    .collect();
                let clusters = data.cluster.as_ref().unwrap();
                let nid = count_unique(rows.iter().map(|&i| clusters[i] as usize));
                let ncodes = rows
                    .iter()
                    .map(|&i| clusters[i] as usize + 1)
                    .max()
                    .unwrap_or(0);
                let weight = |i: usize| data.weights.as_ref().map_or(1.0, |w| w[i]);
                if data
                    .weights
                    .as_ref()
                    .is_some_and(|w| risk_weight::needs_exact_updates(&rows, w, false))
                {
                    return false;
                }
                robust::use_cluster_sums(nid, range.len(), fit.n[curve], || {
                    let rows = rows.iter().map(|&i| (clusters[i] as usize, weight(i)));
                    robust::cluster_concentration(rows, ncodes)
                })
            })
    }

    fn assert_takes_cluster_sums(
        data: &SurvfitKMData,
        options: &SurvfitKMOptions,
        fit: &SurvfitKMResult,
    ) {
        assert!(takes_cluster_sums(data, options, fit));
    }

    /// One cluster holds most of the rows and a hundred small ones the rest: the running
    /// sums would cancel by about the dominant cluster's size, so the dense loop is kept
    /// and the variance is its own bit for bit.
    #[test]
    fn a_dominant_cluster_keeps_the_dense_cluster_loop() {
        let n = 4000;
        let mut data = SurvfitKMData::try_new(
            None,
            (0..n).map(|i| ((i * 37) % 2003 + 1) as f64).collect(),
            (0..n)
                .map(|i: usize| i32::from(!(i % 10).is_multiple_of(3)))
                .collect(),
            None,
            None,
            None,
            Some(
                (0..n)
                    .map(|i| {
                        if i % 10 == 0 {
                            1 + (i / 10 % 100) as i64
                        } else {
                            0
                        }
                    })
                    .collect(),
            ),
        )
        .unwrap();
        for weighted in [false, true] {
            data.weights = weighted.then(|| (0..n).map(|i| (i % 7 + 1) as f64 / 3.0).collect());
            let options = SurvfitKMOptions::default();
            let fast = survfitkm(&data, &options).unwrap();
            let dense = survfitkm(
                &data,
                &SurvfitKMOptions {
                    influence: InfluenceRequest::Both,
                    ..options.clone()
                },
            )
            .unwrap();
            let clusters = data.cluster.as_ref().unwrap();
            let nid = count_unique(clusters.iter().map(|&c| c as usize));
            assert!(
                nid > 64 && nid * fast.time.len() > 32 * n,
                "the counts qualify"
            );
            assert!(!takes_cluster_sums(&data, &options, &fast));
            for (actual, expected) in [
                (&fast.std_err, &dense.std_err),
                (&fast.std_chaz, &dense.std_chaz),
            ] {
                let bits = |v: &Option<Vec<f64>>| -> Vec<u64> {
                    v.as_ref().unwrap().iter().map(|x| x.to_bits()).collect()
                };
                assert_eq!(bits(actual), bits(expected), "weighted={weighted}");
            }
        }
    }

    #[test]
    fn cluster_sum_variance_matches_the_dense_cluster_loop() {
        for seed in 0..3 {
            for (weighted, strata) in [(false, false), (true, false), (true, true)] {
                for reverse in [false, true] {
                    let data = many_clusters(seed, weighted, strata, reverse);
                    for stype in [SurvType::KaplanMeier, SurvType::ExpCumhaz] {
                        for ctype in [HazardType::NelsonAalen, HazardType::FlemingHarrington] {
                            let options = SurvfitKMOptions {
                                stype,
                                ctype,
                                reverse,
                                start_time: (seed == 2).then_some(3.0),
                                ..Default::default()
                            };
                            let fast = survfitkm(&data, &options).unwrap();
                            let dense = survfitkm(
                                &data,
                                &SurvfitKMOptions {
                                    influence: InfluenceRequest::Both,
                                    ..options.clone()
                                },
                            )
                            .unwrap();
                            assert_takes_cluster_sums(&data, &options, &fast);
                            assert_eq!(fast.time, dense.time);
                            assert_eq!(fast.surv, dense.surv);
                            assert!(fast.influence_surv.is_none());
                            let what =
                                format!("{seed} {weighted} {strata} {reverse} {stype:?} {ctype:?}");
                            for (actual, expected) in [
                                (&fast.std_err, &dense.std_err),
                                (&fast.std_chaz, &dense.std_chaz),
                                (&fast.lower, &dense.lower),
                                (&fast.upper, &dense.upper),
                            ] {
                                let (actual, expected) =
                                    (actual.as_ref().unwrap(), expected.as_ref().unwrap());
                                assert_close_or_both_nan(actual, expected, 1e-11, &what);
                            }
                            let (fast_se, dense_se) =
                                (fast.std_err.unwrap(), dense.std_err.unwrap());
                            let ends_at_zero =
                                (0..fast.surv.len()).filter(|&i| fast.surv[i] == 0.0);
                            for i in ends_at_zero {
                                assert_eq!(fast_se[i].to_bits(), dense_se[i].to_bits(), "{what}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cluster_sum_variance_is_invariant_to_weight_scale() {
        let mut data = many_clusters(1, true, true, false);
        let weights = data.weights.clone().unwrap();
        for ctype in [HazardType::NelsonAalen, HazardType::FlemingHarrington] {
            let options = SurvfitKMOptions {
                ctype,
                ..Default::default()
            };
            data.weights = Some(weights.clone());
            let reference = survfitkm(&data, &options).unwrap();
            for scale in [1e-100, 1e100, 1e200] {
                data.weights = Some(weights.iter().map(|w| w * scale).collect());
                let actual = survfitkm(&data, &options).unwrap();
                for (actual, expected) in [
                    (&actual.std_err, &reference.std_err),
                    (&actual.std_chaz, &reference.std_chaz),
                ] {
                    assert_vec_approx(actual.as_ref().unwrap(), expected.as_ref().unwrap(), 1e-12);
                }
            }
        }
    }

    /// Two curves, with non-dyadic weights, that nearly run out.  In the first, everyone at
    /// risk at time 30 has the event but five rows of tiny weight, which have theirs later;
    /// in the second, the last time mixes deaths and censorings, so that the censoring
    /// curve (`reverse`) exhausts its risk set after the tied deaths leave.
    fn nearly_running_out(seed: u64, reverse: bool) -> SurvfitKMData {
        let mut state = seed;
        let mut uniform = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let event = i32::from(!reverse);
        let mut rows = Vec::new();
        for curve in 0..2 {
            for _ in 0..1200 {
                let time = ((1.0 - uniform()).ln() * -500.0).round().min(2899.0) / 100.0 + 0.01;
                let weight = if uniform() < 0.05 {
                    0.0
                } else {
                    0.5 + 1.5 * uniform()
                };
                rows.push((time, i32::from(uniform() < 0.5), curve, weight));
            }
            for _ in 0..300 {
                let status = if curve == 0 {
                    event
                } else {
                    i32::from(uniform() < 0.5)
                };
                rows.push((30.0, status, curve, 0.5 + 1.5 * uniform()));
            }
        }
        for later in 1..=5 {
            rows.push((30.0 + later as f64, event, 0, 1e-6 * (1.0 + uniform())));
        }
        let cluster = rows
            .iter()
            .map(|_| {
                if uniform() < 0.1 {
                    0
                } else {
                    1 + (uniform() * 600.0) as i64
                }
            })
            .collect();
        let mut data = SurvfitKMData::try_new(
            None,
            rows.iter().map(|row| row.0).collect(),
            rows.iter().map(|row| row.1).collect(),
            None,
            Some(rows.iter().map(|row| row.2).collect()),
            None,
            Some(cluster),
        )
        .unwrap();
        data.weights = Some(rows.iter().map(|row| row.3).collect());
        data
    }

    fn assert_relatively_close_or_both_nan(actual: &[f64], expected: &[f64], what: &str) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-10 * b.abs(),
                "{what}[{i}]: {a} != {b}"
            );
        }
    }

    #[test]
    fn cluster_sum_variance_follows_the_dense_loop_where_the_curve_runs_out() {
        for seed in 0..3 {
            for reverse in [false, true] {
                let data = nearly_running_out(seed, reverse);
                for stype in [SurvType::KaplanMeier, SurvType::ExpCumhaz] {
                    for ctype in [HazardType::NelsonAalen, HazardType::FlemingHarrington] {
                        let options = SurvfitKMOptions {
                            stype,
                            ctype,
                            reverse,
                            ..Default::default()
                        };
                        let fast = survfitkm(&data, &options).unwrap();
                        let dense = survfitkm(
                            &data,
                            &SurvfitKMOptions {
                                influence: InfluenceRequest::Both,
                                ..options.clone()
                            },
                        )
                        .unwrap();
                        assert_takes_cluster_sums(&data, &options, &fast);
                        assert_eq!(fast.surv, dense.surv);
                        let what = format!("{seed} {reverse} {stype:?} {ctype:?}");
                        for (actual, expected) in [
                            (&fast.std_err, &dense.std_err),
                            (&fast.std_chaz, &dense.std_chaz),
                            (&fast.lower, &dense.lower),
                            (&fast.upper, &dense.upper),
                        ] {
                            let (actual, expected) =
                                (actual.as_ref().unwrap(), expected.as_ref().unwrap());
                            assert_relatively_close_or_both_nan(actual, expected, &what);
                        }
                        let (fast_se, dense_se) = (fast.std_err.unwrap(), dense.std_err.unwrap());
                        for i in (0..fast.surv.len()).filter(|&i| fast.surv[i] == 0.0) {
                            assert_eq!(fast_se[i].to_bits(), dense_se[i].to_bits(), "{what}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cluster_sums_need_many_balanced_clusters_and_times() {
        let balanced = || 1.0;
        assert!(!robust::use_cluster_sums(64, 10_000, 100, balanced));
        assert!(!robust::use_cluster_sums(1000, 10, 1000, balanced));
        assert!(robust::use_cluster_sums(65, 1000, 2000, balanced));
        assert!(robust::use_cluster_sums(65, 1000, 2000, || 1_000.0));
        assert!(!robust::use_cluster_sums(65, 1000, 2000, || 1_001.0));
        assert!(!robust::use_cluster_sums(65, 1000, 2000, || f64::NAN));
        assert!(!robust::use_cluster_sums(64, 10_000, 100, || {
            unreachable!("the counts decide first")
        }));
    }

    #[test]
    fn cluster_concentration_is_the_size_biased_cluster_weight() {
        let singletons = (0..5).map(|g| (g, 2.0));
        assert_eq!(robust::cluster_concentration(singletons, 5), 1.0);
        let pairs = (0..6).map(|i| (i / 2, 1.0));
        assert_eq!(robust::cluster_concentration(pairs, 3), 2.0);
        let dominant = (0..10).map(|i| (usize::from(i >= 9), 1.0));
        assert_eq!(robust::cluster_concentration(dominant, 2), 8.2);
        let tiny = (0..6).map(|i| (i / 2, 1e-300));
        assert_eq!(robust::cluster_concentration(tiny, 3), 2.0);
        assert_eq!(
            robust::cluster_concentration((0..3).map(|g| (g, 0.0)), 3),
            1.0
        );
    }

    #[test]
    fn cluster_variance_after_a_large_censoring_weight_matches_explicit_influences() {
        let n = 200;
        let mut data = SurvfitKMData::right_censored(
            (0..n).map(f64::from).collect(),
            (0..n).map(|i| i32::from(i % 3 != 0)).collect(),
        )
        .unwrap();
        let mut weights = vec![1.0; n as usize];
        weights[0] = 1e165;
        data.weights = Some(weights);
        data.cluster = Some((0..n).map(|i| i64::from(i / 2)).collect());
        for ctype in [HazardType::NelsonAalen, HazardType::FlemingHarrington] {
            let mut options = SurvfitKMOptions {
                ctype,
                ..Default::default()
            };
            let result = survfitkm(&data, &options).unwrap();
            options.influence = InfluenceRequest::Both;
            let reference = survfitkm(&data, &options).unwrap();
            assert_vec_approx(&result.std_err.unwrap(), &reference.std_err.unwrap(), 1e-12);
            assert_vec_approx(
                &result.std_chaz.unwrap(),
                &reference.std_chaz.unwrap(),
                1e-12,
            );
        }
    }

    #[test]
    fn timefix_bins_near_ties() {
        let data =
            SurvfitKMData::right_censored(vec![1.0, 1.0 + 5e-10, 2.0], vec![1, 1, 0]).unwrap();
        let fixed = fit(data.clone(), SurvfitKMOptions::default());
        assert_eq!(fixed.time, vec![1.0, 2.0]);
        assert_eq!(fixed.n_event, vec![2.0, 0.0]);
        let exact = fit(
            data,
            SurvfitKMOptions {
                timefix: false,
                ..Default::default()
            },
        );
        assert_eq!(exact.time.len(), 3);
    }

    #[test]
    fn rejects_bad_inputs() {
        assert!(SurvfitKMData::right_censored(vec![], vec![]).is_err());
        assert!(SurvfitKMData::right_censored(vec![1.0], vec![2]).is_err());
        assert!(
            SurvfitKMData::try_new(Some(vec![1.0]), vec![1.0], vec![1], None, None, None, None)
                .is_err()
        );
        assert!(SurvType::from_code(3).is_err());
        assert!(HazardType::from_code(0).is_err());
        assert!(InfluenceRequest::from_code(4).is_err());
        let data = SurvfitKMData::right_censored(vec![1.0], vec![1]).unwrap();
        assert!(
            survfitkm(
                &data,
                &SurvfitKMOptions {
                    conf_int: 1.5,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
}
