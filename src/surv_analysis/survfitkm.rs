use super::survfit_confint::{ConfLower, ConfType, survfit_confint, validate_conf_int};
use crate::constants::PARALLEL_THRESHOLD_LARGE;
use crate::core::strata_order::validate_intervals;
use crate::data_prep::{DEFAULT_TOLERANCE, SubsetRenumbering, first_appearance_codes};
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
use std::mem::MaybeUninit;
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
        let n = self.time.len();
        if n >= 16_384
            && rayon::current_num_threads() > 1
            && self.status.len() == n
            && self.start.as_ref().is_none_or(|s| s.len() == n)
            && self.weights.as_ref().is_none_or(|w| w.len() == n)
            && self.strata.as_ref().is_none_or(|s| s.len() == n)
            && self.id.as_ref().is_none_or(|s| s.len() == n)
            && self.cluster.as_ref().is_none_or(|s| s.len() == n)
            && validate_time_status_par(
                &self.time,
                &self.status,
                self.start.as_deref(),
                self.weights.as_deref(),
                false,
            )
        {
            return Ok(());
        }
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
        for (name, len) in [
            ("strata", self.strata.as_ref().map(Vec::len)),
            ("id", self.id.as_ref().map(Vec::len)),
            ("cluster", self.cluster.as_ref().map(Vec::len)),
        ] {
            if let Some(len) = len {
                validate_length(self.time.len(), len, name)?;
            }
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
        // SAFETY: `values` is a field of this Bound pyclass.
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
    se_fit: bool,
    influence: InfluenceRequest,
    reverse: bool,
    entry: bool,
    need_unweighted: bool,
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
    let mut dtime = Vec::with_capacity(sort2.len());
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
        _ => match data.position {
            Some(position) => {
                for &i2 in sort2 {
                    if (position[i2] > 1 || data.status[i2] > 0)
                        && dtime.last() != Some(&data.time2[i2])
                    {
                        dtime.push(data.time2[i2]);
                    }
                }
            }
            None => {
                let mut prev = f64::NAN;
                for &i2 in sort2 {
                    let t = data.time2[i2];
                    if t != prev {
                        dtime.push(t);
                        prev = t;
                    }
                }
            }
        },
    }
    dtime
}

/// Compute time-aligned chunk boundaries in `sort2` so tied times never straddle a chunk.
fn time_aligned_boundaries(time2: &[f64], sort2: &[usize], n_chunks: usize) -> Vec<usize> {
    let nused = sort2.len();
    let mut bounds = Vec::with_capacity(n_chunks + 1);
    bounds.push(0);
    for c in 1..n_chunks {
        let mut b = c * nused / n_chunks;
        if b <= *bounds.last().unwrap() {
            continue;
        }
        let prev_t = time2[sort2[b - 1]];
        while b < nused && time2[sort2[b]] == prev_t {
            b += 1;
        }
        if b < nused && b > *bounds.last().unwrap() {
            bounds.push(b);
        }
    }
    bounds.push(nused);
    bounds
}

macro_rules! take_uninit {
    ($rem:ident, $len:expr) => {{
        let (h, t) = $rem.split_at_mut($len);
        $rem = t;
        h
    }};
}

pub(crate) fn validate_time_status_par(
    time: &[f64],
    status: &[i32],
    start: Option<&[f64]>,
    weights: Option<&[f64]>,
    require_finite_time: bool,
) -> bool {
    let n = time.len();
    let chunk = (n / (rayon::current_num_threads() * 2)).max(4096);
    let n_chunks = n.div_ceil(chunk);
    let time_ok = |t: f64| {
        if require_finite_time {
            t.is_finite()
        } else {
            !t.is_nan()
        }
    };
    (0..n_chunks).into_par_iter().all(|c| {
        let s = c * chunk;
        let e = (s + chunk).min(n);
        for i in s..e {
            let ti = time[i];
            if !time_ok(ti) || (status[i] != 0 && status[i] != 1) {
                return false;
            }
            if let Some(st) = start
                && (!time_ok(st[i]) || st[i] >= ti)
            {
                return false;
            }
            if let Some(w) = weights
                && (!w[i].is_finite() || w[i] < 0.0)
            {
                return false;
            }
        }
        true
    })
}

/// Parallel fast path for large unweighted, right-censored, non-reverse Kaplan-Meier
/// with Nelson-Aalen cumulative hazard.
fn kernel_unweighted_right_parallel(
    time2: &[f64],
    status: &[i32],
    sort2: &[usize],
    se_fit: bool,
) -> CurveFit {
    let nused = sort2.len();
    let n_chunks = (rayon::current_num_threads() * 2).min(nused / 4096).max(2);
    let bounds = time_aligned_boundaries(time2, sort2, n_chunks);
    let m_chunks = bounds.len() - 1;

    struct UnwChunk {
        dtime: Vec<f64>,
        ev: Vec<f64>,
        ce: Vec<f64>,
        total_n: f64,
    }
    let chunks: Vec<UnwChunk> = (0..m_chunks)
        .into_par_iter()
        .map(|c| {
            let (s, e) = (bounds[c], bounds[c + 1]);
            let cap = e - s;
            let (mut dtime, mut ev, mut ce) = (
                Vec::with_capacity(cap),
                Vec::with_capacity(cap),
                Vec::with_capacity(cap),
            );
            let mut idx = s;
            while idx < e {
                let tk = time2[sort2[idx]];
                let (mut n2, mut n3) = (0.0, 0.0);
                while idx < e {
                    let row = sort2[idx];
                    if time2[row] != tk {
                        break;
                    }
                    if status[row] == 1 {
                        n2 += 1.0;
                    } else {
                        n3 += 1.0;
                    }
                    idx += 1;
                }
                dtime.push(tk);
                ev.push(n2);
                ce.push(n3);
            }
            UnwChunk {
                dtime,
                ev,
                ce,
                total_n: cap as f64,
            }
        })
        .collect();

    let mut t_offsets = Vec::with_capacity(m_chunks);
    let mut chunk_lens = Vec::with_capacity(m_chunks);
    let mut ntime = 0usize;
    for ch in &chunks {
        t_offsets.push(ntime);
        chunk_lens.push(ch.dtime.len());
        ntime += ch.dtime.len();
    }
    let mut suf_n = vec![0.0_f64; m_chunks];
    let mut acc_n = 0.0_f64;
    for c in (0..m_chunks).rev() {
        suf_n[c] = acc_n;
        acc_n += chunks[c].total_n;
    }

    let mut dtime_out = Vec::<f64>::with_capacity(ntime);
    let mut n_risk_out = Vec::<f64>::with_capacity(ntime);
    let mut n_event_out = Vec::<f64>::with_capacity(ntime);
    let mut n_censor_out = Vec::<f64>::with_capacity(ntime);

    let chunk_summaries: Vec<(f64, f64, f64, f64)> = {
        let mut dt_rem = &mut dtime_out.spare_capacity_mut()[..ntime];
        let mut nr_rem = &mut n_risk_out.spare_capacity_mut()[..ntime];
        let mut ne_rem = &mut n_event_out.spare_capacity_mut()[..ntime];
        let mut nc_rem = &mut n_censor_out.spare_capacity_mut()[..ntime];
        let mut slices = Vec::with_capacity(m_chunks);
        for (c, ch) in chunks.into_iter().enumerate() {
            let len = ch.dtime.len();
            slices.push((
                c,
                ch,
                take_uninit!(dt_rem, len),
                take_uninit!(nr_rem, len),
                take_uninit!(ne_rem, len),
                take_uninit!(nc_rem, len),
            ));
        }
        slices
            .into_par_iter()
            .map(|(c, ch, dt_s, nr_s, ne_s, nc_s)| {
                let mut n1 = suf_n[c];
                for j in (0..ch.dtime.len()).rev() {
                    let (d0, c0) = (ch.ev[j], ch.ce[j]);
                    n1 += d0 + c0;
                    dt_s[j].write(ch.dtime[j]);
                    nr_s[j].write(n1);
                    ne_s[j].write(d0);
                    nc_s[j].write(c0);
                }
                let (mut km_p, mut nel, mut v1, mut v2) = (1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                for (&d0, nr_slot) in ch.ev.iter().zip(nr_s.iter()) {
                    if d0 > 0.0 {
                        // SAFETY: `nr_slot` was initialized in the loop immediately above.
                        let nrisk = unsafe { nr_slot.assume_init() };
                        nel += d0 / nrisk;
                        km_p *= (nrisk - d0) / nrisk;
                        if se_fit {
                            v2 += d0 / (nrisk * nrisk);
                            v1 += d0 / (nrisk * (nrisk - d0));
                        }
                    }
                }
                drop(ch);
                (km_p, nel, v1, v2)
            })
            .collect()
    };
    // SAFETY: all `ntime` elements were initialized across all chunks above.
    unsafe {
        dtime_out.set_len(ntime);
        n_risk_out.set_len(ntime);
        n_event_out.set_len(ntime);
        n_censor_out.set_len(ntime);
    }

    let mut start_state = Vec::with_capacity(m_chunks);
    let (mut km_acc, mut nel_acc, mut v1_acc, mut v2_acc) = (1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for &(kp, ns_c, v1_c, v2_c) in &chunk_summaries {
        start_state.push((km_acc, nel_acc, v1_acc, v2_acc));
        km_acc *= kp;
        nel_acc += ns_c;
        v1_acc += v1_c;
        v2_acc += v2_c;
    }

    let mut surv = Vec::<f64>::with_capacity(ntime);
    let mut cumhaz = Vec::<f64>::with_capacity(ntime);
    let mut std_surv = if se_fit {
        Vec::with_capacity(ntime)
    } else {
        Vec::new()
    };
    let mut std_chaz = if se_fit {
        Vec::with_capacity(ntime)
    } else {
        Vec::new()
    };

    {
        let mut s_rem = &mut surv.spare_capacity_mut()[..ntime];
        let mut h_rem = &mut cumhaz.spare_capacity_mut()[..ntime];
        let mut ss_rem = if se_fit {
            &mut std_surv.spare_capacity_mut()[..ntime]
        } else {
            &mut [][..]
        };
        let mut sc_rem = if se_fit {
            &mut std_chaz.spare_capacity_mut()[..ntime]
        } else {
            &mut [][..]
        };
        let mut tasks = Vec::with_capacity(m_chunks);
        for c in 0..m_chunks {
            let len = chunk_lens[c];
            let (ss_h, sc_h) = if se_fit {
                (take_uninit!(ss_rem, len), take_uninit!(sc_rem, len))
            } else {
                (&mut [][..], &mut [][..])
            };
            tasks.push((
                c,
                t_offsets[c],
                take_uninit!(s_rem, len),
                take_uninit!(h_rem, len),
                ss_h,
                sc_h,
            ));
        }
        tasks
            .into_par_iter()
            .for_each(|(c, off, s_dst, h_dst, ss_dst, sc_dst)| {
                let (start_km, start_nelson, start_v1, start_v2) = start_state[c];
                let (mut local_km, mut local_nelson, mut local_v1, mut local_v2) =
                    (1.0, 0.0, 0.0, 0.0);
                let (mut km, mut nelson) = (start_km, start_nelson);
                let (mut s1, mut s2) = if se_fit {
                    (start_v1.sqrt(), start_v2.sqrt())
                } else {
                    (0.0, 0.0)
                };
                let nr_slice = &n_risk_out[off..off + s_dst.len()];
                let ne_slice = &n_event_out[off..off + s_dst.len()];
                for j in 0..s_dst.len() {
                    let d0 = ne_slice[j];
                    if d0 > 0.0 {
                        let nrisk = nr_slice[j];
                        local_nelson += d0 / nrisk;
                        local_km *= (nrisk - d0) / nrisk;
                        nelson = start_nelson + local_nelson;
                        km = start_km * local_km;
                        if se_fit {
                            local_v2 += d0 / (nrisk * nrisk);
                            local_v1 += d0 / (nrisk * (nrisk - d0));
                            s1 = (start_v1 + local_v1).sqrt();
                            s2 = (start_v2 + local_v2).sqrt();
                        }
                    }
                    s_dst[j].write(km);
                    h_dst[j].write(nelson);
                    if se_fit {
                        ss_dst[j].write(s1);
                        sc_dst[j].write(s2);
                    }
                }
            });
    }
    // SAFETY: all `ntime` elements were initialized above.
    unsafe {
        surv.set_len(ntime);
        cumhaz.set_len(ntime);
        if se_fit {
            std_surv.set_len(ntime);
            std_chaz.set_len(ntime);
        }
    }

    CurveFit {
        time: dtime_out,
        n_risk: Vec::new(),
        n_event: Vec::new(),
        n_censor: Vec::new(),
        n_enter: None,
        wt_risk: n_risk_out,
        wt_event: n_event_out,
        wt_censor: n_censor_out,
        wt_enter: None,
        surv,
        cumhaz,
        std_surv,
        std_chaz,
        influence_surv: None,
        influence_chaz: None,
    }
}

/// Fast path for unweighted, right-censored, non-robust Kaplan-Meier (the common case):
/// avoids allocating `weights`, `position`, duplicate `wt_*` vectors, and unused SE vectors.
fn kernel_unweighted_right(
    time2: &[f64],
    status: &[i32],
    sort2: &[usize],
    options: KernelOptions,
) -> CurveFit {
    let nused = sort2.len();
    if nused >= 32_768
        && !options.reverse
        && options.ctype == HazardType::NelsonAalen
        && options.stype == SurvType::KaplanMeier
        && rayon::current_num_threads() > 1
    {
        return kernel_unweighted_right_parallel(time2, status, sort2, options.se_fit);
    }
    let mut dtime = Vec::with_capacity(nused);
    let mut prev = f64::NAN;
    for &i2 in sort2 {
        let t = time2[i2];
        if t != prev {
            dtime.push(t);
            prev = t;
        }
    }
    let ntime = dtime.len();
    let mut n_risk = vec![0.0; ntime];
    let mut n_event = vec![0.0; ntime];
    let mut n_censor = vec![0.0; ntime];
    let mut reverse_risk = options.reverse.then(|| vec![0.0; ntime]);

    let mut person2 = nused;
    let mut n1 = 0.0;
    for k in (0..ntime).rev() {
        let tk = dtime[k];
        let mut n2 = 0.0;
        let mut n3 = 0.0;
        let mut censor_risk = n1;
        while person2 > 0 {
            let i2 = sort2[person2 - 1];
            if time2[i2] < tk {
                break;
            }
            n1 += 1.0;
            if status[i2] == 1 {
                n2 += 1.0;
            } else {
                censor_risk += 1.0;
                n3 += 1.0;
            }
            person2 -= 1;
        }
        n_risk[k] = n1;
        n_event[k] = n2;
        n_censor[k] = n3;
        if let Some(risk) = &mut reverse_risk {
            risk[k] = censor_risk;
        }
    }

    let mut surv = vec![0.0; ntime];
    let mut cumhaz = vec![0.0; ntime];
    let mut std_surv = if options.se_fit {
        vec![0.0; ntime]
    } else {
        Vec::new()
    };
    let mut std_chaz = if options.se_fit {
        vec![0.0; ntime]
    } else {
        Vec::new()
    };

    let mut nelson = 0.0_f64;
    let mut km = 1.0_f64;
    let mut v1 = 0.0_f64;
    let mut v2 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    for i in 0..ntime {
        let (d0, nrisk) = match &reverse_risk {
            Some(risk) => (n_censor[i], risk[i]),
            None => (n_event[i], n_risk[i]),
        };
        if d0 > 0.0 {
            match options.ctype {
                HazardType::NelsonAalen => {
                    nelson += d0 / nrisk;
                    if options.se_fit {
                        v2 += d0 / (nrisk * nrisk);
                        s2 = v2.sqrt();
                    }
                }
                HazardType::FlemingHarrington => {
                    let mut j = 0.0;
                    while j < d0 {
                        let dtemp = nrisk - j;
                        nelson += 1.0 / dtemp;
                        if options.se_fit {
                            v2 += 1.0 / (dtemp * dtemp);
                        }
                        j += 1.0;
                    }
                    if options.se_fit {
                        s2 = v2.sqrt();
                    }
                }
            }
            if options.stype == SurvType::KaplanMeier {
                km *= (nrisk - d0) / nrisk;
                if options.se_fit {
                    v1 += d0 / (nrisk * (nrisk - d0));
                    s1 = v1.sqrt();
                }
            }
        }
        cumhaz[i] = nelson;
        match options.stype {
            SurvType::KaplanMeier => {
                surv[i] = km;
                if options.se_fit {
                    std_surv[i] = s1;
                    std_chaz[i] = s2;
                }
            }
            SurvType::ExpCumhaz => {
                surv[i] = (-nelson).exp();
                if options.se_fit {
                    std_surv[i] = s2;
                    std_chaz[i] = s2;
                }
            }
        }
    }

    CurveFit {
        time: dtime,
        n_risk: Vec::new(),
        n_event: Vec::new(),
        n_censor: Vec::new(),
        n_enter: None,
        wt_risk: n_risk,
        wt_event: n_event,
        wt_censor: n_censor,
        wt_enter: None,
        surv,
        cumhaz,
        std_surv,
        std_chaz,
        influence_surv: None,
        influence_chaz: None,
    }
}

/// Parallel fast path for large weighted, right-censored, non-reverse, independent-cluster
/// Kaplan-Meier with Nelson-Aalen hazard and normal-range weights.
fn kernel_weighted_right_independent_parallel(
    time2: &[f64],
    status: &[i32],
    wt: &[f64],
    sort2: &[usize],
    need_unweighted: bool,
) -> Option<CurveFit> {
    let nused = sort2.len();
    let n_chunks = (rayon::current_num_threads() * 2).min(nused / 4096).max(2);
    let bounds = time_aligned_boundaries(time2, sort2, n_chunks);
    let m_chunks = bounds.len() - 1;

    struct WtChunk {
        dtime: Vec<f64>,
        n_ev: Vec<f64>,
        n_ce: Vec<f64>,
        wt_ev: Vec<f64>,
        wt_ce: Vec<f64>,
        ev_w2: Vec<f64>,
        ce_w2: Vec<f64>,
        tot_n: f64,
        tot_wt: f64,
        tot_w2: f64,
        min_pos_w: f64,
        max_w: f64,
    }

    let chunks: Vec<WtChunk> = (0..m_chunks)
        .into_par_iter()
        .map(|c| {
            let s = bounds[c];
            let e = bounds[c + 1];
            let cap = e - s;
            let mut dtime = Vec::with_capacity(cap);
            let mut n_ev = if need_unweighted {
                Vec::with_capacity(cap)
            } else {
                Vec::new()
            };
            let mut n_ce = if need_unweighted {
                Vec::with_capacity(cap)
            } else {
                Vec::new()
            };
            let mut wt_ev = Vec::with_capacity(cap);
            let mut wt_ce = Vec::with_capacity(cap);
            let mut ev_w2 = Vec::with_capacity(cap);
            let mut ce_w2 = Vec::with_capacity(cap);
            let mut tot_wt = 0.0_f64;
            let mut tot_w2 = 0.0_f64;
            let mut min_pos_w = f64::INFINITY;
            let mut max_w = 0.0_f64;

            let mut idx = s;
            while idx < e {
                let tk = time2[sort2[idx]];
                let mut n2 = 0.0;
                let mut n3 = 0.0;
                let mut w2_e = 0.0;
                let mut w2_c = 0.0;
                let mut wt2 = 0.0;
                let mut wt3 = 0.0;
                while idx < e {
                    let row = sort2[idx];
                    if time2[row] != tk {
                        break;
                    }
                    let w = wt[row];
                    if w > max_w {
                        max_w = w;
                    }
                    if w > 0.0 && w < min_pos_w {
                        min_pos_w = w;
                    }
                    let ww = w * w;
                    tot_wt += w;
                    tot_w2 += ww;
                    if status[row] == 1 {
                        n2 += 1.0;
                        wt2 += w;
                        w2_e += ww;
                    } else {
                        n3 += 1.0;
                        wt3 += w;
                        w2_c += ww;
                    }
                    idx += 1;
                }
                dtime.push(tk);
                if need_unweighted {
                    n_ev.push(n2);
                    n_ce.push(n3);
                }
                wt_ev.push(wt2);
                wt_ce.push(wt3);
                ev_w2.push(w2_e);
                ce_w2.push(w2_c);
            }
            WtChunk {
                dtime,
                n_ev,
                n_ce,
                wt_ev,
                wt_ce,
                ev_w2,
                ce_w2,
                tot_n: (e - s) as f64,
                tot_wt,
                tot_w2,
                min_pos_w,
                max_w,
            }
        })
        .collect();

    let mut min_pos_w = f64::INFINITY;
    let mut max_w = 0.0_f64;
    for ch in &chunks {
        min_pos_w = min_pos_w.min(ch.min_pos_w);
        max_w = max_w.max(ch.max_w);
    }
    if !(max_w == 0.0 || (max_w <= 1e40 && min_pos_w >= 1e-40 && max_w <= min_pos_w * 1e12)) {
        return None;
    }

    let mut t_offsets = Vec::with_capacity(m_chunks);
    let mut chunk_lens = Vec::with_capacity(m_chunks);
    let mut ntime = 0usize;
    for ch in &chunks {
        t_offsets.push(ntime);
        chunk_lens.push(ch.dtime.len());
        ntime += ch.dtime.len();
    }
    let mut suf_n = vec![0.0_f64; m_chunks];
    let mut suf_wt = vec![0.0_f64; m_chunks];
    let mut suf_w2 = vec![0.0_f64; m_chunks];
    let (mut an, mut aw, mut aw2) = (0.0_f64, 0.0_f64, 0.0_f64);
    for c in (0..m_chunks).rev() {
        suf_n[c] = an;
        suf_wt[c] = aw;
        suf_w2[c] = aw2;
        an += chunks[c].tot_n;
        aw += chunks[c].tot_wt;
        aw2 += chunks[c].tot_w2;
    }

    let mut dtime_out = Vec::<f64>::with_capacity(ntime);
    let mut n_risk_out = if need_unweighted {
        Vec::<f64>::with_capacity(ntime)
    } else {
        Vec::new()
    };
    let mut n_event_out = if need_unweighted {
        Vec::<f64>::with_capacity(ntime)
    } else {
        Vec::new()
    };
    let mut n_censor_out = if need_unweighted {
        Vec::<f64>::with_capacity(ntime)
    } else {
        Vec::new()
    };
    let mut wt_risk_out = Vec::<f64>::with_capacity(ntime);
    let mut wt_event_out = Vec::<f64>::with_capacity(ntime);
    let mut wt_censor_out = Vec::<f64>::with_capacity(ntime);

    // Stage 1b + Stage 2a fused: fill count outputs & compute per-chunk affine summaries.
    struct AffineSummary {
        km_prod: f64,
        p_factor: f64,
        nelson_sum: f64,
        beta: f64,
        gamma: f64,
        last_nrisk: f64,
        trailing_w2: f64,
        has_event: bool,
        risk_w2_after: Vec<f64>,
    }

    let summaries: Vec<AffineSummary> = {
        let mut dt_rem = &mut dtime_out.spare_capacity_mut()[..ntime];
        let mut nr_rem = if need_unweighted {
            &mut n_risk_out.spare_capacity_mut()[..ntime]
        } else {
            &mut [][..]
        };
        let mut ne_rem = if need_unweighted {
            &mut n_event_out.spare_capacity_mut()[..ntime]
        } else {
            &mut [][..]
        };
        let mut nc_rem = if need_unweighted {
            &mut n_censor_out.spare_capacity_mut()[..ntime]
        } else {
            &mut [][..]
        };
        let mut wr_rem = &mut wt_risk_out.spare_capacity_mut()[..ntime];
        let mut we_rem = &mut wt_event_out.spare_capacity_mut()[..ntime];
        let mut wc_rem = &mut wt_censor_out.spare_capacity_mut()[..ntime];

        let mut slices = Vec::with_capacity(m_chunks);
        for (c, ch) in chunks.iter().enumerate() {
            let len = ch.dtime.len();
            let (nr_h, ne_h, nc_h) = if need_unweighted {
                (
                    take_uninit!(nr_rem, len),
                    take_uninit!(ne_rem, len),
                    take_uninit!(nc_rem, len),
                )
            } else {
                (&mut [][..], &mut [][..], &mut [][..])
            };
            slices.push((
                c,
                ch,
                take_uninit!(dt_rem, len),
                nr_h,
                ne_h,
                nc_h,
                take_uninit!(wr_rem, len),
                take_uninit!(we_rem, len),
                take_uninit!(wc_rem, len),
            ));
        }

        slices
            .into_par_iter()
            .map(|(c, ch, dt_s, nr_s, ne_s, nc_s, wr_s, we_s, wc_s)| {
                let len = ch.dtime.len();
                let mut n1 = suf_n[c];
                let mut wt1 = suf_wt[c];
                let mut sum_w2 = suf_w2[c];
                let mut rw2_after = vec![0.0; len];
                for j in (0..len).rev() {
                    rw2_after[j] = sum_w2;
                    let we = ch.wt_ev[j];
                    let wc = ch.wt_ce[j];
                    wt1 += we + wc;
                    sum_w2 += ch.ev_w2[j] + ch.ce_w2[j];
                    dt_s[j].write(ch.dtime[j]);
                    wr_s[j].write(wt1);
                    we_s[j].write(we);
                    wc_s[j].write(wc);
                    if need_unweighted {
                        let ne = ch.n_ev[j];
                        let nc = ch.n_ce[j];
                        n1 += ne + nc;
                        nr_s[j].write(n1);
                        ne_s[j].write(ne);
                        nc_s[j].write(nc);
                    }
                }
                // Compute affine forward summary for `(km, nelson, a_surv, a_chaz)` across chunk.
                let mut km_prod = 1.0_f64;
                let mut p_factor = 1.0_f64;
                let mut nelson_sum = 0.0_f64;
                let mut beta = 0.0_f64;
                let mut gamma = 0.0_f64;
                let mut last_nrisk = 0.0_f64;
                let mut has_event = false;
                let mut trailing_w2 = 0.0_f64;
                for (j, (&d1, wr_slot)) in ch.wt_ev.iter().zip(wr_s.iter()).enumerate() {
                    if d1 > 0.0 {
                        // SAFETY: `wr_slot` was initialized in the backward loop above.
                        let nrisk = unsafe { wr_slot.assume_init() };
                        let hazard = d1 / nrisk;
                        let factor = 1.0 - hazard;
                        let factor_km = (nrisk - d1) / nrisk;
                        let ratio_local = if !has_event || nrisk == last_nrisk {
                            1.0
                        } else {
                            nrisk / last_nrisk
                        };
                        beta = beta * ratio_local * factor + km_prod * hazard;
                        gamma = gamma * ratio_local - hazard;
                        p_factor *= factor;
                        km_prod *= factor_km;
                        nelson_sum += hazard;
                        last_nrisk = nrisk;
                        has_event = true;
                        trailing_w2 = 0.0;
                    } else {
                        trailing_w2 += ch.ev_w2[j] + ch.ce_w2[j];
                    }
                }
                AffineSummary {
                    km_prod,
                    p_factor,
                    nelson_sum,
                    beta,
                    gamma,
                    last_nrisk,
                    trailing_w2,
                    has_event,
                    risk_w2_after: rw2_after,
                }
            })
            .collect()
    };

    // SAFETY: all `ntime` elements were initialized above.
    unsafe {
        dtime_out.set_len(ntime);
        if need_unweighted {
            n_risk_out.set_len(ntime);
            n_event_out.set_len(ntime);
            n_censor_out.set_len(ntime);
        }
        wt_risk_out.set_len(ntime);
        wt_event_out.set_len(ntime);
        wt_censor_out.set_len(ntime);
    }

    // Prefix scan across chunks for exact entry state `(km, nelson, a_surv, a_chaz, prev_risk, pending_w2)`.
    struct ChunkEntry {
        km: f64,
        nelson: f64,
        a_surv: f64,
        a_chaz: f64,
        prev_risk: f64,
        pending_w2: f64,
    }
    let mut entries = Vec::with_capacity(m_chunks);
    let mut cur_km = 1.0_f64;
    let mut cur_nelson = 0.0_f64;
    let mut cur_a_surv = 0.0_f64;
    let mut cur_a_chaz = 0.0_f64;
    let mut cur_prev_risk = f64::INFINITY;
    let mut cur_pending_w2 = 0.0_f64;
    for sum in &summaries {
        entries.push(ChunkEntry {
            km: cur_km,
            nelson: cur_nelson,
            a_surv: cur_a_surv,
            a_chaz: cur_a_chaz,
            prev_risk: cur_prev_risk,
            pending_w2: cur_pending_w2,
        });
        if sum.has_event {
            let r = if cur_prev_risk.is_infinite() {
                0.0
            } else if sum.last_nrisk == cur_prev_risk {
                1.0
            } else {
                sum.last_nrisk / cur_prev_risk
            };
            cur_a_surv = cur_a_surv * r * sum.p_factor + cur_km * sum.beta;
            cur_a_chaz = cur_a_chaz * r + sum.gamma;
            cur_km *= sum.km_prod;
            cur_nelson += sum.nelson_sum;
            cur_prev_risk = sum.last_nrisk;
            cur_pending_w2 = sum.trailing_w2;
        } else {
            cur_pending_w2 += sum.trailing_w2;
        }
    }

    // Stage 2b: parallel local forward pass writing final `surv`, `cumhaz`, and un-merged variances.
    struct ChunkVarEnd {
        p_sq: f64,
        dep_surv_end: f64,
        dep_chaz_end: f64,
        first_ev: usize,
        last_ev_var_s: f64,
        last_ev_var_c: f64,
        local_p_sq_fallback: Vec<f64>,
    }

    let mut surv = Vec::<f64>::with_capacity(ntime);
    let mut cumhaz = Vec::<f64>::with_capacity(ntime);
    let mut std_surv = Vec::<f64>::with_capacity(ntime);
    let mut std_chaz = Vec::<f64>::with_capacity(ntime);

    let var_ends: Vec<ChunkVarEnd> = {
        let mut s_rem = &mut surv.spare_capacity_mut()[..ntime];
        let mut h_rem = &mut cumhaz.spare_capacity_mut()[..ntime];
        let mut ss_rem = &mut std_surv.spare_capacity_mut()[..ntime];
        let mut sc_rem = &mut std_chaz.spare_capacity_mut()[..ntime];
        let mut tasks = Vec::with_capacity(m_chunks);
        for (c, (ch, sum)) in chunks.into_iter().zip(summaries).enumerate() {
            let len = chunk_lens[c];
            tasks.push((
                c,
                ch,
                sum,
                take_uninit!(s_rem, len),
                take_uninit!(h_rem, len),
                take_uninit!(ss_rem, len),
                take_uninit!(sc_rem, len),
            ));
        }
        tasks
            .into_par_iter()
            .map(|(c, ch, sum, s_dst, h_dst, ss_dst, sc_dst)| {
                let ent = &entries[c];
                let off = t_offsets[c];
                let len = chunk_lens[c];
                let wr_slice = &wt_risk_out[off..off + len];
                let rw2_slice = &sum.risk_w2_after;

                let start_km = ent.km;
                let start_nelson = ent.nelson;
                let mut local_km = 1.0_f64;
                let mut local_nelson = 0.0_f64;
                let mut km = start_km;
                let mut nelson = start_nelson;
                let mut a_surv = ent.a_surv;
                let mut a_chaz = ent.a_chaz;
                let mut previous_risk = ent.prev_risk;
                let mut inv_prev = if previous_risk.is_infinite() {
                    0.0
                } else {
                    1.0 / previous_risk
                };
                let mut pending_w2 = ent.pending_w2;
                let mut local_dep_surv = 0.0_f64;
                let mut local_dep_chaz = 0.0_f64;
                let mut local_p = 1.0_f64;
                let mut cur_var_s = 0.0_f64;
                let mut cur_var_c = 0.0_f64;
                let mut first_ev = len;
                let need_p_sq_vec = c > 0 && ent.km < 1e-80;
                let mut local_p_sq_fallback = if need_p_sq_vec {
                    Vec::with_capacity(len)
                } else {
                    Vec::new()
                };

                for j in 0..len {
                    let d1 = ch.wt_ev[j];
                    if d1 > 0.0 {
                        if first_ev == len {
                            first_ev = j;
                        }
                        if pending_w2 > 0.0 {
                            let scale_s = a_surv * inv_prev;
                            let scale_c = a_chaz * inv_prev;
                            local_dep_surv += pending_w2 * (scale_s * scale_s);
                            local_dep_chaz += pending_w2 * (scale_c * scale_c);
                            pending_w2 = 0.0;
                        }
                        let nrisk = wr_slice[j];
                        let inv_nrisk = 1.0 / nrisk;
                        let hazard = d1 / nrisk;
                        let factor = 1.0 - hazard;
                        let ratio = if nrisk == previous_risk {
                            1.0
                        } else {
                            nrisk * inv_prev
                        };
                        a_surv = a_surv * ratio * factor + km * hazard;
                        a_chaz = a_chaz * ratio - hazard;
                        previous_risk = nrisk;
                        inv_prev = inv_nrisk;
                        local_dep_surv *= factor * factor;
                        local_p *= factor;

                        let ev_s = (a_surv - km) * inv_nrisk;
                        let ce_s = a_surv * inv_nrisk;
                        let ev_c = (a_chaz + 1.0) * inv_nrisk;
                        let ce_c = a_chaz * inv_nrisk;
                        local_dep_surv += ch.ev_w2[j] * (ev_s * ev_s) + ch.ce_w2[j] * (ce_s * ce_s);
                        local_dep_chaz += ch.ev_w2[j] * (ev_c * ev_c) + ch.ce_w2[j] * (ce_c * ce_c);

                        local_nelson += hazard;
                        local_km *= (nrisk - d1) / nrisk;
                        nelson = start_nelson + local_nelson;
                        km = start_km * local_km;
                        let rq = rw2_slice[j] * (inv_nrisk * inv_nrisk);
                        cur_var_s = local_dep_surv + rq * (a_surv * a_surv);
                        cur_var_c = local_dep_chaz + rq * (a_chaz * a_chaz);
                    } else {
                        pending_w2 += ch.ev_w2[j] + ch.ce_w2[j];
                    }
                    s_dst[j].write(km);
                    h_dst[j].write(nelson);
                    if c == 0 {
                        ss_dst[j].write(cur_var_s.sqrt());
                        sc_dst[j].write(cur_var_c.sqrt());
                    } else {
                        ss_dst[j].write(cur_var_s);
                        sc_dst[j].write(cur_var_c);
                        if need_p_sq_vec {
                            local_p_sq_fallback.push(local_p * local_p);
                        }
                    }
                }

                drop(ch);
                drop(sum);
                ChunkVarEnd {
                    p_sq: local_p * local_p,
                    dep_surv_end: local_dep_surv,
                    dep_chaz_end: local_dep_chaz,
                    first_ev,
                    last_ev_var_s: cur_var_s,
                    last_ev_var_c: cur_var_c,
                    local_p_sq_fallback,
                }
            })
            .collect()
    };

    // SAFETY: all `ntime` elements were initialized above.
    unsafe {
        surv.set_len(ntime);
        cumhaz.set_len(ntime);
        std_surv.set_len(ntime);
        std_chaz.set_len(ntime);
    }

    // Prefix scan across chunks for `dep_surv_start`, `dep_chaz_start`, and carried-in SE.
    let mut dep_starts = Vec::with_capacity(m_chunks);
    let mut dep_s = 0.0_f64;
    let mut dep_c = 0.0_f64;
    let mut last_se_s = 0.0_f64;
    let mut last_se_c = 0.0_f64;
    for (c, ve) in var_ends.iter().enumerate() {
        dep_starts.push((dep_s, dep_c, last_se_s, last_se_c));
        let next_dep_s = dep_s * ve.p_sq + ve.dep_surv_end;
        let next_dep_c = dep_c + ve.dep_chaz_end;
        if ve.first_ev < chunk_lens[c] {
            last_se_s = (ve.last_ev_var_s + dep_s * ve.p_sq).sqrt();
            last_se_c = (ve.last_ev_var_c + dep_c).sqrt();
        }
        dep_s = next_dep_s;
        dep_c = next_dep_c;
    }

    // Stage 2c: parallel vectorized variance merge + `sqrt` for chunks 1..
    if m_chunks > 1 {
        let mut ss_rem = &mut std_surv[chunk_lens[0]..];
        let mut sc_rem = &mut std_chaz[chunk_lens[0]..];
        let mut merge_tasks = Vec::with_capacity(m_chunks - 1);
        for (c, &len) in chunk_lens.iter().enumerate().take(m_chunks).skip(1) {
            let (ss_h, ss_t) = ss_rem.split_at_mut(len);
            ss_rem = ss_t;
            let (sc_h, sc_t) = sc_rem.split_at_mut(len);
            sc_rem = sc_t;
            merge_tasks.push((c, ss_h, sc_h));
        }
        merge_tasks.into_par_iter().for_each(|(c, ss_c, sc_c)| {
            let (dep_s_in, dep_c_in, carry_se_s, carry_se_c) = dep_starts[c];
            let ve = &var_ends[c];
            let fe = ve.first_ev;
            for j in 0..fe {
                ss_c[j] = carry_se_s;
                sc_c[j] = carry_se_c;
            }
            if fe < ss_c.len() {
                if ve.local_p_sq_fallback.is_empty() {
                    let inv_km0 = 1.0 / entries[c].km;
                    let off = t_offsets[c];
                    let surv_c = &surv[off..off + ss_c.len()];
                    for j in fe..ss_c.len() {
                        let ratio = surv_c[j] * inv_km0;
                        ss_c[j] = (ss_c[j] + dep_s_in * (ratio * ratio)).sqrt();
                        sc_c[j] = (sc_c[j] + dep_c_in).sqrt();
                    }
                } else {
                    for j in fe..ss_c.len() {
                        ss_c[j] = (ss_c[j] + dep_s_in * ve.local_p_sq_fallback[j]).sqrt();
                        sc_c[j] = (sc_c[j] + dep_c_in).sqrt();
                    }
                }
            }
        });
    }

    Some(CurveFit {
        time: dtime_out,
        n_risk: n_risk_out,
        n_event: n_event_out,
        n_censor: n_censor_out,
        n_enter: None,
        wt_risk: wt_risk_out,
        wt_event: wt_event_out,
        wt_censor: wt_censor_out,
        wt_enter: None,
        surv,
        cumhaz,
        std_surv,
        std_chaz,
        influence_surv: None,
        influence_chaz: None,
    })
}

/// Fast path for weighted, right-censored, non-reverse, independent-cluster
/// Kaplan-Meier with Nelson-Aalen hazard and normal-range weights.
fn kernel_weighted_right_independent(
    time2: &[f64],
    status: &[i32],
    wt: &[f64],
    sort2: &[usize],
    options: KernelOptions,
) -> Option<CurveFit> {
    let nused = sort2.len();
    if nused >= 16_384 && rayon::current_num_threads() > 1 {
        return kernel_weighted_right_independent_parallel(
            time2,
            status,
            wt,
            sort2,
            options.need_unweighted,
        );
    }
    let mut dtime = Vec::with_capacity(nused);
    let mut prev = f64::NAN;
    for &i2 in sort2 {
        let t = time2[i2];
        if t != prev {
            dtime.push(t);
            prev = t;
        }
    }
    let ntime = dtime.len();
    let mut n_risk = if options.need_unweighted {
        vec![0.0; ntime]
    } else {
        Vec::new()
    };
    let mut n_event = if options.need_unweighted {
        vec![0.0; ntime]
    } else {
        Vec::new()
    };
    let mut n_censor = if options.need_unweighted {
        vec![0.0; ntime]
    } else {
        Vec::new()
    };
    let mut wt_risk = vec![0.0; ntime];
    let mut wt_event = vec![0.0; ntime];
    let mut wt_censor = vec![0.0; ntime];
    let mut ev_w2 = vec![0.0; ntime];
    let mut ce_w2 = vec![0.0; ntime];
    let mut risk_w2_after = vec![0.0; ntime];

    let (mut min_pos_w, mut max_w) = (f64::INFINITY, 0.0_f64);
    {
        let (mut person2, mut n1, mut wt1, mut sum_w2) = (nused, 0.0, 0.0, 0.0);
        for k in (0..ntime).rev() {
            let tk = dtime[k];
            risk_w2_after[k] = sum_w2;
            let (mut n2, mut n3, mut wt2, mut wt3, mut ew2, mut cw2) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            while person2 > 0 {
                let i2 = sort2[person2 - 1];
                if time2[i2] < tk {
                    break;
                }
                let w = wt[i2];
                if w > max_w {
                    max_w = w;
                }
                if w > 0.0 && w < min_pos_w {
                    min_pos_w = w;
                }
                let ww = w * w;
                n1 += 1.0;
                wt1 += w;
                sum_w2 += ww;
                if status[i2] == 1 {
                    n2 += 1.0;
                    wt2 += w;
                    ew2 += ww;
                } else {
                    n3 += 1.0;
                    wt3 += w;
                    cw2 += ww;
                }
                person2 -= 1;
            }
            if options.need_unweighted {
                n_risk[k] = n1;
                n_event[k] = n2;
                n_censor[k] = n3;
            }
            wt_risk[k] = wt1;
            wt_event[k] = wt2;
            wt_censor[k] = wt3;
            ev_w2[k] = ew2;
            ce_w2[k] = cw2;
        }
    }
    if !(max_w == 0.0 || (max_w <= 1e40 && min_pos_w >= 1e-40 && max_w <= min_pos_w * 1e12)) {
        return None;
    }

    let mut surv = vec![0.0; ntime];
    let mut cumhaz = vec![0.0; ntime];
    let mut std_surv = vec![0.0; ntime];
    let mut std_chaz = vec![0.0; ntime];

    let (mut previous_risk, mut inv_prev) = (f64::INFINITY, 0.0_f64);
    let (mut a_surv, mut a_chaz, mut pending_w2) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut departed_surv, mut departed_chaz) = (0.0_f64, 0.0_f64);
    let (mut s_surv, mut s_chaz, mut km, mut nelson) = (0.0_f64, 0.0_f64, 1.0_f64, 0.0_f64);

    for i in 0..ntime {
        let d1 = wt_event[i];
        if d1 > 0.0 {
            if pending_w2 > 0.0 {
                let (scale_s, scale_c) = (a_surv * inv_prev, a_chaz * inv_prev);
                departed_surv += pending_w2 * (scale_s * scale_s);
                departed_chaz += pending_w2 * (scale_c * scale_c);
                pending_w2 = 0.0;
            }
            let nrisk = wt_risk[i];
            let inv_nrisk = 1.0 / nrisk;
            let hazard = d1 / nrisk;
            let factor = 1.0 - hazard;
            let ratio = if nrisk == previous_risk {
                1.0
            } else {
                nrisk * inv_prev
            };
            a_surv = a_surv * ratio * factor + km * hazard;
            a_chaz = a_chaz * ratio - hazard;
            previous_risk = nrisk;
            inv_prev = inv_nrisk;
            departed_surv *= factor * factor;

            let (ev_s, ce_s) = ((a_surv - km) * inv_nrisk, a_surv * inv_nrisk);
            let (ev_c, ce_c) = ((a_chaz + 1.0) * inv_nrisk, a_chaz * inv_nrisk);
            departed_surv += ev_w2[i] * (ev_s * ev_s) + ce_w2[i] * (ce_s * ce_s);
            departed_chaz += ev_w2[i] * (ev_c * ev_c) + ce_w2[i] * (ce_c * ce_c);

            nelson += hazard;
            km *= (nrisk - d1) / nrisk;
            let rq = risk_w2_after[i] * (inv_nrisk * inv_nrisk);
            s_surv = (departed_surv + rq * (a_surv * a_surv)).sqrt();
            s_chaz = (departed_chaz + rq * (a_chaz * a_chaz)).sqrt();
        } else {
            pending_w2 += ev_w2[i] + ce_w2[i];
        }
        surv[i] = km;
        cumhaz[i] = nelson;
        std_surv[i] = s_surv;
        std_chaz[i] = s_chaz;
    }

    Some(CurveFit {
        time: dtime,
        n_risk,
        n_event,
        n_censor,
        n_enter: None,
        wt_risk,
        wt_event,
        wt_censor,
        wt_enter: None,
        surv,
        cumhaz,
        std_surv,
        std_chaz,
        influence_surv: None,
        influence_chaz: None,
    })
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

    let compute_se = options.se_fit || data.cluster.is_some();
    let mut surv = vec![0.0; ntime];
    let mut cumhaz = vec![0.0; ntime];
    let mut std_surv = if compute_se {
        vec![0.0; ntime]
    } else {
        Vec::new()
    };
    let mut std_chaz = if compute_se {
        vec![0.0; ntime]
    } else {
        Vec::new()
    };
    {
        let mut nelson = 0.0;
        let mut km = 1.0;
        let mut v1 = 0.0;
        let mut v2 = 0.0;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let need_model_se = options.se_fit && data.cluster.is_none();
        for i in 0..ntime {
            let (d0, d1, nrisk) = event_terms(i);
            if d0 > 0.0 && d1 > 0.0 {
                match options.ctype {
                    HazardType::NelsonAalen => {
                        nelson += d1 / nrisk;
                        if need_model_se {
                            v2 += d1 / (nrisk * nrisk);
                            s2 = v2.sqrt();
                        }
                    }
                    HazardType::FlemingHarrington => {
                        let mut j = 0.0;
                        while j < d0 {
                            let dtemp = nrisk - j * d1 / d0;
                            nelson += d1 / (d0 * dtemp);
                            if need_model_se {
                                v2 += d1 / (d0 * dtemp * dtemp);
                            }
                            j += 1.0;
                        }
                        if need_model_se {
                            s2 = v2.sqrt();
                        }
                    }
                }
                if options.stype == SurvType::KaplanMeier {
                    km *= (nrisk - d1) / nrisk;
                    if need_model_se {
                        v1 += d1 / (nrisk * (nrisk - d1));
                        s1 = v1.sqrt();
                    }
                }
            }
            cumhaz[i] = nelson;
            match options.stype {
                SurvType::KaplanMeier => {
                    surv[i] = km;
                    if need_model_se {
                        std_surv[i] = s1;
                        std_chaz[i] = s2;
                    }
                }
                SurvType::ExpCumhaz => {
                    surv[i] = (-nelson).exp();
                    if need_model_se {
                        std_surv[i] = s2;
                        std_chaz[i] = s2;
                    }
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

    if !options.need_unweighted {
        n_risk = Vec::new();
        n_event = Vec::new();
        n_censor = Vec::new();
        n_enter = None;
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
    if codes.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let use_par = codes.len() >= 16_384 && rayon::current_num_threads() > 1;
    let scan_slice = |ch: &[i32]| {
        let (mut lo, mut hi, mut mask) = (ch[0], ch[0], 0u64);
        for &c in ch {
            lo = lo.min(c);
            hi = hi.max(c);
            if (c as u32) < 64 {
                mask |= 1u64 << (c as u32);
            }
        }
        (lo, hi, mask)
    };
    let (min_v, max_v, small_mask) = if use_par {
        let chunk = (codes.len() / (rayon::current_num_threads() * 2)).max(4096);
        codes.par_chunks(chunk).map(scan_slice).reduce(
            || (i32::MAX, i32::MIN, 0u64),
            |(lo1, hi1, m1), (lo2, hi2, m2)| (lo1.min(lo2), hi1.max(hi2), m1 | m2),
        )
    } else {
        scan_slice(codes)
    };
    if min_v == max_v {
        return (vec![min_v], vec![0; codes.len()]);
    }
    let map_codes = |f: &(dyn Fn(i32) -> usize + Sync)| -> Vec<usize> {
        if use_par {
            codes.par_iter().map(|&c| f(c)).collect()
        } else {
            codes.iter().map(|&c| f(c)).collect()
        }
    };
    if min_v >= 0 && max_v < 64 {
        let mut table = [0u32; 64];
        let mut levels = Vec::with_capacity(small_mask.count_ones() as usize);
        let mut bits = small_mask;
        while bits != 0 {
            let v = bits.trailing_zeros() as usize;
            table[v] = levels.len() as u32;
            levels.push(v as i32);
            bits &= bits - 1;
        }
        return (levels, map_codes(&|c| table[c as usize] as usize));
    }
    let span = (max_v as i64 - min_v as i64) as u64 + 1;
    if span <= codes.len().max(4096) as u64 && span <= 262_144 {
        let min_i64 = min_v as i64;
        let mut table = vec![u32::MAX; span as usize];
        for &c in codes {
            table[(c as i64 - min_i64) as usize] = 0;
        }
        let mut levels = Vec::new();
        for (offset, slot) in table.iter_mut().enumerate() {
            if *slot == 0 {
                *slot = levels.len() as u32;
                levels.push((min_i64 + offset as i64) as i32);
            }
        }
        return (
            levels,
            map_codes(&|c| table[(c as i64 - min_i64) as usize] as usize),
        );
    }

    let mut levels = codes.to_vec();
    if use_par {
        levels.par_sort_unstable();
    } else {
        levels.sort_unstable();
    }
    levels.dedup();
    let index = map_codes(&|code| {
        levels
            .binary_search(&code)
            .expect("strata code is one of its own levels")
    });
    (levels, index)
}

pub(crate) fn rows_by_curve(x: &[usize], n_curves: usize) -> Vec<Vec<usize>> {
    if n_curves == 1 {
        return vec![(0..x.len()).collect()];
    }
    let mut counts = vec![0usize; n_curves];
    for &curve in x {
        counts[curve] += 1;
    }
    let mut rows: Vec<Vec<usize>> = counts.into_iter().map(Vec::with_capacity).collect();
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
        let sort1 = start.map(|start| {
            if start.windows(2).all(|w| w[0] <= w[1]) {
                (0..n).collect()
            } else {
                sorted_indices_by(start)
            }
        });
        let sort2 = if reverse {
            let mut sort2: Vec<usize> = (0..n).collect();
            sort2.sort_by(|&a, &b| {
                time[a]
                    .partial_cmp(&time[b])
                    .expect("validated times contain no NaNs")
                    .then_with(|| status[b].cmp(&status[a]))
            });
            sort2
        } else if time.windows(2).all(|w| w[0] <= w[1]) {
            (0..n).collect()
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
        let sort1 = start.map(|start| {
            if keep.windows(2).all(|w| start[w[0]] <= start[w[1]]) {
                keep.clone()
            } else {
                ordered_subset(&keep, start, single)
            }
        });
        let sort2 = if reverse {
            let mut sort2 = keep.clone();
            sort2.sort_by(|&a, &b| {
                time[a]
                    .partial_cmp(&time[b])
                    .expect("validated times contain no NaNs")
                    .then_with(|| status[b].cmp(&status[a]))
            });
            sort2
        } else if keep.windows(2).all(|w| time[w[0]] <= time[w[1]]) {
            keep.clone()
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
    if single || time.len() <= PARALLEL_THRESHOLD_LARGE {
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
    let tolerance = f64::EPSILON.sqrt();
    if weights.len() >= 16_384 && rayon::current_num_threads() > 1 {
        let chunk = (weights.len() / (rayon::current_num_threads() * 2)).max(4096);
        let (count, abs_sum, diff_sum) = weights
            .par_chunks(chunk)
            .map(|ch| {
                let mut c = 0usize;
                let mut a = 0.0_f64;
                let mut d = 0.0_f64;
                for &w in ch {
                    if w != 1.0 {
                        c += 1;
                        a += w.abs();
                        d += (w - 1.0).abs();
                    }
                }
                (c, a, d)
            })
            .reduce(
                || (0usize, 0.0, 0.0),
                |(c1, a1, d1), (c2, a2, d2)| (c1 + c2, a1 + a2, d1 + d2),
            );
        if count == 0 {
            return false;
        }
        if abs_sum.is_finite() && diff_sum.is_finite() {
            let n = count as f64;
            let scale = abs_sum / n;
            let scale = if scale.is_finite() && scale > tolerance {
                scale
            } else {
                1.0
            };
            let difference = (diff_sum / scale) / n;
            // Only fall back to exact sequential summation if near the decision boundary.
            if difference > tolerance * 1.01 {
                return true;
            }
            if difference < tolerance * 0.99 {
                return false;
            }
        }
    }
    let n = weights.iter().filter(|&&weight| weight != 1.0).count();
    if n == 0 {
        return false;
    }
    let n = n as f64;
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
    let n = rows.map_or(weights.len(), <[usize]>::len) as f64;
    // A tied hazard variance can multiply a squared risk total by n.
    let largest_safe = (f64::MAX / n).sqrt() / n;
    let smallest_safe = f64::MIN_POSITIVE.sqrt();
    let (largest, smallest) = match rows {
        None if weights.len() >= 16_384 && rayon::current_num_threads() > 1 => {
            let chunk = (weights.len() / (rayon::current_num_threads() * 2)).max(4096);
            weights
                .par_chunks(chunk)
                .map(|ch| {
                    let mut hi = 0.0_f64;
                    let mut lo = f64::INFINITY;
                    for &w in ch {
                        if w > hi {
                            hi = w;
                        }
                        if w > 0.0 && w < lo {
                            lo = w;
                        }
                    }
                    (hi, lo)
                })
                .reduce(
                    || (0.0, f64::INFINITY),
                    |(h1, l1), (h2, l2)| (h1.max(h2), l1.min(l2)),
                )
        }
        None => {
            let largest = weights.iter().copied().fold(0.0, f64::max);
            if largest == 0.0 || (smallest_safe..=largest_safe).contains(&largest) {
                return 1.0;
            }
            let smallest = weights
                .iter()
                .copied()
                .filter(|&weight| weight > 0.0)
                .fold(f64::INFINITY, f64::min);
            (largest, smallest)
        }
        Some(rows) => {
            let largest = rows.iter().map(|&row| weights[row]).fold(0.0, f64::max);
            if largest == 0.0 || (smallest_safe..=largest_safe).contains(&largest) {
                return 1.0;
            }
            let smallest = rows
                .iter()
                .map(|&row| weights[row])
                .filter(|&weight| weight > 0.0)
                .fold(f64::INFINITY, f64::min);
            (largest, smallest)
        }
    };
    if largest == 0.0 || (smallest_safe..=largest_safe).contains(&largest) {
        return 1.0;
    }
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

/// Bijective order-preserving map from `f64` (matching `f64::total_cmp`) to `u64`.
#[inline(always)]
pub(crate) fn f64_to_sortable_u64(x: f64) -> u64 {
    let bits = x.to_bits();
    let mask = ((bits as i64) >> 63) as u64 | (1u64 << 63);
    bits ^ mask
}

#[inline(always)]
pub(crate) fn sortable_u64_to_f64(key: u64) -> f64 {
    let mask = (((!key) as i64) >> 63) as u64 | (1u64 << 63);
    f64::from_bits(key ^ mask)
}

pub(crate) struct AeqSortedStats {
    pub unique_count: usize,
    pub total_abs: f64,
    pub min_dy: f64,
    pub first_finite: f64,
    pub last_finite: f64,
}

/// Parallel (for large inputs) scan of sorted `(sortable_u64, u32)` pairs computing
/// unique finite count, sum of absolute unique finite values, min adjacent diff, and endpoints.
pub(crate) fn scan_sorted_aeq_stats<T: Sync>(
    items: &[T],
    key: impl Fn(&T) -> u64 + Sync,
) -> AeqSortedStats {
    let scan_slice = |start: usize, end: usize| {
        let mut prev_finite = (start > 0)
            .then(|| sortable_u64_to_f64(key(&items[start - 1])))
            .filter(|v| v.is_finite());
        let (mut unique, mut total_abs, mut min_dy) = (0usize, 0.0_f64, f64::INFINITY);
        let (mut first_f, mut last_f) = (None, None);
        for item in &items[start..end] {
            let v = sortable_u64_to_f64(key(item));
            if v.is_finite() && prev_finite != Some(v) {
                if let Some(pf) = prev_finite {
                    min_dy = min_dy.min(v - pf);
                }
                if first_f.is_none() {
                    first_f = Some(v);
                }
                last_f = Some(v);
                prev_finite = Some(v);
                unique += 1;
                total_abs += v.abs();
            }
        }
        (unique, total_abs, min_dy, first_f, last_f)
    };
    let n = items.len();
    if n >= 16_384 && rayon::current_num_threads() > 1 {
        let chunk = (n / (rayon::current_num_threads() * 2)).max(4096);
        let parts: Vec<_> = (0..n.div_ceil(chunk))
            .into_par_iter()
            .map(|c| scan_slice(c * chunk, ((c + 1) * chunk).min(n)))
            .collect();
        let (mut unique_count, mut total_abs, mut min_dy) = (0usize, 0.0_f64, f64::INFINITY);
        let (mut first_finite, mut last_finite, mut seen) = (0.0_f64, 0.0_f64, false);
        for (u, ta, md, ff, lf) in parts {
            unique_count += u;
            total_abs += ta;
            min_dy = min_dy.min(md);
            if let Some(f) = ff {
                if !seen {
                    first_finite = f;
                    seen = true;
                }
                last_finite = lf.unwrap();
            }
        }
        return AeqSortedStats {
            unique_count,
            total_abs,
            min_dy,
            first_finite,
            last_finite,
        };
    }
    let (unique_count, total_abs, min_dy, first_f, last_f) = scan_slice(0, n);
    AeqSortedStats {
        unique_count,
        total_abs,
        min_dy,
        first_finite: first_f.unwrap_or(0.0),
        last_finite: last_f.unwrap_or(0.0),
    }
}

pub(crate) fn exact_aeq_mean_abs<T>(
    items: &[T],
    stats: &AeqSortedStats,
    key: impl Fn(&T) -> u64,
) -> f64 {
    if stats.total_abs.is_finite() {
        let mut total_abs = 0.0_f64;
        let mut prev: Option<f64> = None;
        for item in items {
            let v = sortable_u64_to_f64(key(item));
            if v.is_finite() && prev != Some(v) {
                total_abs += v.abs();
                prev = Some(v);
            }
        }
        if total_abs.is_finite() {
            return total_abs / stats.unique_count as f64;
        }
    }
    let largest = stats.first_finite.abs().max(stats.last_finite.abs());
    let mut scaled_sum = 0.0_f64;
    let mut prev = None;
    for item in items {
        let v = sortable_u64_to_f64(key(item));
        if v.is_finite() && prev != Some(v) {
            scaled_sum += v.abs() / largest;
            prev = Some(v);
        }
    }
    (scaled_sum / stats.unique_count as f64) * largest
}

/// Returns `Some((mean_abs, stats))` when sorted `items` contain at least one near-tie
/// within `DEFAULT_TOLERANCE`; returns `None` when no snapping is required.
pub(crate) fn resolve_aeq_mean_abs<T: Sync>(
    items: &[T],
    key: impl Fn(&T) -> u64 + Sync,
) -> Option<(f64, AeqSortedStats)> {
    let tol = DEFAULT_TOLERANCE;
    let stats = scan_sorted_aeq_stats(items, &key);
    if stats.unique_count < 2 {
        return None;
    }
    let mut mean_abs = if stats.total_abs.is_finite() {
        stats.total_abs / stats.unique_count as f64
    } else {
        exact_aeq_mean_abs(items, &stats, &key)
    };
    if stats.min_dy > tol {
        let ratio = stats.min_dy / mean_abs;
        if (ratio - tol).abs() <= tol * 1e-10 {
            mean_abs = exact_aeq_mean_abs(items, &stats, &key);
        }
    }
    (stats.min_dy <= tol || stats.min_dy / mean_abs <= tol).then_some((mean_abs, stats))
}

#[inline]
fn snap_to_cuts(x: f64, cuts: &[f64]) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let index = cuts.partition_point(|&cut| cut <= x);
    if index == 0 {
        f64::NAN
    } else {
        cuts[index - 1]
    }
}

pub(crate) type AeqCowPair<'a> = (Option<Cow<'a, [f64]>>, Cow<'a, [f64]>);

/// Exact-semantics, zero-copy fast path for `aeq_counting(start, stop)`.
pub(crate) fn aeq_counting_cow<'a>(
    start: Option<&'a [f64]>,
    stop: &'a [f64],
) -> SurvivalResult<AeqCowPair<'a>> {
    const SAFE_INT_LIMIT: f64 = 60_000_000.0;
    let tol = DEFAULT_TOLERANCE;

    let is_safe_ints = |s: &[f64]| {
        s.iter()
            .all(|&v| !v.is_finite() || (v == v.trunc() && v.abs() <= SAFE_INT_LIMIT))
    };
    if is_safe_ints(stop) && start.is_none_or(is_safe_ints) {
        return Ok((start.map(Cow::Borrowed), Cow::Borrowed(stop)));
    }

    if start.is_none() {
        let mut sorted = true;
        let mut prev = f64::NEG_INFINITY;
        let mut prev_finite: Option<f64> = None;
        let (mut unique_count, mut total_abs, mut min_dy) = (0usize, 0.0_f64, f64::INFINITY);
        for &v in stop {
            if v < prev {
                sorted = false;
                break;
            }
            prev = v;
            if v.is_finite() && prev_finite != Some(v) {
                if let Some(pf) = prev_finite {
                    min_dy = min_dy.min(v - pf);
                }
                prev_finite = Some(v);
                unique_count += 1;
                total_abs += v.abs();
            }
        }
        if sorted {
            if unique_count < 2 {
                return Ok((None, Cow::Borrowed(stop)));
            }
            if total_abs.is_finite() {
                let mean_abs = total_abs / unique_count as f64;
                if min_dy > tol && min_dy / mean_abs > tol {
                    return Ok((None, Cow::Borrowed(stop)));
                }
            }
        }
    }

    let total_len = stop.len() + start.map_or(0, <[f64]>::len);
    let mut keys: Vec<u64> = Vec::with_capacity(total_len);
    for slice in start.into_iter().chain(std::iter::once(stop)) {
        keys.extend(
            slice
                .iter()
                .filter(|v| v.is_finite())
                .map(|&v| f64_to_sortable_u64(v)),
        );
    }
    if keys.len() >= 8192 && rayon::current_num_threads() > 1 {
        keys.par_sort_unstable();
    } else {
        keys.sort_unstable();
    }

    let Some((_, stats)) = resolve_aeq_mean_abs(&keys, |&k| k) else {
        return Ok((start.map(Cow::Borrowed), Cow::Borrowed(stop)));
    };
    let mean_abs = exact_aeq_mean_abs(&keys, &stats, |&k| k);

    let mut cuts = Vec::with_capacity(stats.unique_count);
    let mut prev: Option<f64> = None;
    for &k in &keys {
        let v = sortable_u64_to_f64(k);
        if prev != Some(v) {
            if prev.is_none_or(|pf| {
                let dy = v - pf;
                !(dy <= tol || dy / mean_abs <= tol)
            }) {
                cuts.push(v);
            }
            prev = Some(v);
        }
    }
    let use_par = total_len >= 8192 && rayon::current_num_threads() > 1;
    let map_snap = |s: &[f64]| -> Vec<f64> {
        if use_par {
            s.par_iter().map(|&t| snap_to_cuts(t, &cuts)).collect()
        } else {
            s.iter().map(|&t| snap_to_cuts(t, &cuts)).collect()
        }
    };
    let new_stop = map_snap(stop);
    let new_start = start.map(map_snap);
    if let (Some(orig_s), Some(ns)) = (start, &new_start)
        && orig_s
            .iter()
            .zip(stop)
            .zip(ns.iter().zip(&new_stop))
            .any(|((&os, &orig_t), (&s, &t))| s == t && os != orig_t)
    {
        return Err(SurvivalError::invalid_input(
            "aeqSurv exception, an interval has effective length 0",
        ));
    }
    Ok((new_start.map(Cow::Owned), Cow::Owned(new_stop)))
}

/// Fused single-sort `aeq_counting` + ascending stable order for right-censored data
/// (both unstratified `strata = None` and stratified `strata = Some(...)`).
pub(crate) fn aeq_and_order_right_stratified<'a>(
    stop: &'a [f64],
    strata: Option<&[usize]>,
    n_curves: usize,
    timefix: bool,
) -> (Cow<'a, [f64]>, Vec<Vec<usize>>) {
    let n = stop.len();
    let single = n_curves <= 1 || strata.is_none_or(<[usize]>::is_empty);
    if n == 0 {
        return (Cow::Borrowed(stop), vec![Vec::new(); n_curves.max(1)]);
    }
    if stop.windows(2).all(|w| w[1] >= w[0]) {
        let mut buckets = if single {
            vec![(0..n).collect()]
        } else {
            rows_by_curve(strata.unwrap(), n_curves)
        };
        if !timefix {
            return (Cow::Borrowed(stop), buckets);
        }
        let (_, fixed) = aeq_counting_cow(None, stop).expect("right-censored aeq never errors");
        if matches!(fixed, Cow::Borrowed(_)) {
            return (fixed, buckets);
        }
        for bucket in &mut buckets {
            *bucket = ordered_subset(bucket, &fixed, single);
        }
        return (fixed, buckets);
    }

    if n <= u32::MAX as usize && n_curves <= u32::MAX as usize {
        // Pack `stratum` into the 4 padding bytes of `(u64, u32)` (still 16 bytes).
        #[repr(C)]
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        struct StrataPair {
            key: u64,
            idx: u32,
            stratum: u32,
        }

        let use_par = n >= 16_384 && rayon::current_num_threads() > 1;
        let strata_slice = strata.unwrap_or(&[]);
        let make_pair = |i: usize| StrataPair {
            key: f64_to_sortable_u64(stop[i]),
            idx: i as u32,
            stratum: if single { 0 } else { strata_slice[i] as u32 },
        };
        let mut pairs: Vec<StrataPair> = if use_par {
            (0..n).into_par_iter().map(make_pair).collect()
        } else {
            (0..n).map(make_pair).collect()
        };
        if n >= 8192 && rayon::current_num_threads() > 1 {
            pairs.par_sort_unstable();
        } else {
            pairs.sort_unstable();
        }

        let snapped = if timefix && let Some((_, stats)) = resolve_aeq_mean_abs(&pairs, |p| p.key) {
            let tol = DEFAULT_TOLERANCE;
            let mean_abs = exact_aeq_mean_abs(&pairs, &stats, |p| p.key);
            let mut new_stop = stop.to_vec();
            let (mut cur_cut, mut prev, mut started) =
                (stats.first_finite, stats.first_finite, false);
            for p in &pairs {
                let v = sortable_u64_to_f64(p.key);
                if !v.is_finite() {
                    continue;
                }
                if !started {
                    started = true;
                    cur_cut = v;
                    prev = v;
                } else if v != prev {
                    let dy = v - prev;
                    if !(dy <= tol || dy / mean_abs <= tol) {
                        cur_cut = v;
                    }
                    prev = v;
                }
                new_stop[p.idx as usize] = cur_cut;
            }
            Some(new_stop)
        } else {
            None
        };

        if let Some(new_stop) = snapped {
            let mut buckets = if single {
                vec![(0..n).collect()]
            } else {
                rows_by_curve(strata_slice, n_curves)
            };
            if single {
                buckets[0] = ordered_subset(&buckets[0], &new_stop, true);
            } else if use_par {
                buckets
                    .par_iter_mut()
                    .for_each(|b| *b = ordered_subset(b, &new_stop, false));
            } else {
                for b in &mut buckets {
                    *b = ordered_subset(b, &new_stop, false);
                }
            }
            return (Cow::Owned(new_stop), buckets);
        }

        if single {
            let order: Vec<usize> = if use_par {
                pairs.par_iter().map(|p| p.idx as usize).collect()
            } else {
                pairs.into_iter().map(|p| p.idx as usize).collect()
            };
            return (Cow::Borrowed(stop), vec![order]);
        }

        if use_par && n_curves <= 64 {
            let n_chunks = (rayon::current_num_threads() * 2).min(n / 4096).max(2);
            let chunk_size = n.div_ceil(n_chunks);
            let chunk_counts: Vec<[usize; 64]> = pairs
                .par_chunks(chunk_size)
                .map(|ch| {
                    let mut c = [0usize; 64];
                    for p in ch {
                        c[p.stratum as usize] += 1;
                    }
                    c
                })
                .collect();
            let mut totals = vec![0usize; n_curves];
            for cc in &chunk_counts {
                for s in 0..n_curves {
                    totals[s] += cc[s];
                }
            }
            let mut buckets: Vec<Vec<usize>> =
                totals.iter().map(|&len| Vec::with_capacity(len)).collect();
            {
                let mut rem: Vec<&mut [MaybeUninit<usize>]> = buckets
                    .iter_mut()
                    .zip(&totals)
                    .map(|(b, &len)| &mut b.spare_capacity_mut()[..len])
                    .collect();
                let mut tasks = Vec::with_capacity(chunk_counts.len());
                for (ch, cc) in pairs.chunks(chunk_size).zip(&chunk_counts) {
                    let slices: Vec<_> = (0..n_curves)
                        .map(|s| {
                            let full = std::mem::take(&mut rem[s]);
                            let (head, tail) = full.split_at_mut(cc[s]);
                            rem[s] = tail;
                            head
                        })
                        .collect();
                    tasks.push((ch, slices));
                }
                tasks.into_par_iter().for_each(|(ch, mut slices)| {
                    let mut pos = [0usize; 64];
                    for p in ch {
                        let s = p.stratum as usize;
                        slices[s][pos[s]].write(p.idx as usize);
                        pos[s] += 1;
                    }
                });
            }
            for (b, &len) in buckets.iter_mut().zip(&totals) {
                // SAFETY: every slot in `0..len` was written across the chunks above.
                unsafe { b.set_len(len) };
            }
            return (Cow::Borrowed(stop), buckets);
        }

        let mut counts = vec![0usize; n_curves];
        for &s in strata_slice {
            counts[s] += 1;
        }
        let mut buckets: Vec<Vec<usize>> = counts.into_iter().map(Vec::with_capacity).collect();
        for p in &pairs {
            buckets[p.stratum as usize].push(p.idx as usize);
        }
        return (Cow::Borrowed(stop), buckets);
    }

    let (_, fixed) = if timefix {
        aeq_counting_cow(None, stop).expect("right-censored aeq never errors")
    } else {
        (None, Cow::Borrowed(stop))
    };
    let mut buckets = if single {
        vec![(0..n).collect()]
    } else {
        rows_by_curve(strata.unwrap(), n_curves)
    };
    for bucket in &mut buckets {
        *bucket = ordered_subset(bucket, &fixed, single);
    }
    (fixed, buckets)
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
    let (strata_levels, curve_of) = match data.strata.as_deref() {
        Some(strata) => strata_index(Some(strata), n_all),
        None => (vec![0], Vec::new()),
    };
    let n_curves = strata_levels.len();
    let fused_right = !counting && options.start_time.is_none() && !options.reverse;
    let (start_cow, time_cow, precomputed_buckets) = if fused_right
        && (n_curves == 1
            || (options.timefix && n_curves <= 256 && data.cluster.is_none() && data.id.is_none()))
    {
        let (time_c, buckets) = aeq_and_order_right_stratified(
            &data.time,
            (n_curves > 1).then_some(curve_of.as_slice()),
            n_curves,
            options.timefix,
        );
        (None, time_c, Some(buckets))
    } else if options.timefix {
        let (s, t) = aeq_counting_cow(data.start.as_deref(), &data.time)?;
        (s, t, None)
    } else {
        (
            data.start.as_deref().map(Cow::Borrowed),
            Cow::Borrowed(data.time.as_slice()),
            None,
        )
    };
    let start: Option<&[f64]> = start_cow.as_deref();
    let time: &[f64] = time_cow.as_ref();

    let t0 = match options.start_time {
        Some(start_time) => {
            if start_time.is_nan() {
                return Err(SurvivalError::invalid_input(
                    "start.time must be a single numeric value",
                ));
            }
            start_time
        }
        None => {
            if start.is_none()
                && let Some(buckets) = &precomputed_buckets
            {
                buckets
                    .iter()
                    .filter_map(|b| b.first().map(|&idx| time[idx]))
                    .fold(0.0_f64, f64::min)
            } else {
                start
                    .into_iter()
                    .flatten()
                    .chain(time)
                    .fold(0.0_f64, |acc, &t| acc.min(t))
            }
        }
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
    let x: Option<Cow<'_, [usize]>> = if curve_of.is_empty() {
        None
    } else {
        Some(retained_rows(&curve_of, rows))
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
                    .is_some_and(|w| w.iter().any(|v| *v != v.floor()))
                || ids.as_ref().is_some_and(|(codes, labels)| {
                    let mut seen = vec![false; labels.len()];
                    codes
                        .iter()
                        .zip(status.iter())
                        .any(|(&id, &event)| event == 1 && std::mem::replace(&mut seen[id], true))
                })
        });
    let implicit_independent_robust = robust
        && !counting
        && influence == InfluenceRequest::None
        && data.cluster.is_none()
        && ids.is_none();
    let cluster_data;
    let cluster = if !robust {
        influence = InfluenceRequest::None;
        None
    } else if let Some(source) = &data.cluster {
        cluster_data = first_appearance_codes(&retained_rows(source, rows));
        Some(&cluster_data)
    } else if ids.is_some() {
        ids.as_ref()
    } else if implicit_independent_robust {
        None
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

    let inputs = if let Some(buckets) = precomputed_buckets {
        buckets
            .into_iter()
            .map(|sort2| CurveInput {
                keep: None,
                rows: CurveRows { sort1: None, sort2 },
            })
            .collect()
    } else {
        curve_inputs(
            x.as_deref(),
            n,
            n_curves,
            start.as_deref(),
            &time,
            &status,
            options.reverse,
        )
    };
    let n_used: Vec<usize> = inputs.iter().map(|input| input.rows.sort2.len()).collect();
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
    let kernel_options = KernelOptions {
        stype: options.stype,
        ctype: options.ctype,
        se_fit: options.se_fit,
        influence,
        reverse: options.reverse,
        entry,
        need_unweighted: addcounts,
    };
    let mut weight_scales = Vec::new();
    let mut curves = Vec::with_capacity(n_curves);
    for (curve, CurveInput { keep, rows }) in inputs.into_iter().enumerate() {
        if rows.sort2.is_empty() {
            continue;
        }
        let curve_rows_opt = (n_curves > 1).then(|| keep.as_deref().unwrap_or(&rows.sort2));
        if let Some(weights) = &mut weights {
            let scale = curve_weight_scale(curve_rows_opt, weights);
            if scale != 1.0 {
                weight_scales.resize(n_curves, 1.0);
                weight_scales[curve] = scale;
                let weights = weights.to_mut();
                match curve_rows_opt {
                    Some(curve_rows) => {
                        for &row in curve_rows {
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
                let curve_rows = curve_rows_opt.expect("multi-curve input has row indices");
                count_unique(curve_rows.iter().map(|&i| codes[i]))
            };
        }
        let curve_clusters = match (cluster, &mut renumbering) {
            (Some((codes, labels)), Some(renumbering)) => {
                let curve_rows = curve_rows_opt.expect("multi-curve input has row indices");
                let (renumbered, unique) =
                    renumbering.renumber(curve_rows.iter().map(|&i| codes[i]));
                let ctemp = ctemp.to_mut();
                for (&i, code) in curve_rows.iter().zip(renumbered) {
                    ctemp[i] = code;
                }
                Some(Cow::Owned(select_items(labels, &unique)))
            }
            (Some((_, labels)), None) => Some(Cow::Borrowed(labels.as_slice())),
            (None, _) => None,
        };
        curves.push((curve, rows, curve_clusters));
    }

    let unweighted_right_fast = !counting && weights.is_none() && !robust && position.is_none();
    let weighted_right_independent_fast = !counting
        && weights.is_some()
        && robust
        && position.is_none()
        && !options.reverse
        && influence == InfluenceRequest::None
        && options.stype == SurvType::KaplanMeier
        && options.ctype == HazardType::NelsonAalen
        && options.se_fit;

    // A curve's kernel reads only its own rows of `ctemp`, so the curves are fitted in
    // parallel once every curve's clusters are numbered (unless the fit is too small to
    // repay waking the threads).
    let fit_curve = |(curve, rows, curve_clusters): (usize, CurveRows, Option<Cow<'_, [i64]>>)| {
        let fit = if unweighted_right_fast {
            kernel_unweighted_right(&time, &status, &rows.sort2, kernel_options)
        } else {
            let kernel_cluster = if implicit_independent_robust {
                Some((&[][..], rows.sort2.len()))
            } else {
                curve_clusters
                    .as_ref()
                    .map(|names| (ctemp.as_ref(), names.len()))
            };
            if weighted_right_independent_fast
                && kernel_cluster.is_some_and(|(_, nid)| nid == rows.sort2.len())
                && let Some(w) = weights.as_deref()
                && let Some(fast_fit) = kernel_weighted_right_independent(
                    &time,
                    &status,
                    w,
                    &rows.sort2,
                    kernel_options,
                )
            {
                fast_fit
            } else {
                let kernel_data = KernelData {
                    time1: start.as_deref(),
                    time2: &time,
                    status: &status,
                    wt: weights.as_deref(),
                    position: position.as_deref(),
                    cluster: kernel_cluster,
                };
                kernel(&kernel_data, &rows, kernel_options)
            }
        };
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
                            .map(|(s, nr)| ((1.0 - s) / nr).sqrt() / root_scale),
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
    let logse = !robust || options.ctype == HazardType::FlemingHarrington;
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

    #[test]
    fn aeq_counting_cow_matches_reference_bitwise() {
        let cases: Vec<(Option<Vec<f64>>, Vec<f64>)> = vec![
            (None, vec![1.0, 2.0, 3.0, 4.0, 5.0]),
            (None, vec![5.0, 1.0, 3.0, 2.0, 4.0]),
            (None, vec![0.0, -0.0, 1.0, 1.0 + 1e-12, 2.0]),
            (
                None,
                vec![-0.0, 0.0, 1e308, 1e308, f64::INFINITY, f64::NEG_INFINITY],
            ),
            (
                Some(vec![0.0, 0.5, 1.0, 1.0 + 1e-12]),
                vec![1.0, 2.0, 3.0, 4.0],
            ),
            (
                Some(
                    (0..10_000)
                        .map(|i| (i as f64) * 0.25 + (i % 7) as f64 * 1e-10)
                        .collect(),
                ),
                (0..10_000).map(|i| (i as f64) * 0.25 + 1.0).collect(),
            ),
        ];
        for (start, stop) in cases {
            let (ref_s, ref_t) = crate::data_prep::aeq_counting(start.as_deref(), &stop).unwrap();
            let (got_s, got_t) = aeq_counting_cow(start.as_deref(), &stop).unwrap();
            assert_eq!(got_t.len(), ref_t.len());
            for (&a, &b) in got_t.iter().zip(&ref_t) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            assert_eq!(got_s.is_some(), ref_s.is_some());
            if let (Some(gs), Some(rs)) = (got_s, ref_s) {
                for (&a, &b) in gs.iter().zip(&rs) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
        // Zero-length collapsed interval must return error like aeq_counting.
        let s = vec![1.0];
        let t = vec![1.0 + 1e-12];
        assert!(aeq_counting_cow(Some(&s), &t).is_err());
    }

    #[test]
    fn extreme_weight_ratio_independent_variance_matches_explicit_influences() {
        for (time, status, weights) in [
            (vec![1.0, 1.0], vec![1, 0], vec![1e-20, 1e100]),
            (
                vec![1.0, 1.0, 2.0],
                vec![1, 0, 0],
                vec![1e-20, 1e100, 1e100],
            ),
        ] {
            let data = SurvfitKMData::try_new(None, time, status, Some(weights), None, None, None)
                .unwrap();
            let fast = survfitkm(
                &data,
                &SurvfitKMOptions {
                    robust: Some(true),
                    ..Default::default()
                },
            )
            .unwrap();
            let reference = survfitkm(
                &data,
                &SurvfitKMOptions {
                    robust: Some(true),
                    influence: InfluenceRequest::Both,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(fast.surv, reference.surv);
            assert_eq!(fast.cumhaz, reference.cumhaz);
            for (a, b) in fast
                .std_err
                .as_ref()
                .unwrap()
                .iter()
                .zip(reference.std_err.as_ref().unwrap())
            {
                assert!(
                    (a - b).abs() <= 1e-12 * b.abs().max(1e-300),
                    "std_err mismatch: {a:.17e} vs {b:.17e}"
                );
            }
            for (a, b) in fast
                .std_chaz
                .as_ref()
                .unwrap()
                .iter()
                .zip(reference.std_chaz.as_ref().unwrap())
            {
                assert!(
                    (a - b).abs() <= 1e-12 * b.abs().max(1e-300),
                    "std_chaz mismatch: {a:.17e} vs {b:.17e}"
                );
            }
        }
    }

    #[test]
    fn parallel_unweighted_and_weighted_km_match_serial_and_stay_monotone() {
        let n = 40_000;
        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };
        let mut time = Vec::with_capacity(n);
        let mut status = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        for i in 0..n {
            let u = (next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
            // Mix distinct times with occasional ties.
            let t = if i % 17 == 0 {
                (i / 17) as f64 + 0.5
            } else {
                -((1.0 - u).max(1e-12)).ln() * 100.0 + 0.01
            };
            time.push(t);
            status.push(i32::from(next_u64() % 3 != 0));
            weights.push(0.5 + 3.0 * ((next_u64() >> 11) as f64 / ((1u64 << 53) as f64)));
        }

        let single_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();

        let unw_data = SurvfitKMData::right_censored(time.clone(), status.clone()).unwrap();
        let unw_par = survfitkm(&unw_data, &SurvfitKMOptions::default()).unwrap();
        let unw_ser = single_pool
            .install(|| survfitkm(&unw_data, &SurvfitKMOptions::default()))
            .unwrap();
        assert_eq!(unw_par.time, unw_ser.time);
        assert_eq!(unw_par.n_risk, unw_ser.n_risk);
        assert_eq!(unw_par.n_event, unw_ser.n_event);
        assert_eq!(unw_par.n_censor, unw_ser.n_censor);
        assert!(unw_par.cumhaz.windows(2).all(|w| w[0] <= w[1]));
        assert!(unw_par.surv.windows(2).all(|w| w[0] >= w[1]));
        for i in 0..unw_par.time.len() {
            assert!((unw_par.surv[i] - unw_ser.surv[i]).abs() <= 1e-12);
            assert!((unw_par.cumhaz[i] - unw_ser.cumhaz[i]).abs() <= 1e-12);
            assert!(
                (unw_par.std_err.as_ref().unwrap()[i] - unw_ser.std_err.as_ref().unwrap()[i]).abs()
                    <= 1e-11
            );
            assert!(
                (unw_par.std_chaz.as_ref().unwrap()[i] - unw_ser.std_chaz.as_ref().unwrap()[i])
                    .abs()
                    <= 1e-11
            );
        }

        let wt_data =
            SurvfitKMData::try_new(None, time, status, Some(weights), None, None, None).unwrap();
        let wt_par = survfitkm(&wt_data, &SurvfitKMOptions::default()).unwrap();
        let wt_ser = single_pool
            .install(|| survfitkm(&wt_data, &SurvfitKMOptions::default()))
            .unwrap();
        assert_eq!(wt_par.time, wt_ser.time);
        assert!(wt_par.cumhaz.windows(2).all(|w| w[0] <= w[1]));
        assert!(wt_par.surv.windows(2).all(|w| w[0] >= w[1]));
        for i in 0..wt_par.time.len() {
            assert!((wt_par.surv[i] - wt_ser.surv[i]).abs() <= 1e-12);
            assert!((wt_par.cumhaz[i] - wt_ser.cumhaz[i]).abs() <= 1e-12);
            assert!(
                (wt_par.std_err.as_ref().unwrap()[i] - wt_ser.std_err.as_ref().unwrap()[i]).abs()
                    <= 1e-11 * wt_ser.std_err.as_ref().unwrap()[i].abs().max(1.0)
            );
            assert!(
                (wt_par.std_chaz.as_ref().unwrap()[i] - wt_ser.std_chaz.as_ref().unwrap()[i]).abs()
                    <= 1e-11 * wt_ser.std_chaz.as_ref().unwrap()[i].abs().max(1.0)
            );
        }
    }

    #[test]
    fn strata_index_parallel_matches_serial_across_ranges() {
        let single_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let cases: Vec<Vec<i32>> = vec![
            (0..20_000).map(|i| i * 7 % 50).collect(),
            (0..20_000).map(|i| i % 200 - 100).collect(),
            (0..20_000)
                .map(|i| match i % 4 {
                    0 => -500_000,
                    1 => 0,
                    2 => 1_000_000,
                    _ => 42,
                })
                .collect(),
        ];
        for codes in cases {
            let par = strata_index(Some(&codes), codes.len());
            let ser = single_pool.install(|| strata_index(Some(&codes), codes.len()));
            assert_eq!(par, ser);
        }
    }
}
