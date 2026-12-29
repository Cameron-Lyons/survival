use crate::core::strata_order::validate_intervals;
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatMatrix, FloatVec, IntVec, try_plain_matrix_flat};
use crate::internal::validation::{
    validate_equal_len, validate_finite, validate_length, validate_matrix_shape,
    validate_non_empty, validate_non_negative,
};
use crate::{SurvivalError, SurvivalResult};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::borrow::Cow;

#[cfg(feature = "python")]
fn extract_exact_f64_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
    if obj.is_exact_instance_of::<PyUntypedArray>()
        && let Ok(array) = obj.cast::<PyUntypedArray>()
        && array.ndim() == 1
        && matches!(array.dtype().kind(), b'f' | b'i' | b'u' | b'b')
    {
        return obj.extract::<FloatVec>().map(FloatVec::into_inner);
    }
    obj.extract()
}

#[cfg(feature = "python")]
fn extract_exact_opt_f64_vec(obj: &Bound<'_, PyAny>) -> PyResult<Option<Vec<f64>>> {
    if obj.is_none() {
        Ok(None)
    } else {
        extract_exact_f64_vec(obj).map(Some)
    }
}

#[cfg(feature = "python")]
fn extract_exact_i32_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<i32>> {
    use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
    if obj.is_exact_instance_of::<PyUntypedArray>()
        && let Ok(array) = obj.cast::<PyUntypedArray>()
        && array.ndim() == 1
        && matches!(array.dtype().kind(), b'i' | b'u' | b'b')
    {
        return obj.extract::<IntVec>().map(IntVec::into_inner);
    }
    obj.extract()
}

#[cfg(feature = "python")]
fn extract_exact_opt_i32_vec(obj: &Bound<'_, PyAny>) -> PyResult<Option<Vec<i32>>> {
    if obj.is_none() {
        Ok(None)
    } else {
        extract_exact_i32_vec(obj).map(Some)
    }
}

fn validate_status_values(status: &[i32], field: &'static str) -> SurvivalResult<()> {
    for (index, value) in status.iter().enumerate() {
        if *value < 0 {
            return Err(SurvivalError::invalid_input(format!(
                "{} contains negative status {} at index {}",
                field, value, index
            )));
        }
    }
    Ok(())
}

fn validate_strata_len(strata: &[i32], expected: usize) -> SurvivalResult<()> {
    validate_length(expected, strata.len(), "strata")?;
    Ok(())
}

#[doc = " Right-censored outcome, the equivalent of R's `Surv(time, status)`."]
#[doc = ""]
#[doc = " Times must be finite but may be negative, as in R (`Surv` accepts any"]
#[doc = " numeric time; only individual routines such as `survreg` restrict the"]
#[doc = " sign). `status` is any non-negative code so that multi-state outcomes can"]
#[doc = " share the container; routines needing 0/1 validate that themselves."]
#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SurvivalData {
    #[pyo3(get)]
    pub time: Vec<f64>,
    #[pyo3(get)]
    pub status: Vec<i32>,
}

#[pymethods]
impl SurvivalData {
    #[new]
    #[pyo3(signature = (time, status))]
    pub fn new(
        #[pyo3(from_py_with = extract_exact_f64_vec)] time: Vec<f64>,
        #[pyo3(from_py_with = extract_exact_i32_vec)] status: Vec<i32>,
    ) -> PyResult<Self> {
        Ok(Self::try_new(time, status)?)
    }

    pub fn __len__(&self) -> usize {
        self.len()
    }

    pub fn is_empty(&self) -> bool {
        self.time.is_empty()
    }
}

impl SurvivalData {
    pub fn try_new(time: Vec<f64>, status: Vec<i32>) -> SurvivalResult<Self> {
        Self::validate_parts(&time, &status)?;
        Ok(Self { time, status })
    }

    pub(crate) fn validate_parts(time: &[f64], status: &[i32]) -> SurvivalResult<()> {
        validate_non_empty(time, "time")?;
        validate_length(time.len(), status.len(), "status")?;
        validate_finite(time, "time")?;
        validate_status_values(status, "status")?;
        Ok(())
    }

    pub(crate) fn len(&self) -> usize {
        self.time.len()
    }
}

#[doc = " Row-major `n_obs x n_vars` design matrix with finite entries."]
#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CovariateMatrix {
    #[pyo3(get)]
    pub values: Vec<f64>,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub n_vars: usize,
}

#[cfg(feature = "python")]
fn covariate_values(values: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
    if values.is_exact_instance_of::<PyUntypedArray>()
        && let Ok(array) = values.cast::<PyUntypedArray>()
        && matches!(array.dtype().kind(), b'f' | b'i' | b'u' | b'b')
    {
        match array.ndim() {
            1 => return values.extract::<FloatVec>().map(FloatVec::into_inner),
            2 => return values.extract::<FloatMatrix>().map(FloatMatrix::into_flat),
            _ => {}
        }
    }
    if let Some((flat, _, _)) = try_plain_matrix_flat(values) {
        return Ok(flat);
    }
    values.extract()
}

#[pymethods]
impl CovariateMatrix {
    #[new]
    #[pyo3(signature = (values, n_obs, n_vars))]
    pub fn new(
        #[pyo3(from_py_with = covariate_values)] values: Vec<f64>,
        n_obs: usize,
        n_vars: usize,
    ) -> PyResult<Self> {
        Ok(Self::try_new(values, n_obs, n_vars)?)
    }

    pub fn __len__(&self) -> usize {
        self.n_obs
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.n_obs, self.n_vars)
    }
}

impl CovariateMatrix {
    pub fn try_new(values: Vec<f64>, n_obs: usize, n_vars: usize) -> SurvivalResult<Self> {
        Self::validate_parts(&values, n_obs, n_vars)?;

        Ok(Self {
            values,
            n_obs,
            n_vars,
        })
    }

    pub(crate) fn validate_parts(
        values: &[f64],
        n_obs: usize,
        n_vars: usize,
    ) -> SurvivalResult<()> {
        if n_obs == 0 {
            return Err(SurvivalError::invalid_input("n_obs must be positive"));
        }
        if n_vars == 0 {
            return Err(SurvivalError::invalid_input("n_vars must be positive"));
        }

        validate_matrix_shape(values, n_obs, n_vars, "values")?;
        validate_finite(values, "values")?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct Weights {
    #[pyo3(get)]
    pub values: Vec<f64>,
}

#[pymethods]
impl Weights {
    #[new]
    #[pyo3(signature = (values))]
    pub fn new(#[pyo3(from_py_with = extract_exact_f64_vec)] values: Vec<f64>) -> PyResult<Self> {
        Ok(Self::try_new(values)?)
    }

    #[staticmethod]
    pub fn unit(n_obs: usize) -> PyResult<Self> {
        if n_obs == 0 {
            return Err(PyValueError::new_err("n_obs must be positive"));
        }
        Ok(Self {
            values: vec![1.0; n_obs],
        })
    }

    pub fn __len__(&self) -> usize {
        self.values.len()
    }
}

impl Weights {
    pub fn try_new(values: Vec<f64>) -> SurvivalResult<Self> {
        Self::validate_values(&values)?;
        Ok(Self { values })
    }

    pub(crate) fn validate_values(values: &[f64]) -> SurvivalResult<()> {
        validate_non_empty(values, "weights")?;
        validate_finite(values, "weights")?;
        validate_non_negative(values, "weights")?;
        Ok(())
    }

    pub(crate) fn validate_len(&self, expected: usize) -> SurvivalResult<()> {
        validate_length(expected, self.values.len(), "weights")?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CountingProcessData {
    #[pyo3(get)]
    pub start: Vec<f64>,
    #[pyo3(get)]
    pub stop: Vec<f64>,
    #[pyo3(get)]
    pub event: Vec<i32>,
}

#[pymethods]
impl CountingProcessData {
    #[new]
    #[pyo3(signature = (start, stop, event))]
    pub fn new(
        #[pyo3(from_py_with = extract_exact_f64_vec)] start: Vec<f64>,
        #[pyo3(from_py_with = extract_exact_f64_vec)] stop: Vec<f64>,
        #[pyo3(from_py_with = extract_exact_i32_vec)] event: Vec<i32>,
    ) -> PyResult<Self> {
        Ok(Self::try_new(start, stop, event)?)
    }

    pub fn __len__(&self) -> usize {
        self.len()
    }
}

impl CountingProcessData {
    pub fn try_new(start: Vec<f64>, stop: Vec<f64>, event: Vec<i32>) -> SurvivalResult<Self> {
        Self::validate_parts(&start, &stop, &event)?;
        Ok(Self { start, stop, event })
    }

    pub(crate) fn validate_parts(start: &[f64], stop: &[f64], event: &[i32]) -> SurvivalResult<()> {
        validate_non_empty(start, "start")?;
        validate_equal_len(&[
            ("start", start.len()),
            ("stop", stop.len()),
            ("event", event.len()),
        ])?;
        validate_finite(start, "start")?;
        validate_finite(stop, "stop")?;
        validate_status_values(event, "event")?;
        validate_intervals(start, stop)?;
        Ok(())
    }

    pub(crate) fn len(&self) -> usize {
        self.start.len()
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CoxRegressionInput {
    pub covariates: CovariateMatrix,
    pub survival: SurvivalData,
    pub weights: Option<Weights>,
    pub offset: Option<Vec<f64>>,
}

#[pymethods]
impl CoxRegressionInput {
    #[new]
    #[pyo3(signature = (covariates, survival, weights=None, offset=None))]
    pub fn new(
        covariates: &CovariateMatrix,
        survival: &SurvivalData,
        weights: Option<&Weights>,
        #[pyo3(from_py_with = extract_exact_opt_f64_vec)] offset: Option<Vec<f64>>,
    ) -> SurvivalResult<Self> {
        Self::try_new(
            covariates.clone(),
            survival.clone(),
            weights.cloned(),
            offset,
        )
    }

    #[getter]
    pub fn n_obs(&self) -> usize {
        self.covariates.n_obs
    }

    #[getter]
    pub fn n_vars(&self) -> usize {
        self.covariates.n_vars
    }
}

impl CoxRegressionInput {
    pub fn try_new(
        covariates: CovariateMatrix,
        survival: SurvivalData,
        weights: Option<Weights>,
        offset: Option<Vec<f64>>,
    ) -> SurvivalResult<Self> {
        Self::validate_parts(&covariates, &survival, weights.as_ref(), offset.as_deref())?;

        Ok(Self {
            covariates,
            survival,
            weights,
            offset,
        })
    }

    pub(crate) fn validate_slices(
        x: &[f64],
        n_obs: usize,
        n_vars: usize,
        time: &[f64],
        status: &[i32],
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
    ) -> SurvivalResult<()> {
        CovariateMatrix::validate_parts(x, n_obs, n_vars)?;
        SurvivalData::validate_parts(time, status)?;
        validate_length(n_obs, time.len(), "survival")?;

        if let Some(weights) = weights {
            Weights::validate_values(weights)?;
            validate_length(n_obs, weights.len(), "weights")?;
        }

        if let Some(offset) = offset {
            validate_length(n_obs, offset.len(), "offset")?;
            validate_finite(offset, "offset")?;
        }

        Ok(())
    }

    pub(crate) fn validate_parts(
        covariates: &CovariateMatrix,
        survival: &SurvivalData,
        weights: Option<&Weights>,
        offset: Option<&[f64]>,
    ) -> SurvivalResult<()> {
        validate_length(covariates.n_obs, survival.len(), "survival")?;

        if let Some(weights) = weights {
            weights.validate_len(covariates.n_obs)?;
        }

        if let Some(offset) = offset {
            validate_length(covariates.n_obs, offset.len(), "offset")?;
            validate_finite(offset, "offset")?;
        }

        Ok(())
    }

    pub(crate) fn weights_or_unit_cow(&self) -> Cow<'_, [f64]> {
        self.weights
            .as_ref()
            .map(|weights| Cow::Borrowed(weights.values.as_slice()))
            .unwrap_or_else(|| Cow::Owned(vec![1.0; self.covariates.n_obs]))
    }

    pub(crate) fn offset_or_zero_cow(&self) -> Cow<'_, [f64]> {
        self.offset
            .as_deref()
            .map(Cow::Borrowed)
            .unwrap_or_else(|| Cow::Owned(vec![0.0; self.covariates.n_obs]))
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CoxMartInput {
    pub survival: SurvivalData,
    pub score: Vec<f64>,
    pub weights: Option<Weights>,
    pub strata: Option<Vec<i32>>,
}

#[pymethods]
impl CoxMartInput {
    #[new]
    #[pyo3(signature = (survival, score, weights=None, strata=None))]
    pub fn new(
        survival: &SurvivalData,
        #[pyo3(from_py_with = extract_exact_f64_vec)] score: Vec<f64>,
        weights: Option<&Weights>,
        #[pyo3(from_py_with = extract_exact_opt_i32_vec)] strata: Option<Vec<i32>>,
    ) -> SurvivalResult<Self> {
        Self::try_new(survival.clone(), score, weights.cloned(), strata)
    }

    #[getter]
    pub fn n_obs(&self) -> usize {
        self.survival.len()
    }
}

impl CoxMartInput {
    pub fn try_new(
        survival: SurvivalData,
        score: Vec<f64>,
        weights: Option<Weights>,
        strata: Option<Vec<i32>>,
    ) -> SurvivalResult<Self> {
        let n_obs = survival.len();
        validate_length(n_obs, score.len(), "score")?;
        validate_finite(&score, "score")?;

        if let Some(weights) = &weights {
            weights.validate_len(n_obs)?;
        }
        if let Some(strata) = &strata {
            validate_strata_len(strata, n_obs)?;
        }

        Ok(Self {
            survival,
            score,
            weights,
            strata,
        })
    }

    pub(crate) fn weights_or_unit_cow(&self) -> Cow<'_, [f64]> {
        self.weights
            .as_ref()
            .map(|weights| Cow::Borrowed(weights.values.as_slice()))
            .unwrap_or_else(|| Cow::Owned(vec![1.0; self.survival.len()]))
    }

    pub(crate) fn strata_or_default_cow(&self) -> Cow<'_, [i32]> {
        self.strata
            .as_deref()
            .map(Cow::Borrowed)
            .unwrap_or_else(|| Cow::Owned(vec![0; self.survival.len()]))
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct AndersenGillInput {
    pub counting: CountingProcessData,
    pub score: Vec<f64>,
    pub weights: Option<Weights>,
    pub strata: Option<Vec<i32>>,
}

#[pymethods]
impl AndersenGillInput {
    #[new]
    #[pyo3(signature = (counting, score, weights=None, strata=None))]
    pub fn new(
        counting: &CountingProcessData,
        #[pyo3(from_py_with = extract_exact_f64_vec)] score: Vec<f64>,
        weights: Option<&Weights>,
        #[pyo3(from_py_with = extract_exact_opt_i32_vec)] strata: Option<Vec<i32>>,
    ) -> SurvivalResult<Self> {
        Self::try_new(counting.clone(), score, weights.cloned(), strata)
    }

    #[getter]
    pub fn n_obs(&self) -> usize {
        self.counting.len()
    }
}

impl AndersenGillInput {
    pub fn try_new(
        counting: CountingProcessData,
        score: Vec<f64>,
        weights: Option<Weights>,
        strata: Option<Vec<i32>>,
    ) -> SurvivalResult<Self> {
        let n_obs = counting.len();
        validate_length(n_obs, score.len(), "score")?;
        validate_finite(&score, "score")?;

        if let Some(weights) = &weights {
            weights.validate_len(n_obs)?;
        }
        if let Some(strata) = &strata {
            validate_strata_len(strata, n_obs)?;
        }

        Ok(Self {
            counting,
            score,
            weights,
            strata,
        })
    }

    pub(crate) fn weights_or_unit_cow(&self) -> Cow<'_, [f64]> {
        self.weights
            .as_ref()
            .map(|weights| Cow::Borrowed(weights.values.as_slice()))
            .unwrap_or_else(|| Cow::Owned(vec![1.0; self.counting.len()]))
    }

    pub(crate) fn strata_or_default_cow(&self) -> Cow<'_, [i32]> {
        self.strata
            .as_deref()
            .map(Cow::Borrowed)
            .unwrap_or_else(|| Cow::Owned(vec![0; self.counting.len()]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cox_input(weights: Option<Weights>, offset: Option<Vec<f64>>) -> CoxRegressionInput {
        CoxRegressionInput::try_new(
            CovariateMatrix::try_new(vec![1.0, 2.0, 3.0, 4.0], 2, 2).unwrap(),
            SurvivalData::try_new(vec![1.0, 2.0], vec![1, 0]).unwrap(),
            weights,
            offset,
        )
        .unwrap()
    }

    #[test]
    fn cox_regression_input_borrows_supplied_weights_and_offset() {
        let input = cox_input(
            Some(Weights::try_new(vec![0.5, 1.5]).unwrap()),
            Some(vec![0.1, 0.2]),
        );

        assert!(matches!(input.weights_or_unit_cow(), Cow::Borrowed(_)));
        assert!(matches!(input.offset_or_zero_cow(), Cow::Borrowed(_)));
        assert_eq!(input.weights_or_unit_cow().as_ref(), [0.5, 1.5]);
        assert_eq!(input.offset_or_zero_cow().as_ref(), [0.1, 0.2]);
    }

    #[test]
    fn cox_regression_input_allocates_missing_defaults() {
        let input = cox_input(None, None);

        assert!(matches!(input.weights_or_unit_cow(), Cow::Owned(_)));
        assert!(matches!(input.offset_or_zero_cow(), Cow::Owned(_)));
        assert_eq!(input.weights_or_unit_cow().as_ref(), [1.0, 1.0]);
        assert_eq!(input.offset_or_zero_cow().as_ref(), [0.0, 0.0]);
    }

    #[test]
    fn residual_inputs_borrow_supplied_weights_and_strata() {
        let survival = SurvivalData::try_new(vec![1.0, 2.0], vec![1, 0]).unwrap();
        let cox_input = CoxMartInput::try_new(
            survival,
            vec![1.0, 2.0],
            Some(Weights::try_new(vec![0.5, 1.5]).unwrap()),
            Some(vec![0, 1]),
        )
        .unwrap();

        let counting =
            CountingProcessData::try_new(vec![0.0, 0.0], vec![1.0, 2.0], vec![1, 0]).unwrap();
        let ag_input = AndersenGillInput::try_new(
            counting,
            vec![1.0, 2.0],
            Some(Weights::try_new(vec![0.5, 1.5]).unwrap()),
            Some(vec![0, 1]),
        )
        .unwrap();

        assert!(matches!(cox_input.weights_or_unit_cow(), Cow::Borrowed(_)));
        assert!(matches!(
            cox_input.strata_or_default_cow(),
            Cow::Borrowed(_)
        ));
        assert!(matches!(ag_input.weights_or_unit_cow(), Cow::Borrowed(_)));
        assert!(matches!(ag_input.strata_or_default_cow(), Cow::Borrowed(_)));
    }

    #[test]
    fn residual_inputs_allocate_missing_defaults() {
        let survival = SurvivalData::try_new(vec![1.0, 2.0], vec![1, 0]).unwrap();
        let cox_input = CoxMartInput::try_new(survival, vec![1.0, 2.0], None, None).unwrap();

        let counting =
            CountingProcessData::try_new(vec![0.0, 0.0], vec![1.0, 2.0], vec![1, 0]).unwrap();
        let ag_input = AndersenGillInput::try_new(counting, vec![1.0, 2.0], None, None).unwrap();

        assert!(matches!(cox_input.weights_or_unit_cow(), Cow::Owned(_)));
        assert!(matches!(cox_input.strata_or_default_cow(), Cow::Owned(_)));
        assert_eq!(cox_input.weights_or_unit_cow().as_ref(), [1.0, 1.0]);
        assert_eq!(cox_input.strata_or_default_cow().as_ref(), [0, 0]);
        assert!(matches!(ag_input.weights_or_unit_cow(), Cow::Owned(_)));
        assert!(matches!(ag_input.strata_or_default_cow(), Cow::Owned(_)));
        assert_eq!(ag_input.weights_or_unit_cow().as_ref(), [1.0, 1.0]);
        assert_eq!(ag_input.strata_or_default_cow().as_ref(), [0, 0]);
    }

    #[test]
    fn survival_data_accepts_negative_times_like_r_surv() {
        let data = SurvivalData::try_new(vec![-2.5, 0.0, 3.0], vec![1, 0, 2]).unwrap();
        assert_eq!(data.len(), 3);
        assert_eq!(data.time, vec![-2.5, 0.0, 3.0]);
    }

    #[test]
    fn survival_data_rejects_non_finite_times_and_negative_status() {
        let err = SurvivalData::try_new(vec![1.0, f64::NAN], vec![1, 0]).unwrap_err();
        assert!(matches!(err, SurvivalError::Validation(_)));
        assert!(err.to_string().contains("time contains non-finite"));

        let err = SurvivalData::try_new(vec![1.0, f64::INFINITY], vec![1, 0]).unwrap_err();
        assert!(err.to_string().contains("time contains non-finite"));

        let err = SurvivalData::try_new(vec![1.0], vec![-1]).unwrap_err();
        assert!(err.to_string().contains("status contains negative status"));

        let err = SurvivalData::try_new(vec![], vec![]).unwrap_err();
        assert!(err.to_string().contains("time cannot be empty"));

        let err = SurvivalData::try_new(vec![1.0, 2.0], vec![1]).unwrap_err();
        assert!(err.to_string().contains("status length mismatch"));
    }

    #[test]
    fn covariate_matrix_validates_shape_and_finiteness() {
        let err = CovariateMatrix::try_new(vec![1.0, 2.0, 3.0], 2, 2).unwrap_err();
        assert!(
            err.to_string()
                .contains("values must have 2 x 2 = 4 entries, got 3")
        );
        assert!(CovariateMatrix::try_new(vec![1.0], 0, 1).is_err());
        assert!(CovariateMatrix::try_new(vec![1.0], 1, 0).is_err());
        let err = CovariateMatrix::try_new(vec![1.0, f64::NAN], 1, 2).unwrap_err();
        assert!(err.to_string().contains("values contains non-finite"));
    }

    #[test]
    fn weights_reject_negative_and_non_finite_values() {
        assert!(Weights::try_new(vec![0.0, 1.5]).is_ok());
        let err = Weights::try_new(vec![1.0, -1.0]).unwrap_err();
        assert!(err.to_string().contains("weights contains negative value"));
        let err = Weights::try_new(vec![f64::INFINITY]).unwrap_err();
        assert!(err.to_string().contains("weights contains non-finite"));
        assert!(Weights::try_new(vec![]).is_err());
    }

    #[test]
    fn counting_process_data_accepts_signed_time_origins() {
        let counting = CountingProcessData::try_new(vec![-3.0, -1.0], vec![-1.0, 2.0], vec![1, 0])
            .expect("counting-process intervals may use a negative time origin");

        assert_eq!(counting.start, vec![-3.0, -1.0]);
        assert_eq!(counting.stop, vec![-1.0, 2.0]);
    }

    #[test]
    fn counting_process_data_rejects_empty_intervals_as_surv_does() {
        let err = CountingProcessData::try_new(
            vec![0.0, 0.0, 2.0, 0.0],
            vec![1.0, 2.0, 2.0, 3.0],
            vec![1, 1, 1, 0],
        )
        .unwrap_err();
        assert_eq!(
            err.to_string(),
            "Stop time must be > start time (row 2: 2 >= 2)"
        );
        assert!(CountingProcessData::try_new(vec![2.0], vec![1.0], vec![1]).is_err());
    }
}
