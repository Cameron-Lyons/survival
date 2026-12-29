use crate::error::{SurvivalError, SurvivalResult};
#[cfg(any(test, feature = "python"))]
use crate::internal::matrix::matrix_rows;
use crate::internal::matrix::{
    cholesky2, chsolve2, matrix_from_rows, symmetric_inverse_via_cholesky,
};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatMatrix, FloatVec, IntVec};
use crate::internal::validation::{
    validate_finite, validate_length, validate_non_empty, validate_positive,
};
use crate::regression::cox_gram::GRAM_MIN_VARIABLES;
use crate::regression::survreg_distributions::{
    SurvregDistribution, SurvregFamily, SurvregTransform,
};
use crate::regression::survreg_kernels::{BuiltinKernel, with_builtin_kernel};
use crate::regression::survreg_lowlevel::SurvregFitResult;
use crate::regression::survreg_predict::{
    SurvregNewdata, SurvregPredictType, SurvregPrediction, predict_survreg,
};
use crate::regression::survregc1::{
    SurvregKernel, SurvregLikelihood, SurvregWorkspace, add_weighted_gram_parallel,
};
use crate::residuals::survreg_resid::{
    SurvregResidType, SurvregResiduals, location_deriv_with_zero, residuals_survreg,
    survreg_derivatives, visit_weighted_dfbeta,
};
use ndarray::{Array2, ArrayView2};
use pyo3::prelude::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[doc = " `survreg.control()`: the iteration settings of a fit."]
#[pyclass(module = "survival._survival", from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SurvregControl {
    #[doc = " `iter.max` (R default 30)."]
    #[pyo3(get, set)]
    pub iter_max: usize,
    #[doc = " `rel.tolerance`: iteration stops when the relative change in the"]
    #[doc = " log-likelihood drops below it (R default 1e-9)."]
    #[pyo3(get, set)]
    pub rel_tolerance: f64,
    #[doc = " `toler.chol`: the Cholesky pivot tolerance (R default 1e-10)."]
    #[pyo3(get, set)]
    pub toler_chol: f64,
    #[doc = " `outer.max`: the outer iterations over the smoothing parameters of a"]
    #[doc = " penalised fit (R default 10); unpenalised fits do not read it."]
    #[pyo3(get, set)]
    pub outer_max: usize,
}

impl Default for SurvregControl {
    fn default() -> Self {
        Self {
            iter_max: 30,
            rel_tolerance: 1e-9,
            toler_chol: 1e-10,
            outer_max: 10,
        }
    }
}

impl SurvregControl {
    pub(crate) fn validate(&self) -> SurvivalResult<()> {
        if !self.rel_tolerance.is_finite() || self.rel_tolerance <= 0.0 {
            return Err(SurvivalError::invalid_input(
                "rel_tolerance must be a finite positive value",
            ));
        }
        if !self.toler_chol.is_finite() || self.toler_chol <= 0.0 {
            return Err(SurvivalError::invalid_input(
                "toler_chol must be a finite positive value",
            ));
        }
        Ok(())
    }
}

#[pymethods]
impl SurvregControl {
    #[doc = " Pickle and copy support (see `internal::pickle`)."]
    #[cfg(feature = "python")]
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<crate::internal::pickle::Reduced<'py>> {
        crate::internal::pickle::reduce(py, self)
    }

    #[cfg(any(test, feature = "python"))]
    #[new]
    #[pyo3(signature = (iter_max=30, rel_tolerance=1e-9, toler_chol=1e-10, outer_max=10))]
    fn new(
        iter_max: usize,
        rel_tolerance: f64,
        toler_chol: f64,
        outer_max: usize,
    ) -> PyResult<Self> {
        let control = Self {
            iter_max,
            rel_tolerance,
            toler_chol,
            outer_max,
        };
        control.validate()?;
        Ok(control)
    }
}

#[doc = " The data of a `survreg` fit: the response with R's `Surv` censoring"]
#[doc = " codes, the design matrix (which must contain the intercept column when"]
#[doc = " one is wanted, as `model.matrix` would) and the optional case weights,"]
#[doc = " offset, strata and cluster."]
#[doc = ""]
#[doc = " `status` uses the codes of an `interval`-type `Surv`: 0 right censored,"]
#[doc = " 1 exact, 2 left censored, 3 interval censored between `time` and"]
#[doc = " `time2`; `time2` is only read for code-3 rows.  Weights must be positive"]
#[doc = " (`survreg.fit`: \"Invalid weights, must be >0\").  Strata and cluster are"]
#[doc = " zero-based codes."]
#[pyclass(module = "survival._survival", from_py_object)]
#[derive(Debug, Clone, PartialEq)]
pub struct SurvregData {
    #[pyo3(get)]
    pub time: Vec<f64>,
    #[pyo3(get)]
    pub time2: Option<Vec<f64>>,
    #[pyo3(get)]
    pub status: Vec<i32>,
    pub covariates: Array2<f64>,
    #[pyo3(get)]
    pub weights: Option<Vec<f64>>,
    #[pyo3(get)]
    pub offset: Option<Vec<f64>>,
    #[pyo3(get)]
    pub strata: Option<Vec<usize>>,
    #[pyo3(get)]
    pub cluster: Option<Vec<usize>>,
}

fn validate_aft_response(
    time: &[f64],
    time2: Option<&[f64]>,
    status: &[i32],
) -> SurvivalResult<()> {
    validate_non_empty(time, "time")?;
    validate_finite(time, "time")?;
    let n = time.len();
    validate_length(n, status.len(), "status")?;
    if let Some(upper) = time2 {
        validate_length(n, upper.len(), "time2")?;
    }
    for (index, &code) in status.iter().enumerate() {
        if code == 3 {
            let upper = time2.ok_or_else(|| {
                SurvivalError::invalid_input(
                    "time2 is required for interval-censored (status 3) rows",
                )
            })?[index];
            if !upper.is_finite() {
                return Err(SurvivalError::invalid_input(format!(
                    "time2 contains non-finite value {upper} at interval-censored index {index}"
                )));
            }
            if upper < time[index] {
                return Err(SurvivalError::invalid_input(format!(
                    "Invalid interval: start > stop at index {index}"
                )));
            }
        } else if !(0..=2).contains(&code) {
            return Err(SurvivalError::invalid_input(format!(
                "status must contain the codes 0 (right censored), 1 (exact), 2 (left censored) or 3 (interval censored); got {code} at index {index}"
            )));
        }
    }
    Ok(())
}

impl SurvregData {
    pub fn try_new(
        time: Vec<f64>,
        status: Vec<i32>,
        covariates: Array2<f64>,
        time2: Option<Vec<f64>>,
        weights: Option<Vec<f64>>,
        offset: Option<Vec<f64>>,
        strata: Option<Vec<usize>>,
        cluster: Option<Vec<usize>>,
    ) -> SurvivalResult<Self> {
        let data = Self {
            time,
            time2,
            status,
            covariates,
            weights,
            offset,
            strata,
            cluster,
        };
        data.validate()?;
        Ok(data)
    }

    pub(crate) fn validate(&self) -> SurvivalResult<()> {
        validate_aft_response(&self.time, self.time2.as_deref(), &self.status)?;
        let n = self.n();
        validate_length(n, self.covariates.nrows(), "covariates")?;
        if self.nvar() == 0 {
            return Err(SurvivalError::invalid_input(
                "covariates must have at least one column (the intercept)",
            ));
        }
        if let Some(slice) = self.covariates.as_slice() {
            if let Some(pos) = slice.iter().position(|value| !value.is_finite()) {
                let nvar = self.nvar();
                let (row, column) = if self.covariates.is_standard_layout() {
                    (pos / nvar, pos % nvar)
                } else {
                    (pos % n, pos / n)
                };
                return Err(SurvivalError::invalid_input(format!(
                    "covariates contains non-finite value {} at row {row}, column {column}",
                    slice[pos]
                )));
            }
        } else if let Some(((row, column), value)) = self
            .covariates
            .indexed_iter()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(SurvivalError::invalid_input(format!(
                "covariates contains non-finite value {value} at row {row}, column {column}"
            )));
        }
        if let Some(weights) = &self.weights {
            validate_length(n, weights.len(), "weights")?;
            validate_finite(weights, "weights")?;
            validate_positive(weights, "weights")?;
        }
        if let Some(offset) = &self.offset {
            validate_length(n, offset.len(), "offset")?;
            validate_finite(offset, "offset")?;
        }
        if let Some(strata) = &self.strata {
            validate_length(n, strata.len(), "strata")?;
            if strata.contains(&usize::MAX) {
                return Err(SurvivalError::invalid_input("Invalid strata variable"));
            }
        }
        if let Some(cluster) = &self.cluster {
            validate_length(n, cluster.len(), "cluster")?;
        }
        Ok(())
    }

    pub(crate) fn fitting_strata(&self, requested: Option<usize>) -> SurvivalResult<usize> {
        let observed = self.nstrata();
        let nstrata = requested.unwrap_or(observed);
        if nstrata == 0 || observed > nstrata {
            return Err(SurvivalError::invalid_input("Invalid strata variable"));
        }
        let bytes = self
            .nvar()
            .checked_add(nstrata)
            .and_then(|p| p.checked_mul(p))
            .and_then(|cells| cells.checked_mul(std::mem::size_of::<f64>()));
        if bytes.is_none_or(|bytes| bytes > isize::MAX as usize) {
            return Err(SurvivalError::invalid_input(
                "too many AFT parameters for a covariance matrix",
            ));
        }
        Ok(nstrata)
    }

    pub fn n(&self) -> usize {
        self.time.len()
    }

    pub fn nvar(&self) -> usize {
        self.covariates.ncols()
    }

    pub fn nstrata(&self) -> usize {
        self.strata
            .as_ref()
            .and_then(|s| s.iter().max())
            .map_or(1, |&max| max + 1)
    }

    pub(crate) fn design(&self) -> ArrayView2<'_, f64> {
        self.covariates.view()
    }
}

#[pymethods]
impl SurvregData {
    #[cfg(feature = "python")]
    #[new]
    #[pyo3(signature = (time, status, covariates, time2=None, weights=None, offset=None, strata=None, cluster=None))]
    fn new(
        py: Python<'_>,
        time: FloatVec,
        status: IntVec,
        covariates: FloatMatrix,
        time2: Option<FloatVec>,
        weights: Option<FloatVec>,
        offset: Option<FloatVec>,
        strata: Option<Vec<usize>>,
        cluster: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        Ok(py.detach(move || {
            Self::try_new(
                time.into_inner(),
                status.into_inner(),
                covariates.into_inner(),
                time2.map(FloatVec::into_inner),
                weights.map(FloatVec::into_inner),
                offset.map(FloatVec::into_inner),
                strata,
                cluster,
            )
        })?)
    }

    #[doc = " The design matrix, one list per row."]
    #[cfg(feature = "python")]
    #[getter(covariates)]
    fn covariates_rows(&self) -> Vec<Vec<f64>> {
        matrix_rows(&self.covariates)
    }

    fn __len__(&self) -> usize {
        self.n()
    }
}

#[doc = " A fitted `survreg` model: the components of R's `survreg` object."]
#[pyclass(module = "survival._survival", from_py_object)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurvregFit {
    #[doc = " The location coefficients followed by one `Log(scale)` per estimated"]
    #[doc = " stratum, as `survreg.fit` returns them (R's `survreg` moves the"]
    #[doc = " `Log(scale)` entries into `scale`).  A location coefficient whose"]
    #[doc = " column was redundant is `NaN`, as R sets it to `NA`."]
    #[pyo3(get)]
    pub coefficients: Vec<f64>,
    #[doc = " `icoef`: the coefficients of the intercept-only fit (intercept and"]
    #[doc = " `Log(scale)` per stratum) used for the starting values."]
    #[pyo3(get)]
    pub icoef: Vec<f64>,
    #[doc = " `var`: the variance of `coefficients` (the robust variance when"]
    #[doc = " `robust`)."]
    #[pyo3(get)]
    pub variance_matrix: Vec<Vec<f64>>,
    #[doc = " `naive.var`: the model-based variance of a robust fit."]
    #[pyo3(get)]
    pub naive_variance_matrix: Option<Vec<Vec<f64>>>,
    #[doc = " `loglik[2]`: the log-likelihood of the fitted model, on the scale of"]
    #[doc = " the original response (the transform's Jacobian is included)."]
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[doc = " `loglik[1]`: the log-likelihood of the intercept-only model."]
    #[pyo3(get)]
    pub intercept_only_log_likelihood: f64,
    #[doc = " `iter`: Newton-Raphson iterations used."]
    #[pyo3(get)]
    pub iterations: usize,
    #[doc = " `false` when the fit \"Ran out of iterations and did not converge\""]
    #[doc = " (R warns instead of failing)."]
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub linear_predictors: Vec<f64>,
    #[doc = " `scale`: one value per stratum (the fixed value when the scale was"]
    #[doc = " fixed)."]
    #[pyo3(get)]
    pub scale: Vec<f64>,
    #[doc = " `sum(fit$df)`: the number of parameters (`length(coefficients)`),"]
    #[doc = " or the effective degrees of freedom of a penalised fit (`NaN` when"]
    #[doc = " one of its terms has none, R's `NA`)."]
    #[pyo3(get)]
    pub df: f64,
    #[doc = " `df.residual`: `n - sum(df)`, negative when the design has more"]
    #[doc = " parameters than observations (R does not guard this either)."]
    #[pyo3(get)]
    pub df_residual: f64,
    #[doc = " `means`: column means of the design matrix."]
    #[pyo3(get)]
    pub means: Vec<f64>,
    #[pyo3(get)]
    pub n: usize,
    #[doc = " `dist`/`parms`: the fitted distribution."]
    #[pyo3(get)]
    pub distribution: SurvregDistribution,
    #[doc = " `y`: the response as fitted (interval-censored rows with a lower"]
    #[doc = " bound of zero are recoded as left censored for log-transformed"]
    #[doc = " distributions, as `survreg` does)."]
    #[pyo3(get)]
    pub time: Vec<f64>,
    #[pyo3(get)]
    pub time2: Option<Vec<f64>>,
    #[pyo3(get)]
    pub status: Vec<i32>,
    pub covariates: Array2<f64>,
    #[doc = " Zero-based stratum of every observation."]
    #[pyo3(get)]
    pub strata: Vec<usize>,
    #[doc = " `weights`: the case weights when they were supplied."]
    #[pyo3(get)]
    pub weights: Option<Vec<f64>>,
    #[pyo3(get)]
    pub offset: Vec<f64>,
    #[doc = " The cluster used for the robust variance, when one was supplied."]
    #[pyo3(get)]
    pub cluster: Option<Vec<usize>>,
    #[doc = " `score`: the score vector at the solution."]
    #[pyo3(get)]
    pub score: Vec<f64>,
}

impl SurvregFit {
    pub fn nvar(&self) -> usize {
        self.covariates.ncols()
    }

    pub fn nstrata(&self) -> usize {
        self.scale.len()
    }

    pub fn has_intercept(&self) -> bool {
        self.nvar() > 0 && self.covariates.column(0).iter().all(|&v| v == 1.0)
    }

    // Rust callers can edit fitted fields after construction. Check the shape
    // before slicing, including the extra coefficients for estimated scales.
    pub(crate) fn check_dimensions(&self) -> SurvivalResult<()> {
        validate_length(self.n, self.covariates.nrows(), "fit design rows")?;
        validate_length(
            self.n,
            self.linear_predictors.len(),
            "fit linear predictors",
        )?;
        validate_length(self.n, self.strata.len(), "fit strata")?;
        validate_length(self.nvar(), self.means.len(), "fit means")?;
        validate_non_empty(&self.scale, "fit scale")?;
        let k = self.coefficients.len();
        let nscale = k.checked_sub(self.nvar());
        if nscale != Some(self.nstrata()) && !(nscale == Some(0) && self.nstrata() == 1) {
            return Err(SurvivalError::invalid_input(
                "fit coefficients must match the design columns and estimated scales",
            ));
        }
        validate_length(k, self.variance_matrix.len(), "fit variance rows")?;
        Ok(())
    }

    pub(crate) fn check_covariance(&self, matrix: &[Vec<f64>]) -> SurvivalResult<()> {
        let k = self.coefficients.len();
        if matrix.len() != k || matrix.iter().any(|row| row.len() != k) {
            return Err(SurvivalError::invalid_input(format!(
                "fit covariance must have shape ({k}, {k})"
            )));
        }
        Ok(())
    }

    pub(crate) fn check_stored_strata(&self) -> SurvivalResult<()> {
        if let Some(code) = self.strata.iter().find(|&&s| s >= self.nstrata()) {
            return Err(SurvivalError::invalid_input(format!(
                "fit stratum {code} is outside the fitted scales"
            )));
        }
        Ok(())
    }

    pub(crate) fn check_residual_inputs(&self) -> SurvivalResult<()> {
        self.check_dimensions()?;
        self.check_stored_strata()?;
        validate_length(self.n, self.time.len(), "fit time")?;
        validate_aft_response(&self.time, self.time2.as_deref(), &self.status)?;
        if let Some(weights) = &self.weights {
            validate_length(self.n, weights.len(), "fit weights")?;
        }
        Ok(())
    }

    pub fn predict(
        &self,
        newdata: Option<&SurvregNewdata<'_>>,
        predict_type: SurvregPredictType,
        se_fit: bool,
        p: &[f64],
        assign: Option<&[usize]>,
        terms: Option<&[usize]>,
    ) -> SurvivalResult<SurvregPrediction> {
        predict_survreg(self, newdata, predict_type, se_fit, p, assign, terms)
    }

    pub fn residuals(
        &self,
        residual_type: SurvregResidType,
        rsigma: bool,
        collapse: Option<&[usize]>,
        weighted: bool,
    ) -> SurvivalResult<SurvregResiduals> {
        residuals_survreg(self, residual_type, rsigma, collapse, weighted)
    }
}

#[pymethods]
impl SurvregFit {
    #[doc = " Pickle and copy support (see `internal::pickle`)."]
    #[cfg(feature = "python")]
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        if self.distribution.callbacks.is_none() && self.distribution.transform_callbacks.is_none()
        {
            return crate::internal::pickle::reduce(py, self)?.into_pyobject(py);
        }
        let mut metadata = self.clone();
        metadata.distribution = self.distribution.detached_callbacks();
        let state = bincode::serde::encode_to_vec(metadata, bincode::config::standard())
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        (
            py.get_type::<Self>().getattr("_from_callback_state")?,
            (
                pyo3::types::PyBytes::new(py, &state),
                self.distribution.clone(),
            ),
        )
            .into_pyobject(py)
    }

    #[cfg(feature = "python")]
    #[staticmethod]
    fn _from_callback_state(
        py: Python<'_>,
        state: &[u8],
        distribution: &SurvregDistribution,
    ) -> PyResult<Self> {
        distribution.validate()?;
        let mut result: Self = crate::internal::pickle::decode(py, state)?;
        result.distribution = distribution.clone();
        Ok(result)
    }

    #[doc = " `predict(object, newdata, type, se.fit, p, terms)`.  `offset` and"]
    #[doc = " `strata` describe the rows of `newdata`; `assign` gives the term"]
    #[doc = " number of every design column for `type = \"terms\"`."]
    #[cfg(feature = "python")]
    #[pyo3(name = "predict")]
    #[pyo3(signature = (newdata=None, predict_type="response", se_fit=false, p=None, offset=None, strata=None, assign=None, terms=None))]
    pub(crate) fn predict_py(
        &self,
        py: Python<'_>,
        newdata: Option<FloatMatrix>,
        predict_type: &str,
        se_fit: bool,
        p: Option<FloatVec>,
        offset: Option<FloatVec>,
        strata: Option<Vec<usize>>,
        assign: Option<Vec<usize>>,
        terms: Option<Vec<usize>>,
    ) -> PyResult<SurvregPrediction> {
        let predict_type = SurvregPredictType::parse(predict_type)?;
        let p = p.map_or_else(|| vec![0.1, 0.9], FloatVec::into_inner);
        let offset = offset.map(FloatVec::into_inner);
        if newdata.is_none() && (offset.is_some() || strata.is_some()) {
            return Err(SurvivalError::invalid_input(
                "offset and strata describe newdata; supply newdata as well",
            )
            .into());
        }
        let newdata = newdata
            .map(|x| {
                let nrow = x.nrow();
                x.into_shape(nrow, self.nvar(), "newdata")
            })
            .transpose()?;
        Ok(py.detach(|| {
            let newdata = newdata.as_ref().map(|covariates| SurvregNewdata {
                covariates: covariates.view(),
                offset: offset.as_deref(),
                strata: strata.as_deref(),
            });
            self.predict(
                newdata.as_ref(),
                predict_type,
                se_fit,
                &p,
                assign.as_deref(),
                terms.as_deref(),
            )
        })?)
    }

    #[doc = " `residuals(object, type, rsigma, collapse, weighted)`."]
    #[cfg(feature = "python")]
    #[pyo3(name = "residuals")]
    #[pyo3(signature = (residual_type="response", rsigma=true, collapse=None, weighted=false))]
    pub(crate) fn residuals_py(
        &self,
        py: Python<'_>,
        residual_type: &str,
        rsigma: bool,
        collapse: Option<Vec<usize>>,
        weighted: bool,
    ) -> PyResult<SurvregResiduals> {
        let residual_type = SurvregResidType::parse(residual_type)?;
        Ok(py.detach(|| self.residuals(residual_type, rsigma, collapse.as_deref(), weighted))?)
    }

    #[doc = " `x`: the design matrix, one list per row."]
    #[cfg(feature = "python")]
    #[getter(covariates)]
    fn covariates_rows(&self) -> Vec<Vec<f64>> {
        matrix_rows(&self.covariates)
    }

    fn __repr__(&self) -> String {
        format!(
            "SurvregFit(distribution='{}', n={}, coefficients={}, scale={:?}, loglik={:.4}, iterations={})",
            self.distribution.name,
            self.n,
            self.nvar(),
            self.scale,
            self.log_likelihood,
            self.iterations
        )
    }
}

pub(crate) struct FittingResponse {
    pub time: Vec<f64>,
    pub time2: Option<Vec<f64>>,
    pub status: Vec<i32>,
    pub y1: Vec<f64>,
    pub y2: Vec<f64>,
    pub logcorrect: f64,
}

pub(crate) fn fitting_response(
    data: &SurvregData,
    distribution: &SurvregDistribution,
    weights: &[f64],
) -> SurvivalResult<FittingResponse> {
    let n = data.n();
    let transform = distribution.transform;
    let transforms = transform != SurvregTransform::Identity;
    let mut time = data.time.clone();
    let mut time2 = data.time2.clone();
    let mut status = data.status.clone();
    if transform == SurvregTransform::Log
        && let Some(time2) = time2.as_mut()
    {
        for i in 0..n {
            if status[i] == 3 && time[i] == 0.0 {
                time[i] = time2[i];
                time2[i] = 1.0;
                status[i] = 2;
            }
        }
    }
    let mut logcorrect = 0.0;
    let mut y1_all_finite = true;
    let (y1, y2) =
        if transform == SurvregTransform::Log && distribution.transform_callbacks.is_none() {
            // Single fused pass for `y1[i] = time[i].ln()` and `logcorrect = -sum_{status==1} w[i]*y1[i]`.
            let mut y1 = vec![0.0; n];
            let transform_chunk = |start: usize, out: &mut [f64]| -> (f64, bool) {
                let mut sum = 0.0;
                let mut ok = true;
                for (k, slot) in out.iter_mut().enumerate() {
                    let i = start + k;
                    let ly = time[i].ln();
                    ok &= ly.is_finite();
                    *slot = ly;
                    if status[i] == 1 {
                        sum -= weights[i] * ly;
                    }
                }
                (sum, ok)
            };
            if n >= 16_384 {
                let chunk_size = n
                    .div_ceil(rayon::current_num_threads().clamp(2, 16))
                    .max(2048);
                let partials: Vec<(f64, bool)> = y1
                    .par_chunks_mut(chunk_size)
                    .enumerate()
                    .map(|(chunk_idx, out)| transform_chunk(chunk_idx * chunk_size, out))
                    .collect();
                for (sum, ok) in partials {
                    logcorrect += sum;
                    y1_all_finite &= ok;
                }
            } else {
                let (sum, ok) = transform_chunk(0, &mut y1);
                logcorrect = sum;
                y1_all_finite = ok;
            }
            let mut y2 = y1.clone();
            if let Some(t2) = time2.as_deref() {
                for i in 0..n {
                    if status[i] == 3 {
                        let ly2 = t2[i].ln();
                        y1_all_finite &= ly2.is_finite();
                        y2[i] = ly2;
                    }
                }
            }
            (y1, y2)
        } else {
            if transforms {
                let exact: Vec<_> = (0..n).filter(|&i| status[i] == 1).collect();
                if !exact.is_empty() {
                    let times: Vec<_> = exact.iter().map(|&i| time[i]).collect();
                    let derivatives = distribution.transform_derivatives(&times)?;
                    for (&i, d) in exact.iter().zip(derivatives) {
                        logcorrect += weights[i] * d.ln();
                    }
                }
            }
            let (y1, y2) = distribution.transformed_endpoints(&time, time2.as_deref(), &status)?;
            y1_all_finite = y1.iter().chain(&y2).all(|v| v.is_finite());
            (y1, y2)
        };
    if !y1_all_finite || !logcorrect.is_finite() {
        return Err(SurvivalError::invalid_input(
            "Invalid survival times for this distribution",
        ));
    }
    Ok(FittingResponse {
        time,
        time2,
        status,
        y1,
        y2,
        logcorrect,
    })
}

pub(crate) fn derfun(
    distribution: &SurvregDistribution,
    response: &FittingResponse,
    eta: &[f64],
    sigma: impl Fn(usize) -> f64 + Sync,
) -> SurvivalResult<(Vec<f64>, Vec<f64>)> {
    if distribution.family != SurvregFamily::Custom {
        let n = response.y1.len();
        return Ok(with_builtin_kernel!(distribution, kernel => {
            let d0 = kernel.density(0.0);
            let mut dg = vec![0.0; n];
            let mut ddg = vec![0.0; n];
            let fill_chunk = |start: usize, dg_c: &mut [f64], ddg_c: &mut [f64]| {
                for k in 0..dg_c.len() {
                    let i = start + k;
                    (dg_c[k], ddg_c[k]) = location_deriv_with_zero(
                        kernel,
                        d0,
                        response.y1[i],
                        response.y2[i],
                        response.status[i],
                        eta[i],
                        sigma(i),
                    );
                }
            };
            if n >= 16_384 {
                let chunk_size = n.div_ceil(rayon::current_num_threads().clamp(2, 16)).max(2048);
                dg.par_chunks_mut(chunk_size)
                    .zip(ddg.par_chunks_mut(chunk_size))
                    .enumerate()
                    .for_each(|(chunk_idx, (dg_c, ddg_c))| {
                        fill_chunk(chunk_idx * chunk_size, dg_c, ddg_c);
                    });
            } else {
                fill_chunk(0, &mut dg, &mut ddg);
            }
            (dg, ddg)
        }));
    }
    let scale: Vec<_> = (0..response.y1.len()).map(sigma).collect();
    let deriv = survreg_derivatives(
        distribution,
        &response.y1,
        &response.y2,
        &response.status,
        eta,
        &scale,
    )?;
    Ok(deriv.into_iter().map(|d| (d[1], d[2])).unzip())
}

pub(crate) struct Survreg6Fit {
    pub beta: Vec<f64>,
    pub iter: usize,
    pub var: Array2<f64>,
    pub loglik: f64,
    pub converged: bool,
    pub u: Vec<f64>,
}

fn newton_step(
    kernel: &SurvregKernel<'_>,
    beta: &[f64],
    lik: &SurvregLikelihood,
    tol_chol: f64,
) -> SurvivalResult<(Vec<f64>, bool)> {
    let mut chol = lik.imat.clone();
    let use_jj = cholesky2(&mut chol, tol_chol) < 0;
    if use_jj {
        chol = match &lik.jj {
            Some(jj) => jj.clone(),
            None => kernel.jj(beta)?,
        };
        cholesky2(&mut chol, tol_chol);
    }
    let mut step = lik.u.clone();
    chsolve2(&chol, &mut step);
    Ok((step, use_jj))
}

fn invert_information(imat: &Array2<f64>, tol_chol: f64) -> SurvivalResult<Array2<f64>> {
    symmetric_inverse_via_cholesky(imat, tol_chol)
        .map(|inverse| inverse.inverse)
        .map_err(|_| {
            SurvivalError::computation(
                "the information matrix is not finite; the fit diverged (use starting estimates?)",
            )
        })
}

pub(crate) fn survreg6(
    kernel: &SurvregKernel<'_>,
    maxiter: usize,
    mut beta: Vec<f64>,
    eps: f64,
    tol_chol: f64,
) -> SurvivalResult<Survreg6Fit> {
    let owned_design = kernel.covariates.as_standard_layout();
    let kernel = SurvregKernel {
        covariates: owned_design.view(),
        ..*kernel
    };
    let kernel = &kernel;
    let nvar = kernel.nvar();
    let nstrat = kernel.nstrat;
    let nvar2 = kernel.nvar2();
    let mut newbeta = beta.clone();
    let mut workspace = SurvregWorkspace::default();

    let lik = kernel.evaluate_with_workspace(&beta, false, &mut workspace)?;
    let mut loglik = lik.loglik;
    let mut usave = lik.u.clone();
    let (step, mut with_jj) = newton_step(kernel, &beta, &lik, tol_chol)?;
    for i in 0..nvar2 {
        newbeta[i] = beta[i] + step[i];
    }
    if maxiter == 0 {
        return Ok(Survreg6Fit {
            var: invert_information(&lik.imat, tol_chol)?,
            beta,
            iter: 0,
            loglik,
            converged: true,
            u: usave,
        });
    }

    let mut halving = 0;
    let mut newlik = kernel.evaluate_with_workspace(&newbeta, with_jj, &mut workspace)?;
    usave.clone_from(&newlik.u);
    for iter in 1..=maxiter {
        let newlk = newlik.loglik;
        let bad = !newlk.is_finite()
            || (0..nvar2).any(|j| !newlik.imat[[j, j]].is_finite() || !newlik.u[j].is_finite());
        if !bad
            && halving == 0
            && ((1.0 - loglik / newlk).abs() <= eps || (loglik - newlk).abs() <= eps)
        {
            beta[..nvar2].copy_from_slice(&newbeta[..nvar2]);
            return Ok(Survreg6Fit {
                var: invert_information(&newlik.imat, tol_chol)?,
                beta,
                iter,
                loglik: newlk,
                converged: true,
                u: usave,
            });
        }

        if bad || newlk < loglik {
            halving += 1;
            for i in 0..nvar2 {
                newbeta[i] = (newbeta[i] + 2.0 * beta[i]) / 3.0;
            }
            if halving == 1 {
                for i in 0..nstrat {
                    if beta[nvar + i] - newbeta[nvar + i] > 1.1 {
                        newbeta[nvar + i] = beta[nvar + i] - 1.1;
                    }
                }
            }
        } else {
            halving = 0;
            loglik = newlk;
            let (step, used_jj) = newton_step(kernel, &newbeta, &newlik, tol_chol)?;
            with_jj = used_jj;
            beta[..nvar2].copy_from_slice(&newbeta[..nvar2]);
            for (value, delta) in newbeta.iter_mut().zip(&step) {
                *value += delta;
            }
        }
        newlik = kernel.evaluate_with_workspace(&newbeta, with_jj, &mut workspace)?;
        usave.clone_from(&newlik.u);
    }

    let information = if halving == 0 && newlik.loglik.is_finite() && newlik.loglik >= loglik {
        beta[..nvar2].copy_from_slice(&newbeta[..nvar2]);
        newlik.imat
    } else {
        kernel
            .evaluate_with_workspace(&beta, false, &mut workspace)?
            .imat
    };
    Ok(Survreg6Fit {
        var: invert_information(&information, tol_chol)?,
        beta,
        iter: maxiter,
        loglik,
        converged: false,
        u: usave,
    })
}

fn glim_start(x: ArrayView2<'_, f64>, wt: &[f64], rhs_weight: &[f64], tol_chol: f64) -> Vec<f64> {
    let nvar = x.ncols();
    let n = x.nrows();
    let mut matrix = Array2::<f64>::zeros((nvar, nvar));
    let mut rhs = vec![0.0; nvar];
    let parallel_slice = (n >= 16_384 && x.is_standard_layout())
        .then(|| x.as_slice())
        .flatten();
    let chunk_size = || {
        n.div_ceil(rayon::current_num_threads().clamp(2, 16))
            .max(2048)
    };
    if nvar >= GRAM_MIN_VARIABLES {
        if let Some(slice) = parallel_slice {
            let chunk_size = chunk_size();
            for part in (0..n)
                .into_par_iter()
                .step_by(chunk_size)
                .map(|start| {
                    let mut local = vec![0.0; nvar];
                    for i in start..(start + chunk_size).min(n) {
                        let rw = rhs_weight[i];
                        for (sum, &val) in local.iter_mut().zip(&slice[i * nvar..(i + 1) * nvar]) {
                            *sum += rw * val;
                        }
                    }
                    local
                })
                .collect::<Vec<_>>()
            {
                for (a, b) in rhs.iter_mut().zip(&part) {
                    *a += b;
                }
            }
        } else {
            for (i, row) in x.outer_iter().enumerate() {
                for (sum, &value) in rhs.iter_mut().zip(row) {
                    *sum += rhs_weight[i] * value;
                }
            }
        }
        let mut scratch = None;
        add_weighted_gram_parallel(&mut matrix, x, wt, 1.0, &mut scratch);
    } else if let Some(slice) = parallel_slice {
        let chunk_size = chunk_size();
        for (lr, lm) in (0..n)
            .into_par_iter()
            .step_by(chunk_size)
            .map(|start| {
                let mut local_rhs = vec![0.0; nvar];
                let mut local_mat = vec![0.0; nvar * nvar];
                for i in start..(start + chunk_size).min(n) {
                    let row = &slice[i * nvar..(i + 1) * nvar];
                    let (rw, wi) = (rhs_weight[i], wt[i]);
                    for j in 0..nvar {
                        local_rhs[j] += rw * row[j];
                        let wj = wi * row[j];
                        for k in 0..=j {
                            local_mat[j * nvar + k] += wj * row[k];
                        }
                    }
                }
                (local_rhs, local_mat)
            })
            .collect::<Vec<_>>()
        {
            for (a, b) in rhs.iter_mut().zip(&lr) {
                *a += b;
            }
            for j in 0..nvar {
                for k in 0..=j {
                    matrix[[j, k]] += lm[j * nvar + k];
                }
            }
        }
    } else {
        for (i, row) in x.outer_iter().enumerate() {
            for j in 0..nvar {
                rhs[j] += rhs_weight[i] * row[j];
                for k in 0..=j {
                    matrix[[j, k]] += wt[i] * row[j] * row[k];
                }
            }
        }
    }
    for j in 0..nvar {
        for k in 0..j {
            matrix[[k, j]] = matrix[[j, k]];
        }
    }
    cholesky2(&mut matrix, tol_chol);
    chsolve2(&matrix, &mut rhs);
    rhs
}

fn all_finite<'a>(values: impl IntoIterator<Item = &'a f64>) -> bool {
    values.into_iter().all(|v| v.is_finite())
}

pub(crate) fn intercept_only_fit(
    distribution: &SurvregDistribution,
    response: &FittingResponse,
    weights: &[f64],
    offset: &[f64],
    strata: &[usize],
    nstrata: usize,
    nstrat2: usize,
    scale: f64,
    eps: f64,
    tol_chol: f64,
) -> SurvivalResult<Survreg6Fit> {
    let n = response.y1.len();
    let yy_owned: Vec<f64>;
    let yy: &[f64] = if response.time2.is_none() {
        &response.y1
    } else {
        yy_owned = (0..n)
            .map(|i| {
                if response.status[i] != 3 {
                    response.y1[i]
                } else {
                    (response.y1[i] + response.y2[i]) / 2.0
                }
            })
            .collect();
        &yy_owned
    };
    let coef = distribution.init(yy, weights)?;
    let vars = if scale > 0.0 {
        scale.ln()
    } else {
        (4.0 * coef[1]).ln() / 2.0
    };
    if !vars.is_finite() {
        return Err(SurvivalError::computation(
            "initial iteration failed (use starting estimates?)",
        ));
    }
    let mut coef0 = vec![coef[0]];
    coef0.extend(std::iter::repeat_n(vars, nstrata));
    let sigma = vars.exp();
    if response.time2.is_none() && distribution.family != SurvregFamily::Custom {
        // When there are no interval-censored rows, `eta == y1`, so `z == +0.0`
        // for every row and `(dg, ddg)` depends only on `status in {0, 1, 2}`.
        let table: [(f64, f64); 3] = with_builtin_kernel!(distribution, kernel => {
            let d0 = kernel.density(0.0);
            [
                location_deriv_with_zero(kernel, d0, 0.0, 0.0, 0, 0.0, sigma),
                location_deriv_with_zero(kernel, d0, 0.0, 0.0, 1, 0.0, sigma),
                location_deriv_with_zero(kernel, d0, 0.0, 0.0, 2, 0.0, sigma),
            ]
        });
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..n {
            let (dg_i, ddg_i) = table[response.status[i] as usize];
            let wi = weights[i];
            let wti = -ddg_i * wi;
            num += wi * dg_i + wti * (response.y1[i] - offset[i]);
            den += wti;
        }
        coef0[0] = num / den;
    } else {
        let (dg, ddg) = derfun(distribution, response, yy, |_| sigma)?;
        let wt: Vec<f64> = ddg.iter().zip(weights).map(|(d, w)| -d * w).collect();
        coef0[0] = (0..n)
            .map(|i| weights[i] * dg[i] + wt[i] * (yy[i] - offset[i]))
            .sum::<f64>()
            / wt.iter().sum::<f64>();
    }
    let ones = Array2::<f64>::ones((n, 1));
    let kernel0 = SurvregKernel {
        y1: &response.y1,
        y2: &response.y2,
        status: &response.status,
        covariates: ones.view(),
        weights,
        offset,
        strata,
        nstrat: nstrat2,
        distribution,
    };
    survreg6(&kernel0, 20, coef0, eps, tol_chol)
}

/// R's robust variance `t(D) %*% D` for `D = residuals(fit, "dfbeta", collapse =
/// cluster, weighted = TRUE)`, accumulated one row of `D` at a time.
pub(crate) fn robust_variance(
    fit: &SurvregFit,
    cluster: Option<&[usize]>,
) -> SurvivalResult<Vec<Vec<f64>>> {
    let width = fit.coefficients.len();
    let mut sandwich = vec![vec![0.0; width]; width];
    visit_weighted_dfbeta(fit, cluster, |row| {
        for j in 0..width {
            for k in 0..width {
                sandwich[j][k] += row[j] * row[k];
            }
        }
    })?;
    Ok(sandwich)
}

pub fn survreg_fit(
    data: &SurvregData,
    distribution: &SurvregDistribution,
    init: Option<&[f64]>,
    scale: f64,
    control: &SurvregControl,
    robust: bool,
) -> SurvivalResult<SurvregFit> {
    survreg_fit_with_nstrata(data, distribution, init, scale, control, robust, None)
}

pub fn survreg_fit_with_nstrata(
    data: &SurvregData,
    distribution: &SurvregDistribution,
    init: Option<&[f64]>,
    scale: f64,
    control: &SurvregControl,
    robust: bool,
    nstrata: Option<usize>,
) -> SurvivalResult<SurvregFit> {
    let result = fit_survreg_engine(data, distribution, init, scale, control, nstrata)?;
    let raw = result.fit;
    let n = data.n();
    let mut fit = SurvregFit {
        coefficients: raw.coefficients,
        icoef: raw.icoef,
        variance_matrix: raw.var,
        naive_variance_matrix: None,
        log_likelihood: raw.loglik[1],
        intercept_only_log_likelihood: raw.loglik[0],
        iterations: raw.iter,
        converged: raw.converged,
        linear_predictors: raw.linear_predictors,
        scale: result.scales,
        df: raw.df as f64,
        df_residual: n as f64 - raw.df as f64,
        means: result.means,
        n,
        distribution: distribution.clone(),
        time: result.response.time,
        time2: result.response.time2,
        status: result.response.status,
        covariates: data.covariates.clone(),
        strata: result.strata,
        weights: data.weights.clone(),
        offset: result.offset,
        cluster: data.cluster.clone(),
        score: raw.score,
    };
    if robust || data.cluster.is_some() {
        let sandwich = robust_variance(&fit, data.cluster.as_deref())?;
        fit.naive_variance_matrix = Some(std::mem::replace(&mut fit.variance_matrix, sandwich));
    }
    mark_singular(&mut fit);
    Ok(fit)
}

pub(crate) struct SurvregEngineResult {
    pub fit: SurvregFitResult,
    pub response: FittingResponse,
    pub means: Vec<f64>,
    pub scales: Vec<f64>,
    pub strata: Vec<usize>,
    pub offset: Vec<f64>,
}

pub(crate) fn fit_survreg_engine(
    data: &SurvregData,
    distribution: &SurvregDistribution,
    init: Option<&[f64]>,
    scale: f64,
    control: &SurvregControl,
    nstrata: Option<usize>,
) -> SurvivalResult<SurvregEngineResult> {
    data.validate()?;
    distribution.validate()?;
    control.validate()?;
    let n = data.n();
    let nvar = data.nvar();
    let nstrata = data.fitting_strata(nstrata)?;
    let eps = control.rel_tolerance;
    let tol_chol = control.toler_chol;

    let scale = distribution.scale.unwrap_or(scale);
    if !scale.is_finite() || scale < 0.0 {
        return Err(SurvivalError::invalid_input("Invalid scale value"));
    }
    if scale > 0.0 && nstrata > 1 {
        return Err(SurvivalError::invalid_input(
            "The scale argument is not valid with multiple strata",
        ));
    }
    let weights: Vec<f64> = data.weights.clone().unwrap_or_else(|| vec![1.0; n]);
    let offset: Vec<f64> = data.offset.clone().unwrap_or_else(|| vec![0.0; n]);
    let strata: Vec<usize> = data.strata.clone().unwrap_or_else(|| vec![0; n]);
    let response = fitting_response(data, distribution, &weights)?;
    let nstrat2 = if scale > 0.0 { 0 } else { nstrata };
    let nvar2 = nvar + nstrat2;

    let x_original = data.design();
    let x_cow = x_original.as_standard_layout();
    let x_slice = x_cow.as_slice().expect("standard layout");
    let first_row = &x_slice[..nvar];
    let chunk_rows = if n >= 16_384 {
        n.div_ceil(rayon::current_num_threads().clamp(2, 16))
            .max(2048)
    } else {
        n
    };
    let scan_stats = |chunk: &[f64]| -> (Vec<f64>, bool, Vec<bool>, Vec<bool>) {
        let mut sums = vec![0.0; nvar];
        let mut col0_one = true;
        let mut is_bin = vec![true; nvar];
        let mut is_const = vec![true; nvar];
        for row in chunk.chunks_exact(nvar) {
            if row[0] != 1.0 {
                col0_one = false;
            }
            for j in 0..nvar {
                let v = row[j];
                sums[j] += v;
                is_bin[j] &= v == 0.0 || v == 1.0;
                is_const[j] &= v == first_row[j];
            }
        }
        (sums, col0_one, is_bin, is_const)
    };
    let (sums, all_ones_col0, is_bin, is_const) = if n >= 16_384 {
        let partials: Vec<_> = x_slice
            .par_chunks(chunk_rows * nvar)
            .map(scan_stats)
            .collect();
        let mut sums = vec![0.0; nvar];
        let mut col0_one = true;
        let mut is_bin = vec![true; nvar];
        let mut is_const = vec![true; nvar];
        for (s, c0, b, c) in partials {
            col0_one &= c0;
            for j in 0..nvar {
                sums[j] += s[j];
                is_bin[j] &= b[j];
                is_const[j] &= c[j];
            }
        }
        (sums, col0_one, is_bin, is_const)
    } else {
        scan_stats(x_slice)
    };
    let means: Vec<f64> = sums.into_iter().map(|s| s / n as f64).collect();
    let okay_cols: Vec<bool> = (0..nvar).map(|j| is_bin[j] || is_const[j]).collect();

    let mut rescaled: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut x_owned: Option<Array2<f64>> = None;
    if init.is_none() && all_ones_col0 && nvar > 1 && !okay_cols.iter().all(|&ok| ok) {
        let center: Vec<f64> = (0..nvar)
            .map(|j| if okay_cols[j] { 0.0 } else { means[j] })
            .collect();
        let sum_sq_chunk = |chunk: &[f64]| -> Vec<f64> {
            let mut ss = vec![0.0; nvar];
            for row in chunk.chunks_exact(nvar) {
                for j in 0..nvar {
                    if !okay_cols[j] {
                        let d = row[j] - means[j];
                        ss[j] += d * d;
                    }
                }
            }
            ss
        };
        let ss = if n >= 16_384 {
            let mut total = vec![0.0; nvar];
            for part in x_slice
                .par_chunks(chunk_rows * nvar)
                .map(sum_sq_chunk)
                .collect::<Vec<_>>()
            {
                for (a, b) in total.iter_mut().zip(&part) {
                    *a += b;
                }
            }
            total
        } else {
            sum_sq_chunk(x_slice)
        };
        let stdev: Vec<f64> = (0..nvar)
            .map(|j| {
                if okay_cols[j] {
                    1.0
                } else {
                    (ss[j] / (n - 1) as f64).sqrt()
                }
            })
            .collect();
        let inv_stdev: Vec<f64> = stdev.iter().map(|&s| 1.0 / s).collect();
        let mut owned = x_cow.to_owned();
        let x_mut = owned.as_slice_mut().expect("standard layout");
        let rescale_chunk = |chunk: &mut [f64]| {
            for row in chunk.chunks_exact_mut(nvar) {
                for j in 0..nvar {
                    if !okay_cols[j] {
                        row[j] = (row[j] - center[j]) * inv_stdev[j];
                    }
                }
            }
        };
        if n >= 16_384 {
            x_mut
                .par_chunks_mut(chunk_rows * nvar)
                .for_each(rescale_chunk);
        } else {
            rescale_chunk(x_mut);
        }
        x_owned = Some(owned);
        rescaled = Some((center, stdev));
    }
    let x = match x_owned.as_ref() {
        Some(owned) => owned.view(),
        None => x_cow.view(),
    };

    let meanonly = nvar == 1 && all_ones_col0;
    let yy_owned: Vec<f64>;
    let yy: &[f64] = if response.time2.is_none() {
        &response.y1
    } else {
        yy_owned = (0..n)
            .map(|i| {
                if response.status[i] != 3 {
                    response.y1[i]
                } else {
                    (response.y1[i] + response.y2[i]) / 2.0
                }
            })
            .collect();
        &yy_owned
    };
    let fit0 = if meanonly {
        None
    } else {
        let fit0 = intercept_only_fit(
            distribution,
            &response,
            &weights,
            &offset,
            &strata,
            nstrata,
            nstrat2,
            scale,
            eps,
            tol_chol,
        )?;
        if !all_finite(&fit0.beta) || !fit0.loglik.is_finite() || !all_finite(fit0.var.iter()) {
            return Err(SurvivalError::computation(
                "initial iteration failed (use starting estimates?)",
            ));
        }
        Some(fit0)
    };

    let start: Vec<f64> = match init {
        Some(init) => {
            let mut start = init.to_vec();
            validate_finite(&start, "init")?;
            if start.len() == nvar && nvar2 > nvar {
                let fit0 = fit0.as_ref().ok_or_else(|| {
                    SurvivalError::invalid_input("Wrong length for initial parameters")
                })?;
                start.extend_from_slice(&fit0.beta[1..]);
            }
            if start.len() != nvar2 {
                return Err(SurvivalError::invalid_input(
                    "Wrong length for initial parameters",
                ));
            }
            if scale > 0.0 {
                start.push(scale.ln());
            }
            start
        }
        None => {
            let vars: Vec<f64> = match &fit0 {
                Some(fit0) => fit0.beta[1..].to_vec(),
                None => {
                    let coef = distribution.init(yy, &weights)?;
                    let value = if scale > 0.0 {
                        scale.ln()
                    } else {
                        (4.0 * coef[1]).ln() / 2.0
                    };
                    vec![value; nstrata]
                }
            };
            let sigmas: Vec<f64> = vars.iter().map(|value| value.exp()).collect();
            let (wt, rhs_weight): (Vec<f64>, Vec<f64>) = if response.time2.is_none()
                && distribution.family != SurvregFamily::Custom
            {
                let tables: Vec<[(f64, f64); 3]> = with_builtin_kernel!(distribution, kernel => {
                    let d0 = kernel.density(0.0);
                    sigmas
                        .iter()
                        .map(|&sig| {
                            [
                                location_deriv_with_zero(kernel, d0, 0.0, 0.0, 0, 0.0, sig),
                                location_deriv_with_zero(kernel, d0, 0.0, 0.0, 1, 0.0, sig),
                                location_deriv_with_zero(kernel, d0, 0.0, 0.0, 2, 0.0, sig),
                            ]
                        })
                        .collect()
                });
                let mut wt = Vec::with_capacity(n);
                let mut rhs_weight = Vec::with_capacity(n);
                if nstrata == 1 {
                    let tbl = tables[0];
                    for i in 0..n {
                        let (dg_i, ddg_i) = tbl[response.status[i] as usize];
                        let wi = weights[i];
                        let wti = -ddg_i * wi;
                        wt.push(wti);
                        rhs_weight.push(wti * (response.y1[i] - offset[i]) + wi * dg_i);
                    }
                } else {
                    for i in 0..n {
                        let (dg_i, ddg_i) = tables[strata[i]][response.status[i] as usize];
                        let wi = weights[i];
                        let wti = -ddg_i * wi;
                        wt.push(wti);
                        rhs_weight.push(wti * (response.y1[i] - offset[i]) + wi * dg_i);
                    }
                }
                (wt, rhs_weight)
            } else {
                let eta: Vec<f64> = yy.iter().zip(&offset).map(|(y, o)| y - o).collect();
                let (dg, ddg) = derfun(distribution, &response, yy, |i| sigmas[strata[i]])?;
                let wt: Vec<f64> = ddg.iter().zip(&weights).map(|(d, w)| -d * w).collect();
                let rhs_weight: Vec<f64> = (0..n)
                    .map(|i| wt[i] * eta[i] + weights[i] * dg[i])
                    .collect();
                (wt, rhs_weight)
            };
            let mut start = glim_start(x, &wt, &rhs_weight, tol_chol);
            start.extend(vars);
            start
        }
    };

    let kernel = SurvregKernel {
        y1: &response.y1,
        y2: &response.y2,
        status: &response.status,
        covariates: x,
        weights: &weights,
        offset: &offset,
        strata: &strata,
        nstrat: nstrat2,
        distribution,
    };
    let fit = survreg6(&kernel, control.iter_max, start, eps, tol_chol)?;
    let mut coefficients = fit.beta;
    coefficients.truncate(nvar2);
    let (icoef, loglik0) = match &fit0 {
        Some(fit0) => (fit0.beta.clone(), fit0.loglik),
        None => (coefficients.clone(), fit.loglik),
    };
    let linear_predictors: Vec<f64> = if n >= 16_384 {
        let x_slice = x.as_slice().expect("standard layout");
        let loc = &coefficients[..nvar];
        (0..n)
            .into_par_iter()
            .map(|i| {
                let row = &x_slice[i * nvar..(i + 1) * nvar];
                row.iter().zip(loc).map(|(xv, b)| xv * b).sum::<f64>() + offset[i]
            })
            .collect()
    } else {
        x.outer_iter()
            .zip(&offset)
            .map(|(row, o)| {
                row.iter()
                    .zip(&coefficients[..nvar])
                    .map(|(x, b)| x * b)
                    .sum::<f64>()
                    + o
            })
            .collect()
    };

    let mut var = fit.var;
    let was_rescaled = rescaled.is_some();
    if let Some((center, stdev)) = rescaled {
        let mut vtemp = Array2::<f64>::eye(nvar2);
        for j in 0..nvar {
            vtemp[[j, j]] = 1.0 / stdev[j];
        }
        for j in 1..nvar {
            vtemp[[0, j]] = -center[j] / stdev[j];
        }
        let coef =
            Array2::from_shape_vec((nvar2, 1), coefficients.clone()).expect("nvar2 coefficients");
        coefficients = vtemp.dot(&coef).column(0).to_vec();
        var = vtemp.dot(&var).dot(&vtemp.t());
    }
    let variance_matrix: Vec<Vec<f64>> = var.outer_iter().map(|row| row.to_vec()).collect();

    let scales: Vec<f64> = if scale > 0.0 {
        vec![scale]
    } else {
        coefficients[nvar..].iter().map(|v| v.exp()).collect()
    };
    Ok(SurvregEngineResult {
        fit: SurvregFitResult {
            coefficients,
            icoef,
            var: variance_matrix,
            loglik: [
                loglik0 + response.logcorrect,
                fit.loglik + response.logcorrect,
            ],
            iter: fit.iter,
            converged: fit.converged,
            linear_predictors,
            df: nvar2,
            score: fit.u,
            rescaled: was_rescaled,
        },
        means,
        scales,
        response,
        strata,
        offset,
    })
}

pub(crate) fn mark_singular(fit: &mut SurvregFit) {
    let nvar = fit.nvar();
    let variance = fit
        .naive_variance_matrix
        .as_deref()
        .unwrap_or(&fit.variance_matrix);
    let singular: Vec<bool> = (0..nvar).map(|j| variance[j][j] == 0.0).collect();
    for (coefficient, &is_singular) in fit.coefficients.iter_mut().zip(&singular) {
        if is_singular {
            *coefficient = f64::NAN;
        }
    }
}

pub(crate) fn survreg_from_codes(
    time: Vec<f64>,
    status: Vec<f64>,
    covariates: Vec<Vec<f64>>,
    weights: Option<Vec<f64>>,
    offsets: Option<Vec<f64>>,
    initial_beta: Option<Vec<f64>>,
    strata: Option<Vec<usize>>,
    distribution: Option<&str>,
    max_iter: Option<usize>,
    eps: Option<f64>,
    tol_chol: Option<f64>,
    time2: Option<Vec<f64>>,
    fixed_scale: Option<f64>,
    distribution_parameter: Option<f64>,
) -> SurvivalResult<SurvregFit> {
    let parms: Option<Vec<f64>> = distribution_parameter.map(|df| vec![df]);
    let distribution =
        SurvregDistribution::from_name(distribution.unwrap_or("weibull"), parms.as_deref())?;
    let status: Vec<i32> = status
        .iter()
        .enumerate()
        .map(|(index, &code)| {
            if code.fract() == 0.0 && (0.0..=3.0).contains(&code) {
                Ok(code as i32)
            } else {
                Err(SurvivalError::invalid_input(format!(
                    "status must contain the codes 0, 1, 2 or 3; got {code} at index {index}"
                )))
            }
        })
        .collect::<SurvivalResult<_>>()?;
    let data = SurvregData {
        time,
        time2,
        status,
        covariates: matrix_from_rows(&covariates, "covariates")?,
        weights,
        offset: offsets,
        strata,
        cluster: None,
    };
    let defaults = SurvregControl::default();
    let control = SurvregControl {
        iter_max: max_iter.unwrap_or(defaults.iter_max),
        rel_tolerance: eps.unwrap_or(defaults.rel_tolerance),
        toler_chol: tol_chol.unwrap_or(defaults.toler_chol),
        ..defaults
    };
    survreg_fit(
        &data,
        &distribution,
        initial_beta.as_deref(),
        fixed_scale.unwrap_or(0.0),
        &control,
        false,
    )
}

#[doc = " `survreg.fit` with typed inputs: [`survreg_fit`] for Python, accepting a"]
#[doc = " user-defined [`SurvregDistribution`]."]
#[cfg(feature = "python")]
#[pyfunction(name = "survreg_fit")]
#[pyo3(signature = (data, distribution, init=None, scale=0.0, control=None, robust=None, nstrat=None))]
pub(crate) fn survreg_fit_py(
    py: Python<'_>,
    data: &SurvregData,
    distribution: &SurvregDistribution,
    init: Option<Vec<f64>>,
    scale: f64,
    control: Option<SurvregControl>,
    robust: Option<bool>,
    nstrat: Option<usize>,
) -> PyResult<SurvregFit> {
    let control = control.unwrap_or_default();
    Ok(py.detach(|| {
        survreg_fit_with_nstrata(
            data,
            distribution,
            init.as_deref(),
            scale,
            &control,
            robust.unwrap_or(false),
            nstrat,
        )
    })?)
}

#[cfg(test)]
mod input_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regression::survreg_distributions::{SurvregFamily, SurvregTransform};

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
            "expected {expected}, got {actual}"
        );
    }

    fn ovarian() -> SurvregData {
        let time = vec![
            59.0, 115.0, 156.0, 421.0, 431.0, 448.0, 464.0, 475.0, 477.0, 563.0, 638.0, 744.0,
        ];
        let status = vec![1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0];
        let age = [
            72.3315, 74.4932, 66.4658, 53.3644, 50.3397, 56.4301, 56.9370, 59.8548, 64.1753,
            55.1781, 56.7562, 50.1096,
        ];
        let covariates = Array2::from_shape_fn((12, 2), |(i, j)| if j == 0 { 1.0 } else { age[i] });
        SurvregData::try_new(time, status, covariates, None, None, None, None, None).unwrap()
    }

    #[test]
    fn control_defaults_are_r_defaults() {
        let control = SurvregControl::default();
        assert_eq!(control.iter_max, 30);
        assert_eq!(control.rel_tolerance, 1e-9);
        assert_eq!(control.toler_chol, 1e-10);
        assert_eq!(control.outer_max, 10);
        assert!(SurvregControl::new(30, 0.0, 1e-10, 10).is_err());
    }

    #[test]
    fn data_validation_rejects_bad_inputs() {
        let base = ovarian();
        let n = base.n();
        assert!(
            SurvregData::try_new(
                base.time.clone(),
                vec![4; n],
                base.covariates.clone(),
                None,
                None,
                None,
                None,
                None
            )
            .is_err()
        );
        assert!(
            SurvregData::try_new(
                base.time.clone(),
                vec![3; n],
                base.covariates.clone(),
                None,
                None,
                None,
                None,
                None
            )
            .is_err(),
            "interval rows need time2"
        );
        assert!(
            SurvregData::try_new(
                base.time.clone(),
                base.status.clone(),
                base.covariates.clone(),
                None,
                Some(vec![0.0; n]),
                None,
                None,
                None
            )
            .is_err(),
            "weights must be positive"
        );
        assert!(
            SurvregData::try_new(
                base.time.clone(),
                base.status.clone(),
                Array2::zeros((n, 0)),
                None,
                None,
                None,
                None,
                None
            )
            .is_err()
        );
        assert_eq!(base.nstrata(), 1);
    }

    #[test]
    fn prediction_nan_offsets_do_not_hide_location_standard_errors() {
        let fit = survreg_fit(
            &ovarian(),
            &SurvregDistribution::from_name("weibull", None).unwrap(),
            None,
            0.0,
            &SurvregControl::default(),
            false,
        )
        .unwrap();
        let x = ndarray::array![[1.0, f64::NAN], [1.0, 60.0]];
        let offset = [0.0, f64::NAN];
        let newdata = SurvregNewdata {
            covariates: x.view(),
            offset: Some(&offset),
            strata: None,
        };
        let lp = fit
            .predict(
                Some(&newdata),
                SurvregPredictType::Lp,
                true,
                &[],
                None,
                None,
            )
            .unwrap();
        assert!(lp.fit.iter().all(|row| row[0].is_nan()));
        let se = lp.se_fit.unwrap();
        assert!(se[0][0].is_nan());
        assert!(se[1][0].is_finite());
        let terms = fit
            .predict(
                Some(&newdata),
                SurvregPredictType::Terms,
                true,
                &[],
                Some(&[0, 1]),
                None,
            )
            .unwrap();
        assert!(terms.fit[0][0].is_nan());
        assert_close(
            terms.fit[1][0],
            (60.0 - fit.means[1]) * fit.coefficients[1],
            1e-12,
        );
        assert!(terms.se_fit.unwrap()[1][0].is_finite());
    }

    #[test]
    fn weibull_fit_matches_r() {
        let fit = survreg_fit(
            &ovarian(),
            &SurvregDistribution::from_name("weibull", None).unwrap(),
            None,
            0.0,
            &SurvregControl::default(),
            false,
        )
        .unwrap();
        assert!(fit.converged);
        assert_eq!(fit.coefficients.len(), 3);
        assert_eq!(fit.df, 3.0);
        assert_eq!(fit.df_residual, 9.0);
        assert_eq!(fit.scale.len(), 1);
        assert_eq!(fit.icoef.len(), 2);
        assert_eq!(fit.variance_matrix.len(), 3);
        assert!(fit.log_likelihood > fit.intercept_only_log_likelihood);
        assert!(fit.score.iter().all(|s| s.abs() < 1e-6));
        for (i, lp) in fit.linear_predictors.iter().enumerate() {
            let expected = fit.coefficients[0] + fit.coefficients[1] * fit.covariates[[i, 1]];
            assert_close(*lp, expected, 1e-10);
        }
        let mean_age = fit.covariates.column(1).sum() / 12.0;
        assert_close(fit.means[1], mean_age, 1e-12);
    }

    #[test]
    fn exponential_fixes_the_scale_at_one() {
        let fit = survreg_fit(
            &ovarian(),
            &SurvregDistribution::from_name("exponential", None).unwrap(),
            None,
            0.0,
            &SurvregControl::default(),
            false,
        )
        .unwrap();
        assert_eq!(fit.scale, vec![1.0]);
        assert_eq!(fit.coefficients.len(), 2);
        assert_eq!(fit.variance_matrix.len(), 2);
        assert_eq!(fit.icoef, vec![fit.icoef[0], 0.0]);
        assert_eq!(fit.df, 2.0);
    }

    #[test]
    fn fixed_scale_agrees_with_the_fixed_distribution() {
        let data = ovarian();
        let weibull = SurvregDistribution::from_name("weibull", None).unwrap();
        let fixed = survreg_fit(
            &data,
            &weibull,
            None,
            1.0,
            &SurvregControl::default(),
            false,
        )
        .unwrap();
        let exponential = survreg_fit(
            &data,
            &SurvregDistribution::from_name("exponential", None).unwrap(),
            None,
            0.0,
            &SurvregControl::default(),
            false,
        )
        .unwrap();
        for (a, b) in fixed.coefficients.iter().zip(&exponential.coefficients) {
            assert_close(*a, *b, 1e-12);
        }
        assert_close(fixed.log_likelihood, exponential.log_likelihood, 1e-12);
    }

    #[test]
    fn user_starting_values_are_honoured() {
        let data = ovarian();
        let weibull = SurvregDistribution::from_name("weibull", None).unwrap();
        let reference = survreg_fit(
            &data,
            &weibull,
            None,
            0.0,
            &SurvregControl::default(),
            false,
        )
        .unwrap();
        let from_init = survreg_fit(
            &data,
            &weibull,
            Some(&[7.0, 0.0]),
            0.0,
            &SurvregControl::default(),
            false,
        )
        .unwrap();
        for (a, b) in reference.coefficients.iter().zip(&from_init.coefficients) {
            assert_close(*a, *b, 1e-6);
        }
        assert!(
            survreg_fit(
                &data,
                &weibull,
                Some(&[7.0, 0.0, -0.3]),
                0.0,
                &SurvregControl::default(),
                false
            )
            .is_ok()
        );
        assert!(
            survreg_fit(
                &data,
                &weibull,
                Some(&[7.0]),
                0.0,
                &SurvregControl::default(),
                false
            )
            .is_err()
        );
        assert!(
            survreg_fit(
                &data,
                &weibull,
                Some(&[7.0, 0.0, 1.0, 2.0]),
                0.0,
                &SurvregControl::default(),
                false
            )
            .is_err()
        );
    }

    #[test]
    fn indefinite_information_takes_the_jj_step_as_r_does() {
        let data = ovarian();
        for (name, expected, loglik, iter) in [
            (
                "lognormal",
                [
                    11.701_859_522_329_269,
                    -0.095_839_930_809_458_17,
                    -0.776_636_167_471_362_7,
                ],
                -52.608_054_041_853_52,
                27,
            ),
            (
                "t",
                [
                    2_079.895_859_200_901,
                    -27.063_395_933_205_125,
                    4.655_623_836_140_029,
                ],
                -52.740_090_934_516_374,
                9,
            ),
        ] {
            let fit = survreg_fit(
                &data,
                &SurvregDistribution::from_name(name, None).unwrap(),
                Some(&[0.0, 0.0]),
                0.0,
                &SurvregControl::default(),
                false,
            )
            .unwrap();
            assert_eq!(fit.iterations, iter, "{name}");
            for (actual, expected) in fit.coefficients.iter().zip(expected) {
                assert_close(*actual, expected, 1e-12);
            }
            assert_close(fit.log_likelihood, loglik, 1e-12);
        }
    }

    #[test]
    fn zero_iterations_return_the_starting_point() {
        let data = ovarian();
        let weibull = SurvregDistribution::from_name("weibull", None).unwrap();
        let control = SurvregControl {
            iter_max: 0,
            ..SurvregControl::default()
        };
        let fit = survreg_fit(
            &data,
            &weibull,
            Some(&[6.0, 0.1, -0.2]),
            0.0,
            &control,
            false,
        )
        .unwrap();
        assert_eq!(fit.iterations, 0);
        assert_eq!(fit.coefficients, vec![6.0, 0.1, -0.2]);
    }

    #[test]
    fn non_positive_times_are_accepted_by_untransformed_distributions() {
        let time = vec![0.0, 0.7, 1.4, 0.0, 2.0, 0.0, 3.3, 1.0];
        let status = vec![2, 1, 1, 2, 1, 2, 1, 1];
        let covariates =
            Array2::from_shape_fn((8, 2), |(i, j)| if j == 0 { 1.0 } else { i as f64 });
        let data =
            SurvregData::try_new(time, status, covariates, None, None, None, None, None).unwrap();
        let gaussian = SurvregDistribution::from_name("gaussian", None).unwrap();
        let fit = survreg_fit(
            &data,
            &gaussian,
            None,
            0.0,
            &SurvregControl::default(),
            false,
        )
        .unwrap();
        assert!(fit.converged);
        let weibull = SurvregDistribution::from_name("weibull", None).unwrap();
        let err = survreg_fit(
            &data,
            &weibull,
            None,
            0.0,
            &SurvregControl::default(),
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("Invalid survival times"));
    }

    #[test]
    fn interval_lower_bound_of_zero_becomes_left_censored() {
        let time = vec![0.0, 1.0, 2.0, 1.5, 3.0, 2.5];
        let time2 = vec![2.0, 3.0, 2.0, 1.5, 4.0, 2.5];
        let status = vec![3, 3, 1, 1, 3, 0];
        let covariates = Array2::ones((6, 1));
        let data = SurvregData::try_new(
            time,
            status,
            covariates,
            Some(time2),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let weibull = SurvregDistribution::from_name("weibull", None).unwrap();
        let fit = survreg_fit(
            &data,
            &weibull,
            None,
            0.0,
            &SurvregControl::default(),
            false,
        )
        .unwrap();
        assert_eq!(fit.status[0], 2);
        assert_eq!(fit.time[0], 2.0);
        assert_eq!(fit.time2.as_ref().unwrap()[0], 1.0);
        assert!(fit.converged);
    }

    #[test]
    fn strata_estimate_one_scale_per_stratum() {
        let mut data = ovarian();
        data.strata = Some((0..data.n()).map(|i| i % 2).collect());
        let weibull = SurvregDistribution::from_name("weibull", None).unwrap();
        let fit = survreg_fit(
            &data,
            &weibull,
            None,
            0.0,
            &SurvregControl::default(),
            false,
        )
        .unwrap();
        assert_eq!(fit.scale.len(), 2);
        assert_eq!(fit.coefficients.len(), 4);
        assert_eq!(fit.icoef.len(), 3);
        assert!(
            survreg_fit(
                &data,
                &weibull,
                None,
                1.0,
                &SurvregControl::default(),
                false
            )
            .is_err()
        );
    }

    #[test]
    fn robust_variance_is_the_dfbeta_crossproduct() {
        let mut data = ovarian();
        data.cluster = Some((0..data.n()).map(|i| i / 3).collect());
        let weibull = SurvregDistribution::from_name("weibull", None).unwrap();
        let fit =
            survreg_fit(&data, &weibull, None, 0.0, &SurvregControl::default(), true).unwrap();
        let naive = fit.naive_variance_matrix.as_ref().unwrap();
        assert_eq!(naive.len(), 3);
        let dfbeta = fit
            .residuals(
                SurvregResidType::Dfbeta,
                true,
                data.cluster.as_deref(),
                true,
            )
            .unwrap();
        assert_eq!(dfbeta.values.len(), 4);
        for (j, actual_row) in fit.variance_matrix.iter().enumerate() {
            for (k, actual) in actual_row.iter().enumerate() {
                let expected: f64 = dfbeta.values.iter().map(|row| row[j] * row[k]).sum();
                assert_close(*actual, expected, 1e-12);
            }
        }
    }

    #[test]
    fn redundant_columns_get_nan_coefficients() {
        let mut data = ovarian();
        let doubled_age = data.covariates.column(1).mapv(|age| 2.0 * age);
        data.covariates
            .push_column(doubled_age.view())
            .expect("one value per row");
        let weibull = SurvregDistribution::from_name("weibull", None).unwrap();
        let fit = survreg_fit(
            &data,
            &weibull,
            None,
            0.0,
            &SurvregControl::default(),
            false,
        )
        .unwrap();
        assert!(fit.coefficients[2].is_nan());
        assert!(fit.coefficients[1].is_finite());
        assert_eq!(fit.variance_matrix[2][2], 0.0);
    }

    #[test]
    fn nonbinary_constants_preserve_the_identified_aft_fit() {
        let weibull = SurvregDistribution::from_name("weibull", None).unwrap();
        let control = SurvregControl::default();
        for robust in [false, true] {
            for constant in [-1.0, 2.0, -0.1] {
                let mut data = ovarian();
                let reference = survreg_fit(&data, &weibull, None, 0.0, &control, robust).unwrap();
                data.covariates
                    .push_column(ndarray::Array1::from_elem(data.n(), constant).view())
                    .unwrap();
                let fit = survreg_fit(&data, &weibull, None, 0.0, &control, robust).unwrap();
                assert!(fit.converged);
                assert!(fit.coefficients[2].is_nan());
                assert_eq!(fit.coefficients.len(), 4);
                assert_eq!(fit.covariates.ncols(), 3);
                assert_eq!(fit.df, 4.0);
                for (a, b) in [0, 1, 3].into_iter().zip(0..3) {
                    assert_close(fit.coefficients[a], reference.coefficients[b], 1e-9);
                    assert_eq!(fit.variance_matrix[a][2], 0.0);
                    assert_eq!(fit.variance_matrix[2][a], 0.0);
                    for (c, d) in [0, 1, 3].into_iter().zip(0..3) {
                        assert_close(
                            fit.variance_matrix[a][c],
                            reference.variance_matrix[b][d],
                            1e-9,
                        );
                    }
                }
                assert_eq!(fit.variance_matrix[2][2], 0.0);
                assert_close(fit.log_likelihood, reference.log_likelihood, 1e-10);
                for (actual, expected) in fit
                    .linear_predictors
                    .iter()
                    .zip(&reference.linear_predictors)
                {
                    assert_close(*actual, *expected, 1e-9);
                }
            }
        }
    }

    #[test]
    fn saturated_designs_report_a_negative_df_residual() {
        let data = SurvregData::try_new(
            vec![1.0, 2.0, 3.0],
            vec![1, 1, 1],
            ndarray::array![[1.0, 0.5, 2.0], [1.0, 1.5, 1.0], [1.0, 2.5, 4.0]],
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let fit = survreg_fit(
            &data,
            &SurvregDistribution::from_name("weibull", None).unwrap(),
            None,
            0.0,
            &SurvregControl::default(),
            false,
        )
        .unwrap();
        assert_eq!(fit.n, 3);
        assert_eq!(fit.df, 4.0);
        assert_eq!(fit.df_residual, -1.0);
    }

    #[test]
    fn custom_distribution_matches_its_builtin_twin() {
        let data = ovarian();
        let builtin = SurvregDistribution::from_name("lognormal", None).unwrap();
        let custom = SurvregDistribution::custom(
            "mine",
            SurvregFamily::Gaussian,
            SurvregTransform::Log,
            None,
            None,
        );
        let a = survreg_fit(
            &data,
            &builtin,
            None,
            0.0,
            &SurvregControl::default(),
            false,
        )
        .unwrap();
        let b = survreg_fit(&data, &custom, None, 0.0, &SurvregControl::default(), false).unwrap();
        assert_eq!(a.coefficients, b.coefficients);
        assert_eq!(a.log_likelihood, b.log_likelihood);
        assert_eq!(b.distribution.name, "mine");
    }

    #[test]
    fn status_codes_and_distribution_names_are_parsed() {
        let data = ovarian();
        let fit = survreg_from_codes(
            data.time.clone(),
            data.status.iter().map(|&s| f64::from(s)).collect(),
            matrix_rows(&data.covariates),
            None,
            None,
            None,
            None,
            Some("t"),
            None,
            None,
            None,
            None,
            None,
            Some(6.0),
        )
        .unwrap();
        assert_eq!(fit.distribution.parms, vec![6.0]);
        assert!(
            survreg_from_codes(
                data.time.clone(),
                vec![0.5; data.n()],
                matrix_rows(&data.covariates),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .is_err()
        );
    }
}
