use super::*;
use crate::internal::numpy_utils::{extract_opt_vec_f64, extract_opt_vec_i32, extract_vec_f64};

#[doc = " Sum rows by ascending integer group; squares returns error quadrature."]
#[pyfunction(name = "grouped_sum")]
#[pyo3(signature = (values, group, *, squares=false))]
fn grouped_sum_py(
    py: Python<'_>,
    values: crate::internal::numpy_utils::FloatMatrix,
    group: crate::internal::numpy_utils::IntVec,
    squares: bool,
) -> PyResult<crate::internal::numpy_utils::FloatMatrix> {
    Ok(crate::internal::numpy_utils::FloatMatrix::new(py.detach(
        || crate::core::grouped_sum(values.view(), &group, squares),
    )?))
}

#[doc = " `coxcount1`: risk sets of right-censored data for `tt()` terms."]
#[pyfunction(name = "coxcount1")]
#[pyo3(signature = (survival, strata=None))]
fn coxcount1_py(
    py: Python<'_>,
    survival: &SurvivalData,
    #[pyo3(from_py_with = extract_opt_vec_i32)] strata: Option<Vec<i32>>,
) -> PyResult<CoxCountOutput> {
    Ok(py.detach(|| crate::core::coxcount1(survival, strata.as_deref()))?)
}

#[doc = " `coxcount2`: risk sets of (start, stop] data for `tt()` terms."]
#[pyfunction(name = "coxcount2")]
#[pyo3(signature = (counting, strata=None))]
fn coxcount2_py(
    py: Python<'_>,
    counting: &CountingProcessData,
    #[pyo3(from_py_with = extract_opt_vec_i32)] strata: Option<Vec<i32>>,
) -> PyResult<CoxCountOutput> {
    Ok(py.detach(|| crate::core::coxcount2(counting, strata.as_deref()))?)
}

#[doc = " The B-spline basis of a `pspline()` term."]
#[pyfunction(name = "pspline_basis")]
fn pspline_basis_py(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_vec_f64)] x: Vec<f64>,
    nterm: usize,
    degree: usize,
    boundary_knots: (f64, f64),
) -> PyResult<PsplineBasis> {
    Ok(py.detach(|| crate::core::pspline_basis(&x, nterm, degree, boundary_knots))?)
}

#[doc = " R's `ns(x, df, knots, intercept, Boundary.knots)` natural spline basis."]
#[pyfunction(name = "ns_basis")]
#[pyo3(signature = (x, df=None, knots=None, intercept=false, boundary_knots=None))]
fn ns_basis_py(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_vec_f64)] x: Vec<f64>,
    df: Option<usize>,
    #[pyo3(from_py_with = extract_opt_vec_f64)] knots: Option<Vec<f64>>,
    intercept: bool,
    boundary_knots: Option<(f64, f64)>,
) -> PyResult<crate::core::SplineBasisResult> {
    Ok(py.detach(|| crate::core::ns_basis(&x, df, knots.as_deref(), intercept, boundary_knots))?)
}

#[doc = " R's `bs(x, df, knots, degree, intercept, Boundary.knots)` B-spline basis."]
#[pyfunction(name = "bs_basis")]
#[pyo3(signature = (x, df=None, knots=None, degree=3, intercept=false, boundary_knots=None))]
fn bs_basis_py(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_vec_f64)] x: Vec<f64>,
    df: Option<usize>,
    #[pyo3(from_py_with = extract_opt_vec_f64)] knots: Option<Vec<f64>>,
    degree: usize,
    intercept: bool,
    boundary_knots: Option<(f64, f64)>,
) -> PyResult<crate::core::SplineBasisResult> {
    Ok(py.detach(|| {
        crate::core::bs_basis(&x, df, knots.as_deref(), degree, intercept, boundary_knots)
    })?)
}

#[doc = " Rebuilds an object pickled by its class's `__reduce__` from the class"]
#[doc = " and the state `internal::pickle` encoded."]
#[pyfunction(name = "_unpickle")]
fn unpickle(cls: &Bound<'_, pyo3::types::PyType>, state: &[u8]) -> PyResult<Py<PyAny>> {
    use crate::internal::pickle::decode;
    let py = cls.py();
    macro_rules! restore {
        ($($class:ty),+ $(,)?) => {$(
            if cls.is(py.get_type::<$class>()) {
                return Ok(Py::new(py, decode::<$class>(py, state)?)?.into_any());
            }
        )+};
    }
    restore!(
        CoxPHFit,
        crate::regression::CoxphFitResult,
        crate::regression::TieMethod,
        CoxpenalFit,
        CoxPenalty,
        CoxPenaltyTerms,
        PenaltyHistory,
        PenaltyController,
        PenaltyControlState,
        crate::concordance::ConcordanceFit,
        crate::concordance::ConcordanceCounts,
        crate::concordance::ConcordanceRanks,
        SurvregFit,
        crate::regression::SurvpenalFitResult,
        crate::regression::SurvregFitResult,
        SurvregControl,
        SurvregDistribution,
        SurvregFamily,
        SurvregTransform,
        SurvfitKMResult,
        CoxSurvRawResult,
        SurvfitCounts,
        SurvfitInfluence,
        SurvfitAJResult,
        SurvfitAJCounts,
        SurvfitAJInfluence,
        crate::validation::AnovaRow,
        crate::validation::AnovaCoxphResult,
        crate::validation::YatesContrast,
        crate::validation::YatesPrediction,
        crate::validation::SurvCheckFlags,
        crate::validation::SurvCheckTransitions,
        crate::validation::SurvCheckEvents,
        crate::data_prep::TcutResult,
        crate::core::SplineBasisResult,
        crate::surv_analysis::SurvDiffResult,
        crate::population::SurvExpResult,
        crate::population::PyearsResult,
        crate::population::RateTable,
        crate::population::Uspop2Data,
    );
    Err(pyo3::exceptions::PyValueError::new_err(format!(
        "_unpickle cannot restore a {}",
        cls.name()?
    )))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(grouped_sum_py, m)?)?;
    m.add_function(wrap_pyfunction!(aareg_fit_py, m)?)?;
    m.add_function(wrap_pyfunction!(cox_callback, m)?)?;
    m.add_class::<CoxPenaltyTerms>()?;
    m.add_function(wrap_pyfunction!(coxph_fit, m)?)?;
    m.add_function(wrap_pyfunction!(crate::regression::coxph_fit_raw, m)?)?;
    m.add_function(wrap_pyfunction!(coxphms_fit_py, m)?)?;
    m.add_function(wrap_pyfunction!(coxpenal_fit, m)?)?;
    m.add_function(wrap_pyfunction!(cch_fit, m)?)?;
    m.add_function(wrap_pyfunction!(cch_borgan_fit, m)?)?;
    m.add_function(wrap_pyfunction!(coxcount1_py, m)?)?;
    m.add_function(wrap_pyfunction!(coxcount2_py, m)?)?;
    m.add_function(wrap_pyfunction!(cipoisson_py, m)?)?;
    m.add_function(wrap_pyfunction!(pchisq_py, m)?)?;
    m.add_function(wrap_pyfunction!(pspline_basis_py, m)?)?;
    m.add_function(wrap_pyfunction!(ns_basis_py, m)?)?;
    m.add_function(wrap_pyfunction!(bs_basis_py, m)?)?;
    m.add_function(wrap_pyfunction!(cox_zph_py, m)?)?;
    m.add_function(wrap_pyfunction!(cox_zph_smooth_py, m)?)?;
    m.add_function(wrap_pyfunction!(coxph_detail_py, m)?)?;
    m.add_function(wrap_pyfunction!(coxph_wtest_py, m)?)?;
    m.add_function(wrap_pyfunction!(unpickle, m)?)?;

    register_classes!(
        m,
        AaregFitResult,
        PsplineBasis,
        CoxCountOutput,
        CoxPHFit,
        crate::regression::CoxphFitResult,
        CoxPenalty,
        CoxpenalFit,
        PenaltyHistory,
        PenaltyController,
        PenaltyControlState,
        crate::regression::TieMethod,
        CoxPrediction,
        CoxTermsPrediction,
        Basehaz,
        CoxSurvfitCurve,
        SchoenfeldResiduals,
        CoxphDetail,
        CoxphWtest,
        CoxZph,
        CoxZphTest,
        CoxZphSmooth,
        LinkFunctionParams,
        CchFitResult,
    );

    Ok(())
}
