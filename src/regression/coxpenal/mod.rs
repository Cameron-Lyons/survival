mod kernel;

#[cfg(feature = "python")]
pub use crate::regression::penalized::CallbackPenalty;
#[cfg(feature = "python")]
pub use crate::regression::penalized::callbacks::ControlledPenalty;
pub use crate::regression::penalized::{
    CoxPenaltyTerms, FrailtyFamily, FrailtyMethod, FrailtyPenalty, ModelTerm, PenaltyHistory,
    PenaltyTerm, PsplineMethod, PsplinePenalty, RidgePenalty,
};

use self::kernel::{InnerFit, Kernel, KernelData};
use crate::constants::{COX_CONVERGENCE_TOLERANCE, COX_MAX_ITER, COX_RANK_TOLERANCE};
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::matrix::matrix_rows;
use crate::internal::numpy_utils::{FloatMatrix, FloatVec, IntVec};
use crate::internal::validation::validate_finite;
use crate::regression::cox_optimizer::{
    TieMethod, add_predictor_parts, predictor_bound_needs_anchor,
};
#[cfg(feature = "python")]
use crate::regression::coxph::newdata_from_python;
use crate::regression::coxph::{
    Basehaz, CoxNewData, CoxPHFit, CoxSurvfitCurve, CoxphData, FittedCox, RiskPredictors,
    SortedRows, SurvfitOptions, centre_offset_by_stratum, nocenter_columns,
    predictor_origin_scales, predictor_origins, predictor_scales,
};
use crate::regression::coxph_wtest::wald_statistic;
use crate::regression::log_scale::LogScale;
use crate::regression::penalized::df::{DfInput, TermDf, coxpenal_df};
use crate::regression::penalized::terms::{
    Composer, PenaltyCallback, build_term_states, closest_saved, drop_sparse_column, histories,
    model_terms, penalty_shape, update_controls, validate_terms,
};
use ndarray::Array2;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

pub const COXPENAL_OUTER_MAX: usize = 10;

#[derive(Debug, Clone)]
pub struct CoxpenalData {
    pub cox: CoxphData,
    pub terms: Vec<ModelTerm>,
}

impl CoxpenalData {
    pub fn try_new(cox: CoxphData, terms: Vec<ModelTerm>) -> SurvivalResult<Self> {
        let data = Self { cox, terms };
        data.validate()?;
        Ok(data)
    }

    fn validate(&self) -> SurvivalResult<()> {
        self.cox.validate()?;
        self.cox.check_fit_input()?;
        validate_terms(self.cox.x.ncols(), &self.terms)
    }
}

#[derive(Debug, Clone)]
pub struct CoxpenalOptions {
    pub method: TieMethod,
    pub init: Option<Vec<f64>>,
    pub iter_max: usize,
    pub outer_max: usize,
    pub eps: f64,
    pub toler_chol: f64,
    pub nocenter: Option<Vec<f64>>,
    pub cluster: Option<Vec<i32>>,
}

impl Default for CoxpenalOptions {
    fn default() -> Self {
        Self {
            method: TieMethod::Efron,
            init: None,
            iter_max: COX_MAX_ITER,
            outer_max: COXPENAL_OUTER_MAX,
            eps: COX_CONVERGENCE_TOLERANCE,
            toler_chol: COX_RANK_TOLERANCE,
            nocenter: Some(vec![-1.0, 0.0, 1.0]),
            cluster: None,
        }
    }
}

#[doc = " A fitted penalised Cox model (R's `coxph.penal` object)."]
#[doc = ""]
#[doc = " The dense coefficients live in `coxph`, a [`CoxPHFit`] whose"]
#[doc = " coefficients, variance (`H^{-1}`), means, linear predictors (including a"]
#[doc = " sparse frailty) and martingale residuals are those of the penalised fit;"]
#[doc = " its `predict()` and residual methods are R's for a `coxph.penal` object."]
#[pyclass(module = "survival._survival", skip_from_py_object)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoxpenalFit {
    pub coxph: CoxPHFit,
    curve_fit: Option<CoxPHFit>,
    pub var2: Array2<f64>,
    #[doc = " Outer iterations and total inner iterations."]
    #[pyo3(get)]
    pub iter: [usize; 2],
    #[doc = " Outer iterations whose inner loop used up `iter.max` (R warns about"]
    #[doc = " them)."]
    #[pyo3(get)]
    pub inner_failures: Vec<usize>,
    #[doc = " Effective degrees of freedom of each model term."]
    #[pyo3(get)]
    pub df: Vec<f64>,
    #[doc = " The penalty at the first and the final outer iteration."]
    #[pyo3(get)]
    pub penalty: [f64; 2],
    pub pterms: Vec<u8>,
    #[doc = " R's `assign2`: the columns of each term in the dense design (a"]
    #[doc = " sparse term keeps its original column)."]
    #[pyo3(get)]
    pub assign2: Vec<Vec<usize>>,
    #[pyo3(get)]
    pub history: Vec<PenaltyHistory>,
    #[doc = " The fitted frailties of a sparse term (`frail`) and the diagonal"]
    #[doc = " of their variance (`fvar`)."]
    #[pyo3(get)]
    pub frail: Option<Vec<f64>>,
    #[pyo3(get)]
    pub fvar: Option<Vec<f64>>,
    #[doc = " 0-based frailty group of each observation."]
    #[pyo3(get)]
    pub frail_index: Option<Vec<usize>>,
    #[doc = " The last penalty evaluations (`coxlist1` for the sparse term,"]
    #[doc = " `coxlist2` for the dense ones); `cox.zph` adds the dense second"]
    #[doc = " derivative to the information of a fit without a sparse term."]
    #[pyo3(get)]
    pub coxlist1: Option<CoxPenaltyTerms>,
    #[pyo3(get)]
    pub coxlist2: Option<CoxPenaltyTerms>,
}

fn dot_row(x: &Array2<f64>, row: usize, coef: &[f64]) -> f64 {
    x.row(row).iter().zip(coef).map(|(v, b)| v * b).sum()
}

impl CoxpenalFit {
    pub fn fit(data: CoxpenalData, options: CoxpenalOptions) -> SurvivalResult<Self> {
        data.validate()?;
        let CoxpenalData {
            cox: data,
            terms: model_terms,
        } = data;
        if options.method == TieMethod::Exact {
            return Err(SurvivalError::invalid_input(
                "penalised Cox models support ties = 'breslow' or 'efron' only",
            ));
        }
        if options.outer_max == 0 {
            return Err(SurvivalError::invalid_input("invalid value for outer.max"));
        }
        let n = data.n();
        let nevent = data.status.iter().filter(|&&s| s == 1).count();
        let n_eff = nevent as f64;
        let weights = data.weights.clone().unwrap_or_else(|| vec![1.0; n]);
        let (offset, offset_mean, offset_centers) =
            centre_offset_by_stratum(data.offset.as_deref(), n, data.strata.as_deref());
        let eps2 = options.eps.sqrt();

        let (pterms, sparse_term, shape) = penalty_shape(&model_terms);
        let (xx, assign2, frailx, nfrail) = drop_sparse_column(data.x.view(), &model_terms);
        let nvar = xx.ncols();

        let (init, finit) = match &options.init {
            None => (vec![0.0; nvar], vec![0.0; nfrail]),
            Some(init) if init.len() == nvar => (init.clone(), vec![0.0; nfrail]),
            Some(init) if init.len() == nvar + nfrail => {
                (init[..nvar].to_vec(), init[nvar..].to_vec())
            }
            Some(_) => {
                return Err(SurvivalError::invalid_input(
                    "Wrong length for inital values",
                ));
            }
        };
        validate_finite(&init, "init")?;
        validate_finite(&finit, "init")?;

        let terms = build_term_states(
            &model_terms,
            &assign2,
            &xx,
            frailx.as_deref(),
            nfrail,
            n,
            &data.status,
            eps2,
        )?;
        let need_df = terms.iter().any(|term| term.needs_df());
        let mut composer = Composer::new(terms, nfrail, nvar, shape.full_imat, false);
        composer.neff = n_eff;

        let nocenter = nocenter_columns(&xx, options.nocenter.as_deref());
        let docenter: Vec<bool> = nocenter.iter().map(|&skip| !skip).collect();
        let mut kernel = Kernel::new(KernelData {
            stop: &data.time,
            start: data.entry.as_deref(),
            status: &data.status,
            x: &xx,
            weights: &weights,
            offset: &offset,
            unsafe_offsets: offset_centers.is_some(),
            strata: data.strata.as_deref(),
            frail: frailx.as_deref(),
            nfrail,
            efron: options.method == TieMethod::Efron,
            docenter: &docenter,
        });
        let means = kernel.means().to_vec();

        let mut loglik0 = kernel.initial_loglik(&init)?;
        if shape.dense {
            let mut beta = init.clone();
            loglik0 += composer.call(2, &mut beta)?.penalty;
        }

        let mut iter2 = 0;
        let mut iter = 0;
        let mut inner_failures = Vec::new();
        let mut theta_save: Vec<Vec<f64>> = Vec::new();
        let mut coef_save: Vec<Vec<f64>> = Vec::new();
        let mut fcoef_save: Vec<Vec<f64>> = Vec::new();
        let mut init = init;
        let mut finit = finit;
        let mut penalty0 = 0.0;
        let mut penalty = 0.0;
        let mut coxfit: Option<InnerFit> = None;
        let mut beta = Vec::new();
        let mut fbeta = Vec::new();
        let mut fdiag = Vec::new();
        let mut dftemp: Option<TermDf> = None;
        for outer in 1..=options.outer_max {
            let thetas: Vec<f64> = composer.terms.iter().map(|term| term.state.theta).collect();
            beta = init.clone();
            fbeta = finit.clone();
            let inner = kernel.newton(
                options.iter_max,
                &mut beta,
                &mut fbeta,
                options.eps,
                options.toler_chol,
                shape,
                &mut composer,
            )?;
            iter = outer;
            iter2 += inner.iter;
            if inner.iter >= options.iter_max {
                inner_failures.push(outer);
            }
            theta_save.push(thetas);
            coef_save.push(beta.clone());
            fcoef_save.push(fbeta.clone());
            fdiag = inner.fdiag.clone();
            if nfrail > 0 && composer.coxlist1.flag[0] {
                fdiag[..nfrail].fill(0.0);
            }
            if shape.dense {
                for i in 0..nvar {
                    if composer.coxlist2.flag[i] {
                        fdiag[nfrail + i] = 0.0;
                    }
                }
            }
            if need_df {
                dftemp = Some(coxpenal_df(DfInput {
                    hmat: &inner.hmat,
                    hinv: &inner.hinv,
                    fdiag: &fdiag,
                    assign: &assign2,
                    shape,
                    pen1: &composer.coxlist1.second,
                    pen2: &composer.coxlist2.second,
                    sparse_term,
                })?);
            }
            penalty = 0.0;
            if nfrail > 0 {
                penalty -= composer.coxlist1.penalty;
            }
            if shape.dense {
                penalty -= composer.coxlist2.penalty;
            }
            let loglik1 = inner.loglik + penalty;
            if outer == 1 {
                penalty0 = penalty;
            }

            let done = update_controls(
                &mut composer.terms,
                outer,
                loglik1,
                inner.loglik,
                n_eff,
                dftemp.as_ref(),
                &beta,
                &fbeta,
            )?;
            coxfit = Some(inner);
            if done {
                break;
            }

            let next: Vec<f64> = composer.terms.iter().map(|term| term.state.theta).collect();
            let which = closest_saved(&theta_save, &next);
            init = coef_save[which].clone();
            finit = fcoef_save[which].clone();
        }
        let coxfit = coxfit.expect("outer.max >= 1");

        let center: f64 = means.iter().zip(&beta).map(|(m, b)| m * b).sum();
        let lp_no_frailty: Vec<f64> = (0..n)
            .map(|i| offset[i] + dot_row(&xx, i, &beta) - center)
            .collect();
        let (lp, lp_no_frailty) = match &frailx {
            Some(frailx) => (
                lp_no_frailty
                    .iter()
                    .zip(frailx)
                    .map(|(lp, &g)| lp + fbeta[g])
                    .collect(),
                Some(lp_no_frailty),
            ),
            None => (lp_no_frailty, None),
        };

        let dftemp = match dftemp {
            Some(df) => df,
            None => coxpenal_df(DfInput {
                hmat: &coxfit.hmat,
                hinv: &coxfit.hinv,
                fdiag: &fdiag,
                assign: &assign2,
                shape,
                pen1: &composer.coxlist1.second,
                pen2: &composer.coxlist2.second,
                sparse_term,
            })?,
        };
        let coefficients: Vec<f64> = (0..nvar)
            .map(|i| {
                if fdiag[nfrail + i] == 0.0 {
                    f64::NAN
                } else {
                    beta[i]
                }
            })
            .collect();
        let coef_or_zero: Vec<f64> = coefficients
            .iter()
            .map(|b| if b.is_nan() { 0.0 } else { *b })
            .collect();

        let residuals = if data.entry.is_none() {
            let expected = kernel.expected_events()?;
            Some(
                data.status
                    .iter()
                    .zip(&expected)
                    .map(|(&s, e)| f64::from(s) - e)
                    .collect(),
            )
        } else {
            None
        };
        let shift: Vec<f64> = coef_or_zero
            .iter()
            .enumerate()
            .map(|(i, b)| b - options.init.as_ref().map_or(0.0, |init| init[i]))
            .collect();
        let wald_test = wald_statistic(&dftemp.var, &shift, options.toler_chol)?;

        let sorted = SortedRows::by_time(&data.time, data.strata.as_deref());
        let mut dense_retained = None;
        let retain_offset_or_frailty = offset_centers.is_some()
            || fbeta
                .iter()
                .any(|value| predictor_bound_needs_anchor(value.abs()));
        let retained =
            predictor_origins(xx.view(), &beta, &sorted, retain_offset_or_frailty).map(|origins| {
                let original_offset = data.offset.clone().unwrap_or_else(|| vec![0.0; n]);
                let dense = predictor_scales(
                    xx.view(),
                    &beta,
                    &means,
                    &original_offset,
                    &sorted,
                    &origins,
                );
                let origin_scales = predictor_origin_scales(&origins, &means, &beta);
                let public = |values: &[LogScale]| {
                    values
                        .iter()
                        .enumerate()
                        .map(|(i, &value)| {
                            add_predictor_parts(value, origin_scales[sorted.stratum_index[i]])
                                .log_value()
                        })
                        .collect()
                };
                if lp_no_frailty.is_some() {
                    dense_retained = Some(RiskPredictors::new(
                        origins.clone(),
                        dense.clone(),
                        origin_scales.clone(),
                        public(&dense),
                    ));
                }
                let scales = if let Some(frail) = &frailx {
                    dense
                        .iter()
                        .enumerate()
                        .map(|(i, &value)| {
                            add_predictor_parts(value, LogScale::from_log(fbeta[frail[i]]))
                        })
                        .collect()
                } else {
                    dense
                };
                let public_values = public(&scales);
                RiskPredictors::new(origins, scales, origin_scales, public_values)
            });
        let lp = retained.as_ref().map_or(lp, |saved| saved.values.clone());

        let coxph = CoxPHFit::from_fitted(
            CoxphData { x: xx, ..data },
            FittedCox {
                method: options.method,
                coefficients,
                var: dftemp.var,
                loglik: [loglik0, coxfit.loglik + penalty],
                iter: iter2,
                flag: coxfit.flag,
                means,
                nocenter,
                first: coxfit.u[nfrail..].to_vec(),
                linear_predictors: lp,
                offset_mean,
                retained,
                residuals,
                wald_test,
            },
            options.cluster.as_deref(),
        )?;
        let curve_fit = lp_no_frailty.map(|lp| {
            let mut curve = coxph.clone();
            curve.linear_predictors = lp;
            if let Some(saved) = dense_retained {
                curve.restore_retained_predictors(saved);
            } else {
                for value in &mut curve.linear_predictors {
                    *value += offset_mean;
                }
            }
            curve
        });

        let history = histories(&composer.terms);
        Ok(Self {
            coxph,
            curve_fit,
            var2: dftemp.var2,
            iter: [iter, iter2],
            inner_failures,
            df: dftemp.df,
            penalty: [penalty0, penalty],
            pterms,
            assign2,
            history,
            frail: frailx.is_some().then_some(fbeta),
            fvar: dftemp.fvar,
            frail_index: frailx,
            coxlist1: sparse_term.map(|_| composer.coxlist1),
            coxlist2: shape.dense.then_some(composer.coxlist2),
        })
    }

    fn curve_source(&self) -> &CoxPHFit {
        self.curve_fit.as_ref().unwrap_or(&self.coxph)
    }

    pub fn basehaz(&self, centered: bool) -> SurvivalResult<Basehaz> {
        self.curve_source().basehaz(centered)
    }

    fn check_newdata_allowed(&self) -> SurvivalResult<()> {
        if self.frail.is_some() {
            return Err(SurvivalError::invalid_input(
                "Newdata cannot be used when a model has frailty terms",
            ));
        }
        Ok(())
    }

    pub fn survfit(
        &self,
        newdata: Option<&CoxNewData>,
        options: SurvfitOptions,
    ) -> SurvivalResult<Vec<CoxSurvfitCurve>> {
        if newdata.is_some() {
            self.check_newdata_allowed()?;
        }
        self.curve_source().survfit(newdata, options)
    }

    pub fn expected_survival(
        &self,
        newdata: &CoxNewData,
        group: &[usize],
        weights: &[f64],
        y: Option<&[f64]>,
        times: Option<&[f64]>,
        method: &str,
    ) -> SurvivalResult<crate::population::SurvExpResult> {
        self.check_newdata_allowed()?;
        self.curve_source()
            .expected_survival(newdata, group, weights, y, times, method)
    }

    pub fn survfit_individual(
        &self,
        newdata: &CoxNewData,
        id: &[i32],
        options: SurvfitOptions,
    ) -> SurvivalResult<Vec<CoxSurvfitCurve>> {
        self.check_newdata_allowed()?;
        self.curve_source().survfit_individual(newdata, id, options)
    }
}

#[doc = " A penalty term for [`coxpenal_fit`]: `ridge()`, `pspline()`, `frailty()`"]
#[doc = " or a Python callback."]
#[pyclass(module = "survival._survival", from_py_object)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoxPenalty {
    pub term: PenaltyTerm,
}

#[cfg(feature = "python")]
#[pymethods]
impl CoxPenalty {
    #[doc = " Pickle and copy support (see `internal::pickle`); a callback term"]
    #[doc = " pickles its callable, which pickle must be able to reach by name."]
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        match &self.term {
            PenaltyTerm::Controlled(callback) => (
                py.get_type::<Self>().getattr("controlled")?,
                (
                    callback.pfun.clone_ref(py),
                    callback.cfun.clone_ref(py),
                    callback.diag,
                    callback.sparse,
                    callback.needs_df,
                ),
            )
                .into_pyobject(py),
            PenaltyTerm::Callback(callback) => (
                py.get_type::<Self>().getattr("callback")?,
                (callback.fexpr.clone_ref(py), callback.diag, callback.sparse),
            )
                .into_pyobject(py),
            _ => crate::internal::pickle::reduce(py, self)?.into_pyobject(py),
        }
    }

    #[doc = " `ridge(..., theta, df, eps, scale)`; `scale_values` are the column"]
    #[doc = " variances R's `ridge()` takes in the model frame, before `subset` and"]
    #[doc = " `na.action` (by default those of the rows fitted)."]
    #[staticmethod]
    #[pyo3(signature = (theta=None, df=None, eps=0.1, scale=true, scale_values=None))]
    fn ridge(
        theta: Option<f64>,
        df: Option<f64>,
        eps: f64,
        scale: bool,
        scale_values: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        Ok(Self {
            term: PenaltyTerm::ridge(theta, df, eps, scale, scale_values)?,
        })
    }

    #[doc = " `pspline(x, df, theta, nterm, eps, method, intercept)` without the"]
    #[doc = " basis: build the columns with `pspline_basis(x, nterm, degree,"]
    #[doc = " boundary_knots)` (dropping the first column unless `intercept`)."]
    #[staticmethod]
    #[pyo3(signature = (df=4.0, theta=None, nterm=None, eps=None, method=None, intercept=false))]
    fn pspline(
        df: f64,
        theta: Option<f64>,
        nterm: Option<f64>,
        eps: Option<f64>,
        method: Option<&str>,
        intercept: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            term: PenaltyTerm::pspline(df, theta, nterm, eps, method, intercept)?,
        })
    }

    #[doc = " `frailty(x, distribution, sparse, theta, df, eps, method, tdf, caic,"]
    #[doc = " init)`: a sparse term is one column of group codes, a dense one the"]
    #[doc = " indicator matrix of the groups.  `n` is R's `length(x)` in the model"]
    #[doc = " frame, before `subset` and `na.action` (by default the rows fitted)."]
    #[staticmethod]
    #[pyo3(signature = (distribution="gamma", sparse=true, theta=None, df=None, eps=None, method=None, tdf=5.0, caic=false, init=None, n=None))]
    #[allow(clippy::too_many_arguments)]
    fn frailty(
        distribution: &str,
        sparse: bool,
        theta: Option<f64>,
        df: Option<f64>,
        eps: Option<f64>,
        method: Option<&str>,
        tdf: f64,
        caic: bool,
        init: Option<Vec<f64>>,
        n: Option<usize>,
    ) -> PyResult<Self> {
        let distribution = FrailtyFamily::parse(distribution, tdf)?;
        Ok(Self {
            term: PenaltyTerm::frailty(
                distribution,
                sparse,
                theta,
                df,
                eps,
                method,
                caic,
                init,
                n,
            )?,
        })
    }

    #[doc = " A user-defined penalty: `fexpr(coef, which=which)` returns the"]
    #[doc = " `coxlist` of `cox_callback` for the term's coefficients."]
    #[staticmethod]
    #[pyo3(signature = (fexpr, diag=true, sparse=false))]
    fn callback(fexpr: Py<PyAny>, diag: bool, sparse: bool) -> Self {
        Self {
            term: PenaltyTerm::Callback(CallbackPenalty {
                fexpr: std::sync::Arc::new(fexpr),
                diag,
                sparse,
            }),
        }
    }

    #[doc = " An R-style penalty and outer-loop controller. `pfun(coef, theta, neff)`"]
    #[doc = " returns positive penalty derivatives and an optional recentering."]
    #[doc = " `cfun(old, info)` returns the next scalar theta, done flag and optional"]
    #[doc = " numeric history; opaque state is passed back only within this fit."]
    #[staticmethod]
    #[pyo3(signature = (pfun, cfun, diag=true, sparse=false, needs_df=false))]
    fn controlled(
        py: Python<'_>,
        pfun: Py<PyAny>,
        cfun: Py<PyAny>,
        diag: bool,
        sparse: bool,
        needs_df: bool,
    ) -> PyResult<Self> {
        if !pfun.bind(py).is_callable() || !cfun.bind(py).is_callable() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "pfun and cfun must be callable",
            ));
        }
        Ok(Self {
            term: PenaltyTerm::Controlled(ControlledPenalty {
                pfun: std::sync::Arc::new(pfun),
                cfun: std::sync::Arc::new(cfun),
                diag,
                sparse,
                needs_df,
            }),
        })
    }

    #[doc = " `\"ridge\"`, `\"pspline\"`, `\"frailty\"` or `\"callback\"`."]
    #[getter]
    fn kind(&self) -> &'static str {
        self.term.r_name()
    }

    #[getter]
    fn sparse(&self) -> bool {
        self.term.is_sparse()
    }

    #[getter]
    fn diag(&self) -> bool {
        self.term.is_diagonal()
    }

    #[doc = " The `nterm` of a `pspline` term (its basis size is `nterm + degree`)."]
    #[getter]
    fn nterm(&self) -> Option<usize> {
        match &self.term {
            PenaltyTerm::Pspline(spline) => Some(spline.nterm),
            _ => None,
        }
    }

    #[doc = " The distribution of a `frailty` term: `\"gamma\"`, `\"gaussian\"` or `\"t\"`."]
    #[getter]
    fn distribution(&self) -> Option<&'static str> {
        match &self.term {
            PenaltyTerm::Frailty(frailty) => Some(frailty.distribution.r_name()),
            _ => None,
        }
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl CoxpenalFit {
    #[doc = " Pickle and copy support (see `internal::pickle`)."]
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<crate::internal::pickle::Reduced<'py>> {
        crate::internal::pickle::reduce(py, self)
    }

    #[doc = " The dense part of the fit as a Cox model: `predict()`, the residual"]
    #[doc = " types and `survfit()` with new data come from here."]
    #[getter(coxph)]
    fn coxph_getter(&self) -> CoxPHFit {
        self.coxph.clone()
    }

    #[getter(pterms)]
    fn pterms_getter(&self) -> Vec<usize> {
        self.pterms
            .iter()
            .map(|&value| usize::from(value))
            .collect()
    }

    #[getter]
    fn coefficients(&self) -> Vec<f64> {
        self.coxph.coefficients.clone()
    }

    #[getter]
    fn var(&self) -> Vec<Vec<f64>> {
        matrix_rows(&self.coxph.var)
    }

    #[getter(var2)]
    fn var2_getter(&self) -> Vec<Vec<f64>> {
        matrix_rows(&self.var2)
    }

    #[getter]
    fn loglik(&self) -> [f64; 2] {
        self.coxph.loglik
    }

    #[getter]
    fn linear_predictors(&self) -> Vec<f64> {
        self.coxph.linear_predictors.clone()
    }

    #[getter]
    fn residuals(&self) -> Vec<f64> {
        self.coxph.residuals.clone()
    }

    #[getter]
    fn means(&self) -> Vec<f64> {
        self.coxph.means.clone()
    }

    #[getter]
    fn method(&self) -> TieMethod {
        self.coxph.method
    }

    #[getter]
    fn n(&self) -> usize {
        self.coxph.n
    }

    #[getter]
    fn nevent(&self) -> usize {
        self.coxph.nevent
    }

    #[getter]
    fn wald_test(&self) -> f64 {
        self.coxph.wald_test
    }

    #[doc = " Rank flag of the last inner fit (1000: it did not converge)."]
    #[getter]
    fn flag(&self) -> i32 {
        self.coxph.flag
    }

    #[doc = " `basehaz(fit, centered)`."]
    #[pyo3(name = "basehaz", signature = (centered = true))]
    fn basehaz_py(&self, centered: bool) -> PyResult<Basehaz> {
        Ok(self.basehaz(centered)?)
    }

    #[doc = " `survfit(fit, newdata, stype, ctype, se.fit, censor, start.time)`."]
    #[pyo3(name = "survfit", signature = (newdata = None, new_strata = None, new_offset = None, stype = 2, ctype = None, se_fit = true, censor = true, start_time = None))]
    #[allow(clippy::too_many_arguments)]
    fn survfit_py(
        &self,
        py: Python<'_>,
        newdata: Option<FloatMatrix>,
        new_strata: Option<IntVec>,
        new_offset: Option<FloatVec>,
        stype: u8,
        ctype: Option<u8>,
        se_fit: bool,
        censor: bool,
        start_time: Option<f64>,
    ) -> PyResult<Vec<CoxSurvfitCurve>> {
        let newdata = newdata_from_python(newdata, new_strata, new_offset, None, None)?;
        let options = SurvfitOptions {
            stype,
            ctype,
            se_fit,
            censor,
            start_time,
        };
        Ok(py.detach(|| self.survfit(newdata.as_ref(), options))?)
    }

    #[pyo3(name = "expected_survival", signature = (newdata, group, weights, new_strata=None, new_offset=None, y=None, times=None, method="ederer"))]
    #[allow(clippy::too_many_arguments)]
    fn expected_survival_py(
        &self,
        py: Python<'_>,
        newdata: FloatMatrix,
        group: IntVec,
        weights: FloatVec,
        new_strata: Option<IntVec>,
        new_offset: Option<FloatVec>,
        y: Option<FloatVec>,
        times: Option<FloatVec>,
        method: &str,
    ) -> PyResult<crate::population::SurvExpResult> {
        let new = newdata_from_python(Some(newdata), new_strata, new_offset, None, None)?
            .expect("newdata supplied");
        let group = group
            .iter()
            .map(|&v| {
                usize::try_from(v)
                    .map_err(|_| SurvivalError::invalid_input("group codes must be nonnegative"))
            })
            .collect::<SurvivalResult<Vec<_>>>()?;
        Ok(py.detach(|| {
            self.expected_survival(
                &new,
                &group,
                &weights,
                y.as_deref(),
                times.as_deref(),
                method,
            )
        })?)
    }

    #[doc = " `survfit(fit, newdata, id)` for time-dependent new data."]
    #[pyo3(name = "survfit_individual", signature = (newdata, new_entry, new_time, id, new_strata = None, new_offset = None, stype = 2, ctype = None, se_fit = true, censor = true, start_time = None))]
    #[allow(clippy::too_many_arguments)]
    fn survfit_individual_py(
        &self,
        py: Python<'_>,
        newdata: FloatMatrix,
        new_entry: FloatVec,
        new_time: FloatVec,
        id: IntVec,
        new_strata: Option<IntVec>,
        new_offset: Option<FloatVec>,
        stype: u8,
        ctype: Option<u8>,
        se_fit: bool,
        censor: bool,
        start_time: Option<f64>,
    ) -> PyResult<Vec<CoxSurvfitCurve>> {
        let newdata = newdata_from_python(
            Some(newdata),
            new_strata,
            new_offset,
            Some(new_time),
            Some(new_entry),
        )?
        .expect("newdata was supplied");
        let options = SurvfitOptions {
            stype,
            ctype,
            se_fit,
            censor,
            start_time,
        };
        Ok(py.detach(|| self.survfit_individual(&newdata, &id, options))?)
    }
}

#[doc = " `coxph()` with penalised terms on explicit data: `penalties[i]` applies"]
#[doc = " to the columns `pcols[i]` of `x`; `assign` lists the columns of every"]
#[doc = " model term (each `pcols` entry must be one of them) and defaults to the"]
#[doc = " penalised groups plus one term per remaining column, in column order."]
#[doc = " A sparse frailty term is a single column of group codes.  `cluster`"]
#[doc = " only enters the concordance (a penalised fit has no robust variance)."]
#[pyfunction]
#[pyo3(signature = (time, status, x, penalties, pcols, assign=None, entry=None, strata=None, weights=None, offset=None, method="efron", init=None, iter_max=None, outer_max=None, eps=None, toler_chol=None, nocenter=None, cluster=None))]
#[allow(clippy::too_many_arguments)]
pub fn coxpenal_fit(
    py: Python<'_>,
    time: FloatVec,
    status: IntVec,
    x: FloatMatrix,
    penalties: Vec<CoxPenalty>,
    pcols: Vec<Vec<usize>>,
    assign: Option<Vec<Vec<usize>>>,
    entry: Option<FloatVec>,
    strata: Option<IntVec>,
    weights: Option<FloatVec>,
    offset: Option<FloatVec>,
    method: &str,
    init: Option<Vec<f64>>,
    iter_max: Option<usize>,
    outer_max: Option<usize>,
    eps: Option<f64>,
    toler_chol: Option<f64>,
    nocenter: Option<Vec<f64>>,
    cluster: Option<IntVec>,
) -> PyResult<CoxpenalFit> {
    if x.nrow() != time.len() {
        return Err(SurvivalError::invalid_input(format!(
            "x has {} rows but time has {}",
            x.nrow(),
            time.len()
        ))
        .into());
    }
    let x = x.into_inner();
    let terms = model_terms(
        x.ncols(),
        penalties.into_iter().map(|penalty| penalty.term).collect(),
        pcols,
        assign,
    )?;
    let data = CoxpenalData {
        cox: CoxphData {
            time: time.into_inner(),
            entry: entry.map(FloatVec::into_inner),
            status: status.into_inner(),
            x,
            weights: weights.map(FloatVec::into_inner),
            strata: strata.map(IntVec::into_inner),
            offset: offset.map(FloatVec::into_inner),
        },
        terms,
    };
    let defaults = CoxpenalOptions::default();
    let options = CoxpenalOptions {
        method: TieMethod::parse(Some(method))?,
        init,
        iter_max: iter_max.unwrap_or(defaults.iter_max),
        outer_max: outer_max.unwrap_or(defaults.outer_max),
        eps: eps.unwrap_or(defaults.eps),
        toler_chol: toler_chol.unwrap_or(defaults.toler_chol),
        nocenter: nocenter.or(defaults.nocenter),
        cluster: cluster.map(IntVec::into_inner),
    };
    Ok(py.detach(move || CoxpenalFit::fit(data, options))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regression::coxph::CoxphOptions;
    use crate::regression::penalized::terms::control_of;

    fn kidney_like() -> (Vec<f64>, Vec<i32>, Array2<f64>) {
        let time = vec![
            8.0, 16.0, 23.0, 13.0, 22.0, 28.0, 30.0, 12.0, 24.0, 15.0, 7.0, 9.0,
        ];
        let status = vec![1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0];
        let rows: Vec<f64> = (0..12)
            .flat_map(|i| [(i % 5) as f64 * 0.7 - 1.0, (i / 3 + 1) as f64])
            .collect();
        (time, status, Array2::from_shape_vec((12, 2), rows).unwrap())
    }

    fn fit_terms(terms: Vec<ModelTerm>, options: CoxpenalOptions) -> CoxpenalFit {
        let (time, status, x) = kidney_like();
        let data = CoxpenalData::try_new(
            CoxphData::try_new(time, None, status, x, None, None, None).unwrap(),
            terms,
        )
        .unwrap();
        CoxpenalFit::fit(data, options).unwrap()
    }

    #[test]
    fn ridge_with_a_tiny_theta_matches_the_unpenalised_fit() {
        let (time, status, x) = kidney_like();
        let plain = CoxPHFit::fit(
            CoxphData::try_new(
                time.clone(),
                None,
                status.clone(),
                x.slice(ndarray::s![.., ..1]).to_owned(),
                None,
                None,
                None,
            )
            .unwrap(),
            CoxphOptions::default(),
        )
        .unwrap();
        let data = CoxpenalData::try_new(
            CoxphData::try_new(
                time,
                None,
                status,
                x.slice(ndarray::s![.., ..1]).to_owned(),
                None,
                None,
                None,
            )
            .unwrap(),
            vec![ModelTerm {
                columns: vec![0],
                penalty: Some(PenaltyTerm::ridge(Some(1e-10), None, 0.1, false, None).unwrap()),
            }],
        )
        .unwrap();
        let fit = CoxpenalFit::fit(data, CoxpenalOptions::default()).unwrap();
        assert!((fit.coxph.coefficients[0] - plain.coefficients[0]).abs() < 1e-6);
        assert!((fit.coxph.loglik[1] - plain.loglik[1]).abs() < 1e-8);
        assert!((fit.coxph.loglik[0] - plain.loglik[0]).abs() < 1e-12);
        assert_eq!(fit.iter[0], 1);
        assert_eq!(fit.pterms, vec![1]);
        assert!((fit.df[0] - 1.0).abs() < 1e-6);
        assert!(fit.frail.is_none());
        let total: f64 = fit.coxph.residuals.iter().sum();
        assert!(total.abs() < 1e-10);
        for (a, b) in fit.coxph.residuals.iter().zip(&plain.residuals) {
            assert!((a - b).abs() < 1e-6);
        }
        assert_eq!(fit.history.len(), 1);
        assert!(fit.history[0].done);
        let curves = fit.survfit(None, SurvfitOptions::default()).unwrap();
        assert_eq!(curves.len(), 1);
    }

    #[test]
    fn sparse_gamma_frailty_fits_and_reports_the_frailty_pieces() {
        let fit = fit_terms(
            vec![
                ModelTerm {
                    columns: vec![0],
                    penalty: None,
                },
                ModelTerm {
                    columns: vec![1],
                    penalty: Some(
                        PenaltyTerm::frailty(
                            FrailtyFamily::Gamma,
                            true,
                            Some(0.5),
                            None,
                            None,
                            None,
                            false,
                            None,
                            None,
                        )
                        .unwrap(),
                    ),
                },
            ],
            CoxpenalOptions::default(),
        );
        assert_eq!(fit.pterms, vec![0, 2]);
        assert_eq!(fit.coxph.nvar(), 1);
        let frail = fit.frail.as_ref().unwrap();
        assert_eq!(frail.len(), 4);
        let mean_exp: f64 = frail.iter().map(|f| f.exp()).sum::<f64>() / 4.0;
        assert!((mean_exp - 1.0).abs() < 1e-8);
        assert_eq!(fit.fvar.as_ref().unwrap().len(), 4);
        assert_eq!(fit.df.len(), 2);
        assert!(fit.df[1] > 0.0 && fit.df[1] < 4.0);
        assert_eq!(fit.assign2, vec![vec![0], vec![1]]);
        assert!(fit.history[0].c_loglik.is_some());
        assert!(fit.history[0].done);
        let lp = &fit.coxph.linear_predictors;
        let index = fit.frail_index.as_ref().unwrap();
        for i in 0..12 {
            let without = lp[i] - frail[index[i]];
            assert!((without - fit.curve_fit.as_ref().unwrap().linear_predictors[i]).abs() < 1e-12);
        }
        let total: f64 = fit.coxph.residuals.iter().sum();
        assert!(total.abs() < 1e-10);
        assert!(fit.coxlist1.is_some() && fit.coxlist2.is_none());
        assert!(fit.survfit(None, SurvfitOptions::default()).is_ok());
    }

    #[test]
    fn negligible_penalty_matches_coxph_with_strata_weights_and_entry() {
        let (time, status, x) = kidney_like();
        let x = x.slice(ndarray::s![.., ..1]).to_owned();
        let entry: Vec<f64> = time.iter().map(|t| t * 0.25).collect();
        let strata = vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
        let weights = vec![1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0];
        for (entry, strata, weights) in [
            (None, Some(strata.clone()), None),
            (Some(entry.clone()), None, Some(weights.clone())),
            (Some(entry), Some(strata), Some(weights)),
        ] {
            let plain = CoxPHFit::fit(
                CoxphData::try_new(
                    time.clone(),
                    entry.clone(),
                    status.clone(),
                    x.clone(),
                    weights.clone(),
                    strata.clone(),
                    None,
                )
                .unwrap(),
                CoxphOptions::default(),
            )
            .unwrap();
            let data = CoxpenalData::try_new(
                CoxphData::try_new(
                    time.clone(),
                    entry,
                    status.clone(),
                    x.clone(),
                    weights,
                    strata,
                    None,
                )
                .unwrap(),
                vec![ModelTerm {
                    columns: vec![0],
                    penalty: Some(PenaltyTerm::ridge(Some(1e-12), None, 0.1, false, None).unwrap()),
                }],
            )
            .unwrap();
            let fit = CoxpenalFit::fit(data, CoxpenalOptions::default()).unwrap();
            assert!((fit.coxph.coefficients[0] - plain.coefficients[0]).abs() < 1e-6);
            assert!((fit.coxph.loglik[1] - plain.loglik[1]).abs() < 1e-8);
            for (a, b) in fit.coxph.residuals.iter().zip(&plain.residuals) {
                assert!((a - b).abs() < 1e-6, "{a} != {b}");
            }
        }
    }

    #[test]
    fn a_frailty_alone_is_a_null_model_with_random_effects() {
        let (time, status, x) = kidney_like();
        let data = CoxpenalData::try_new(
            CoxphData::try_new(
                time,
                None,
                status,
                x.slice(ndarray::s![.., 1..]).to_owned(),
                None,
                None,
                None,
            )
            .unwrap(),
            vec![ModelTerm {
                columns: vec![0],
                penalty: Some(
                    PenaltyTerm::frailty(
                        FrailtyFamily::Gaussian,
                        true,
                        Some(0.4),
                        None,
                        None,
                        None,
                        false,
                        None,
                        None,
                    )
                    .unwrap(),
                ),
            }],
        )
        .unwrap();
        let fit = CoxpenalFit::fit(data, CoxpenalOptions::default()).unwrap();
        assert!(fit.coxph.coefficients.is_empty());
        assert_eq!(fit.coxph.var.shape(), &[0, 0]);
        assert_eq!(fit.pterms, vec![2]);
        assert_eq!(fit.df.len(), 1);
        let frail = fit.frail.as_ref().unwrap();
        assert_eq!(frail.len(), 4);
        assert!(frail.iter().sum::<f64>().abs() < 1e-8);
        assert_eq!(fit.coxph.wald_test, 0.0);
        assert!(fit.history[0].done);
        assert!(fit.history[0].c_loglik.is_none());
    }

    #[test]
    fn the_frailty_df_search_starts_from_the_model_frame_length() {
        let frailty = |n| {
            PenaltyTerm::frailty(
                FrailtyFamily::Gamma,
                true,
                None,
                Some(4.0),
                None,
                None,
                false,
                None,
                n,
            )
            .unwrap()
        };
        let guess = |term: &PenaltyTerm| control_of(term, 5, 200, 1e-4).unwrap().initial().theta;
        assert_eq!(guess(&frailty(Some(228))), 3.0 * 4.0 / 228.0);
        assert_eq!(guess(&frailty(None)), 3.0 * 4.0 / 200.0);
    }

    #[test]
    fn invalid_terms_are_rejected() {
        let (time, status, x) = kidney_like();
        let ridge = PenaltyTerm::ridge(Some(1.0), None, 0.1, true, None).unwrap();
        let frailty = |sparse: bool| {
            PenaltyTerm::frailty(
                FrailtyFamily::Gamma,
                sparse,
                Some(1.0),
                None,
                None,
                None,
                false,
                None,
                None,
            )
            .unwrap()
        };
        let make = |terms: Vec<ModelTerm>| {
            CoxpenalData::try_new(
                CoxphData::try_new(
                    time.clone(),
                    None,
                    status.clone(),
                    x.clone(),
                    None,
                    None,
                    None,
                )
                .unwrap(),
                terms,
            )
        };
        assert!(
            make(vec![ModelTerm {
                columns: vec![0, 1],
                penalty: None
            }])
            .is_err()
        );
        assert!(
            make(vec![
                ModelTerm {
                    columns: vec![0, 1],
                    penalty: Some(ridge.clone())
                },
                ModelTerm {
                    columns: vec![1],
                    penalty: None
                }
            ])
            .is_err()
        );
        assert!(
            make(vec![
                ModelTerm {
                    columns: vec![0],
                    penalty: Some(frailty(true))
                },
                ModelTerm {
                    columns: vec![1],
                    penalty: Some(frailty(true))
                }
            ])
            .is_err()
        );
        assert!(
            make(vec![ModelTerm {
                columns: vec![0, 1],
                penalty: Some(frailty(true))
            }])
            .is_err()
        );
        let data = make(vec![ModelTerm {
            columns: vec![0, 1],
            penalty: Some(ridge),
        }])
        .unwrap();
        let exact = CoxpenalOptions {
            method: TieMethod::Exact,
            ..CoxpenalOptions::default()
        };
        assert!(CoxpenalFit::fit(data.clone(), exact).is_err());
        let bad_init = CoxpenalOptions {
            init: Some(vec![0.0]),
            ..CoxpenalOptions::default()
        };
        assert!(CoxpenalFit::fit(data, bad_init).is_err());
    }
}
