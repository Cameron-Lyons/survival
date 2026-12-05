use std::collections::HashSet;

use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::dist::qnorm;
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatMatrix, FloatRows, FloatVec};
use crate::internal::qr::LinpackQr;
use crate::internal::simd::dot_product;
use crate::internal::validation::{validate_finite, validate_length};
use ndarray::{Array2, ArrayView2};
use pyo3::prelude::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Rows times (output width + coefficients) per draw above which simulated draws
/// run in parallel.
const PARALLEL_DRAW_WORK: usize = 1 << 12;
/// Memory for one parallel chunk of simulated populations.
const DRAW_CHUNK_BYTES: usize = 64 << 20;

mod rng;
mod sgtt;
#[cfg(feature = "python")]
pub(crate) use sgtt::yates_sgtt_py;
pub use sgtt::{YatesSgttInput, YatesSgttResult, yates_sgtt};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YatesTest {
    Global,
    Pairwise,
    Mean,
}

impl YatesTest {
    pub fn parse(name: &str) -> SurvivalResult<Self> {
        match name {
            "global" => Ok(Self::Global),
            "pairwise" => Ok(Self::Pairwise),
            "mean" => Ok(Self::Mean),
            "trend" => Err(SurvivalError::invalid_input(
                "test = \"trend\" is not supported",
            )),
            other => Err(SurvivalError::invalid_input(format!(
                "unknown yates test {other:?}"
            ))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct YatesInput<'a> {
    pub cmat: &'a [Vec<f64>],
    pub beta: &'a [f64],
    pub vmat: &'a [Vec<f64>],
    pub offset: f64,
    pub sigma2: Option<f64>,
    pub estimable: Option<&'a [bool]>,
    pub test: YatesTest,
}

#[doc = " One tested contrast: R's `test` matrix row."]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[pyclass(module = "survival._survival", from_py_object, get_all)]
pub struct YatesContrast {
    pub name: String,
    #[doc = " `NaN` for a contrast that uses a non-estimable level (R's `NA`)."]
    pub chisq: f64,
    #[doc = " `None` for a contrast that uses a non-estimable level (R's `NA`)."]
    pub df: Option<usize>,
    #[doc = " Sum of squares (`chisq * sigma2`), linear models only."]
    pub ss: Option<f64>,
}

crate::internal::pickle::picklable!(YatesContrast);

#[doc = " One level's population marginal mean and standard error (R's"]
#[doc = " `estimate` data frame); `pmm` is `NaN` for a non-estimable level."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object, get_all)]
pub struct YatesEstimate {
    pub pmm: f64,
    pub std: f64,
}

#[doc = " The survival curves of `predict = \"survival\"` (R's `summary` component):"]
#[doc = " the simulated mean survival of each level at every time of the baseline"]
#[doc = " curve, one row per time and one column per level."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object, get_all)]
pub struct YatesCurves {
    pub surv: Vec<Vec<f64>>,
    #[doc = " `-log(surv)`."]
    pub cumhaz: Vec<Vec<f64>>,
    #[doc = " Standard deviation of the simulated survival over `surv`."]
    pub std_err: Vec<Vec<f64>>,
    pub lower: Vec<Vec<f64>>,
    pub upper: Vec<Vec<f64>>,
}

#[doc = " R's `yates` object."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object, get_all)]
pub struct YatesResult {
    pub estimate: Vec<YatesEstimate>,
    pub test: Vec<YatesContrast>,
    #[doc = " Variance matrix of the marginal means (R `mvar`): over the estimable"]
    #[doc = " levels on the linear predictor scale, over every level for a"]
    #[doc = " simulated prediction; empty when no level is estimable."]
    pub mvar: Vec<Vec<f64>>,
    #[doc = " R's `Cmat`; empty for a simulated prediction or when no level is"]
    #[doc = " estimable."]
    pub cmat: Vec<Vec<f64>>,
    #[doc = " The curves of `predict = \"survival\"`."]
    pub summary: Option<YatesCurves>,
    #[doc = " Simulation means for a custom predictor with multiple columns."]
    pub prediction_mean: Option<Vec<Vec<f64>>>,
    #[doc = " Sample variances matching `prediction_mean` (R's `mvar2`)."]
    pub prediction_variance: Option<Vec<Vec<f64>>>,
}

pub fn population_means(
    xmatlist: &[Vec<Vec<f64>>],
    weights: Option<&[f64]>,
) -> SurvivalResult<Vec<Vec<f64>>> {
    let mut cmat = Vec::with_capacity(xmatlist.len());
    for (level, rows) in xmatlist.iter().enumerate() {
        if rows.is_empty() {
            return Err(SurvivalError::invalid_input(format!(
                "population matrix {level} has no rows"
            )));
        }
        let width = rows[0].len();
        if let Some(weights) = weights {
            validate_length(rows.len(), weights.len(), "weights")?;
        }
        let mut sums = vec![0.0; width];
        let mut total = 0.0;
        for (i, row) in rows.iter().enumerate() {
            validate_length(width, row.len(), "population matrix row")?;
            validate_finite(row, "population matrix")?;
            let weight = weights.map_or(1.0, |w| w[i]);
            total += weight;
            for (sum, value) in sums.iter_mut().zip(row) {
                *sum += weight * value;
            }
        }
        cmat.push(sums.into_iter().map(|s| s / total).collect());
    }
    Ok(cmat)
}

pub fn yates_estimable(
    xmatlist: &[Vec<Vec<f64>>],
    x: &[Vec<f64>],
    intercept: bool,
) -> SurvivalResult<Vec<bool>> {
    let Some(first) = x.first() else {
        return Err(SurvivalError::invalid_input("x must have rows"));
    };
    let width = first.len() + usize::from(intercept);
    let mut seen = HashSet::with_capacity(x.len());
    let mut columns = Vec::new();
    for row in x {
        validate_length(first.len(), row.len(), "x columns")?;
        validate_finite(row, "x")?;
        let key: Vec<u64> = row.iter().map(|value| (value + 0.0).to_bits()).collect();
        if seen.insert(key) {
            let mut column = Vec::with_capacity(width);
            if intercept {
                column.push(1.0);
            }
            column.extend_from_slice(row);
            columns.push(column);
        }
    }
    let qr = LinpackQr::new(columns, width);
    let eps = f64::EPSILON.sqrt();
    xmatlist
        .iter()
        .map(|rows| {
            for row in rows {
                validate_length(width, row.len(), "population matrix columns")?;
                validate_finite(row, "population matrix")?;
                if qr.residual(row).iter().any(|value| value.abs() >= eps) {
                    return Ok(false);
                }
            }
            Ok(true)
        })
        .collect()
}

fn symmetric_eigen(matrix: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = matrix.len();
    let mut a: Vec<Vec<f64>> = matrix.to_vec();
    let mut v: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(i == j)).collect())
        .collect();
    for _sweep in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum();
        if off < 1e-30 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = if theta == 0.0 {
                    1.0
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in a.iter_mut() {
                    let akp = row[p];
                    let akq = row[q];
                    row[p] = c * akp - s * akq;
                    row[q] = s * akp + c * akq;
                }
                let (row_p, row_q) = {
                    let (head, tail) = a.split_at_mut(q);
                    (&mut head[p], &mut tail[0])
                };
                for (apk, aqk) in row_p.iter_mut().zip(row_q.iter_mut()) {
                    let (old_p, old_q) = (*apk, *aqk);
                    *apk = c * old_p - s * old_q;
                    *aqk = s * old_p + c * old_q;
                }
                for row in v.iter_mut() {
                    let vkp = row[p];
                    let vkq = row[q];
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| a[i][i]).collect(), v)
}

fn quadratic_form(var: &[Vec<f64>], b: &[f64]) -> (f64, usize) {
    let (values, vectors) = symmetric_eigen(var);
    let largest = values.iter().copied().fold(f64::MIN, f64::max);
    let eps = f64::EPSILON.sqrt();
    let threshold = (largest * eps).max(0.0);
    let n = b.len();
    let mut statistic = 0.0;
    let mut rank = 0;
    for (k, &value) in values.iter().enumerate() {
        if value <= threshold {
            continue;
        }
        rank += 1;
        let projection: f64 = (0..n).map(|i| vectors[i][k] * b[i]).sum();
        statistic += projection * projection / value;
    }
    (statistic, rank)
}

fn matrix_product(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let inner = b.len();
    let width = b.first().map_or(0, Vec::len);
    a.iter()
        .map(|row| {
            (0..width)
                .map(|j| (0..inner).map(|k| row[k] * b[k][j]).sum())
                .collect()
        })
        .collect()
}

fn transpose(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let width = a.first().map_or(0, Vec::len);
    (0..width)
        .map(|j| a.iter().map(|row| row[j]).collect())
        .collect()
}

fn estimates(cmat: &[Vec<f64>], beta: &[f64], vmat: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let estimate = cmat.iter().map(|row| dot_product(row, beta)).collect();
    let var = matrix_product(&matrix_product(cmat, vmat), &transpose(cmat));
    (estimate, var)
}

fn contrast_test(
    name: &str,
    contrast: &[Vec<f64>],
    cmat: &[Vec<f64>],
    beta: &[f64],
    vmat: &[Vec<f64>],
    sigma2: Option<f64>,
) -> YatesContrast {
    let rows = matrix_product(contrast, cmat);
    let (estimate, var) = estimates(&rows, beta, vmat);
    let (chisq, df) = quadratic_form(&var, &estimate);
    YatesContrast {
        name: name.to_string(),
        chisq,
        df: Some(df),
        ss: sigma2.map(|s| chisq * s),
    }
}

fn contrasts(test: YatesTest, nlev: usize) -> SurvivalResult<Vec<(String, Vec<Vec<f64>>)>> {
    match test {
        YatesTest::Global => {
            let rows = (0..nlev.saturating_sub(1))
                .map(|i| {
                    let mut row = vec![0.0; nlev];
                    row[i] = 1.0;
                    row[nlev - 1] = -1.0;
                    row
                })
                .collect();
            Ok(vec![("global".to_string(), rows)])
        }
        YatesTest::Pairwise => {
            if nlev < 2 {
                return Err(SurvivalError::invalid_input(
                    "pairwise tests need at least 2 groups",
                ));
            }
            let mut out = Vec::with_capacity(nlev * (nlev - 1) / 2);
            for i in 0..nlev - 1 {
                for j in i + 1..nlev {
                    let mut row = vec![0.0; nlev];
                    row[i] = 1.0;
                    row[j] = -1.0;
                    out.push((format!("{} vs {}", i + 1, j + 1), vec![row]));
                }
            }
            Ok(out)
        }
        YatesTest::Mean => Ok((0..nlev)
            .map(|k| {
                let mut row = vec![-1.0 / nlev as f64; nlev];
                row[k] = (nlev as f64 - 1.0) / nlev as f64;
                (format!("{} vs mean", k + 1), vec![row])
            })
            .collect()),
    }
}

fn validate_coefficients(beta: &[f64], vmat: &[Vec<f64>]) -> SurvivalResult<()> {
    let p = beta.len();
    validate_finite(beta, "beta")?;
    validate_length(p, vmat.len(), "vmat rows")?;
    for row in vmat {
        validate_length(p, row.len(), "vmat columns")?;
        validate_finite(row, "vmat")?;
    }
    Ok(())
}

fn validate(input: &YatesInput<'_>) -> SurvivalResult<()> {
    if input.cmat.is_empty() {
        return Err(SurvivalError::invalid_input("cmat must have rows"));
    }
    validate_coefficients(input.beta, input.vmat)?;
    for row in input.cmat {
        validate_length(input.beta.len(), row.len(), "cmat columns")?;
        validate_finite(row, "cmat")?;
    }
    if let Some(estimable) = input.estimable {
        validate_length(input.cmat.len(), estimable.len(), "estimable")?;
    }
    if !input.offset.is_finite() {
        return Err(SurvivalError::invalid_input("offset must be finite"));
    }
    Ok(())
}

pub fn yates(input: &YatesInput<'_>) -> SurvivalResult<YatesResult> {
    validate(input)?;
    let nlev = input.cmat.len();
    let estimable: Vec<bool> = input
        .estimable
        .map_or_else(|| vec![true; nlev], <[bool]>::to_vec);
    let kept: Vec<usize> = (0..nlev).filter(|&i| estimable[i]).collect();
    let mut estimate = vec![
        YatesEstimate {
            pmm: f64::NAN,
            std: f64::NAN,
        };
        nlev
    ];
    let mut mvar = Vec::new();
    if !kept.is_empty() {
        let rows: Vec<Vec<f64>> = kept.iter().map(|&i| input.cmat[i].clone()).collect();
        let (values, var) = estimates(&rows, input.beta, input.vmat);
        for (k, &i) in kept.iter().enumerate() {
            estimate[i] = YatesEstimate {
                pmm: values[k] + input.offset,
                std: var[k][k].sqrt(),
            };
        }
        mvar = var;
    }
    let test = contrasts(input.test, nlev)?
        .into_iter()
        .map(|(name, contrast)| {
            let uses_missing =
                (0..nlev).any(|j| !estimable[j] && contrast.iter().any(|row| row[j] != 0.0));
            if uses_missing {
                return YatesContrast {
                    name,
                    chisq: f64::NAN,
                    df: None,
                    ss: input.sigma2.map(|_| f64::NAN),
                };
            }
            contrast_test(
                &name,
                &contrast,
                input.cmat,
                input.beta,
                input.vmat,
                input.sigma2,
            )
        })
        .collect();
    Ok(YatesResult {
        estimate,
        test,
        mvar,
        cmat: if kept.is_empty() {
            Vec::new()
        } else {
            input.cmat.to_vec()
        },
        summary: None,
        prediction_mean: None,
        prediction_variance: None,
    })
}

#[derive(Clone, Copy)]
pub enum YatesPredictor<'a> {
    Risk,
    Response(&'a (dyn Fn(&[f64]) -> SurvivalResult<Vec<f64>> + Sync)),
    Custom(&'a (dyn Fn(&[f64]) -> SurvivalResult<Array2<f64>> + Sync)),
    Survival {
        time: &'a [f64],
        cumhaz: &'a [f64],
        rmean: f64,
        conf_int: f64,
    },
}

impl std::fmt::Debug for YatesPredictor<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Risk => f.write_str("Risk"),
            Self::Response(_) => f.write_str("Response(<inverse link>)"),
            Self::Custom(_) => f.write_str("Custom(<prediction method>)"),
            Self::Survival {
                time,
                cumhaz,
                rmean,
                conf_int,
            } => f
                .debug_struct("Survival")
                .field("time", time)
                .field("cumhaz", cumhaz)
                .field("rmean", rmean)
                .field("conf_int", conf_int)
                .finish(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct YatesSimulation<'a> {
    pub xmatlist: &'a [Vec<Vec<f64>>],
    pub beta: &'a [f64],
    pub vmat: &'a [Vec<f64>],
    pub means: &'a [f64],
    pub estimable: Option<&'a [bool]>,
    pub predictor: YatesPredictor<'a>,
    pub nsim: usize,
    pub seed: u32,
    pub test: YatesTest,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum Prediction {
    Risk,
    Survival { cumhaz: Vec<f64>, widths: Vec<f64> },
}

impl Prediction {
    fn new(predictor: YatesPredictor<'_>) -> SurvivalResult<Self> {
        if matches!(
            predictor,
            YatesPredictor::Response(_) | YatesPredictor::Custom(_)
        ) {
            return Err(SurvivalError::invalid_input(
                "external inverse links are evaluated through yates_simulate",
            ));
        }
        let YatesPredictor::Survival {
            time,
            cumhaz,
            rmean,
            conf_int,
        } = predictor
        else {
            return Ok(Self::Risk);
        };
        validate_length(time.len(), cumhaz.len(), "cumhaz")?;
        validate_finite(time, "time")?;
        validate_finite(cumhaz, "cumhaz")?;
        if rmean.is_nan() {
            return Err(SurvivalError::invalid_input("rmean must not be NaN"));
        }
        if !(conf_int > 0.0 && conf_int < 1.0) {
            return Err(SurvivalError::invalid_input(
                "conf_int must be between 0 and 1",
            ));
        }
        let mut widths = Vec::with_capacity(time.len() + 1);
        let mut previous = 0.0;
        for &t in time {
            let t = t.min(rmean);
            widths.push(t - previous);
            previous = t;
        }
        widths.push(0.0);
        Ok(Self::Survival {
            cumhaz: std::iter::once(0.0).chain(cumhaz.iter().copied()).collect(),
            widths,
        })
    }

    fn width(&self) -> usize {
        match self {
            Self::Risk => 1,
            Self::Survival { cumhaz, .. } => cumhaz.len() + 1,
        }
    }

    fn accumulate(&self, eta: f64, out: &mut [f64]) {
        let risk = eta.exp();
        match self {
            Self::Risk => out[0] += risk,
            Self::Survival { cumhaz, widths } => {
                let mut mean = 0.0;
                for ((value, hazard), width) in out[1..].iter_mut().zip(cumhaz).zip(widths) {
                    let surv = (-risk * hazard).exp();
                    *value += surv;
                    mean += width * surv;
                }
                out[0] += mean;
            }
        }
    }

    fn population(&self, xmatlist: &[Vec<Vec<f64>>], means: &[f64], coef: &[f64]) -> Vec<Vec<f64>> {
        let center = dot_product(means, coef);
        xmatlist
            .iter()
            .map(|rows| {
                let mut out = vec![0.0; self.width()];
                for row in rows {
                    self.accumulate(dot_product(row, coef) - center, &mut out);
                }
                let n = rows.len() as f64;
                for value in &mut out {
                    *value /= n;
                }
                out
            })
            .collect()
    }
}

#[doc = " Prepared nonlinear Cox Yates prediction. Baseline work is done once; evaluating"]
#[doc = " N predictors allocates only the N-by-output-width result matrix."]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[pyclass(frozen, module = "survival._survival", skip_from_py_object)]
pub struct YatesPrediction {
    prediction: Prediction,
}

impl YatesPrediction {
    pub fn new(predictor: YatesPredictor<'_>) -> SurvivalResult<Self> {
        Ok(Self {
            prediction: Prediction::new(predictor)?,
        })
    }

    pub fn evaluate(&self, eta: &[f64]) -> Array2<f64> {
        let mut output = Array2::zeros((eta.len(), self.prediction.width()));
        for (&value, mut row) in eta.iter().zip(output.rows_mut()) {
            self.prediction
                .accumulate(value, row.as_slice_mut().expect("standard layout"));
        }
        output
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl YatesPrediction {
    #[new]
    #[pyo3(signature = (time=None, cumhaz=None, rmean=f64::INFINITY))]
    fn new_py(time: Option<FloatVec>, cumhaz: Option<FloatVec>, rmean: f64) -> PyResult<Self> {
        let predictor = match (&time, &cumhaz) {
            (None, None) => YatesPredictor::Risk,
            (Some(time), Some(cumhaz)) => YatesPredictor::Survival {
                time,
                cumhaz,
                rmean,
                conf_int: 0.95,
            },
            _ => {
                return Err(SurvivalError::invalid_input(
                    "time and cumhaz must be supplied together",
                )
                .into());
            }
        };
        Ok(Self::new(predictor)?)
    }

    #[pyo3(name = "predict")]
    fn predict_py(&self, py: Python<'_>, eta: FloatVec) -> FloatMatrix {
        FloatMatrix::new(py.detach(|| self.evaluate(&eta)))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<crate::internal::pickle::Reduced<'py>> {
        crate::internal::pickle::reduce(py, self)
    }
}

fn validate_simulation(input: &YatesSimulation<'_>) -> SurvivalResult<()> {
    if input.nsim < 2 {
        return Err(SurvivalError::invalid_input("nsim must be at least two"));
    }
    if input.xmatlist.is_empty() {
        return Err(SurvivalError::invalid_input(
            "xmatlist must have a matrix per level",
        ));
    }
    let p = input.beta.len();
    validate_coefficients(input.beta, input.vmat)?;
    validate_length(p, input.means.len(), "means")?;
    validate_finite(input.means, "means")?;
    for (level, rows) in input.xmatlist.iter().enumerate() {
        if rows.is_empty() {
            return Err(SurvivalError::invalid_input(format!(
                "population matrix {level} has no rows"
            )));
        }
        for row in rows {
            validate_length(p, row.len(), "population matrix columns")?;
            validate_finite(row, "population matrix")?;
        }
    }
    if let Some(estimable) = input.estimable {
        validate_length(input.xmatlist.len(), estimable.len(), "estimable")?;
    }
    Ok(())
}

fn covariance_root(vmat: &[Vec<f64>]) -> SurvivalResult<Vec<Vec<f64>>> {
    let (values, vectors) = symmetric_eigen(vmat);
    let largest = values.iter().copied().fold(0.0_f64, f64::max);
    if values
        .iter()
        .any(|&value| value < -f64::EPSILON.sqrt() * largest)
    {
        return Err(SurvivalError::invalid_input(
            "coefficient covariance must be positive semidefinite",
        ));
    }
    let p = vmat.len();
    Ok((0..p)
        .map(|i| {
            (0..p)
                .map(|j| {
                    (0..p)
                        .map(|k| vectors[i][k] * vectors[j][k] * values[k].max(0.0).sqrt())
                        .sum()
                })
                .collect()
        })
        .collect())
}

pub fn yates_simulate(input: &YatesSimulation<'_>) -> SurvivalResult<YatesResult> {
    yates_simulate_with_draws(input, |nsim, p| {
        let mut rng = rng::RNormal::new(input.seed);
        let mut z = vec![vec![0.0; p]; nsim];
        for j in 0..p {
            for row in &mut z {
                row[j] = rng.normal();
            }
        }
        Ok(z)
    })
}

pub fn yates_simulate_with_draws(
    input: &YatesSimulation<'_>,
    normal_draws: impl FnOnce(usize, usize) -> SurvivalResult<Vec<Vec<f64>>>,
) -> SurvivalResult<YatesResult> {
    validate_simulation(input)?;
    let prediction = match input.predictor {
        YatesPredictor::Response(_) | YatesPredictor::Custom(_) => None,
        other => Some(Prediction::new(other)?),
    };
    let root = covariance_root(input.vmat)?;
    let nlev = input.xmatlist.len();
    let p = input.beta.len();
    let mut eta = Vec::new();
    let mut population = |coef: &[f64]| -> SurvivalResult<Vec<Vec<f64>>> {
        if matches!(
            input.predictor,
            YatesPredictor::Response(_) | YatesPredictor::Custom(_)
        ) {
            eta.clear();
            let center = dot_product(input.means, coef);
            for rows in input.xmatlist {
                eta.extend(rows.iter().map(|row| dot_product(row, coef) - center));
            }
            let response = match input.predictor {
                YatesPredictor::Response(inverse_link) => {
                    let response = inverse_link(&eta)?;
                    validate_length(eta.len(), response.len(), "inverse link response")?;
                    validate_finite(&response, "inverse link response")?;
                    Array2::from_shape_vec((eta.len(), 1), response)
                        .expect("validated inverse link length")
                }
                YatesPredictor::Custom(predict) => {
                    let response = predict(&eta)?;
                    validate_length(eta.len(), response.nrows(), "prediction rows")?;
                    if response.ncols() == 0 {
                        return Err(SurvivalError::invalid_input(
                            "prediction must have at least one column",
                        ));
                    }
                    response
                }
                _ => unreachable!("external predictor"),
            };
            let mut start = 0;
            Ok(input
                .xmatlist
                .iter()
                .map(|rows| {
                    let end = start + rows.len();
                    let mean = (0..response.ncols())
                        .map(|col| {
                            (start..end).map(|row| response[(row, col)]).sum::<f64>()
                                / rows.len() as f64
                        })
                        .collect();
                    start = end;
                    mean
                })
                .collect())
        } else {
            Ok(prediction.as_ref().expect("built-in predictor").population(
                input.xmatlist,
                input.means,
                coef,
            ))
        }
    };
    let estimates = population(input.beta)?;
    let width = estimates[0].len();
    let first: Vec<f64> = estimates.iter().map(|row| row[0]).collect();
    validate_finite(&first, "point prediction")?;
    let z = normal_draws(input.nsim, p)?;
    validate_length(input.nsim, z.len(), "normal draws rows")?;
    for row in &z {
        validate_length(p, row.len(), "normal draws columns")?;
        validate_finite(row, "normal draws")?;
    }
    let mut mean = vec![vec![0.0; width]; nlev];
    let mut squares = vec![vec![0.0; width]; nlev];
    let mut comoment = vec![vec![0.0; nlev]; nlev];
    let draw_coef = |z: &[f64]| -> Vec<f64> {
        (0..p)
            .map(|j| input.beta[j] + (0..p).map(|k| z[k] * root[k][j]).sum::<f64>())
            .collect()
    };
    let mut folded = 0usize;
    let mut fold = |sims: Vec<Vec<f64>>| -> SurvivalResult<()> {
        folded += 1;
        validate_length(width, sims[0].len(), "prediction columns")?;
        let first: Vec<f64> = sims.iter().map(|row| row[0]).collect();
        validate_finite(&first, "simulated prediction")?;
        let delta: Vec<f64> = first
            .iter()
            .zip(&mean)
            .map(|(value, running)| value - running[0])
            .collect();
        let count = folded as f64;
        for ((running, square), sim) in mean.iter_mut().zip(&mut squares).zip(&sims) {
            for ((m, s), &value) in running.iter_mut().zip(square.iter_mut()).zip(sim) {
                let change = value - *m;
                *m += change / count;
                *s += change * (value - *m);
            }
        }
        for (row, d) in comoment.iter_mut().zip(&delta) {
            for (value, (sim, running)) in row.iter_mut().zip(first.iter().zip(&mean)) {
                *value += d * (sim - running[0]);
            }
        }
        Ok(())
    };
    // A built-in predictor's population for a draw depends on that draw alone, so
    // chunks of draws are evaluated in parallel and folded into the running moments
    // in draw order: the result is the sequential one, bit for bit. Callback
    // predictors call into Python and stay sequential.
    let rows: usize = input.xmatlist.iter().map(Vec::len).sum();
    match prediction
        .as_ref()
        .filter(|_| rows.saturating_mul(width + p) >= PARALLEL_DRAW_WORK)
    {
        Some(prediction) => {
            let draw_bytes = (nlev * width).saturating_mul(std::mem::size_of::<f64>());
            let chunk = (DRAW_CHUNK_BYTES / draw_bytes.max(1))
                .max(rayon::current_num_threads())
                .max(1);
            for draws in z.chunks(chunk) {
                let sims: Vec<Vec<Vec<f64>>> = draws
                    .par_iter()
                    .map(|z| prediction.population(input.xmatlist, input.means, &draw_coef(z)))
                    .collect();
                sims.into_iter().try_for_each(&mut fold)?;
            }
        }
        None => {
            for z in &z {
                fold(population(&draw_coef(z))?)?;
            }
        }
    }
    let denominator = (input.nsim - 1) as f64;
    let mvar: Vec<Vec<f64>> = comoment
        .into_iter()
        .map(|row| row.into_iter().map(|value| value / denominator).collect())
        .collect();

    let identity: Vec<Vec<f64>> = (0..nlev)
        .map(|i| (0..nlev).map(|j| f64::from(i == j)).collect())
        .collect();
    let mut result = yates(&YatesInput {
        cmat: &identity,
        beta: &first,
        vmat: &mvar,
        offset: 0.0,
        sigma2: None,
        estimable: input.estimable,
        test: input.test,
    })?;
    for (i, (estimate, row)) in result.estimate.iter_mut().zip(&mvar).enumerate() {
        estimate.std = row[i].sqrt();
    }
    result.cmat.clear();
    if input.estimable.is_none_or(|flags| flags.contains(&true)) {
        result.mvar = mvar;
        if let YatesPredictor::Survival { conf_int, .. } = input.predictor {
            let variance: Vec<Vec<f64>> = squares
                .into_iter()
                .map(|row| row.into_iter().map(|value| value / denominator).collect())
                .collect();
            result.summary = Some(survival_curves(nlev, width - 2, conf_int, |level, time| {
                (mean[level][time + 2], variance[level][time + 2])
            }));
        } else if matches!(input.predictor, YatesPredictor::Custom(_)) && width > 1 {
            result.prediction_mean = Some(mean);
            result.prediction_variance = Some(
                squares
                    .into_iter()
                    .map(|row| row.into_iter().map(|value| value / denominator).collect())
                    .collect(),
            );
        }
    }
    Ok(result)
}

fn survival_curves(
    nlevel: usize,
    ntime: usize,
    conf_int: f64,
    read: impl Fn(usize, usize) -> (f64, f64),
) -> YatesCurves {
    let z = -qnorm((1.0 - conf_int) / 2.0, true, false);
    let per_time = |f: &dyn Fn(f64, f64) -> f64| -> Vec<Vec<f64>> {
        (0..ntime)
            .map(|t| {
                (0..nlevel)
                    .map(|level| {
                        let (mean, variance) = read(level, t);
                        f(mean, variance.sqrt())
                    })
                    .collect()
            })
            .collect()
    };
    YatesCurves {
        surv: per_time(&|surv, _| surv),
        cumhaz: per_time(&|surv, _| -surv.ln()),
        std_err: per_time(&|surv, std| std / surv),
        lower: per_time(&|surv, std| (-(-surv.ln() + z * std)).exp()),
        upper: per_time(&|surv, std| (-(-surv.ln() - z * std)).exp()),
    }
}

pub fn yates_survival_summary(
    mean: ArrayView2<'_, f64>,
    variance: ArrayView2<'_, f64>,
    conf_int: f64,
) -> SurvivalResult<YatesCurves> {
    if mean.nrows() == 0 || mean.ncols() < 2 || mean.dim() != variance.dim() {
        return Err(SurvivalError::invalid_input(
            "mean and variance need matching matrices with at least one row and two columns",
        ));
    }
    if !(conf_int > 0.0 && conf_int < 1.0) {
        return Err(SurvivalError::invalid_input(
            "conf_int must be between 0 and 1",
        ));
    }
    Ok(survival_curves(
        mean.nrows(),
        mean.ncols() - 2,
        conf_int,
        |level, time| (mean[(level, time + 2)], variance[(level, time + 2)]),
    ))
}

#[cfg(feature = "python")]
#[pyfunction(name = "yates_survival_summary")]
#[pyo3(signature = (mean, variance, conf_int=0.95))]
pub(crate) fn yates_survival_summary_py(
    py: Python<'_>,
    mean: FloatMatrix,
    variance: FloatMatrix,
    conf_int: f64,
) -> PyResult<YatesCurves> {
    Ok(py.detach(|| yates_survival_summary(mean.view(), variance.view(), conf_int))?)
}

#[doc = " Python entry point: `yates(cmat, beta, vmat, offset=0.0, sigma2=None,"]
#[doc = " estimable=None, test=\"global\")`."]
#[cfg(feature = "python")]
#[pyfunction(name = "yates")]
#[pyo3(signature = (cmat, beta, vmat, offset=0.0, sigma2=None, estimable=None, test="global"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn yates_py(
    py: Python<'_>,
    cmat: FloatRows,
    beta: FloatVec,
    vmat: FloatRows,
    offset: f64,
    sigma2: Option<f64>,
    estimable: Option<Vec<bool>>,
    test: &str,
) -> PyResult<YatesResult> {
    let input = YatesInput {
        cmat: &cmat,
        beta: &beta,
        vmat: &vmat,
        offset,
        sigma2,
        estimable: estimable.as_deref(),
        test: YatesTest::parse(test)?,
    };
    Ok(py.detach(|| yates(&input))?)
}

#[cfg(feature = "python")]
fn simulate_py(
    py: Python<'_>,
    input: &YatesSimulation<'_>,
    term: Option<&str>,
    normal_draws: Option<Py<PyAny>>,
) -> PyResult<YatesResult> {
    let mut result = if let Some(normal_draws) = normal_draws {
        #[cfg(feature = "python")]
        {
            py.detach(|| {
                yates_simulate_with_draws(input, |nsim, p| {
                    Python::attach(|py| {
                        let source = normal_draws.bind(py);
                        let values = if source.is_callable() {
                            source.call1((nsim, p))?
                        } else {
                            source.clone()
                        };
                        values.extract::<FloatRows>().map(FloatRows::into_inner)
                    })
                    .map_err(|error| {
                        SurvivalError::computation(format!("normal draws provider failed: {error}"))
                    })
                })
            })?
        }
        #[cfg(not(feature = "python"))]
        {
            let _ = normal_draws;
            return Err(SurvivalError::invalid_input(
                "Python draw providers require the python feature",
            )
            .into());
        }
    } else {
        py.detach(|| yates_simulate(input))?
    };
    if let Some(term) = term {
        for row in &mut result.test {
            if row.name == "global" {
                row.name = term.to_owned();
            }
        }
    }
    Ok(result)
}

#[doc = " Python entry point for `predict = \"risk\"`: see [`yates_simulate`]."]
#[cfg(feature = "python")]
#[pyfunction(name = "yates_risk")]
#[pyo3(signature = (xmatlist, beta, vmat, means, estimable=None, nsim=200, seed=0, test="global", term=None, normal_draws=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn yates_risk_py(
    py: Python<'_>,
    xmatlist: Vec<FloatRows>,
    beta: FloatVec,
    vmat: FloatRows,
    means: FloatVec,
    estimable: Option<Vec<bool>>,
    nsim: usize,
    seed: u32,
    test: &str,
    term: Option<&str>,
    normal_draws: Option<Py<PyAny>>,
) -> PyResult<YatesResult> {
    let xmatlist: Vec<_> = xmatlist.into_iter().map(FloatRows::into_inner).collect();
    let input = YatesSimulation {
        xmatlist: &xmatlist,
        beta: &beta,
        vmat: &vmat,
        means: &means,
        estimable: estimable.as_deref(),
        predictor: YatesPredictor::Risk,
        nsim,
        seed,
        test: YatesTest::parse(test)?,
    };
    simulate_py(py, &input, term, normal_draws)
}

#[doc = " Simulate an external GLM's vectorized response, without refitting it."]
#[cfg(feature = "python")]
#[pyfunction(name = "yates_response")]
#[pyo3(signature = (xmatlist, beta, vmat, inverse_link, means=None, estimable=None, nsim=200, seed=0, test="global", term=None, normal_draws=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn yates_response_py(
    py: Python<'_>,
    xmatlist: Vec<FloatRows>,
    beta: FloatVec,
    vmat: FloatRows,
    inverse_link: Py<PyAny>,
    means: Option<FloatVec>,
    estimable: Option<Vec<bool>>,
    nsim: usize,
    seed: u32,
    test: &str,
    term: Option<&str>,
    normal_draws: Option<Py<PyAny>>,
) -> PyResult<YatesResult> {
    if !inverse_link.bind(py).is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "inverse_link must be callable",
        ));
    }
    let xmatlist: Vec<_> = xmatlist.into_iter().map(FloatRows::into_inner).collect();
    let means = means
        .map(FloatVec::into_inner)
        .unwrap_or_else(|| vec![0.0; beta.len()]);
    let callback = |eta: &[f64]| {
        Python::attach(|py| {
            inverse_link
                .bind(py)
                .call1((FloatVec(eta.to_vec()),))?
                .extract::<FloatVec>()
                .map(FloatVec::into_inner)
        })
        .map_err(|error| {
            SurvivalError::computation(format!("inverse link callback failed: {error}"))
        })
    };
    let input = YatesSimulation {
        xmatlist: &xmatlist,
        beta: &beta,
        vmat: &vmat,
        means: &means,
        estimable: estimable.as_deref(),
        predictor: YatesPredictor::Response(&callback),
        nsim,
        seed,
        test: YatesTest::parse(test)?,
    };
    simulate_py(py, &input, term, normal_draws)
}

#[doc = " Simulate an external prediction method returning a matrix, with all"]
#[doc = " population rows batched once at the fit and once per coefficient draw."]
#[cfg(feature = "python")]
#[pyfunction(name = "yates_predict")]
#[pyo3(signature = (xmatlist, beta, vmat, predict, means=None, estimable=None, nsim=200, seed=0, test="global", term=None, normal_draws=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn yates_predict_py(
    py: Python<'_>,
    xmatlist: Vec<FloatRows>,
    beta: FloatVec,
    vmat: FloatRows,
    predict: Py<PyAny>,
    means: Option<FloatVec>,
    estimable: Option<Vec<bool>>,
    nsim: usize,
    seed: u32,
    test: &str,
    term: Option<&str>,
    normal_draws: Option<Py<PyAny>>,
) -> PyResult<YatesResult> {
    if !predict.bind(py).is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "predict must be callable",
        ));
    }
    let xmatlist: Vec<_> = xmatlist.into_iter().map(FloatRows::into_inner).collect();
    let means = means
        .map(FloatVec::into_inner)
        .unwrap_or_else(|| vec![0.0; beta.len()]);
    let callback = |eta: &[f64]| {
        Python::attach(|py| {
            predict
                .bind(py)
                .call1((FloatVec(eta.to_vec()),))?
                .extract::<FloatMatrix>()
                .map(FloatMatrix::into_inner)
        })
        .map_err(|error| SurvivalError::computation(format!("prediction callback failed: {error}")))
    };
    let input = YatesSimulation {
        xmatlist: &xmatlist,
        beta: &beta,
        vmat: &vmat,
        means: &means,
        estimable: estimable.as_deref(),
        predictor: YatesPredictor::Custom(&callback),
        nsim,
        seed,
        test: YatesTest::parse(test)?,
    };
    simulate_py(py, &input, term, normal_draws)
}

#[doc = " Python entry point for `predict = \"survival\"`: see [`yates_simulate`];"]
#[doc = " `time` and `cumhaz` are the baseline `survfit(fit, censor = FALSE)`."]
#[cfg(feature = "python")]
#[pyfunction(name = "yates_survival")]
#[pyo3(signature = (xmatlist, beta, vmat, means, time, cumhaz, rmean, conf_int=0.95, estimable=None, nsim=200, seed=0, test="global", term=None, normal_draws=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn yates_survival_py(
    py: Python<'_>,
    xmatlist: Vec<FloatRows>,
    beta: FloatVec,
    vmat: FloatRows,
    means: FloatVec,
    time: FloatVec,
    cumhaz: FloatVec,
    rmean: f64,
    conf_int: f64,
    estimable: Option<Vec<bool>>,
    nsim: usize,
    seed: u32,
    test: &str,
    term: Option<&str>,
    normal_draws: Option<Py<PyAny>>,
) -> PyResult<YatesResult> {
    let xmatlist: Vec<_> = xmatlist.into_iter().map(FloatRows::into_inner).collect();
    let input = YatesSimulation {
        xmatlist: &xmatlist,
        beta: &beta,
        vmat: &vmat,
        means: &means,
        estimable: estimable.as_deref(),
        predictor: YatesPredictor::Survival {
            time: &time,
            cumhaz: &cumhaz,
            rmean,
            conf_int,
        },
        nsim,
        seed,
        test: YatesTest::parse(test)?,
    };
    simulate_py(py, &input, term, normal_draws)
}

#[doc = " Python entry point for [`population_means`]: `xmatlist` is a list of"]
#[doc = " model matrices (nested rows), one per level."]
#[cfg(feature = "python")]
#[pyfunction(name = "yates_population_means")]
#[pyo3(signature = (xmatlist, weights=None))]
pub(crate) fn population_means_py(
    py: Python<'_>,
    xmatlist: Vec<FloatRows>,
    weights: Option<FloatVec>,
) -> PyResult<Vec<Vec<f64>>> {
    let xmatlist: Vec<_> = xmatlist.into_iter().map(FloatRows::into_inner).collect();
    Ok(py.detach(|| population_means(&xmatlist, weights.as_deref()))?)
}

#[doc = " Python entry point for [`yates_estimable`]: `x` is the fit's model matrix."]
#[cfg(feature = "python")]
#[pyfunction(name = "yates_estimable")]
#[pyo3(signature = (xmatlist, x, intercept=false))]
pub(crate) fn yates_estimable_py(
    py: Python<'_>,
    xmatlist: Vec<FloatRows>,
    x: FloatRows,
    intercept: bool,
) -> PyResult<Vec<bool>> {
    let xmatlist: Vec<_> = xmatlist.into_iter().map(FloatRows::into_inner).collect();
    Ok(py.detach(|| yates_estimable(&xmatlist, &x, intercept))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_prediction_has_risk_and_restricted_survival_layouts() {
        let risk = YatesPrediction::new(YatesPredictor::Risk).unwrap();
        let values = risk.evaluate(&[f64::NEG_INFINITY, 0.0, 2.0_f64.ln(), f64::NAN]);
        assert_eq!(values.dim(), (4, 1));
        assert_eq!(values[(0, 0)], 0.0);
        assert_eq!(values[(1, 0)], 1.0);
        assert!((values[(2, 0)] - 2.0).abs() < 1e-14);
        assert!(values[(3, 0)].is_nan());
        let survival = YatesPrediction::new(YatesPredictor::Survival {
            time: &[1.0, 3.0],
            cumhaz: &[2.0_f64.ln(), 4.0_f64.ln()],
            rmean: 2.0,
            conf_int: 0.95,
        })
        .unwrap();
        let values = survival.evaluate(&[0.0, 2.0_f64.ln()]);
        let expected = ndarray::arr2(&[[1.5, 1.0, 0.5, 0.25], [1.25, 1.0, 0.25, 0.0625]]);
        for (actual, expected) in values.iter().zip(expected.iter()) {
            assert!((actual - expected).abs() < 1e-14);
        }
        assert_eq!(survival.evaluate(&[]).dim(), (0, 4));
        let empty = YatesPrediction::new(YatesPredictor::Survival {
            time: &[],
            cumhaz: &[],
            rmean: f64::NEG_INFINITY,
            conf_int: 0.95,
        })
        .unwrap();
        assert_eq!(empty.evaluate(&[0.0]), ndarray::arr2(&[[0.0, 1.0]]));
    }

    #[test]
    fn prepared_summary_aligns_times_and_handles_strided_input() {
        use ndarray::{arr2, s};
        let mean = arr2(&[
            [1.5, -1., 1., -1., 0.5, -1., 0.25, -1.],
            [1.25, -1., 1., -1., 0.25, -1., 0.0625, -1.],
        ]);
        let variance = arr2(&[
            [0., -1., 0., -1., 0.01, -1., 0.0025, -1.],
            [0., -1., 0., -1., 0.04, -1., 0.01, -1.],
        ]);
        let curves =
            yates_survival_summary(mean.slice(s![.., ..;2]), variance.slice(s![.., ..;2]), 0.95)
                .unwrap();
        assert_eq!(curves.surv, vec![vec![0.5, 0.25], vec![0.25, 0.0625]]);
        assert_eq!(curves.std_err, vec![vec![0.2, 0.8], vec![0.2, 1.6]]);
        assert!((curves.cumhaz[0][0] - 2.0_f64.ln()).abs() < 1e-14);
        assert!((curves.lower[0][0] - 0.5 * (-1.959963984540054_f64 * 0.1).exp()).abs() < 1e-14);
        assert!(yates_survival_summary(mean.view(), variance.slice(s![..1, ..]), 0.95).is_err());
        assert!(yates_survival_summary(mean.view(), variance.view(), 1.0).is_err());
    }

    #[test]
    fn jacobi_eigen_recovers_a_known_spectrum() {
        let (values, vectors) = symmetric_eigen(&[vec![2.0, 1.0], vec![1.0, 2.0]]);
        let mut sorted = values.clone();
        sorted.sort_by(f64::total_cmp);
        assert!((sorted[0] - 1.0).abs() < 1e-12);
        assert!((sorted[1] - 3.0).abs() < 1e-12);
        for column in 0..2 {
            let norm: f64 = vectors.iter().map(|row| row[column] * row[column]).sum();
            assert!((norm - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn quadratic_form_uses_the_generalised_inverse() {
        let (stat, df) = quadratic_form(&[vec![2.0, 0.0], vec![0.0, 4.0]], &[2.0, 2.0]);
        assert!((stat - 3.0).abs() < 1e-12);
        assert_eq!(df, 2);
        let (stat, df) = quadratic_form(&[vec![1.0, 1.0], vec![1.0, 1.0]], &[1.0, 1.0]);
        assert!((stat - 1.0).abs() < 1e-12);
        assert_eq!(df, 1);
    }

    #[test]
    fn marginal_means_and_global_test_follow_r() {
        let cmat = vec![vec![0.0, 3.0], vec![1.0, 3.0]];
        let beta = [0.5, 0.2];
        let vmat = vec![vec![0.04, 0.01], vec![0.01, 0.02]];
        let result = yates(&YatesInput {
            cmat: &cmat,
            beta: &beta,
            vmat: &vmat,
            offset: -0.6,
            sigma2: None,
            estimable: None,
            test: YatesTest::Global,
        })
        .unwrap();
        assert!((result.estimate[0].pmm - 0.0).abs() < 1e-12);
        assert!((result.estimate[1].pmm - 0.5).abs() < 1e-12);
        assert!((result.estimate[0].std - 0.18f64.sqrt()).abs() < 1e-12);
        assert_eq!(result.test.len(), 1);
        assert_eq!(result.test[0].name, "global");
        assert_eq!(result.test[0].df, Some(1));
        assert!((result.test[0].chisq - 0.25 / 0.04).abs() < 1e-9);
        assert_eq!(result.mvar.len(), 2);
    }

    #[test]
    fn pairwise_and_mean_contrasts_and_missing_levels() {
        let cmat = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]];
        let beta = [0.5, 1.0];
        let vmat = vec![vec![0.1, 0.0], vec![0.0, 0.1]];
        let pairwise = yates(&YatesInput {
            cmat: &cmat,
            beta: &beta,
            vmat: &vmat,
            offset: 0.0,
            sigma2: Some(2.0),
            estimable: None,
            test: YatesTest::Pairwise,
        })
        .unwrap();
        assert_eq!(pairwise.test.len(), 3);
        assert_eq!(pairwise.test[0].name, "1 vs 2");
        assert!((pairwise.test[0].chisq - 2.5).abs() < 1e-9);
        assert_eq!(pairwise.test[0].ss, Some(5.0));
        let mean = YatesInput {
            cmat: &cmat,
            beta: &beta,
            vmat: &vmat,
            offset: 0.0,
            sigma2: None,
            estimable: Some(&[true, true, false]),
            test: YatesTest::Mean,
        };
        let partial = yates(&mean).unwrap();
        assert!(partial.estimate[2].pmm.is_nan());
        assert!(
            partial
                .test
                .iter()
                .all(|t| t.chisq.is_nan() && t.df.is_none())
        );
        assert_eq!(partial.mvar.len(), 2);
        let none = yates(&YatesInput {
            estimable: Some(&[false, false, false]),
            ..mean
        })
        .unwrap();
        assert!(none.mvar.is_empty() && none.cmat.is_empty());
    }

    #[test]
    fn population_means_average_rows() {
        let xmatlist = vec![
            vec![vec![1.0, 2.0], vec![1.0, 4.0]],
            vec![vec![0.0, 2.0], vec![0.0, 4.0]],
        ];
        let cmat = population_means(&xmatlist, None).unwrap();
        assert_eq!(cmat, vec![vec![1.0, 3.0], vec![0.0, 3.0]]);
        let weighted = population_means(&xmatlist, Some(&[3.0, 1.0])).unwrap();
        assert!((weighted[0][1] - 2.5).abs() < 1e-12);
        assert!(YatesTest::parse("trend").is_err());
    }

    #[test]
    fn estimable_levels_lie_in_the_row_space() {
        let x = vec![vec![1.0, 2.0], vec![2.0, 4.0], vec![1.0, 2.0]];
        let xmatlist = vec![
            vec![vec![1.0, 3.0, 6.0]],
            vec![vec![1.0, 3.0, 6.0], vec![1.0, 3.0, 5.0]],
        ];
        assert_eq!(
            yates_estimable(&xmatlist, &x, true).unwrap(),
            vec![true, false]
        );
        assert!(yates_estimable(&xmatlist, &x, false).is_err());
    }

    #[test]
    fn simulated_risk_keeps_non_estimable_spread() {
        let xmatlist = vec![
            vec![vec![0.0, 1.0], vec![0.0, 2.0]],
            vec![vec![1.0, 1.0], vec![1.0, 2.0]],
            vec![vec![2.0, 1.0], vec![2.0, 2.0]],
        ];
        let beta = [0.3, -0.2];
        let vmat = vec![vec![0.04, 0.0], vec![0.0, 0.01]];
        let means = [1.0, 1.5];
        let result = yates_simulate(&YatesSimulation {
            xmatlist: &xmatlist,
            beta: &beta,
            vmat: &vmat,
            means: &means,
            estimable: Some(&[true, true, false]),
            predictor: YatesPredictor::Risk,
            nsim: 50,
            seed: 7,
            test: YatesTest::Pairwise,
        })
        .unwrap();
        assert!(result.estimate[2].pmm.is_nan());
        assert!(result.estimate[2].std > 0.0);
        assert_eq!(result.mvar.len(), 3);
        assert!(result.test[0].df.is_some());
        assert!(result.test[1].df.is_none() && result.test[2].df.is_none());
        assert!(result.cmat.is_empty() && result.summary.is_none());
        let point = ((-0.2f64).exp() + (-0.4f64).exp()) / 2.0;
        assert!((result.estimate[0].pmm - point).abs() < 1e-12);
    }

    #[test]
    fn simulated_survival_restricts_the_mean_and_aligns_the_curves() {
        let xmatlist = vec![vec![vec![0.0]], vec![vec![1.0]]];
        let beta = [0.5];
        let vmat = vec![vec![0.01]];
        let time = [1.0, 2.0, 4.0];
        let cumhaz = [0.1, 0.3, 0.6];
        let result = yates_simulate(&YatesSimulation {
            xmatlist: &xmatlist,
            beta: &beta,
            vmat: &vmat,
            means: &[0.0],
            estimable: None,
            predictor: YatesPredictor::Survival {
                time: &time,
                cumhaz: &cumhaz,
                rmean: 3.0,
                conf_int: 0.95,
            },
            nsim: 20,
            seed: 1,
            test: YatesTest::Global,
        })
        .unwrap();
        let mean = 1.0 + (-0.1f64).exp() + (-0.3f64).exp();
        assert!((result.estimate[0].pmm - mean).abs() < 1e-12);
        let summary = result.summary.unwrap();
        assert_eq!(summary.surv.len(), 3);
        assert_eq!(summary.surv[0].len(), 2);
        for (surv, cumhaz) in summary.surv.iter().zip(&summary.cumhaz) {
            assert!((surv[1] - (-cumhaz[1]).exp()).abs() < 1e-12);
        }
        assert!(summary.lower[2][1] < summary.surv[2][1]);
        assert!(summary.surv[2][1] < summary.upper[2][1]);
    }

    #[test]
    fn external_response_shares_draws_centering_and_population_reductions() {
        let xmatlist = vec![vec![vec![1.0, 0.0], vec![1.0, 2.0]], vec![vec![1.0, 3.0]]];
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let inverse = |eta: &[f64]| {
            assert_eq!(eta.len(), 3);
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(eta.iter().map(|v| v.exp()).collect())
        };
        let mut input = YatesSimulation {
            xmatlist: &xmatlist,
            beta: &[0.2, 0.1],
            vmat: &[vec![0.01, 0.002], vec![0.002, 0.02]],
            means: &[1.0, 0.5],
            estimable: None,
            predictor: YatesPredictor::Risk,
            nsim: 37,
            seed: 42,
            test: YatesTest::Global,
        };
        let expected = yates_simulate(&input).unwrap();
        input.predictor = YatesPredictor::Response(&inverse);
        assert_eq!(yates_simulate(&input).unwrap(), expected);
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 38);
    }

    #[test]
    fn parallel_draws_match_the_sequential_callback_paths_bit_for_bit() {
        // Sizes above PARALLEL_DRAW_WORK, so the built-in predictors evaluate their
        // draws in parallel while the callback predictors fold one draw at a time.
        let row = |level: usize, i: usize| {
            let u = (i as f64 * 0.618_033_988_749_895).fract();
            let v = (i as f64 * 0.414_213_562_373_095).fract();
            vec![level as f64, 2.0 * u - 1.0, (3.0 * v).ln_1p()]
        };
        let xmatlist: Vec<Vec<Vec<f64>>> = (0..3)
            .map(|level| (0..700).map(|i| row(level, i)).collect())
            .collect();
        let time: Vec<f64> = (1..=30).map(f64::from).collect();
        let cumhaz: Vec<f64> = time.iter().map(|t| 0.01 * t * t.sqrt()).collect();
        let survival = YatesPredictor::Survival {
            time: &time,
            cumhaz: &cumhaz,
            rmean: 24.5,
            conf_int: 0.9,
        };
        let prepared = YatesPrediction::new(survival).unwrap();
        let exp_link = |eta: &[f64]| Ok(eta.iter().map(|v| v.exp()).collect());
        let evaluate = |eta: &[f64]| Ok(prepared.evaluate(eta));
        let mut input = YatesSimulation {
            xmatlist: &xmatlist,
            beta: &[0.3, -0.4, 0.25],
            vmat: &[
                vec![0.02, 0.004, -0.001],
                vec![0.004, 0.03, 0.002],
                vec![-0.001, 0.002, 0.015],
            ],
            means: &[1.0, 0.0, 0.7],
            estimable: None,
            predictor: YatesPredictor::Risk,
            nsim: 73,
            seed: 11,
            test: YatesTest::Pairwise,
        };
        let rows: usize = xmatlist.iter().map(Vec::len).sum();
        assert!(rows * (1 + 3) >= PARALLEL_DRAW_WORK);
        let risk = yates_simulate(&input).unwrap();
        input.predictor = YatesPredictor::Response(&exp_link);
        assert_eq!(yates_simulate(&input).unwrap(), risk);

        input.predictor = survival;
        let curves = yates_simulate(&input).unwrap();
        input.predictor = YatesPredictor::Custom(&evaluate);
        let sequential = yates_simulate(&input).unwrap();
        assert_eq!(curves.estimate, sequential.estimate);
        assert_eq!(curves.mvar, sequential.mvar);
        assert_eq!(curves.test, sequential.test);
        let mean = sequential.prediction_mean.unwrap();
        let variance = sequential.prediction_variance.unwrap();
        let expected = survival_curves(3, time.len(), 0.9, |level, t| {
            (mean[level][t + 2], variance[level][t + 2])
        });
        assert_eq!(curves.summary.unwrap(), expected);
    }

    #[test]
    fn external_response_validates_callback_results() {
        let xmatlist = vec![vec![vec![1.0]], vec![vec![2.0]]];
        let wrong_length = |_: &[f64]| Ok(vec![1.0]);
        let nonfinite = |_: &[f64]| Ok(vec![1.0, f64::NAN]);
        let failed = |_: &[f64]| Err(SurvivalError::computation("link failed"));
        let mut input = YatesSimulation {
            xmatlist: &xmatlist,
            beta: &[0.1],
            vmat: &[vec![0.01]],
            means: &[0.0],
            estimable: None,
            predictor: YatesPredictor::Response(&wrong_length),
            nsim: 2,
            seed: 1,
            test: YatesTest::Global,
        };
        assert!(
            yates_simulate(&input)
                .unwrap_err()
                .to_string()
                .contains("inverse link response")
        );
        input.predictor = YatesPredictor::Response(&nonfinite);
        assert!(
            yates_simulate(&input)
                .unwrap_err()
                .to_string()
                .contains("inverse link response")
        );
        input.predictor = YatesPredictor::Response(&failed);
        assert!(
            yates_simulate(&input)
                .unwrap_err()
                .to_string()
                .contains("link failed")
        );
    }

    #[test]
    fn supplied_draws_follow_point_prediction_and_preserve_multicolumn_moments() {
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let predict = |eta: &[f64]| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(Array2::from_shape_fn((eta.len(), 2), |(i, j)| {
                if j == 0 { eta[i] } else { eta[i].powi(2) }
            }))
        };
        let input = YatesSimulation {
            xmatlist: &[vec![vec![1.0]], vec![vec![2.0]]],
            beta: &[1.0],
            vmat: &[vec![1.0]],
            means: &[0.0],
            estimable: None,
            predictor: YatesPredictor::Custom(&predict),
            nsim: 3,
            seed: 0,
            test: YatesTest::Global,
        };
        let result = yates_simulate_with_draws(&input, |n, p| {
            assert_eq!((n, p), (3, 1));
            assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
            Ok(vec![vec![-1.0], vec![0.0], vec![1.0]])
        })
        .unwrap();
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 4);
        assert_eq!(result.estimate[0].pmm, 1.0);
        assert_eq!(result.estimate[1].std, 2.0);
        assert_eq!(result.mvar, vec![vec![1.0, 2.0], vec![2.0, 4.0]]);
        let mean = result.prediction_mean.unwrap();
        let variance = result.prediction_variance.unwrap();
        assert!((mean[1][1] - 20.0 / 3.0).abs() < 1e-14);
        assert!((variance[1][1] - 208.0 / 3.0).abs() < 1e-14);
    }

    #[test]
    fn supplied_draws_validate_shape_and_finite_values_before_simulation() {
        let input = YatesSimulation {
            xmatlist: &[vec![vec![1.0]]],
            beta: &[0.0],
            vmat: &[vec![1.0]],
            means: &[0.0],
            estimable: None,
            predictor: YatesPredictor::Risk,
            nsim: 2,
            seed: 0,
            test: YatesTest::Global,
        };
        for (draws, message) in [
            (vec![vec![0.0]], "normal draws rows"),
            (vec![vec![0.0, 0.0]; 2], "normal draws columns"),
            (vec![vec![f64::NAN]; 2], "normal draws"),
        ] {
            assert!(
                yates_simulate_with_draws(&input, |_, _| Ok(draws))
                    .unwrap_err()
                    .to_string()
                    .contains(message)
            );
        }
    }
}
