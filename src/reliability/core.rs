use crate::constants::normal_ci;
use crate::internal::statistical::{normal_inverse_cdf, normal_sf};
use crate::reliability::detach_if_python;
use pyo3::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum ReliabilityScale {
    Surv,
    Cumhaz,
    ClogLog,
    LogLogistic,
    Probit,
}

#[pymethods]
impl ReliabilityScale {
    #[staticmethod]
    #[pyo3(name = "from_str")]
    pub fn from_string(s: &str) -> PyResult<Self> {
        match s.to_lowercase().as_str() {
            "surv" | "survival" => Ok(ReliabilityScale::Surv),
            "cumhaz" | "cumulative_hazard" => Ok(ReliabilityScale::Cumhaz),
            "cloglog" | "complementary_log_log" => Ok(ReliabilityScale::ClogLog),
            "loglogistic" | "log_logistic" => Ok(ReliabilityScale::LogLogistic),
            "probit" => Ok(ReliabilityScale::Probit),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Unknown scale: {}. Valid scales: surv, cumhaz, cloglog, loglogistic, probit",
                s
            ))),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ReliabilityResult {
    #[pyo3(get)]
    pub time: Vec<f64>,
    #[pyo3(get)]
    pub estimate: Vec<f64>,
    #[pyo3(get)]
    pub std_err: Option<Vec<f64>>,
    #[pyo3(get)]
    pub lower: Option<Vec<f64>>,
    #[pyo3(get)]
    pub upper: Option<Vec<f64>>,
    #[pyo3(get)]
    pub scale: String,
}

#[pymethods]
impl ReliabilityResult {
    #[new]
    #[pyo3(signature = (time, estimate, std_err=None, lower=None, upper=None, scale="surv".to_string()))]
    pub fn new(
        time: Vec<f64>,
        estimate: Vec<f64>,
        std_err: Option<Vec<f64>>,
        lower: Option<Vec<f64>>,
        upper: Option<Vec<f64>>,
        scale: String,
    ) -> Self {
        Self {
            time,
            estimate,
            std_err,
            lower,
            upper,
            scale,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "ReliabilityResult(n_times={}, scale='{}')",
            self.time.len(),
            self.scale
        )
    }
}

pub(crate) fn surv_to_cumhaz(surv: f64) -> f64 {
    if surv <= 0.0 {
        f64::INFINITY
    } else {
        -surv.ln()
    }
}

pub(crate) fn cumhaz_to_surv(cumhaz: f64) -> f64 {
    (-cumhaz).exp()
}

pub(crate) fn surv_to_cloglog(surv: f64) -> f64 {
    if surv <= 0.0 {
        f64::INFINITY
    } else if surv >= 1.0 {
        f64::NEG_INFINITY
    } else {
        (-surv.ln()).ln()
    }
}

pub(crate) fn cloglog_to_surv(cloglog: f64) -> f64 {
    (-cloglog.exp()).exp()
}

pub(crate) fn surv_to_loglogistic(surv: f64) -> f64 {
    if surv <= 0.0 {
        f64::INFINITY
    } else if surv >= 1.0 {
        f64::NEG_INFINITY
    } else {
        ((1.0 - surv) / surv).ln()
    }
}

pub(crate) fn loglogistic_to_surv(logit: f64) -> f64 {
    1.0 / (1.0 + logit.exp())
}

pub(crate) fn surv_to_probit(surv: f64) -> f64 {
    -normal_inverse_cdf(surv)
}

pub(crate) fn probit_to_surv(z: f64) -> f64 {
    normal_sf(z)
}

#[pyfunction]
#[pyo3(signature = (time, surv, std_err=None, conf_level=0.95, scale="cumhaz".to_string()))]
pub fn reliability(
    time: Vec<f64>,
    surv: Vec<f64>,
    std_err: Option<Vec<f64>>,
    conf_level: f64,
    scale: String,
) -> PyResult<ReliabilityResult> {
    if time.len() != surv.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and surv must have the same length",
        ));
    }

    let scale_enum = ReliabilityScale::from_string(&scale)?;
    if let Some(ref se) = std_err
        && se.len() != surv.len()
    {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "std_err must have the same length as surv",
        ));
    }

    Ok(detach_if_python(move || {
        let transform: fn(f64) -> f64 = match scale_enum {
            ReliabilityScale::Surv => |s| s,
            ReliabilityScale::Cumhaz => surv_to_cumhaz,
            ReliabilityScale::ClogLog => surv_to_cloglog,
            ReliabilityScale::LogLogistic => surv_to_loglogistic,
            ReliabilityScale::Probit => surv_to_probit,
        };

        let estimate: Vec<f64> = surv.iter().map(|&s| transform(s)).collect();

        let (transformed_se, lower, upper) = if let Some(se) = std_err {
            let z = -normal_inverse_cdf((1.0 - conf_level) / 2.0);
            let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();

            let mut trans_se = Vec::with_capacity(surv.len());
            let mut lo = Vec::with_capacity(surv.len());
            let mut hi = Vec::with_capacity(surv.len());

            for i in 0..surv.len() {
                let s = surv[i];
                let se_val = se[i];

                let (new_se, l, u) = match scale_enum {
                    ReliabilityScale::Surv => {
                        let (l, u) = normal_ci(s, se_val, z);
                        let l = l.max(0.0);
                        let u = u.min(1.0);
                        (se_val, l, u)
                    }
                    ReliabilityScale::Cumhaz => {
                        if s > 0.0 && se_val > 0.0 {
                            let h = estimate[i];
                            let se_h = se_val / s;
                            let (l, u) = normal_ci(h, se_h, z);
                            let l = l.max(0.0);
                            (se_h, l, u)
                        } else {
                            (f64::NAN, f64::NAN, f64::NAN)
                        }
                    }
                    ReliabilityScale::ClogLog => {
                        if s > 0.0 && s < 1.0 && se_val > 0.0 {
                            let h = -s.ln();
                            let se_cll = se_val / (s * h);
                            let cll = estimate[i];
                            let (l, u) = normal_ci(cll, se_cll, z);
                            (se_cll, l, u)
                        } else {
                            (f64::NAN, f64::NAN, f64::NAN)
                        }
                    }
                    ReliabilityScale::LogLogistic => {
                        if s > 0.0 && s < 1.0 && se_val > 0.0 {
                            let se_logit = se_val / (s * (1.0 - s));
                            let logit = estimate[i];
                            let (l, u) = normal_ci(logit, se_logit, z);
                            (se_logit, l, u)
                        } else {
                            (f64::NAN, f64::NAN, f64::NAN)
                        }
                    }
                    ReliabilityScale::Probit => {
                        if s > 0.0 && s < 1.0 && se_val > 0.0 {
                            let p = 1.0 - s;
                            let z_val = normal_inverse_cdf(p);
                            let phi = (-0.5 * z_val * z_val).exp() * inv_sqrt_2pi;
                            let se_probit = se_val / phi;
                            let (l, u) = normal_ci(z_val, se_probit, z);
                            (se_probit, l, u)
                        } else {
                            (f64::NAN, f64::NAN, f64::NAN)
                        }
                    }
                };

                trans_se.push(new_se);
                lo.push(l);
                hi.push(u);
            }

            (Some(trans_se), Some(lo), Some(hi))
        } else {
            (None, None, None)
        };

        ReliabilityResult {
            time,
            estimate,
            std_err: transformed_se,
            lower,
            upper,
            scale,
        }
    }))
}

#[pyfunction]
pub fn reliability_inverse(estimate: Vec<f64>, scale: String) -> PyResult<Vec<f64>> {
    let scale_enum = ReliabilityScale::from_string(&scale)?;

    let inverse: fn(f64) -> f64 = match scale_enum {
        ReliabilityScale::Surv => |s| s,
        ReliabilityScale::Cumhaz => cumhaz_to_surv,
        ReliabilityScale::ClogLog => cloglog_to_surv,
        ReliabilityScale::LogLogistic => loglogistic_to_surv,
        ReliabilityScale::Probit => probit_to_surv,
    };

    Ok(detach_if_python(move || {
        estimate.iter().map(|&e| inverse(e)).collect()
    }))
}

#[pyfunction]
pub fn hazard_to_reliability(time: Vec<f64>, hazard: Vec<f64>) -> PyResult<ReliabilityResult> {
    if time.len() != hazard.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and hazard must have the same length",
        ));
    }

    Ok(detach_if_python(move || {
        let mut surv = Vec::with_capacity(hazard.len());
        let mut cum = 0.0;
        for &h in &hazard {
            cum += h;
            surv.push((-cum).exp());
        }

        ReliabilityResult {
            time,
            estimate: surv,
            std_err: None,
            lower: None,
            upper: None,
            scale: "surv".to_string(),
        }
    }))
}

#[pyfunction]
pub fn failure_probability(surv: Vec<f64>) -> Vec<f64> {
    detach_if_python(move || surv.iter().map(|&s| 1.0 - s).collect())
}

#[pyfunction]
pub fn conditional_reliability(
    time: Vec<f64>,
    surv: Vec<f64>,
    t0: f64,
) -> PyResult<ReliabilityResult> {
    if time.len() != surv.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and surv must have the same length",
        ));
    }

    detach_if_python(move || {
        let s0 = time
            .iter()
            .zip(surv.iter())
            .rev()
            .find(|(t, _)| **t <= t0)
            .map(|(_, s)| *s)
            .unwrap_or(1.0);

        if s0 <= 0.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Survival probability at t0 is zero; cannot compute conditional reliability",
            ));
        }

        let conditional: Vec<f64> = surv.iter().map(|&s| s / s0).collect();
        let cond_time: Vec<f64> = time.iter().map(|&t| t - t0).collect();

        Ok(ReliabilityResult {
            time: cond_time,
            estimate: conditional,
            std_err: None,
            lower: None,
            upper: None,
            scale: "conditional_surv".to_string(),
        })
    })
}

#[pyfunction]
pub fn mean_residual_life(time: Vec<f64>, surv: Vec<f64>, at_time: f64) -> PyResult<f64> {
    if time.len() != surv.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and surv must have the same length",
        ));
    }

    if time.len() < 2 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Need at least 2 time points",
        ));
    }

    Ok(detach_if_python(move || {
        let s_at = time
            .iter()
            .zip(surv.iter())
            .rev()
            .find(|(t, _)| **t <= at_time)
            .map(|(_, s)| *s)
            .unwrap_or(1.0);

        if s_at <= 0.0 {
            return 0.0;
        }

        let mut integral = 0.0;
        for i in 0..time.len() - 1 {
            if time[i] >= at_time {
                let dt = time[i + 1] - time[i];
                let avg_surv = (surv[i] + surv[i + 1]) * 0.5;
                integral += dt * avg_surv;
            }
        }

        integral / s_at
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_surv_transformations() {
        let surv = 0.5;

        let cumhaz = surv_to_cumhaz(surv);
        let back = cumhaz_to_surv(cumhaz);
        assert!((back - surv).abs() < 1e-10);

        let cloglog = surv_to_cloglog(surv);
        let back = cloglog_to_surv(cloglog);
        assert!((back - surv).abs() < 1e-10);

        let logit = surv_to_loglogistic(surv);
        let back = loglogistic_to_surv(logit);
        assert!((back - surv).abs() < 1e-10);

        let z = surv_to_probit(surv);
        let back = probit_to_surv(z);
        assert!((back - surv).abs() < 1e-6);
    }

    #[test]
    fn test_reliability_function() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let surv = vec![0.9, 0.8, 0.7, 0.6, 0.5];
        let result = reliability(time, surv, None, 0.95, "cumhaz".to_string()).unwrap();

        assert_eq!(result.estimate.len(), 5);
        assert!((result.estimate[0] - (-0.9_f64.ln())).abs() < 1e-10);
    }

    #[test]
    fn probit_reliability_roundtrips_small_survival_and_endpoints() {
        let probabilities = vec![1.0, 0.5, 1e-20, 1e-100, 1e-300, 0.0];
        let result = reliability(
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            probabilities.clone(),
            None,
            0.95,
            "probit".to_string(),
        )
        .unwrap();
        let expected = [
            f64::NEG_INFINITY,
            0.0,
            9.262_340_089_798_407,
            21.273_453_560_965_322,
            37.047_096_299_361_2,
            f64::INFINITY,
        ];
        for (&actual, &expected) in result.estimate.iter().zip(&expected) {
            if expected.is_finite() {
                assert!((actual - expected).abs() < 2e-13, "{actual} != {expected}");
            } else {
                assert_eq!(actual, expected);
            }
        }
        let restored = reliability_inverse(result.estimate, "probit".to_string()).unwrap();
        for (&actual, &expected) in restored.iter().zip(&probabilities) {
            if expected == 0.0 {
                assert_eq!(actual, expected);
            } else {
                assert!((actual / expected - 1.0).abs() < 3e-12);
            }
        }
        assert!(reliability_inverse(vec![f64::NAN], "probit".to_string()).unwrap()[0].is_nan());
    }

    #[test]
    fn test_failure_probability() {
        let surv = vec![1.0, 0.9, 0.8, 0.5];
        let fp = failure_probability(surv);
        assert!((fp[0] - 0.0).abs() < 1e-10);
        assert!((fp[3] - 0.5).abs() < 1e-10);
    }
}
