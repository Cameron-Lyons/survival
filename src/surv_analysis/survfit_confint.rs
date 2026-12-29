use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::dist::qnorm;
#[cfg(feature = "python")]
use crate::internal::numpy_utils::FloatVec;
use crate::internal::simd::exp_slice;
use crate::internal::validation::validate_length;
use pyo3::prelude::*;
use rayon::prelude::*;

const PARALLEL_CONFINT_THRESHOLD: usize = 16_384;
const CONFINT_CHUNK: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConfType {
    #[default]
    Log,
    LogLog,
    Plain,
    None,
    Logit,
    Arcsin,
}

impl ConfType {
    pub fn parse(value: &str) -> SurvivalResult<Self> {
        match value.to_ascii_lowercase().as_str() {
            "log" => Ok(Self::Log),
            "log-log" | "loglog" | "log_log" => Ok(Self::LogLog),
            "plain" => Ok(Self::Plain),
            "none" => Ok(Self::None),
            "logit" => Ok(Self::Logit),
            "arcsin" => Ok(Self::Arcsin),
            other => Err(SurvivalError::invalid_input(format!(
                "conf.type must be one of 'log', 'log-log', 'plain', 'none', 'logit', 'arcsin'; got {other:?}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Log => "log",
            Self::LogLog => "log-log",
            Self::Plain => "plain",
            Self::None => "none",
            Self::Logit => "logit",
            Self::Arcsin => "arcsin",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConfLower {
    #[default]
    Usual,
    Peto,
    Modified,
}

impl ConfLower {
    pub fn parse(value: &str) -> SurvivalResult<Self> {
        match value.to_ascii_lowercase().as_str() {
            "usual" => Ok(Self::Usual),
            "peto" => Ok(Self::Peto),
            "modified" => Ok(Self::Modified),
            other => Err(SurvivalError::invalid_input(format!(
                "conf.lower must be one of 'usual', 'peto', 'modified'; got {other:?}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Usual => "usual",
            Self::Peto => "peto",
            Self::Modified => "modified",
        }
    }
}

#[doc = " Lower and upper confidence limits, element for element with the curve"]
#[doc = " they were computed for.  `NaN` marks a limit R reports as `NA`."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ConfidenceBands {
    #[pyo3(get)]
    pub lower: Vec<f64>,
    #[pyo3(get)]
    pub upper: Vec<f64>,
}

#[cfg(feature = "python")]
#[pymethods]
impl ConfidenceBands {
    #[doc = " The limits as independent float64 arrays."]
    fn to_arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use numpy::IntoPyArray;
        let result = pyo3::types::PyDict::new(py);
        result.set_item("lower", self.lower.clone().into_pyarray(py))?;
        result.set_item("upper", self.upper.clone().into_pyarray(py))?;
        Ok(result)
    }
}

pub(crate) fn validate_conf_int(conf_int: f64) -> SurvivalResult<()> {
    if !(conf_int > 0.0 && conf_int < 1.0) {
        return Err(SurvivalError::invalid_input(
            "confidence intervals must be between 0 and 1",
        ));
    }
    Ok(())
}

#[inline]
fn r_log(value: f64) -> f64 {
    if value > 0.0 { value.ln() } else { f64::NAN }
}

#[inline]
fn r_pmin(value: f64, limit: f64) -> f64 {
    if value.is_nan() {
        f64::NAN
    } else {
        value.min(limit)
    }
}

#[inline]
fn r_pmax(value: f64, limit: f64) -> f64 {
    if value.is_nan() {
        f64::NAN
    } else {
        value.max(limit)
    }
}

#[inline]
fn log_band_fallback(p_i: f64, se_i: f64, zval: f64, scale: f64, ulimit: bool) -> (f64, f64) {
    let xx = if p_i == 0.0 { f64::NAN } else { p_i };
    let se2 = zval * se_i;
    let lo = if se_i == 0.0 {
        p_i
    } else {
        (r_log(xx) - se2 * scale).exp()
    };
    let hi = if se_i == 0.0 {
        p_i
    } else {
        (r_log(xx) + se2).exp()
    };
    (lo, if ulimit { r_pmin(hi, 1.0) } else { hi })
}

#[inline(always)]
fn effective_se(p_i: f64, s_raw: f64, logse: bool) -> f64 {
    if logse {
        s_raw
    } else if s_raw == 0.0 {
        0.0
    } else {
        s_raw / p_i
    }
}

#[inline(always)]
fn lower_scale(selow: Option<&[f64]>, i: usize, s_raw: f64) -> f64 {
    match selow {
        Some(sl) if sl[i] != 0.0 => sl[i] / s_raw,
        _ => 1.0,
    }
}

/// Fast vectorized `ConfType::Log` without `selow`: single `exp(se2)` gives `lo = p / f` and `hi = p * f`.
fn fill_log_no_selow(
    p: &[f64],
    se: &[f64],
    logse: bool,
    zval: f64,
    ulimit: bool,
    lower: &mut [f64],
    upper: &mut [f64],
) {
    let n = p.len();
    let mut all_normal = true;
    for i in 0..n {
        let (p_i, s_raw) = (p[i], se[i]);
        let se2 = zval * effective_se(p_i, s_raw, logse);
        if p_i >= 0.0 && p_i.is_finite() && (p_i > 0.0 || s_raw == 0.0) && se2.abs() < 700.0 {
            upper[i] = se2;
        } else {
            upper[i] = 0.0;
            all_normal = false;
        }
    }

    exp_slice(upper);

    if all_normal {
        for i in 0..n {
            let (p_i, f) = (p[i], upper[i]);
            lower[i] = p_i / f;
            let hi = p_i * f;
            upper[i] = if ulimit && hi > 1.0 { 1.0 } else { hi };
        }
    } else {
        for i in 0..n {
            let (p_i, s_raw) = (p[i], se[i]);
            let se_i = effective_se(p_i, s_raw, logse);
            let se2 = zval * se_i;
            if p_i >= 0.0 && p_i.is_finite() && (p_i > 0.0 || s_raw == 0.0) && se2.abs() < 700.0 {
                let f = upper[i];
                lower[i] = p_i / f;
                let hi = p_i * f;
                upper[i] = if ulimit { r_pmin(hi, 1.0) } else { hi };
            } else {
                let (lo, hi) = log_band_fallback(p_i, se_i, zval, 1.0, ulimit);
                lower[i] = lo;
                upper[i] = hi;
            }
        }
    }
}

fn fill_chunk(
    p: &[f64],
    se: &[f64],
    selow: Option<&[f64]>,
    logse: bool,
    conf_type: ConfType,
    zval: f64,
    ulimit: bool,
    lower: &mut [f64],
    upper: &mut [f64],
) {
    if conf_type == ConfType::Log && selow.is_none() {
        fill_log_no_selow(p, se, logse, zval, ulimit, lower, upper);
        return;
    }
    for i in 0..p.len() {
        let (p_i, s_raw) = (p[i], se[i]);
        let scale = lower_scale(selow, i, s_raw);
        let se_i = effective_se(p_i, s_raw, logse);
        let (lo, hi) = match conf_type {
            ConfType::Log => {
                if se_i == 0.0 {
                    (p_i, if ulimit { r_pmin(p_i, 1.0) } else { p_i })
                } else {
                    let se2 = zval * se_i;
                    let lo_arg = se2 * scale;
                    if p_i > 0.0 && p_i.is_finite() && se2.abs() < 700.0 && lo_arg.abs() < 700.0 {
                        let hi = p_i * se2.exp();
                        (
                            p_i * (-lo_arg).exp(),
                            if ulimit { r_pmin(hi, 1.0) } else { hi },
                        )
                    } else {
                        log_band_fallback(p_i, se_i, zval, scale, ulimit)
                    }
                }
            }
            ConfType::Plain => {
                let se2 = se_i * p_i * zval;
                let hi = p_i + se2;
                (
                    r_pmax(p_i - se2 * scale, 0.0),
                    if ulimit { r_pmin(hi, 1.0) } else { hi },
                )
            }
            ConfType::LogLog => {
                if se_i == 0.0 {
                    (p_i, p_i)
                } else {
                    let xx = if p_i == 0.0 || p_i == 1.0 {
                        f64::NAN
                    } else {
                        p_i
                    };
                    let log_xx = r_log(xx);
                    let se2 = zval * se_i / log_xx;
                    let base = r_log(-log_xx);
                    (
                        (-(base - se2 * scale).exp()).exp(),
                        (-(base + se2).exp()).exp(),
                    )
                }
            }
            ConfType::Logit => {
                if se_i == 0.0 {
                    (p_i, p_i)
                } else {
                    let xx = if p_i == 0.0 { f64::NAN } else { p_i };
                    let se2 = zval * se_i * (1.0 + xx / (1.0 - xx));
                    let logit = r_log(p_i / (1.0 - p_i));
                    (
                        1.0 - 1.0 / (1.0 + (logit - se2 * scale).exp()),
                        1.0 - 1.0 / (1.0 + (logit + se2).exp()),
                    )
                }
            }
            ConfType::Arcsin => {
                let xx = if p_i == 0.0 { f64::NAN } else { p_i };
                let se2 = 0.5 * zval * se_i * (xx / (1.0 - xx)).sqrt();
                let angle = xx.sqrt().asin();
                (
                    r_pmax(angle - se2 * scale, 0.0).sin().powi(2),
                    r_pmin(angle + se2, std::f64::consts::FRAC_PI_2)
                        .sin()
                        .powi(2),
                )
            }
            ConfType::None => unreachable!("validated before dispatch"),
        };
        lower[i] = lo;
        upper[i] = hi;
    }
}

pub fn survfit_confint(
    p: &[f64],
    se: &[f64],
    logse: bool,
    conf_type: ConfType,
    conf_int: f64,
    selow: Option<&[f64]>,
    ulimit: bool,
) -> SurvivalResult<ConfidenceBands> {
    validate_conf_int(conf_int)?;
    validate_length(p.len(), se.len(), "se")?;
    if let Some(selow) = selow {
        validate_length(p.len(), selow.len(), "selow")?;
    }
    if conf_type == ConfType::None {
        return Err(SurvivalError::invalid_input("invalid conf.int type"));
    }
    let zval = qnorm(1.0 - (1.0 - conf_int) / 2.0, true, false);
    let n = p.len();
    let mut lower = vec![0.0; n];
    let mut upper = vec![0.0; n];

    if n >= PARALLEL_CONFINT_THRESHOLD && rayon::current_num_threads() > 1 {
        let chunk_size = (n / (rayon::current_num_threads() * 2)).max(CONFINT_CHUNK);
        lower
            .par_chunks_mut(chunk_size)
            .zip(upper.par_chunks_mut(chunk_size))
            .enumerate()
            .for_each(|(idx, (lo_chunk, hi_chunk))| {
                let start = idx * chunk_size;
                let end = start + lo_chunk.len();
                fill_chunk(
                    &p[start..end],
                    &se[start..end],
                    selow.map(|sl| &sl[start..end]),
                    logse,
                    conf_type,
                    zval,
                    ulimit,
                    lo_chunk,
                    hi_chunk,
                );
            });
    } else {
        fill_chunk(
            p, se, selow, logse, conf_type, zval, ulimit, &mut lower, &mut upper,
        );
    }

    Ok(ConfidenceBands { lower, upper })
}

#[doc = " Python binding of [`survfit_confint`]."]
#[cfg(feature = "python")]
#[pyfunction(name = "survfit_confint")]
#[pyo3(signature = (p, se, logse=true, conf_type="log", conf_int=0.95, selow=None, ulimit=true))]
pub(crate) fn survfit_confint_py(
    py: Python<'_>,
    p: FloatVec,
    se: FloatVec,
    logse: bool,
    conf_type: &str,
    conf_int: f64,
    selow: Option<FloatVec>,
    ulimit: bool,
) -> PyResult<ConfidenceBands> {
    let conf_type = ConfType::parse(conf_type)?;
    let p = p.into_inner();
    let se = se.into_inner();
    let selow = selow.map(FloatVec::into_inner);
    Ok(py.detach(move || {
        survfit_confint(
            &p,
            &se,
            logse,
            conf_type,
            conf_int,
            selow.as_deref(),
            ulimit,
        )
    })?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (&left, &right) in actual.iter().zip(expected) {
            if right.is_nan() {
                assert!(left.is_nan(), "{left} should be NaN");
            } else {
                assert!((left - right).abs() < 1e-7, "{left} != {right}");
            }
        }
    }

    fn bands(p: &[f64], se: &[f64], conf_type: ConfType) -> ConfidenceBands {
        survfit_confint(p, se, true, conf_type, 0.95, None, true).unwrap()
    }

    #[test]
    fn matches_r_confidence_transforms() {
        let p = [0.2, 0.5, 0.9];
        let se = [0.1; 3];
        let plain = bands(&p, &se, ConfType::Plain);
        assert_close(&plain.lower, &[0.16080072, 0.4020018, 0.7236032]);
        assert_close(&plain.upper, &[0.23919928, 0.5979982, 1.0]);
        let arcsin = bands(&p, &se, ConfType::Arcsin);
        assert_close(&arcsin.lower, &[0.1623028, 0.4026280, 0.6664164]);
        assert_close(&arcsin.upper, &[0.2405760, 0.5973720, 0.9992298]);
        for (kind, lower, upper) in [
            (ConfType::Log, 0.164403, 0.2433045),
            (ConfType::LogLog, 0.1623716, 0.2405312),
            (ConfType::Logit, 0.1636537, 0.242082),
        ] {
            let out = bands(&p[..1], &se[..1], kind);
            assert_close(&out.lower, &[lower]);
            assert_close(&out.upper, &[upper]);
        }
    }

    #[test]
    fn edge_rules_follow_r() {
        for kind in [ConfType::Log, ConfType::LogLog, ConfType::Logit] {
            let out = bands(&[0.0], &[0.0], kind);
            assert_close(&out.lower, &[0.0]);
            assert_close(&out.upper, &[0.0]);
        }
        let out = bands(&[0.0, 1.0], &[0.1, 0.1], ConfType::LogLog);
        assert!(out.lower.iter().all(|v| v.is_nan()));
        assert!(out.upper.iter().all(|v| v.is_nan()));
        let out = survfit_confint(
            &[0.2, 0.5],
            &[0.1, 0.1],
            false,
            ConfType::Plain,
            0.95,
            None,
            true,
        )
        .unwrap();
        assert_close(&out.lower, &[0.004003602, 0.304003602]);
        assert_close(&out.upper, &[0.3959964, 0.695996398]);
        let out = survfit_confint(&[0.9], &[0.5], true, ConfType::Log, 0.95, None, false).unwrap();
        assert!(out.upper[0] > 1.0);
    }

    #[test]
    fn log_fast_path_matches_exact_formula_for_large_and_edge_inputs() {
        let n = PARALLEL_CONFINT_THRESHOLD + 123;
        let mut p: Vec<f64> = (0..n).map(|i| (i + 1) as f64 / (n + 2) as f64).collect();
        let mut se: Vec<f64> = (0..n).map(|i| 0.01 + (i % 50) as f64 * 0.005).collect();
        p[0] = 0.0;
        se[0] = 0.0;
        p[1] = 0.0;
        se[1] = 0.2;
        p[2] = 1e-300;
        se[2] = 500.0;
        p[3] = f64::NAN;
        se[3] = 0.1;
        let zval = qnorm(0.975, true, false);
        let out = survfit_confint(&p, &se, true, ConfType::Log, 0.95, None, true).unwrap();
        for i in 0..n {
            let (exp_lo, exp_hi) = log_band_fallback(p[i], se[i], zval, 1.0, true);
            if exp_lo.is_nan() {
                assert!(out.lower[i].is_nan(), "i={i}");
            } else {
                assert!(
                    (out.lower[i] - exp_lo).abs() <= 1e-14 * exp_lo.abs().max(1e-300),
                    "i={i}: {} != {exp_lo}",
                    out.lower[i]
                );
            }
            if exp_hi.is_nan() {
                assert!(out.upper[i].is_nan(), "i={i}");
            } else {
                assert!(
                    (out.upper[i] - exp_hi).abs() <= 1e-14 * exp_hi.abs().max(1e-300),
                    "i={i}: {} != {exp_hi}",
                    out.upper[i]
                );
            }
        }
    }

    #[test]
    fn selow_widens_only_the_lower_limit() {
        let plain = bands(&[0.5], &[0.1], ConfType::Log);
        let out = survfit_confint(
            &[0.5],
            &[0.1],
            true,
            ConfType::Log,
            0.95,
            Some(&[0.2]),
            true,
        )
        .unwrap();
        assert!(out.lower[0] < plain.lower[0]);
        assert_close(&out.upper, &plain.upper);
    }

    #[test]
    fn rejects_invalid_arguments() {
        assert!(ConfType::parse("bad").is_err());
        assert!(ConfLower::parse("bad").is_err());
        assert_eq!(ConfType::parse("Log-Log").unwrap(), ConfType::LogLog);
        assert!(survfit_confint(&[0.5], &[0.1], true, ConfType::Log, 1.0, None, true).is_err());
        assert!(survfit_confint(&[0.5], &[0.1], true, ConfType::None, 0.95, None, true).is_err());
        assert!(survfit_confint(&[], &[], true, ConfType::None, 0.95, None, true).is_err());
        assert!(
            survfit_confint(&[0.5], &[0.1, 0.2], true, ConfType::Log, 0.95, None, true).is_err()
        );
    }

    #[test]
    fn log_bands_are_bit_invariant_to_concatenation_and_chunking() {
        let p_curve = [0.95, 0.82, 0.64, 0.41, 0.19];
        let se_curve = [0.03, 0.07, 0.11, 0.17, 0.29];
        let alone = bands(&p_curve, &se_curve, ConfType::Log);

        for prefix_len in [1usize, 2, 3, 4, 7, PARALLEL_CONFINT_THRESHOLD] {
            let mut p = vec![0.5; prefix_len];
            let mut se = vec![0.05; prefix_len];
            p[0] = 0.0;
            se[0] = 0.2;
            p.extend_from_slice(&p_curve);
            se.extend_from_slice(&se_curve);
            p.extend_from_slice(&[0.7, 0.3]);
            se.extend_from_slice(&[0.08, 0.12]);
            let combined = bands(&p, &se, ConfType::Log);
            let slice = prefix_len..prefix_len + p_curve.len();
            assert_eq!(
                combined.lower[slice.clone()]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                alone.lower.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "lower mismatch for prefix_len={prefix_len}"
            );
            assert_eq!(
                combined.upper[slice]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                alone.upper.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "upper mismatch for prefix_len={prefix_len}"
            );
        }
    }
}
