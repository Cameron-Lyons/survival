use super::SurvExpResult;
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatRows, FloatVec};
#[cfg(feature = "python")]
use pyo3::prelude::*;
use rayon::prelude::*;

#[inline]
fn run_end_forward(times: &[f64], start: usize) -> usize {
    let val = times[start];
    let n = times.len();
    if start + 1 >= n || times[start + 1] != val {
        start + 1
    } else {
        start + times[start..].partition_point(|&x| x == val)
    }
}

#[inline]
fn run_start_backward(times: &[f64], end: usize) -> usize {
    let val = times[end - 1];
    if end < 2 || times[end - 2] != val {
        end - 1
    } else {
        times[..end].partition_point(|&x| x < val)
    }
}

#[inline]
fn validate_fit_inputs(fit: &SurvExpResult) -> SurvivalResult<usize> {
    let n = fit.time.len();
    if fit.surv.len() != n || fit.n_risk.len() != n {
        return Err(SurvivalError::invalid_input(
            "survival and risk matrices must have one row per time",
        ));
    }
    let ncols = fit.surv.first().map_or(0, Vec::len);
    if n > 0 && ncols == 0 {
        return Err(SurvivalError::invalid_input(
            "survival and risk matrices must have the same positive column count",
        ));
    }
    let validate_range = |s: usize, e: usize| -> SurvivalResult<()> {
        let mut prev_t = if s == 0 {
            f64::NEG_INFINITY
        } else {
            fit.time[s - 1]
        };
        for i in s..e {
            let t = fit.time[i];
            if !t.is_finite() || t < prev_t {
                return Err(SurvivalError::invalid_input(
                    "source times must be finite and nondecreasing",
                ));
            }
            prev_t = t;
            if fit.surv[i].len() != ncols || fit.n_risk[i].len() != ncols {
                return Err(SurvivalError::invalid_input(
                    "survival and risk matrices must have the same positive column count",
                ));
            }
        }
        Ok(())
    };
    if n >= 16_384 {
        let chunk = 4096usize;
        (0..n.div_ceil(chunk))
            .into_par_iter()
            .try_for_each(|c| validate_range(c * chunk, ((c + 1) * chunk).min(n)))?;
    } else {
        validate_range(0, n)?;
    }
    Ok(ncols)
}

pub fn summary_survexp(
    fit: &SurvExpResult,
    times: Option<&[f64]>,
    scale: f64,
) -> SurvivalResult<SurvExpResult> {
    let n = fit.time.len();
    let ncols = validate_fit_inputs(fit)?;
    let unit_scale = scale == 1.0;
    let Some(times) = times else {
        return Ok(SurvExpResult {
            time: if unit_scale {
                fit.time.clone()
            } else {
                fit.time.iter().map(|t| t / scale).collect()
            },
            surv: fit.surv.clone(),
            n_risk: fit.n_risk.clone(),
            method: fit.method.clone(),
        });
    };
    let mut result = SurvExpResult {
        time: Vec::new(),
        surv: Vec::new(),
        n_risk: Vec::new(),
        method: fit.method.clone(),
    };
    if n == 0 {
        return Ok(result);
    }
    let mintime = fit.time[0].min(0.0);
    let maxtime = fit.time[n - 1];
    let mut requested: Vec<f64> = times
        .iter()
        .copied()
        .filter(|&t| t >= mintime && t <= maxtime)
        .collect();
    if requested.is_empty() {
        return Ok(result);
    }
    if !requested.is_sorted() {
        requested.sort_unstable_by(f64::total_cmp);
    }

    let q = requested.len();
    let fit_time = &fit.time;
    let sparse = q.saturating_mul(16) < n;
    let eval_chunk = |req_chunk: &[f64]| -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let m = req_chunk.len();
        let mut t_out = Vec::with_capacity(m);
        let mut s_out = Vec::with_capacity(m);
        let mut r_out = Vec::with_capacity(m);
        let mut cur_start = fit_time.partition_point(|&x| x < req_chunk[0]);
        let mut cur_end = run_end_forward(fit_time, cur_start);
        let mut cur_rep = cur_start + (cur_end - cur_start - 1) / 2;
        let mut prev_rep = if cur_start == 0 {
            None
        } else {
            let ps = run_start_backward(fit_time, cur_start);
            Some(ps + (cur_start - ps - 1) / 2)
        };
        for &t in req_chunk {
            if fit_time[cur_start] < t {
                if sparse {
                    let next_start = cur_end + fit_time[cur_end..].partition_point(|&x| x < t);
                    let prev_start = run_start_backward(fit_time, next_start);
                    prev_rep = Some(prev_start + (next_start - prev_start - 1) / 2);
                    cur_start = next_start;
                    cur_end = run_end_forward(fit_time, cur_start);
                    cur_rep = cur_start + (cur_end - cur_start - 1) / 2;
                } else {
                    while fit_time[cur_start] < t {
                        prev_rep = Some(cur_rep);
                        cur_start = cur_end;
                        cur_end = run_end_forward(fit_time, cur_start);
                        cur_rep = cur_start + (cur_end - cur_start - 1) / 2;
                    }
                }
            }
            let previous = if fit_time[cur_start] == t {
                Some(cur_rep)
            } else {
                prev_rep
            };
            t_out.push(if unit_scale { t } else { t / scale });
            s_out.push(previous.map_or_else(|| vec![1.0; ncols], |idx| fit.surv[idx].clone()));
            r_out.push(fit.n_risk[cur_rep].clone());
        }
        (t_out, s_out, r_out)
    };

    if q >= 8192 {
        let parts: Vec<_> = requested.par_chunks(4096).map(eval_chunk).collect();
        result.time.reserve(q);
        result.surv.reserve(q);
        result.n_risk.reserve(q);
        for (mut t_p, mut s_p, mut r_p) in parts {
            result.time.append(&mut t_p);
            result.surv.append(&mut s_p);
            result.n_risk.append(&mut r_p);
        }
    } else {
        let (t_out, s_out, r_out) = eval_chunk(&requested);
        result.time = t_out;
        result.surv = s_out;
        result.n_risk = r_out;
    }
    Ok(result)
}

#[doc = " Python entry point with row-major `time x curve` matrices."]
#[cfg(feature = "python")]
#[pyfunction(name = "summary_survexp")]
#[pyo3(signature = (time, surv, n_risk, times=None, scale=1.0, method=String::new()))]
pub(crate) fn summary_survexp_py(
    py: Python<'_>,
    time: FloatVec,
    surv: FloatRows,
    n_risk: FloatRows,
    times: Option<FloatVec>,
    scale: f64,
    method: String,
) -> PyResult<SurvExpResult> {
    let fit = SurvExpResult {
        time: time.into_inner(),
        surv: surv.into_inner(),
        n_risk: n_risk.into_inner(),
        method,
    };
    Ok(py.detach(|| summary_survexp(&fit, times.as_deref(), scale))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_r_summary_time_selection() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../python/tests/fixtures/population_summary_reference.json"
        ))
        .unwrap();
        let number = |value: &serde_json::Value| match value.as_str() {
            Some("Inf") => f64::INFINITY,
            Some("-Inf") => f64::NEG_INFINITY,
            _ => value.as_f64().unwrap_or(f64::NAN),
        };
        let vector = |value: &serde_json::Value| {
            value
                .as_array()
                .unwrap()
                .iter()
                .map(number)
                .collect::<Vec<_>>()
        };
        let matrix = |value: &serde_json::Value| {
            value
                .as_array()
                .unwrap()
                .iter()
                .map(vector)
                .collect::<Vec<_>>()
        };
        for case in reference["native_cases"].as_array().unwrap() {
            let fit = SurvExpResult {
                time: vector(&case["time"]),
                surv: matrix(&case["surv"]),
                n_risk: matrix(&case["n_risk"]),
                method: "cohort".into(),
            };
            let times = vector(&case["times"]);
            let times = (!case["omitted"].as_bool().unwrap()).then_some(times.as_slice());
            let actual = summary_survexp(&fit, times, number(&case["scale"])).unwrap();
            let expected = &case["expected"];
            assert_eq!(actual.method, "cohort");
            let equal = |actual: &[f64], expected: &[f64]| {
                assert_eq!(actual.len(), expected.len(), "{}", case["name"]);
                for (&a, &b) in actual.iter().zip(expected) {
                    assert!(
                        a == b || (a.is_nan() && b.is_nan()),
                        "{}: {a} != {b}",
                        case["name"]
                    );
                }
            };
            equal(&actual.time, &vector(&expected["time"]));
            for (actual, expected) in [
                (&actual.surv, matrix(&expected["surv"])),
                (&actual.n_risk, matrix(&expected["n_risk"])),
            ] {
                assert_eq!(actual.len(), expected.len(), "{}", case["name"]);
                for (a, b) in actual.iter().zip(expected) {
                    equal(a, &b);
                }
            }
        }
    }

    #[test]
    fn rejects_malformed_shapes_and_source_times() {
        let fit = SurvExpResult {
            time: vec![1.0, 3.0],
            surv: vec![vec![0.9], vec![0.8]],
            n_risk: vec![vec![3.0], vec![2.0]],
            method: "cohort".into(),
        };
        let mut invalid = fit.clone();
        invalid.surv.pop();
        assert!(summary_survexp(&invalid, None, 1.0).is_err());
        invalid = fit.clone();
        invalid.n_risk[0].push(1.0);
        assert!(summary_survexp(&invalid, None, 1.0).is_err());
        for times in [
            vec![2.0, 1.0],
            vec![f64::NAN, 3.0],
            vec![1.0, f64::INFINITY],
        ] {
            invalid = fit.clone();
            invalid.time = times;
            assert!(summary_survexp(&invalid, None, 1.0).is_err());
        }
    }
}
