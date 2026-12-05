#![allow(non_camel_case_types)]

use pyo3::prelude::*;

use crate::constants::clamped_normal_ci_bounds_95;
use crate::internal::validation::{validate_binary_i32, validate_finite, validate_non_negative};

fn value_error(message: impl Into<String>) -> PyErr {
    PyErr::new::<pyo3::exceptions::PyValueError, _>(message.into())
}

fn validate_expected_survival(values: &[f64]) -> PyResult<()> {
    for (idx, &value) in values.iter().enumerate() {
        if !value.is_finite() || value <= 0.0 || value > 1.0 {
            return Err(value_error(format!(
                "expected_survival must contain finite values in (0, 1]; got {value} at index {idx}"
            )));
        }
    }
    Ok(())
}

fn validate_weights(weights: Option<&[f64]>, n: usize) -> PyResult<()> {
    let Some(weights) = weights else {
        return Ok(());
    };
    if weights.len() != n {
        return Err(value_error(format!(
            "weights length mismatch: expected {n}, got {}",
            weights.len()
        )));
    }
    validate_finite(weights, "weights")?;
    validate_non_negative(weights, "weights")?;
    if weights.iter().all(|&weight| weight == 0.0) {
        return Err(value_error(
            "weights must contain at least one positive value",
        ));
    }
    Ok(())
}

#[inline]
fn case_weight(weights: Option<&[f64]>, index: usize) -> f64 {
    weights.map_or(1.0, |w| w[index])
}

fn validate_net_survival_inputs(
    time: &[f64],
    status: &[i32],
    expected_survival: &[f64],
    weights: Option<&[f64]>,
) -> PyResult<()> {
    let n = time.len();
    if n == 0 || status.len() != n || expected_survival.len() != n {
        return Err(value_error(
            "All input arrays must have same non-zero length",
        ));
    }
    validate_finite(time, "time")?;
    validate_non_negative(time, "time")?;
    validate_binary_i32(status, "status")?;
    validate_expected_survival(expected_survival)?;
    validate_weights(weights, n)
}

fn validate_crude_probability_inputs(
    time: &[f64],
    status: &[i32],
    expected_survival: &[f64],
    cause: &[i32],
    time_points: &[f64],
) -> PyResult<()> {
    let n = time.len();
    if n == 0 || status.len() != n || expected_survival.len() != n || cause.len() != n {
        return Err(value_error(
            "All subject-level input arrays must have same non-zero length",
        ));
    }
    validate_finite(time, "time")?;
    validate_non_negative(time, "time")?;
    validate_binary_i32(status, "status")?;
    validate_expected_survival(expected_survival)?;
    validate_finite(time_points, "time_points")?;
    validate_non_negative(time_points, "time_points")?;
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum NetSurvivalMethod {
    EdererI,
    EdererII,
    Hakulinen,
    Pohar_Perme,
}

#[cfg(feature = "python")]
#[pymethods]
impl NetSurvivalMethod {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "edereri" | "ederer_i" | "ederer1" => Ok(NetSurvivalMethod::EdererI),
            "edererii" | "ederer_ii" | "ederer2" => Ok(NetSurvivalMethod::EdererII),
            "hakulinen" => Ok(NetSurvivalMethod::Hakulinen),
            "pohar_perme" | "poharperme" | "pp" => Ok(NetSurvivalMethod::Pohar_Perme),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown net survival method",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct NetSurvivalResult {
    #[pyo3(get)]
    pub time_points: Vec<f64>,
    #[pyo3(get)]
    pub net_survival: Vec<f64>,
    #[pyo3(get)]
    pub net_survival_se: Vec<f64>,
    #[pyo3(get)]
    pub net_survival_lower: Vec<f64>,
    #[pyo3(get)]
    pub net_survival_upper: Vec<f64>,
    #[pyo3(get)]
    pub cumulative_excess_hazard: Vec<f64>,
    #[pyo3(get)]
    pub n_at_risk: Vec<usize>,
    #[pyo3(get)]
    pub n_events: Vec<usize>,
    #[pyo3(get)]
    pub method: String,
}

#[pyfunction]
#[pyo3(signature = (
    time,
    status,
    expected_survival,
    method=NetSurvivalMethod::Pohar_Perme,
    weights=None
))]
pub fn net_survival(
    time: Vec<f64>,
    status: Vec<i32>,
    expected_survival: Vec<f64>,
    method: NetSurvivalMethod,
    weights: Option<Vec<f64>>,
) -> PyResult<NetSurvivalResult> {
    let weights_ref = weights.as_deref();
    validate_net_survival_inputs(&time, &status, &expected_survival, weights_ref)?;

    let mut unique_times: Vec<f64> = time.clone();
    unique_times.sort_by(f64::total_cmp);
    unique_times.dedup();

    match method {
        NetSurvivalMethod::Pohar_Perme => pohar_perme_estimator(
            &time,
            &status,
            &expected_survival,
            weights_ref,
            &unique_times,
        ),
        NetSurvivalMethod::EdererII => ederer_ii_estimator(
            &time,
            &status,
            &expected_survival,
            weights_ref,
            &unique_times,
        ),
        NetSurvivalMethod::EdererI => ederer_i_estimator(
            &time,
            &status,
            &expected_survival,
            weights_ref,
            &unique_times,
        ),
        NetSurvivalMethod::Hakulinen => hakulinen_estimator(
            &time,
            &status,
            &expected_survival,
            weights_ref,
            &unique_times,
        ),
    }
}

fn pohar_perme_estimator(
    time: &[f64],
    status: &[i32],
    expected_survival: &[f64],
    weights: Option<&[f64]>,
    unique_times: &[f64],
) -> PyResult<NetSurvivalResult> {
    let n = time.len();

    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

    let mut net_survival = Vec::with_capacity(unique_times.len());
    let mut net_survival_se = Vec::with_capacity(unique_times.len());
    let mut cumulative_excess_hazard = Vec::with_capacity(unique_times.len());
    let mut n_at_risk = Vec::with_capacity(unique_times.len());
    let mut n_events = Vec::with_capacity(unique_times.len());

    let mut net_surv = 1.0;
    let mut cum_excess_haz = 0.0;
    let mut var_term = 0.0;

    let mut time_idx = 0;
    let mut at_risk_set: Vec<usize> = (0..n).collect();

    for &t in unique_times {
        let mut d_weighted = 0.0;
        let mut at_risk_weighted = 0.0;
        let mut events_at_t = 0;

        for &i in &at_risk_set {
            if time[i] >= t {
                let w_i = case_weight(weights, i) / expected_survival[i].max(1e-10);
                at_risk_weighted += w_i;
            }
        }

        while time_idx < n && time[indices[time_idx]] <= t {
            let idx = indices[time_idx];
            if status[idx] == 1 && (time[idx] - t).abs() < 1e-10 {
                let w_i = case_weight(weights, idx) / expected_survival[idx].max(1e-10);
                d_weighted += w_i;
                events_at_t += 1;
            }
            time_idx += 1;
        }

        if at_risk_weighted > 0.0 {
            let excess_hazard = d_weighted / at_risk_weighted;
            net_surv *= 1.0 - excess_hazard;
            cum_excess_haz += excess_hazard;

            if excess_hazard < 1.0 {
                var_term += excess_hazard / (1.0 - excess_hazard) / at_risk_weighted;
            }
        }

        net_survival.push(net_surv.max(0.0));
        cumulative_excess_hazard.push(cum_excess_haz);
        net_survival_se.push((net_surv * net_surv * var_term).sqrt());
        n_at_risk.push(at_risk_set.len());
        n_events.push(events_at_t);

        at_risk_set.retain(|&i| time[i] > t);
    }

    let (net_survival_lower, net_survival_upper) =
        clamped_normal_ci_bounds_95(&net_survival, &net_survival_se, 0.0, 1.0);

    Ok(NetSurvivalResult {
        time_points: unique_times.to_vec(),
        net_survival,
        net_survival_se,
        net_survival_lower,
        net_survival_upper,
        cumulative_excess_hazard,
        n_at_risk,
        n_events,
        method: "Pohar-Perme".to_string(),
    })
}

fn ederer_ii_estimator(
    time: &[f64],
    status: &[i32],
    expected_survival: &[f64],
    weights: Option<&[f64]>,
    unique_times: &[f64],
) -> PyResult<NetSurvivalResult> {
    let n = time.len();

    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

    let mut net_survival = Vec::with_capacity(unique_times.len());
    let mut net_survival_se = Vec::with_capacity(unique_times.len());
    let mut cumulative_excess_hazard = Vec::with_capacity(unique_times.len());
    let mut n_at_risk = Vec::with_capacity(unique_times.len());
    let mut n_events = Vec::with_capacity(unique_times.len());

    let mut obs_surv = 1.0;
    let mut time_idx = 0;
    let mut at_risk = n;
    let mut var_term = 0.0;

    for &t in unique_times.iter() {
        let mut d = 0;

        while time_idx < n && time[indices[time_idx]] <= t {
            let idx = indices[time_idx];
            if status[idx] == 1 {
                d += 1;
            }
            time_idx += 1;
        }

        if at_risk > 0 && d > 0 {
            let hazard = d as f64 / at_risk as f64;
            obs_surv *= 1.0 - hazard;
            var_term += hazard / (1.0 - hazard) / at_risk as f64;
        }

        let mut weighted_expected_survival = 0.0;
        let mut total_weight = 0.0;
        for i in 0..n {
            if time[i] >= t {
                let weight = case_weight(weights, i);
                weighted_expected_survival += expected_survival[i] * weight;
                total_weight += weight;
            }
        }
        let exp_surv_at_t = weighted_expected_survival / total_weight.max(1e-10);

        let net_surv = if exp_surv_at_t > 0.0 {
            obs_surv / exp_surv_at_t
        } else {
            obs_surv
        };

        let excess_haz = if net_surv > 0.0 { -net_surv.ln() } else { 0.0 };

        net_survival.push(net_surv.clamp(0.0, 2.0));
        cumulative_excess_hazard.push(excess_haz);
        net_survival_se.push((net_surv * net_surv * var_term).sqrt());
        n_at_risk.push(at_risk);
        n_events.push(d);

        at_risk -= d;
    }

    let (net_survival_lower, net_survival_upper) =
        clamped_normal_ci_bounds_95(&net_survival, &net_survival_se, 0.0, 1.0);

    Ok(NetSurvivalResult {
        time_points: unique_times.to_vec(),
        net_survival,
        net_survival_se,
        net_survival_lower,
        net_survival_upper,
        cumulative_excess_hazard,
        n_at_risk,
        n_events,
        method: "Ederer II".to_string(),
    })
}

fn ederer_i_estimator(
    time: &[f64],
    status: &[i32],
    expected_survival: &[f64],
    weights: Option<&[f64]>,
    unique_times: &[f64],
) -> PyResult<NetSurvivalResult> {
    let n = time.len();

    let mut weighted_expected_survival = 0.0;
    let mut total_weight = 0.0;
    for (idx, &expected) in expected_survival.iter().enumerate() {
        let weight = case_weight(weights, idx);
        weighted_expected_survival += expected * weight;
        total_weight += weight;
    }
    let initial_exp_surv = weighted_expected_survival / total_weight.max(1e-10);

    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

    let mut net_survival = Vec::with_capacity(unique_times.len());
    let mut net_survival_se = Vec::with_capacity(unique_times.len());
    let mut cumulative_excess_hazard = Vec::with_capacity(unique_times.len());
    let mut n_at_risk = Vec::with_capacity(unique_times.len());
    let mut n_events = Vec::with_capacity(unique_times.len());

    let mut obs_surv = 1.0;
    let mut time_idx = 0;
    let mut at_risk = n;
    let mut var_term = 0.0;

    for &t in unique_times {
        let mut d = 0;

        while time_idx < n && time[indices[time_idx]] <= t {
            let idx = indices[time_idx];
            if status[idx] == 1 {
                d += 1;
            }
            time_idx += 1;
        }

        if at_risk > 0 && d > 0 {
            let hazard = d as f64 / at_risk as f64;
            obs_surv *= 1.0 - hazard;
            var_term += hazard / (1.0 - hazard) / at_risk as f64;
        }

        let net_surv = if initial_exp_surv > 0.0 {
            obs_surv / initial_exp_surv
        } else {
            obs_surv
        };

        let excess_haz = if net_surv > 0.0 { -net_surv.ln() } else { 0.0 };

        net_survival.push(net_surv.clamp(0.0, 2.0));
        cumulative_excess_hazard.push(excess_haz);
        net_survival_se.push((net_surv * net_surv * var_term).sqrt());
        n_at_risk.push(at_risk);
        n_events.push(d);

        at_risk -= d;
    }

    let (net_survival_lower, net_survival_upper) =
        clamped_normal_ci_bounds_95(&net_survival, &net_survival_se, 0.0, 1.0);

    Ok(NetSurvivalResult {
        time_points: unique_times.to_vec(),
        net_survival,
        net_survival_se,
        net_survival_lower,
        net_survival_upper,
        cumulative_excess_hazard,
        n_at_risk,
        n_events,
        method: "Ederer I".to_string(),
    })
}

fn hakulinen_estimator(
    time: &[f64],
    status: &[i32],
    expected_survival: &[f64],
    weights: Option<&[f64]>,
    unique_times: &[f64],
) -> PyResult<NetSurvivalResult> {
    ederer_ii_estimator(time, status, expected_survival, weights, unique_times).map(|mut result| {
        result.method = "Hakulinen".to_string();
        result
    })
}

#[pyfunction]
pub fn crude_probability_of_death(
    time: Vec<f64>,
    status: Vec<i32>,
    _expected_survival: Vec<f64>,
    cause: Vec<i32>,
    time_points: Vec<f64>,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = time.len();
    validate_crude_probability_inputs(&time, &status, &_expected_survival, &cause, &time_points)?;

    let mut crude_cancer = Vec::with_capacity(time_points.len());
    let mut crude_other = Vec::with_capacity(time_points.len());

    for &t in &time_points {
        let mut cancer_deaths = 0.0;
        let mut other_deaths = 0.0;
        let mut total = 0.0;

        for i in 0..n {
            if time[i] <= t && status[i] == 1 {
                if cause[i] == 1 {
                    cancer_deaths += 1.0;
                } else {
                    other_deaths += 1.0;
                }
            }
            total += 1.0;
        }

        crude_cancer.push(cancer_deaths / total);
        crude_other.push(other_deaths / total);
    }

    Ok((time_points, crude_cancer, crude_other))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::common::initialize_python;

    fn assert_close_slice(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }

    fn assert_net_survival_close(actual: &NetSurvivalResult, expected: &NetSurvivalResult) {
        assert_eq!(actual.time_points, expected.time_points);
        assert_eq!(actual.n_at_risk, expected.n_at_risk);
        assert_eq!(actual.n_events, expected.n_events);
        assert_eq!(actual.method, expected.method);
        assert_close_slice(&actual.net_survival, &expected.net_survival);
        assert_close_slice(&actual.net_survival_se, &expected.net_survival_se);
        assert_close_slice(&actual.net_survival_lower, &expected.net_survival_lower);
        assert_close_slice(&actual.net_survival_upper, &expected.net_survival_upper);
        assert_close_slice(
            &actual.cumulative_excess_hazard,
            &expected.cumulative_excess_hazard,
        );
    }

    #[test]
    fn test_pohar_perme_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let status = vec![1, 0, 1, 0, 1];
        let expected_survival = vec![0.98, 0.96, 0.94, 0.92, 0.90];

        let result = net_survival(
            time,
            status,
            expected_survival,
            NetSurvivalMethod::Pohar_Perme,
            None,
        )
        .unwrap();

        assert!(!result.time_points.is_empty());
        assert!(result.net_survival.iter().all(|&s| s >= 0.0));
    }

    #[test]
    fn net_survival_unweighted_matches_unit_weights() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let status = vec![1, 0, 1, 0, 1];
        let expected_survival = vec![0.98, 0.96, 0.94, 0.92, 0.90];
        let weights = vec![1.0; time.len()];
        let methods = [
            NetSurvivalMethod::Pohar_Perme,
            NetSurvivalMethod::EdererI,
            NetSurvivalMethod::EdererII,
            NetSurvivalMethod::Hakulinen,
        ];

        for method in methods {
            let unweighted = net_survival(
                time.clone(),
                status.clone(),
                expected_survival.clone(),
                method,
                None,
            )
            .unwrap();
            let weighted = net_survival(
                time.clone(),
                status.clone(),
                expected_survival.clone(),
                method,
                Some(weights.clone()),
            )
            .unwrap();

            assert_net_survival_close(&unweighted, &weighted);
        }
    }

    #[test]
    fn net_survival_validates_public_inputs() {
        initialize_python();

        assert!(
            net_survival(vec![], vec![], vec![], NetSurvivalMethod::Pohar_Perme, None,)
                .expect_err("empty input should fail")
                .to_string()
                .contains("same non-zero length")
        );

        assert!(
            net_survival(
                vec![1.0],
                vec![1, 0],
                vec![0.9],
                NetSurvivalMethod::Pohar_Perme,
                None,
            )
            .expect_err("status length mismatch should fail")
            .to_string()
            .contains("same non-zero length")
        );

        assert!(
            net_survival(
                vec![f64::INFINITY],
                vec![1],
                vec![0.9],
                NetSurvivalMethod::Pohar_Perme,
                None,
            )
            .expect_err("non-finite time should fail")
            .to_string()
            .contains("time contains non-finite")
        );

        assert!(
            net_survival(
                vec![1.0],
                vec![2],
                vec![0.9],
                NetSurvivalMethod::Pohar_Perme,
                None,
            )
            .expect_err("non-binary status should fail")
            .to_string()
            .contains("status must contain only 0/1")
        );

        assert!(
            net_survival(
                vec![1.0],
                vec![1],
                vec![0.0],
                NetSurvivalMethod::Pohar_Perme,
                None,
            )
            .expect_err("zero expected survival should fail")
            .to_string()
            .contains("expected_survival")
        );

        assert!(
            net_survival(
                vec![1.0],
                vec![1],
                vec![0.9],
                NetSurvivalMethod::Pohar_Perme,
                Some(vec![0.0]),
            )
            .expect_err("all-zero weights should fail")
            .to_string()
            .contains("at least one positive")
        );
    }

    #[test]
    fn crude_probability_validates_public_inputs() {
        initialize_python();

        assert!(
            crude_probability_of_death(vec![], vec![], vec![], vec![], vec![1.0])
                .expect_err("empty inputs should fail")
                .to_string()
                .contains("same non-zero length")
        );

        assert!(
            crude_probability_of_death(vec![1.0], vec![1], vec![0.9], vec![], vec![1.0])
                .expect_err("cause length mismatch should fail")
                .to_string()
                .contains("same non-zero length")
        );

        assert!(
            crude_probability_of_death(vec![1.0], vec![2], vec![0.9], vec![1], vec![1.0])
                .expect_err("non-binary status should fail")
                .to_string()
                .contains("status must contain only 0/1")
        );

        assert!(
            crude_probability_of_death(vec![1.0], vec![1], vec![1.2], vec![1], vec![1.0])
                .expect_err("invalid expected survival should fail")
                .to_string()
                .contains("expected_survival")
        );

        assert!(
            crude_probability_of_death(vec![1.0], vec![1], vec![0.9], vec![1], vec![f64::NAN])
                .expect_err("non-finite time point should fail")
                .to_string()
                .contains("time_points contains non-finite")
        );
    }
}
