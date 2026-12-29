use pyo3::prelude::*;
use rayon::prelude::*;

use crate::constants::{exp_ci_95, normal_ci_95};

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct TargetTrialResult {
    #[pyo3(get)]
    pub hazard_ratio: f64,
    #[pyo3(get)]
    pub hr_ci_lower: f64,
    #[pyo3(get)]
    pub hr_ci_upper: f64,
    #[pyo3(get)]
    pub risk_difference: f64,
    #[pyo3(get)]
    pub rd_ci_lower: f64,
    #[pyo3(get)]
    pub rd_ci_upper: f64,
    #[pyo3(get)]
    pub survival_treated: Vec<f64>,
    #[pyo3(get)]
    pub survival_control: Vec<f64>,
    #[pyo3(get)]
    pub time_points: Vec<f64>,
    #[pyo3(get)]
    pub n_eligible: usize,
    #[pyo3(get)]
    pub n_treated: usize,
    #[pyo3(get)]
    pub n_control: usize,
    #[pyo3(get)]
    pub n_clones: usize,
    #[pyo3(get)]
    pub weights: Vec<f64>,
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct TrialEmulationConfig {
    #[pyo3(get, set)]
    pub grace_period: f64,
    #[pyo3(get, set)]
    pub max_followup: f64,
    #[pyo3(get, set)]
    pub clone_censor_weighting: bool,
    #[pyo3(get, set)]
    pub stabilized_weights: bool,
    #[pyo3(get, set)]
    pub trim_weights: f64,
    #[pyo3(get, set)]
    pub n_bootstrap: usize,
}

#[pymethods]
impl TrialEmulationConfig {
    #[new]
    #[pyo3(signature = (grace_period=0.0, max_followup=None, clone_censor_weighting=true, stabilized_weights=true, trim_weights=0.01, n_bootstrap=200))]
    pub fn new(
        grace_period: f64,
        max_followup: Option<f64>,
        clone_censor_weighting: bool,
        stabilized_weights: bool,
        trim_weights: f64,
        n_bootstrap: usize,
    ) -> Self {
        TrialEmulationConfig {
            grace_period,
            max_followup: max_followup.unwrap_or(f64::INFINITY),
            clone_censor_weighting,
            stabilized_weights,
            trim_weights,
            n_bootstrap,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ClonedObservation {
    followup_time: f64,
    weight: f64,
    clone_type: i32,
    event: i32,
    censored_by_protocol: bool,
}

#[inline]
fn create_clone_pair(
    obs_time: f64,
    obs_status: i32,
    treatment_time: Option<f64>,
    config: &TrialEmulationConfig,
) -> (ClonedObservation, ClonedObservation) {
    let treated_clone = ClonedObservation {
        followup_time: match treatment_time {
            Some(t_time) if t_time <= config.grace_period => {
                (obs_time - t_time).min(config.max_followup)
            }
            Some(t_time) => t_time.min(config.max_followup),
            None => obs_time.min(config.max_followup),
        },
        weight: 1.0,
        clone_type: 1,
        event: match treatment_time {
            Some(t_time) if t_time <= config.grace_period => obs_status,
            Some(_) => 0,
            None => 0,
        },
        censored_by_protocol: treatment_time
            .map(|t| t > config.grace_period)
            .unwrap_or(true),
    };

    let control_clone = ClonedObservation {
        followup_time: match treatment_time {
            Some(t_time) => t_time.min(obs_time).min(config.max_followup),
            None => obs_time.min(config.max_followup),
        },
        weight: 1.0,
        clone_type: 0,
        event: match treatment_time {
            Some(t_time) if t_time >= obs_time => obs_status,
            Some(_) => 0,
            None => obs_status,
        },
        censored_by_protocol: treatment_time.map(|t| t < obs_time).unwrap_or(false),
    };

    (treated_clone, control_clone)
}

fn compute_censoring_weights(clones: &mut [ClonedObservation], config: &TrialEmulationConfig) {
    if !config.clone_censor_weighting || !clones.iter().any(|c| c.censored_by_protocol) {
        return;
    }

    let proto_weight = 1.0 / config.trim_weights.max(0.1);
    for clone in clones.iter_mut() {
        if clone.censored_by_protocol {
            clone.weight = proto_weight;
        }
    }

    if config.stabilized_weights {
        let total_weight: f64 = clones.iter().map(|c| c.weight).sum();
        let scale = clones.len() as f64 / total_weight;
        for clone in clones.iter_mut() {
            clone.weight *= scale;
        }
    }
}

/// Computes weighted Kaplan-Meier curves for both treated (arm=1) and control (arm=0)
/// in a single linear pass over clones already sorted descending by `followup_time`.
fn weighted_km_both_from_sorted_desc(
    sorted_desc: &[ClonedObservation],
    time_points: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let m = time_points.len();
    let mut at_risk_t = 0.0;
    let mut at_risk_c = 0.0;
    let mut has_t = false;
    let mut has_c = false;

    for c in sorted_desc {
        if c.clone_type == 1 {
            at_risk_t += c.weight;
            has_t = true;
        } else {
            at_risk_c += c.weight;
            has_c = true;
        }
    }

    let mut surv_t = Vec::with_capacity(m);
    let mut surv_c = Vec::with_capacity(m);
    let mut cum_t = 1.0;
    let mut cum_c = 1.0;

    // Reverse iteration walks `followup_time` (and thus `(followup_time * 1e6) as i64`) ascending.
    let len = sorted_desc.len();
    let mut rev_idx = 0usize;

    for &tp in time_points {
        let t_key = (tp * 1e6) as i64;
        while rev_idx < len {
            let key = (sorted_desc[len - 1 - rev_idx].followup_time * 1e6) as i64;
            if key > t_key {
                break;
            }
            let mut d_t = 0.0;
            let mut n_t = 0.0;
            let mut d_c = 0.0;
            let mut n_c = 0.0;
            while rev_idx < len {
                let c = &sorted_desc[len - 1 - rev_idx];
                if (c.followup_time * 1e6) as i64 != key {
                    break;
                }
                if c.clone_type == 1 {
                    n_t += c.weight;
                    if c.event == 1 {
                        d_t += c.weight;
                    }
                } else {
                    n_c += c.weight;
                    if c.event == 1 {
                        d_c += c.weight;
                    }
                }
                rev_idx += 1;
            }
            if n_t > 0.0 {
                if at_risk_t > 0.0 {
                    cum_t *= 1.0 - d_t / at_risk_t;
                }
                at_risk_t -= n_t;
            }
            if n_c > 0.0 {
                if at_risk_c > 0.0 {
                    cum_c *= 1.0 - d_c / at_risk_c;
                }
                at_risk_c -= n_c;
            }
        }
        surv_t.push(if has_t { cum_t } else { 1.0 });
        surv_c.push(if has_c { cum_c } else { 1.0 });
    }

    (surv_t, surv_c)
}

fn estimate_hazard_ratio_sorted_desc(sorted_desc: &[ClonedObservation]) -> f64 {
    // Precompute cumulative treated/control risk-set weights for event rows only.
    let mut event_terms: Vec<(f64, f64, f64, f64)> = Vec::new();
    let mut r1 = 0.0;
    let mut r0 = 0.0;

    for c in sorted_desc {
        if c.clone_type == 1 {
            r1 += c.weight;
        } else {
            r0 += c.weight;
        }
        if c.event == 1 {
            event_terms.push((r1, r0, c.weight, c.clone_type as f64));
        }
    }

    if event_terms.is_empty() {
        return 1.0;
    }

    let mut beta = 0.0_f64;
    for _ in 0..50 {
        let exp_beta = beta.exp();
        let mut gradient = 0.0;
        let mut hessian = 0.0;

        for &(er1, er0, w, trt) in &event_terms {
            let w1 = exp_beta * er1;
            let risk_sum = w1 + er0;
            if risk_sum > 0.0 {
                let trt_bar = w1 / risk_sum;
                gradient += w * (trt - trt_bar);
                hessian += w * trt_bar * (1.0 - trt_bar);
            }
        }

        if hessian.abs() > crate::constants::DIVISION_FLOOR {
            let step = gradient / hessian;
            beta += step;
            if step.abs() < 1e-12 {
                break;
            }
        } else {
            break;
        }
    }

    beta.exp()
}

#[pyfunction]
#[pyo3(signature = (time, status, treatment_time, x_baseline, x_censoring, n_obs, n_vars_baseline, n_vars_censoring, config))]
pub fn target_trial_emulation(
    time: Vec<f64>,
    status: Vec<i32>,
    treatment_time: Vec<Option<f64>>,
    x_baseline: Vec<f64>,
    x_censoring: Vec<f64>,
    n_obs: usize,
    n_vars_baseline: usize,
    n_vars_censoring: usize,
    config: &TrialEmulationConfig,
) -> PyResult<TargetTrialResult> {
    if time.len() != n_obs || status.len() != n_obs || treatment_time.len() != n_obs {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Input arrays must have length n_obs",
        ));
    }

    let _ = (&x_baseline, &x_censoring, n_vars_baseline, n_vars_censoring);
    let config = config.clone();

    Ok(crate::causal::detach_gil(move || {
        target_trial_emulation_core(&time, &status, &treatment_time, n_obs, &config)
    }))
}

fn target_trial_emulation_core(
    time: &[f64],
    status: &[i32],
    treatment_time: &[Option<f64>],
    n_obs: usize,
    config: &TrialEmulationConfig,
) -> TargetTrialResult {
    let base_pairs: Vec<(ClonedObservation, ClonedObservation)> = (0..n_obs)
        .map(|i| create_clone_pair(time[i], status[i], treatment_time[i], config))
        .collect();

    let mut all_clones = Vec::with_capacity(2 * n_obs);
    for &(t_clone, c_clone) in &base_pairs {
        all_clones.push(t_clone);
        all_clones.push(c_clone);
    }

    compute_censoring_weights(&mut all_clones, config);

    let n_clones = all_clones.len();
    let n_treated = n_obs;
    let n_control = n_obs;
    let weights: Vec<f64> = all_clones.iter().map(|c| c.weight).collect();

    let max_time = all_clones
        .iter()
        .map(|c| c.followup_time)
        .fold(0.0, f64::max);
    let time_points: Vec<f64> = (0..100)
        .map(|i| max_time * (i as f64 + 1.0) / 100.0)
        .collect();

    all_clones.sort_by(|a, b| b.followup_time.total_cmp(&a.followup_time));

    let (survival_treated, survival_control) =
        weighted_km_both_from_sorted_desc(&all_clones, &time_points);

    let tau = max_time;
    let rmst_treated = compute_rmst(&time_points, &survival_treated, tau);
    let rmst_control = compute_rmst(&time_points, &survival_control, tau);
    let risk_difference = rmst_treated - rmst_control;

    let hazard_ratio = estimate_hazard_ratio_sorted_desc(&all_clones);

    let (hr_se, rd_se) = bootstrap_standard_errors(&base_pairs, config);

    let (hr_ci_lower, hr_ci_upper) = exp_ci_95(hazard_ratio.ln(), hr_se);
    let (rd_ci_lower, rd_ci_upper) = normal_ci_95(risk_difference, rd_se);

    TargetTrialResult {
        hazard_ratio,
        hr_ci_lower,
        hr_ci_upper,
        risk_difference,
        rd_ci_lower,
        rd_ci_upper,
        survival_treated,
        survival_control,
        time_points,
        n_eligible: n_obs,
        n_treated,
        n_control,
        n_clones,
        weights,
    }
}

fn compute_rmst(time_points: &[f64], survival: &[f64], tau: f64) -> f64 {
    if time_points.is_empty() {
        return 0.0;
    }

    let mut rmst = 0.0;
    let mut prev_time = 0.0;
    let mut prev_surv = 1.0;

    for (&t, &s) in time_points.iter().zip(survival.iter()) {
        if t > tau {
            rmst += prev_surv * (tau - prev_time);
            break;
        }
        rmst += prev_surv * (t - prev_time);
        prev_time = t;
        prev_surv = s;
    }

    rmst
}

fn bootstrap_standard_errors(
    base_pairs: &[(ClonedObservation, ClonedObservation)],
    config: &TrialEmulationConfig,
) -> (f64, f64) {
    let n_obs = base_pairs.len();
    if n_obs == 0 || config.n_bootstrap < 2 {
        return (0.5, 0.5);
    }

    let run_boot = |b: usize| -> Option<(f64, f64)> {
        let mut rng = crate::internal::rng::Rng::with_seed(b as u64 + 54321);
        let mut boot_clones = Vec::with_capacity(2 * n_obs);
        let mut max_time = 0.0_f64;

        for _ in 0..n_obs {
            let i = rng.usize(0..n_obs);
            let (t_clone, c_clone) = base_pairs[i];
            max_time = max_time
                .max(t_clone.followup_time)
                .max(c_clone.followup_time);
            boot_clones.push(t_clone);
            boot_clones.push(c_clone);
        }

        if boot_clones.is_empty() {
            return None;
        }

        boot_clones.sort_by(|a, b| b.followup_time.total_cmp(&a.followup_time));

        let hr = estimate_hazard_ratio_sorted_desc(&boot_clones);

        let time_points: [f64; 50] = std::array::from_fn(|i| max_time * (i as f64 + 1.0) / 50.0);

        let (surv_t, surv_c) = weighted_km_both_from_sorted_desc(&boot_clones, &time_points);

        let rmst_t = compute_rmst(&time_points, &surv_t, max_time);
        let rmst_c = compute_rmst(&time_points, &surv_c, max_time);
        let rd = rmst_t - rmst_c;

        Some((hr.ln(), rd))
    };

    let results: Vec<(f64, f64)> = if config.n_bootstrap >= 8 && config.n_bootstrap * n_obs >= 2048
    {
        (0..config.n_bootstrap)
            .into_par_iter()
            .filter_map(run_boot)
            .collect()
    } else {
        (0..config.n_bootstrap).filter_map(run_boot).collect()
    };

    if results.len() < 2 {
        return (0.5, 0.5);
    }

    let mean_log_hr = results.iter().map(|(h, _)| h).sum::<f64>() / results.len() as f64;
    let mean_rd = results.iter().map(|(_, r)| r).sum::<f64>() / results.len() as f64;

    let var_log_hr = results
        .iter()
        .map(|(h, _)| (h - mean_log_hr).powi(2))
        .sum::<f64>()
        / (results.len() - 1) as f64;
    let var_rd = results
        .iter()
        .map(|(_, r)| (r - mean_rd).powi(2))
        .sum::<f64>()
        / (results.len() - 1) as f64;

    (var_log_hr.sqrt(), var_rd.sqrt())
}

#[pyfunction]
#[pyo3(signature = (enrollment_times, treatment_times, event_times, event_status, x_baseline, n_obs, n_vars, trial_starts))]
pub fn sequential_trial_emulation(
    enrollment_times: Vec<f64>,
    treatment_times: Vec<Option<f64>>,
    event_times: Vec<f64>,
    event_status: Vec<i32>,
    x_baseline: Vec<f64>,
    n_obs: usize,
    n_vars: usize,
    trial_starts: Vec<f64>,
) -> PyResult<Vec<TargetTrialResult>> {
    let _ = (&x_baseline, n_vars);
    Ok(crate::causal::detach_gil(move || {
        let mut results = Vec::new();
        let config = TrialEmulationConfig::new(0.0, None, true, true, 0.01, 50);

        for &trial_start in &trial_starts {
            let eligible: Vec<usize> = (0..n_obs)
                .filter(|&i| {
                    enrollment_times[i] <= trial_start
                        && event_times[i] > trial_start
                        && treatment_times[i].map(|t| t >= trial_start).unwrap_or(true)
                })
                .collect();

            if eligible.len() < 10 {
                continue;
            }

            let time: Vec<f64> = eligible
                .iter()
                .map(|&i| event_times[i] - trial_start)
                .collect();
            let status: Vec<i32> = eligible.iter().map(|&i| event_status[i]).collect();
            let treatment_time: Vec<Option<f64>> = eligible
                .iter()
                .map(|&i| treatment_times[i].map(|t| t - trial_start))
                .collect();

            results.push(target_trial_emulation_core(
                &time,
                &status,
                &treatment_time,
                eligible.len(),
                &config,
            ));
        }

        results
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_target_trial_basic() {
        let time = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let status = vec![1, 0, 1, 0, 1, 0];
        let treatment_time = vec![Some(5.0), None, Some(10.0), None, Some(2.0), None];
        let x_baseline = vec![0.5, 0.3, 0.7, 0.2, 0.8, 0.4];

        let config = TrialEmulationConfig::new(7.0, Some(100.0), false, true, 0.01, 10);

        let result = target_trial_emulation(
            time,
            status,
            treatment_time,
            x_baseline.clone(),
            x_baseline,
            6,
            1,
            1,
            &config,
        )
        .unwrap();

        assert!(result.n_clones > 0);
        assert!(result.hazard_ratio > 0.0);
    }

    #[test]
    fn test_target_trial_dimension_mismatch() {
        let time = vec![10.0, 20.0, 30.0];
        let status = vec![1, 0, 1, 0];
        let treatment_time = vec![Some(5.0), None, Some(10.0)];
        let x_baseline = vec![0.5, 0.3, 0.7];

        let config = TrialEmulationConfig::new(0.0, None, false, true, 0.01, 10);

        let result = target_trial_emulation(
            time,
            status,
            treatment_time,
            x_baseline.clone(),
            x_baseline,
            3,
            1,
            1,
            &config,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_target_trial_output_properties() {
        let time = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
        let status = vec![1, 0, 1, 0, 1, 0, 1, 0];
        let treatment_time = vec![
            Some(5.0),
            None,
            Some(10.0),
            None,
            Some(2.0),
            None,
            Some(8.0),
            None,
        ];
        let x_baseline = vec![0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.1];

        let config = TrialEmulationConfig::new(7.0, Some(100.0), false, true, 0.01, 10);

        let result = target_trial_emulation(
            time,
            status,
            treatment_time,
            x_baseline.clone(),
            x_baseline,
            8,
            1,
            1,
            &config,
        )
        .unwrap();

        assert_eq!(result.n_eligible, 8);
        assert_eq!(result.n_clones, result.n_treated + result.n_control);
        assert!(result.hazard_ratio > 0.0);
        assert!(result.hr_ci_lower > 0.0);
        assert!(result.hr_ci_upper > 0.0);
        assert!(result.hr_ci_lower <= result.hazard_ratio);
        assert!(result.hr_ci_upper >= result.hazard_ratio);
        assert!(result.rd_ci_lower <= result.risk_difference);
        assert!(result.rd_ci_upper >= result.risk_difference);
        assert_eq!(result.survival_treated.len(), 100);
        assert_eq!(result.survival_control.len(), 100);
        assert_eq!(result.time_points.len(), 100);
    }

    #[test]
    fn test_target_trial_no_treatment() {
        let time = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let status = vec![1, 0, 1, 0, 1, 0];
        let treatment_time = vec![None, None, None, None, None, None];
        let x_baseline = vec![0.5, 0.3, 0.7, 0.2, 0.8, 0.4];

        let config = TrialEmulationConfig::new(0.0, None, false, true, 0.01, 10);

        let result = target_trial_emulation(
            time,
            status,
            treatment_time,
            x_baseline.clone(),
            x_baseline,
            6,
            1,
            1,
            &config,
        )
        .unwrap();

        assert!(result.n_clones > 0);
    }

    #[test]
    fn test_target_trial_config_infinity_followup() {
        let config = TrialEmulationConfig::new(0.0, None, true, true, 0.01, 200);
        assert!(config.max_followup.is_infinite());
    }

    #[test]
    fn test_target_trial_with_clone_censoring() {
        let time = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let status = vec![1, 0, 1, 0, 1, 0];
        let treatment_time = vec![Some(5.0), None, Some(10.0), None, Some(2.0), None];
        let x_baseline = vec![0.5, 0.3, 0.7, 0.2, 0.8, 0.4];

        let config_with = TrialEmulationConfig::new(7.0, Some(100.0), true, true, 0.01, 10);
        let config_without = TrialEmulationConfig::new(7.0, Some(100.0), false, true, 0.01, 10);

        let result_with = target_trial_emulation(
            time.clone(),
            status.clone(),
            treatment_time.clone(),
            x_baseline.clone(),
            x_baseline.clone(),
            6,
            1,
            1,
            &config_with,
        )
        .unwrap();

        let result_without = target_trial_emulation(
            time,
            status,
            treatment_time,
            x_baseline.clone(),
            x_baseline,
            6,
            1,
            1,
            &config_without,
        )
        .unwrap();

        assert_eq!(result_with.n_clones, result_without.n_clones);
    }

    #[test]
    fn test_rmst_empty_input() {
        let rmst = compute_rmst(&[], &[], 5.0);
        assert_eq!(rmst, 0.0);
    }
}
