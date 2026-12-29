use super::kaplan_meier;
use crate::data_prep::aeq_times;
use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::dist::pchisq;
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatVec, IntVec};
use crate::internal::validation::{validate_binary_i32, validate_finite, validate_length};
use crate::surv_analysis::{RmeanOption, survmean};
use pyo3::prelude::*;

#[doc = " A hazard changepoint retained by the search."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object, get_all)]
pub struct ChangepointInfo {
    pub time: f64,
    pub hazard_before: f64,
    pub hazard_after: f64,
    pub likelihood_ratio: f64,
    pub p_value: f64,
}

#[doc = " The chosen horizon and the restricted mean survival time up to it."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object, get_all)]
pub struct RMSTOptimalThresholdResult {
    pub optimal_tau: f64,
    pub max_followup: f64,
    pub changepoints: Vec<ChangepointInfo>,
    pub rmean: f64,
    pub se_rmean: f64,
}

fn restricted_mean(time: &[f64], status: &[i32], tau: f64) -> SurvivalResult<(f64, f64)> {
    let km = kaplan_meier(time, status, None, 0.95)?;
    let table = survmean(&km, 1.0, RmeanOption::At(tau))?;
    Ok((
        table.rmean.as_ref().map_or(f64::NAN, |v| v[0]),
        table.se_rmean.as_ref().map_or(f64::NAN, |v| v[0]),
    ))
}

/// Prefix-sum index over sorted observation times and event times so any interval's
/// exposure, event count, hazard, and piecewise-exponential log-likelihood are O(log n).
struct ExposureIndex {
    all_times: Vec<f64>,
    pref_time: Vec<f64>,
    event_times: Vec<f64>,
}

impl ExposureIndex {
    fn new(time: &[f64], status: &[i32]) -> Self {
        let n = time.len();
        let mut all_times = time.to_vec();
        all_times.sort_unstable_by(f64::total_cmp);
        let mut pref_time = Vec::with_capacity(n + 1);
        let mut acc = 0.0;
        pref_time.push(0.0);
        for &t in &all_times {
            acc += t;
            pref_time.push(acc);
        }
        let mut event_times: Vec<f64> = time
            .iter()
            .zip(status)
            .filter_map(|(&t, &s)| (s == 1).then_some(t))
            .collect();
        event_times.sort_unstable_by(f64::total_cmp);
        Self {
            all_times,
            pref_time,
            event_times,
        }
    }

    #[inline]
    fn interval_stats(&self, t_start: f64, t_end: f64) -> (f64, f64) {
        if t_end <= t_start {
            return (0.0, 0.0);
        }
        let n = self.all_times.len();
        let ev_lo = self.event_times.partition_point(|&t| t <= t_start);
        let ev_hi = if t_end.is_infinite() {
            self.event_times.len()
        } else {
            self.event_times.partition_point(|&t| t <= t_end)
        };
        let n_events = (ev_hi - ev_lo) as f64;

        let lo = self.all_times.partition_point(|&t| t <= t_start);
        let hi = if t_end.is_infinite() {
            n
        } else {
            self.all_times.partition_point(|&t| t <= t_end)
        };
        let mut exposure = (self.pref_time[hi] - self.pref_time[lo]) - (hi - lo) as f64 * t_start;
        if hi < n {
            exposure += (n - hi) as f64 * (t_end - t_start);
        }
        (n_events, exposure.max(0.0))
    }

    #[inline]
    fn interval_loglik(&self, t_start: f64, t_end: f64) -> f64 {
        let (n_events, exposure) = self.interval_stats(t_start, t_end);
        if exposure > 0.0 && n_events > 0.0 {
            let lambda = n_events / exposure;
            n_events * lambda.ln() - lambda * exposure
        } else {
            0.0
        }
    }

    #[inline]
    fn interval_hazard(&self, t_start: f64, t_end: f64) -> f64 {
        let (n_events, exposure) = self.interval_stats(t_start, t_end);
        if exposure > 0.0 {
            n_events / exposure
        } else {
            0.0
        }
    }
}

pub fn rmst_optimal_threshold(
    time: &[f64],
    status: &[i32],
    alpha: f64,
    min_events_per_interval: usize,
) -> SurvivalResult<RMSTOptimalThresholdResult> {
    let n = time.len();
    if n == 0 {
        return Err(SurvivalError::invalid_input(
            "No (non-missing) observations",
        ));
    }
    validate_length(n, status.len(), "status")?;
    validate_finite(time, "time")?;
    validate_binary_i32(status, "status")?;
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(SurvivalError::invalid_input(
            "alpha must be greater than 0 and less than 1",
        ));
    }
    if min_events_per_interval < 2 {
        return Err(SurvivalError::invalid_input(
            "min_events_per_interval must be at least 2",
        ));
    }
    let time = aeq_times(time);
    let time = time.as_slice();
    let idx = ExposureIndex::new(time, status);
    let max_followup = idx.all_times.last().copied().unwrap_or(0.0).max(0.0);
    if idx.event_times.is_empty() {
        let (rmean, se_rmean) = restricted_mean(time, status, max_followup)?;
        return Ok(RMSTOptimalThresholdResult {
            optimal_tau: max_followup,
            max_followup,
            changepoints: vec![],
            rmean,
            se_rmean,
        });
    }

    // O(n) single run-length scan over sorted event_times (replaces O(n^2) tie counting).
    let min_events = min_events_per_interval;
    let total_events = idx.event_times.len();
    let mut candidate_changepoints: Vec<f64> = Vec::new();
    let mut pos = 0usize;
    while pos < total_events {
        let t = idx.event_times[pos];
        let mut end = pos + 1;
        while end < total_events && idx.event_times[end] == t {
            end += 1;
        }
        let cumulative_events = end;
        let events_after = total_events - cumulative_events;
        if cumulative_events >= min_events && events_after >= min_events {
            candidate_changepoints.push(t);
        }
        pos = end;
    }
    if candidate_changepoints.is_empty() {
        let (rmean, se_rmean) = restricted_mean(time, status, max_followup)?;
        return Ok(RMSTOptimalThresholdResult {
            optimal_tau: max_followup,
            max_followup,
            changepoints: vec![],
            rmean,
            se_rmean,
        });
    }

    let total_exposure = idx.pref_time[n];
    let null_likelihood = if total_exposure > 0.0 {
        let lambda = total_events as f64 / total_exposure;
        total_events as f64 * lambda.ln() - lambda * total_exposure
    } else {
        0.0
    };

    // O(k log n) screening using O(log n) prefix-sum interval likelihoods.
    let mut significant_changepoints: Vec<(f64, f64, f64)> = Vec::new();
    for &cp in &candidate_changepoints {
        let alt_likelihood = idx.interval_loglik(0.0, cp) + idx.interval_loglik(cp, f64::INFINITY);
        let lr_stat = 2.0 * (alt_likelihood - null_likelihood);
        if lr_stat > 0.0 {
            let p_value = pchisq(lr_stat, 1.0, false, false);
            if p_value < alpha {
                significant_changepoints.push((cp, lr_stat, p_value));
            }
        }
    }

    // Backward elimination in O(k^2 log n) instead of O(k^3 * n):
    // removing changepoint i only merges intervals (b_i, cp_i] and (cp_i, b_{i+2}] into (b_i, b_{i+2}].
    let mut selected_changepoints: Vec<f64> = significant_changepoints
        .iter()
        .map(|&(cp, _, _)| cp)
        .collect();
    if selected_changepoints.len() > 1 {
        let m = selected_changepoints.len();
        let mut seg_ll = Vec::with_capacity(m + 1);
        seg_ll.push(idx.interval_loglik(0.0, selected_changepoints[0]));
        for w in selected_changepoints.windows(2) {
            seg_ll.push(idx.interval_loglik(w[0], w[1]));
        }
        seg_ll.push(idx.interval_loglik(selected_changepoints[m - 1], f64::INFINITY));

        while selected_changepoints.len() > 1 {
            let cur_m = selected_changepoints.len();
            let mut min_lr_drop = f64::INFINITY;
            let mut worst_idx = 0;
            let mut worst_merged_ll = 0.0;
            for i in 0..cur_m {
                let left = if i == 0 {
                    0.0
                } else {
                    selected_changepoints[i - 1]
                };
                let right = if i + 1 == cur_m {
                    f64::INFINITY
                } else {
                    selected_changepoints[i + 1]
                };
                let merged_ll = idx.interval_loglik(left, right);
                let lr_drop = 2.0 * ((seg_ll[i] + seg_ll[i + 1]) - merged_ll);
                if lr_drop < min_lr_drop {
                    min_lr_drop = lr_drop;
                    worst_idx = i;
                    worst_merged_ll = merged_ll;
                }
            }
            let p_value_drop = pchisq(min_lr_drop, 1.0, false, false);
            if p_value_drop >= alpha {
                selected_changepoints.remove(worst_idx);
                seg_ll[worst_idx] = worst_merged_ll;
                seg_ll.remove(worst_idx + 1);
            } else {
                break;
            }
        }
    }

    let mut changepoint_info: Vec<ChangepointInfo> =
        Vec::with_capacity(selected_changepoints.len());
    let mut boundaries: Vec<f64> = Vec::with_capacity(selected_changepoints.len() + 2);
    boundaries.push(0.0);
    boundaries.extend(selected_changepoints.iter().copied());
    boundaries.push(f64::INFINITY);
    for (i, &cp) in selected_changepoints.iter().enumerate() {
        let hazard_before = idx.interval_hazard(boundaries[i], cp);
        let hazard_after = idx.interval_hazard(cp, boundaries[i + 2]);
        let (lr_stat, p_val) = significant_changepoints
            .iter()
            .find(|&&(c, _, _)| c == cp)
            .map(|&(_, lr, p)| (lr, p))
            .unwrap_or((0.0, 1.0));
        changepoint_info.push(ChangepointInfo {
            time: cp,
            hazard_before,
            hazard_after,
            likelihood_ratio: lr_stat,
            p_value: p_val,
        });
    }
    let optimal_tau = if selected_changepoints.is_empty() {
        max_followup
    } else {
        selected_changepoints[selected_changepoints.len() - 1]
    };
    let (rmean, se_rmean) = restricted_mean(time, status, optimal_tau)?;
    Ok(RMSTOptimalThresholdResult {
        optimal_tau,
        max_followup,
        changepoints: changepoint_info,
        rmean,
        se_rmean,
    })
}

#[cfg(feature = "python")]
#[pyfunction(name = "rmst_optimal_threshold")]
#[pyo3(signature = (time, status, alpha=0.05, min_events_per_interval=5))]
pub(crate) fn rmst_optimal_threshold_py(
    py: Python<'_>,
    time: FloatVec,
    status: IntVec,
    alpha: f64,
    min_events_per_interval: usize,
) -> PyResult<RMSTOptimalThresholdResult> {
    Ok(py.detach(|| rmst_optimal_threshold(&time, &status, alpha, min_events_per_interval))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn piecewise_exponential_likelihood_prefers_a_real_changepoint() {
        let time = [
            1.0, 1.5, 2.0, 2.5, 3.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 21.0,
        ];
        let status = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0];
        let idx = ExposureIndex::new(&time, &status);
        let null = idx.interval_loglik(0.0, f64::INFINITY);
        let split = idx.interval_loglik(0.0, 3.0) + idx.interval_loglik(3.0, f64::INFINITY);
        assert!(split > null);
        assert!(idx.interval_hazard(0.0, 3.0) > 0.0);
    }

    #[test]
    fn threshold_search_returns_a_restricted_mean() {
        let time = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let status = [1, 1, 1, 1, 0, 1, 1, 0, 1, 1];
        let result = rmst_optimal_threshold(&time, &status, 0.05, 2).unwrap();
        assert_eq!(result.max_followup, 10.0);
        assert!(result.optimal_tau > 0.0 && result.optimal_tau <= 10.0);
        assert!(result.rmean > 0.0 && result.rmean <= result.optimal_tau);
        assert!(result.se_rmean >= 0.0);
        assert!(rmst_optimal_threshold(&[], &[], 0.05, 2).is_err());
        assert!(rmst_optimal_threshold(&time, &status, 0.05, 1).is_err());
    }

    #[test]
    fn no_events_use_the_maximum_follow_up() {
        let result = rmst_optimal_threshold(&[1.0, 2.0, 3.0], &[0, 0, 0], 0.05, 2).unwrap();
        assert_eq!(result.optimal_tau, 3.0);
        assert!((result.rmean - 3.0).abs() < 1e-12);
        assert!(result.changepoints.is_empty());
    }

    #[test]
    fn negative_times_do_not_underflow_interval_stats() {
        let time = [-10.0, -9.0, -8.0, -7.0, -6.0, -5.0];
        let status = [1; 6];
        let idx = ExposureIndex::new(&time, &status);
        assert_eq!(idx.interval_stats(0.0, -9.0), (0.0, 0.0));
        assert_eq!(idx.interval_stats(-5.0, -5.0), (0.0, 0.0));
        let result = rmst_optimal_threshold(&time, &status, 0.05, 2).unwrap();
        assert_eq!(result.max_followup, 0.0);
        assert!(result.optimal_tau.is_finite());
    }
}
