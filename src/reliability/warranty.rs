use crate::reliability::detach_if_python;
use pyo3::prelude::*;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct WarrantyConfig {
    #[pyo3(get, set)]
    pub warranty_period: f64,
    #[pyo3(get, set)]
    pub cost_per_failure: f64,
    #[pyo3(get, set)]
    pub cost_per_repair: f64,
    #[pyo3(get, set)]
    pub discount_rate: f64,
}

#[pymethods]
impl WarrantyConfig {
    #[new]
    #[pyo3(signature = (
        warranty_period,
        cost_per_failure,
        cost_per_repair=None,
        discount_rate=0.0
    ))]
    pub fn new(
        warranty_period: f64,
        cost_per_failure: f64,
        cost_per_repair: Option<f64>,
        discount_rate: f64,
    ) -> Self {
        Self {
            warranty_period,
            cost_per_failure,
            cost_per_repair: cost_per_repair.unwrap_or(cost_per_failure * 0.5),
            discount_rate,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct WarrantyResult {
    #[pyo3(get)]
    pub expected_failures: f64,
    #[pyo3(get)]
    pub expected_cost: f64,
    #[pyo3(get)]
    pub cost_per_unit: f64,
    #[pyo3(get)]
    pub failure_probability: f64,
    #[pyo3(get)]
    pub time_points: Vec<f64>,
    #[pyo3(get)]
    pub cumulative_failures: Vec<f64>,
    #[pyo3(get)]
    pub cumulative_cost: Vec<f64>,
}

#[pymethods]
impl WarrantyResult {
    fn __repr__(&self) -> String {
        format!(
            "WarrantyResult(E[failures]={:.2}, E[cost]={:.2})",
            self.expected_failures, self.expected_cost
        )
    }
}

fn estimate_survival(time: &[f64], event: &[i32], eval_times: &[f64]) -> Vec<f64> {
    if eval_times.is_empty() {
        return Vec::new();
    }
    if time.is_empty() {
        return vec![1.0; eval_times.len()];
    }

    // NaN observations never satisfy `ti >= ut` or `(ti - ut).abs() < 1e-10`.
    let mut pairs: Vec<(f64, i32)> = time
        .iter()
        .zip(event.iter())
        .filter(|&(&t, _)| !t.is_nan())
        .map(|(&t, &e)| (t, e))
        .collect();

    if pairs.is_empty() {
        return vec![1.0; eval_times.len()];
    }

    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let m = pairs.len();
    let mut km_times: Vec<f64> = Vec::with_capacity(m);
    let mut km_surv: Vec<f64> = Vec::with_capacity(m);

    // Sliding window [ev_lo, ev_hi) of finite entries satisfying (ti - ut).abs() < 1e-10.
    let mut ev_lo = 0usize;
    let mut ev_hi = 0usize;
    let mut window_events = 0usize;
    let mut surv = 1.0f64;

    let mut idx = 0usize;
    while idx < m {
        let ut = pairs[idx].0;
        let first_ge = idx;
        while idx < m && pairs[idx].0 == ut {
            idx += 1;
        }

        if ut.is_finite() {
            while ev_lo < m && !pairs[ev_lo].0.is_finite() {
                ev_lo += 1;
            }
            if ev_hi < ev_lo {
                ev_hi = ev_lo;
                window_events = 0;
            }
            while ev_hi < m && pairs[ev_hi].0.is_finite() && (pairs[ev_hi].0 - ut) < 1e-10 {
                if pairs[ev_hi].1 == 1 {
                    window_events += 1;
                }
                ev_hi += 1;
            }
            while ev_lo < ev_hi && (ut - pairs[ev_lo].0) >= 1e-10 {
                if pairs[ev_lo].1 == 1 {
                    window_events -= 1;
                }
                ev_lo += 1;
            }

            let at_risk = (m - first_ge) as f64;
            if at_risk > 0.0 && window_events > 0 {
                surv *= 1.0 - window_events as f64 / at_risk;
            }
        }

        km_times.push(ut);
        km_surv.push(surv);
    }

    let last_surv = *km_surv.last().unwrap_or(&1.0);
    eval_times
        .iter()
        .map(|&t| {
            if t.is_nan() {
                last_surv
            } else {
                let pos = km_times.partition_point(|&ut| ut <= t);
                if pos == 0 { 1.0 } else { km_surv[pos - 1] }
            }
        })
        .collect()
}

#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    n_units,
    config
))]
pub fn warranty_analysis(
    time: Vec<f64>,
    event: Vec<i32>,
    n_units: usize,
    config: WarrantyConfig,
) -> PyResult<WarrantyResult> {
    let n = time.len();
    if n == 0 || event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and event must have the same non-zero length",
        ));
    }

    Ok(detach_if_python(move || {
        let n_points = 100;
        let time_points: Vec<f64> = (0..=n_points)
            .map(|i| config.warranty_period * i as f64 / n_points as f64)
            .collect();

        let survival = estimate_survival(&time, &event, &time_points);

        let n_units_f = n_units as f64;
        let mut failure_probability = 0.0;
        let mut cumulative_failures = Vec::with_capacity(time_points.len());
        let mut cumulative_cost = Vec::with_capacity(time_points.len());
        let has_discount = config.discount_rate > 0.0;

        for (&t, &s) in time_points.iter().zip(survival.iter()) {
            let p = 1.0 - s;
            failure_probability = p;
            let cf = n_units_f * p;
            cumulative_failures.push(cf);
            let discount = if has_discount {
                (-config.discount_rate * t).exp()
            } else {
                1.0
            };
            cumulative_cost.push(cf * config.cost_per_failure * discount);
        }

        let expected_failures = n_units_f * failure_probability;
        let expected_cost = *cumulative_cost.last().unwrap_or(&0.0);
        let cost_per_unit = expected_cost / n_units_f;

        WarrantyResult {
            expected_failures,
            expected_cost,
            cost_per_unit,
            failure_probability,
            time_points,
            cumulative_failures,
            cumulative_cost,
        }
    }))
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct RenewalResult {
    #[pyo3(get)]
    pub expected_renewals: f64,
    #[pyo3(get)]
    pub renewal_variance: f64,
    #[pyo3(get)]
    pub mtbf: f64,
    #[pyo3(get)]
    pub availability: f64,
    #[pyo3(get)]
    pub time_points: Vec<f64>,
    #[pyo3(get)]
    pub renewal_function: Vec<f64>,
}

#[pymethods]
impl RenewalResult {
    fn __repr__(&self) -> String {
        format!(
            "RenewalResult(E[renewals]={:.2}, MTBF={:.2})",
            self.expected_renewals, self.mtbf
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    failure_times,
    event,
    time_horizon,
    repair_time=None
))]
pub fn renewal_analysis(
    failure_times: Vec<f64>,
    event: Vec<i32>,
    time_horizon: f64,
    repair_time: Option<f64>,
) -> PyResult<RenewalResult> {
    let n = failure_times.len();
    if n == 0 || event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "failure_times and event must have the same non-zero length",
        ));
    }

    Ok(detach_if_python(move || {
        let repair_time = repair_time.unwrap_or(0.0);

        let mut event_count = 0usize;
        let mut event_sum = 0.0f64;
        for (&t, &e) in failure_times.iter().zip(event.iter()) {
            if e == 1 {
                event_sum += t;
                event_count += 1;
            }
        }

        let mtbf = if event_count > 0 {
            event_sum / event_count as f64
        } else {
            time_horizon
        };

        let expected_renewals = if mtbf > 0.0 { time_horizon / mtbf } else { 0.0 };

        let variance: f64 = if event_count > 1 {
            let mean = mtbf;
            let mut ss = 0.0;
            for (&t, &e) in failure_times.iter().zip(event.iter()) {
                if e == 1 {
                    let d = t - mean;
                    ss += d * d;
                }
            }
            ss / (event_count - 1) as f64
        } else {
            mtbf * mtbf
        };

        let renewal_variance = if mtbf > 0.0 {
            (time_horizon / mtbf.powi(3)) * variance
        } else {
            0.0
        };

        let availability = if repair_time > 0.0 {
            mtbf / (mtbf + repair_time)
        } else {
            1.0
        };

        let n_points = 100;
        let time_points: Vec<f64> = (0..=n_points)
            .map(|i| time_horizon * i as f64 / n_points as f64)
            .collect();

        let renewal_function: Vec<f64> = time_points
            .iter()
            .map(|&t| if mtbf > 0.0 { t / mtbf } else { 0.0 })
            .collect();

        RenewalResult {
            expected_renewals,
            renewal_variance,
            mtbf,
            availability,
            time_points,
            renewal_function,
        }
    }))
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ReliabilityGrowthResult {
    #[pyo3(get)]
    pub initial_mtbf: f64,
    #[pyo3(get)]
    pub final_mtbf: f64,
    #[pyo3(get)]
    pub growth_rate: f64,
    #[pyo3(get)]
    pub time_points: Vec<f64>,
    #[pyo3(get)]
    pub mtbf_trajectory: Vec<f64>,
}

#[pymethods]
impl ReliabilityGrowthResult {
    fn __repr__(&self) -> String {
        format!(
            "ReliabilityGrowthResult(MTBF: {:.2} -> {:.2}, rate={:.3})",
            self.initial_mtbf, self.final_mtbf, self.growth_rate
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    failure_times,
    cumulative_time
))]
pub fn reliability_growth(
    failure_times: Vec<f64>,
    cumulative_time: Vec<f64>,
) -> PyResult<ReliabilityGrowthResult> {
    let n = failure_times.len();
    if n < 2 || cumulative_time.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Need at least 2 failure times and matching cumulative times",
        ));
    }

    Ok(detach_if_python(move || {
        let ln_times: Vec<f64> = cumulative_time.iter().map(|&t| t.max(1e-10).ln()).collect();
        let ln_failures: Vec<f64> = (1..=n).map(|i| (i as f64).ln()).collect();

        let mean_x = ln_times.iter().sum::<f64>() / n as f64;
        let mean_y = ln_failures.iter().sum::<f64>() / n as f64;

        let mut num = 0.0;
        let mut denom = 0.0;
        for i in 0..n {
            let dx = ln_times[i] - mean_x;
            num += dx * (ln_failures[i] - mean_y);
            denom += dx * dx;
        }

        let beta = if denom.abs() > 1e-10 {
            num / denom
        } else {
            1.0
        };

        let growth_rate = 1.0 - beta;

        let max_time = cumulative_time
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let initial_mtbf = cumulative_time.first().unwrap_or(&1.0) / 1.0;
        let final_mtbf = max_time / n as f64;

        let n_points = 100;
        let time_points: Vec<f64> = (1..=n_points)
            .map(|i| max_time * i as f64 / n_points as f64)
            .collect();

        let mtbf_trajectory: Vec<f64> = time_points
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let expected_failures = ((i + 1) as f64).max(1.0);
                t / expected_failures
            })
            .collect();

        ReliabilityGrowthResult {
            initial_mtbf,
            final_mtbf,
            growth_rate,
            time_points,
            mtbf_trajectory,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_warranty_analysis() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let event = vec![1, 0, 1, 0, 1];
        let config = WarrantyConfig::new(5.0, 100.0, None, 0.0);

        let result = warranty_analysis(time, event, 1000, config).unwrap();
        assert!(result.expected_failures >= 0.0);
        assert!(result.failure_probability >= 0.0);
        assert!(result.failure_probability <= 1.0);
    }

    #[test]
    fn test_renewal_analysis() {
        let times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let event = vec![1, 1, 1, 1, 1];

        let result = renewal_analysis(times, event, 100.0, Some(0.5)).unwrap();
        assert!(result.mtbf > 0.0);
        assert!(result.expected_renewals > 0.0);
        assert!(result.availability > 0.0);
        assert!(result.availability <= 1.0);
    }

    #[test]
    fn test_reliability_growth() {
        let failure_times = vec![10.0, 25.0, 45.0, 70.0, 100.0];
        let cumulative_time = vec![10.0, 25.0, 45.0, 70.0, 100.0];

        let result = reliability_growth(failure_times, cumulative_time).unwrap();
        assert!(result.final_mtbf > 0.0);
    }
}
