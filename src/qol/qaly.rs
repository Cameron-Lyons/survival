use crate::qol::detach_if_python;
use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct QALYResult {
    #[pyo3(get)]
    pub qaly: f64,
    #[pyo3(get)]
    pub life_years: f64,
    #[pyo3(get)]
    pub mean_utility: f64,
    #[pyo3(get)]
    pub qaly_by_period: Vec<f64>,
    #[pyo3(get)]
    pub discounted_qaly: f64,
    #[pyo3(get)]
    pub qaly_se: f64,
    #[pyo3(get)]
    pub qaly_ci_lower: f64,
    #[pyo3(get)]
    pub qaly_ci_upper: f64,
}

struct PrecomputedQalyGrid {
    unique_times: Vec<f64>,
    period_dts: Vec<f64>,
    period_utilities: Vec<f64>,
    period_qaly_weights: Vec<f64>,
    period_discount_factors: Vec<f64>,
}

impl PrecomputedQalyGrid {
    fn new(utility_values: &[f64], utility_times: &[f64], discount_rate: f64, tau: f64) -> Self {
        let mut times = Vec::with_capacity(utility_times.len() + 2);
        times.extend_from_slice(utility_times);
        times.push(0.0);
        times.push(tau);
        times.sort_by(f64::total_cmp);
        times.dedup();
        times.retain(|&t| t <= tau);

        let get_utility = |t: f64| -> f64 {
            for (i, &ut) in utility_times.iter().enumerate().rev() {
                if t >= ut && i < utility_values.len() {
                    return utility_values[i];
                }
            }
            utility_values.first().copied().unwrap_or(1.0)
        };

        let n_periods = times.len().saturating_sub(1);
        let mut period_dts = Vec::with_capacity(n_periods);
        let mut period_utilities = Vec::with_capacity(n_periods);
        let mut period_qaly_weights = Vec::with_capacity(n_periods);
        let mut period_discount_factors = Vec::with_capacity(n_periods);

        let base = 1.0 + discount_rate;
        for i in 1..times.len() {
            let t0 = times[i - 1];
            let t1 = times[i];
            let dt = t1 - t0;
            let utility = get_utility(t0);
            let mid_time = (t0 + t1) * 0.5;
            period_dts.push(dt);
            period_utilities.push(utility);
            period_qaly_weights.push(0.5 * utility * dt);
            period_discount_factors.push(base.powf(-mid_time));
        }

        Self {
            unique_times: times,
            period_dts,
            period_utilities,
            period_qaly_weights,
            period_discount_factors,
        }
    }

    fn compute_full(&self, survival_km: &[f64]) -> (f64, f64, f64, Vec<f64>) {
        let n_periods = self.period_dts.len();
        let mut total_qaly = 0.0;
        let mut total_ly = 0.0;
        let mut total_discounted_qaly = 0.0;
        let mut qaly_by_period = Vec::with_capacity(n_periods);

        for p in 0..n_periods {
            let avg_surv = (survival_km[p] + survival_km[p + 1]) * 0.5;
            let dt = self.period_dts[p];
            let period_ly = avg_surv * dt;
            let period_qaly = period_ly * self.period_utilities[p];
            total_qaly += period_qaly;
            total_ly += period_ly;
            total_discounted_qaly += period_qaly * self.period_discount_factors[p];
            qaly_by_period.push(period_qaly);
        }

        (total_qaly, total_ly, total_discounted_qaly, qaly_by_period)
    }
}

struct PreSortedCohort {
    n: usize,
    sorted_status: Vec<i32>,
    orig_to_rank: Vec<usize>,
    eval_ends: Vec<usize>,
    has_mixed_status_ties: bool,
}

impl PreSortedCohort {
    fn new(time: &[f64], status: &[i32], unique_times: &[f64]) -> Self {
        let n = time.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

        let mut sorted_times = Vec::with_capacity(n);
        let mut sorted_status = Vec::with_capacity(n);
        let mut orig_to_rank = vec![0usize; n];
        for (rank, &orig_idx) in order.iter().enumerate() {
            sorted_times.push(time[orig_idx]);
            sorted_status.push(status[orig_idx]);
            orig_to_rank[orig_idx] = rank;
        }

        // Check whether any tied time has both event (1) and non-event (!= 1), or if any NaN
        // is present (NaN requires the per-bootstrap fallback path so bootstrap samples that
        // omit -NaN still advance normally and we never stall on `NaN == NaN`).
        let mut has_mixed_status_ties = false;
        let mut i = 0;
        while i < n {
            let t = sorted_times[i];
            if t.is_nan() {
                has_mixed_status_ties = true;
                i += 1;
                continue;
            }
            let mut has_event = false;
            let mut has_non_event = false;
            while i < n && sorted_times[i] == t {
                if sorted_status[i] == 1 {
                    has_event = true;
                } else {
                    has_non_event = true;
                }
                i += 1;
            }
            if has_event && has_non_event {
                has_mixed_status_ties = true;
                break;
            }
        }

        let mut eval_ends = Vec::with_capacity(unique_times.len());
        let mut r = 0usize;
        for &ut in unique_times {
            while r < n && sorted_times[r] <= ut {
                r += 1;
            }
            eval_ends.push(r);
        }

        Self {
            n,
            sorted_status,
            orig_to_rank,
            eval_ends,
            has_mixed_status_ties,
        }
    }

    fn km_on_full(&self) -> Vec<f64> {
        let mut survival = Vec::with_capacity(self.eval_ends.len());
        let mut cum_surv = 1.0;
        let mut at_risk = self.n;
        let mut r = 0usize;

        for &end in &self.eval_ends {
            while r < end {
                if self.sorted_status[r] == 1 && at_risk > 0 {
                    cum_surv *= 1.0 - 1.0 / at_risk as f64;
                }
                at_risk = at_risk.saturating_sub(1);
                r += 1;
            }
            survival.push(cum_surv);
        }
        survival
    }

    /// O(n) exact bootstrap QALY without sorting when no tied time has mixed 0/1 status.
    #[inline]
    fn bootstrap_qaly_fast(
        &self,
        grid: &PrecomputedQalyGrid,
        rng: &mut crate::internal::rng::Rng,
        counts: &mut [usize],
    ) -> f64 {
        let n = self.n;
        if grid.period_qaly_weights.is_empty() {
            for _ in 0..n {
                let _ = rng.usize(0..n);
            }
            return 0.0;
        }
        if n == 0 {
            return grid.period_qaly_weights.iter().map(|&w| 2.0 * w).sum();
        }

        for _ in 0..n {
            let rank = self.orig_to_rank[rng.usize(0..n)];
            counts[rank] += 1;
        }

        let mut cum_surv = 1.0;
        let mut at_risk = n;
        let mut r = 0usize;
        let mut prev_s = 1.0;
        let mut total_qaly = 0.0;

        for (step, &end) in self.eval_ends.iter().enumerate() {
            while r < end {
                let c = counts[r];
                if c > 0 {
                    counts[r] = 0;
                    if self.sorted_status[r] == 1 && at_risk > 0 {
                        cum_surv *= (at_risk - c) as f64 / at_risk as f64;
                    }
                    at_risk -= c;
                }
                r += 1;
            }
            if step > 0 {
                total_qaly += (prev_s + cum_surv) * grid.period_qaly_weights[step - 1];
            }
            prev_s = cum_surv;
        }
        counts[r..n].fill(0);

        total_qaly
    }

    /// Exact fallback preserving draw order within mixed-status ties using precomputed grid.
    fn bootstrap_qaly_with_ties(
        time: &[f64],
        status: &[i32],
        grid: &PrecomputedQalyGrid,
        rng: &mut crate::internal::rng::Rng,
        boot_pairs: &mut Vec<(f64, i32)>,
    ) -> f64 {
        let n = time.len();
        boot_pairs.clear();
        for _ in 0..n {
            let idx = rng.usize(0..n);
            boot_pairs.push((time[idx], status[idx]));
        }
        if grid.period_qaly_weights.is_empty() {
            return 0.0;
        }
        boot_pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut cum_surv = 1.0;
        let mut at_risk = n;
        let mut idx = 0usize;
        let mut prev_s = 1.0;
        let mut total_qaly = 0.0;

        for (step, &ut) in grid.unique_times.iter().enumerate() {
            while idx < n && boot_pairs[idx].0 <= ut {
                if boot_pairs[idx].1 == 1 && at_risk > 0 {
                    cum_surv *= 1.0 - 1.0 / at_risk as f64;
                }
                at_risk = at_risk.saturating_sub(1);
                idx += 1;
            }
            if step > 0 {
                total_qaly += (prev_s + cum_surv) * grid.period_qaly_weights[step - 1];
            }
            prev_s = cum_surv;
        }

        total_qaly
    }
}

enum BootstrapScratch {
    Fast(Vec<usize>),
    Ties(Vec<(f64, i32)>),
}

impl PreSortedCohort {
    fn new_scratch(&self) -> BootstrapScratch {
        if !self.has_mixed_status_ties {
            BootstrapScratch::Fast(vec![0usize; self.n])
        } else {
            BootstrapScratch::Ties(Vec::with_capacity(self.n))
        }
    }

    #[inline]
    fn bootstrap_qaly(
        &self,
        time: &[f64],
        status: &[i32],
        grid: &PrecomputedQalyGrid,
        rng: &mut crate::internal::rng::Rng,
        scratch: &mut BootstrapScratch,
    ) -> f64 {
        match scratch {
            BootstrapScratch::Fast(counts) => self.bootstrap_qaly_fast(grid, rng, counts),
            BootstrapScratch::Ties(pairs) => {
                Self::bootstrap_qaly_with_ties(time, status, grid, rng, pairs)
            }
        }
    }
}

fn map_bootstraps<S, Init, F>(n_bootstrap: usize, use_parallel: bool, init: Init, f: F) -> Vec<f64>
where
    Init: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize) -> f64 + Sync + Send,
{
    if use_parallel {
        (0..n_bootstrap).into_par_iter().map_init(init, f).collect()
    } else {
        let mut s = init();
        (0..n_bootstrap).map(|b| f(&mut s, b)).collect()
    }
}

fn bootstrap_qaly_ci_precomputed(
    time: &[f64],
    status: &[i32],
    cohort: &PreSortedCohort,
    grid: &PrecomputedQalyGrid,
    n_bootstrap: usize,
) -> (f64, f64, f64) {
    if n_bootstrap < 2 {
        return (0.0, 0.0, 0.0);
    }

    let use_parallel = n_bootstrap >= 32 && n_bootstrap.saturating_mul(cohort.n) >= 50_000;
    let mut qalys = map_bootstraps(
        n_bootstrap,
        use_parallel,
        || cohort.new_scratch(),
        |scratch, b| {
            let mut rng = crate::internal::rng::Rng::with_seed(b as u64 + 98765);
            cohort.bootstrap_qaly(time, status, grid, &mut rng, scratch)
        },
    );

    let mean = qalys.iter().sum::<f64>() / qalys.len() as f64;
    let var = qalys
        .iter()
        .map(|&q| {
            let d = q - mean;
            d * d
        })
        .sum::<f64>()
        / (qalys.len() - 1) as f64;
    let se = var.sqrt();

    qalys.sort_unstable_by(f64::total_cmp);

    let ci_lower = qalys[(qalys.len() as f64 * 0.025) as usize];
    let ci_upper = qalys[(qalys.len() as f64 * 0.975) as usize];

    (se, ci_lower, ci_upper)
}

fn qaly_calculation_slice(
    time: &[f64],
    status: &[i32],
    utility_values: &[f64],
    utility_times: &[f64],
    discount_rate: f64,
    horizon: Option<f64>,
) -> QALYResult {
    let tau = horizon.unwrap_or_else(|| time.iter().copied().fold(0.0, f64::max));
    let grid = PrecomputedQalyGrid::new(utility_values, utility_times, discount_rate, tau);
    let cohort = PreSortedCohort::new(time, status, &grid.unique_times);
    let survival_km = cohort.km_on_full();
    let (total_qaly, total_ly, total_discounted_qaly, qaly_by_period) =
        grid.compute_full(&survival_km);

    let mean_utility = if total_ly > 0.0 {
        total_qaly / total_ly
    } else {
        0.0
    };

    let (qaly_se, qaly_ci_lower, qaly_ci_upper) =
        bootstrap_qaly_ci_precomputed(time, status, &cohort, &grid, 500);

    QALYResult {
        qaly: total_qaly,
        life_years: total_ly,
        mean_utility,
        qaly_by_period,
        discounted_qaly: total_discounted_qaly,
        qaly_se,
        qaly_ci_lower,
        qaly_ci_upper,
    }
}

#[pyfunction]
#[pyo3(signature = (
    time,
    status,
    utility_values,
    utility_times,
    discount_rate=0.03,
    horizon=None
))]
pub fn qaly_calculation(
    time: Vec<f64>,
    status: Vec<i32>,
    utility_values: Vec<f64>,
    utility_times: Vec<f64>,
    discount_rate: f64,
    horizon: Option<f64>,
) -> PyResult<QALYResult> {
    let n = time.len();
    if status.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and status must have same length",
        ));
    }

    Ok(detach_if_python(move || {
        qaly_calculation_slice(
            &time,
            &status,
            &utility_values,
            &utility_times,
            discount_rate,
            horizon,
        )
    }))
}

#[pyfunction]
#[pyo3(signature = (
    time_treated,
    status_treated,
    utility_treated,
    time_control,
    status_control,
    utility_control,
    utility_times,
    discount_rate=0.03,
    horizon=None,
    n_bootstrap=1000
))]
pub fn qaly_comparison(
    time_treated: Vec<f64>,
    status_treated: Vec<i32>,
    utility_treated: Vec<f64>,
    time_control: Vec<f64>,
    status_control: Vec<i32>,
    utility_control: Vec<f64>,
    utility_times: Vec<f64>,
    discount_rate: f64,
    horizon: Option<f64>,
    n_bootstrap: usize,
) -> PyResult<(QALYResult, QALYResult, f64, f64, f64)> {
    if status_treated.len() != time_treated.len() || status_control.len() != time_control.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and status must have same length",
        ));
    }

    Ok(detach_if_python(move || {
        let result_treated = qaly_calculation_slice(
            &time_treated,
            &status_treated,
            &utility_treated,
            &utility_times,
            discount_rate,
            horizon,
        );
        let result_control = qaly_calculation_slice(
            &time_control,
            &status_control,
            &utility_control,
            &utility_times,
            discount_rate,
            horizon,
        );

        let qaly_diff = result_treated.qaly - result_control.qaly;

        if n_bootstrap == 0 {
            return (
                result_treated,
                result_control,
                qaly_diff,
                qaly_diff,
                qaly_diff,
            );
        }

        let tau = horizon.unwrap_or_else(|| {
            time_treated
                .iter()
                .chain(time_control.iter())
                .copied()
                .fold(0.0, f64::max)
        });

        let grid_t = PrecomputedQalyGrid::new(&utility_treated, &utility_times, discount_rate, tau);
        let grid_c = PrecomputedQalyGrid::new(&utility_control, &utility_times, discount_rate, tau);
        let cohort_t = PreSortedCohort::new(&time_treated, &status_treated, &grid_t.unique_times);
        let cohort_c = PreSortedCohort::new(&time_control, &status_control, &grid_c.unique_times);

        let use_parallel =
            n_bootstrap >= 32 && n_bootstrap.saturating_mul(cohort_t.n + cohort_c.n) >= 50_000;
        let mut boot_diffs = map_bootstraps(
            n_bootstrap,
            use_parallel,
            || (cohort_t.new_scratch(), cohort_c.new_scratch()),
            |(scratch_t, scratch_c), b| {
                let mut rng = crate::internal::rng::Rng::with_seed(b as u64 + 11111);
                let qt = cohort_t.bootstrap_qaly(
                    &time_treated,
                    &status_treated,
                    &grid_t,
                    &mut rng,
                    scratch_t,
                );
                let qc = cohort_c.bootstrap_qaly(
                    &time_control,
                    &status_control,
                    &grid_c,
                    &mut rng,
                    scratch_c,
                );
                qt - qc
            },
        );

        boot_diffs.sort_unstable_by(f64::total_cmp);

        let ci_lower =
            boot_diffs[((boot_diffs.len() as f64 * 0.025) as usize).min(n_bootstrap - 1)];
        let ci_upper =
            boot_diffs[((boot_diffs.len() as f64 * 0.975) as usize).min(n_bootstrap - 1)];

        (
            result_treated,
            result_control,
            qaly_diff,
            ci_lower,
            ci_upper,
        )
    }))
}

#[pyfunction]
pub fn incremental_cost_effectiveness(
    qaly_treated: f64,
    qaly_control: f64,
    cost_treated: f64,
    cost_control: f64,
    wtp_threshold: Option<f64>,
) -> PyResult<(f64, f64, bool)> {
    let delta_qaly = qaly_treated - qaly_control;
    let delta_cost = cost_treated - cost_control;

    let icer = if delta_qaly.abs() > 1e-10 {
        delta_cost / delta_qaly
    } else {
        f64::INFINITY
    };

    let threshold = wtp_threshold.unwrap_or(50000.0);
    let cost_effective = icer <= threshold;

    let nmb = delta_qaly * threshold - delta_cost;

    Ok((icer, nmb, cost_effective))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qaly_basic() {
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let status = vec![1, 0, 1, 0, 1];
        let utility_values = vec![0.8, 0.6];
        let utility_times = vec![0.0, 2.0];

        let result =
            qaly_calculation(time, status, utility_values, utility_times, 0.03, None).unwrap();

        assert!(result.qaly >= 0.0);
        assert!(result.life_years >= 0.0);
        assert!(result.mean_utility >= 0.0 && result.mean_utility <= 1.0);
    }

    #[test]
    fn test_icer() {
        let (icer, _nmb, cost_effective) =
            incremental_cost_effectiveness(10.0, 8.0, 50000.0, 30000.0, Some(50000.0)).unwrap();

        assert_eq!(icer, 10000.0);
        assert!(cost_effective);
    }

    #[test]
    fn qaly_handles_pos_and_neg_nan_times_without_hanging() {
        let util_times = vec![0.0, 1.0, 3.0, 5.0];
        let util_vals = vec![0.9, 0.8, 0.7, 0.6];
        let status = vec![1, 1, 0, 1, 1];
        for nan_val in [f64::NAN, -f64::NAN] {
            let res = qaly_calculation(
                vec![1.0, nan_val, 2.5, 4.0, 6.0],
                status.clone(),
                util_vals.clone(),
                util_times.clone(),
                0.03,
                Some(5.0),
            )
            .unwrap();
            assert!(res.qaly.is_finite() && res.qaly > 0.0);
            assert!(res.qaly_se.is_finite() && res.qaly_ci_lower <= res.qaly_ci_upper);
        }
    }
}
