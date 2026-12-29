use crate::constants::{
    IPCW_SURVIVAL_FLOOR, TIME_EPSILON, clamped_normal_ci_95, normal_ci_95, same_time,
};
use crate::internal::fenwick::FenwickTree;
use crate::internal::statistical::normal_sf;
#[cfg(test)]
use crate::internal::statistical::{compute_censoring_km, km_step_prob_at};
use crate::internal::validation::{
    validate_binary_i32, validate_finite, validate_no_nan, validate_non_empty,
    validate_non_negative,
};
use crate::scoring::f64_total_key;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::fmt;

#[inline]
fn at_or_before_tau(time: f64, tau: f64) -> bool {
    time <= tau || same_time(time, tau)
}

#[inline]
fn after_event_time(candidate: f64, event_time: f64) -> bool {
    candidate > event_time && !same_time(candidate, event_time)
}

struct FenwickU32 {
    tree: Vec<u32>,
    total: u32,
}

impl FenwickU32 {
    #[inline]
    fn new(size: usize) -> Self {
        Self {
            tree: vec![0u32; size + 1],
            total: 0,
        }
    }

    #[inline]
    fn update(&mut self, index: usize, value: u32) {
        let mut idx = index + 1;
        let len = self.tree.len();
        self.total += value;
        while idx < len {
            self.tree[idx] += value;
            idx += idx & idx.wrapping_neg();
        }
    }

    #[inline]
    fn prefix_sum(&self, index: usize) -> u32 {
        let mut sum = 0u32;
        let mut idx = (index + 1).min(self.tree.len() - 1);
        while idx > 0 {
            sum += self.tree[idx];
            idx -= idx & idx.wrapping_neg();
        }
        sum
    }

    #[inline]
    fn total(&self) -> u32 {
        self.total
    }
}

/// Sort `0..n` ascending by `time`, compute censoring KM and per-subject IPCW event weights
/// in ONE pass (eliminating a duplicate sort and all `n` binary searches in `km_step_prob_at`).
fn uno_sorted_subjects_and_weights(
    time: &[f64],
    status: &[i32],
    tau: f64,
) -> (Vec<(f64, usize)>, Vec<f64>) {
    let n = time.len();
    let mut keys: Vec<(u64, usize)> = (0..n).map(|i| (f64_total_key(time[i]), i)).collect();
    if n >= 16_384 {
        keys.par_sort_unstable();
    } else {
        keys.sort_unstable();
    }
    let subjects_asc: Vec<(f64, usize)> = keys.into_iter().map(|(_, i)| (time[i], i)).collect();

    let mut unique_times = Vec::new();
    let mut km_values = Vec::new();
    let mut cum_surv = 1.0;
    let mut at_risk = n;
    let mut i = 0;
    while i < n {
        let current_time = subjects_asc[i].0;
        let mut censored_count = 0;
        let mut total_at_time = 0;
        while i < n && (subjects_asc[i].0 - current_time).abs() < TIME_EPSILON {
            if status[subjects_asc[i].1] == 0 {
                censored_count += 1;
            }
            total_at_time += 1;
            i += 1;
        }
        if censored_count > 0 && at_risk > 0 {
            cum_surv *= 1.0 - censored_count as f64 / at_risk as f64;
        }
        unique_times.push(current_time);
        km_values.push(cum_surv);
        at_risk -= total_at_time;
    }

    let mut event_weights = vec![0.0; n];
    let mut cursor = 0usize;
    let m = unique_times.len();
    for &(t, idx) in &subjects_asc {
        while cursor < m && unique_times[cursor] <= t {
            cursor += 1;
        }
        if status[idx] == 1 && at_or_before_tau(t, tau) {
            let g = if cursor == 0 {
                1.0
            } else {
                km_values[cursor - 1]
            }
            .max(IPCW_SURVIVAL_FLOOR);
            event_weights[idx] = 1.0 / (g * g);
        }
    }
    (subjects_asc, event_weights)
}

/// Assign dense 0..n_ranks ranks to `risk_score` in one sort + one linear scan
/// (zero dedup copy, zero `n` binary searches).
fn uno_dense_risk_ranks(risk_score: &[f64]) -> (usize, Vec<usize>) {
    let n = risk_score.len();
    if n == 0 {
        return (0, Vec::new());
    }
    let mut pairs: Vec<(u64, usize)> = (0..n).map(|i| (f64_total_key(risk_score[i]), i)).collect();
    if n >= 16_384 {
        pairs.par_sort_unstable();
    } else {
        pairs.sort_unstable();
    }
    let mut ranks = vec![0usize; n];
    let mut rank = 0usize;
    let mut prev_val = risk_score[pairs[0].1];
    ranks[pairs[0].1] = 0;
    for &(_, idx) in &pairs[1..] {
        let v = risk_score[idx];
        if v != prev_val {
            rank += 1;
            prev_val = v;
        }
        ranks[idx] = rank;
    }
    (rank + 1, ranks)
}

#[inline]
fn uno_rank_counts_fast(tree: &FenwickTree, at_rank: &[f64], rank: usize) -> (f64, f64, f64) {
    let below = if rank == 0 {
        0.0
    } else {
        tree.prefix_sum(rank - 1)
    };
    let tied = at_rank[rank];
    let higher = tree.total() - below - tied;
    (below, tied, higher)
}

fn validate_uno_time_status(time: &[f64], status: &[i32]) -> PyResult<()> {
    validate_non_empty(time, "time")?;
    validate_no_nan(time, "time")?;
    validate_finite(time, "time")?;
    validate_non_negative(time, "time")?;
    validate_binary_i32(status, "status")?;
    Ok(())
}

fn validate_uno_risk_score(risk_score: &[f64], field: &'static str) -> PyResult<()> {
    validate_no_nan(risk_score, field)?;
    validate_finite(risk_score, field)?;
    Ok(())
}

fn validate_uno_tau(tau: Option<f64>) -> PyResult<()> {
    if let Some(value) = tau {
        if !value.is_finite() {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "tau must be finite",
            ));
        }
        if value < 0.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "tau must be non-negative",
            ));
        }
    }
    Ok(())
}

include!("uno.rs");
include!("comparison.rs");
include!("decomposition.rs");
include!("gonen_heller.rs");
include!("tests.rs");
