use crate::bayesian::quantiles_two;
use crate::internal::statistical::sample_normal;
use pyo3::prelude::*;

struct SortedCoxData {
    n_active: usize,
    p: usize,
    event_sorted: Vec<i32>,
    /// Column-major covariates sorted descending by `time`, truncated at `n_active`.
    x_col: Vec<f64>,
}

impl SortedCoxData {
    fn new(time: &[f64], event: &[i32], covariates: &[f64], p: usize) -> Self {
        let n = time.len();
        let mut sorted_indices: Vec<usize> = (0..n).collect();
        sorted_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

        let mut last_event = 0usize;
        let mut any_event = false;
        for (pos, &idx) in sorted_indices.iter().enumerate() {
            if event[idx] == 1 {
                last_event = pos;
                any_event = true;
            }
        }
        let n_active = if any_event { last_event + 1 } else { 0 };

        let mut event_sorted = Vec::with_capacity(n_active);
        for &idx in &sorted_indices[..n_active] {
            event_sorted.push(event[idx]);
        }

        let mut x_col = vec![0.0; p * n_active];
        for (pos, &idx) in sorted_indices[..n_active].iter().enumerate() {
            let row = &covariates[idx * p..(idx + 1) * p];
            for j in 0..p {
                x_col[j * n_active + pos] = row[j];
            }
        }

        Self {
            n_active,
            p,
            event_sorted,
            x_col,
        }
    }

    #[inline]
    fn col(&self, j: usize) -> &[f64] {
        &self.x_col[j * self.n_active..(j + 1) * self.n_active]
    }

    #[inline]
    fn grad_hess_single(&self, exp_eta: &[f64], var_idx: usize) -> (f64, f64) {
        let x_j = self.col(var_idx);
        let mut gradient = 0.0;
        let mut hessian = 0.0;
        let mut risk_sum = 0.0;
        let mut weighted_x = 0.0;
        let mut weighted_xx = 0.0;

        for pos in 0..self.n_active {
            let ee = exp_eta[pos];
            let x = x_j[pos];
            risk_sum += ee;
            let wx = ee * x;
            weighted_x += wx;
            weighted_xx += wx * x;

            if self.event_sorted[pos] == 1 && risk_sum > 0.0 {
                let x_bar = weighted_x / risk_sum;
                let xx_bar = weighted_xx / risk_sum;
                gradient += x - x_bar;
                hessian -= xx_bar - x_bar * x_bar;
            }
        }

        (gradient, hessian)
    }

    #[inline]
    fn update_eta(&self, eta_raw: &mut [f64], exp_eta: &mut [f64], var_idx: usize, delta: f64) {
        if delta == 0.0 {
            return;
        }
        let x_j = self.col(var_idx);
        for pos in 0..self.n_active {
            let e = eta_raw[pos] + delta * x_j[pos];
            eta_raw[pos] = e;
            exp_eta[pos] = e.clamp(-500.0, 500.0).exp();
        }
    }

    #[inline]
    fn recompute_eta(&self, beta: &[f64], eta_raw: &mut [f64], exp_eta: &mut [f64]) {
        eta_raw.fill(0.0);
        for (j, &bj) in beta.iter().enumerate().take(self.p) {
            if bj != 0.0 {
                let x_j = self.col(j);
                for pos in 0..self.n_active {
                    eta_raw[pos] += bj * x_j[pos];
                }
            }
        }
        for pos in 0..self.n_active {
            exp_eta[pos] = eta_raw[pos].clamp(-500.0, 500.0).exp();
        }
    }

    #[inline]
    fn loglik_from_eta_and_exp(&self, eta_raw: &[f64], exp_eta: &[f64]) -> f64 {
        let mut log_lik = 0.0;
        let mut risk_sum = 0.0;
        for pos in 0..self.n_active {
            risk_sum += exp_eta[pos];
            if self.event_sorted[pos] == 1 && risk_sum > 0.0 {
                log_lik += eta_raw[pos].clamp(-500.0, 500.0) - risk_sum.ln();
            }
        }
        log_lik
    }

    #[inline]
    fn loglik_with_delta(&self, eta_raw: &[f64], var_idx: usize, delta: f64) -> f64 {
        let x_j = self.col(var_idx);
        let mut log_lik = 0.0;
        let mut risk_sum = 0.0;
        for pos in 0..self.n_active {
            let e = (eta_raw[pos] + delta * x_j[pos]).clamp(-500.0, 500.0);
            risk_sum += e.exp();
            if self.event_sorted[pos] == 1 && risk_sum > 0.0 {
                log_lik += e - risk_sum.ln();
            }
        }
        log_lik
    }

    #[inline]
    fn loglik_masked(&self, beta: &[f64], mask: &[bool], scratch_eta: &mut [f64]) -> f64 {
        scratch_eta.fill(0.0);
        for j in 0..self.p {
            if mask[j] {
                let bj = beta[j];
                if bj != 0.0 {
                    let x_j = self.col(j);
                    for pos in 0..self.n_active {
                        scratch_eta[pos] += bj * x_j[pos];
                    }
                }
            }
        }
        let mut log_lik = 0.0;
        let mut risk_sum = 0.0;
        for (pos, &eta) in scratch_eta.iter().enumerate().take(self.n_active) {
            let e = eta.clamp(-500.0, 500.0);
            risk_sum += e.exp();
            if self.event_sorted[pos] == 1 && risk_sum > 0.0 {
                log_lik += e - risk_sum.ln();
            }
        }
        log_lik
    }
}

include!("dirichlet_process.rs");
include!("model_averaging.rs");
include!("shrinkage.rs");
include!("tests.rs");
