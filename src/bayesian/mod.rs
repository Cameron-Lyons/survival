pub(crate) mod bayesian_extensions;
pub(crate) mod cox;
pub(crate) mod parametric;

pub(crate) use crate::causal::detach_gil;

#[inline]
pub(crate) fn quantiles_two(vals: &mut [f64], lower_idx: usize, upper_idx: usize) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let last = vals.len() - 1;
    let lo = lower_idx.min(last);
    let hi = upper_idx.min(last);
    let (_, lo_ref, right) = vals.select_nth_unstable_by(lo, f64::total_cmp);
    let lo_val = *lo_ref;
    let hi_val = if hi > lo {
        *right.select_nth_unstable_by(hi - lo - 1, f64::total_cmp).1
    } else {
        lo_val
    };
    (lo_val, hi_val)
}

/// Computes mean, lower, and upper posterior curves for `S(m) = exp(-m * rate)` across `multipliers`.
pub(crate) fn exp_survival_curve_summary(
    rates: &mut [f64],
    multipliers: &[f64],
    lower_idx: usize,
    upper_idx: usize,
    any_neg: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n_times = multipliers.len();
    let n_samples = rates.len();
    let inv_n = 1.0 / n_samples as f64;
    let mut mean_curve = Vec::with_capacity(n_times);
    for &m in multipliers {
        let neg_m = -m;
        let mut sum = 0.0;
        for &r in rates.iter() {
            sum += (neg_m * r).exp();
        }
        mean_curve.push(sum * inv_n);
    }

    let r_lo_idx = n_samples.saturating_sub(1).saturating_sub(upper_idx);
    let r_hi_idx = n_samples.saturating_sub(1).saturating_sub(lower_idx);
    let mut lower_curve = Vec::with_capacity(n_times);
    let mut upper_curve = Vec::with_capacity(n_times);
    if any_neg {
        rates.sort_unstable_by(f64::total_cmp);
        let last = n_samples.saturating_sub(1);
        let (r_asc_lo, r_asc_hi) = (rates[lower_idx.min(last)], rates[upper_idx.min(last)]);
        let (r_desc_lo, r_desc_hi) = (rates[r_lo_idx.min(last)], rates[r_hi_idx.min(last)]);
        for &m in multipliers {
            if m >= 0.0 {
                lower_curve.push((-m * r_desc_hi).exp());
                upper_curve.push((-m * r_desc_lo).exp());
            } else {
                lower_curve.push((-m * r_asc_lo).exp());
                upper_curve.push((-m * r_asc_hi).exp());
            }
        }
    } else {
        let (r_lo, r_hi) = quantiles_two(rates, r_lo_idx, r_hi_idx);
        for &m in multipliers {
            lower_curve.push((-m * r_hi).exp());
            upper_curve.push((-m * r_lo).exp());
        }
    }
    (mean_curve, lower_curve, upper_curve)
}

pub use bayesian_extensions::{
    BayesianModelAveragingConfig, BayesianModelAveragingResult, DirichletProcessConfig,
    DirichletProcessResult, HorseshoeConfig, HorseshoeResult, SpikeSlabConfig, SpikeSlabResult,
    bayesian_model_averaging_cox, dirichlet_process_survival, horseshoe_cox, spike_slab_cox,
};
pub use cox::{
    BayesianCoxConfig, BayesianCoxResult, PriorType, bayesian_cox, bayesian_cox_predict_survival,
};
pub use parametric::{
    BayesianDistribution, BayesianParametricConfig, BayesianParametricResult, bayesian_parametric,
    bayesian_parametric_predict,
};
