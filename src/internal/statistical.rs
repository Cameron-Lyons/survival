use crate::constants::{DEFAULT_CONCORDANCE, LCG64_INCREMENT, LCG64_MULTIPLIER, TIME_EPSILON};
use crate::internal::dist::{dnorm, lgammafn, pchisq, pgamma, pnorm, pt, qnorm};
use crate::internal::step::step_at;

#[inline]
pub(crate) fn sample_normal(rng: &mut crate::internal::rng::Rng) -> f64 {
    let u1: f64 = rng.f64().max(1e-10);
    let u2: f64 = rng.f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[cfg(any(test, feature = "python"))]
#[inline]
pub(crate) fn probit(p: f64) -> f64 {
    normal_inverse_cdf(p)
}

#[inline]
pub(crate) fn normal_pdf(x: f64) -> f64 {
    dnorm(x, false)
}

#[inline]
pub(crate) fn normal_cdf(x: f64) -> f64 {
    pnorm(x, true, false)
}

#[inline]
pub(crate) fn normal_sf(x: f64) -> f64 {
    pnorm(x, false, false)
}

pub(crate) fn concordance_index_with_horizon(
    risk_scores: &[f64],
    time: &[f64],
    event: &[i32],
    horizon: Option<f64>,
) -> f64 {
    use crate::concordance::{ConcordanceOptions, concordancefit};
    use crate::core::SurvResponse;
    use crate::internal::typed_inputs::SurvivalData;
    use ndarray::Array2;

    let n = risk_scores.len();
    if n < 2 || time.len() != n || event.len() != n {
        return DEFAULT_CONCORDANCE;
    }
    let keep: Vec<usize> = (0..n)
        .filter(|&i| risk_scores[i].is_finite() && time[i].is_finite())
        .collect();
    if keep.len() < 2 {
        return DEFAULT_CONCORDANCE;
    }
    let Ok(survival) = SurvivalData::try_new(
        keep.iter().map(|&i| time[i]).collect(),
        keep.iter().map(|&i| i32::from(event[i] == 1)).collect(),
    ) else {
        return DEFAULT_CONCORDANCE;
    };
    let x = Array2::from_shape_fn((keep.len(), 1), |(row, _)| risk_scores[keep[row]]);
    let options = ConcordanceOptions {
        reverse: true,
        ymax: horizon,
        std_err: false,
        ..ConcordanceOptions::default()
    };
    match concordancefit(
        SurvResponse::Right(&survival),
        x.view(),
        None,
        None,
        None,
        &options,
    ) {
        Ok(fit) if fit.concordance[0].is_finite() => fit.concordance[0],
        _ => DEFAULT_CONCORDANCE,
    }
}

#[inline]
pub(crate) fn lcg64_next(state: &mut u64) {
    *state = state
        .wrapping_mul(LCG64_MULTIPLIER)
        .wrapping_add(LCG64_INCREMENT);
}

#[inline]
#[cfg(feature = "ml")]
pub(crate) fn lcg64_shuffle_with_state(indices: &mut [usize], state: &mut u64) {
    let n = indices.len();
    for i in (1..n).rev() {
        lcg64_next(state);
        let j = (*state as usize) % (i + 1);
        indices.swap(i, j);
    }
}

#[inline]
pub(crate) fn lcg64_shuffle_per_index_seed(indices: &mut [usize], seed: u64) {
    let n = indices.len();
    for i in (1..n).rev() {
        let mut state = seed.wrapping_add(i as u64);
        lcg64_next(&mut state);
        let j = (state as usize) % (i + 1);
        indices.swap(i, j);
    }
}

#[inline]
pub(crate) fn compute_censoring_km(time: &[f64], status: &[i32]) -> (Vec<f64>, Vec<f64>) {
    let n = time.len();
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

    let mut unique_times = Vec::new();
    let mut km_values = Vec::new();
    let mut cum_surv = 1.0;
    let mut at_risk = n;

    let mut i = 0;
    while i < n {
        let current_time = time[indices[i]];
        let mut censored_count = 0;
        let mut total_at_time = 0;

        while i < n && (time[indices[i]] - current_time).abs() < TIME_EPSILON {
            if status[indices[i]] == 0 {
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

    (unique_times, km_values)
}

#[inline]
pub(crate) fn km_step_prob_at(t: f64, unique_times: &[f64], km_values: &[f64]) -> f64 {
    step_at(unique_times, km_values, t, 1.0)
}

#[inline]
pub(crate) fn normal_inverse_cdf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    qnorm(p, true, false)
}

#[inline]
pub(crate) fn two_sided_normal_quantile(alpha: f64) -> Option<f64> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return None;
    }

    let z = qnorm(alpha.ln() - std::f64::consts::LN_2, false, true);
    z.is_finite().then_some(z)
}

#[inline]
pub(crate) fn chi2_sf(x: f64, df: usize) -> f64 {
    if x <= 0.0 || df == 0 {
        return 1.0;
    }
    pchisq(x, df as f64, false, false)
}

#[inline]
pub(crate) fn chi2_cdf(x: f64, df: f64) -> f64 {
    if x <= 0.0 || df <= 0.0 {
        return 0.0;
    }
    pchisq(x, df, true, false)
}

#[inline]
pub(crate) fn ln_gamma(x: f64) -> f64 {
    lgammafn(x)
}

#[inline]
pub(crate) fn student_t_cdf(value: f64, df: f64) -> f64 {
    pt(value, df, true, false)
}

#[inline]
pub(crate) fn lower_incomplete_gamma(a: f64, x: f64) -> f64 {
    if x < 0.0 || a <= 0.0 {
        return 0.0;
    }
    pgamma(x, a, 1.0, true, false)
}

#[inline]
pub(crate) fn soft_threshold(x: f64, lambda: f64) -> f64 {
    if x > lambda {
        x - lambda
    } else if x < -lambda {
        x + lambda
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::internal::dist::qgamma;

    #[test]
    fn concordance_index_with_horizon_follows_r_reverse_concordance() {
        let time = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0];
        let status = [1, 1, 0, 1, 1, 1, 0, 1];
        let x = [0.5, 0.2, 0.5, 0.9, 0.2, 0.7, 0.1, 0.9];
        assert!((concordance_index_with_horizon(&x, &time, &status, None) - 0.5).abs() < 1e-14);
        let capped = concordance_index_with_horizon(&x, &time, &status, Some(3.0));
        assert!((capped - (7.0 + 1.5) / 17.0).abs() < 1e-14);
        let time = [1.0, 2.0, 3.0, 4.0, 5.0];
        let status = [1, 0, 1, 1, 0];
        let perfect: Vec<f64> = time.iter().map(|t| -t).collect();
        let c = concordance_index_with_horizon(&perfect, &time, &status, None);
        assert!((c - 1.0).abs() < 1e-14);
        let worst: Vec<f64> = time.to_vec();
        assert!(concordance_index_with_horizon(&worst, &time, &status, None).abs() < 1e-14);
    }

    #[test]
    fn concordance_index_with_horizon_degenerate_inputs_give_the_default() {
        assert_eq!(
            concordance_index_with_horizon(&[1.0], &[1.0], &[1], None),
            DEFAULT_CONCORDANCE
        );
        assert_eq!(
            concordance_index_with_horizon(&[1.0, 2.0], &[1.0, 2.0], &[0, 0], None),
            DEFAULT_CONCORDANCE
        );
        assert_eq!(
            concordance_index_with_horizon(
                &[1.0, f64::NAN, 2.0],
                &[1.0, 2.0, 3.0],
                &[1, 1, 1],
                None
            ),
            0.0
        );
        assert_eq!(
            concordance_index_with_horizon(&[1.0, 2.0], &[1.0, 2.0], &[1, 1, 1], None),
            DEFAULT_CONCORDANCE
        );
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn test_chi2_sf_basic() {
        assert!((chi2_sf(0.0, 1) - 1.0).abs() < 1e-10);
        assert!((chi2_sf(-1.0, 1) - 1.0).abs() < 1e-10);
        assert!((chi2_sf(1.0, 0) - 1.0).abs() < 1e-10);
        assert!((chi2_sf(3.84, 1) - 0.050043521248705224).abs() < 1e-16);
        assert!((chi2_cdf(3.84, 1.0) - 0.94995647875129474).abs() < 1e-15);
        assert_eq!(chi2_cdf(0.0, 1.0), 0.0);
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn test_ln_gamma() {
        assert!(ln_gamma(1.0).abs() < 1e-10);
        assert!(ln_gamma(2.0).abs() < 1e-10);
        assert!((ln_gamma(0.5) - 0.57236494292470008).abs() < 1e-15);
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn normal_helpers_match_r() {
        assert!((normal_cdf(1.96) - 0.97500210485177963).abs() < 1e-15);
        assert!((normal_inverse_cdf(0.975) - 1.9599639845400536).abs() < 1e-15);
        assert!((normal_cdf(-10.0) / 7.6198530241605269e-24 - 1.0).abs() < 1e-14);
        assert_eq!(normal_inverse_cdf(0.0), f64::NEG_INFINITY);
        assert_eq!(normal_inverse_cdf(1.0), f64::INFINITY);
        assert_eq!(normal_inverse_cdf(-0.1), f64::NEG_INFINITY);
        assert!(normal_inverse_cdf(f64::NAN).is_nan());
        assert!((probit(0.025) + 1.9599639845400536).abs() < 1e-15);
        assert!((two_sided_normal_quantile(0.05).unwrap() - 1.9599639845400536).abs() < 1e-15);
        assert_eq!(two_sided_normal_quantile(0.0), None);
        assert_eq!(two_sided_normal_quantile(1.0), None);
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn erf_helpers_match_reference_values() {
        use crate::internal::dist::{erf, erfc};
        assert!((erf(0.5) - 0.52049987781304652).abs() < 1e-16);
        assert!((erf(-0.5) + 0.52049987781304652).abs() < 1e-16);
        assert!((erf(3.0) - 0.99997790950300141).abs() < 1.2e-16);
        assert!((erfc(3.0) / 2.2090496998585394e-05 - 1.0).abs() < 1e-15);
        assert!((erf(1e-8) / 1.1283791670955126e-08 - 1.0).abs() < 1e-15);
        assert!((erfc(-3.0) - (2.0 - 2.2090496998585394e-05)).abs() < 1e-15);
        assert_eq!(erf(0.0), 0.0);
        assert_eq!(erfc(0.0), 1.0);
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn student_t_helpers_match_reference_values_and_boundaries() {
        use crate::internal::dist::qt;
        assert!((student_t_cdf(1.0, 5.0) - 0.81839126617543867).abs() < 1e-15);
        assert_eq!(student_t_cdf(f64::NEG_INFINITY, 5.0), 0.0);
        assert_eq!(student_t_cdf(f64::INFINITY, 5.0), 1.0);

        for probability in [0.001, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999] {
            let quantile = qt(probability, 5.0, true, false);
            assert!((student_t_cdf(quantile, 5.0) - probability).abs() < 1e-15);
        }
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn test_gamma_helpers() {
        assert!((qgamma(0.475, 5.0, 1.0, true, false) - 4.5375048990088311).abs() < 1e-14);
        assert!((qgamma(0.525, 6.0, 1.0, true, false) - 5.8200445519969533).abs() < 1e-14);
        assert!((lower_incomplete_gamma(5.0, 4.5) - 0.46789642362528439).abs() < 1e-15);
        assert_eq!(qgamma(0.0, 5.0, 1.0, true, false), 0.0);
        assert_eq!(qgamma(1.0, 5.0, 1.0, true, false), f64::INFINITY);
        assert_eq!(lower_incomplete_gamma(5.0, 0.0), 0.0);
        assert_eq!(lower_incomplete_gamma(0.0, 1.0), 0.0);
        assert_eq!(lower_incomplete_gamma(5.0, -1.0), 0.0);
    }
}
