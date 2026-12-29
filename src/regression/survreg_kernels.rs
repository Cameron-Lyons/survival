use crate::internal::dist::{dnorm, dt, erf, erfc, pnorm, pt};
use crate::regression::survreg_distributions::SurvregDensity;
use std::f64::consts::SQRT_2;

pub(crate) const SPI: f64 = 2.506628274631001;
const LN_SPI: f64 = 0.918_938_533_204_672_8;
const KERNEL_CLAMP: f64 = 200.0;

/// Fast, branchless, SIMD-auto-vectorizable IEEE-754 double-precision `exp(x)`
/// accurate to `<= 2 ULP` for all finite `|x| <= 700.0`.
///
/// Uses exact Cody-Waite range reduction (`LN2_HI` has its low 20 mantissa bits
/// zeroed so `k * LN2_HI` is exact for `|k| <= 1024`) and a degree-13 Estrin
/// Taylor polynomial on `[-ln(2)/2, ln(2)/2]` (`|r|^14 / 14! < 4e-18`).
#[inline(always)]
pub(crate) fn exp_f64_fast_bounded(x: f64) -> f64 {
    const INV_LN2: f64 = std::f64::consts::LOG2_E;
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
    const C2: f64 = 0.5;
    const C3: f64 = 1.0 / 6.0;
    const C4: f64 = 1.0 / 24.0;
    const C5: f64 = 1.0 / 120.0;
    const C6: f64 = 1.0 / 720.0;
    const C7: f64 = 1.0 / 5_040.0;
    const C8: f64 = 1.0 / 40_320.0;
    const C9: f64 = 1.0 / 362_880.0;
    const C10: f64 = 1.0 / 3_628_800.0;
    const C11: f64 = 1.0 / 39_916_800.0;
    const C12: f64 = 1.0 / 479_001_600.0;
    const C13: f64 = 1.0 / 6_227_020_800.0;

    let k = (x * INV_LN2).round();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;
    let p01 = 1.0 + r;
    let p23 = C2 + r * C3;
    let p45 = C4 + r * C5;
    let p67 = C6 + r * C7;
    let p89 = C8 + r * C9;
    let p1011 = C10 + r * C11;
    let p1213 = C12 + r * C13;
    let q0 = p01 + r2 * p23;
    let q1 = p45 + r2 * p67;
    let q2 = p89 + r2 * p1011;
    let poly = (q0 + r4 * q1) + r8 * (q2 + r4 * p1213);
    let ki = k as i64;
    let scale = f64::from_bits(((ki + 1023) as u64) << 52);
    poly * scale
}

/// The formulas of one builtin `survreg` family at a standardized residual `z`.
///
/// Each family is its own type so that a likelihood sweep can be compiled once
/// per family (see [`with_builtin_kernel`]): the formulas then inline into the
/// loop instead of being reached through a match on the family for every
/// observation, and the optimizer can drop the lanes a row does not read.
pub(crate) trait BuiltinKernel: Copy + Sync {
    /// `survreg6`'s kernel for an exact observation: `[0, f, f'/f, f''/f]`.
    fn exact(self, z: f64) -> [f64; 4];

    /// `survreg6`'s kernel for a censored observation: `[F, 1 - F, f, f']`.
    fn censored(self, z: f64) -> [f64; 4];

    /// Bit-identical to [`Self::censored`] in lanes `[1, 2, 3]` (for right-censored rows),
    /// skipping the unused `F` lane (e.g. half the `erf`/`erfc` calls for Gaussian).
    #[inline(always)]
    fn censored_right(self, z: f64) -> [f64; 4] {
        self.censored(z)
    }

    /// Bit-identical to [`Self::censored`] in lanes `[0, 2, 3]` (for left-censored rows),
    /// skipping the unused `1 - F` lane.
    #[inline(always)]
    fn censored_left(self, z: f64) -> [f64; 4] {
        self.censored(z)
    }

    /// Direct log-domain `[g, dg, ddg, dsig, ddsig, dsg]` for an exact (`status == 1`)
    /// observation, returning `None` when the generic `exact_from` fallback is required.
    #[inline(always)]
    fn direct_exact(
        self,
        _z: f64,
        _inv_sigma: f64,
        _inv_sigma2: f64,
        _log_sigma: f64,
    ) -> Option<[f64; 6]> {
        None
    }

    /// Direct log-domain `[g, dg, ddg, dsig, ddsig, dsg]` for a right-censored (`status == 0`)
    /// observation, returning `None` when the generic `right_from` fallback is required.
    #[inline(always)]
    fn direct_right(self, _z: f64, _inv_sigma: f64, _inv_sigma2: f64) -> Option<[f64; 6]> {
        None
    }

    /// Direct log-likelihood `g` only for an exact observation.
    #[inline(always)]
    fn direct_exact_g(self, _z: f64, _log_sigma: f64) -> Option<f64> {
        None
    }

    /// Direct log-likelihood `g` only for a right-censored observation.
    #[inline(always)]
    fn direct_right_g(self, _z: f64) -> Option<f64> {
        None
    }

    /// Bit-identical to `self.density(z).score`, skipping unused fields.
    #[inline(always)]
    fn score_density_exact(self, z: f64) -> f64 {
        self.density(z).score
    }

    /// Bit-identical to `(self.density(z).survival, self.density(z).pdf)`.
    #[inline(always)]
    fn score_density_right(self, z: f64) -> (f64, f64) {
        let d = self.density(z);
        (d.survival, d.pdf)
    }

    /// Bit-identical to `(self.density(z).cdf, self.density(z).pdf)`.
    #[inline(always)]
    fn score_density_left(self, z: f64) -> (f64, f64) {
        let d = self.density(z);
        (d.cdf, d.pdf)
    }

    /// One row of R's `density` component of `survreg.distributions`.
    ///
    /// These are R's own formulas, which differ from the `survreg6` kernels in
    /// their last bits (the extreme value is not clamped, the logistic is not
    /// split by the sign of `z`, the Gaussian tails come from `pnorm`), so the
    /// two are kept apart.
    fn density(self, z: f64) -> SurvregDensity;
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ExtremeValue;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Logistic;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Gaussian;

#[derive(Debug, Clone, Copy)]
pub(crate) struct StudentT {
    pub(crate) df: f64,
}

/// Evaluates `$body` with `$kernel` bound to the [`BuiltinKernel`] of the
/// family of `$distribution` (a `&SurvregDistribution` without callbacks), so
/// that `$body` is compiled once for each family.
macro_rules! with_builtin_kernel {
    ($distribution:expr, $kernel:ident => $body:expr) => {{
        use $crate::regression::survreg_distributions::SurvregFamily;
        use $crate::regression::survreg_kernels::{ExtremeValue, Gaussian, Logistic, StudentT};
        let distribution = $distribution;
        match distribution.family {
            SurvregFamily::ExtremeValue => {
                let $kernel = ExtremeValue;
                $body
            }
            SurvregFamily::Logistic => {
                let $kernel = Logistic;
                $body
            }
            SurvregFamily::Gaussian => {
                let $kernel = Gaussian;
                $body
            }
            SurvregFamily::T => {
                let $kernel = StudentT {
                    df: distribution.df(),
                };
                $body
            }
            SurvregFamily::Custom => unreachable!("custom density uses batches"),
        }
    }};
}

pub(crate) use with_builtin_kernel;

#[inline(always)]
fn extreme_value_terms(z: f64) -> (f64, f64) {
    let w = z.clamp(-KERNEL_CLAMP, KERNEL_CLAMP).exp();
    (w, (-w).exp())
}

impl BuiltinKernel for ExtremeValue {
    #[inline(always)]
    fn exact(self, z: f64) -> [f64; 4] {
        let (w, temp) = extreme_value_terms(z);
        [0.0, w * temp, 1.0 - w, w * (w - 3.0) + 1.0]
    }

    #[inline(always)]
    fn censored(self, z: f64) -> [f64; 4] {
        let (w, temp) = extreme_value_terms(z);
        [1.0 - temp, temp, w * temp, w * temp * (1.0 - w)]
    }

    #[inline(always)]
    fn censored_right(self, z: f64) -> [f64; 4] {
        let (w, temp) = extreme_value_terms(z);
        let pdf = w * temp;
        [0.0, temp, pdf, pdf * (1.0 - w)]
    }

    #[inline(always)]
    fn direct_exact(
        self,
        z: f64,
        inv_sigma: f64,
        inv_sigma2: f64,
        log_sigma: f64,
    ) -> Option<[f64; 6]> {
        let zc = z.clamp(-KERNEL_CLAMP, KERNEL_CLAMP);
        if !z.is_finite() || zc >= 6.55 {
            return None;
        }
        let w = exp_f64_fast_bounded(zc);
        let wm1 = w - 1.0;
        let g = zc - w - log_sigma;
        let dg = wm1 * inv_sigma;
        let ddg = -w * inv_sigma2;
        let dsig = wm1 * z - 1.0;
        let wz_wm1 = w * z + wm1;
        let ddsig = -z * wz_wm1;
        let dsg = -wz_wm1 * inv_sigma;
        Some([g, dg, ddg, dsig, ddsig, dsg])
    }

    #[inline(always)]
    fn direct_right(self, z: f64, inv_sigma: f64, inv_sigma2: f64) -> Option<[f64; 6]> {
        let zc = z.clamp(-KERNEL_CLAMP, KERNEL_CLAMP);
        if !z.is_finite() || zc >= 6.55 {
            return None;
        }
        let w = exp_f64_fast_bounded(zc);
        let g = -w;
        let dg = w * inv_sigma;
        let ddg = -w * inv_sigma2;
        let dsig = w * z;
        let zp1 = z + 1.0;
        let ddsig = -w * z * zp1;
        let dsg = -w * zp1 * inv_sigma;
        Some([g, dg, ddg, dsig, ddsig, dsg])
    }

    #[inline(always)]
    fn direct_exact_g(self, z: f64, log_sigma: f64) -> Option<f64> {
        let zc = z.clamp(-KERNEL_CLAMP, KERNEL_CLAMP);
        if !z.is_finite() || zc >= 6.55 {
            return None;
        }
        let w = exp_f64_fast_bounded(zc);
        Some(zc - w - log_sigma)
    }

    #[inline(always)]
    fn direct_right_g(self, z: f64) -> Option<f64> {
        let zc = z.clamp(-KERNEL_CLAMP, KERNEL_CLAMP);
        if !z.is_finite() || zc >= 6.55 {
            return None;
        }
        let w = exp_f64_fast_bounded(zc);
        Some(-w)
    }

    #[inline(always)]
    fn score_density_exact(self, z: f64) -> f64 {
        1.0 - z.exp()
    }

    #[inline(always)]
    fn score_density_right(self, z: f64) -> (f64, f64) {
        let w = z.exp();
        let ww = (-w).exp();
        (ww, w * ww)
    }

    #[inline(always)]
    fn score_density_left(self, z: f64) -> (f64, f64) {
        let w = z.exp();
        let ww = (-w).exp();
        (1.0 - ww, w * ww)
    }

    #[inline(always)]
    fn density(self, z: f64) -> SurvregDensity {
        let w = z.exp();
        let ww = (-w).exp();
        SurvregDensity {
            cdf: 1.0 - ww,
            survival: ww,
            pdf: w * ww,
            score: 1.0 - w,
            curvature: w * (w - 3.0) + 1.0,
        }
    }
}

/// `exp(-|z|)`, the sign of the score and whether `z > 0`.
#[inline(always)]
fn logistic_terms(z: f64) -> (f64, f64, bool) {
    if z > 0.0 {
        ((-z).exp(), -1.0, true)
    } else {
        (z.exp(), 1.0, false)
    }
}

impl BuiltinKernel for Logistic {
    #[inline(always)]
    fn exact(self, z: f64) -> [f64; 4] {
        let (w, sign, _) = logistic_terms(z);
        let temp = 1.0 + w;
        [
            0.0,
            w / (temp * temp),
            sign * (1.0 - w) / temp,
            (w * w - 4.0 * w + 1.0) / (temp * temp),
        ]
    }

    #[inline(always)]
    fn censored(self, z: f64) -> [f64; 4] {
        let (w, sign, positive) = logistic_terms(z);
        let temp = 1.0 + w;
        let (cdf, survival) = if positive {
            (1.0 / temp, w / temp)
        } else {
            (w / temp, 1.0 / temp)
        };
        let pdf = w / (temp * temp);
        [cdf, survival, pdf, sign * pdf * (1.0 - w) / temp]
    }

    #[inline(always)]
    fn censored_right(self, z: f64) -> [f64; 4] {
        let (w, sign, positive) = logistic_terms(z);
        let temp = 1.0 + w;
        let survival = if positive { w / temp } else { 1.0 / temp };
        let pdf = w / (temp * temp);
        [0.0, survival, pdf, sign * pdf * (1.0 - w) / temp]
    }

    #[inline(always)]
    fn censored_left(self, z: f64) -> [f64; 4] {
        let (w, sign, positive) = logistic_terms(z);
        let temp = 1.0 + w;
        let cdf = if positive { 1.0 / temp } else { w / temp };
        let pdf = w / (temp * temp);
        [cdf, 0.0, pdf, sign * pdf * (1.0 - w) / temp]
    }

    #[inline(always)]
    fn score_density_exact(self, z: f64) -> f64 {
        let w = z.exp();
        (1.0 - w) / (1.0 + w)
    }

    #[inline(always)]
    fn score_density_right(self, z: f64) -> (f64, f64) {
        let w = z.exp();
        let denom = 1.0 + w;
        (1.0 / denom, w / (denom * denom))
    }

    #[inline(always)]
    fn score_density_left(self, z: f64) -> (f64, f64) {
        let w = z.exp();
        let denom = 1.0 + w;
        (w / denom, w / (denom * denom))
    }

    #[inline(always)]
    fn density(self, z: f64) -> SurvregDensity {
        let w = z.exp();
        let denom = 1.0 + w;
        SurvregDensity {
            cdf: w / denom,
            survival: 1.0 / denom,
            pdf: w / (denom * denom),
            score: (1.0 - w) / denom,
            curvature: (w * (w - 4.0) + 1.0) / (denom * denom),
        }
    }
}

#[inline(always)]
fn gaussian_pdf(z: f64) -> f64 {
    (-z * z / 2.0).exp() / SPI
}

impl BuiltinKernel for Gaussian {
    #[inline(always)]
    fn exact(self, z: f64) -> [f64; 4] {
        [0.0, gaussian_pdf(z), -z, z * z - 1.0]
    }

    #[inline(always)]
    fn censored(self, z: f64) -> [f64; 4] {
        let f = gaussian_pdf(z);
        let (cdf, survival) = if z > 0.0 {
            ((1.0 + erf(z / SQRT_2)) / 2.0, erfc(z / SQRT_2) / 2.0)
        } else {
            (erfc(-z / SQRT_2) / 2.0, (1.0 + erf(-z / SQRT_2)) / 2.0)
        };
        [cdf, survival, f, -z * f]
    }

    #[inline(always)]
    fn censored_right(self, z: f64) -> [f64; 4] {
        let f = gaussian_pdf(z);
        let survival = if z > 0.0 {
            erfc(z / SQRT_2) / 2.0
        } else {
            (1.0 + erf(-z / SQRT_2)) / 2.0
        };
        [0.0, survival, f, -z * f]
    }

    #[inline(always)]
    fn censored_left(self, z: f64) -> [f64; 4] {
        let f = gaussian_pdf(z);
        let cdf = if z > 0.0 {
            (1.0 + erf(z / SQRT_2)) / 2.0
        } else {
            erfc(-z / SQRT_2) / 2.0
        };
        [cdf, 0.0, f, -z * f]
    }

    #[inline(always)]
    fn direct_exact(
        self,
        z: f64,
        inv_sigma: f64,
        inv_sigma2: f64,
        log_sigma: f64,
    ) -> Option<[f64; 6]> {
        let z2 = z * z;
        if z2 >= 1400.0 || !z2.is_finite() {
            return None;
        }
        let g = -0.5 * z2 - LN_SPI - log_sigma;
        let dg = z * inv_sigma;
        let ddg = -inv_sigma2;
        let dsig = z2 - 1.0;
        let ddsig = -2.0 * z2;
        let dsg = -2.0 * dg;
        Some([g, dg, ddg, dsig, ddsig, dsg])
    }

    #[inline(always)]
    fn direct_right(self, z: f64, inv_sigma: f64, inv_sigma2: f64) -> Option<[f64; 6]> {
        let z2 = z * z;
        if z2 >= 1400.0 || !z2.is_finite() {
            return None;
        }
        let s = if z > 0.0 {
            erfc(z / SQRT_2) * 0.5
        } else {
            (1.0 + erf(-z / SQRT_2)) * 0.5
        };
        if s <= 0.0 {
            return None;
        }
        let f = exp_f64_fast_bounded(-0.5 * z2) / SPI;
        let g = s.ln();
        let h = f / s;
        let z_minus_h = z - h;
        let dg = h * inv_sigma;
        let ddg = h * z_minus_h * inv_sigma2;
        let dsig = h * z;
        let tail = z * z_minus_h - 1.0;
        let ddsig = dsig * tail;
        let dsg = dg * tail;
        Some([g, dg, ddg, dsig, ddsig, dsg])
    }

    #[inline(always)]
    fn direct_exact_g(self, z: f64, log_sigma: f64) -> Option<f64> {
        let z2 = z * z;
        if z2 >= 1400.0 || !z2.is_finite() {
            return None;
        }
        Some(-0.5 * z2 - LN_SPI - log_sigma)
    }

    #[inline(always)]
    fn score_density_exact(self, z: f64) -> f64 {
        -z
    }

    #[inline(always)]
    fn score_density_right(self, z: f64) -> (f64, f64) {
        (pnorm(-z, true, false), dnorm(z, false))
    }

    #[inline(always)]
    fn score_density_left(self, z: f64) -> (f64, f64) {
        (pnorm(z, true, false), dnorm(z, false))
    }

    #[inline(always)]
    fn density(self, z: f64) -> SurvregDensity {
        SurvregDensity {
            cdf: pnorm(z, true, false),
            survival: pnorm(-z, true, false),
            pdf: dnorm(z, false),
            score: -z,
            curvature: z * z - 1.0,
        }
    }
}

/// The two tails of the t distribution from one `pt` call: `(F, 1 - F)`.
fn t_tails(z: f64, df: f64) -> (f64, f64) {
    let v = pt(-z.abs(), df, true, false);
    let other = 0.5 - v + 0.5;
    if z > 0.0 { (other, v) } else { (v, other) }
}

/// `[f, f'/f, f''/f]` of the t distribution.
fn t_density(z: f64, df: f64) -> [f64; 3] {
    let denom = df + z * z;
    [
        dt(z, df, false),
        -(df + 1.0) * z / denom,
        (df + 1.0) * (z * z * (df + 3.0) / denom - 1.0) / denom,
    ]
}

impl BuiltinKernel for StudentT {
    #[inline(always)]
    fn exact(self, z: f64) -> [f64; 4] {
        let [pdf, score, curvature] = t_density(z, self.df);
        [0.0, pdf, score, curvature]
    }

    #[inline(always)]
    fn censored(self, z: f64) -> [f64; 4] {
        let [pdf, score, _] = t_density(z, self.df);
        let (cdf, survival) = t_tails(z, self.df);
        [cdf, survival, pdf, pdf * score]
    }

    #[inline(always)]
    fn density(self, z: f64) -> SurvregDensity {
        let (cdf, survival) = t_tails(z, self.df);
        let [pdf, score, curvature] = t_density(z, self.df);
        SurvregDensity {
            cdf,
            survival,
            pdf,
            score,
            curvature,
        }
    }
}

#[cfg(test)]
pub(crate) mod reference;

#[cfg(test)]
mod tests {
    use super::reference::{self, KernelCase, builtin_distributions, residuals, same_bits};
    use super::*;

    fn assert_same(actual: &[f64], expected: &[f64], context: &str) {
        assert_eq!(actual.len(), expected.len(), "{context}");
        for (a, e) in actual.iter().zip(expected) {
            assert!(same_bits(*a, *e), "{context}: {actual:?} != {expected:?}");
        }
    }

    fn density_values(d: SurvregDensity) -> [f64; 5] {
        [d.cdf, d.survival, d.pdf, d.score, d.curvature]
    }

    #[test]
    fn kernels_reproduce_the_reference_formulas_bit_for_bit() {
        for distribution in builtin_distributions() {
            for z in residuals(4000, 11) {
                let context = format!("{} at {z}", distribution.name);
                let (exact, censored, density) = with_builtin_kernel!(&distribution, kernel => {
                    (kernel.exact(z), kernel.censored(z), kernel.density(z))
                });
                assert_same(
                    &exact,
                    &reference::kernel(&distribution, z, KernelCase::Density),
                    &context,
                );
                assert_same(
                    &censored,
                    &reference::kernel(&distribution, z, KernelCase::Distribution),
                    &context,
                );
                assert_same(
                    &density_values(density),
                    &density_values(reference::builtin_density(&distribution, z)),
                    &context,
                );
                assert_same(
                    &density_values(distribution.builtin_density(z)),
                    &density_values(density),
                    &context,
                );
            }
        }
    }

    #[test]
    fn exp_f64_fast_bounded_is_within_two_ulp() {
        for i in -20_000..=20_000 {
            let x = i as f64 * 0.035; // covers [-700.0, 700.0]
            let actual = exp_f64_fast_bounded(x);
            let expected = x.exp();
            let ulp = actual.to_bits().abs_diff(expected.to_bits());
            assert!(
                ulp <= 2,
                "x={x}: actual={actual:e} expected={expected:e} ulp={ulp}"
            );
        }
    }

    #[test]
    fn extreme_value_direct_methods_return_none_on_non_finite_z() {
        for z in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            assert!(ExtremeValue.direct_exact(z, 1.0, 1.0, 0.0).is_none());
            assert!(ExtremeValue.direct_right(z, 1.0, 1.0).is_none());
            assert!(ExtremeValue.direct_exact_g(z, 0.0).is_none());
            assert!(ExtremeValue.direct_right_g(z).is_none());
        }
    }
}
