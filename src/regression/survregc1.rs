use crate::error::SurvivalResult;
use crate::regression::cox_gram::{GRAM_MIN_VARIABLES, add_weighted_gram, gram_scratch};
use crate::regression::survreg_density::{SurvregDensitySource, check_density_batch};
use crate::regression::survreg_distributions::{SurvregDistribution, SurvregFamily};
use crate::regression::survreg_kernels::{
    BuiltinKernel, ExtremeValue, exp_f64_fast_bounded, with_builtin_kernel,
};
use ndarray::{Array2, ArrayView2, s};
use rayon::prelude::*;

const SMALL: f64 = -200.0;
const PARALLEL_SWEEP_THRESHOLD: usize = 8_192;
const PARALLEL_SWEEP_CHUNK: usize = 4_096;
const DIRECT_THRESHOLD: usize = 1000;
const PARALLEL_THRESHOLD: usize = 16_384;
const PARALLEL_WORK_THRESHOLD: usize = 48_000;
const GRAM_PARALLEL_THRESHOLD: usize = 8192;

/// Reusable scratch buffers for repeated `survreg6` likelihood evaluations
/// across Newton-Raphson iterations.
#[derive(Default)]
pub(crate) struct SurvregWorkspace {
    info_weights: Vec<f64>,
    score_weights: Vec<f64>,
    gram_scratch: Option<Array2<f64>>,
    status_cache: Option<(usize, usize, bool)>,
}

impl SurvregWorkspace {
    #[inline]
    fn all_binary_status(&mut self, status: &[i32]) -> bool {
        let key = (status.as_ptr() as usize, status.len());
        if let Some((ptr, len, is_bin)) = self.status_cache
            && ptr == key.0
            && len == key.1
        {
            return is_bin;
        }
        let is_bin = status.iter().all(|&s| (s as u32) <= 1);
        self.status_cache = Some((key.0, key.1, is_bin));
        is_bin
    }
}

fn sweep_extreme_value_binary_impl<const FIXED: usize>(
    slices: SweepSlices<'_>,
    start: usize,
    end: usize,
    beta: &[f64],
    scales: &StratumScales,
    u: &mut [f64],
    imat: &mut [f64],
) -> f64 {
    const BLK: usize = 64;
    let nvar = if FIXED > 0 { FIXED } else { slices.nvar };
    let nvar2 = slices.nvar2;
    let has_scale = slices.nstrat != 0;
    let inv_sigma = scales.inv_sigma[0];
    let inv_sigma2 = scales.inv_sigma2[0];
    let log_sigma = scales.log_sigma[0];

    let mut loglik = 0.0;
    let mut z_buf = [0.0f64; BLK];
    let mut zc_buf = [0.0f64; BLK];
    let mut w_buf = [0.0f64; BLK];

    let mut u_acc = [0.0f64; 4];
    let mut imat_acc = [0.0f64; 16];
    let mut us = 0.0;
    let mut ms_acc = [0.0f64; 4];
    let mut mss = 0.0;

    let mut pos = start;
    while pos < end {
        let len = (end - pos).min(BLK);
        let mut any_fallback = false;
        for k in 0..len {
            let p = pos + k;
            let x = &slices.design[p * nvar..(p + 1) * nvar];
            let mut eta = slices.offset[p];
            for j in 0..nvar {
                eta += x[j] * beta[j];
            }
            let z = (slices.y1[p] - eta) * inv_sigma;
            let zc = z.clamp(-200.0, 200.0);
            z_buf[k] = z;
            zc_buf[k] = zc;
            if !z.is_finite() || zc >= 6.55 {
                any_fallback = true;
            }
        }
        if any_fallback {
            for p in pos..pos + len {
                let x = &slices.design[p * nvar..(p + 1) * nvar];
                let mut eta = slices.offset[p];
                for j in 0..nvar {
                    eta += x[j] * beta[j];
                }
                let c = slices.contribution_fast(ExtremeValue, p, eta, scales, 0);
                let wt = slices.weights[p];
                loglik += c.g * wt;
                let scale = has_scale.then_some(nvar);
                c.accumulate(x, scale, wt, u, imat, None);
            }
            pos += len;
            continue;
        }
        for k in 0..len {
            w_buf[k] = exp_f64_fast_bounded(zc_buf[k]);
        }
        for k in 0..len {
            let p = pos + k;
            let x = &slices.design[p * nvar..(p + 1) * nvar];
            let d = slices.status[p] as f64;
            let w = w_buf[k];
            let z = z_buf[k];
            let wt = slices.weights[p];
            let wm_d = w - d;
            loglik += wt * (d * (zc_buf[k] - log_sigma) - w);
            if FIXED > 0 {
                let g_wt = wm_d * wt;
                let h_wt = w * wt;
                for i in 0..nvar {
                    let xi = x[i];
                    u_acc[i] += g_wt * xi;
                    let h_xi = h_wt * xi;
                    for j in 0..=i {
                        imat_acc[i * nvar + j] += h_xi * x[j];
                    }
                }
                if has_scale {
                    let wz_dm = w * (z + 1.0) - d;
                    let s_wt = wz_dm * wt;
                    us += wt * (wm_d * z - d);
                    for j in 0..nvar {
                        ms_acc[j] += s_wt * x[j];
                    }
                    mss += s_wt * z;
                }
            } else {
                let dg_w = wm_d * inv_sigma * wt;
                let h_w = w * inv_sigma2 * wt;
                for i in 0..nvar {
                    let xi = x[i];
                    u[i] += dg_w * xi;
                    let h_xi = h_w * xi;
                    let base = i * nvar2;
                    for j in 0..=i {
                        imat[base + j] += h_xi * x[j];
                    }
                }
                if has_scale {
                    let wz_dm = w * (z + 1.0) - d;
                    u[nvar] += wt * (wm_d * z - d);
                    let dsg_w = wz_dm * inv_sigma * wt;
                    let base = nvar * nvar2;
                    for j in 0..nvar {
                        imat[base + j] += dsg_w * x[j];
                    }
                    imat[base + nvar] += wt * z * wz_dm;
                }
            }
        }
        pos += len;
    }
    if FIXED > 0 {
        for i in 0..nvar {
            u[i] += u_acc[i] * inv_sigma;
            let base = i * nvar2;
            for j in 0..=i {
                imat[base + j] += imat_acc[i * nvar + j] * inv_sigma2;
            }
        }
        if has_scale {
            u[nvar] += us;
            let row = nvar * nvar2;
            for j in 0..nvar {
                imat[row + j] += ms_acc[j] * inv_sigma;
            }
            imat[row + nvar] += mss;
        }
    }
    loglik
}

/// Branchless 64-row blocked Weibull / ExtremeValue sweep over `[start..end)`
/// when all rows have `status` in `{0, 1}`, `!with_jj`, and `nstrat <= 1`.
fn sweep_extreme_value_binary_range(
    slices: SweepSlices<'_>,
    start: usize,
    end: usize,
    beta: &[f64],
    scales: &StratumScales,
    u: &mut [f64],
    imat: &mut [f64],
) -> f64 {
    match slices.nvar {
        1 => sweep_extreme_value_binary_impl::<1>(slices, start, end, beta, scales, u, imat),
        2 => sweep_extreme_value_binary_impl::<2>(slices, start, end, beta, scales, u, imat),
        3 => sweep_extreme_value_binary_impl::<3>(slices, start, end, beta, scales, u, imat),
        4 => sweep_extreme_value_binary_impl::<4>(slices, start, end, beta, scales, u, imat),
        _ => sweep_extreme_value_binary_impl::<0>(slices, start, end, beta, scales, u, imat),
    }
}

/// Computes `block += alpha * rows' diag(weights) rows`, splitting rows across
/// Rayon threads when `rows.nrows() >= GRAM_PARALLEL_THRESHOLD`.
pub(crate) fn add_weighted_gram_parallel(
    block: &mut Array2<f64>,
    rows: ArrayView2<'_, f64>,
    weights: &[f64],
    alpha: f64,
    scratch: &mut Option<Array2<f64>>,
) {
    let n = rows.nrows();
    let nvar = rows.ncols();
    if n < GRAM_PARALLEL_THRESHOLD {
        let buf = match scratch {
            Some(existing) if existing.ncols() == nvar && existing.nrows() >= n.max(1) => existing,
            slot => slot.insert(gram_scratch(n, nvar)),
        };
        add_weighted_gram(block, rows, weights, alpha, buf);
        return;
    }
    let chunks = rayon::current_num_threads().clamp(2, 16);
    let chunk_size = n.div_ceil(chunks).max(512);
    let partials: Vec<Array2<f64>> = (0..n)
        .into_par_iter()
        .step_by(chunk_size)
        .map(|start| {
            let end = (start + chunk_size).min(n);
            let mut local = Array2::zeros((nvar, nvar));
            let mut local_scratch = gram_scratch(end - start, nvar);
            add_weighted_gram(
                &mut local,
                rows.slice(s![start..end, ..]),
                &weights[start..end],
                alpha,
                &mut local_scratch,
            );
            local
        })
        .collect();
    // Deterministic chunk order accumulation.
    for local in partials {
        *block += &local;
    }
}

pub(crate) struct SurvregKernel<'a> {
    pub y1: &'a [f64],
    pub y2: &'a [f64],
    pub status: &'a [i32],
    pub covariates: ArrayView2<'a, f64>,
    pub weights: &'a [f64],
    pub offset: &'a [f64],
    pub strata: &'a [usize],
    pub nstrat: usize,
    pub distribution: &'a dyn SurvregDensitySource,
}

pub(crate) struct SurvregLikelihood {
    pub loglik: f64,
    pub u: Vec<f64>,
    pub imat: Array2<f64>,
    pub jj: Option<Array2<f64>>,
}

#[derive(Debug, Clone, Copy)]
struct Contribution {
    g: f64,
    dg: f64,
    ddg: f64,
    dsig: f64,
    ddsig: f64,
    dsg: f64,
}

impl Contribution {
    #[inline(always)]
    fn small(dg: f64, ddg: f64) -> Self {
        Self {
            g: SMALL,
            dg,
            ddg,
            dsig: 0.0,
            ddsig: 0.0,
            dsg: 0.0,
        }
    }

    /// `log_sigma` is `sigma.ln()`, computed once per scale parameter.
    #[inline(always)]
    fn exact_from(funs: [f64; 4], z: f64, sz: f64, sigma: f64, log_sigma: f64) -> Self {
        if funs[1] <= 0.0 {
            return Self::small(-z / sigma, -1.0 / sigma);
        }
        let g = funs[1].ln() - log_sigma;
        let temp = funs[2] / sigma;
        let temp2 = funs[3] / (sigma * sigma);
        let dg = -temp;
        let dsig = -temp * sz;
        Self {
            g,
            dg,
            ddg: temp2 - dg * dg,
            dsg: sz * temp2 - dg * (dsig + 1.0),
            ddsig: sz * sz * temp2 - dsig * (1.0 + dsig),
            dsig: dsig - 1.0,
        }
    }

    #[inline(always)]
    fn right_from(funs: [f64; 4], z: f64, sz: f64, sigma: f64) -> Self {
        if funs[1] <= 0.0 {
            return Self::small(z / sigma, 0.0);
        }
        let temp = -funs[2] / (funs[1] * sigma);
        let temp2 = -funs[3] / (funs[1] * sigma * sigma);
        Self::censored(funs[1].ln(), temp, temp2, sz)
    }

    #[inline(always)]
    fn left_from(funs: [f64; 4], z: f64, sz: f64, sigma: f64) -> Self {
        if funs[0] <= 0.0 {
            return Self::small(-z / sigma, 0.0);
        }
        let temp = funs[2] / (funs[0] * sigma);
        let temp2 = funs[3] / (funs[0] * sigma * sigma);
        Self::censored(funs[0].ln(), temp, temp2, sz)
    }

    #[inline(always)]
    fn censored(g: f64, temp: f64, temp2: f64, sz: f64) -> Self {
        let dg = -temp;
        let dsig = -temp * sz;
        Self {
            g,
            dg,
            ddg: temp2 - dg * dg,
            dsig,
            ddsig: sz * sz * temp2 - dsig * (1.0 + dsig),
            dsg: sz * temp2 - dg * (dsig + 1.0),
        }
    }

    #[inline(always)]
    fn interval_from(funs: [f64; 4], ufun: [f64; 4], z: f64, zu: f64, sigma: f64) -> Self {
        let temp = if z > 0.0 {
            funs[1] - ufun[1]
        } else {
            ufun[0] - funs[0]
        };
        if temp <= 0.0 {
            return Self::small(1.0, 0.0);
        }
        let sig2 = 1.0 / (sigma * sigma);
        let dg = -(ufun[2] - funs[2]) / (temp * sigma);
        let dsig = (z * funs[2] - zu * ufun[2]) / temp;
        Self {
            g: temp.ln(),
            dg,
            ddg: (ufun[3] - funs[3]) * sig2 / temp - dg * dg,
            dsig,
            ddsig: (zu * zu * ufun[3] - z * z * funs[3]) / temp - dsig * (1.0 + dsig),
            dsg: (zu * ufun[3] - z * funs[3]) / (temp * sigma) - dg * (dsig + 1.0),
        }
    }

    fn accumulate(
        &self,
        x: &[f64],
        scale: Option<usize>,
        w: f64,
        u: &mut [f64],
        imat: &mut [f64],
        mut jj: Option<&mut [f64]>,
    ) {
        let nvar2 = u.len();
        for (i, &xi) in x.iter().enumerate() {
            let temp = self.dg * xi * w;
            u[i] += temp;
            let lower = i * nvar2..i * nvar2 + i + 1;
            match jj.as_deref_mut() {
                None => {
                    for (m, &xj) in imat[lower].iter_mut().zip(x) {
                        *m -= xi * xj * self.ddg * w;
                    }
                }
                Some(jj) => {
                    for ((m, q), &xj) in imat[lower.clone()].iter_mut().zip(&mut jj[lower]).zip(x) {
                        *m -= xi * xj * self.ddg * w;
                        *q += temp * xj * self.dg;
                    }
                }
            }
        }
        if let Some(k) = scale {
            self.accumulate_scale(x, k, w, u, imat, jj);
        }
    }

    /// [`Self::accumulate`] without the covariate block of `imat` and `jj`, which
    /// [`SurvregKernel::finish_gram`] adds as matrix products: the
    /// score and the scale parameter's terms, with the same arithmetic.
    fn accumulate_outside_block(
        &self,
        x: &[f64],
        scale: Option<usize>,
        w: f64,
        u: &mut [f64],
        imat: &mut [f64],
        jj: Option<&mut [f64]>,
    ) {
        for (score, &xi) in u.iter_mut().zip(x) {
            let temp = self.dg * xi * w;
            *score += temp;
        }
        if let Some(k) = scale {
            self.accumulate_scale(x, k, w, u, imat, jj);
        }
    }

    // Inlined into both sweeps' per-observation loops, where the fits with few
    // covariates spend their time.
    #[inline(always)]
    fn accumulate_scale(
        &self,
        x: &[f64],
        k: usize,
        w: f64,
        u: &mut [f64],
        imat: &mut [f64],
        jj: Option<&mut [f64]>,
    ) {
        let nvar2 = u.len();
        let row = k * nvar2..k * nvar2 + x.len();
        u[k] += w * self.dsig;
        for (m, &xi) in imat[row.clone()].iter_mut().zip(x) {
            *m -= self.dsg * xi * w;
        }
        imat[k * nvar2 + k] -= self.ddsig * w;
        if let Some(jj) = jj {
            for (q, &xi) in jj[row].iter_mut().zip(x) {
                *q += self.dsig * xi * self.dg * w;
            }
            jj[k * nvar2 + k] += self.dsig * self.dsig * w;
        }
    }
}

pub(crate) struct SparseFrailty<'a> {
    pub group: &'a [usize],
    pub nf: usize,
}

pub(crate) struct BlockLikelihood {
    pub at: Vec<f64>,
    pub loglik: f64,
    pub u: Vec<f64>,
    pub hmat: Array2<f64>,
    pub fdiag: Vec<f64>,
    pub jj: Array2<f64>,
    pub jdiag: Vec<f64>,
    pub has_jj: bool,
}

impl BlockLikelihood {
    pub(crate) fn new(nf: usize, nvar2: usize) -> Self {
        Self {
            at: Vec::new(),
            loglik: 0.0,
            u: vec![0.0; nf + nvar2],
            hmat: Array2::zeros((nvar2, nf + nvar2)),
            fdiag: vec![0.0; nf],
            jj: Array2::zeros((nvar2, nf + nvar2)),
            jdiag: vec![0.0; nf],
            has_jj: false,
        }
    }
}

/// `exp(log scale)` and its logarithm for every scale parameter of one evaluation.
///
/// R's `survreg6` recomputes both for every observation; they depend only on the
/// stratum, so computing them once gives the same values without `2n` calls to
/// `exp` and `ln` per likelihood evaluation.
struct StratumScales {
    sigma: Vec<f64>,
    log_sigma: Vec<f64>,
    inv_sigma: Vec<f64>,
    inv_sigma2: Vec<f64>,
}

impl StratumScales {
    fn new(log_scales: &[f64]) -> Self {
        let sigma: Vec<f64> = log_scales.iter().map(|value| value.exp()).collect();
        let log_sigma = sigma.iter().map(|value| value.ln()).collect();
        let inv_sigma: Vec<f64> = sigma.iter().map(|&s| 1.0 / s).collect();
        let inv_sigma2: Vec<f64> = inv_sigma.iter().map(|&is| is * is).collect();
        Self {
            sigma,
            log_sigma,
            inv_sigma,
            inv_sigma2,
        }
    }

    /// True iff `1 / sigma`, `1 / sigma^2`, and `ln(sigma)` are finite for
    /// every stratum, ensuring `sz * inv_sigma` cannot spuriously overflow on
    /// subnormal or non-finite scales.
    #[inline]
    fn all_finite(&self) -> bool {
        self.inv_sigma.iter().all(|v| v.is_finite())
            && self.inv_sigma2.iter().all(|v| v.is_finite())
            && self.log_sigma.iter().all(|v| v.is_finite())
    }
}

/// Sync view of `SurvregKernel`'s data slices (without `dyn SurvregDensitySource`)
/// for Rayon-parallel builtin likelihood sweeps.
#[derive(Clone, Copy)]
struct SweepSlices<'a> {
    y1: &'a [f64],
    y2: &'a [f64],
    status: &'a [i32],
    design: &'a [f64],
    weights: &'a [f64],
    offset: &'a [f64],
    strata: &'a [usize],
    nvar: usize,
    nstrat: usize,
    nvar2: usize,
}

impl<'a> SweepSlices<'a> {
    #[inline(always)]
    fn stratum(self, person: usize) -> usize {
        if self.nstrat > 1 {
            self.strata[person]
        } else {
            0
        }
    }

    #[inline(always)]
    fn contribution_fast<K: BuiltinKernel>(
        self,
        kernel: K,
        person: usize,
        eta: f64,
        scales: &StratumScales,
        stratum: usize,
    ) -> Contribution {
        let sigma = scales.sigma[stratum];
        let inv_sigma = scales.inv_sigma[stratum];
        let inv_sigma2 = scales.inv_sigma2[stratum];
        let sz = self.y1[person] - eta;
        let z = sz * inv_sigma;
        match self.status[person] {
            1 => {
                let log_sigma = scales.log_sigma[stratum];
                if let Some([g, dg, ddg, dsig, ddsig, dsg]) =
                    kernel.direct_exact(z, inv_sigma, inv_sigma2, log_sigma)
                {
                    Contribution {
                        g,
                        dg,
                        ddg,
                        dsig,
                        ddsig,
                        dsg,
                    }
                } else {
                    Contribution::exact_from(kernel.exact(z), z, sz, sigma, log_sigma)
                }
            }
            0 => {
                if let Some([g, dg, ddg, dsig, ddsig, dsg]) =
                    kernel.direct_right(z, inv_sigma, inv_sigma2)
                {
                    Contribution {
                        g,
                        dg,
                        ddg,
                        dsig,
                        ddsig,
                        dsg,
                    }
                } else {
                    Contribution::right_from(kernel.censored_right(z), z, sz, sigma)
                }
            }
            2 => Contribution::left_from(kernel.censored_left(z), z, sz, sigma),
            _ => {
                let zu = (self.y2[person] - eta) * inv_sigma;
                Contribution::interval_from(kernel.censored(z), kernel.censored(zu), z, zu, sigma)
            }
        }
    }

    #[inline(always)]
    fn loglik_fast<K: BuiltinKernel>(
        self,
        kernel: K,
        person: usize,
        eta: f64,
        scales: &StratumScales,
        stratum: usize,
    ) -> f64 {
        let inv_sigma = scales.inv_sigma[stratum];
        let sz = self.y1[person] - eta;
        let z = sz * inv_sigma;
        match self.status[person] {
            1 => {
                let log_sigma = scales.log_sigma[stratum];
                if let Some(g) = kernel.direct_exact_g(z, log_sigma) {
                    g
                } else {
                    let f = kernel.exact(z)[1];
                    if f <= 0.0 { SMALL } else { f.ln() - log_sigma }
                }
            }
            0 => {
                if let Some(g) = kernel.direct_right_g(z) {
                    g
                } else {
                    let s = kernel.censored_right(z)[1];
                    if s <= 0.0 { SMALL } else { s.ln() }
                }
            }
            2 => {
                let c = kernel.censored_left(z)[0];
                if c <= 0.0 { SMALL } else { c.ln() }
            }
            _ => {
                let zu = (self.y2[person] - eta) * inv_sigma;
                let funs = kernel.censored(z);
                let ufun = kernel.censored(zu);
                let temp = if z > 0.0 {
                    funs[1] - ufun[1]
                } else {
                    ufun[0] - funs[0]
                };
                if temp <= 0.0 { SMALL } else { temp.ln() }
            }
        }
    }

    #[inline(always)]
    fn block_eta(
        self,
        person: usize,
        x: &[f64],
        beta: &[f64],
        frailty: Option<&SparseFrailty<'_>>,
    ) -> f64 {
        let nf = frailty.map_or(0, |f| f.nf);
        let nvar = x.len();
        let mut eta = 0.0;
        for (xi, b) in x.iter().zip(&beta[nf..nf + nvar]) {
            eta += b * xi;
        }
        eta += self.offset[person];
        if let Some(frailty) = frailty {
            eta += beta[frailty.group[person]];
        }
        eta
    }
}

enum Contributions<'a> {
    Builtin(&'a SurvregDistribution),
    Batch(Vec<Contribution>),
}

/// Each observation's terms for [`SurvregKernel::likelihood_sweep`]. A trait with an
/// `#[inline(always)]` method rather than a closure: the sweep calls it from both its
/// scalar and its Gram loop, and a closure with two call sites is left to the
/// inliner, which stops inlining the family's kernel into the loops.
trait ObservationTerms {
    fn terms(&self, person: usize, stratum: usize, x: &[f64]) -> Contribution;
}

/// Terms evaluated in a batch beforehand (a user-supplied density).
struct BatchTerms<'a>(&'a [Contribution]);

impl ObservationTerms for BatchTerms<'_> {
    #[inline(always)]
    fn terms(&self, person: usize, _stratum: usize, _x: &[f64]) -> Contribution {
        self.0[person]
    }
}

/// Terms of a builtin family at the linear predictor of `beta`.
struct BuiltinTerms<'a, 'k, K> {
    survreg: &'a SurvregKernel<'k>,
    kernel: K,
    beta: &'a [f64],
    scales: &'a StratumScales,
}

impl<K: BuiltinKernel> ObservationTerms for BuiltinTerms<'_, '_, K> {
    #[inline(always)]
    fn terms(&self, person: usize, stratum: usize, x: &[f64]) -> Contribution {
        let eta = self.survreg.offset[person]
            + x.iter()
                .zip(&self.beta[..x.len()])
                .map(|(x, b)| x * b)
                .sum::<f64>();
        self.survreg
            .builtin_contribution(self.kernel, person, eta, self.scales, stratum)
    }
}

impl SurvregKernel<'_> {
    pub(crate) fn n(&self) -> usize {
        self.y1.len()
    }

    pub(crate) fn nvar(&self) -> usize {
        self.covariates.ncols()
    }

    pub(crate) fn nvar2(&self) -> usize {
        self.nvar() + self.nstrat
    }

    fn stratum(&self, person: usize) -> usize {
        if self.nstrat > 1 {
            self.strata[person]
        } else {
            0
        }
    }

    /// The scales of `beta`, whose log-scale parameters follow `nf` frailty and
    /// `nvar` regression coefficients (one, fixed or estimated, without strata).
    fn scales(&self, beta: &[f64], nf: usize) -> StratumScales {
        let first = nf + self.nvar();
        StratumScales::new(&beta[first..first + self.nstrat.max(1)])
    }

    fn slices<'a>(&'a self, design: &'a [f64]) -> SweepSlices<'a> {
        SweepSlices {
            y1: self.y1,
            y2: self.y2,
            status: self.status,
            design,
            weights: self.weights,
            offset: self.offset,
            strata: self.strata,
            nvar: self.nvar(),
            nstrat: self.nstrat,
            nvar2: self.nvar2(),
        }
    }

    pub(crate) fn evaluate(
        &self,
        beta: &[f64],
        with_jj: bool,
    ) -> SurvivalResult<SurvregLikelihood> {
        let mut workspace = SurvregWorkspace::default();
        self.evaluate_with_workspace(beta, with_jj, &mut workspace)
    }

    pub(crate) fn evaluate_with_workspace(
        &self,
        beta: &[f64],
        with_jj: bool,
        workspace: &mut SurvregWorkspace,
    ) -> SurvivalResult<SurvregLikelihood> {
        let nvar = self.nvar();
        debug_assert!(beta.len() > nvar, "beta must carry a log(scale)");
        let design = self.covariates.as_standard_layout();
        let design = design.as_slice().expect("standard layout");
        let scales = self.scales(beta, 0);
        Ok(
            match self.prepare_contributions(beta, None, design, &scales)? {
                Contributions::Batch(rows) => {
                    self.likelihood_sweep(design, with_jj, &BatchTerms(&rows), workspace)
                }
                Contributions::Builtin(distribution) => {
                    let n = self.n();
                    let finite_scales = scales.all_finite();
                    let use_parallel = finite_scales
                        && (n >= PARALLEL_THRESHOLD || n * nvar >= PARALLEL_WORK_THRESHOLD);
                    if finite_scales
                        && distribution.family == SurvregFamily::ExtremeValue
                        && !with_jj
                        && self.nstrat <= 1
                        && nvar < GRAM_MIN_VARIABLES
                        && n >= DIRECT_THRESHOLD
                        && workspace.all_binary_status(self.status)
                    {
                        let slices = self.slices(design);
                        let nvar2 = slices.nvar2;
                        let total = if use_parallel {
                            let n_chunks = rayon::current_num_threads().clamp(2, 16);
                            let chunk_size = n.div_ceil(n_chunks).max(1024);
                            let parts: Vec<SweepSums> = (0..n)
                                .into_par_iter()
                                .step_by(chunk_size)
                                .map(|start| {
                                    let end = (start + chunk_size).min(n);
                                    let mut sums = SweepSums::zeros(nvar2, false);
                                    sums.loglik = sweep_extreme_value_binary_range(
                                        slices,
                                        start,
                                        end,
                                        beta,
                                        &scales,
                                        &mut sums.u,
                                        &mut sums.imat,
                                    );
                                    sums
                                })
                                .collect();
                            SweepSums::reduce(nvar2, false, parts)
                        } else {
                            let mut sums = SweepSums::zeros(nvar2, false);
                            sums.loglik = sweep_extreme_value_binary_range(
                                slices,
                                0,
                                n,
                                beta,
                                &scales,
                                &mut sums.u,
                                &mut sums.imat,
                            );
                            sums
                        };
                        return Ok(total.into_likelihood(nvar2));
                    }
                    with_builtin_kernel!(distribution, kernel => {
                        if use_parallel || (finite_scales && n >= DIRECT_THRESHOLD) {
                            self.likelihood_sweep_builtin(
                                self.slices(design),
                                kernel,
                                beta,
                                &scales,
                                with_jj,
                                use_parallel,
                                workspace,
                            )
                        } else {
                            self.likelihood_sweep(
                                design,
                                with_jj,
                                &BuiltinTerms { survreg: self, kernel, beta, scales: &scales },
                                workspace,
                            )
                        }
                    })
                }
            },
        )
    }

    fn sweep_builtin_gram_chunk<K: BuiltinKernel>(
        slices: SweepSlices<'_>,
        kernel: K,
        beta: &[f64],
        scales: &StratumScales,
        start: usize,
        info_chunk: &mut [f64],
        mut score_chunk: Option<&mut [f64]>,
    ) -> SweepSums {
        let nvar = slices.nvar;
        let nvar2 = slices.nvar2;
        let mut sums = SweepSums::zeros(nvar2, score_chunk.is_some());
        for (local, info_slot) in info_chunk.iter_mut().enumerate() {
            let person = start + local;
            let stratum = slices.stratum(person);
            let x = &slices.design[person * nvar..(person + 1) * nvar];
            let eta = slices.offset[person]
                + x.iter()
                    .zip(&beta[..nvar])
                    .map(|(xv, bv)| xv * bv)
                    .sum::<f64>();
            let c = slices.contribution_fast(kernel, person, eta, scales, stratum);
            let w = slices.weights[person];
            sums.loglik += c.g * w;
            let scale = (slices.nstrat != 0).then_some(nvar + stratum);
            c.accumulate_outside_block(
                x,
                scale,
                w,
                &mut sums.u,
                &mut sums.imat,
                sums.jj.as_deref_mut(),
            );
            *info_slot = c.ddg * w;
            if let Some(sc) = score_chunk.as_deref_mut() {
                sc[local] = c.dg * c.dg * w;
            }
        }
        sums
    }

    fn sweep_builtin_scalar_fixed<const FIXED: usize, K: BuiltinKernel>(
        slices: SweepSlices<'_>,
        kernel: K,
        beta: &[f64],
        scales: &StratumScales,
        start: usize,
        end: usize,
        with_jj: bool,
    ) -> SweepSums {
        let nvar = if FIXED > 0 { FIXED } else { slices.nvar };
        let nvar2 = slices.nvar2;
        let has_scale = slices.nstrat != 0;
        let mut sums = SweepSums::zeros(nvar2, with_jj);
        let mut u_acc = [0.0f64; 4];
        let mut imat_acc = [0.0f64; 16];
        let mut b_acc = [0.0f64; 4];
        if FIXED > 0 {
            b_acc[..FIXED].copy_from_slice(&beta[..FIXED]);
        }
        for person in start..end {
            let stratum = slices.stratum(person);
            let x = &slices.design[person * nvar..(person + 1) * nvar];
            let mut eta = slices.offset[person];
            if FIXED > 0 {
                for j in 0..FIXED {
                    eta += x[j] * b_acc[j];
                }
            } else {
                for j in 0..nvar {
                    eta += x[j] * beta[j];
                }
            }
            let c = slices.contribution_fast(kernel, person, eta, scales, stratum);
            let w = slices.weights[person];
            sums.loglik += c.g * w;
            let scale = has_scale.then_some(nvar + stratum);
            if FIXED > 0 && !with_jj {
                let dgw = c.dg * w;
                let hw = -c.ddg * w;
                for i in 0..nvar {
                    let xi = x[i];
                    u_acc[i] += dgw * xi;
                    let hxi = hw * xi;
                    let base = i * nvar;
                    for j in 0..=i {
                        imat_acc[base + j] += hxi * x[j];
                    }
                }
                if let Some(k) = scale {
                    sums.u[k] += w * c.dsig;
                    let dsgw = -c.dsg * w;
                    let row = k * nvar2;
                    for (dst, &xj) in sums.imat[row..row + nvar].iter_mut().zip(&x[..nvar]) {
                        *dst += dsgw * xj;
                    }
                    sums.imat[row + k] -= c.ddsig * w;
                }
            } else {
                c.accumulate(
                    x,
                    scale,
                    w,
                    &mut sums.u,
                    &mut sums.imat,
                    sums.jj.as_deref_mut(),
                );
            }
        }
        if FIXED > 0 && !with_jj {
            for (i, &ui) in u_acc.iter().enumerate().take(nvar) {
                sums.u[i] += ui;
                let dst_base = i * nvar2;
                let src_base = i * nvar;
                for j in 0..=i {
                    sums.imat[dst_base + j] += imat_acc[src_base + j];
                }
            }
        }
        sums
    }

    /// Direct log-domain builtin sweep (serial for medium `n`, parallel deterministic
    /// chunks for large `n`), using weighted Gram products when `nvar >= GRAM_MIN_VARIABLES`.
    fn likelihood_sweep_builtin<K: BuiltinKernel>(
        &self,
        slices: SweepSlices<'_>,
        kernel: K,
        beta: &[f64],
        scales: &StratumScales,
        with_jj: bool,
        parallel: bool,
        workspace: &mut SurvregWorkspace,
    ) -> SurvregLikelihood {
        let n = slices.y1.len();
        let nvar = slices.nvar;
        let nvar2 = slices.nvar2;
        let chunk_size = if parallel {
            n.div_ceil(rayon::current_num_threads().clamp(2, 16))
                .max(1024)
        } else {
            n
        };

        if nvar >= GRAM_MIN_VARIABLES {
            workspace.info_weights.resize(n, 0.0);
            if with_jj {
                workspace.score_weights.resize(n, 0.0);
            } else {
                workspace.score_weights.clear();
            }
            let total = if parallel {
                let parts: Vec<SweepSums> = if with_jj {
                    workspace
                        .info_weights
                        .par_chunks_mut(chunk_size)
                        .zip(workspace.score_weights.par_chunks_mut(chunk_size))
                        .enumerate()
                        .map(|(idx, (ic, sc))| {
                            Self::sweep_builtin_gram_chunk(
                                slices,
                                kernel,
                                beta,
                                scales,
                                idx * chunk_size,
                                ic,
                                Some(sc),
                            )
                        })
                        .collect()
                } else {
                    workspace
                        .info_weights
                        .par_chunks_mut(chunk_size)
                        .enumerate()
                        .map(|(idx, ic)| {
                            Self::sweep_builtin_gram_chunk(
                                slices,
                                kernel,
                                beta,
                                scales,
                                idx * chunk_size,
                                ic,
                                None,
                            )
                        })
                        .collect()
                };
                SweepSums::reduce(nvar2, with_jj, parts)
            } else {
                Self::sweep_builtin_gram_chunk(
                    slices,
                    kernel,
                    beta,
                    scales,
                    0,
                    &mut workspace.info_weights,
                    with_jj.then_some(workspace.score_weights.as_mut_slice()),
                )
            };
            if let Some(likelihood) = self.finish_gram(
                slices.design,
                total,
                &workspace.info_weights,
                &workspace.score_weights,
                &mut workspace.gram_scratch,
            ) {
                return likelihood;
            }
        }

        let run_scalar = |start: usize, end: usize| match nvar {
            1 => Self::sweep_builtin_scalar_fixed::<1, _>(
                slices, kernel, beta, scales, start, end, with_jj,
            ),
            2 => Self::sweep_builtin_scalar_fixed::<2, _>(
                slices, kernel, beta, scales, start, end, with_jj,
            ),
            3 => Self::sweep_builtin_scalar_fixed::<3, _>(
                slices, kernel, beta, scales, start, end, with_jj,
            ),
            4 => Self::sweep_builtin_scalar_fixed::<4, _>(
                slices, kernel, beta, scales, start, end, with_jj,
            ),
            _ => Self::sweep_builtin_scalar_fixed::<0, _>(
                slices, kernel, beta, scales, start, end, with_jj,
            ),
        };
        let total = if parallel {
            let parts: Vec<SweepSums> = (0..n)
                .into_par_iter()
                .step_by(chunk_size)
                .map(|start| run_scalar(start, (start + chunk_size).min(n)))
                .collect();
            SweepSums::reduce(nvar2, with_jj, parts)
        } else {
            run_scalar(0, n)
        };
        total.into_likelihood(nvar2)
    }

    /// `survreg6`'s sweep over the observations: the log-likelihood, score,
    /// information and (with `with_jj`) the sum of squared scores, with
    /// `terms.terms(person, stratum, x)` giving each observation's terms.
    /// With [`GRAM_MIN_VARIABLES`] or more covariates the covariate block of
    /// the information comes from matrix products ([`Self::finish_gram`]).
    fn likelihood_sweep<T: ObservationTerms + Sync>(
        &self,
        design: &[f64],
        with_jj: bool,
        terms: &T,
        workspace: &mut SurvregWorkspace,
    ) -> SurvregLikelihood {
        if self.nvar() >= GRAM_MIN_VARIABLES
            && let Some(likelihood) = self.likelihood_sweep_gram(design, with_jj, terms, workspace)
        {
            return likelihood;
        }
        self.likelihood_sweep_scalar(design, with_jj, terms)
    }

    fn sweep_chunk_scalar<T: ObservationTerms>(
        &self,
        design: &[f64],
        range: std::ops::Range<usize>,
        with_jj: bool,
        terms: &T,
    ) -> SweepSums {
        let nvar = self.nvar();
        let nvar2 = self.nvar2();
        let mut loglik = 0.0;
        let mut u = vec![0.0; nvar2];
        let mut imat = vec![0.0; nvar2 * nvar2];
        let mut jj = with_jj.then(|| vec![0.0; nvar2 * nvar2]);
        for person in range {
            let stratum = self.stratum(person);
            let x = &design[person * nvar..(person + 1) * nvar];
            let contribution = terms.terms(person, stratum, x);
            let w = self.weights[person];
            loglik += contribution.g * w;
            let scale = (self.nstrat != 0).then_some(nvar + stratum);
            contribution.accumulate(x, scale, w, &mut u, &mut imat, jj.as_deref_mut());
        }
        SweepSums {
            loglik,
            u,
            imat,
            jj,
        }
    }

    fn reduce_sweep_chunks(chunks: Vec<SweepSums>, nvar2: usize, with_jj: bool) -> SweepSums {
        let mut loglik = 0.0;
        let mut u = vec![0.0; nvar2];
        let mut imat = vec![0.0; nvar2 * nvar2];
        let mut jj = with_jj.then(|| vec![0.0; nvar2 * nvar2]);
        for chunk in chunks {
            loglik += chunk.loglik;
            for (dst, src) in u.iter_mut().zip(chunk.u) {
                *dst += src;
            }
            for (dst, src) in imat.iter_mut().zip(chunk.imat) {
                *dst += src;
            }
            if let (Some(dst_jj), Some(src_jj)) = (jj.as_deref_mut(), chunk.jj) {
                for (dst, src) in dst_jj.iter_mut().zip(src_jj) {
                    *dst += src;
                }
            }
        }
        SweepSums {
            loglik,
            u,
            imat,
            jj,
        }
    }

    /// The sweep of [`Self::likelihood_sweep`] that leaves the covariate blocks to
    /// [`Self::finish_gram`], or `None` when that declines.
    fn likelihood_sweep_gram<T: ObservationTerms + Sync>(
        &self,
        design: &[f64],
        with_jj: bool,
        terms: &T,
        workspace: &mut SurvregWorkspace,
    ) -> Option<SurvregLikelihood> {
        let nvar = self.nvar();
        let nvar2 = self.nvar2();
        let n = self.n();
        if n >= PARALLEL_SWEEP_THRESHOLD {
            let n_chunks = n.div_ceil(PARALLEL_SWEEP_CHUNK);
            let mut information_weights = vec![0.0; n];
            let mut score_weights = vec![0.0; if with_jj { n } else { 0 }];
            let chunks: Vec<SweepSums> = if with_jj {
                information_weights
                    .par_chunks_mut(PARALLEL_SWEEP_CHUNK)
                    .zip(score_weights.par_chunks_mut(PARALLEL_SWEEP_CHUNK))
                    .enumerate()
                    .map(|(chunk_idx, (info_slice, score_slice))| {
                        let start = chunk_idx * PARALLEL_SWEEP_CHUNK;
                        let mut loglik = 0.0;
                        let mut u = vec![0.0; nvar2];
                        let mut imat = vec![0.0; nvar2 * nvar2];
                        let mut jj = vec![0.0; nvar2 * nvar2];
                        for (offset, (iw, sw)) in info_slice
                            .iter_mut()
                            .zip(score_slice.iter_mut())
                            .enumerate()
                        {
                            let person = start + offset;
                            let stratum = self.stratum(person);
                            let x = &design[person * nvar..(person + 1) * nvar];
                            let contribution = terms.terms(person, stratum, x);
                            let w = self.weights[person];
                            loglik += contribution.g * w;
                            let scale = (self.nstrat != 0).then_some(nvar + stratum);
                            contribution.accumulate_outside_block(
                                x,
                                scale,
                                w,
                                &mut u,
                                &mut imat,
                                Some(&mut jj),
                            );
                            *iw = contribution.ddg * w;
                            *sw = contribution.dg * contribution.dg * w;
                        }
                        SweepSums {
                            loglik,
                            u,
                            imat,
                            jj: Some(jj),
                        }
                    })
                    .collect()
            } else {
                information_weights
                    .par_chunks_mut(PARALLEL_SWEEP_CHUNK)
                    .enumerate()
                    .map(|(chunk_idx, info_slice)| {
                        let start = chunk_idx * PARALLEL_SWEEP_CHUNK;
                        let mut loglik = 0.0;
                        let mut u = vec![0.0; nvar2];
                        let mut imat = vec![0.0; nvar2 * nvar2];
                        for (offset, iw) in info_slice.iter_mut().enumerate() {
                            let person = start + offset;
                            let stratum = self.stratum(person);
                            let x = &design[person * nvar..(person + 1) * nvar];
                            let contribution = terms.terms(person, stratum, x);
                            let w = self.weights[person];
                            loglik += contribution.g * w;
                            let scale = (self.nstrat != 0).then_some(nvar + stratum);
                            contribution
                                .accumulate_outside_block(x, scale, w, &mut u, &mut imat, None);
                            *iw = contribution.ddg * w;
                        }
                        SweepSums {
                            loglik,
                            u,
                            imat,
                            jj: None,
                        }
                    })
                    .collect()
            };
            debug_assert_eq!(chunks.len(), n_chunks);
            let sums = Self::reduce_sweep_chunks(chunks, nvar2, with_jj);
            return self.finish_gram(
                design,
                sums,
                &information_weights,
                &score_weights,
                &mut workspace.gram_scratch,
            );
        }

        let mut loglik = 0.0;
        let mut u = vec![0.0; nvar2];
        let mut imat = vec![0.0; nvar2 * nvar2];
        let mut jj = with_jj.then(|| vec![0.0; nvar2 * nvar2]);
        workspace.info_weights.clear();
        workspace.info_weights.reserve(n);
        workspace.score_weights.clear();
        if with_jj {
            workspace.score_weights.reserve(n);
        }
        for person in 0..n {
            let stratum = self.stratum(person);
            let x = &design[person * nvar..(person + 1) * nvar];
            let contribution = terms.terms(person, stratum, x);
            let w = self.weights[person];
            loglik += contribution.g * w;
            let scale = (self.nstrat != 0).then_some(nvar + stratum);
            contribution.accumulate_outside_block(
                x,
                scale,
                w,
                &mut u,
                &mut imat,
                jj.as_deref_mut(),
            );
            workspace.info_weights.push(contribution.ddg * w);
            if with_jj {
                workspace
                    .score_weights
                    .push(contribution.dg * contribution.dg * w);
            }
        }
        self.finish_gram(
            design,
            SweepSums {
                loglik,
                u,
                imat,
                jj,
            },
            &workspace.info_weights,
            &workspace.score_weights,
            &mut workspace.gram_scratch,
        )
    }

    /// R's sweep, adding each observation's terms to running sums (chunked in
    /// parallel on large inputs and folded in chunk order for determinism).
    fn likelihood_sweep_scalar<T: ObservationTerms + Sync>(
        &self,
        design: &[f64],
        with_jj: bool,
        terms: &T,
    ) -> SurvregLikelihood {
        let n = self.n();
        let nvar2 = self.nvar2();
        let sums = if n >= PARALLEL_SWEEP_THRESHOLD {
            let n_chunks = n.div_ceil(PARALLEL_SWEEP_CHUNK);
            let chunks: Vec<SweepSums> = (0..n_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    let start = chunk_idx * PARALLEL_SWEEP_CHUNK;
                    let end = (start + PARALLEL_SWEEP_CHUNK).min(n);
                    self.sweep_chunk_scalar(design, start..end, with_jj, terms)
                })
                .collect();
            Self::reduce_sweep_chunks(chunks, nvar2, with_jj)
        } else {
            self.sweep_chunk_scalar(design, 0..n, with_jj, terms)
        };

        SurvregLikelihood {
            loglik: sums.loglik,
            u: sums.u,
            imat: symmetric_from_lower(nvar2, sums.imat),
            jj: sums.jj.map(|jj| symmetric_from_lower(nvar2, jj)),
        }
    }

    /// Adds the covariate block `x' diag(w ddg) x` of the information, and with
    /// `jj` `x' diag(w dg^2) x` of the squared scores, as weighted Gram
    /// matrices: `O(n p^2)` through `matrixmultiply` instead of scalar sums.
    /// The log-likelihood, score and scale-parameter terms are the running
    /// sums', bit for bit. `None` when a weight or entry is not finite, so that
    /// the running-sum sweep keeps its arithmetic there.
    fn finish_gram(
        &self,
        design: &[f64],
        sums: SweepSums,
        information_weights: &[f64],
        score_weights: &[f64],
        scratch: &mut Option<Array2<f64>>,
    ) -> Option<SurvregLikelihood> {
        let nvar = self.nvar();
        let nvar2 = self.nvar2();
        let SweepSums {
            loglik,
            u,
            mut imat,
            mut jj,
        } = sums;
        if !information_weights
            .iter()
            .chain(score_weights)
            .all(|value| value.is_finite())
        {
            return None;
        }
        let rows = ArrayView2::from_shape((self.n(), nvar), design)
            .expect("one design row per observation");
        let mut block = Array2::zeros((nvar, nvar));
        add_weighted_gram_parallel(&mut block, rows, information_weights, -1.0, scratch);
        for i in 0..nvar {
            for j in 0..=i {
                imat[i * nvar2 + j] += block[[i, j]];
            }
        }
        if let Some(jj) = jj.as_deref_mut() {
            block.fill(0.0);
            add_weighted_gram_parallel(&mut block, rows, score_weights, 1.0, scratch);
            for i in 0..nvar {
                for j in 0..=i {
                    jj[i * nvar2 + j] += block[[i, j]];
                }
            }
        }
        let lower_finite = |values: &[f64]| {
            (0..nvar2).all(|i| {
                values[i * nvar2..=i * nvar2 + i]
                    .iter()
                    .all(|v| v.is_finite())
            })
        };
        if !loglik.is_finite()
            || !lower_finite(&imat)
            || jj.as_deref().is_some_and(|jj| !lower_finite(jj))
        {
            return None;
        }
        Some(SurvregLikelihood {
            loglik,
            u,
            imat: symmetric_from_lower(nvar2, imat),
            jj: jj.map(|jj| symmetric_from_lower(nvar2, jj)),
        })
    }

    /// One observation's terms under a builtin family at linear predictor
    /// `eta`.  Generic over the family so that the kernel inlines into the
    /// sweep that calls it.
    #[inline(always)]
    fn builtin_contribution<K: BuiltinKernel>(
        &self,
        kernel: K,
        person: usize,
        eta: f64,
        scales: &StratumScales,
        stratum: usize,
    ) -> Contribution {
        let sigma = scales.sigma[stratum];
        let sz = self.y1[person] - eta;
        let z = sz / sigma;
        match self.status[person] {
            1 => Contribution::exact_from(kernel.exact(z), z, sz, sigma, scales.log_sigma[stratum]),
            0 => Contribution::right_from(kernel.censored_right(z), z, sz, sigma),
            2 => Contribution::left_from(kernel.censored_left(z), z, sz, sigma),
            _ => {
                let zu = (self.y2[person] - eta) / sigma;
                Contribution::interval_from(kernel.censored(z), kernel.censored(zu), z, zu, sigma)
            }
        }
    }

    fn prepare_contributions(
        &self,
        beta: &[f64],
        frailty: Option<&SparseFrailty<'_>>,
        design: &[f64],
        scales: &StratumScales,
    ) -> SurvivalResult<Contributions<'_>> {
        if let Some(distribution) = self.distribution.builtin() {
            return Ok(Contributions::Builtin(distribution));
        }
        let n = self.n();
        let nvar = self.nvar();
        let mut z = vec![0.0; n + self.status.iter().filter(|&&s| s == 3).count()];
        let mut upper_index = n;
        for person in 0..n {
            let x = &design[person * nvar..(person + 1) * nvar];
            let eta = self.block_eta(person, x, beta, frailty);
            let sigma = scales.sigma[self.stratum(person)];
            z[person] = (self.y1[person] - eta) / sigma;
            if self.status[person] == 3 {
                z[upper_index] = (self.y2[person] - eta) / sigma;
                upper_index += 1;
            }
        }
        let values = self.distribution.density_batch(&z)?;
        check_density_batch(&values, z.len())?;
        let mut upper_index = n;
        let mut rows = Vec::with_capacity(n);
        for person in 0..n {
            let d = values[person];
            let stratum = self.stratum(person);
            let sigma = scales.sigma[stratum];
            let sz = z[person] * sigma;
            let row = match self.status[person] {
                1 => Contribution::exact_from(
                    d.density_kernel(),
                    z[person],
                    sz,
                    sigma,
                    scales.log_sigma[stratum],
                ),
                0 => Contribution::right_from(d.distribution_kernel(), z[person], sz, sigma),
                2 => Contribution::left_from(d.distribution_kernel(), z[person], sz, sigma),
                _ => {
                    let row = Contribution::interval_from(
                        d.distribution_kernel(),
                        values[upper_index].distribution_kernel(),
                        z[person],
                        z[upper_index],
                        sigma,
                    );
                    upper_index += 1;
                    row
                }
            };
            rows.push(row);
        }
        Ok(Contributions::Batch(rows))
    }

    fn block_eta(
        &self,
        person: usize,
        x: &[f64],
        beta: &[f64],
        frailty: Option<&SparseFrailty<'_>>,
    ) -> f64 {
        let nf = frailty.map_or(0, |f| f.nf);
        let nvar = x.len();
        let mut eta = 0.0;
        for (xi, b) in x.iter().zip(&beta[nf..nf + nvar]) {
            eta += b * xi;
        }
        eta += self.offset[person];
        if let Some(frailty) = frailty {
            eta += beta[frailty.group[person]];
        }
        eta
    }

    pub(crate) fn evaluate_blocks(
        &self,
        beta: &[f64],
        frailty: Option<&SparseFrailty<'_>>,
        with_jj: bool,
        out: &mut BlockLikelihood,
    ) -> SurvivalResult<()> {
        let nf = frailty.map_or(0, |f| f.nf);
        let design = self.covariates.as_standard_layout();
        let design = design.as_slice().expect("standard layout");
        let scales = self.scales(beta, nf);
        let contributions = self.prepare_contributions(beta, frailty, design, &scales)?;
        out.at.clear();
        out.at.extend_from_slice(beta);
        out.u.fill(0.0);
        out.fdiag.fill(0.0);
        out.hmat.fill(0.0);
        if with_jj {
            out.jdiag.fill(0.0);
            out.jj.fill(0.0);
        }
        out.has_jj = with_jj;
        out.loglik = match contributions {
            Contributions::Batch(rows) => {
                self.block_sweep(design, frailty, with_jj, out, |person, _, _| rows[person])
            }
            Contributions::Builtin(distribution) => with_builtin_kernel!(distribution, kernel => {
                let n = self.n();
                let finite_scales = scales.all_finite();
                if finite_scales
                    && (n >= PARALLEL_THRESHOLD || n * self.nvar() >= PARALLEL_WORK_THRESHOLD)
                {
                    self.block_sweep_parallel(
                        self.slices(design),
                        kernel,
                        beta,
                        &scales,
                        frailty,
                        with_jj,
                        out,
                    )
                } else if finite_scales && n >= DIRECT_THRESHOLD {
                    let slices = self.slices(design);
                    self.block_sweep(design, frailty, with_jj, out, |person, stratum, x| {
                        let eta = slices.block_eta(person, x, beta, frailty);
                        slices.contribution_fast(kernel, person, eta, &scales, stratum)
                    })
                } else {
                    self.block_sweep(design, frailty, with_jj, out, |person, stratum, x| {
                        let eta = self.block_eta(person, x, beta, frailty);
                        self.builtin_contribution(kernel, person, eta, &scales, stratum)
                    })
                }
            }),
        };
        Ok(())
    }

    /// Accumulates one observation into block-likelihood slices (`u`, `fdiag`,
    /// `jdiag`, `hmat`, `jj`). When `SKIP_COVAR_GRAM` is true, the covariate-covariate
    /// lower triangle is omitted because `add_weighted_gram_parallel` fills it.
    #[inline(always)]
    fn accumulate_block_obs<const SKIP_COVAR_GRAM: bool>(
        c: Contribution,
        w: f64,
        x: &[f64],
        stratum: usize,
        nstrat: usize,
        group: Option<usize>,
        nf: usize,
        width: usize,
        with_jj: bool,
        u: &mut [f64],
        fdiag: &mut [f64],
        jdiag: &mut [f64],
        hmat: &mut [f64],
        jj: &mut [f64],
    ) {
        if let Some(g) = group {
            u[g] += c.dg * w;
            fdiag[g] -= c.ddg * w;
            if with_jj {
                jdiag[g] += c.dg * c.dg * w;
            }
        }
        for (i, &xi) in x.iter().enumerate() {
            let temp = c.dg * xi * w;
            u[nf + i] += temp;
            let row = i * width;
            if !SKIP_COVAR_GRAM {
                for (j, &xj) in x[..=i].iter().enumerate() {
                    hmat[row + nf + j] -= xi * xj * c.ddg * w;
                    if with_jj {
                        jj[row + nf + j] += temp * xj * c.dg;
                    }
                }
            }
            if let Some(g) = group {
                hmat[row + g] -= xi * c.ddg * w;
                if with_jj {
                    jj[row + g] += temp * c.dg;
                }
            }
        }
        if nstrat != 0 {
            let k = stratum + x.len();
            let row = k * width;
            u[nf + k] += w * c.dsig;
            for (i, &xi) in x.iter().enumerate() {
                hmat[row + nf + i] -= c.dsg * xi * w;
                if with_jj {
                    jj[row + nf + i] += c.dsig * xi * c.dg * w;
                }
            }
            hmat[row + nf + k] -= c.ddsig * w;
            if with_jj {
                jj[row + nf + k] += c.dsig * c.dsig * w;
            }
            if let Some(g) = group {
                hmat[row + g] -= c.dsg * w;
                if with_jj {
                    jj[row + g] += c.dsig * c.dg * w;
                }
            }
        }
    }

    /// Parallel deterministic-chunk block sweep for `survpenal` (`n >= PARALLEL_THRESHOLD`),
    /// using direct log-domain kernels and parallel Gram products when `nvar >= GRAM_MIN_VARIABLES`.
    fn block_sweep_parallel<K: BuiltinKernel>(
        &self,
        slices: SweepSlices<'_>,
        kernel: K,
        beta: &[f64],
        scales: &StratumScales,
        frailty: Option<&SparseFrailty<'_>>,
        with_jj: bool,
        out: &mut BlockLikelihood,
    ) -> f64 {
        let n = slices.y1.len();
        let nvar = slices.nvar;
        let nf = frailty.map_or(0, |f| f.nf);
        let width = nf + slices.nvar2;
        let nrows = slices.nvar2;
        let n_chunks = rayon::current_num_threads().clamp(2, 16);
        let chunk_size = n.div_ceil(n_chunks).max(1024);

        struct BlockChunk {
            loglik: f64,
            u: Vec<f64>,
            fdiag: Vec<f64>,
            jdiag: Vec<f64>,
            hmat: Vec<f64>,
            jj: Vec<f64>,
        }
        impl BlockChunk {
            fn zeros(nf: usize, nrows: usize, width: usize, with_jj: bool) -> Self {
                Self {
                    loglik: 0.0,
                    u: vec![0.0; width],
                    fdiag: vec![0.0; nf],
                    jdiag: if with_jj { vec![0.0; nf] } else { Vec::new() },
                    hmat: vec![0.0; nrows * width],
                    jj: if with_jj {
                        vec![0.0; nrows * width]
                    } else {
                        Vec::new()
                    },
                }
            }
            fn merge_all(chunks: Vec<Self>, with_jj: bool, out: &mut BlockLikelihood) -> f64 {
                let hmat_out = out.hmat.as_slice_mut().expect("standard layout");
                let jj_out = out.jj.as_slice_mut().expect("standard layout");
                let mut loglik = 0.0;
                for part in chunks {
                    loglik += part.loglik;
                    for (a, b) in out.u.iter_mut().zip(&part.u) {
                        *a += b;
                    }
                    for (a, b) in out.fdiag.iter_mut().zip(&part.fdiag) {
                        *a += b;
                    }
                    for (a, b) in hmat_out.iter_mut().zip(&part.hmat) {
                        *a += b;
                    }
                    if with_jj {
                        for (a, b) in out.jdiag.iter_mut().zip(&part.jdiag) {
                            *a += b;
                        }
                        for (a, b) in jj_out.iter_mut().zip(&part.jj) {
                            *a += b;
                        }
                    }
                }
                loglik
            }
        }

        let sweep_range = |start: usize,
                           end: usize,
                           mut info_chunk: Option<&mut [f64]>,
                           mut score_chunk: Option<&mut [f64]>| {
            let skip_gram = info_chunk.is_some();
            let mut chunk = BlockChunk::zeros(nf, nrows, width, with_jj);
            for (local, person) in (start..end).enumerate() {
                let x = &slices.design[person * nvar..(person + 1) * nvar];
                let stratum = slices.stratum(person);
                let eta = slices.block_eta(person, x, beta, frailty);
                let c = slices.contribution_fast(kernel, person, eta, scales, stratum);
                let w = slices.weights[person];
                chunk.loglik += c.g * w;
                if let Some(ic) = info_chunk.as_deref_mut() {
                    ic[local] = c.ddg * w;
                }
                if let Some(sc) = score_chunk.as_deref_mut() {
                    sc[local] = c.dg * c.dg * w;
                }
                let group = frailty.map(|f| f.group[person]);
                if skip_gram {
                    Self::accumulate_block_obs::<true>(
                        c,
                        w,
                        x,
                        stratum,
                        slices.nstrat,
                        group,
                        nf,
                        width,
                        with_jj,
                        &mut chunk.u,
                        &mut chunk.fdiag,
                        &mut chunk.jdiag,
                        &mut chunk.hmat,
                        &mut chunk.jj,
                    );
                } else {
                    Self::accumulate_block_obs::<false>(
                        c,
                        w,
                        x,
                        stratum,
                        slices.nstrat,
                        group,
                        nf,
                        width,
                        with_jj,
                        &mut chunk.u,
                        &mut chunk.fdiag,
                        &mut chunk.jdiag,
                        &mut chunk.hmat,
                        &mut chunk.jj,
                    );
                }
            }
            chunk
        };

        if nvar >= GRAM_MIN_VARIABLES {
            let mut info_weights = vec![0.0; n];
            let mut score_weights = if with_jj { vec![0.0; n] } else { Vec::new() };
            let chunks: Vec<BlockChunk> = if with_jj {
                info_weights
                    .par_chunks_mut(chunk_size)
                    .zip(score_weights.par_chunks_mut(chunk_size))
                    .enumerate()
                    .map(|(idx, (ic, sc))| {
                        let start = idx * chunk_size;
                        sweep_range(start, start + ic.len(), Some(ic), Some(sc))
                    })
                    .collect()
            } else {
                info_weights
                    .par_chunks_mut(chunk_size)
                    .enumerate()
                    .map(|(idx, ic)| {
                        let start = idx * chunk_size;
                        sweep_range(start, start + ic.len(), Some(ic), None)
                    })
                    .collect()
            };

            if info_weights
                .iter()
                .chain(&score_weights)
                .all(|v| v.is_finite())
            {
                let loglik = BlockChunk::merge_all(chunks, with_jj, out);
                let hmat_out = out.hmat.as_slice_mut().expect("standard layout");
                let jj_out = out.jj.as_slice_mut().expect("standard layout");
                let rows = ArrayView2::from_shape((n, nvar), slices.design)
                    .expect("one design row per observation");
                let mut scratch = None;
                let mut block = Array2::zeros((nvar, nvar));
                add_weighted_gram_parallel(&mut block, rows, &info_weights, -1.0, &mut scratch);
                for i in 0..nvar {
                    let row = i * width + nf;
                    for j in 0..=i {
                        hmat_out[row + j] += block[[i, j]];
                    }
                }
                if with_jj {
                    block.fill(0.0);
                    add_weighted_gram_parallel(&mut block, rows, &score_weights, 1.0, &mut scratch);
                    for i in 0..nvar {
                        let row = i * width + nf;
                        for j in 0..=i {
                            jj_out[row + j] += block[[i, j]];
                        }
                    }
                }
                return loglik;
            }
            out.u.fill(0.0);
            out.fdiag.fill(0.0);
            out.hmat.fill(0.0);
            if with_jj {
                out.jdiag.fill(0.0);
                out.jj.fill(0.0);
            }
        }

        let chunks: Vec<BlockChunk> = (0..n)
            .into_par_iter()
            .step_by(chunk_size)
            .map(|start| sweep_range(start, (start + chunk_size).min(n), None, None))
            .collect();
        BlockChunk::merge_all(chunks, with_jj, out)
    }

    /// The sweep of [`Self::evaluate_blocks`] into the zeroed blocks of `out`,
    /// returning the log-likelihood; `contribution(person, stratum, x)` gives
    /// each observation's terms.
    fn block_sweep(
        &self,
        design: &[f64],
        frailty: Option<&SparseFrailty<'_>>,
        with_jj: bool,
        out: &mut BlockLikelihood,
        contribution: impl Fn(usize, usize, &[f64]) -> Contribution,
    ) -> f64 {
        let nvar = self.nvar();
        let nf = frailty.map_or(0, |f| f.nf);
        let width = nf + self.nvar2();
        let hmat = out.hmat.as_slice_mut().expect("standard layout");
        let jj = out.jj.as_slice_mut().expect("standard layout");
        let mut loglik = 0.0;
        for person in 0..self.n() {
            let x = &design[person * nvar..(person + 1) * nvar];
            let stratum = self.stratum(person);
            let c = contribution(person, stratum, x);
            let w = self.weights[person];
            loglik += c.g * w;
            Self::accumulate_block_obs::<false>(
                c,
                w,
                x,
                stratum,
                self.nstrat,
                frailty.map(|f| f.group[person]),
                nf,
                width,
                with_jj,
                &mut out.u,
                &mut out.fdiag,
                &mut out.jdiag,
                hmat,
                jj,
            );
        }
        loglik
    }

    pub(crate) fn loglik_at(
        &self,
        beta: &[f64],
        frailty: Option<&SparseFrailty<'_>>,
    ) -> SurvivalResult<f64> {
        let design = self.covariates.as_standard_layout();
        let design = design.as_slice().expect("standard layout");
        let scales = self.scales(beta, frailty.map_or(0, |f| f.nf));
        Ok(
            match self.prepare_contributions(beta, frailty, design, &scales)? {
                Contributions::Batch(rows) => {
                    self.loglik_sweep(design, |person, _, _| rows[person])
                }
                Contributions::Builtin(distribution) => {
                    with_builtin_kernel!(distribution, kernel => {
                        let n = self.n();
                        let finite_scales = scales.all_finite();
                        let slices = self.slices(design);
                        let sum_range = |start: usize, end: usize| {
                            let nvar = slices.nvar;
                            let mut sum = 0.0;
                            for person in start..end {
                                let x = &slices.design[person * nvar..(person + 1) * nvar];
                                let eta = slices.block_eta(person, x, beta, frailty);
                                let g = slices.loglik_fast(
                                    kernel,
                                    person,
                                    eta,
                                    &scales,
                                    slices.stratum(person),
                                );
                                sum += g * slices.weights[person];
                            }
                            sum
                        };
                        if finite_scales && n >= PARALLEL_THRESHOLD {
                            let n_chunks = rayon::current_num_threads().clamp(2, 16);
                            let chunk_size = n.div_ceil(n_chunks).max(1024);
                            let partials: Vec<f64> = (0..n)
                                .into_par_iter()
                                .step_by(chunk_size)
                                .map(|start| sum_range(start, (start + chunk_size).min(n)))
                                .collect();
                            partials.into_iter().sum()
                        } else if finite_scales && n >= DIRECT_THRESHOLD {
                            sum_range(0, n)
                        } else {
                            self.loglik_sweep(design, |person, stratum, x| {
                                let eta = self.block_eta(person, x, beta, frailty);
                                self.builtin_contribution(kernel, person, eta, &scales, stratum)
                            })
                        }
                    })
                }
            },
        )
    }

    /// The log-likelihood alone; `contribution(person, stratum, x)` gives each
    /// observation's terms, of which only `g` is read.
    fn loglik_sweep(
        &self,
        design: &[f64],
        contribution: impl Fn(usize, usize, &[f64]) -> Contribution + Sync,
    ) -> f64 {
        let n = self.n();
        let nvar = self.nvar();
        if n >= PARALLEL_SWEEP_THRESHOLD {
            let n_chunks = n.div_ceil(PARALLEL_SWEEP_CHUNK);
            let partials: Vec<f64> = (0..n_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    let start = chunk_idx * PARALLEL_SWEEP_CHUNK;
                    let end = (start + PARALLEL_SWEEP_CHUNK).min(n);
                    let mut total = 0.0;
                    for person in start..end {
                        let x = &design[person * nvar..(person + 1) * nvar];
                        total +=
                            contribution(person, self.stratum(person), x).g * self.weights[person];
                    }
                    total
                })
                .collect();
            return partials.into_iter().sum();
        }
        let mut loglik = 0.0;
        for person in 0..n {
            let x = &design[person * nvar..(person + 1) * nvar];
            loglik += contribution(person, self.stratum(person), x).g * self.weights[person];
        }
        loglik
    }

    pub(crate) fn jj(&self, beta: &[f64]) -> SurvivalResult<Array2<f64>> {
        Ok(self.evaluate(beta, true)?.jj.expect("evaluated with JJ"))
    }
}

/// The running sums of one sweep: the lower triangles of the information and
/// squared scores, before [`symmetric_from_lower`].
struct SweepSums {
    loglik: f64,
    u: Vec<f64>,
    imat: Vec<f64>,
    jj: Option<Vec<f64>>,
}

impl SweepSums {
    fn zeros(nvar2: usize, with_jj: bool) -> Self {
        Self {
            loglik: 0.0,
            u: vec![0.0; nvar2],
            imat: vec![0.0; nvar2 * nvar2],
            jj: with_jj.then(|| vec![0.0; nvar2 * nvar2]),
        }
    }

    fn reduce(nvar2: usize, with_jj: bool, parts: Vec<Self>) -> Self {
        let mut total = Self::zeros(nvar2, with_jj);
        for part in parts {
            total.loglik += part.loglik;
            for (a, b) in total.u.iter_mut().zip(&part.u) {
                *a += b;
            }
            for (a, b) in total.imat.iter_mut().zip(&part.imat) {
                *a += b;
            }
            if let (Some(dst), Some(src)) = (total.jj.as_deref_mut(), part.jj.as_deref()) {
                for (a, b) in dst.iter_mut().zip(src) {
                    *a += b;
                }
            }
        }
        total
    }

    fn into_likelihood(self, nvar2: usize) -> SurvregLikelihood {
        SurvregLikelihood {
            loglik: self.loglik,
            u: self.u,
            imat: symmetric_from_lower(nvar2, self.imat),
            jj: self.jj.map(|jj| symmetric_from_lower(nvar2, jj)),
        }
    }
}

fn symmetric_from_lower(n: usize, lower: Vec<f64>) -> Array2<f64> {
    let mut matrix = Array2::from_shape_vec((n, n), lower).expect("an n x n matrix");
    for i in 0..n {
        for j in 0..i {
            matrix[[j, i]] = matrix[[i, j]];
        }
    }
    matrix
}

#[cfg(test)]
mod callback_tests;

#[cfg(test)]
mod reference_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regression::survreg_distributions::{SurvregFamily, SurvregTransform};
    use crate::regression::survreg_kernels::ExtremeValue;
    use ndarray::{Array2, ArrayView2};

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}"
        );
    }

    fn contribution(
        distribution: &SurvregDistribution,
        status: i32,
        y: f64,
        upper: f64,
        eta: f64,
        log_sigma: f64,
    ) -> Contribution {
        let sigma = log_sigma.exp();
        let sz = y - eta;
        let z = sz / sigma;
        with_builtin_kernel!(distribution, kernel => match status {
            0 => Contribution::right_from(kernel.censored(z), z, sz, sigma),
            1 => Contribution::exact_from(kernel.exact(z), z, sz, sigma, sigma.ln()),
            2 => Contribution::left_from(kernel.censored(z), z, sz, sigma),
            _ => {
                let zu = (upper - eta) / sigma;
                Contribution::interval_from(kernel.censored(z), kernel.censored(zu), z, zu, sigma)
            }
        })
    }

    fn assert_derivatives_match_finite_difference(
        distribution: &SurvregDistribution,
        status: i32,
        y: f64,
        upper: f64,
        eta: f64,
        log_sigma: f64,
    ) {
        let h = 1e-5;
        let h2 = 1e-4;
        let c = contribution(distribution, status, y, upper, eta, log_sigma);
        let g = |eta: f64, log_sigma: f64| {
            contribution(distribution, status, y, upper, eta, log_sigma).g
        };

        let eta_score = (g(eta + h, log_sigma) - g(eta - h, log_sigma)) / (2.0 * h);
        let eta_hessian = (g(eta + h, log_sigma) - 2.0 * c.g + g(eta - h, log_sigma)) / (h * h);
        let sigma_score = (g(eta, log_sigma + h) - g(eta, log_sigma - h)) / (2.0 * h);
        let sigma_hessian = (g(eta, log_sigma + h) - 2.0 * c.g + g(eta, log_sigma - h)) / (h * h);
        let cross = (g(eta + h2, log_sigma + h2)
            - g(eta + h2, log_sigma - h2)
            - g(eta - h2, log_sigma + h2)
            + g(eta - h2, log_sigma - h2))
            / (4.0 * h2 * h2);

        assert_close(c.dg, eta_score, 1e-5);
        assert_close(c.ddg, eta_hessian, 1e-4);
        assert_close(c.dsig, sigma_score, 1e-5);
        assert_close(c.ddsig, sigma_hessian, 1e-4);
        assert_close(c.dsg, cross, 1e-4);
    }

    #[test]
    fn derivatives_match_finite_differences_for_every_family_and_status() {
        for family in [
            SurvregFamily::ExtremeValue,
            SurvregFamily::Logistic,
            SurvregFamily::Gaussian,
            SurvregFamily::T,
        ] {
            let distribution =
                SurvregDistribution::custom("test", family, SurvregTransform::Identity, None, None);
            for status in 0..4 {
                assert_derivatives_match_finite_difference(
                    &distribution,
                    status,
                    0.4,
                    1.1,
                    -0.2,
                    0.15,
                );
                assert_derivatives_match_finite_difference(
                    &distribution,
                    status,
                    -0.7,
                    0.3,
                    0.5,
                    -0.4,
                );
            }
        }
    }

    #[test]
    fn off_scale_observations_use_the_small_fallback() {
        let funs = ExtremeValue.censored(0.3);
        let c = Contribution::interval_from(funs, funs, 0.3, 0.3, 1.0);
        assert_eq!(c.g, SMALL);
        assert_eq!(c.dg, 1.0);
        let c = Contribution::right_from(ExtremeValue.censored(800.0), 800.0, 800.0, 1.0);
        assert_eq!(c.g, SMALL);
    }

    #[test]
    fn kernel_accumulates_score_and_information() {
        let weibull = SurvregDistribution::from_name("weibull", None).unwrap();
        let y1 = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
        let status = [1, 0, 1, 0, 1, 0];
        let covariates = Array2::from_shape_vec(
            (6, 2),
            vec![1.0, 0.1, 1.0, 0.2, 1.0, 0.3, 1.0, 0.4, 1.0, 0.5, 1.0, 0.6],
        )
        .unwrap();
        let weights = [1.0; 6];
        let offset = [0.0; 6];
        let strata = [0; 6];
        let kernel = SurvregKernel {
            y1: &y1,
            y2: &y1,
            status: &status,
            covariates: covariates.view(),
            weights: &weights,
            offset: &offset,
            strata: &strata,
            nstrat: 1,
            distribution: &weibull,
        };
        let beta = [0.5, 0.2, -0.1];
        let lik = kernel.evaluate(&beta, false).unwrap();
        let jj = kernel.jj(&beta).unwrap();
        assert_eq!(lik.u.len(), 3);
        assert_eq!(lik.imat.shape(), &[3, 3]);
        assert_eq!(jj.shape(), &[3, 3]);
        for i in 0..3 {
            for j in 0..3 {
                assert_close(lik.imat[[i, j]], lik.imat[[j, i]], 0.0);
                assert_close(jj[[i, j]], jj[[j, i]], 0.0);
            }
            assert!(lik.imat[[i, i]] > 0.0);
        }
        let h = 1e-6;
        let mut up = beta;
        up[2] += h;
        let mut down = beta;
        down[2] -= h;
        let fd = (kernel.evaluate(&up, false).unwrap().loglik
            - kernel.evaluate(&down, false).unwrap().loglik)
            / (2.0 * h);
        assert_close(lik.u[2], fd, 1e-6);
    }

    #[test]
    fn jj_is_the_sum_of_squared_score_contributions() {
        let t = SurvregDistribution::from_name("t", None).unwrap();
        let y1 = [0.0, 0.5, 1.0, 1.5, 2.0];
        let y2 = [0.0, 0.5, 1.4, 1.5, 2.0];
        let status = [1, 0, 3, 2, 1];
        let covariates = Array2::from_shape_vec(
            (5, 2),
            vec![1.0, 0.1, 1.0, -0.4, 1.0, 0.3, 1.0, 0.8, 1.0, 0.5],
        )
        .unwrap();
        let ones = [1.0; 5];
        let zeros = [0.0; 5];
        let strata = [0, 1, 0, 1, 1];
        let kernel = |rows: std::ops::Range<usize>| SurvregKernel {
            y1: &y1[rows.clone()],
            y2: &y2[rows.clone()],
            status: &status[rows.clone()],
            covariates: covariates.slice(ndarray::s![rows.clone(), ..]),
            weights: &ones[rows.clone()],
            offset: &zeros[rows.clone()],
            strata: &strata[rows],
            nstrat: 2,
            distribution: &t,
        };
        let beta = [0.4, -0.3, 0.1, -0.2];
        let jj = kernel(0..5).jj(&beta).unwrap();
        let mut expected = Array2::<f64>::zeros((4, 4));
        for person in 0..5 {
            let u = kernel(person..person + 1).evaluate(&beta, false).unwrap().u;
            for i in 0..4 {
                for j in 0..4 {
                    expected[[i, j]] += u[i] * u[j];
                }
            }
        }
        for i in 0..4 {
            for j in 0..4 {
                assert_close(jj[[i, j]], expected[[i, j]], 1e-14);
            }
        }
        let without = kernel(0..5).evaluate(&beta, false).unwrap();
        let with = kernel(0..5).evaluate(&beta, true).unwrap();
        assert!(without.jj.is_none());
        assert_eq!(with.loglik, without.loglik);
        assert_eq!(with.u, without.u);
        assert_eq!(with.imat, without.imat);
    }

    #[test]
    fn a_column_major_design_gives_the_same_likelihood() {
        let weibull = SurvregDistribution::from_name("weibull", None).unwrap();
        let y1 = [0.2, 0.9, 1.3, 0.4];
        let status = [1, 0, 1, 2];
        let rows = [1.0, 0.5, 1.0, -0.2, 1.0, 1.1, 1.0, 0.3];
        let row_major = Array2::from_shape_vec((4, 2), rows.to_vec()).unwrap();
        let column_major = row_major.t().to_owned();
        let ones = [1.0; 4];
        let zeros = [0.0; 4];
        let strata = [0; 4];
        let kernel = |covariates| SurvregKernel {
            y1: &y1,
            y2: &y1,
            status: &status,
            covariates,
            weights: &ones,
            offset: &zeros,
            strata: &strata,
            nstrat: 1,
            distribution: &weibull,
        };
        let beta = [0.3, 0.2, -0.1];
        let expected = kernel(row_major.view()).evaluate(&beta, true).unwrap();
        let got = kernel(column_major.t()).evaluate(&beta, true).unwrap();
        assert_eq!(got.loglik, expected.loglik);
        assert_eq!(got.u, expected.u);
        assert_eq!(got.imat, expected.imat);
        assert_eq!(got.jj, expected.jj);
    }

    struct BlockData {
        y1: Vec<f64>,
        y2: Vec<f64>,
        status: Vec<i32>,
        x: Array2<f64>,
        weights: Vec<f64>,
        offset: Vec<f64>,
        strata: Vec<usize>,
        group: Vec<usize>,
    }

    fn block_data() -> BlockData {
        let n = 12;
        BlockData {
            y1: (0..n).map(|i| 0.3 + 0.2 * i as f64).collect(),
            y2: (0..n).map(|i| 0.9 + 0.2 * i as f64).collect(),
            status: (0..n).map(|i| (i % 4) as i32).collect(),
            x: Array2::from_shape_fn((n, 2), |(i, j)| {
                if j == 0 {
                    1.0
                } else {
                    ((i * 7) % 5) as f64 * 0.3 - 0.5
                }
            }),
            weights: (0..n).map(|i| 1.0 + (i % 3) as f64 * 0.5).collect(),
            offset: (0..n).map(|i| (i % 2) as f64 * 0.1).collect(),
            strata: (0..n).map(|i| i % 2).collect(),
            group: (0..n).map(|i| (i * 5) % 3).collect(),
        }
    }

    fn block_kernel<'a>(
        data: &'a BlockData,
        x: ArrayView2<'a, f64>,
        nstrat: usize,
        distribution: &'a SurvregDistribution,
    ) -> SurvregKernel<'a> {
        SurvregKernel {
            y1: &data.y1,
            y2: &data.y2,
            status: &data.status,
            covariates: x,
            weights: &data.weights,
            offset: &data.offset,
            strata: &data.strata,
            nstrat,
            distribution,
        }
    }

    #[test]
    fn blocks_without_a_frailty_are_the_survreg6_sweep() {
        let data = block_data();
        let weibull = SurvregDistribution::from_name("weibull", None).unwrap();
        let kernel = block_kernel(&data, data.x.view(), 2, &weibull);
        let beta = [0.4, 0.3, -0.2, 0.1];
        let full = kernel.evaluate(&beta, true).unwrap();
        let mut blocks = BlockLikelihood::new(0, 4);
        kernel
            .evaluate_blocks(&beta, None, true, &mut blocks)
            .unwrap();
        assert_eq!(blocks.loglik, full.loglik);
        assert_eq!(blocks.u, full.u);
        assert_eq!(blocks.at, beta);
        let jj = full.jj.unwrap();
        for i in 0..4 {
            for j in 0..=i {
                assert_eq!(blocks.hmat[[i, j]], full.imat[[i, j]]);
                assert_eq!(blocks.jj[[i, j]], jj[[i, j]]);
            }
        }
    }

    #[test]
    fn loglik_at_is_the_loglik_of_the_full_evaluation() {
        let data = block_data();
        let frailty = SparseFrailty {
            group: &data.group,
            nf: 3,
        };
        for name in ["weibull", "loglogistic", "lognormal", "t"] {
            let distribution = SurvregDistribution::from_name(name, None).unwrap();
            for (nstrat, sparse) in [(2, true), (1, false), (0, true)] {
                let kernel = block_kernel(&data, data.x.view(), nstrat, &distribution);
                let frailty = sparse.then_some(&frailty);
                let nf = if sparse { 3 } else { 0 };
                let mut beta = vec![0.05, -0.1, 0.08][..nf].to_vec();
                beta.extend([0.4, 0.3, -0.2, 0.1][..2 + nstrat.max(1)].iter());
                let mut blocks = BlockLikelihood::new(nf, 2 + nstrat);
                kernel
                    .evaluate_blocks(&beta, frailty, false, &mut blocks)
                    .unwrap();
                let loglik = kernel.loglik_at(&beta, frailty).unwrap();
                assert_eq!(loglik.to_bits(), blocks.loglik.to_bits(), "{name} {nstrat}");
            }
        }
    }

    #[test]
    fn a_sparse_frailty_is_its_indicator_columns() {
        let data = block_data();
        let lognormal = SurvregDistribution::from_name("lognormal", None).unwrap();
        let frailty = SparseFrailty {
            group: &data.group,
            nf: 3,
        };
        let sparse_kernel = block_kernel(&data, data.x.view(), 2, &lognormal);
        let beta = [0.05, -0.1, 0.08, 0.4, 0.3, -0.2, 0.1];
        let mut sparse = BlockLikelihood::new(3, 4);
        sparse_kernel
            .evaluate_blocks(&beta, Some(&frailty), true, &mut sparse)
            .unwrap();

        let dense_x = Array2::from_shape_fn((12, 5), |(i, j)| {
            if j < 3 {
                f64::from(u8::from(data.group[i] == j))
            } else {
                data.x[[i, j - 3]]
            }
        });
        let dense_kernel = block_kernel(&data, dense_x.view(), 2, &lognormal);
        let dense = dense_kernel.evaluate(&beta, true).unwrap();
        let dense_jj = dense.jj.unwrap();
        let close = |a: f64, b: f64| assert_close(a, b, 1e-12 * b.abs().max(1.0));
        close(sparse.loglik, dense.loglik);
        for i in 0..7 {
            close(sparse.u[i], dense.u[i]);
        }
        for g in 0..3 {
            close(sparse.fdiag[g], dense.imat[[g, g]]);
            close(sparse.jdiag[g], dense_jj[[g, g]]);
        }
        for i in 0..4 {
            for j in 0..3 + i + 1 {
                close(sparse.hmat[[i, j]], dense.imat[[i + 3, j]]);
                close(sparse.jj[[i, j]], dense_jj[[i + 3, j]]);
            }
        }
    }

    #[test]
    fn fixed_scale_kernel_reads_the_trailing_log_scale() {
        let weibull = SurvregDistribution::from_name("weibull", None).unwrap();
        let y1 = [0.0, 0.5, 1.0];
        let status = [1, 1, 1];
        let covariates = Array2::from_shape_vec((3, 1), vec![1.0; 3]).unwrap();
        let weights = [1.0; 3];
        let offset = [0.0; 3];
        let strata = [0; 3];
        let kernel = SurvregKernel {
            y1: &y1,
            y2: &y1,
            status: &status,
            covariates: covariates.view(),
            weights: &weights,
            offset: &offset,
            strata: &strata,
            nstrat: 0,
            distribution: &weibull,
        };
        let lik = kernel.evaluate(&[0.3, 0.0], false).unwrap();
        assert_eq!(lik.u.len(), 1);
        assert_eq!(lik.imat.shape(), &[1, 1]);
        assert!(lik.loglik.is_finite());
    }

    #[test]
    fn direct_and_parallel_sweeps_match_scalar_reference() {
        for (dist_name, n, nvar, nstrat) in [
            ("weibull", 1200, 1, 1),
            ("weibull", 1200, 3, 1),
            ("weibull", 1200, 4, 1),
            ("weibull", 17_000, 3, 1),
            ("lognormal", 1200, 3, 3),
            ("lognormal", 17_000, 3, 2),
        ] {
            let dist = SurvregDistribution::from_name(dist_name, None).unwrap();
            let y1: Vec<f64> = (0..n).map(|i| 0.5 + (i % 97) as f64 * 0.04).collect();
            let status: Vec<i32> = (0..n).map(|i| i32::from(i % 4 != 0)).collect();
            let covariates = Array2::from_shape_fn((n, nvar), |(i, j)| {
                if j == 0 {
                    1.0
                } else {
                    ((i * (j + 3)) % 19) as f64 * 0.05 - 0.4
                }
            });
            let weights: Vec<f64> = (0..n).map(|i| 0.75 + (i % 5) as f64 * 0.1).collect();
            let offset: Vec<f64> = (0..n).map(|i| ((i % 7) as f64 - 3.0) * 0.02).collect();
            let strata: Vec<usize> = (0..n).map(|i| i % nstrat).collect();
            let kernel = SurvregKernel {
                y1: &y1,
                y2: &y1,
                status: &status,
                covariates: covariates.view(),
                weights: &weights,
                offset: &offset,
                strata: &strata,
                nstrat,
                distribution: &dist,
            };
            let mut beta = vec![0.2; nvar];
            for s_idx in 0..nstrat {
                beta.push(-0.3 + s_idx as f64 * 0.15);
            }
            let fast = kernel.evaluate(&beta, false).unwrap();
            let design = covariates.as_standard_layout();
            let design_slice = design.as_slice().unwrap();
            let scales = kernel.scales(&beta, 0);
            let mut ws = SurvregWorkspace::default();
            let reference = with_builtin_kernel!(&dist, k => {
                kernel.likelihood_sweep(
                    design_slice,
                    false,
                    &BuiltinTerms { survreg: &kernel, kernel: k, beta: &beta, scales: &scales },
                    &mut ws,
                )
            });
            let tol = |v: f64| 1e-11 * v.abs().max(1.0);
            assert_close(fast.loglik, reference.loglik, tol(reference.loglik));
            for i in 0..beta.len() {
                assert_close(fast.u[i], reference.u[i], tol(reference.u[i]));
                for j in 0..beta.len() {
                    assert_close(
                        fast.imat[[i, j]],
                        reference.imat[[i, j]],
                        tol(reference.imat[[i, j]]),
                    );
                }
            }
        }
    }

    #[test]
    fn subnormal_scale_and_infinite_z_fall_back_to_scalar_division() {
        let weibull = SurvregDistribution::from_name("weibull", None).unwrap();
        let n = 1200; // >= DIRECT_THRESHOLD
        let log_scale: f64 = -720.0; // sigma ~ 2e-313 (subnormal), inv_sigma = +inf
        let sigma = log_scale.exp();
        assert!(sigma > 0.0 && (1.0 / sigma).is_infinite());

        let y1 = vec![sigma; n];
        let status: Vec<i32> = (0..n).map(|i| i32::from(i % 2 == 0)).collect();
        let covariates = Array2::from_shape_vec((n, 1), vec![1.0; n]).unwrap();
        let weights = vec![1.0; n];
        let offset = vec![0.0; n];
        let strata = vec![0; n];
        let kernel = SurvregKernel {
            y1: &y1,
            y2: &y1,
            status: &status,
            covariates: covariates.view(),
            weights: &weights,
            offset: &offset,
            strata: &strata,
            nstrat: 1,
            distribution: &weibull,
        };
        let beta = [0.0, log_scale];
        let design = covariates.as_standard_layout();
        let design_slice = design.as_slice().unwrap();
        let scales = kernel.scales(&beta, 0);
        let mut ws = SurvregWorkspace::default();
        let reference = with_builtin_kernel!(&weibull, k => {
            kernel.likelihood_sweep(
                design_slice,
                false,
                &BuiltinTerms { survreg: &kernel, kernel: k, beta: &beta, scales: &scales },
                &mut ws,
            )
        });
        let actual = kernel.evaluate(&beta, false).unwrap();
        assert_eq!(actual.loglik.to_bits(), reference.loglik.to_bits());
        assert_eq!(actual.u.len(), reference.u.len());
        for (a, b) in actual.u.iter().zip(&reference.u) {
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
        }
        let mut block = BlockLikelihood::new(0, 2);
        kernel
            .evaluate_blocks(&beta, None, false, &mut block)
            .unwrap();
        assert_eq!(block.loglik.to_bits(), reference.loglik.to_bits());
        let ll = kernel.loglik_at(&beta, None).unwrap();
        assert_eq!(ll.to_bits(), reference.loglik.to_bits());

        // Also test z = -inf at normal scale with n >= DIRECT_THRESHOLD.
        let mut y1_inf = vec![1.0; n];
        y1_inf[0] = -1e308;
        let offset_inf = vec![1e308; n];
        let kernel_inf = SurvregKernel {
            y1: &y1_inf,
            y2: &y1_inf,
            status: &status,
            covariates: covariates.view(),
            weights: &weights,
            offset: &offset_inf,
            strata: &strata,
            nstrat: 1,
            distribution: &weibull,
        };
        let beta_inf = [0.0, 0.0];
        let scales_inf = kernel_inf.scales(&beta_inf, 0);
        let ref_inf = with_builtin_kernel!(&weibull, k => {
            kernel_inf.likelihood_sweep(
                design_slice,
                false,
                &BuiltinTerms { survreg: &kernel_inf, kernel: k, beta: &beta_inf, scales: &scales_inf },
                &mut ws,
            )
        });
        let act_inf = kernel_inf.evaluate(&beta_inf, false).unwrap();
        assert_eq!(act_inf.loglik.is_nan(), ref_inf.loglik.is_nan());
        for (a, b) in act_inf.imat.iter().zip(&ref_inf.imat) {
            assert_eq!(a.is_nan(), b.is_nan(), "imat NaN mismatch: {a} vs {b}");
        }
    }
}
