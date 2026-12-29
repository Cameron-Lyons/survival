#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    macro_rules! neon_fold1 {
        (
            $ptr:ident,
            $len:ident,
            $init:expr,
            |$a:ident, $v:ident| $step:expr,
            $merge:ident,
            $hreduce:ident,
            |$t:ident, $x:ident| $tail1:expr
        ) => {{
            let (mut a0, mut a1, mut a2, mut a3) = ($init, $init, $init, $init);
            let (mut a4, mut a5, mut a6, mut a7) = ($init, $init, $init, $init);
            while $len >= 16 {
                {
                    let ($a, $v) = (a0, vld1q_f64($ptr));
                    a0 = $step;
                }
                {
                    let ($a, $v) = (a1, vld1q_f64($ptr.add(2)));
                    a1 = $step;
                }
                {
                    let ($a, $v) = (a2, vld1q_f64($ptr.add(4)));
                    a2 = $step;
                }
                {
                    let ($a, $v) = (a3, vld1q_f64($ptr.add(6)));
                    a3 = $step;
                }
                {
                    let ($a, $v) = (a4, vld1q_f64($ptr.add(8)));
                    a4 = $step;
                }
                {
                    let ($a, $v) = (a5, vld1q_f64($ptr.add(10)));
                    a5 = $step;
                }
                {
                    let ($a, $v) = (a6, vld1q_f64($ptr.add(12)));
                    a6 = $step;
                }
                {
                    let ($a, $v) = (a7, vld1q_f64($ptr.add(14)));
                    a7 = $step;
                }
                $ptr = $ptr.add(16);
                $len -= 16;
            }
            while $len >= 4 {
                {
                    let ($a, $v) = (a0, vld1q_f64($ptr));
                    a0 = $step;
                }
                {
                    let ($a, $v) = (a1, vld1q_f64($ptr.add(2)));
                    a1 = $step;
                }
                $ptr = $ptr.add(4);
                $len -= 4;
            }
            if $len >= 2 {
                {
                    let ($a, $v) = (a0, vld1q_f64($ptr));
                    a0 = $step;
                }
                $ptr = $ptr.add(2);
                $len -= 2;
            }
            let total_vec = $merge(
                $merge($merge(a0, a1), $merge(a2, a3)),
                $merge($merge(a4, a5), $merge(a6, a7)),
            );
            let mut total = $hreduce(total_vec);
            if $len == 1 {
                let ($t, $x) = (total, *$ptr);
                total = $tail1;
            }
            total
        }};
    }

    #[inline]
    pub(super) fn sum_f64(data: &[f64]) -> f64 {
        let (mut ptr, mut len) = (data.as_ptr(), data.len());
        // SAFETY: NEON is baseline on aarch64; pointer offsets remain within `data.len()`.
        unsafe {
            neon_fold1!(
                ptr,
                len,
                vdupq_n_f64(0.0),
                |a, v| vaddq_f64(a, v),
                vaddq_f64,
                vaddvq_f64,
                |t, x| t + x
            )
        }
    }

    #[inline]
    pub(super) fn dot_product(a: &[f64], b: &[f64]) -> f64 {
        let mut len = a.len().min(b.len());
        // SAFETY: NEON is baseline on aarch64; both pointers advance within `len`.
        unsafe {
            let (mut pa, mut pb) = (a.as_ptr(), b.as_ptr());
            let z = vdupq_n_f64(0.0);
            let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
            let (mut a4, mut a5, mut a6, mut a7) = (z, z, z, z);

            while len >= 16 {
                a0 = vfmaq_f64(a0, vld1q_f64(pa), vld1q_f64(pb));
                a1 = vfmaq_f64(a1, vld1q_f64(pa.add(2)), vld1q_f64(pb.add(2)));
                a2 = vfmaq_f64(a2, vld1q_f64(pa.add(4)), vld1q_f64(pb.add(4)));
                a3 = vfmaq_f64(a3, vld1q_f64(pa.add(6)), vld1q_f64(pb.add(6)));
                a4 = vfmaq_f64(a4, vld1q_f64(pa.add(8)), vld1q_f64(pb.add(8)));
                a5 = vfmaq_f64(a5, vld1q_f64(pa.add(10)), vld1q_f64(pb.add(10)));
                a6 = vfmaq_f64(a6, vld1q_f64(pa.add(12)), vld1q_f64(pb.add(12)));
                a7 = vfmaq_f64(a7, vld1q_f64(pa.add(14)), vld1q_f64(pb.add(14)));
                pa = pa.add(16);
                pb = pb.add(16);
                len -= 16;
            }
            while len >= 4 {
                a0 = vfmaq_f64(a0, vld1q_f64(pa), vld1q_f64(pb));
                a1 = vfmaq_f64(a1, vld1q_f64(pa.add(2)), vld1q_f64(pb.add(2)));
                pa = pa.add(4);
                pb = pb.add(4);
                len -= 4;
            }
            if len >= 2 {
                a0 = vfmaq_f64(a0, vld1q_f64(pa), vld1q_f64(pb));
                pa = pa.add(2);
                pb = pb.add(2);
                len -= 2;
            }
            let total_vec = vaddq_f64(
                vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)),
                vaddq_f64(vaddq_f64(a4, a5), vaddq_f64(a6, a7)),
            );
            let mut total = vaddvq_f64(total_vec);
            if len == 1 {
                total = (*pa).mul_add(*pb, total);
            }
            total
        }
    }

    #[inline]
    pub(super) fn sum_of_squares(values: &[f64]) -> f64 {
        let (mut ptr, mut len) = (values.as_ptr(), values.len());
        // SAFETY: NEON is baseline on aarch64; `ptr` advances within `len`.
        unsafe {
            neon_fold1!(
                ptr,
                len,
                vdupq_n_f64(0.0),
                |a, v| vfmaq_f64(a, v, v),
                vaddq_f64,
                vaddvq_f64,
                |t, x| x.mul_add(x, t)
            )
        }
    }

    #[inline]
    pub(super) fn sum_squared_diffs(values: &[f64], mean: f64) -> f64 {
        let (mut ptr, mut len) = (values.as_ptr(), values.len());
        // SAFETY: NEON is baseline on aarch64; `ptr` advances within `len`.
        unsafe {
            let vm = vdupq_n_f64(mean);
            neon_fold1!(
                ptr,
                len,
                vdupq_n_f64(0.0),
                |a, v| {
                    let d = vsubq_f64(v, vm);
                    vfmaq_f64(a, d, d)
                },
                vaddq_f64,
                vaddvq_f64,
                |t, x| {
                    let d = x - mean;
                    d.mul_add(d, t)
                }
            )
        }
    }

    /// Evaluates `exp(x)` on two lanes in `[-EXP_FAST_LIMIT, EXP_FAST_LIMIT]`.
    ///
    /// # Safety
    /// NEON is baseline on aarch64; callers must ensure both lanes have `|x| <= EXP_FAST_LIMIT`
    /// so the exponent shift stays in normal IEEE-754 range.
    #[inline(always)]
    unsafe fn exp_f64x2(x: float64x2_t) -> float64x2_t {
        // SAFETY: NEON intrinsics are baseline on aarch64; no memory is accessed.
        unsafe {
            let kf = vrndnq_f64(vmulq_f64(x, vdupq_n_f64(super::INV_LN2)));
            let r = vfmsq_f64(
                vfmsq_f64(x, kf, vdupq_n_f64(super::LN2_HI)),
                kf,
                vdupq_n_f64(super::LN2_LO),
            );
            let r2 = vmulq_f64(r, r);
            let r4 = vmulq_f64(r2, r2);

            let q2 = vfmaq_f64(vdupq_n_f64(super::C2), r, vdupq_n_f64(super::C3));
            let q4 = vfmaq_f64(vdupq_n_f64(super::C4), r, vdupq_n_f64(super::C5));
            let q6 = vfmaq_f64(vdupq_n_f64(super::C6), r, vdupq_n_f64(super::C7));
            let q8 = vfmaq_f64(vdupq_n_f64(super::C8), r, vdupq_n_f64(super::C9));
            let q10 = vfmaq_f64(vdupq_n_f64(super::C10), r, vdupq_n_f64(super::C11));
            let q12 = vfmaq_f64(vdupq_n_f64(super::C12), r, vdupq_n_f64(super::C13));

            let t0 = vfmaq_f64(q2, r2, q4);
            let t1 = vfmaq_f64(q6, r2, q8);
            let t2 = vfmaq_f64(q10, r2, q12);
            let poly = vfmaq_f64(t0, r4, vfmaq_f64(t1, r4, t2));
            let rem = vfmaq_f64(r, r2, poly);

            let ki = vcvtq_s64_f64(kf);
            let bits = vshlq_n_s64::<52>(vaddq_s64(ki, vdupq_n_s64(1023)));
            let scale = vreinterpretq_f64_s64(bits);
            vfmaq_f64(scale, scale, rem)
        }
    }

    /// Evaluates `exp(x)` for a single element using the exact same SIMD polynomial
    /// as `exp_f64x2` when `|x| <= EXP_FAST_LIMIT`, guaranteeing bit-for-bit
    /// invariance across slice lengths, offsets, and neighboring lanes.
    ///
    /// # Safety
    /// NEON is baseline on `aarch64`.
    #[inline(always)]
    unsafe fn exp_one(x: f64) -> f64 {
        if x.abs() <= super::EXP_FAST_LIMIT {
            // SAFETY: NEON is baseline on aarch64 and `|x| <= EXP_FAST_LIMIT`.
            unsafe { vgetq_lane_f64::<0>(exp_f64x2(vdupq_n_f64(x))) }
        } else {
            x.exp()
        }
    }

    /// Vectorized `exp` from `sp` to `dp` (`sp` and `dp` may be identical for in-place).
    ///
    /// # Safety
    /// `sp` must be readable and `dp` writable for `rem` elements, and they must either
    /// be non-overlapping or equal.
    unsafe fn exp_ptrs(mut sp: *const f64, mut dp: *mut f64, mut rem: usize) {
        // SAFETY: Caller guarantees `sp` and `dp` are valid for `rem` elements and non-overlapping or equal.
        unsafe {
            let limit = vdupq_n_f64(super::EXP_FAST_LIMIT);
            while rem >= 8 {
                let x0 = vld1q_f64(sp);
                let x1 = vld1q_f64(sp.add(2));
                let x2 = vld1q_f64(sp.add(4));
                let x3 = vld1q_f64(sp.add(6));
                let m0 = vcleq_f64(vabsq_f64(x0), limit);
                let m1 = vcleq_f64(vabsq_f64(x1), limit);
                let m2 = vcleq_f64(vabsq_f64(x2), limit);
                let m3 = vcleq_f64(vabsq_f64(x3), limit);
                let m = vandq_u64(vandq_u64(m0, m1), vandq_u64(m2, m3));
                if (vgetq_lane_u64::<0>(m) & vgetq_lane_u64::<1>(m)) == u64::MAX {
                    vst1q_f64(dp, exp_f64x2(x0));
                    vst1q_f64(dp.add(2), exp_f64x2(x1));
                    vst1q_f64(dp.add(4), exp_f64x2(x2));
                    vst1q_f64(dp.add(6), exp_f64x2(x3));
                } else {
                    for k in 0..8 {
                        *dp.add(k) = exp_one(*sp.add(k));
                    }
                }
                sp = sp.add(8);
                dp = dp.add(8);
                rem -= 8;
            }
            while rem >= 2 {
                let x0 = vld1q_f64(sp);
                let m = vcleq_f64(vabsq_f64(x0), limit);
                if (vgetq_lane_u64::<0>(m) & vgetq_lane_u64::<1>(m)) == u64::MAX {
                    vst1q_f64(dp, exp_f64x2(x0));
                } else {
                    *dp = exp_one(*sp);
                    *dp.add(1) = exp_one(*sp.add(1));
                }
                sp = sp.add(2);
                dp = dp.add(2);
                rem -= 2;
            }
            if rem == 1 {
                *dp = exp_one(*sp);
            }
        }
    }

    pub(super) fn exp_slice_into(src: &[f64], dst: &mut [f64]) {
        // SAFETY: `src` and `dst` are non-overlapping slices of at least `len` elements.
        unsafe { exp_ptrs(src.as_ptr(), dst.as_mut_ptr(), src.len().min(dst.len())) };
    }

    pub(super) fn exp_slice(values: &mut [f64]) {
        let ptr = values.as_mut_ptr();
        // SAFETY: `ptr` is valid for `values.len()` elements; loads precede stores per block.
        unsafe { exp_ptrs(ptr, ptr, values.len()) };
    }

    #[inline]
    pub(super) fn max_ignore_nan(values: &[f64]) -> f64 {
        let (mut ptr, mut len) = (values.as_ptr(), values.len());
        // SAFETY: NEON is baseline on aarch64; pointer offsets remain in bounds.
        unsafe {
            neon_fold1!(
                ptr,
                len,
                vdupq_n_f64(f64::NAN),
                |a, v| vmaxnmq_f64(a, v),
                vmaxnmq_f64,
                vmaxnmvq_f64,
                |t, x| t.max(x)
            )
        }
    }

    #[inline]
    pub(super) fn first_below(values: &[f64], threshold: f64) -> Option<usize> {
        let len = values.len();
        let mut offset = 0usize;
        // SAFETY: NEON is baseline on aarch64; pointer offsets remain in bounds.
        unsafe {
            let base = values.as_ptr();
            while offset + 16 <= len {
                let p = base.add(offset);
                let m0 = vminnmq_f64(vld1q_f64(p), vld1q_f64(p.add(2)));
                let m1 = vminnmq_f64(vld1q_f64(p.add(4)), vld1q_f64(p.add(6)));
                let m2 = vminnmq_f64(vld1q_f64(p.add(8)), vld1q_f64(p.add(10)));
                let m3 = vminnmq_f64(vld1q_f64(p.add(12)), vld1q_f64(p.add(14)));
                let m = vminnmq_f64(vminnmq_f64(m0, m1), vminnmq_f64(m2, m3));
                if vminnmvq_f64(m) < threshold {
                    for k in 0..16 {
                        if *p.add(k) < threshold {
                            return Some(offset + k);
                        }
                    }
                }
                offset += 16;
            }
        }
        values[offset..]
            .iter()
            .position(|&v| v < threshold)
            .map(|k| offset + k)
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
mod avx2 {
    use std::arch::x86_64::*;

    /// Horizontal sum of four `f64` lanes.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `avx2`.
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256(v: __m256d) -> f64 {
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let sum2 = _mm_add_pd(lo, hi);
        let shuf = _mm_unpackhi_pd(sum2, sum2);
        _mm_cvtsd_f64(_mm_add_sd(sum2, shuf))
    }

    macro_rules! avx2_fold1 {
        (
            $ptr:ident,
            $len:ident,
            |$a:ident, $v:ident| $step:expr,
            |$t:ident, $x:ident| $tail1:expr
        ) => {{
            let (mut a0, mut a1, mut a2, mut a3) = (
                _mm256_setzero_pd(),
                _mm256_setzero_pd(),
                _mm256_setzero_pd(),
                _mm256_setzero_pd(),
            );
            while $len >= 16 {
                {
                    let ($a, $v) = (a0, _mm256_loadu_pd($ptr));
                    a0 = $step;
                }
                {
                    let ($a, $v) = (a1, _mm256_loadu_pd($ptr.add(4)));
                    a1 = $step;
                }
                {
                    let ($a, $v) = (a2, _mm256_loadu_pd($ptr.add(8)));
                    a2 = $step;
                }
                {
                    let ($a, $v) = (a3, _mm256_loadu_pd($ptr.add(12)));
                    a3 = $step;
                }
                $ptr = $ptr.add(16);
                $len -= 16;
            }
            while $len >= 4 {
                {
                    let ($a, $v) = (a0, _mm256_loadu_pd($ptr));
                    a0 = $step;
                }
                $ptr = $ptr.add(4);
                $len -= 4;
            }
            let mut total = hsum256(_mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3)));
            for k in 0..$len {
                let ($t, $x) = (total, *$ptr.add(k));
                total = $tail1;
            }
            total
        }};
    }

    /// AVX2 horizontal sum over `data`.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `avx2`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sum_f64(data: &[f64]) -> f64 {
        let (mut ptr, mut len) = (data.as_ptr(), data.len());
        avx2_fold1!(ptr, len, |a, v| _mm256_add_pd(a, v), |t, x| t + x)
    }

    /// AVX2+FMA dot product over `a` and `b`.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot_product(a: &[f64], b: &[f64]) -> f64 {
        let mut len = a.len().min(b.len());
        let (mut pa, mut pb) = (a.as_ptr(), b.as_ptr());
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_pd(),
            _mm256_setzero_pd(),
            _mm256_setzero_pd(),
            _mm256_setzero_pd(),
        );
        while len >= 16 {
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa), _mm256_loadu_pd(pb), a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(4)), _mm256_loadu_pd(pb.add(4)), a1);
            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(8)), _mm256_loadu_pd(pb.add(8)), a2);
            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(12)), _mm256_loadu_pd(pb.add(12)), a3);
            pa = pa.add(16);
            pb = pb.add(16);
            len -= 16;
        }
        while len >= 4 {
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa), _mm256_loadu_pd(pb), a0);
            pa = pa.add(4);
            pb = pb.add(4);
            len -= 4;
        }
        let mut total = hsum256(_mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3)));
        for k in 0..len {
            total = (*pa.add(k)).mul_add(*pb.add(k), total);
        }
        total
    }

    /// AVX2+FMA sum of squares over `values`.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn sum_of_squares(values: &[f64]) -> f64 {
        let (mut ptr, mut len) = (values.as_ptr(), values.len());
        avx2_fold1!(ptr, len, |a, v| _mm256_fmadd_pd(v, v, a), |t, x| x
            .mul_add(x, t))
    }

    /// AVX2+FMA sum of squared deviations from `mean`.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn sum_squared_diffs(values: &[f64], mean: f64) -> f64 {
        let (mut ptr, mut len) = (values.as_ptr(), values.len());
        let vm = _mm256_set1_pd(mean);
        avx2_fold1!(
            ptr,
            len,
            |a, v| {
                let d = _mm256_sub_pd(v, vm);
                _mm256_fmadd_pd(d, d, a)
            },
            |t, x| {
                let d = x - mean;
                d.mul_add(d, t)
            }
        )
    }

    /// Evaluates `exp(x)` on four lanes in `[-EXP_FAST_LIMIT, EXP_FAST_LIMIT]`.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `avx2` and `fma`, and all lanes have
    /// `|x| <= EXP_FAST_LIMIT`.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn exp_f64x4(x: __m256d) -> __m256d {
        let kf = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_pd(x, _mm256_set1_pd(super::INV_LN2)),
        );
        let r = _mm256_fnmadd_pd(
            kf,
            _mm256_set1_pd(super::LN2_LO),
            _mm256_fnmadd_pd(kf, _mm256_set1_pd(super::LN2_HI), x),
        );
        let r2 = _mm256_mul_pd(r, r);
        let r4 = _mm256_mul_pd(r2, r2);

        let q2 = _mm256_fmadd_pd(r, _mm256_set1_pd(super::C3), _mm256_set1_pd(super::C2));
        let q4 = _mm256_fmadd_pd(r, _mm256_set1_pd(super::C5), _mm256_set1_pd(super::C4));
        let q6 = _mm256_fmadd_pd(r, _mm256_set1_pd(super::C7), _mm256_set1_pd(super::C6));
        let q8 = _mm256_fmadd_pd(r, _mm256_set1_pd(super::C9), _mm256_set1_pd(super::C8));
        let q10 = _mm256_fmadd_pd(r, _mm256_set1_pd(super::C11), _mm256_set1_pd(super::C10));
        let q12 = _mm256_fmadd_pd(r, _mm256_set1_pd(super::C13), _mm256_set1_pd(super::C12));

        let t0 = _mm256_fmadd_pd(r2, q4, q2);
        let t1 = _mm256_fmadd_pd(r2, q8, q6);
        let t2 = _mm256_fmadd_pd(r2, q12, q10);
        let poly = _mm256_fmadd_pd(r4, _mm256_fmadd_pd(r4, t2, t1), t0);
        let rem = _mm256_fmadd_pd(r2, poly, r);

        let ki64 = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(kf));
        let bits = _mm256_slli_epi64::<52>(_mm256_add_epi64(ki64, _mm256_set1_epi64x(1023)));
        let scale = _mm256_castsi256_pd(bits);
        _mm256_fmadd_pd(scale, rem, scale)
    }

    /// Evaluates `exp(x)` for a single element using the exact same SIMD polynomial
    /// as `exp_f64x4` when `|x| <= EXP_FAST_LIMIT`, guaranteeing bit-for-bit
    /// invariance across slice lengths, offsets, and neighboring lanes.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn exp_one(x: f64) -> f64 {
        if x.abs() <= super::EXP_FAST_LIMIT {
            _mm_cvtsd_f64(_mm256_castpd256_pd128(exp_f64x4(_mm256_set1_pd(x))))
        } else {
            x.exp()
        }
    }

    /// Vectorized `exp` from `sp` to `dp` (`sp` and `dp` may be identical for in-place).
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `avx2` and `fma`; `sp` must be readable and `dp`
    /// writable for `rem` elements, and they must either be non-overlapping or equal.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn exp_ptrs(mut sp: *const f64, mut dp: *mut f64, mut rem: usize) {
        let limit = _mm256_set1_pd(super::EXP_FAST_LIMIT);
        let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffff));
        while rem >= 8 {
            let x0 = _mm256_loadu_pd(sp);
            let x1 = _mm256_loadu_pd(sp.add(4));
            let m0 = _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_and_pd(x0, abs_mask), limit);
            let m1 = _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_and_pd(x1, abs_mask), limit);
            if _mm256_movemask_pd(_mm256_and_pd(m0, m1)) == 0xf {
                _mm256_storeu_pd(dp, exp_f64x4(x0));
                _mm256_storeu_pd(dp.add(4), exp_f64x4(x1));
            } else {
                for k in 0..8 {
                    *dp.add(k) = exp_one(*sp.add(k));
                }
            }
            sp = sp.add(8);
            dp = dp.add(8);
            rem -= 8;
        }
        while rem >= 4 {
            let x0 = _mm256_loadu_pd(sp);
            let m0 = _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_and_pd(x0, abs_mask), limit);
            if _mm256_movemask_pd(m0) == 0xf {
                _mm256_storeu_pd(dp, exp_f64x4(x0));
            } else {
                for k in 0..4 {
                    *dp.add(k) = exp_one(*sp.add(k));
                }
            }
            sp = sp.add(4);
            dp = dp.add(4);
            rem -= 4;
        }
        if rem > 0 {
            let mut in_buf = [0.0f64; 4];
            for (k, slot) in in_buf.iter_mut().take(rem).enumerate() {
                *slot = *sp.add(k);
            }
            let x0 = _mm256_loadu_pd(in_buf.as_ptr());
            let m0 = _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_and_pd(x0, abs_mask), limit);
            if _mm256_movemask_pd(m0) == 0xf {
                let mut out_buf = [0.0f64; 4];
                _mm256_storeu_pd(out_buf.as_mut_ptr(), exp_f64x4(x0));
                for (k, &val) in out_buf.iter().take(rem).enumerate() {
                    *dp.add(k) = val;
                }
            } else {
                for k in 0..rem {
                    *dp.add(k) = exp_one(*sp.add(k));
                }
            }
        }
    }

    /// Vectorized `dst[i] = exp(src[i])` using AVX2+FMA.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn exp_slice_into(src: &[f64], dst: &mut [f64]) {
        exp_ptrs(src.as_ptr(), dst.as_mut_ptr(), src.len().min(dst.len()));
    }

    /// Vectorized in-place `exp` using AVX2+FMA.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `avx2` and `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn exp_slice(values: &mut [f64]) {
        let ptr = values.as_mut_ptr();
        exp_ptrs(ptr, ptr, values.len());
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const EXP_FAST_LIMIT: f64 = 700.0;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const INV_LN2: f64 = std::f64::consts::LOG2_E;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fef0_0000);
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const LN2_LO: f64 = f64::from_bits(0x3dd4_73de_6af2_78ed);
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const C2: f64 = 5e-1;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const C3: f64 = 1.666_666_666_666_666_6e-1;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const C4: f64 = 4.166_666_666_666_666_4e-2;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const C5: f64 = 8.333_333_333_333_333e-3;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const C6: f64 = 1.388_888_888_888_889e-3;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const C7: f64 = 1.984_126_984_126_984e-4;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const C8: f64 = 2.480_158_730_158_73e-5;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const C9: f64 = 2.755_731_922_398_589_3e-6;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const C10: f64 = 2.755_731_922_398_589e-7;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const C11: f64 = 2.505_210_838_544_172e-8;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const C12: f64 = 2.087_675_698_786_81e-9;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const C13: f64 = 1.605_904_383_682_161_3e-10;

#[cfg(not(target_arch = "aarch64"))]
fn fold_scalar_8(values: &[f64], f: impl Fn(f64) -> f64) -> f64 {
    let mut acc = [0.0; 8];
    let chunks = values.chunks_exact(8);
    let rem = chunks.remainder();
    for chunk in chunks {
        for lane in 0..8 {
            acc[lane] += f(chunk[lane]);
        }
    }
    let mut total =
        ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for &v in rem {
        total += f(v);
    }
    total
}

#[cfg(not(target_arch = "aarch64"))]
fn dot_product_scalar(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut acc = [0.0; 8];
    let (ac, bc) = (a[..n].chunks_exact(8), b[..n].chunks_exact(8));
    let (ar, br) = (ac.remainder(), bc.remainder());
    for (x, y) in ac.zip(bc) {
        for lane in 0..8 {
            acc[lane] = x[lane].mul_add(y[lane], acc[lane]);
        }
    }
    let mut total =
        ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&x, &y) in ar.iter().zip(br) {
        total = x.mul_add(y, total);
    }
    total
}

macro_rules! dispatch_simd {
    ($neon:expr, avx2_only: $avx2:expr, $scalar:expr) => {{
        #[cfg(target_arch = "aarch64")]
        {
            $neon
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 support checked above.
                unsafe { $avx2 }
            } else {
                $scalar
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            $scalar
        }
    }};
    ($neon:expr, avx2_fma: $avx2:expr, $scalar:expr) => {{
        #[cfg(target_arch = "aarch64")]
        {
            $neon
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: AVX2+FMA support checked above.
                unsafe { $avx2 }
            } else {
                $scalar
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            $scalar
        }
    }};
}

pub fn sum_f64(data: &[f64]) -> f64 {
    dispatch_simd!(
        neon::sum_f64(data),
        avx2_only: avx2::sum_f64(data),
        fold_scalar_8(data, |v| v)
    )
}

pub fn dot_product(a: &[f64], b: &[f64]) -> f64 {
    dispatch_simd!(
        neon::dot_product(a, b),
        avx2_fma: avx2::dot_product(a, b),
        dot_product_scalar(a, b)
    )
}

pub fn sum_of_squares(values: &[f64]) -> f64 {
    dispatch_simd!(
        neon::sum_of_squares(values),
        avx2_fma: avx2::sum_of_squares(values),
        fold_scalar_8(values, |v| v * v)
    )
}

pub fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        sum_f64(values) / values.len() as f64
    }
}

pub fn subtract_scalar(values: &[f64], scalar: f64) -> Vec<f64> {
    values.iter().map(|&value| value - scalar).collect()
}

pub fn variance(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let m = sum_f64(values) / values.len() as f64;
    let ss = dispatch_simd!(
        neon::sum_squared_diffs(values, m),
        avx2_fma: avx2::sum_squared_diffs(values, m),
        fold_scalar_8(values, |v| {
            let d = v - m;
            d * d
        })
    );
    ss / (values.len() - 1) as f64
}

/// Vectorized `exp(x)` in place, accurate to <= 1 ULP across the full `f64` domain.
pub(crate) fn exp_slice(values: &mut [f64]) {
    dispatch_simd!(
        neon::exp_slice(values),
        avx2_fma: avx2::exp_slice(values),
        for v in values.iter_mut() {
            *v = v.exp();
        }
    );
}

/// Vectorized `dst[i] = exp(src[i])`, accurate to <= 1 ULP across the full `f64` domain.
pub(crate) fn exp_slice_into(src: &[f64], dst: &mut [f64]) {
    dispatch_simd!(
        neon::exp_slice_into(src, dst),
        avx2_fma: avx2::exp_slice_into(src, dst),
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s.exp();
        }
    );
}

/// Vectorized `values.iter().copied().fold(f64::NAN, f64::max)`.
pub(crate) fn max_ignore_nan(values: &[f64]) -> f64 {
    #[cfg(target_arch = "aarch64")]
    {
        neon::max_ignore_nan(values)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        values.iter().copied().fold(f64::NAN, f64::max)
    }
}

/// Vectorized search for the first index `i` with `values[i] < threshold` (exact with NaNs).
pub(crate) fn first_below(values: &[f64], threshold: f64) -> Option<usize> {
    #[cfg(target_arch = "aarch64")]
    {
        neon::first_below(values, threshold)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        values.iter().position(|&v| v < threshold)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sum() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        assert!((sum_f64(&data) - 55.0).abs() < 1e-10);
        assert_eq!(sum_f64(&[]), 0.0);
        for n in 0..40 {
            let v: Vec<f64> = (1..=n).map(|i| i as f64).collect();
            assert_eq!(sum_f64(&v), (n * (n + 1) / 2) as f64, "n={n}");
        }
    }

    #[test]
    fn test_dot_product() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![2.0, 3.0, 4.0, 5.0, 6.0];
        assert!((dot_product(&a, &b) - 70.0).abs() < 1e-10);
        assert_eq!(dot_product(&[], &[]), 0.0);
        assert!((dot_product(&a[..2], &b) - 8.0).abs() < 1e-10);
        assert!((sum_of_squares(&a) - 55.0).abs() < 1e-10);
        for n in 0..40 {
            let x: Vec<f64> = (1..=n).map(|i| i as f64 * 0.25).collect();
            let y: Vec<f64> = (1..=n).map(|i| (n + 1 - i) as f64 * 0.5).collect();
            let expected: f64 = x.iter().zip(&y).map(|(l, r)| l * r).sum();
            assert!((dot_product(&x, &y) - expected).abs() <= 1e-12 * expected.abs().max(1.0));
            let expected_sq: f64 = x.iter().map(|v| v * v).sum();
            assert!((sum_of_squares(&x) - expected_sq).abs() <= 1e-12 * expected_sq.abs().max(1.0));
        }
    }

    #[test]
    fn test_mean_and_variance() {
        let values = vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        assert!((mean(&values) - 5.0).abs() < 1e-12);
        assert!((variance(&values) - 32.0 / 7.0).abs() < 1e-12);
        assert_eq!(mean(&[]), 0.0);
        assert_eq!(variance(&[1.0]), 0.0);
        assert_eq!(subtract_scalar(&[5.0, 10.0], 5.0), vec![0.0, 5.0]);
        for n in 2..40 {
            let v: Vec<f64> = (0..n).map(|i| (i as f64) * 0.37 - 5.0).collect();
            let m = v.iter().sum::<f64>() / n as f64;
            let expected = v.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / (n - 1) as f64;
            assert!((variance(&v) - expected).abs() <= 1e-12 * expected.abs().max(1.0));
        }
    }

    #[test]
    fn test_large_array_matches_naive_sum() {
        let n = 10_000;
        let a: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let b: Vec<f64> = (0..n).map(|i| (i * 2) as f64).collect();
        let expected: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot_product(&a, &b) - expected).abs() < 1e-6);
        let expected: f64 = a.iter().sum();
        assert!((sum_f64(&a) - expected).abs() < 1e-6);
    }

    #[test]
    fn test_exp_slice_accuracy_and_edges() {
        let mut xs: Vec<f64> = (-1000..=1000).map(|i| i as f64 * 0.7).collect();
        xs.extend_from_slice(&[
            0.0,
            -0.0,
            1e-16,
            -1e-16,
            1e-300,
            -1e-300,
            0.34657359027997264,
            -0.34657359027997264,
            699.9,
            -699.9,
            700.0,
            -700.0,
            709.0,
            -709.0,
            -745.0,
            750.0,
            -750.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ]);
        let mut out_inplace = xs.clone();
        let mut out_into = vec![0.0; xs.len()];
        exp_slice(&mut out_inplace);
        exp_slice_into(&xs, &mut out_into);
        for (idx, ((&x, &a), &b)) in xs.iter().zip(&out_inplace).zip(&out_into).enumerate() {
            let expected = x.exp();
            if expected.is_nan() {
                assert!(a.is_nan() && b.is_nan(), "idx={idx} x={x}");
            } else if expected.is_infinite() || expected == 0.0 {
                assert_eq!(a.to_bits(), expected.to_bits(), "idx={idx} x={x}");
                assert_eq!(b.to_bits(), expected.to_bits(), "idx={idx} x={x}");
            } else {
                let ulp_a = a.to_bits().abs_diff(expected.to_bits());
                let ulp_b = b.to_bits().abs_diff(expected.to_bits());
                assert!(
                    ulp_a <= 1 && ulp_b <= 1,
                    "idx={idx} x={x}: a={a:.17e} b={b:.17e} expected={expected:.17e} ulp=({ulp_a},{ulp_b})"
                );
            }
        }
    }

    #[test]
    fn test_exp_slice_shift_length_and_neighbor_invariance() {
        let probes = [
            -700.0,
            -12.3456789,
            -0.34657359027997264,
            -1e-16,
            0.0,
            0.1959963984540054,
            0.3919927969080108,
            1.7320508075688772,
            12.3456789,
            700.0,
            750.0,
            -750.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for &x in &probes {
            let mut single = [x];
            exp_slice(&mut single);
            let expected_bits = single[0].to_bits();

            let mut shifted = [0.0, 0.1, 0.2, x, 0.3];
            exp_slice(&mut shifted);
            assert_eq!(
                shifted[3].to_bits(),
                expected_bits,
                "shifted mismatch for x={x}"
            );

            for len in 1..=19 {
                for pos in 0..len {
                    let mut buf = vec![0.125; len];
                    buf[pos] = x;
                    let mut dst = vec![0.0; len];
                    exp_slice_into(&buf, &mut dst);
                    exp_slice(&mut buf);
                    assert_eq!(
                        buf[pos].to_bits(),
                        expected_bits,
                        "in-place mismatch for x={x} len={len} pos={pos}"
                    );
                    assert_eq!(
                        dst[pos].to_bits(),
                        expected_bits,
                        "out-of-place mismatch for x={x} len={len} pos={pos}"
                    );
                }
            }

            // Neighboring out-of-range or NaN lanes must not alter `x`'s bits.
            for neighbor in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 750.0, -750.0] {
                for len in [2usize, 3, 4, 8, 9, 11] {
                    let mut buf = vec![0.25; len];
                    buf[0] = neighbor;
                    buf[len - 1] = x;
                    let mut dst = vec![0.0; len];
                    exp_slice_into(&buf, &mut dst);
                    exp_slice(&mut buf);
                    assert_eq!(
                        buf[len - 1].to_bits(),
                        expected_bits,
                        "neighbor={neighbor} altered in-place bits for x={x} len={len}"
                    );
                    assert_eq!(
                        dst[len - 1].to_bits(),
                        expected_bits,
                        "neighbor={neighbor} altered out-of-place bits for x={x} len={len}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_max_ignore_nan_and_first_below_all_lengths_and_nans() {
        assert!(max_ignore_nan(&[]).is_nan());
        assert!(max_ignore_nan(&[f64::NAN, f64::NAN]).is_nan());
        assert_eq!(first_below(&[], 0.5), None);
        assert_eq!(first_below(&[f64::NAN; 20], 0.5), None);

        for len in 0..48 {
            let mut v: Vec<f64> = (0..len)
                .map(|i| {
                    if i % 7 == 2 {
                        f64::NAN
                    } else {
                        1.0 - (i as f64) * 0.015
                    }
                })
                .collect();
            if len > 10 {
                v[len - 2] = 0.99;
                v[len - 1] = 0.1;
            }
            let expected_max = v.iter().copied().fold(f64::NAN, f64::max);
            let got_max = max_ignore_nan(&v);
            if expected_max.is_nan() {
                assert!(got_max.is_nan(), "len={len}");
            } else {
                assert_eq!(got_max.to_bits(), expected_max.to_bits(), "len={len}");
            }
            for thresh in [0.0, 0.4, 0.5, 0.85, 1.0, 2.0] {
                assert_eq!(
                    first_below(&v, thresh),
                    v.iter().position(|&x| x < thresh),
                    "len={len} thresh={thresh}"
                );
            }
        }
    }
}
