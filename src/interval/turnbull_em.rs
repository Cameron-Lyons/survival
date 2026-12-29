use crate::error::{SurvivalError, SurvivalResult};
use rayon::prelude::*;
use std::ops::Range;

/// Aitken acceleration can select a different iterate after even a one-ulp
/// change. Each interval sum and each output weight must retain its exact row order.
pub(super) struct TurnbullWeights<'a> {
    supports: &'a [Range<usize>],
    weights: &'a [f64],
    mode: ImputationMode,
}

enum ImputationMode {
    Unit,
    Uniform(UniformSupport),
    Direct(Vec<(u32, u32)>),
    Dense(DenseIntervals),
}

struct UniformSupport {
    range: Range<usize>,
    factors: Vec<f64>,
    parallel: bool,
}

impl<'a> TurnbullWeights<'a> {
    pub(super) fn new(supports: &'a [Range<usize>], weights: &'a [f64], jumps: usize) -> Self {
        let mut visits = 0usize;
        let mut all_unit = true;
        let first_range = supports.first().cloned();
        let mut all_same = !supports.is_empty();
        for range in supports {
            let len = range.len();
            visits = visits.saturating_add(len);
            all_unit &= len == 1;
            all_same &= first_range.as_ref() == Some(range);
        }
        let mode = if all_unit {
            ImputationMode::Unit
        } else if all_same && visits > 256 {
            ImputationMode::Uniform(UniformSupport {
                range: first_range.unwrap(),
                factors: vec![0.0; supports.len()],
                parallel: visits >= 1_000_000,
            })
        } else if visits > 4096
            && visits / 16 > supports.len().saturating_add(jumps)
            && supports.len() < MAX_STRIP_ROWS
            && jumps > 0
        {
            ImputationMode::Dense(DenseIntervals::new(supports, jumps, visits))
        } else {
            ImputationMode::Direct(
                supports
                    .iter()
                    .map(|r| {
                        assert!(r.start <= r.end && r.end <= jumps);
                        (r.start as u32, r.len() as u32)
                    })
                    .collect(),
            )
        };
        Self {
            supports,
            weights,
            mode,
        }
    }

    pub(super) fn loglik(&mut self, jumps: &[f64]) -> f64 {
        match &mut self.mode {
            ImputationMode::Unit => self
                .supports
                .iter()
                .map(|range| jumps[range.start].ln())
                .sum(),
            ImputationMode::Uniform(u) => {
                let ln_mass = exact_sum(&jumps[u.range.clone()]).ln();
                let mut total = -0.0;
                for _ in 0..self.supports.len() {
                    total += ln_mass;
                }
                total
            }
            ImputationMode::Direct(ranges) => direct_loglik(ranges, jumps),
            ImputationMode::Dense(dense) => dense.masses(jumps).iter().map(|p| p.ln()).sum(),
        }
    }

    pub(super) fn redistribute(&mut self, jumps: &[f64], out: &mut [f64]) -> SurvivalResult<()> {
        match &mut self.mode {
            ImputationMode::Unit => {
                out.fill(0.0);
                for (range, &weight) in self.supports.iter().zip(self.weights) {
                    let j = range.start;
                    let jump = jumps[j];
                    let factor = multiplier(weight, jump)?;
                    out[j] += factor * jump;
                }
            }
            ImputationMode::Uniform(u) => {
                let (start, end) = (u.range.start, u.range.end);
                let mass = exact_sum(&jumps[start..end]);
                for (dst, &weight) in u.factors.iter_mut().zip(self.weights) {
                    *dst = multiplier(weight, mass)?;
                }
                out[..start].fill(0.0);
                out[end..].fill(0.0);
                redistribute_uniform(
                    &u.factors,
                    &jumps[start..end],
                    &mut out[start..end],
                    u.parallel,
                );
            }
            ImputationMode::Direct(ranges) => {
                out.fill(0.0);
                direct_redistribute(ranges, self.weights, jumps, out)?;
            }
            ImputationMode::Dense(dense) => {
                let factors = dense.masses(jumps);
                for (mass, &weight) in factors.iter_mut().zip(self.weights) {
                    *mass = multiplier(weight, *mass)?;
                }
                dense.redistribute_from_factors(jumps, out);
            }
        }
        Ok(())
    }
}

#[inline(always)]
fn exact_sum(slice: &[f64]) -> f64 {
    let mut sum = -0.0;
    for &x in slice {
        sum += x;
    }
    sum
}

#[inline(always)]
fn multiplier(weight: f64, mass: f64) -> SurvivalResult<f64> {
    let factor = weight / mass;
    if factor.is_finite() {
        Ok(factor)
    } else {
        Err(SurvivalError::invalid_input(
            "interval-censored observation has no finite probability mass",
        ))
    }
}

/// Exact 4-way interleaved sums of 4 validated `(start, len)` ranges (0-ULP identical to `exact_sum`).
///
/// # Safety
/// `r` must have at least 4 entries, and for each `d` in `0..4`, `jp` must be valid
/// for reads over `r[d].0 as usize .. (r[d].0 as usize + r[d].1 as usize)`.
#[inline(always)]
unsafe fn sum4_ranges(r: &[(u32, u32)], jp: *const f64) -> [f64; 4] {
    let s = [
        r[0].0 as usize,
        r[1].0 as usize,
        r[2].0 as usize,
        r[3].0 as usize,
    ];
    let l = [
        r[0].1 as usize,
        r[1].1 as usize,
        r[2].1 as usize,
        r[3].1 as usize,
    ];
    let common = l[0].min(l[1]).min(l[2]).min(l[3]);
    let mut m = [-0.0; 4];
    // SAFETY: Caller guarantees `jp` is valid for reads over `s[d]..s[d] + l[d]` for `d in 0..4`.
    unsafe {
        for k in 0..common {
            for d in 0..4 {
                m[d] += *jp.add(s[d] + k);
            }
        }
        for d in 0..4 {
            for k in common..l[d] {
                m[d] += *jp.add(s[d] + k);
            }
        }
    }
    m
}

#[inline(always)]
fn add_mass(out: &mut [f64], jumps: &[f64], factor: f64) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let len = out.len().min(jumps.len());
        // SAFETY: NEON is baseline on aarch64; `len <= out.len().min(jumps.len())`,
        // so `op` and `jp` stay strictly within `out` and `jumps` across all loops.
        unsafe {
            let vf = vdupq_n_f64(factor);
            let (mut op, mut jp, mut rem) = (out.as_mut_ptr(), jumps.as_ptr(), len);
            while rem >= 4 {
                vst1q_f64(op, vaddq_f64(vld1q_f64(op), vmulq_f64(vf, vld1q_f64(jp))));
                vst1q_f64(
                    op.add(2),
                    vaddq_f64(vld1q_f64(op.add(2)), vmulq_f64(vf, vld1q_f64(jp.add(2)))),
                );
                op = op.add(4);
                jp = jp.add(4);
                rem -= 4;
            }
            if rem >= 2 {
                vst1q_f64(op, vaddq_f64(vld1q_f64(op), vmulq_f64(vf, vld1q_f64(jp))));
                op = op.add(2);
                jp = jp.add(2);
                rem -= 2;
            }
            if rem == 1 {
                *op += factor * *jp;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (weight, &jump) in out.iter_mut().zip(jumps) {
        *weight += factor * jump;
    }
}

fn direct_loglik(ranges: &[(u32, u32)], jumps: &[f64]) -> f64 {
    let n = ranges.len();
    let jp = jumps.as_ptr();
    let mut total = -0.0;
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n == ranges.len()`, and `TurnbullWeights::new` asserted
        // every `(s, l)` satisfies `s + l <= jumps.len()`.
        let m = unsafe { sum4_ranges(&ranges[i..i + 4], jp) };
        for v in m {
            total += v.ln();
        }
        i += 4;
    }
    for &(s, l) in &ranges[i..] {
        total += exact_sum(&jumps[s as usize..s as usize + l as usize]).ln();
    }
    total
}

fn direct_redistribute(
    ranges: &[(u32, u32)],
    weights: &[f64],
    jumps: &[f64],
    out: &mut [f64],
) -> SurvivalResult<()> {
    let n = ranges.len();
    let jp = jumps.as_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n == ranges.len()`, and `TurnbullWeights::new` asserted
        // every `(s, l)` satisfies `s + l <= jumps.len()`.
        let m = unsafe { sum4_ranges(&ranges[i..i + 4], jp) };
        // SAFETY: `i + 4 <= ranges.len() == weights.len()`, and every `(s, l)` lies within
        // `0..jumps.len() == out.len()`.
        unsafe {
            let f = [
                *weights.get_unchecked(i) / m[0],
                *weights.get_unchecked(i + 1) / m[1],
                *weights.get_unchecked(i + 2) / m[2],
                *weights.get_unchecked(i + 3) / m[3],
            ];
            if !f.iter().all(|v| v.is_finite()) {
                return Err(SurvivalError::invalid_input(
                    "interval-censored observation has no finite probability mass",
                ));
            }
            for d in 0..4 {
                let (s, l) = (ranges[i + d].0 as usize, ranges[i + d].1 as usize);
                add_mass(
                    out.get_unchecked_mut(s..s + l),
                    jumps.get_unchecked(s..s + l),
                    f[d],
                );
            }
        }
        i += 4;
    }
    for (k, &(s, l)) in ranges[i..].iter().enumerate() {
        let (s, l) = (s as usize, l as usize);
        let slice = &jumps[s..s + l];
        let factor = multiplier(weights[i + k], exact_sum(slice))?;
        add_mass(&mut out[s..s + l], slice, factor);
    }
    Ok(())
}

/// Loads 16 contiguous `f64` values into 8 NEON vectors.
///
/// # Safety
/// NEON is baseline on aarch64; `p` must be valid for reads of 16 contiguous `f64` elements.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load16(p: *const f64) -> [std::arch::aarch64::float64x2_t; 8] {
    use std::arch::aarch64::vld1q_f64;
    // SAFETY: Caller guarantees `p` is valid for reads of 16 contiguous `f64` elements.
    unsafe { std::array::from_fn(|k| vld1q_f64(p.add(k * 2))) }
}

/// Stores 8 NEON vectors into 16 contiguous `f64` slots.
///
/// # Safety
/// NEON is baseline on aarch64; `p` must be valid for writes of 16 contiguous `f64` elements.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store16(p: *mut f64, v: [std::arch::aarch64::float64x2_t; 8]) {
    use std::arch::aarch64::vst1q_f64;
    // SAFETY: Caller guarantees `p` is valid for writes of 16 contiguous `f64` elements.
    unsafe {
        for (k, &val) in v.iter().enumerate() {
            vst1q_f64(p.add(k * 2), val);
        }
    }
}

/// Exact non-FMA `acc += f * jmp` across 16 f64 lanes (matches scalar `acc += f * jmp` bit-for-bit).
///
/// # Safety
/// NEON is baseline on aarch64; no memory is accessed.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn acc16(
    acc: &mut [std::arch::aarch64::float64x2_t; 8],
    f: f64,
    jmp: &[std::arch::aarch64::float64x2_t; 8],
) {
    use std::arch::aarch64::*;
    // SAFETY: NEON intrinsics are baseline on aarch64; no memory is accessed.
    unsafe {
        let vf = vdupq_n_f64(f);
        for k in 0..8 {
            acc[k] = vaddq_f64(acc[k], vmulq_f64(vf, jmp[k]));
        }
    }
}

/// Register-blocked 16-wide exact accumulation of `out[j] = sum_r (factors[r] * jumps[j])`
/// in exact ascending row order.
fn accumulate_uniform_slice(factors: &[f64], jumps: &[f64], out: &mut [f64]) {
    let len = out.len();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut j0 = 0usize;
        // SAFETY: NEON is baseline on aarch64; `jumps` and `out` have matching length `len`,
        // and each loop checks `j0 + 16 <= len` or `j0 + 2 <= len` before vector loads/stores.
        unsafe {
            while j0 + 16 <= len {
                let jmp = load16(jumps.as_ptr().add(j0));
                let mut acc = [vdupq_n_f64(0.0); 8];
                for &f in factors {
                    acc16(&mut acc, f, &jmp);
                }
                store16(out.as_mut_ptr().add(j0), acc);
                j0 += 16;
            }
            while j0 + 2 <= len {
                let jmp0 = vld1q_f64(jumps.as_ptr().add(j0));
                let mut acc0 = vdupq_n_f64(0.0);
                for &f in factors {
                    acc0 = vaddq_f64(acc0, vmulq_f64(vdupq_n_f64(f), jmp0));
                }
                vst1q_f64(out.as_mut_ptr().add(j0), acc0);
                j0 += 2;
            }
        }
        if j0 < len {
            let jmp = jumps[j0];
            out[j0] = factors.iter().fold(0.0, |acc, &f| acc + f * jmp);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut j0 = 0usize;
        while j0 + 8 <= len {
            let mut acc = [0.0f64; 8];
            let jmp = &jumps[j0..j0 + 8];
            for &f in factors {
                for k in 0..8 {
                    acc[k] += f * jmp[k];
                }
            }
            out[j0..j0 + 8].copy_from_slice(&acc);
            j0 += 8;
        }
        for j in j0..len {
            let jmp = jumps[j];
            out[j] = factors.iter().fold(0.0, |acc, &f| acc + f * jmp);
        }
    }
}

fn redistribute_uniform(factors: &[f64], jumps: &[f64], out: &mut [f64], parallel: bool) {
    let tasks = if parallel && out.len() >= 64 {
        rayon::current_num_threads().min(8)
    } else {
        1
    };
    if tasks <= 1 {
        accumulate_uniform_slice(factors, jumps, out);
        return;
    }
    let n_chunks = (tasks * 2).min(out.len().div_ceil(32)).max(1);
    let chunk = out.len().div_ceil(n_chunks).div_ceil(16) * 16;
    out.par_chunks_mut(chunk).enumerate().for_each(|(ci, dst)| {
        let off = ci * chunk;
        accumulate_uniform_slice(factors, &jumps[off..off + dst.len()], dst);
    });
}

#[derive(Clone, Copy)]
struct StartGroup {
    start: u32,
    order_lo: u32,
    order_hi: u32,
    work: u32,
}

const STRIP_WIDTH: usize = 16;
const PARTIAL_FLAG: u32 = 1u32 << 31;
const ROW_MASK: u32 = (1u32 << 23) - 1;
const MAX_STRIP_ROWS: usize = 1usize << 23;

/// Compact flat 16-wide strip lists: bit 31 = 0 means full strip (`row = entry`),
/// bit 31 = 1 packs `(ls: 4b, le-1: 4b, row: 23b)` in exact original row order.
struct DenseIntervals {
    order: Vec<u32>,
    sorted_ends: Vec<u32>,
    start_groups: Vec<StartGroup>,
    group_chunks: Vec<Range<usize>>,
    sorted_masses: Vec<f64>,
    row_masses: Vec<f64>,
    n_strips: usize,
    strip_offsets: Vec<usize>,
    strip_entries: Vec<u32>,
    chunk_strips: Vec<Range<usize>>,
}

impl DenseIntervals {
    fn new(supports: &[Range<usize>], jumps: usize, visits: usize) -> Self {
        let tasks = if visits >= 1_000_000 {
            rayon::current_num_threads().min(8)
        } else {
            1
        };
        Self::with_tasks(supports, jumps, tasks)
    }

    fn with_tasks(supports: &[Range<usize>], jumps: usize, tasks: usize) -> Self {
        let m = supports.len();
        let mut order: Vec<u32> = (0..m as u32).collect();
        order.sort_unstable_by_key(|&i| {
            let r = &supports[i as usize];
            (r.start, r.end)
        });
        let sorted_ends: Vec<u32> = order
            .iter()
            .map(|&i| supports[i as usize].end as u32)
            .collect();

        let mut start_groups: Vec<StartGroup> = Vec::new();
        let mut total_work = 0usize;
        let mut pos = 0usize;
        while pos < m {
            let start = supports[order[pos] as usize].start;
            let mut end_pos = pos + 1;
            while end_pos < m && supports[order[end_pos] as usize].start == start {
                end_pos += 1;
            }
            let work = (sorted_ends[end_pos - 1] as usize)
                .saturating_sub(start)
                .max(1);
            total_work += work;
            start_groups.push(StartGroup {
                start: start as u32,
                order_lo: pos as u32,
                order_hi: end_pos as u32,
                work: work as u32,
            });
            pos = end_pos;
        }

        let mass_tasks = if tasks > 1 && total_work >= 200_000 {
            (tasks * 2).min(start_groups.len())
        } else {
            1
        };
        let group_chunks = Self::partition_groups(&start_groups, total_work, mass_tasks);
        let strip_tasks = if tasks > 1 { tasks * 2 } else { 1 };
        let (n_strips, strip_offsets, strip_entries, chunk_strips) =
            Self::build_strip_plan(supports, jumps, strip_tasks);

        Self {
            order,
            sorted_ends,
            start_groups,
            group_chunks,
            sorted_masses: vec![0.0; m],
            row_masses: vec![0.0; m],
            n_strips,
            strip_offsets,
            strip_entries,
            chunk_strips,
        }
    }

    fn partition_groups(
        groups: &[StartGroup],
        total_work: usize,
        tasks: usize,
    ) -> Vec<Range<usize>> {
        let ng = groups.len();
        if tasks <= 1 || ng <= 1 {
            return std::iter::once(0..ng).collect();
        }
        let target = tasks.min(ng);
        let mut chunks = Vec::with_capacity(target);
        let (mut lo, mut acc) = (0usize, 0usize);
        for t in 0..target {
            if lo >= ng {
                break;
            }
            if t + 1 == target {
                chunks.push(lo..ng);
                break;
            }
            let goal = ((t + 1) * total_work) / target;
            let mut hi = lo;
            while hi < ng && (hi == lo || acc < goal) {
                acc += groups[hi].work as usize;
                hi += 1;
            }
            chunks.push(lo..hi);
            lo = hi;
        }
        chunks
    }

    fn build_strip_plan(
        supports: &[Range<usize>],
        jumps: usize,
        tasks: usize,
    ) -> (usize, Vec<usize>, Vec<u32>, Vec<Range<usize>>) {
        let n_strips = jumps.div_ceil(STRIP_WIDTH);
        let mut diff = vec![0isize; n_strips + 1];
        for range in supports {
            if range.start < range.end {
                diff[range.start / STRIP_WIDTH] += 1;
                diff[(range.end - 1) / STRIP_WIDTH + 1] -= 1;
            }
        }
        let mut strip_offsets = Vec::with_capacity(n_strips + 1);
        let (mut running, mut total_entries) = (0isize, 0usize);
        for &d in &diff[..n_strips] {
            strip_offsets.push(total_entries);
            running += d;
            total_entries += running as usize;
        }
        strip_offsets.push(total_entries);

        let chunk_strips = if tasks <= 1 || n_strips <= 1 || total_entries == 0 {
            std::iter::once(0..n_strips).collect()
        } else {
            let target = tasks.min(n_strips);
            let mut chunks = Vec::with_capacity(target);
            let mut lo = 0usize;
            for t in 0..target {
                if lo >= n_strips {
                    break;
                }
                if t + 1 == target {
                    chunks.push(lo..n_strips);
                    break;
                }
                let goal = ((t + 1) * total_entries) / target;
                let hi = (lo + 1 + strip_offsets[lo + 1..=n_strips].partition_point(|&o| o < goal))
                    .clamp(lo + 1, n_strips);
                chunks.push(lo..hi);
                lo = hi;
            }
            chunks
        };

        let mut strip_entries = vec![0u32; total_entries];
        let fill_chunk = |s_lo: usize, s_hi: usize, dst: &mut [u32]| {
            let base_off = strip_offsets[s_lo];
            let mut cursors: Vec<usize> = strip_offsets[s_lo..s_hi]
                .iter()
                .map(|&off| off - base_off)
                .collect();
            let (chunk_j_lo, chunk_j_hi) = (s_lo * STRIP_WIDTH, (s_hi * STRIP_WIDTH).min(jumps));
            let encode_edge = |range: &Range<usize>, s: usize, row_u32: u32| -> u32 {
                let j0 = s * STRIP_WIDTH;
                let ls = range.start.max(j0) - j0;
                let le = range.end.min((j0 + STRIP_WIDTH).min(jumps)) - j0;
                if ls == 0 && le == STRIP_WIDTH {
                    row_u32
                } else {
                    PARTIAL_FLAG | ((ls as u32) << 27) | (((le - 1) as u32) << 23) | row_u32
                }
            };
            let mut push = |s: usize, entry: u32| {
                let p = cursors[s - s_lo];
                cursors[s - s_lo] = p + 1;
                // SAFETY: `strip_offsets` counts the exact number of supports overlapping
                // each strip, so `p < strip_offsets[s + 1] - base_off <= dst.len()`.
                unsafe {
                    *dst.get_unchecked_mut(p) = entry;
                }
            };
            for (row, range) in supports.iter().enumerate() {
                if range.end <= chunk_j_lo || range.start >= chunk_j_hi || range.start >= range.end
                {
                    continue;
                }
                let first_s = (range.start.max(chunk_j_lo) / STRIP_WIDTH).max(s_lo);
                let last_s = ((range.end.min(chunk_j_hi) - 1) / STRIP_WIDTH).min(s_hi - 1);
                let row_u32 = row as u32;
                push(first_s, encode_edge(range, first_s, row_u32));
                if first_s == last_s {
                    continue;
                }
                for s in (first_s + 1)..last_s {
                    push(s, row_u32);
                }
                push(last_s, encode_edge(range, last_s, row_u32));
            }
        };

        if chunk_strips.len() > 1 {
            let mut rem = strip_entries.as_mut_slice();
            let mut slices = Vec::with_capacity(chunk_strips.len());
            for range in &chunk_strips {
                let (a, b) =
                    rem.split_at_mut(strip_offsets[range.end] - strip_offsets[range.start]);
                slices.push((range.start, range.end, a));
                rem = b;
            }
            slices
                .into_par_iter()
                .for_each(|(s_lo, s_hi, dst)| fill_chunk(s_lo, s_hi, dst));
        } else {
            fill_chunk(0, n_strips, &mut strip_entries);
        }

        (n_strips, strip_offsets, strip_entries, chunk_strips)
    }

    fn masses(&mut self, jumps: &[f64]) -> &mut [f64] {
        let (groups, sorted_ends) = (&self.start_groups, &self.sorted_ends);
        if self.group_chunks.len() > 1 {
            let mut rem = self.sorted_masses.as_mut_slice();
            let mut tasks = Vec::with_capacity(self.group_chunks.len());
            for g_range in &self.group_chunks {
                let ord_lo = groups[g_range.start].order_lo as usize;
                let ord_hi = groups[g_range.end - 1].order_hi as usize;
                let (dst, rest) = rem.split_at_mut(ord_hi - ord_lo);
                tasks.push((&groups[g_range.clone()], ord_lo, dst));
                rem = rest;
            }
            tasks
                .into_par_iter()
                .for_each(|(chunk_groups, ord_lo, dst)| {
                    sum_start_groups_interleaved(chunk_groups, sorted_ends, ord_lo, jumps, dst);
                });
        } else if !groups.is_empty() {
            sum_start_groups_interleaved(groups, sorted_ends, 0, jumps, &mut self.sorted_masses);
        }

        for (&i, &mass) in self.order.iter().zip(&self.sorted_masses) {
            self.row_masses[i as usize] = mass;
        }
        &mut self.row_masses
    }

    fn redistribute_from_factors(&self, jumps: &[f64], out: &mut [f64]) {
        let factors = &self.row_masses;
        if self.chunk_strips.len() > 1 {
            let mut rem = out;
            let mut tasks = Vec::with_capacity(self.chunk_strips.len());
            for range in &self.chunk_strips {
                let j_lo = range.start * STRIP_WIDTH;
                let j_hi = (range.end * STRIP_WIDTH).min(jumps.len());
                let (dst, rest) = rem.split_at_mut(j_hi - j_lo);
                tasks.push((range.start, range.end, j_lo, dst));
                rem = rest;
            }
            tasks.into_par_iter().for_each(|(s_lo, s_hi, j_lo, dst)| {
                eval_strip_range(
                    s_lo,
                    s_hi,
                    j_lo,
                    &self.strip_offsets,
                    &self.strip_entries,
                    factors,
                    jumps,
                    dst,
                );
            });
        } else {
            eval_strip_range(
                0,
                self.n_strips,
                0,
                &self.strip_offsets,
                &self.strip_entries,
                factors,
                jumps,
                out,
            );
        }
    }
}

/// 4-way interleaved lockstep exact sequential summation (0-ULP identical to `exact_sum`).
fn sum_start_groups_interleaved(
    groups: &[StartGroup],
    sorted_ends: &[u32],
    ord_base: usize,
    jumps: &[f64],
    out: &mut [f64],
) {
    #[derive(Clone, Copy, Default)]
    struct Lane {
        j: usize,
        target: usize,
        idx: usize,
        hi: usize,
        acc: f64,
        active: bool,
    }

    let load_next = |next_g: &mut usize, lane: &mut Lane, out: &mut [f64]| {
        lane.active = false;
        while *next_g < groups.len() {
            let g = groups[*next_g];
            *next_g += 1;
            let j = g.start as usize;
            let (mut idx, hi) = (g.order_lo as usize, g.order_hi as usize);
            while idx < hi && sorted_ends[idx] as usize == j {
                out[idx - ord_base] = -0.0;
                idx += 1;
            }
            if idx < hi {
                *lane = Lane {
                    j,
                    target: sorted_ends[idx] as usize,
                    idx,
                    hi,
                    acc: -0.0,
                    active: true,
                };
                return;
            }
        }
    };

    let mut next_g = 0usize;
    let mut lanes = [Lane::default(); 4];
    for lane in &mut lanes {
        load_next(&mut next_g, lane, out);
    }

    let jp = jumps.as_ptr();
    while lanes.iter().all(|l| l.active) {
        let steps = lanes.iter().map(|l| l.target - l.j).min().unwrap();
        let (j0, j1, j2, j3) = (lanes[0].j, lanes[1].j, lanes[2].j, lanes[3].j);
        let (mut a0, mut a1, mut a2, mut a3) =
            (lanes[0].acc, lanes[1].acc, lanes[2].acc, lanes[3].acc);
        // SAFETY: `steps = min_d(target_d - j_d)` and every `target_d` comes from a
        // validated support range with `end <= jumps.len()`, so `j_d + s < jumps.len()`.
        unsafe {
            for s in 0..steps {
                a0 += *jp.add(j0 + s);
                a1 += *jp.add(j1 + s);
                a2 += *jp.add(j2 + s);
                a3 += *jp.add(j3 + s);
            }
        }
        for (lane, (j, a)) in lanes
            .iter_mut()
            .zip([(j0, a0), (j1, a1), (j2, a2), (j3, a3)])
        {
            lane.j = j + steps;
            lane.acc = a;
            if lane.j == lane.target {
                while lane.idx < lane.hi && sorted_ends[lane.idx] as usize == lane.j {
                    out[lane.idx - ord_base] = lane.acc;
                    lane.idx += 1;
                }
                if lane.idx < lane.hi {
                    lane.target = sorted_ends[lane.idx] as usize;
                } else {
                    load_next(&mut next_g, lane, out);
                }
            }
        }
    }

    for lane in &mut lanes {
        while lane.active {
            let (mut acc, mut j) = (lane.acc, lane.j);
            for idx in lane.idx..lane.hi {
                let target = sorted_ends[idx] as usize;
                // SAFETY: `target` comes from a validated support range with `end <= jumps.len()`,
                // so `j < target <= jumps.len()`.
                unsafe {
                    while j < target {
                        acc += *jp.add(j);
                        j += 1;
                    }
                }
                out[idx - ord_base] = acc;
            }
            load_next(&mut next_g, lane, out);
        }
    }
}

fn eval_strip_range(
    s_lo: usize,
    s_hi: usize,
    j_lo: usize,
    strip_offsets: &[usize],
    strip_entries: &[u32],
    factors: &[f64],
    jumps: &[f64],
    out_slice: &mut [f64],
) {
    let total_jumps = jumps.len();
    for s in s_lo..s_hi {
        let j0 = s * STRIP_WIDTH;
        let width = (total_jumps - j0).min(STRIP_WIDTH);
        let entries = &strip_entries[strip_offsets[s]..strip_offsets[s + 1]];
        let dst = &mut out_slice[j0 - j_lo..j0 - j_lo + width];
        if width == STRIP_WIDTH {
            eval_full_strip_16(entries, factors, &jumps[j0..j0 + STRIP_WIDTH], dst);
        } else {
            eval_tail_strip(entries, factors, &jumps[j0..j0 + width], dst);
        }
    }
}

fn eval_tail_strip(entries: &[u32], factors: &[f64], jumps: &[f64], out: &mut [f64]) {
    let w = out.len();
    let mut acc = [0.0f64; STRIP_WIDTH];
    for &entry in entries {
        if (entry & PARTIAL_FLAG) == 0 {
            let f = factors[entry as usize];
            for k in 0..w {
                acc[k] += f * jumps[k];
            }
        } else {
            let f = factors[(entry & ROW_MASK) as usize];
            let ls = ((entry >> 27) & 0xf) as usize;
            let le = (((entry >> 23) & 0xf) as usize) + 1;
            for k in ls..le {
                acc[k] += f * jumps[k];
            }
        }
    }
    out.copy_from_slice(&acc[..w]);
}

#[inline]
fn eval_full_strip_16(entries: &[u32], factors: &[f64], jumps: &[f64], out: &mut [f64]) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline on aarch64; `eval_strip_range` guarantees
        // `jumps.len() == out.len() == STRIP_WIDTH == 16`, every entry encodes
        // `row < factors.len()`, and `i < len == entries.len()`.
        unsafe {
            let jmp = load16(jumps.as_ptr());
            let mut acc = [vdupq_n_f64(0.0); 8];

            const PAIR_MASKS: [[u64; 2]; 4] = [[0, 0], [!0, 0], [0, !0], [!0, !0]];
            /// Applies `acc += vf * jmp` on the lanes selected by the 2-bit `code` in `0..4`.
            ///
            /// # Safety
            /// NEON is baseline on aarch64 and `code` must be `< 4` (`PAIR_MASKS.len()`).
            #[inline(always)]
            unsafe fn masked_acc(
                acc: float64x2_t,
                vf: float64x2_t,
                jmp: float64x2_t,
                code: usize,
            ) -> float64x2_t {
                match code {
                    0 => acc,
                    // SAFETY: NEON intrinsics are baseline on aarch64; no memory is accessed.
                    3 => unsafe { vaddq_f64(acc, vmulq_f64(vf, jmp)) },
                    // SAFETY: Caller guarantees `code < PAIR_MASKS.len() == 4`; NEON is baseline.
                    _ => unsafe {
                        let mask = vld1q_u64(PAIR_MASKS.get_unchecked(code).as_ptr());
                        vbslq_f64(mask, vaddq_f64(acc, vmulq_f64(vf, jmp)), acc)
                    },
                }
            }

            let (fp, ep, len) = (factors.as_ptr(), entries.as_ptr(), entries.len());
            let mut i = 0usize;
            while i < len {
                while i + 4 <= len {
                    let (e0, e1, e2, e3) =
                        (*ep.add(i), *ep.add(i + 1), *ep.add(i + 2), *ep.add(i + 3));
                    if ((e0 | e1 | e2 | e3) & PARTIAL_FLAG) != 0 {
                        break;
                    }
                    acc16(&mut acc, *fp.add(e0 as usize), &jmp);
                    acc16(&mut acc, *fp.add(e1 as usize), &jmp);
                    acc16(&mut acc, *fp.add(e2 as usize), &jmp);
                    acc16(&mut acc, *fp.add(e3 as usize), &jmp);
                    i += 4;
                }
                if i >= len {
                    break;
                }
                let entry = *ep.add(i);
                if (entry & PARTIAL_FLAG) == 0 {
                    acc16(&mut acc, *fp.add(entry as usize), &jmp);
                } else {
                    let ls = (entry >> 27) & 0xf;
                    let le = ((entry >> 23) & 0xf) + 1;
                    let bits = ((1u32 << le) - (1u32 << ls)) as usize;
                    let vf = vdupq_n_f64(*fp.add((entry & ROW_MASK) as usize));
                    for k in 0..8 {
                        let code = (bits >> (k * 2)) & 3;
                        if code != 0 {
                            acc[k] = masked_acc(acc[k], vf, jmp[k], code);
                        }
                    }
                }
                i += 1;
            }
            store16(out.as_mut_ptr(), acc);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    eval_tail_strip(entries, factors, jumps, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_intervals_preserve_every_interval_sum_and_weight() {
        let n = 1031;
        let mut jumps: Vec<_> = (0..n)
            .map(|i| 1e-120 * ((i % 29 + 1) as f64).sqrt())
            .collect();
        jumps[0] = 0.75;
        jumps[n - 1] = 0.25;
        let supports: Vec<_> = (0..n).map(|i| i % 11..n - i % 13).collect();
        let weights: Vec<_> = (0..n).map(|i| ((i % 7) as f64).sqrt()).collect();
        let mut em = TurnbullWeights::new(&supports, &weights, n);
        if let ImputationMode::Dense(ref mut dense) = em.mode {
            *dense = DenseIntervals::with_tasks(&supports, n, 8);
            for (mass, range) in dense.masses(&jumps).iter().zip(&supports) {
                assert_eq!(
                    mass.to_bits(),
                    jumps[range.clone()].iter().sum::<f64>().to_bits()
                );
            }
        } else {
            panic!("expected Dense mode");
        }
        let likelihood = em.loglik(&jumps);
        let mut fitted = vec![0.0; n];
        em.redistribute(&jumps, &mut fitted).unwrap();

        em.mode = ImputationMode::Direct(
            supports
                .iter()
                .map(|r| (r.start as u32, r.len() as u32))
                .collect(),
        );
        assert_eq!(em.loglik(&jumps).to_bits(), likelihood.to_bits());
        let mut direct = vec![0.0; n];
        em.redistribute(&jumps, &mut direct).unwrap();
        for (a, b) in direct.iter().zip(&fitted) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let mut naive = vec![0.0; n];
        let mut naive_ll = -0.0;
        for (range, &w) in supports.iter().zip(&weights) {
            let mass: f64 = jumps[range.clone()].iter().sum();
            naive_ll += mass.ln();
            let factor = w / mass;
            for (dst, &j) in naive[range.clone()].iter_mut().zip(&jumps[range.clone()]) {
                *dst += factor * j;
            }
        }
        assert_eq!(naive_ll.to_bits(), likelihood.to_bits());
        for (a, b) in naive.iter().zip(&direct) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn uniform_and_unit_modes_match_naive_bitwise() {
        for n in [17usize, 64, 500] {
            let jumps: Vec<f64> = (0..n)
                .map(|i| 1e-3 + ((i * 17) % 31) as f64 * 1e-4)
                .collect();
            let supports = vec![0..n; 128];
            let weights: Vec<f64> = (0..128).map(|i| 0.5 + (i % 7) as f64 * 0.125).collect();
            for parallel in [false, true] {
                let mut em = TurnbullWeights::new(&supports, &weights, n);
                let ImputationMode::Uniform(ref mut u) = em.mode else {
                    panic!("expected Uniform mode");
                };
                u.parallel = parallel;
                let mut out = vec![0.0; n];
                em.redistribute(&jumps, &mut out).unwrap();
                let mut naive = vec![0.0; n];
                let mut naive_ll = -0.0;
                for (r, &w) in supports.iter().zip(&weights) {
                    let mass: f64 = jumps[r.clone()].iter().sum();
                    naive_ll += mass.ln();
                    let factor = w / mass;
                    for (dst, &j) in naive[r.clone()].iter_mut().zip(&jumps[r.clone()]) {
                        *dst += factor * j;
                    }
                }
                assert_eq!(em.loglik(&jumps).to_bits(), naive_ll.to_bits());
                assert!(
                    out.iter()
                        .zip(&naive)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
        let n = 64;
        let jumps: Vec<f64> = (0..n).map(|i| ((i + 1) as f64) / 2080.0).collect();
        let supports: Vec<Range<usize>> = (0..n).map(|i| i..i + 1).collect();
        let weights: Vec<f64> = (0..n).map(|i| 0.5 + (i % 7) as f64 * 0.25).collect();
        let mut em = TurnbullWeights::new(&supports, &weights, n);
        assert!(matches!(em.mode, ImputationMode::Unit));
        let (ll, mut out) = (em.loglik(&jumps), vec![0.0; n]);
        em.redistribute(&jumps, &mut out).unwrap();
        em.mode = ImputationMode::Direct(supports.iter().map(|r| (r.start as u32, 1)).collect());
        let mut direct = vec![0.0; n];
        em.redistribute(&jumps, &mut direct).unwrap();
        assert_eq!(em.loglik(&jumps).to_bits(), ll.to_bits());
        assert!(
            out.iter()
                .zip(&direct)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn dense_intervals_check_zero_mass_even_for_zero_weight() {
        let n = 128;
        let jumps = vec![-0.0; n];
        let mut supports = vec![0..n; n];
        supports[0] = 0..0;
        let weights = vec![0.0; n];
        let mut em = TurnbullWeights::new(&supports, &weights, n);
        if let ImputationMode::Dense(ref mut dense) = em.mode {
            assert!(
                dense
                    .masses(&jumps)
                    .iter()
                    .all(|mass| mass.to_bits() == (-0.0_f64).to_bits())
            );
        } else {
            panic!("expected Dense mode");
        }
        assert!(em.redistribute(&jumps, &mut vec![0.0; n]).is_err());
    }
}
