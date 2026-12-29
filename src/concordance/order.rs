//! The orderings the concordance sweep runs over: each predictor's rank among
//! its unique values, and the rows in sweep order (R's
//! `order(-y[, 1], y[, 2], risk)`).
//!
//! Both sort contiguous integer keys rather than row indices compared through
//! the data: an indirect comparison loads the stop time, status and predictor
//! of two random rows, which dominates the sort once the data outgrow the
//! cache.

#[cfg(test)]
use crate::concordance::rank_tree::btree;
use crate::core::time_order::total_order_key;
use crate::data_prep::{DEFAULT_TOLERANCE, aeq_counting};
use crate::error::SurvivalResult;
use rayon::prelude::*;
use std::borrow::Cow;
use std::ops::Range;

/// Maps a non-NaN value to an integer of the same order, with `-0.0` and
/// `0.0` equal as they are under `==`.
#[inline(always)]
pub(crate) fn ordered_bits(value: f64) -> u64 {
    total_order_key(if value == 0.0 { 0.0 } else { value })
}

const RADIX_THRESHOLD: usize = 256;
const SMALL_INT_LIMIT: usize = 4096;
const PARALLEL_SORT_THRESHOLD: usize = 16_384;
const RADIX11_SHIFTS: [u32; 6] = [0, 11, 22, 33, 44, 55];
const RADIX11_MASKS: [u64; 6] = [0x7ff, 0x7ff, 0x7ff, 0x7ff, 0x7ff, 0x1ff];

/// Reusable scratch buffers for repeated ranking and tie re-sorting across
/// predictor columns on a worker thread.
#[derive(Default)]
pub(crate) struct OrderScratch {
    keys_a: Vec<u64>,
    keys_b: Vec<u64>,
    rows_a: Vec<u32>,
    rows_b: Vec<u32>,
    tie_keyed: Vec<u64>,
    tie_scratch: Vec<u64>,
}

/// Fast counting-rank for slices whose values are all small non-negative
/// integers in `0..SMALL_INT_LIMIT` (including `-0.0 == 0.0`).
#[inline]
fn try_rank_small_int_slice_u32(slice: &[f64], rank_out: &mut Vec<u32>) -> Option<usize> {
    let n = slice.len();
    if n == 0 {
        rank_out.clear();
        return Some(0);
    }
    let v0 = slice[0];
    let i0 = v0 as i32;
    if (i0 as f64) != v0 || (i0 as u32) >= SMALL_INT_LIMIT as u32 {
        return None;
    }
    let mut present = [0u32; SMALL_INT_LIMIT];
    let mut max_v = 0u32;
    rank_out.clear();
    rank_out.reserve(n);
    let dst = rank_out.as_mut_ptr();
    for (idx, &v) in slice.iter().enumerate() {
        let iv = v as i32;
        let u = iv as u32;
        if (iv as f64) != v || u >= SMALL_INT_LIMIT as u32 {
            return None;
        }
        present[u as usize] = 1;
        max_v = max_v.max(u);
        // SAFETY: `rank_out` reserved capacity for `n` elements and `idx < n`.
        unsafe {
            *dst.add(idx) = u;
        }
    }
    // SAFETY: Every element in `0..n` was written in the loop above.
    unsafe {
        rank_out.set_len(n);
    }
    let mut levels = 0u32;
    for slot in &mut present[..=max_v as usize] {
        let p = *slot;
        *slot = levels;
        levels += p;
    }
    for r in rank_out.iter_mut() {
        // SAFETY: Every stored value `u` was validated `< SMALL_INT_LIMIT == present.len()`.
        *r = unsafe { *present.get_unchecked(*r as usize) };
    }
    Some(levels as usize)
}

#[inline]
fn active_radix11_passes(diff: u64) -> ([usize; 6], usize) {
    let mut passes = [0usize; 6];
    let mut count = 0usize;
    for p in 0..6 {
        if ((diff >> RADIX11_SHIFTS[p]) & RADIX11_MASKS[p]) != 0 {
            passes[count] = p;
            count += 1;
        }
    }
    (passes, count)
}

#[inline]
fn prefix_offsets(counts: &[u32], bins: usize) -> [usize; 2048] {
    let mut offsets = [0usize; 2048];
    let mut sum = 0usize;
    for b in 0..bins {
        offsets[b] = sum;
        sum += counts[b] as usize;
    }
    offsets
}

/// Stable 11-bit LSD radix sort of `keys_a` with implicit initial row indices
/// `0..n`, skipping any constant 11-bit digit pass.
/// Returns `false` if all keys were identical.
fn radix_sort_u64_implicit_rows(
    keys_a: &mut Vec<u64>,
    keys_b: &mut Vec<u64>,
    rows_a: &mut Vec<u32>,
    rows_b: &mut Vec<u32>,
    diff: u64,
) -> bool {
    let n = keys_a.len();
    if diff == 0 {
        return false;
    }
    if n < RADIX_THRESHOLD {
        rows_a.clear();
        rows_a.resize(n, 0);
        let mut pairs: Vec<(u64, u32)> = keys_a
            .iter()
            .copied()
            .enumerate()
            .map(|(i, k)| (k, i as u32))
            .collect();
        pairs.sort_unstable();
        for (i, (k, r)) in pairs.into_iter().enumerate() {
            keys_a[i] = k;
            rows_a[i] = r;
        }
        return true;
    }

    let (active_passes, active_count) = active_radix11_passes(diff);
    if active_count == 0 {
        return false;
    }

    let mut counts = vec![[0u32; 2048]; active_count];
    for &k in keys_a.iter() {
        for (a, hist) in counts.iter_mut().enumerate().take(active_count) {
            let p = active_passes[a];
            hist[((k >> RADIX11_SHIFTS[p]) & RADIX11_MASKS[p]) as usize] += 1;
        }
    }

    keys_b.resize(n, 0);
    rows_b.resize(n, 0);
    {
        let p = active_passes[0];
        let (shift, mask) = (RADIX11_SHIFTS[p], RADIX11_MASKS[p]);
        let mut offsets = prefix_offsets(&counts[0], (mask as usize) + 1);
        let (dst_k, dst_r) = (keys_b.as_mut_slice(), rows_b.as_mut_slice());
        for (row, &k) in keys_a.iter().enumerate() {
            let b = ((k >> shift) & mask) as usize;
            let pos = offsets[b];
            offsets[b] = pos + 1;
            // SAFETY: `offsets` are prefix sums of exact bucket histograms summing to `n`,
            // so `pos < n == dst_k.len() == dst_r.len()`.
            unsafe {
                *dst_k.get_unchecked_mut(pos) = k;
                *dst_r.get_unchecked_mut(pos) = row as u32;
            }
        }
    }
    if active_count == 1 {
        std::mem::swap(keys_a, keys_b);
        std::mem::swap(rows_a, rows_b);
        return true;
    }

    rows_a.resize(n, 0);
    let mut src_is_b = true;
    for (a, hist) in counts.iter().enumerate().take(active_count).skip(1) {
        let p = active_passes[a];
        let (shift, mask) = (RADIX11_SHIFTS[p], RADIX11_MASKS[p]);
        let mut offsets = prefix_offsets(hist, (mask as usize) + 1);
        let (src_k, src_r, dst_k, dst_r) = if src_is_b {
            (
                keys_b.as_slice(),
                rows_b.as_slice(),
                keys_a.as_mut_slice(),
                rows_a.as_mut_slice(),
            )
        } else {
            (
                keys_a.as_slice(),
                rows_a.as_slice(),
                keys_b.as_mut_slice(),
                rows_b.as_mut_slice(),
            )
        };
        for i in 0..n {
            // SAFETY: `i < n` and `offsets` are exact bucket prefix sums summing to `n`,
            // so all source and destination indices are strictly `< n`.
            unsafe {
                let k = *src_k.get_unchecked(i);
                let r = *src_r.get_unchecked(i);
                let b = ((k >> shift) & mask) as usize;
                let pos = offsets[b];
                offsets[b] = pos + 1;
                *dst_k.get_unchecked_mut(pos) = k;
                *dst_r.get_unchecked_mut(pos) = r;
            }
        }
        src_is_b = !src_is_b;
    }
    if src_is_b {
        std::mem::swap(keys_a, keys_b);
        std::mem::swap(rows_a, rows_b);
    }
    true
}

fn parallel_radix_offsets(
    keys: &[u64],
    shift: u32,
    mask: u64,
    n_chunks: usize,
    chunk_len: usize,
) -> Vec<Vec<usize>> {
    let n = keys.len();
    let bins = (mask as usize) + 1;
    let hists: Vec<Vec<u32>> = (0..n_chunks)
        .into_par_iter()
        .map(|t| {
            let lo = (t * chunk_len).min(n);
            let hi = (lo + chunk_len).min(n);
            let mut h = vec![0u32; bins];
            for &k in &keys[lo..hi] {
                h[((k >> shift) & mask) as usize] += 1;
            }
            h
        })
        .collect();
    let mut offsets = vec![vec![0usize; bins]; n_chunks];
    let mut sum = 0usize;
    for b in 0..bins {
        for t in 0..n_chunks {
            offsets[t][b] = sum;
            sum += hists[t][b] as usize;
        }
    }
    offsets
}

/// Parallel sort of `(key, row)` pairs using adaptive 11-bit parallel LSD
/// radix sort (when `<= 3` 11-bit digits vary) and Rayon's parallel pdqsort
/// for high-entropy float keys.
fn parallel_sort_key_rows_from_values(values: &[f64], descending: bool) -> Vec<(u64, u32)> {
    let n = values.len();
    if n == 0 {
        return Vec::new();
    }
    let map_key = |v: f64| {
        if descending {
            !ordered_bits(v)
        } else {
            ordered_bits(v)
        }
    };
    let first = map_key(values[0]);
    let mut keys_a: Vec<u64> = Vec::with_capacity(n);
    let diff = {
        let dst = &mut keys_a.spare_capacity_mut()[..n];
        dst.par_chunks_mut(4096)
            .zip(values.par_chunks(4096))
            .map(|(out_c, src_c)| {
                let mut d = 0u64;
                for (slot, &v) in out_c.iter_mut().zip(src_c) {
                    let k = map_key(v);
                    d |= k ^ first;
                    slot.write(k);
                }
                d
            })
            .reduce(|| 0u64, |a, b| a | b)
    };
    // SAFETY: Every slot in `keys_a.spare_capacity_mut()[..n]` was written above.
    unsafe {
        keys_a.set_len(n);
    }

    if diff == 0 {
        return (0..n as u32).map(|r| (first, r)).collect();
    }

    let (active_passes, active_count) = active_radix11_passes(diff);
    if active_count <= 3 {
        let n_chunks = rayon::current_num_threads().clamp(2, 8);
        let chunk_len = n.div_ceil(n_chunks);

        let scatter_final = |src_k: &[u64],
                             src_r: Option<&[u32]>,
                             shift: u32,
                             mask: u64,
                             offsets: Vec<Vec<usize>>|
         -> Vec<(u64, u32)> {
            let mut pairs: Vec<(u64, u32)> = Vec::with_capacity(n);
            let dst_addr = pairs.as_mut_ptr() as usize;
            offsets
                .into_par_iter()
                .enumerate()
                .for_each(|(t, mut off)| {
                    let lo = (t * chunk_len).min(n);
                    let hi = (lo + chunk_len).min(n);
                    let dst = dst_addr as *mut (u64, u32);
                    for i in lo..hi {
                        // SAFETY: `i < n`, and per-chunk bucket `off` partitions `0..n` into
                        // disjoint write ranges covering every output index exactly once.
                        unsafe {
                            let k = *src_k.get_unchecked(i);
                            let r = match src_r {
                                Some(rows) => *rows.get_unchecked(i),
                                None => i as u32,
                            };
                            let b = ((k >> shift) & mask) as usize;
                            let pos = off[b];
                            off[b] = pos + 1;
                            dst.add(pos).write((k, r));
                        }
                    }
                });
            // SAFETY: Disjoint per-chunk bucket ranges wrote every slot in `0..n` once.
            unsafe {
                pairs.set_len(n);
            }
            pairs
        };

        let p0 = active_passes[0];
        let (s0, m0) = (RADIX11_SHIFTS[p0], RADIX11_MASKS[p0]);
        let offsets0 = parallel_radix_offsets(&keys_a, s0, m0, n_chunks, chunk_len);
        if active_count == 1 {
            return scatter_final(&keys_a, None, s0, m0, offsets0);
        }

        let mut keys_b: Vec<u64> = Vec::with_capacity(n);
        let mut rows_b: Vec<u32> = Vec::with_capacity(n);
        let (kb_addr, rb_addr) = (keys_b.as_mut_ptr() as usize, rows_b.as_mut_ptr() as usize);
        offsets0
            .into_par_iter()
            .enumerate()
            .for_each(|(t, mut off)| {
                let lo = (t * chunk_len).min(n);
                let hi = (lo + chunk_len).min(n);
                let (dk, dr) = (kb_addr as *mut u64, rb_addr as *mut u32);
                for (i, &k) in keys_a[lo..hi].iter().enumerate() {
                    let b = ((k >> s0) & m0) as usize;
                    let pos = off[b];
                    off[b] = pos + 1;
                    // SAFETY: Per-chunk bucket offsets partition `0..n` into disjoint
                    // output ranges within `keys_b` and `rows_b` (capacity `n`).
                    unsafe {
                        dk.add(pos).write(k);
                        dr.add(pos).write((lo + i) as u32);
                    }
                }
            });
        // SAFETY: Every slot in `0..n` of `keys_b` and `rows_b` was written once above.
        unsafe {
            keys_b.set_len(n);
            rows_b.set_len(n);
        }

        let mut rows_a = if active_count == 3 {
            vec![0u32; n]
        } else {
            Vec::new()
        };
        let mut src_is_b = true;
        for (a, &pa) in active_passes.iter().enumerate().take(active_count).skip(1) {
            let (sa, ma) = (RADIX11_SHIFTS[pa], RADIX11_MASKS[pa]);
            let (src_k, src_r, dk_addr, dr_addr) = if src_is_b {
                (
                    keys_b.as_slice(),
                    rows_b.as_slice(),
                    keys_a.as_mut_ptr() as usize,
                    rows_a.as_mut_ptr() as usize,
                )
            } else {
                (
                    keys_a.as_slice(),
                    rows_a.as_slice(),
                    keys_b.as_mut_ptr() as usize,
                    rows_b.as_mut_ptr() as usize,
                )
            };
            let offsets = parallel_radix_offsets(src_k, sa, ma, n_chunks, chunk_len);
            if a + 1 == active_count {
                return scatter_final(src_k, Some(src_r), sa, ma, offsets);
            }
            offsets
                .into_par_iter()
                .enumerate()
                .for_each(|(t, mut off)| {
                    let lo = (t * chunk_len).min(n);
                    let hi = (lo + chunk_len).min(n);
                    let (dk, dr) = (dk_addr as *mut u64, dr_addr as *mut u32);
                    for i in lo..hi {
                        // SAFETY: `i < n`, and per-chunk bucket offsets partition `0..n`
                        // into disjoint destination ranges in the capacity-`n` buffers.
                        unsafe {
                            let k = *src_k.get_unchecked(i);
                            let r = *src_r.get_unchecked(i);
                            let b = ((k >> sa) & ma) as usize;
                            let pos = off[b];
                            off[b] = pos + 1;
                            dk.add(pos).write(k);
                            dr.add(pos).write(r);
                        }
                    }
                });
            src_is_b = !src_is_b;
        }
    }

    let mut pairs: Vec<(u64, u32)> = Vec::with_capacity(n);
    {
        let dst = &mut pairs.spare_capacity_mut()[..n];
        dst.par_chunks_mut(4096)
            .zip(keys_a.par_chunks(4096))
            .enumerate()
            .for_each(|(ci, (out_c, kc))| {
                let base = ci * 4096;
                for (i, (slot, &k)) in out_c.iter_mut().zip(kc).enumerate() {
                    slot.write((k, (base + i) as u32));
                }
            });
    }
    // SAFETY: Every slot in `pairs.spare_capacity_mut()[..n]` was initialized above.
    unsafe {
        pairs.set_len(n);
    }
    pairs.par_sort_unstable();
    pairs
}

/// 8-bit LSD radix sort of `u64` keys, skipping constant byte passes.
fn radix_sort_u64(data: &mut Vec<u64>, scratch: &mut Vec<u64>) {
    let n = data.len();
    if n < RADIX_THRESHOLD {
        data.sort_unstable();
        return;
    }
    let mut counts = [[0usize; 256]; 8];
    for &key in data.iter() {
        for (pass, hist) in counts.iter_mut().enumerate() {
            hist[((key >> (pass * 8)) & 0xff) as usize] += 1;
        }
    }
    let first = data[0];
    let mut active = [false; 8];
    let mut any = false;
    for pass in 0..8 {
        if counts[pass][((first >> (pass * 8)) & 0xff) as usize] != n {
            active[pass] = true;
            any = true;
        }
    }
    if !any {
        return;
    }
    scratch.resize(n, 0);
    let mut src_is_data = true;
    for pass in 0..8 {
        if !active[pass] {
            continue;
        }
        let shift = pass * 8;
        let mut offsets = [0usize; 256];
        let mut sum = 0usize;
        for (dst, &cnt) in offsets.iter_mut().zip(&counts[pass]) {
            *dst = sum;
            sum += cnt;
        }
        let (src, dst) = if src_is_data {
            (data.as_slice(), scratch.as_mut_slice())
        } else {
            (scratch.as_slice(), data.as_mut_slice())
        };
        for &key in src {
            let bucket = ((key >> shift) & 0xff) as usize;
            let pos = offsets[bucket];
            offsets[bucket] = pos + 1;
            // SAFETY: `offsets` are prefix sums of the exact histogram of `src`,
            // so `pos < n == dst.len()`.
            unsafe {
                *dst.get_unchecked_mut(pos) = key;
            }
        }
        src_is_data = !src_is_data;
    }
    if !src_is_data {
        std::mem::swap(data, scratch);
    }
}

#[inline]
fn assign_sorted_ranks_u32(keys: &[u64], rows: &[u32], rank_out: &mut [u32]) -> usize {
    let mut cur_rank = 0u32;
    let mut previous = keys[0];
    rank_out[rows[0] as usize] = 0;
    for i in 1..keys.len() {
        let k = keys[i];
        if k != previous {
            previous = k;
            cur_rank += 1;
        }
        rank_out[rows[i] as usize] = cur_rank;
    }
    cur_rank as usize + 1
}

/// Each row's predictor value as its position among the sorted unique values.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct PredictorRanks {
    #[cfg(test)]
    pub(crate) rank: Vec<usize>,
    #[cfg(test)]
    pub(crate) levels: usize,
}

impl PredictorRanks {
    #[cfg(test)]
    pub(crate) fn new(values: &[f64]) -> Self {
        let mut rank_u32 = Vec::new();
        let mut scratch = OrderScratch::default();
        let levels = Self::rank_slice_into_u32_with_scratch(values, &mut rank_u32, &mut scratch);
        Self {
            rank: rank_u32.into_iter().map(|r| r as usize).collect(),
            levels,
        }
    }

    #[cfg(test)]
    pub(crate) fn nodes(&self) -> Vec<usize> {
        let tree = btree(self.levels);
        self.rank.iter().map(|&rank| tree[rank]).collect()
    }

    /// Parallel ranking for large single-column predictors (`n >= 16_384`),
    /// returning compact `u32` ranks directly.
    pub(crate) fn rank_slice_u32_parallel(values: &[f64]) -> (Vec<u32>, usize) {
        let n = values.len();
        if n == 0 {
            return (Vec::new(), 0);
        }
        let mut rank_out = Vec::new();
        if let Some(levels) = try_rank_small_int_slice_u32(values, &mut rank_out) {
            return (rank_out, levels);
        }
        if n < PARALLEL_SORT_THRESHOLD || rayon::current_num_threads() <= 1 {
            let mut scratch = OrderScratch::default();
            let levels = Self::rank_into_u32_with_scratch(
                n,
                values.iter().copied(),
                &mut rank_out,
                &mut scratch,
            );
            return (rank_out, levels);
        }
        let sorted = parallel_sort_key_rows_from_values(values, false);
        let threads = rayon::current_num_threads().clamp(2, 16);
        let chunk = n.div_ceil(threads).max(2048);
        let n_chunks = n.div_ceil(chunk);
        let chunk_transitions: Vec<u32> = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let lo = c * chunk;
                let hi = (lo + chunk).min(n);
                let mut t = 0u32;
                let mut prev = sorted[lo.saturating_sub(1)].0;
                for &(k, _) in &sorted[lo..hi] {
                    if k != prev {
                        prev = k;
                        t += 1;
                    }
                }
                t
            })
            .collect();
        let mut chunk_base = Vec::with_capacity(n_chunks);
        let mut total_trans = 0u32;
        for &t in &chunk_transitions {
            chunk_base.push(total_trans);
            total_trans += t;
        }
        rank_out.resize(n, 0);
        let rank_addr = rank_out.as_mut_ptr() as usize;
        (0..n_chunks).into_par_iter().for_each(|c| {
            let lo = c * chunk;
            let hi = (lo + chunk).min(n);
            let ptr = rank_addr as *mut u32;
            let mut cur_rank = chunk_base[c];
            let mut prev = sorted[lo.saturating_sub(1)].0;
            // SAFETY: `sorted` is a permutation of `0..n`, so every `row` in `0..n`
            // appears in exactly one chunk and writes a unique index in `rank_out`.
            unsafe {
                for &(k, row) in &sorted[lo..hi] {
                    if k != prev {
                        prev = k;
                        cur_rank += 1;
                    }
                    *ptr.add(row as usize) = cur_rank;
                }
            }
        });
        (rank_out, total_trans as usize + 1)
    }

    pub(crate) fn rank_slice_into_u32_with_scratch(
        slice: &[f64],
        rank_out: &mut Vec<u32>,
        scratch: &mut OrderScratch,
    ) -> usize {
        if let Some(levels) = try_rank_small_int_slice_u32(slice, rank_out) {
            return levels;
        }
        Self::rank_into_u32_with_scratch(slice.len(), slice.iter().copied(), rank_out, scratch)
    }

    pub(crate) fn rank_into_u32_with_scratch(
        n: usize,
        values: impl Iterator<Item = f64>,
        rank_out: &mut Vec<u32>,
        scratch: &mut OrderScratch,
    ) -> usize {
        debug_assert!(n <= u32::MAX as usize);
        rank_out.clear();
        if n == 0 {
            return 0;
        }
        scratch.keys_a.clear();
        scratch.keys_a.reserve(n);
        let mut iter = values;
        let Some(first_val) = iter.next() else {
            return 0;
        };
        let first = ordered_bits(first_val);
        scratch.keys_a.push(first);
        let mut diff = 0u64;
        for v in iter {
            let k = ordered_bits(v);
            diff |= k ^ first;
            scratch.keys_a.push(k);
        }
        rank_out.resize(n, 0);
        if !radix_sort_u64_implicit_rows(
            &mut scratch.keys_a,
            &mut scratch.keys_b,
            &mut scratch.rows_a,
            &mut scratch.rows_b,
            diff,
        ) {
            return 1;
        }
        assign_sorted_ranks_u32(&scratch.keys_a, &scratch.rows_a, rank_out)
    }

    pub(crate) fn rank_from_keys_u32(
        keys: &mut Vec<u64>,
        diff: u64,
        scratch: &mut OrderScratch,
    ) -> (Vec<u32>, usize) {
        let n = keys.len();
        if n == 0 {
            return (Vec::new(), 0);
        }
        let mut rank_out = vec![0u32; n];
        if !radix_sort_u64_implicit_rows(
            keys,
            &mut scratch.keys_b,
            &mut scratch.rows_a,
            &mut scratch.rows_b,
            diff,
        ) {
            return (rank_out, 1);
        }
        let levels = assign_sorted_ranks_u32(keys, &scratch.rows_a, &mut rank_out);
        (rank_out, levels)
    }
}

fn sort_desc_times_pairs(times: &[f64]) -> Vec<(u64, u32)> {
    let n = times.len();
    if n == 0 {
        return Vec::new();
    }
    if n >= PARALLEL_SORT_THRESHOLD && rayon::current_num_threads() > 1 {
        return parallel_sort_key_rows_from_values(times, true);
    }
    let mut keys_a = Vec::with_capacity(n);
    let first = !ordered_bits(times[0]);
    keys_a.push(first);
    let mut diff = 0u64;
    for &t in &times[1..] {
        let k = !ordered_bits(t);
        diff |= k ^ first;
        keys_a.push(k);
    }
    let (mut keys_b, mut rows_a, mut rows_b) = (Vec::new(), Vec::new(), Vec::new());
    if !radix_sort_u64_implicit_rows(&mut keys_a, &mut keys_b, &mut rows_a, &mut rows_b, diff) {
        return keys_a
            .into_iter()
            .enumerate()
            .map(|(i, k)| (k, i as u32))
            .collect();
    }
    keys_a.into_iter().zip(rows_a).collect()
}

fn unique_ascending_from_desc_pairs(times: &[f64], pairs: &[(u64, u32)]) -> Vec<f64> {
    let n = pairs.len();
    if n == 0 {
        return Vec::new();
    }
    let mut unique = Vec::new();
    let mut prev_k = pairs[n - 1].0;
    unique.push(times[pairs[n - 1].1 as usize]);
    for &(k, r) in pairs[..n - 1].iter().rev() {
        if k != prev_k {
            prev_k = k;
            unique.push(times[r as usize]);
        }
    }
    unique
}

fn has_near_ties(unique_y: &[f64]) -> bool {
    if unique_y.len() < 2 {
        return false;
    }
    let total_abs: f64 = unique_y.iter().map(|v| v.abs()).sum();
    let mean_abs = if total_abs.is_finite() {
        total_abs / unique_y.len() as f64
    } else {
        let largest = unique_y[0].abs().max(unique_y[unique_y.len() - 1].abs());
        let scaled_sum: f64 = unique_y.iter().map(|v| v.abs() / largest).sum();
        (scaled_sum / unique_y.len() as f64) * largest
    };
    unique_y.windows(2).any(|pair| {
        let dy = pair[1] - pair[0];
        dy <= DEFAULT_TOLERANCE || dy / mean_abs <= DEFAULT_TOLERANCE
    })
}

pub(crate) struct PresortedTimes<'a> {
    pub(crate) start: Option<Cow<'a, [f64]>>,
    pub(crate) stop: Cow<'a, [f64]>,
    pub(crate) desc_stop: Option<Vec<(u64, u32)>>,
    pub(crate) desc_start_rows: Option<Vec<usize>>,
}

/// Performs `aeq_counting` on already-validated finite `(start, stop)` while
/// reusing the descending sort of `stop` (and `start`) when no near-ties exist.
pub(crate) fn aeq_and_presort_times<'a>(
    start: Option<&'a [f64]>,
    stop: &'a [f64],
    timefix: bool,
    keep_presorted: bool,
) -> SurvivalResult<PresortedTimes<'a>> {
    let n = stop.len();
    if !timefix {
        return Ok(PresortedTimes {
            start: start.map(Cow::Borrowed),
            stop: Cow::Borrowed(stop),
            desc_stop: None,
            desc_start_rows: None,
        });
    }
    let fallback = || -> SurvivalResult<PresortedTimes<'a>> {
        let (adj_start, adj_stop) = aeq_counting(start, stop)?;
        Ok(PresortedTimes {
            start: adj_start.map(Cow::Owned),
            stop: Cow::Owned(adj_stop),
            desc_stop: None,
            desc_start_rows: None,
        })
    };
    if n < 2048 || n > u32::MAX as usize {
        return fallback();
    }

    match start {
        None => {
            let stop_pairs = sort_desc_times_pairs(stop);
            if has_near_ties(&unique_ascending_from_desc_pairs(stop, &stop_pairs)) {
                fallback()
            } else {
                Ok(PresortedTimes {
                    start: None,
                    stop: Cow::Borrowed(stop),
                    desc_stop: keep_presorted.then_some(stop_pairs),
                    desc_start_rows: None,
                })
            }
        }
        Some(start_slice) => {
            let (stop_pairs, start_pairs) = rayon::join(
                || sort_desc_times_pairs(stop),
                || sort_desc_times_pairs(start_slice),
            );
            let u_stop = unique_ascending_from_desc_pairs(stop, &stop_pairs);
            let u_start = unique_ascending_from_desc_pairs(start_slice, &start_pairs);
            let mut unique_y = Vec::with_capacity(u_stop.len() + u_start.len());
            let (mut a, mut b) = (0usize, 0usize);
            while a < u_stop.len() && b < u_start.len() {
                let (va, vb) = (u_stop[a], u_start[b]);
                if va < vb {
                    unique_y.push(va);
                    a += 1;
                } else if vb < va {
                    unique_y.push(vb);
                    b += 1;
                } else {
                    unique_y.push(va);
                    a += 1;
                    b += 1;
                }
            }
            unique_y.extend_from_slice(&u_stop[a..]);
            unique_y.extend_from_slice(&u_start[b..]);
            if has_near_ties(&unique_y) {
                fallback()
            } else {
                Ok(PresortedTimes {
                    start: Some(Cow::Borrowed(start_slice)),
                    stop: Cow::Borrowed(stop),
                    desc_stop: keep_presorted.then_some(stop_pairs),
                    desc_start_rows: keep_presorted
                        .then(|| start_pairs.into_iter().map(|(_, r)| r as usize).collect()),
                })
            }
        }
    }
}

pub(crate) fn descending_time_order(times: &[f64]) -> Vec<usize> {
    let n = times.len();
    if n == 0 {
        return Vec::new();
    }
    if n <= u32::MAX as usize {
        sort_desc_times_pairs(times)
            .into_iter()
            .map(|(_, r)| r as usize)
            .collect()
    } else {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| times[b].partial_cmp(&times[a]).unwrap());
        order
    }
}

const PACKED_ROWS: usize = 1 << 31;

/// Sweep order (descending stop time, censors before deaths, ascending predictor
/// rank, ties in row order) plus runs sharing `(stop, status)`.
pub(crate) fn sweep_order_with_presorted_u32(
    stop: &[f64],
    status: &[i32],
    rank: &[u32],
    presorted: Option<Vec<(u64, u32)>>,
) -> (Vec<usize>, Vec<Range<usize>>) {
    let n = stop.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n >= PACKED_ROWS {
        let rank_usize: Vec<usize> = rank.iter().map(|&r| r as usize).collect();
        return compared_sweep_order(stop, status, &rank_usize);
    }
    if presorted.is_none() && n < RADIX_THRESHOLD {
        let mut keys: Vec<u128> = (0..n)
            .map(|row| {
                u128::from(!ordered_bits(stop[row])) << 64
                    | u128::from(status[row] == 1) << 63
                    | (rank[row] as u128) << 32
                    | row as u128
            })
            .collect();
        keys.sort_unstable();
        let ties = runs(keys.len(), |a, b| keys[a] >> 63 == keys[b] >> 63);
        return (keys.iter().map(|&key| key as u32 as usize).collect(), ties);
    }

    let pairs = presorted.unwrap_or_else(|| sort_desc_times_pairs(stop));
    let mut order: Vec<usize> = if n >= PARALLEL_SORT_THRESHOLD && rayon::current_num_threads() > 1
    {
        let mut out = Vec::with_capacity(n);
        {
            let dst = &mut out.spare_capacity_mut()[..n];
            dst.par_chunks_mut(4096)
                .zip(pairs.par_chunks(4096))
                .for_each(|(oc, pc)| {
                    for (slot, &(_, r)) in oc.iter_mut().zip(pc) {
                        slot.write(r as usize);
                    }
                });
        }
        // SAFETY: Every slot in `out.spare_capacity_mut()[..n]` was initialized above.
        unsafe {
            out.set_len(n);
        }
        out
    } else {
        pairs.iter().map(|&(_, r)| r as usize).collect()
    };

    let stop_runs = runs(n, |a, b| pairs[a].0 == pairs[b].0);
    if stop_runs.is_empty() {
        return (order, Vec::new());
    }

    if n >= PARALLEL_SORT_THRESHOLD && stop_runs.len() >= 16 && rayon::current_num_threads() > 1 {
        let mut tasks = Vec::with_capacity(stop_runs.len());
        let mut rem = order.as_mut_slice();
        let mut cursor = 0usize;
        for run in &stop_runs {
            let (_, after_gap) = rem.split_at_mut(run.start - cursor);
            let (slice, rest) = after_gap.split_at_mut(run.end - run.start);
            tasks.push((run.start, slice));
            rem = rest;
            cursor = run.end;
        }
        let resolved: Vec<_> = tasks
            .into_par_iter()
            .map_init(
                || (Vec::new(), Vec::new()),
                |(tk, ts), (start, slice)| {
                    resolve_stop_tie_run_u32(slice, start, status, rank, tk, ts)
                },
            )
            .collect();
        let mut ties = Vec::with_capacity(resolved.len() * 2);
        for (t0, t1) in resolved {
            ties.extend(t0);
            ties.extend(t1);
        }
        return (order, ties);
    }

    let mut ties = Vec::with_capacity(stop_runs.len());
    let (mut tie_keyed, mut tie_scratch) = (Vec::new(), Vec::new());
    for run in stop_runs {
        let (t0, t1) = resolve_stop_tie_run_u32(
            &mut order[run.clone()],
            run.start,
            status,
            rank,
            &mut tie_keyed,
            &mut tie_scratch,
        );
        ties.extend(t0);
        ties.extend(t1);
    }
    (order, ties)
}

#[inline]
fn resolve_stop_tie_run_u32(
    slice: &mut [usize],
    pos: usize,
    status: &[i32],
    rank: &[u32],
    tie_keyed: &mut Vec<u64>,
    tie_scratch: &mut Vec<u64>,
) -> (Option<Range<usize>>, Option<Range<usize>>) {
    let len = slice.len();
    let end = pos + len;
    let pack = |r: usize| (u64::from(status[r] == 1) << 63) | ((rank[r] as u64) << 32) | (r as u64);
    if len == 2 {
        let (r0, r1) = (slice[0], slice[1]);
        let (k0, k1) = (pack(r0), pack(r1));
        if k0 > k1 {
            slice.swap(0, 1);
        }
        return (((k0 >> 63) == (k1 >> 63)).then_some(pos..end), None);
    }
    let write_back = |keys: &[u64], slice: &mut [usize]| {
        let mut split = 0;
        for (k, &kv) in keys.iter().enumerate() {
            slice[k] = kv as u32 as usize;
            if (kv >> 63) == 0 {
                split = k + 1;
            }
        }
        (
            (split > 1).then_some(pos..pos + split),
            (len - split > 1).then_some(pos + split..end),
        )
    };
    if len <= 16 {
        let mut buf = [0u64; 16];
        for (dst, &r) in buf[..len].iter_mut().zip(slice.iter()) {
            *dst = pack(r);
        }
        for i in 1..len {
            let kv = buf[i];
            let mut j = i;
            while j > 0 && buf[j - 1] > kv {
                buf[j] = buf[j - 1];
                j -= 1;
            }
            buf[j] = kv;
        }
        write_back(&buf[..len], slice)
    } else {
        tie_keyed.clear();
        tie_keyed.extend(slice.iter().map(|&r| pack(r)));
        if len >= RADIX_THRESHOLD {
            radix_sort_u64(tie_keyed, tie_scratch);
        } else {
            tie_keyed.sort_unstable();
        }
        write_back(tie_keyed, slice)
    }
}

fn compared_sweep_order(
    stop: &[f64],
    status: &[i32],
    rank: &[usize],
) -> (Vec<usize>, Vec<Range<usize>>) {
    let mut order: Vec<usize> = (0..stop.len()).collect();
    order.sort_by(|&a, &b| {
        stop[b]
            .partial_cmp(&stop[a])
            .expect("stop times are never NaN")
            .then_with(|| status[a].cmp(&status[b]))
            .then_with(|| rank[a].cmp(&rank[b]))
    });
    let ties = runs(order.len(), |a, b| {
        stop[order[a]] == stop[order[b]] && status[order[a]] == status[order[b]]
    });
    (order, ties)
}

fn runs(n: usize, same: impl Fn(usize, usize) -> bool) -> Vec<Range<usize>> {
    let mut runs = Vec::new();
    let mut first = 0;
    while first < n {
        let mut end = first + 1;
        while end < n && same(first, end) {
            end += 1;
        }
        if end - first > 1 {
            runs.push(first..end);
        }
        first = end;
    }
    runs
}

/// Re-sorts `ties` into `out` reusing buffers in `out` and `scratch`,
/// reading compact `u32` predictor ranks.
pub(crate) fn resort_ties_u32_into(
    base_order: &[usize],
    ties: &[Range<usize>],
    rank: &[u32],
    out: &mut Vec<usize>,
    scratch: &mut OrderScratch,
) {
    out.clear();
    out.extend_from_slice(base_order);
    let out_slice = out.as_mut_slice();
    for run in ties {
        let slice = &mut out_slice[run.clone()];
        let len = slice.len();
        if len == 2 {
            let (a, b) = (slice[0], slice[1]);
            let (ra, rb) = (rank[a], rank[b]);
            if ra > rb || (ra == rb && a > b) {
                slice.swap(0, 1);
            }
        } else if len == 3 {
            let pack = |r: usize| ((rank[r] as u64) << 32) | (r as u64);
            let (mut k0, mut k1, mut k2) = (pack(slice[0]), pack(slice[1]), pack(slice[2]));
            if k0 > k1 {
                std::mem::swap(&mut k0, &mut k1);
            }
            if k1 > k2 {
                std::mem::swap(&mut k1, &mut k2);
                if k0 > k1 {
                    std::mem::swap(&mut k0, &mut k1);
                }
            }
            slice[0] = k0 as u32 as usize;
            slice[1] = k1 as u32 as usize;
            slice[2] = k2 as u32 as usize;
        } else if len <= 16 {
            let mut buf = [0u64; 16];
            for (dst, &row) in buf[..len].iter_mut().zip(slice.iter()) {
                *dst = ((rank[row] as u64) << 32) | (row as u64);
            }
            for i in 1..len {
                let key = buf[i];
                let mut j = i;
                while j > 0 && buf[j - 1] > key {
                    buf[j] = buf[j - 1];
                    j -= 1;
                }
                buf[j] = key;
            }
            for (slot, &key) in slice.iter_mut().zip(&buf[..len]) {
                *slot = key as u32 as usize;
            }
        } else {
            scratch.tie_keyed.clear();
            scratch.tie_keyed.extend(
                slice
                    .iter()
                    .map(|&row| ((rank[row] as u64) << 32) | (row as u64)),
            );
            if len >= RADIX_THRESHOLD {
                radix_sort_u64(&mut scratch.tie_keyed, &mut scratch.tie_scratch);
            } else {
                scratch.tie_keyed.sort_unstable();
            }
            for (slot, &key) in slice.iter_mut().zip(&scratch.tie_keyed) {
                *slot = key as u32 as usize;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::internal::rng::Rng;

    const SPECIAL: [f64; 14] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        1.0 + f64::EPSILON,
        1.0 - f64::EPSILON / 2.0,
        5e-324,
        -5e-324,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.37,
    ];

    #[test]
    fn ordered_bits_follow_numeric_order() {
        for a in SPECIAL {
            for b in SPECIAL {
                assert_eq!(
                    ordered_bits(a).cmp(&ordered_bits(b)),
                    a.partial_cmp(&b).unwrap(),
                    "{a:e} vs {b:e}"
                );
            }
        }
    }

    fn searched_ranks(values: &[f64]) -> PredictorRanks {
        let mut levels = values.to_vec();
        levels.sort_by(f64::total_cmp);
        levels.dedup();
        PredictorRanks {
            rank: values
                .iter()
                .map(|value| levels.partition_point(|level| level < value))
                .collect(),
            levels: levels.len(),
        }
    }

    fn compared_order(stop: &[f64], status: &[i32], risk: &[f64]) -> Vec<usize> {
        let mut order: Vec<usize> = (0..stop.len()).collect();
        order.sort_by(|&a, &b| {
            stop[b]
                .partial_cmp(&stop[a])
                .unwrap()
                .then_with(|| status[a].cmp(&status[b]))
                .then_with(|| risk[a].partial_cmp(&risk[b]).unwrap())
        });
        order
    }

    fn compared_ties(stop: &[f64], status: &[i32], order: &[usize]) -> Vec<Range<usize>> {
        runs(order.len(), |a, b| {
            stop[order[a]] == stop[order[b]] && status[order[a]] == status[order[b]]
        })
    }

    fn compared_resort(order: &[usize], ties: &[Range<usize>], risk: &[f64]) -> Vec<usize> {
        let mut order = order.to_vec();
        for group in ties {
            order[group.clone()].sort_unstable_by(|&a, &b| {
                risk[a]
                    .partial_cmp(&risk[b])
                    .unwrap()
                    .then_with(|| a.cmp(&b))
            });
        }
        order
    }

    fn draw(rng: &mut Rng, kind: usize) -> f64 {
        match kind {
            0 => [0.0, -0.0, 1.0, -1.0, 2.0, 0.5][rng.usize(0..6)],
            1 => SPECIAL[rng.usize(0..SPECIAL.len())],
            2 => (rng.f64() * 10.0 - 5.0).round() / 2.0,
            _ => rng.f64() * 4.0 - 2.0,
        }
    }

    #[test]
    fn keyed_orders_match_compared_sorts() {
        let mut rng = Rng::with_seed(0x0dd_ba11);
        let mut scratch = OrderScratch::default();
        let mut resorted = Vec::new();
        for trial in 0..4000 {
            let n = rng.usize(0..40) + if trial % 50 == 0 { 2000 } else { 0 };
            let (stop_kind, risk_kind, other_kind) =
                (rng.usize(0..4), rng.usize(0..4), rng.usize(0..4));
            let stop: Vec<f64> = (0..n).map(|_| draw(&mut rng, stop_kind)).collect();
            let status: Vec<i32> = (0..n).map(|_| i32::from(rng.bool())).collect();
            let finite = |rng: &mut Rng, kind| {
                let value = draw(rng, kind);
                if value.is_finite() { value } else { -0.0 }
            };
            let risk: Vec<f64> = (0..n).map(|_| finite(&mut rng, risk_kind)).collect();
            let other: Vec<f64> = (0..n).map(|_| finite(&mut rng, other_kind)).collect();

            let ranks = PredictorRanks::new(&risk);
            assert_eq!(ranks, searched_ranks(&risk), "trial {trial}");
            let other_ranks = PredictorRanks::new(&other);
            assert_eq!(other_ranks, searched_ranks(&other), "trial {trial}");

            let rank_u32: Vec<u32> = ranks.rank.iter().map(|&r| r as u32).collect();
            let other_u32: Vec<u32> = other_ranks.rank.iter().map(|&r| r as u32).collect();
            let order = compared_order(&stop, &status, &risk);
            let ties = compared_ties(&stop, &status, &order);
            let expected = (order.clone(), ties.clone());
            assert_eq!(
                sweep_order_with_presorted_u32(&stop, &status, &rank_u32, None),
                expected
            );
            assert_eq!(compared_sweep_order(&stop, &status, &ranks.rank), expected);
            resort_ties_u32_into(&order, &ties, &other_u32, &mut resorted, &mut scratch);
            assert_eq!(
                resorted,
                compared_resort(&order, &ties, &other),
                "trial {trial}"
            );
        }
    }

    #[test]
    fn parallel_rank_and_presorted_sweep_match_reference() {
        let mut rng = Rng::with_seed(0x1234_5678);
        let n = 20_000usize;
        let stop: Vec<f64> = (0..n)
            .map(|_| (rng.usize(0..150) as f64) * 0.1 + 0.1)
            .collect();
        let status: Vec<i32> = (0..n).map(|_| i32::from(rng.usize(0..3) != 0)).collect();
        let x: Vec<f64> = (0..n).map(|_| rng.f64() * 10.0 - 5.0).collect();

        let (par_ranks, par_levels) = PredictorRanks::rank_slice_u32_parallel(&x);
        let expected_ranks = searched_ranks(&x);
        assert_eq!(par_levels, expected_ranks.levels);
        assert_eq!(
            par_ranks.iter().map(|&r| r as usize).collect::<Vec<_>>(),
            expected_ranks.rank
        );

        let presorted = aeq_and_presort_times(None, &stop, true, true).unwrap();
        assert!(presorted.desc_stop.is_some());
        let actual = sweep_order_with_presorted_u32(
            &presorted.stop,
            &status,
            &par_ranks,
            presorted.desc_stop,
        );
        let expected_order = compared_order(&stop, &status, &x);
        let expected_ties = compared_ties(&stop, &status, &expected_order);
        assert_eq!(actual, (expected_order, expected_ties));
    }

    #[test]
    fn nodes_place_each_level_in_the_balanced_tree() {
        let ranks = PredictorRanks::new(&[0.5, -0.0, 2.0, 0.0, 0.5]);
        assert_eq!(ranks.rank, [1, 0, 2, 0, 1]);
        assert_eq!(ranks.levels, 3);
        assert_eq!(ranks.nodes(), [0, 1, 2, 1, 0]);
        assert_eq!(PredictorRanks::new(&[]), PredictorRanks::default());
    }
}
