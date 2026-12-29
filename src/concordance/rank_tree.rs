//! Weighted rank trees for the concordance sweep (the `walkup` and `addin`
//! of R's concordance C code).
//!
//! Production sweeps use [`BTree8`] and [`PairedBTree8`]: 8-ary cache-line-aligned
//! raw-weight B-trees indexed directly by predictor rank `0..ntree`. Queries sum
//! strictly-below and strictly-above slots purely additively (zero subtraction, so
//! large or `+inf` weights at one rank never cancel or produce `NaN` at another).
//! Legacy binary [`RankTree`] and [`PairedRankTree`] are kept under `#[cfg(test)]`
//! as reference implementations for parity tests.

#[cfg(test)]
pub(crate) fn btree(n: usize) -> Vec<usize> {
    fn tfun(n: usize, id: usize, power: usize, out: &mut Vec<usize>) {
        match n {
            0 => {}
            1 => out.push(id),
            2 => out.extend([2 * id + 1, id]),
            3 => out.extend([2 * id + 1, id, 2 * id + 2]),
            _ => {
                let nleft = if n == power * 2 {
                    power
                } else {
                    (power - 1).min(n - power / 2)
                };
                tfun(nleft, 2 * id + 1, power / 2, out);
                out.push(id);
                tfun(n - (nleft + 1), 2 * id + 2, power / 2, out);
            }
        }
    }
    let power = if n > 1 {
        1usize << ((n - 1).ilog2())
    } else {
        0
    };
    let mut out = Vec::with_capacity(n);
    tfun(n, 0, power, &mut out);
    out
}

#[cfg(test)]
fn walk_start(own: f64, children: impl Fn(usize) -> f64, index: usize, ntree: usize) -> [f64; 3] {
    let mut sums = [0.0, 0.0, own];
    let right = 2 * index + 2;
    if right < ntree {
        sums[0] += children(right);
    }
    if right <= ntree {
        sums[1] += children(right - 1);
    }
    sums
}

#[cfg(test)]
fn add_step(sums: &mut [f64; 3], index: usize, weight: f64) {
    if index % 2 == 1 {
        sums[0] += weight;
    } else {
        sums[1] += weight;
    }
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct RankTree {
    nwt: Vec<f64>,
    twt: Vec<f64>,
}

#[cfg(test)]
impl RankTree {
    pub(crate) fn new(ntree: usize) -> Self {
        Self {
            nwt: vec![0.0; ntree],
            twt: vec![0.0; ntree],
        }
    }

    pub(crate) fn walkup(&self, mut index: usize) -> [f64; 3] {
        let mut sums = walk_start(self.nwt[index], |c| self.twt[c], index, self.nwt.len());
        while index > 0 {
            let parent = (index - 1) / 2;
            add_step(&mut sums, index, self.twt[parent] - self.twt[index]);
            index = parent;
        }
        sums
    }

    pub(crate) fn addin(&mut self, mut index: usize, wt: f64) {
        self.nwt[index] += wt;
        while index > 0 {
            self.twt[index] += wt;
            index = (index - 1) / 2;
        }
        self.twt[0] += wt;
    }

    pub(crate) fn total(&self) -> f64 {
        self.twt[0]
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Default)]
#[repr(C, align(32))]
struct PairedNode {
    risk_total: f64,
    death_total: f64,
    risk: f64,
    death: f64,
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct PairedRankTree {
    nodes: Vec<PairedNode>,
}

#[cfg(test)]
impl PairedRankTree {
    pub(crate) fn new(ntree: usize) -> Self {
        Self {
            nodes: vec![PairedNode::default(); ntree],
        }
    }

    fn start(&self, index: usize, own: f64, total: impl Fn(&PairedNode) -> f64) -> [f64; 3] {
        walk_start(own, |c| total(&self.nodes[c]), index, self.nodes.len())
    }

    pub(crate) fn walkup_risk(&self, mut index: usize) -> [f64; 3] {
        let mut sums = self.start(index, self.nodes[index].risk, |node| node.risk_total);
        while index > 0 {
            let parent = (index - 1) / 2;
            add_step(
                &mut sums,
                index,
                self.nodes[parent].risk_total - self.nodes[index].risk_total,
            );
            index = parent;
        }
        sums
    }

    pub(crate) fn walkup_death(&self, mut index: usize) -> [f64; 3] {
        let mut sums = self.start(index, self.nodes[index].death, |node| node.death_total);
        while index > 0 {
            let parent = (index - 1) / 2;
            add_step(
                &mut sums,
                index,
                self.nodes[parent].death_total - self.nodes[index].death_total,
            );
            index = parent;
        }
        sums
    }

    pub(crate) fn walkup_risk_add_death(&mut self, mut index: usize, wt: f64) -> [f64; 3] {
        let mut sums = self.start(index, self.nodes[index].risk, |node| node.risk_total);
        self.nodes[index].death += wt;
        while index > 0 {
            let parent = (index - 1) / 2;
            add_step(
                &mut sums,
                index,
                self.nodes[parent].risk_total - self.nodes[index].risk_total,
            );
            self.nodes[index].death_total += wt;
            index = parent;
        }
        self.nodes[0].death_total += wt;
        sums
    }

    pub(crate) fn walkup_both_add_risk(
        &mut self,
        mut index: usize,
        wt: f64,
    ) -> ([f64; 3], [f64; 3]) {
        let mut death = self.start(index, self.nodes[index].death, |node| node.death_total);
        let mut risk = self.start(index, self.nodes[index].risk, |node| node.risk_total);
        self.nodes[index].risk += wt;
        while index > 0 {
            let parent = (index - 1) / 2;
            add_step(
                &mut death,
                index,
                self.nodes[parent].death_total - self.nodes[index].death_total,
            );
            add_step(
                &mut risk,
                index,
                self.nodes[parent].risk_total - self.nodes[index].risk_total,
            );
            self.nodes[index].risk_total += wt;
            index = parent;
        }
        self.nodes[0].risk_total += wt;
        (death, risk)
    }

    pub(crate) fn walkup_death_add_risk_walkup_risk(
        &mut self,
        mut index: usize,
        wt: f64,
    ) -> ([f64; 3], [f64; 3]) {
        let mut death = self.start(index, self.nodes[index].death, |node| node.death_total);
        self.nodes[index].risk += wt;
        let mut risk = self.start(index, self.nodes[index].risk, |node| node.risk_total);
        while index > 0 {
            let parent = (index - 1) / 2;
            add_step(
                &mut death,
                index,
                self.nodes[parent].death_total - self.nodes[index].death_total,
            );
            self.nodes[index].risk_total += wt;
            add_step(
                &mut risk,
                index,
                (self.nodes[parent].risk_total + wt) - self.nodes[index].risk_total,
            );
            index = parent;
        }
        self.nodes[0].risk_total += wt;
        (death, risk)
    }

    pub(crate) fn death_walkups(&self) -> Vec<[f64; 3]> {
        (0..self.nodes.len())
            .map(|index| self.walkup_death(index))
            .collect()
    }

    pub(crate) fn total_risk(&self) -> f64 {
        self.nodes[0].risk_total
    }
}

/// Bitwise `vandq_u64` masks zeroing masked-out lanes without multiplying by `0.0`,
/// so an `±inf` weight in one lane never produces `NaN` in another lane.
#[cfg(target_arch = "aarch64")]
#[repr(C, align(128))]
#[derive(Clone, Copy)]
struct QueryMaskEntry8 {
    below: [u64; 8],
    above: [u64; 8],
}

#[cfg(target_arch = "aarch64")]
#[repr(C, align(128))]
struct QueryMaskTable8([QueryMaskEntry8; 8]);

#[cfg(target_arch = "aarch64")]
const fn build_query_mask8() -> QueryMaskTable8 {
    let mut entries = [QueryMaskEntry8 {
        below: [0u64; 8],
        above: [0u64; 8],
    }; 8];
    let mut off = 0;
    while off < 8 {
        let mut k = 0;
        while k < 8 {
            if k < off {
                entries[off].below[k] = !0u64;
            } else if k > off {
                entries[off].above[k] = !0u64;
            }
            k += 1;
        }
        off += 1;
    }
    QueryMaskTable8(entries)
}

#[cfg(target_arch = "aarch64")]
static QUERY_MASK8: QueryMaskTable8 = build_query_mask8();

/// 64-byte aligned block of 8 raw weights (leaf weights or child-block sums).
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct Block8 {
    w: [f64; 8],
}

/// 128-byte aligned block interleaving 8 raw risk weights and 8 raw death
/// weights on a single Apple Silicon cache line (64 B risk + 64 B death).
#[repr(C, align(128))]
#[derive(Clone, Copy, Default)]
struct PairedBlock8 {
    risk: [f64; 8],
    death: [f64; 8],
}

/// Deferred pure-additive `(above, below)` accumulator collapsed once after all
/// tree levels have been scanned (one `vpaddq_f64` per query instead of per level).
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
struct PairAcc {
    above: std::arch::aarch64::float64x2_t,
    below: std::arch::aarch64::float64x2_t,
}

#[cfg(target_arch = "aarch64")]
impl PairAcc {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        // SAFETY: NEON intrinsics are unconditionally available on aarch64.
        unsafe {
            use std::arch::aarch64::vaddq_f64;
            self.above = vaddq_f64(self.above, rhs.above);
            self.below = vaddq_f64(self.below, rhs.below);
        }
    }

    #[inline(always)]
    fn finish(self) -> (f64, f64) {
        // SAFETY: NEON intrinsics are unconditionally available on aarch64.
        unsafe {
            use std::arch::aarch64::{vgetq_lane_f64, vpaddq_f64};
            let ab = vpaddq_f64(self.above, self.below);
            (vgetq_lane_f64::<0>(ab), vgetq_lane_f64::<1>(ab))
        }
    }

    #[inline(always)]
    fn sum(self) -> f64 {
        // SAFETY: NEON intrinsics are unconditionally available on aarch64.
        unsafe {
            use std::arch::aarch64::{vaddq_f64, vaddvq_f64};
            vaddvq_f64(vaddq_f64(self.above, self.below))
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[derive(Clone, Copy)]
struct PairAcc {
    above: f64,
    below: f64,
}

#[cfg(not(target_arch = "aarch64"))]
impl PairAcc {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.above += rhs.above;
        self.below += rhs.below;
    }

    #[inline(always)]
    fn finish(self) -> (f64, f64) {
        (self.above, self.below)
    }

    #[inline(always)]
    fn sum(self) -> f64 {
        self.above + self.below
    }
}

/// # Safety
/// `blk` must point to at least 8 readable `f64` values (an 8-slot block).
#[inline(always)]
unsafe fn block8_sum(blk: *const f64) -> f64 {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: Caller guarantees `blk` has 8 valid `f64` lanes; NEON is available on aarch64.
        unsafe {
            let v0 = vld1q_f64(blk);
            let v1 = vld1q_f64(blk.add(2));
            let v2 = vld1q_f64(blk.add(4));
            let v3 = vld1q_f64(blk.add(6));
            vaddvq_f64(vaddq_f64(vaddq_f64(v0, v1), vaddq_f64(v2, v3)))
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    // SAFETY: Caller guarantees `blk` points to 8 readable `f64` lanes.
    unsafe {
        ((*blk + *blk.add(1)) + (*blk.add(2) + *blk.add(3)))
            + ((*blk.add(4) + *blk.add(5)) + (*blk.add(6) + *blk.add(7)))
    }
}

/// # Safety
/// `blk` must point to at least 8 readable `f64` values (an 8-slot block).
#[inline(always)]
unsafe fn block_top_sum(blk: *const f64, top_end: usize) -> f64 {
    // SAFETY: Caller guarantees `blk` points to an 8-element `f64` block, covering offsets `0..=top_end`.
    unsafe {
        match top_end {
            0 => *blk,
            1 => *blk + *blk.add(1),
            3 => (*blk + *blk.add(1)) + (*blk.add(2) + *blk.add(3)),
            _ => block8_sum(blk),
        }
    }
}

/// # Safety
/// `blk` must point to at least 8 readable `f64` values.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mask_block8_with(
    blk: *const f64,
    bm: [std::arch::aarch64::uint64x2_t; 4],
    am: [std::arch::aarch64::uint64x2_t; 4],
) -> PairAcc {
    use std::arch::aarch64::*;
    // SAFETY: Caller guarantees `blk` has 8 valid `f64` elements; NEON is available on aarch64.
    unsafe {
        let v0 = vreinterpretq_u64_f64(vld1q_f64(blk));
        let v1 = vreinterpretq_u64_f64(vld1q_f64(blk.add(2)));
        let v2 = vreinterpretq_u64_f64(vld1q_f64(blk.add(4)));
        let v3 = vreinterpretq_u64_f64(vld1q_f64(blk.add(6)));
        let b0 = vreinterpretq_f64_u64(vandq_u64(v0, bm[0]));
        let b1 = vreinterpretq_f64_u64(vandq_u64(v1, bm[1]));
        let b2 = vreinterpretq_f64_u64(vandq_u64(v2, bm[2]));
        let b3 = vreinterpretq_f64_u64(vandq_u64(v3, bm[3]));
        let a0 = vreinterpretq_f64_u64(vandq_u64(v0, am[0]));
        let a1 = vreinterpretq_f64_u64(vandq_u64(v1, am[1]));
        let a2 = vreinterpretq_f64_u64(vandq_u64(v2, am[2]));
        let a3 = vreinterpretq_f64_u64(vandq_u64(v3, am[3]));
        PairAcc {
            above: vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)),
            below: vaddq_f64(vaddq_f64(b0, b1), vaddq_f64(b2, b3)),
        }
    }
}

/// # Safety
/// `blk` must point to at least 4 readable `f64` values.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mask_block4_with(
    blk: *const f64,
    bm: [std::arch::aarch64::uint64x2_t; 2],
    am: [std::arch::aarch64::uint64x2_t; 2],
) -> PairAcc {
    use std::arch::aarch64::*;
    // SAFETY: Caller guarantees `blk` has at least 4 valid `f64` elements; NEON is available on aarch64.
    unsafe {
        let v0 = vreinterpretq_u64_f64(vld1q_f64(blk));
        let v1 = vreinterpretq_u64_f64(vld1q_f64(blk.add(2)));
        let b0 = vreinterpretq_f64_u64(vandq_u64(v0, bm[0]));
        let b1 = vreinterpretq_f64_u64(vandq_u64(v1, bm[1]));
        let a0 = vreinterpretq_f64_u64(vandq_u64(v0, am[0]));
        let a1 = vreinterpretq_f64_u64(vandq_u64(v1, am[1]));
        PairAcc {
            above: vaddq_f64(a0, a1),
            below: vaddq_f64(b0, b1),
        }
    }
}

/// # Safety
/// `off` must be `< 8`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_masks8(
    off: usize,
) -> (
    [std::arch::aarch64::uint64x2_t; 4],
    [std::arch::aarch64::uint64x2_t; 4],
) {
    use std::arch::aarch64::vld1q_u64;
    // SAFETY: Caller guarantees `off < 8 == QUERY_MASK8.0.len()`, and each mask array has 8 `u64` lanes.
    unsafe {
        let entry = QUERY_MASK8.0.get_unchecked(off);
        let bm = entry.below.as_ptr();
        let am = entry.above.as_ptr();
        (
            [
                vld1q_u64(bm),
                vld1q_u64(bm.add(2)),
                vld1q_u64(bm.add(4)),
                vld1q_u64(bm.add(6)),
            ],
            [
                vld1q_u64(am),
                vld1q_u64(am.add(2)),
                vld1q_u64(am.add(4)),
                vld1q_u64(am.add(6)),
            ],
        )
    }
}

/// # Safety
/// `off` must be `< 8` (and `< 4` for 4-lane masks).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_masks4(
    off: usize,
) -> (
    [std::arch::aarch64::uint64x2_t; 2],
    [std::arch::aarch64::uint64x2_t; 2],
) {
    use std::arch::aarch64::vld1q_u64;
    // SAFETY: Caller guarantees `off < 8 == QUERY_MASK8.0.len()`, and each mask array has 8 `u64` lanes.
    unsafe {
        let entry = QUERY_MASK8.0.get_unchecked(off);
        let bm = entry.below.as_ptr();
        let am = entry.above.as_ptr();
        (
            [vld1q_u64(bm), vld1q_u64(bm.add(2))],
            [vld1q_u64(am), vld1q_u64(am.add(2))],
        )
    }
}

/// # Safety
/// `blk` must point to at least 8 readable `f64` values and `off < 8`.
#[inline(always)]
unsafe fn block8_init(blk: *const f64, off: usize) -> PairAcc {
    debug_assert!(off < 8);
    // SAFETY: Caller guarantees `blk` points to 8 readable `f64` lanes and `off < 8`.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let (bm, am) = load_masks8(off);
        mask_block8_with(blk, bm, am)
    }
    // SAFETY: Caller guarantees `blk` points to 8 readable `f64` lanes and `off < 8`.
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        let (mut above, mut below) = (0.0, 0.0);
        for k in 0..8 {
            let w = *blk.add(k);
            if k < off {
                below += w;
            } else if k > off {
                above += w;
            }
        }
        PairAcc { above, below }
    }
}

/// # Safety
/// `blk` must point to at least 4 readable `f64` values and `off < 4`.
#[inline(always)]
unsafe fn block4_init(blk: *const f64, off: usize) -> PairAcc {
    debug_assert!(off < 4);
    // SAFETY: Caller guarantees `blk` points to 4 readable `f64` lanes and `off < 4`.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let (bm, am) = load_masks4(off);
        mask_block4_with(blk, bm, am)
    }
    // SAFETY: Caller guarantees `blk` points to 4 readable `f64` lanes and `off < 4`.
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        let (mut above, mut below) = (0.0, 0.0);
        for k in 0..4 {
            let w = *blk.add(k);
            if k < off {
                below += w;
            } else if k > off {
                above += w;
            }
        }
        PairAcc { above, below }
    }
}

/// # Safety
/// `risk` and `death` must each point to at least 8 readable `f64` values and `off < 8`.
#[inline(always)]
unsafe fn block8_pair_init(risk: *const f64, death: *const f64, off: usize) -> (PairAcc, PairAcc) {
    debug_assert!(off < 8);
    // SAFETY: Caller guarantees `risk` and `death` have 8 readable `f64` lanes and `off < 8`.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let (bm, am) = load_masks8(off);
        (
            mask_block8_with(risk, bm, am),
            mask_block8_with(death, bm, am),
        )
    }
    // SAFETY: Caller guarantees `risk` and `death` have 8 readable `f64` lanes and `off < 8`.
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        (block8_init(risk, off), block8_init(death, off))
    }
}

/// # Safety
/// `risk` and `death` must each point to at least 4 readable `f64` values and `off < 4`.
#[inline(always)]
unsafe fn block4_pair_init(risk: *const f64, death: *const f64, off: usize) -> (PairAcc, PairAcc) {
    debug_assert!(off < 4);
    // SAFETY: Caller guarantees `risk` and `death` have 4 readable `f64` lanes and `off < 4`.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let (bm, am) = load_masks4(off);
        (
            mask_block4_with(risk, bm, am),
            mask_block4_with(death, bm, am),
        )
    }
    // SAFETY: Caller guarantees `risk` and `death` have 4 readable `f64` lanes and `off < 4`.
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        (block4_init(risk, off), block4_init(death, off))
    }
}

/// # Safety
/// `blk` must point to an 8-element `f64` block and `off <= top_end < 8`.
#[inline(always)]
unsafe fn query_single_level(blk: *const f64, off: usize, top_end: usize) -> (f64, f64) {
    // SAFETY: Caller guarantees `blk` points to 8 readable `f64` lanes and `off <= top_end < 8`.
    unsafe {
        match top_end {
            0 => (0.0, 0.0),
            1 => {
                let other = *blk.add(off ^ 1);
                (
                    if off == 0 { other } else { 0.0 },
                    if off == 1 { other } else { 0.0 },
                )
            }
            3 => block4_init(blk, off).finish(),
            _ => block8_init(blk, off).finish(),
        }
    }
}

/// # Safety
/// `risk` and `death` must each point to an 8-element `f64` block and `off <= top_end < 8`.
#[inline(always)]
unsafe fn query_single_level_pair(
    risk: *const f64,
    death: *const f64,
    off: usize,
    top_end: usize,
) -> ((f64, f64), (f64, f64)) {
    // SAFETY: Caller guarantees `risk` and `death` each point to 8 readable `f64` lanes and `off <= top_end < 8`.
    unsafe {
        match top_end {
            0 => ((0.0, 0.0), (0.0, 0.0)),
            1 => {
                let ro = *risk.add(off ^ 1);
                let do_ = *death.add(off ^ 1);
                (
                    (
                        if off == 0 { ro } else { 0.0 },
                        if off == 1 { ro } else { 0.0 },
                    ),
                    (
                        if off == 0 { do_ } else { 0.0 },
                        if off == 1 { do_ } else { 0.0 },
                    ),
                )
            }
            3 => {
                let (ra, da) = block4_pair_init(risk, death, off);
                (ra.finish(), da.finish())
            }
            _ => {
                let (ra, da) = block8_pair_init(risk, death, off);
                (ra.finish(), da.finish())
            }
        }
    }
}

/// # Safety
/// `top` must point to at least 2 readable `f64` values and `off < 2`.
#[inline(always)]
unsafe fn finish_with_top2(acc: PairAcc, top: *const f64, off: usize) -> (f64, f64) {
    debug_assert!(off < 2);
    // SAFETY: Caller guarantees `top` points to at least 2 readable `f64` lanes and `off < 2`.
    unsafe {
        let (above, below) = acc.finish();
        let other = *top.add(off ^ 1);
        (
            if off == 0 { above + other } else { above },
            if off == 1 { below + other } else { below },
        )
    }
}

/// # Safety
/// `top` must point to an 8-element `f64` block and `off <= top_end < 8` (`off < 2` when `MODE == 3 || top_end == 1`).
#[inline(always)]
unsafe fn finish_with_top<const MODE: u8>(
    mut acc: PairAcc,
    top: *const f64,
    off: usize,
    top_end: usize,
) -> (f64, f64) {
    // SAFETY: Caller guarantees `top` points to an 8-slot block and `off` is within the active top slots.
    unsafe {
        if MODE == 3 || top_end == 1 {
            finish_with_top2(acc, top, off)
        } else if top_end == 3 {
            acc.add_assign(block4_init(top, off));
            acc.finish()
        } else {
            acc.add_assign(block8_init(top, off));
            acc.finish()
        }
    }
}

/// # Safety
/// `r_top` and `d_top` must each point to an 8-element `f64` block and `off <= top_end < 8`
/// (`off < 2` when `MODE == 3 || top_end == 1`).
#[inline(always)]
unsafe fn finish_pair_with_top<const MODE: u8>(
    mut r_acc: PairAcc,
    mut d_acc: PairAcc,
    r_top: *const f64,
    d_top: *const f64,
    off: usize,
    top_end: usize,
) -> ((f64, f64), (f64, f64)) {
    // SAFETY: Caller guarantees `r_top` and `d_top` point to 8-slot blocks and `off` is within the active top slots.
    unsafe {
        if MODE == 3 || top_end == 1 {
            let (ra, rb) = r_acc.finish();
            let (da, db) = d_acc.finish();
            let ro = *r_top.add(off ^ 1);
            let do_ = *d_top.add(off ^ 1);
            (
                (
                    if off == 0 { ra + ro } else { ra },
                    if off == 1 { rb + ro } else { rb },
                ),
                (
                    if off == 0 { da + do_ } else { da },
                    if off == 1 { db + do_ } else { db },
                ),
            )
        } else if top_end == 3 {
            let (ra, da) = block4_pair_init(r_top, d_top, off);
            r_acc.add_assign(ra);
            d_acc.add_assign(da);
            (r_acc.finish(), d_acc.finish())
        } else {
            let (ra, da) = block8_pair_init(r_top, d_top, off);
            r_acc.add_assign(ra);
            d_acc.add_assign(da);
            (r_acc.finish(), d_acc.finish())
        }
    }
}

/// Compile-time specialization mode for an 8-ary raw-weight B-tree:
/// `1`: `<= 8` (1 lvl), `2`: `<= 64` (2 lvls), `3`: `<= 128` (3 lvls, 2-slot L2),
/// `4`: `<= 512` (3 lvls), `5`: `<= 4096` (4 lvls), `6`: `<= 32768` (5 lvls),
/// `7`: `<= 262144` (6 lvls), `0`: dynamic fallback (`0` or `> 262144`).
#[inline(always)]
fn btree8_mode(ntree: usize) -> u8 {
    match ntree {
        0 => 0,
        1..=8 => 1,
        9..=64 => 2,
        65..=128 => 3,
        129..=512 => 4,
        513..=4096 => 5,
        4097..=32_768 => 6,
        32_769..=262_144 => 7,
        _ => 0,
    }
}

#[inline(always)]
const fn mode_depth<const MODE: u8>() -> usize {
    match MODE {
        1 => 1,
        2 => 2,
        3 | 4 => 3,
        5 => 4,
        6 => 5,
        7 => 6,
        _ => 0,
    }
}

fn init_levels<T: Default + Clone>(levels: &mut [Vec<T>; 11], ntree: usize) -> (usize, usize, u8) {
    if ntree == 0 {
        return (0, 0, 0);
    }
    let mode = btree8_mode(ntree);
    let mut n = ntree;
    let mut d = 0usize;
    loop {
        let nblocks = n.div_ceil(8);
        levels[d].clear();
        levels[d].resize(nblocks, T::default());
        d += 1;
        if n <= 8 || d == levels.len() {
            let top_end = if n <= 1 {
                0
            } else if n <= 2 {
                1
            } else if n <= 4 {
                3
            } else {
                7
            };
            return (d, top_end, mode);
        }
        n = nblocks;
    }
}

/// 8-ary raw-weight B-tree indexed directly by predictor rank `0..ntree`.
#[derive(Default)]
pub(crate) struct BTree8 {
    ntree: usize,
    depth: usize,
    top_end: usize,
    mode: u8,
    levels: [Vec<Block8>; 11],
}

impl BTree8 {
    pub(crate) fn reset(&mut self, ntree: usize) {
        self.ntree = ntree;
        (self.depth, self.top_end, self.mode) = init_levels(&mut self.levels, ntree);
    }

    #[inline(always)]
    pub(crate) fn mode(&self) -> u8 {
        self.mode
    }

    #[inline(always)]
    fn last_level<const MODE: u8>(&self) -> usize {
        if MODE == 0 {
            self.depth - 1
        } else {
            mode_depth::<MODE>() - 1
        }
    }

    /// Recomputes ancestor block totals above `L0` after a negative update at
    /// `rank`, preventing a removed huge weight from cancelling smaller weights.
    #[inline(always)]
    fn recompute_ancestors_mode<const MODE: u8>(&mut self, rank: usize) {
        debug_assert!(rank < self.ntree);
        if MODE == 1 || (MODE == 0 && self.depth <= 1) {
            return;
        }
        let last = self.last_level::<MODE>();
        // SAFETY: `rank < self.ntree` and `init_levels` sized each level `d` to `ceil(n / 8^(d+1))` blocks
        // of 8 `f64`s, so every shifted block and slot index is in bounds up through `last`.
        unsafe {
            let mut idx = rank >> 3;
            let mut child_sum = block8_sum(self.levels[0].get_unchecked(idx).w.as_ptr());
            for d in 1..last {
                let b = idx >> 3;
                let blk = self
                    .levels
                    .get_unchecked_mut(d)
                    .get_unchecked_mut(b)
                    .w
                    .as_mut_ptr();
                *blk.add(idx & 7) = child_sum;
                child_sum = block8_sum(blk);
                idx = b;
            }
            *self
                .levels
                .get_unchecked_mut(last)
                .get_unchecked_mut(0)
                .w
                .get_unchecked_mut(idx) = child_sum;
        }
    }

    #[inline(always)]
    pub(crate) fn addin_mode<const MODE: u8>(&mut self, rank: usize, wt: f64) {
        debug_assert!(rank < self.ntree);
        // SAFETY: `rank < self.ntree` and `MODE` matches `self.depth`, so every level `0..depth`,
        // block `idx >> 3`, and lane `idx & 7` allocated by `init_levels` is in bounds.
        unsafe {
            if wt < 0.0 {
                *self.levels[0]
                    .get_unchecked_mut(rank >> 3)
                    .w
                    .get_unchecked_mut(rank & 7) += wt;
                self.recompute_ancestors_mode::<MODE>(rank);
                return;
            }
            let depth = if MODE == 0 {
                self.depth
            } else {
                mode_depth::<MODE>()
            };
            let mut idx = rank;
            for d in 0..depth {
                *self
                    .levels
                    .get_unchecked_mut(d)
                    .get_unchecked_mut(idx >> 3)
                    .w
                    .get_unchecked_mut(idx & 7) += wt;
                idx >>= 3;
            }
        }
    }

    #[inline(always)]
    pub(crate) fn walkup_mode<const MODE: u8>(&self, rank: usize) -> [f64; 3] {
        debug_assert!(rank < self.ntree);
        let top_end = self.top_end;
        // SAFETY: `rank < self.ntree` and `MODE` matches `self.depth`, so every level, block,
        // and 8-lane offset allocated by `init_levels` is in bounds.
        unsafe {
            if MODE == 1 || (MODE == 0 && self.depth == 1) {
                let b0 = self.levels[0].get_unchecked(0).w.as_ptr();
                let at = *b0.add(rank);
                let (above, below) = query_single_level(b0, rank, top_end);
                return [above, below, at];
            }
            let last = self.last_level::<MODE>();
            let mut idx = rank >> 3;
            let off0 = rank & 7;
            let b0 = self.levels[0].get_unchecked(idx).w.as_ptr();
            let at = *b0.add(off0);
            let mut acc = block8_init(b0, off0);
            for d in 1..last {
                let b = self
                    .levels
                    .get_unchecked(d)
                    .get_unchecked(idx >> 3)
                    .w
                    .as_ptr();
                acc.add_assign(block8_init(b, idx & 7));
                idx >>= 3;
            }
            let top = self.levels.get_unchecked(last).get_unchecked(0).w.as_ptr();
            let (above, below) = finish_with_top::<MODE>(acc, top, idx, top_end);
            [above, below, at]
        }
    }

    /// Fused `walkup(rank)` followed by `addin(rank, wt)` in a single pass.
    #[inline(always)]
    pub(crate) fn walkup_and_addin_mode<const MODE: u8>(
        &mut self,
        rank: usize,
        wt: f64,
    ) -> [f64; 3] {
        debug_assert!(rank < self.ntree);
        let top_end = self.top_end;
        // SAFETY: `rank < self.ntree` and `MODE` matches `self.depth`, so every level, block,
        // and 8-lane offset allocated by `init_levels` is in bounds.
        unsafe {
            if MODE == 1 || (MODE == 0 && self.depth == 1) {
                let b0 = self.levels[0].get_unchecked_mut(0).w.as_mut_ptr();
                let at = *b0.add(rank);
                let (above, below) = query_single_level(b0, rank, top_end);
                *b0.add(rank) = at + wt;
                return [above, below, at];
            }
            let last = self.last_level::<MODE>();
            let mut idx = rank >> 3;
            let off0 = rank & 7;
            let b0 = self.levels[0].get_unchecked_mut(idx).w.as_mut_ptr();
            let at = *b0.add(off0);
            let mut acc = block8_init(b0, off0);
            *b0.add(off0) = at + wt;
            for d in 1..last {
                let b = self
                    .levels
                    .get_unchecked_mut(d)
                    .get_unchecked_mut(idx >> 3)
                    .w
                    .as_mut_ptr();
                let off = idx & 7;
                acc.add_assign(block8_init(b, off));
                *b.add(off) += wt;
                idx >>= 3;
            }
            let btop = self
                .levels
                .get_unchecked_mut(last)
                .get_unchecked_mut(0)
                .w
                .as_mut_ptr();
            let (above, below) = finish_with_top::<MODE>(acc, btop, idx, top_end);
            *btop.add(idx) += wt;
            if wt < 0.0 {
                self.recompute_ancestors_mode::<MODE>(rank);
            }
            [above, below, at]
        }
    }
}

/// Paired risk + death 8-ary raw-weight B-tree interleaving both trees into
/// 128-byte cache-line-aligned `PairedBlock8`s.
#[derive(Default)]
pub(crate) struct PairedBTree8 {
    ntree: usize,
    depth: usize,
    top_end: usize,
    mode: u8,
    levels: [Vec<PairedBlock8>; 11],
}

impl PairedBTree8 {
    pub(crate) fn reset(&mut self, ntree: usize) {
        self.ntree = ntree;
        (self.depth, self.top_end, self.mode) = init_levels(&mut self.levels, ntree);
    }

    #[inline(always)]
    pub(crate) fn mode(&self) -> u8 {
        self.mode
    }

    #[inline(always)]
    fn last_level<const MODE: u8>(&self) -> usize {
        if MODE == 0 {
            self.depth - 1
        } else {
            mode_depth::<MODE>() - 1
        }
    }

    #[cold]
    #[inline(never)]
    fn recompute_ancestors_cold(&mut self, rank: usize, is_death: bool) {
        if self.depth <= 1 {
            return;
        }
        // SAFETY: `rank < self.ntree` and `init_levels` allocated `ceil(n / 8^(d+1))` blocks at each level `d < self.depth`.
        unsafe {
            let mut idx = rank >> 3;
            let b0 = self.levels[0].get_unchecked(idx);
            let mut child_sum = block8_sum(if is_death {
                b0.death.as_ptr()
            } else {
                b0.risk.as_ptr()
            });
            for lvl in &mut self.levels[1..self.depth] {
                let b = idx >> 3;
                let entry = lvl.get_unchecked_mut(b);
                let blk = if is_death {
                    entry.death.as_mut_ptr()
                } else {
                    entry.risk.as_mut_ptr()
                };
                *blk.add(idx & 7) = child_sum;
                child_sum = block8_sum(blk);
                idx = b;
            }
        }
    }

    #[inline(always)]
    pub(crate) fn walkup_death_mode<const MODE: u8>(&self, rank: usize) -> [f64; 3] {
        debug_assert!(rank < self.ntree);
        let top_end = self.top_end;
        // SAFETY: `rank < self.ntree` and `MODE` matches `self.depth`, so every level, block,
        // and 8-lane offset allocated by `init_levels` is in bounds.
        unsafe {
            if MODE == 1 || (MODE == 0 && self.depth == 1) {
                let b0 = self.levels[0].get_unchecked(0).death.as_ptr();
                let at = *b0.add(rank);
                let (above, below) = query_single_level(b0, rank, top_end);
                return [above, below, at];
            }
            let last = self.last_level::<MODE>();
            let mut idx = rank >> 3;
            let off0 = rank & 7;
            let b0 = self.levels[0].get_unchecked(idx).death.as_ptr();
            let at = *b0.add(off0);
            let mut acc = block8_init(b0, off0);
            for d in 1..last {
                let b = self
                    .levels
                    .get_unchecked(d)
                    .get_unchecked(idx >> 3)
                    .death
                    .as_ptr();
                acc.add_assign(block8_init(b, idx & 7));
                idx >>= 3;
            }
            let top = self
                .levels
                .get_unchecked(last)
                .get_unchecked(0)
                .death
                .as_ptr();
            let (above, below) = finish_with_top::<MODE>(acc, top, idx, top_end);
            [above, below, at]
        }
    }

    /// `walkup_risk(rank)` fused with `add_death(rank, wt)`.
    #[inline(always)]
    pub(crate) fn walkup_risk_add_death_mode<const MODE: u8>(
        &mut self,
        rank: usize,
        wt: f64,
    ) -> [f64; 3] {
        debug_assert!(rank < self.ntree);
        let top_end = self.top_end;
        // SAFETY: `rank < self.ntree` and `MODE` matches `self.depth`, so every level, block,
        // and 8-lane offset allocated by `init_levels` is in bounds.
        unsafe {
            if MODE == 1 || (MODE == 0 && self.depth == 1) {
                let b0 = self.levels[0].get_unchecked_mut(0);
                let at = *b0.risk.get_unchecked(rank);
                let (above, below) = query_single_level(b0.risk.as_ptr(), rank, top_end);
                *b0.death.get_unchecked_mut(rank) += wt;
                return [above, below, at];
            }
            let last = self.last_level::<MODE>();
            let mut idx = rank >> 3;
            let off0 = rank & 7;
            let b0 = self.levels[0].get_unchecked_mut(idx);
            let at = *b0.risk.get_unchecked(off0);
            let mut acc = block8_init(b0.risk.as_ptr(), off0);
            *b0.death.get_unchecked_mut(off0) += wt;
            for d in 1..last {
                let b = self.levels.get_unchecked_mut(d).get_unchecked_mut(idx >> 3);
                let off = idx & 7;
                acc.add_assign(block8_init(b.risk.as_ptr(), off));
                *b.death.get_unchecked_mut(off) += wt;
                idx >>= 3;
            }
            let btop = self.levels.get_unchecked_mut(last).get_unchecked_mut(0);
            let (above, below) = finish_with_top::<MODE>(acc, btop.risk.as_ptr(), idx, top_end);
            *btop.death.get_unchecked_mut(idx) += wt;
            if wt < 0.0 {
                self.recompute_ancestors_cold(rank, true);
            }
            [above, below, at]
        }
    }

    /// `(walkup_death(rank), walkup_risk(rank))` before adding `wt` to `risk`.
    #[inline(always)]
    pub(crate) fn walkup_both_add_risk_mode<const MODE: u8>(
        &mut self,
        rank: usize,
        wt: f64,
    ) -> ([f64; 3], [f64; 3]) {
        debug_assert!(rank < self.ntree);
        let top_end = self.top_end;
        // SAFETY: `rank < self.ntree` and `MODE` matches `self.depth`, so every level, block,
        // and 8-lane offset allocated by `init_levels` is in bounds.
        unsafe {
            if MODE == 1 || (MODE == 0 && self.depth == 1) {
                let b0 = self.levels[0].get_unchecked_mut(0);
                let r_at = *b0.risk.get_unchecked(rank);
                let d_at = *b0.death.get_unchecked(rank);
                let ((ra, rb), (da, db)) =
                    query_single_level_pair(b0.risk.as_ptr(), b0.death.as_ptr(), rank, top_end);
                *b0.risk.get_unchecked_mut(rank) = r_at + wt;
                return ([da, db, d_at], [ra, rb, r_at]);
            }
            let last = self.last_level::<MODE>();
            let mut idx = rank >> 3;
            let off0 = rank & 7;
            let b0 = self.levels[0].get_unchecked_mut(idx);
            let r_at = *b0.risk.get_unchecked(off0);
            let d_at = *b0.death.get_unchecked(off0);
            let (mut r_acc, mut d_acc) =
                block8_pair_init(b0.risk.as_ptr(), b0.death.as_ptr(), off0);
            *b0.risk.get_unchecked_mut(off0) = r_at + wt;
            for d in 1..last {
                let b = self.levels.get_unchecked_mut(d).get_unchecked_mut(idx >> 3);
                let off = idx & 7;
                let (ra, da) = block8_pair_init(b.risk.as_ptr(), b.death.as_ptr(), off);
                r_acc.add_assign(ra);
                d_acc.add_assign(da);
                *b.risk.get_unchecked_mut(off) += wt;
                idx >>= 3;
            }
            let btop = self.levels.get_unchecked_mut(last).get_unchecked_mut(0);
            let ((ra, rb), (da, db)) = finish_pair_with_top::<MODE>(
                r_acc,
                d_acc,
                btop.risk.as_ptr(),
                btop.death.as_ptr(),
                idx,
                top_end,
            );
            *btop.risk.get_unchecked_mut(idx) += wt;
            if wt < 0.0 {
                self.recompute_ancestors_cold(rank, false);
            }
            ([da, db, d_at], [ra, rb, r_at])
        }
    }

    /// `walkup_death(rank)` before, `add_risk(rank, wt)`, and `walkup_risk(rank)` after.
    /// On negative risk exits (`wt < 0`), recomputes ancestor risk totals purely
    /// additively from their 8 children so removed huge weights never cancel smaller ones.
    #[inline(always)]
    pub(crate) fn walkup_death_add_risk_walkup_risk_mode<const MODE: u8>(
        &mut self,
        rank: usize,
        wt: f64,
    ) -> ([f64; 3], [f64; 3]) {
        debug_assert!(rank < self.ntree);
        let top_end = self.top_end;
        let neg = wt < 0.0;
        // SAFETY: `rank < self.ntree` and `MODE` matches `self.depth`, so every level, block,
        // and 8-lane offset allocated by `init_levels` is in bounds.
        unsafe {
            if MODE == 1 || (MODE == 0 && self.depth == 1) {
                let b0 = self.levels[0].get_unchecked_mut(0);
                let r_at = *b0.risk.get_unchecked(rank);
                let d_at = *b0.death.get_unchecked(rank);
                let ((ra, rb), (da, db)) =
                    query_single_level_pair(b0.risk.as_ptr(), b0.death.as_ptr(), rank, top_end);
                let r_at_after = r_at + wt;
                *b0.risk.get_unchecked_mut(rank) = r_at_after;
                return ([da, db, d_at], [ra, rb, r_at_after]);
            }
            let last = self.last_level::<MODE>();
            let mut idx = rank >> 3;
            let off0 = rank & 7;
            let b0 = self.levels[0].get_unchecked_mut(idx);
            let r_at = *b0.risk.get_unchecked(off0);
            let d_at = *b0.death.get_unchecked(off0);
            let (mut r_acc, mut d_acc) =
                block8_pair_init(b0.risk.as_ptr(), b0.death.as_ptr(), off0);
            let r_at_after = r_at + wt;
            *b0.risk.get_unchecked_mut(off0) = r_at_after;
            let mut s = if neg { r_acc.sum() + r_at_after } else { 0.0 };
            for d in 1..last {
                let b = self.levels.get_unchecked_mut(d).get_unchecked_mut(idx >> 3);
                let off = idx & 7;
                let (ra_lvl, da_lvl) = block8_pair_init(b.risk.as_ptr(), b.death.as_ptr(), off);
                r_acc.add_assign(ra_lvl);
                d_acc.add_assign(da_lvl);
                if neg {
                    *b.risk.get_unchecked_mut(off) = s;
                    s += ra_lvl.sum();
                } else {
                    *b.risk.get_unchecked_mut(off) += wt;
                }
                idx >>= 3;
            }
            let btop = self.levels.get_unchecked_mut(last).get_unchecked_mut(0);
            let ((ra, rb), (da, db)) = finish_pair_with_top::<MODE>(
                r_acc,
                d_acc,
                btop.risk.as_ptr(),
                btop.death.as_ptr(),
                idx,
                top_end,
            );
            if neg {
                *btop.risk.get_unchecked_mut(idx) = s;
            } else {
                *btop.risk.get_unchecked_mut(idx) += wt;
            }
            ([da, db, d_at], [ra, rb, r_at_after])
        }
    }

    /// Fused single-death step returning `(risk_before, death_after, risk_after)`
    /// while adding `dwt` to `death` and `rwt` to `risk` in one pass.
    #[inline(always)]
    pub(crate) fn single_death_step_mode<const MODE: u8>(
        &mut self,
        rank: usize,
        dwt: f64,
        rwt: f64,
    ) -> ([f64; 3], [f64; 3], [f64; 3]) {
        debug_assert!(rank < self.ntree);
        let top_end = self.top_end;
        // SAFETY: `rank < self.ntree` and `MODE` matches `self.depth`, so every level, block,
        // and 8-lane offset allocated by `init_levels` is in bounds.
        unsafe {
            if MODE == 1 || (MODE == 0 && self.depth == 1) {
                let b0 = self.levels[0].get_unchecked_mut(0);
                let r_at = *b0.risk.get_unchecked(rank);
                let d_at = *b0.death.get_unchecked(rank);
                let ((ra, rb), (da, db)) =
                    query_single_level_pair(b0.risk.as_ptr(), b0.death.as_ptr(), rank, top_end);
                let r_after = r_at + rwt;
                let d_after = d_at + dwt;
                *b0.risk.get_unchecked_mut(rank) = r_after;
                *b0.death.get_unchecked_mut(rank) = d_after;
                return ([ra, rb, r_at], [da, db, d_after], [ra, rb, r_after]);
            }
            let last = self.last_level::<MODE>();
            let mut idx = rank >> 3;
            let off0 = rank & 7;
            let b0 = self.levels[0].get_unchecked_mut(idx);
            let r_at = *b0.risk.get_unchecked(off0);
            let d_at = *b0.death.get_unchecked(off0);
            let (mut r_acc, mut d_acc) =
                block8_pair_init(b0.risk.as_ptr(), b0.death.as_ptr(), off0);
            let r_after = r_at + rwt;
            let d_after = d_at + dwt;
            *b0.risk.get_unchecked_mut(off0) = r_after;
            *b0.death.get_unchecked_mut(off0) = d_after;
            for d in 1..last {
                let b = self.levels.get_unchecked_mut(d).get_unchecked_mut(idx >> 3);
                let off = idx & 7;
                let (ra, da) = block8_pair_init(b.risk.as_ptr(), b.death.as_ptr(), off);
                r_acc.add_assign(ra);
                d_acc.add_assign(da);
                *b.risk.get_unchecked_mut(off) += rwt;
                *b.death.get_unchecked_mut(off) += dwt;
                idx >>= 3;
            }
            let btop = self.levels.get_unchecked_mut(last).get_unchecked_mut(0);
            let ((ra, rb), (da, db)) = finish_pair_with_top::<MODE>(
                r_acc,
                d_acc,
                btop.risk.as_ptr(),
                btop.death.as_ptr(),
                idx,
                top_end,
            );
            *btop.risk.get_unchecked_mut(idx) += rwt;
            *btop.death.get_unchecked_mut(idx) += dwt;
            if rwt < 0.0 {
                self.recompute_ancestors_cold(rank, false);
            }
            if dwt < 0.0 {
                self.recompute_ancestors_cold(rank, true);
            }
            ([ra, rb, r_at], [da, db, d_after], [ra, rb, r_after])
        }
    }

    #[inline(always)]
    pub(crate) fn total_risk_mode<const MODE: u8>(&self) -> f64 {
        if MODE == 0 && self.depth == 0 {
            return 0.0;
        }
        let last = self.last_level::<MODE>();
        // SAFETY: `self.depth > 0` guarantees `self.levels[last]` has at least one 8-slot `PairedBlock8`.
        unsafe {
            let top = self
                .levels
                .get_unchecked(last)
                .get_unchecked(0)
                .risk
                .as_ptr();
            if MODE == 3 {
                *top + *top.add(1)
            } else {
                block_top_sum(top, self.top_end)
            }
        }
    }

    /// Pure-additive linear scan computing `walkup_death(rank)` for every `rank in 0..ntree`.
    pub(crate) fn death_walkups(&self) -> Vec<[f64; 3]> {
        let n = self.ntree;
        let mut out = vec![[0.0; 3]; n];
        if n == 0 {
            return out;
        }
        let blocks = &self.levels[0];
        let mut below = 0.0;
        for (bi, blk) in blocks.iter().enumerate() {
            let base = bi * 8;
            let len = (n - base).min(8);
            for k in 0..len {
                let w = blk.death[k];
                out[base + k][1] = below;
                out[base + k][2] = w;
                below += w;
            }
        }
        let mut above = 0.0;
        for (bi, blk) in blocks.iter().enumerate().rev() {
            let base = bi * 8;
            let len = (n - base).min(8);
            for k in (0..len).rev() {
                let w = blk.death[k];
                out[base + k][0] = above;
                above += w;
            }
        }
        out
    }
}

#[cfg(test)]
macro_rules! dispatch_tree_mode {
    ($mode:expr, Self::$call:ident ( $($arg:expr),* )) => {
        match $mode {
            1 => Self::$call::<1>($($arg),*),
            2 => Self::$call::<2>($($arg),*),
            3 => Self::$call::<3>($($arg),*),
            4 => Self::$call::<4>($($arg),*),
            5 => Self::$call::<5>($($arg),*),
            6 => Self::$call::<6>($($arg),*),
            7 => Self::$call::<7>($($arg),*),
            _ => Self::$call::<0>($($arg),*),
        }
    };
}

#[cfg(test)]
impl BTree8 {
    fn addin(&mut self, rank: usize, wt: f64) {
        let m = self.mode;
        dispatch_tree_mode!(m, Self::addin_mode(self, rank, wt))
    }

    fn walkup(&self, rank: usize) -> [f64; 3] {
        dispatch_tree_mode!(self.mode, Self::walkup_mode(self, rank))
    }

    fn total(&self) -> f64 {
        if self.depth == 0 {
            return 0.0;
        }
        // SAFETY: `self.depth > 0` guarantees `self.levels[self.depth - 1]` has at least one 8-slot `Block8`.
        unsafe {
            block_top_sum(
                self.levels[self.depth - 1].get_unchecked(0).w.as_ptr(),
                self.top_end,
            )
        }
    }
}

#[cfg(test)]
impl PairedBTree8 {
    fn walkup_risk_add_death(&mut self, rank: usize, wt: f64) -> [f64; 3] {
        let m = self.mode;
        dispatch_tree_mode!(m, Self::walkup_risk_add_death_mode(self, rank, wt))
    }

    fn walkup_both_add_risk(&mut self, rank: usize, wt: f64) -> ([f64; 3], [f64; 3]) {
        let m = self.mode;
        dispatch_tree_mode!(m, Self::walkup_both_add_risk_mode(self, rank, wt))
    }

    fn walkup_death_add_risk_walkup_risk(&mut self, rank: usize, wt: f64) -> ([f64; 3], [f64; 3]) {
        let m = self.mode;
        dispatch_tree_mode!(
            m,
            Self::walkup_death_add_risk_walkup_risk_mode(self, rank, wt)
        )
    }

    fn single_death_step(
        &mut self,
        rank: usize,
        dwt: f64,
        rwt: f64,
    ) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let m = self.mode;
        dispatch_tree_mode!(m, Self::single_death_step_mode(self, rank, dwt, rwt))
    }

    fn total_risk(&self) -> f64 {
        dispatch_tree_mode!(self.mode, Self::total_risk_mode(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::internal::rng::Rng;

    #[test]
    fn btree_matches_r() {
        assert_eq!(btree(1), vec![0]);
        assert_eq!(btree(2), vec![1, 0]);
        assert_eq!(btree(3), vec![1, 0, 2]);
        assert_eq!(btree(4), vec![3, 1, 0, 2]);
        assert_eq!(btree(5), vec![3, 1, 4, 0, 2]);
        assert_eq!(btree(6), vec![3, 1, 4, 0, 5, 2]);
        assert_eq!(btree(7), vec![3, 1, 4, 0, 5, 2, 6]);
        assert_eq!(btree(8), vec![7, 3, 1, 4, 0, 5, 2, 6]);
        assert_eq!(btree(10), vec![7, 3, 8, 1, 9, 4, 0, 5, 2, 6]);
        assert_eq!(btree(13), vec![7, 3, 8, 1, 9, 4, 10, 0, 11, 5, 12, 2, 6]);
        for n in 1..40 {
            let tree = btree(n);
            let mut nodes = tree.clone();
            nodes.sort_unstable();
            assert_eq!(nodes, (0..n).collect::<Vec<_>>(), "btree({n})");
            let mut rank_tree = RankTree::new(n);
            for (rank, &node) in tree.iter().enumerate() {
                let sums = rank_tree.walkup(node);
                assert_eq!(sums, [0.0, rank as f64, 0.0], "btree({n}) rank {rank}");
                rank_tree.addin(node, 1.0);
            }
        }
    }

    #[test]
    fn rank_tree_walkup_partitions_weights() {
        let tree_index = btree(5);
        let mut tree = RankTree::new(5);
        let weights = [1.0, 2.0, 3.0, 4.0, 5.0];
        for (rank, &w) in weights.iter().enumerate() {
            tree.addin(tree_index[rank], w);
        }
        assert_eq!(tree.walkup(tree_index[2]), [9.0, 3.0, 3.0]);
        assert_eq!(tree.walkup(tree_index[0]), [14.0, 0.0, 1.0]);
        assert_eq!(tree.walkup(tree_index[4]), [0.0, 10.0, 5.0]);
        tree.addin(tree_index[4], -5.0);
        assert_eq!(tree.walkup(tree_index[4]), [0.0, 10.0, 0.0]);
        assert_eq!(tree.total(), 10.0);
    }

    fn bits(sums: [f64; 3]) -> [u64; 3] {
        sums.map(f64::to_bits)
    }

    #[test]
    fn paired_operations_match_separate_trees_bit_for_bit() {
        let mut rng = Rng::with_seed(0x5eed_c0de);
        for trial in 0..400 {
            let ntree = 1 + rng.usize(0..if trial % 10 == 0 { 300 } else { 20 });
            let mut risk = RankTree::new(ntree);
            let mut death = RankTree::new(ntree);
            let mut paired = PairedRankTree::new(ntree);
            for _ in 0..4 * ntree {
                let index = rng.usize(0..ntree);
                let wt = match rng.usize(0..4) {
                    0 => 0.0,
                    1 => 1.0,
                    2 => -rng.f64() * 3.0,
                    _ => rng.f64() * 3.0,
                };
                match rng.usize(0..3) {
                    0 => {
                        let expected = risk.walkup(index);
                        death.addin(index, wt);
                        assert_eq!(
                            bits(paired.walkup_risk_add_death(index, wt)),
                            bits(expected)
                        );
                    }
                    1 => {
                        let expected = (death.walkup(index), risk.walkup(index));
                        risk.addin(index, wt);
                        let actual = paired.walkup_both_add_risk(index, wt);
                        assert_eq!(bits(actual.0), bits(expected.0));
                        assert_eq!(bits(actual.1), bits(expected.1));
                    }
                    _ => {
                        let before = death.walkup(index);
                        risk.addin(index, wt);
                        let expected = (before, risk.walkup(index));
                        let actual = paired.walkup_death_add_risk_walkup_risk(index, wt);
                        assert_eq!(bits(actual.0), bits(expected.0));
                        assert_eq!(bits(actual.1), bits(expected.1));
                    }
                }
                assert_eq!(paired.total_risk().to_bits(), risk.total().to_bits());
            }
            for (index, walk) in paired.death_walkups().into_iter().enumerate() {
                assert_eq!(bits(paired.walkup_risk(index)), bits(risk.walkup(index)));
                assert_eq!(bits(paired.walkup_death(index)), bits(death.walkup(index)));
                assert_eq!(bits(walk), bits(death.walkup(index)));
            }
        }
    }

    #[test]
    fn btree8_matches_rank_tree_and_avoids_cancellation_across_modes() {
        let mut rng = Rng::with_seed(0xba5e_ba11);
        for &ntree in &[1usize, 4, 8, 9, 64, 65, 127, 300, 5000] {
            let tree_map = btree(ntree);
            let mut rt = RankTree::new(ntree);
            let mut bt = BTree8::default();
            bt.reset(ntree);
            let mut prt = PairedRankTree::new(ntree);
            let mut pbt = PairedBTree8::default();
            pbt.reset(ntree);
            for _ in 0..120.min(ntree * 4) {
                let rank = rng.usize(0..ntree);
                let node = tree_map[rank];
                let wt = (rng.usize(0..8) as f64) * 0.25;
                assert_eq!(bits(bt.walkup(rank)), bits(rt.walkup(node)));
                bt.addin(rank, wt);
                rt.addin(node, wt);
                assert_eq!(bt.total().to_bits(), rt.total().to_bits());

                match rng.usize(0..4) {
                    0 => assert_eq!(
                        bits(pbt.walkup_risk_add_death(rank, wt)),
                        bits(prt.walkup_risk_add_death(node, wt))
                    ),
                    1 => {
                        let (ad, ar) = pbt.walkup_both_add_risk(rank, wt);
                        let (ed, er) = prt.walkup_both_add_risk(node, wt);
                        assert_eq!((bits(ad), bits(ar)), (bits(ed), bits(er)));
                    }
                    2 => {
                        let (ad, ar) = pbt.walkup_death_add_risk_walkup_risk(rank, -wt);
                        let (ed, er) = prt.walkup_death_add_risk_walkup_risk(node, -wt);
                        assert_eq!((bits(ad), bits(ar)), (bits(ed), bits(er)));
                    }
                    _ => {
                        let er = prt.walkup_risk_add_death(node, wt);
                        let (ed, _) = prt.walkup_both_add_risk(node, wt * 0.5);
                        let era = prt.walkup_risk(node);
                        let (ar, ad, ara) = pbt.single_death_step(rank, wt, wt * 0.5);
                        assert_eq!(
                            (bits(ar), bits(ad), bits(ara)),
                            (bits(er), bits(ed), bits(era))
                        );
                    }
                }
                assert_eq!(pbt.total_risk().to_bits(), prt.total_risk().to_bits());
            }
            let p_all = pbt.death_walkups();
            for rank in [0, ntree / 2, ntree - 1] {
                assert_eq!(bits(p_all[rank]), bits(prt.walkup_death(tree_map[rank])));
            }
        }

        // Extreme weights: no cancellation on removal, no NaN on +inf across modes 1..=5.
        for &ntree in &[4usize, 20, 80, 200, 600] {
            let mut bt = BTree8::default();
            bt.reset(ntree);
            bt.addin(0, 1e17);
            bt.addin(1, 1.0);
            bt.addin(ntree - 1, 2.0);
            assert_eq!(bt.walkup(1), [2.0, 1e17, 1.0]);
            bt.addin(0, -1e17);
            assert_eq!(bt.walkup(1), [2.0, 0.0, 1.0]);
            assert_eq!(bt.total(), 3.0);

            bt.reset(ntree);
            bt.addin(0, 1e308);
            bt.addin(0, 1e308);
            bt.addin(1, 1.0);
            let w1 = bt.walkup(1);
            assert_eq!((w1[0], w1[2]), (0.0, 1.0));
            assert!(w1[1].is_infinite() && w1[1].is_sign_positive());

            let mut pbt = PairedBTree8::default();
            pbt.reset(ntree);
            pbt.walkup_both_add_risk(0, 1e17);
            pbt.walkup_both_add_risk(1, 1.0);
            pbt.walkup_both_add_risk(ntree - 1, 2.0);
            pbt.walkup_risk_add_death(0, 1e17);
            pbt.walkup_risk_add_death(2, 3.0);
            let (d_exit, r_exit) = pbt.walkup_death_add_risk_walkup_risk(0, -1e17);
            assert_eq!((d_exit, r_exit), ([3.0, 0.0, 1e17], [3.0, 0.0, 0.0]));
            assert_eq!(pbt.total_risk(), 3.0);
            assert_eq!(pbt.death_walkups()[2], [0.0, 1e17, 3.0]);
        }
    }
}
