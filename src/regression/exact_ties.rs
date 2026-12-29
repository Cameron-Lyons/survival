use ndarray::{Array2, ArrayView2};

use super::log_scale::LogScale;

pub(crate) struct ExactTiedMoments {
    pub log_denom: f64,
    pub mean: Vec<f64>,
    pub covariance: Array2<f64>,
}

/// Exact subset moments normalized by the largest possible subset product.
/// Individual reference risks stay separate so their huge origins never need
/// to be summed, multiplied by the death count, or subsequently subtracted.
pub(crate) struct ExactTiedScaleMoments {
    reference: Vec<LogScale>,
    pub log_relative_denom: f64,
    pub mean: Vec<f64>,
    pub covariance: Array2<f64>,
}

impl ExactTiedScaleMoments {
    pub fn log_likelihood(&self, deaths: &[LogScale]) -> f64 {
        debug_assert_eq!(deaths.len(), self.reference.len());
        let mut deaths = deaths.to_vec();
        deaths.sort_by(|a, b| b.ratio_log(*a).total_cmp(&0.0));
        deaths
            .iter()
            .zip(&self.reference)
            .fold(-self.log_relative_denom, |total, (&death, &reference)| {
                total + death.ratio_log(reference)
            })
    }
}

pub(crate) fn exact_tied_moments_scales(
    risk_indices: &[usize],
    deaths: usize,
    risk: &[LogScale],
    covar: &Array2<f64>,
) -> ExactTiedScaleMoments {
    debug_assert!(deaths <= risk_indices.len());
    let mut ranked = risk_indices.to_vec();
    ranked.sort_by(|&a, &b| risk[b].ratio_log(risk[a]).total_cmp(&0.0));
    let reference = ranked[..deaths].iter().map(|&row| risk[row]).collect();
    let complementary = deaths > ranked.len() / 2;
    let subset_size = if complementary {
        ranked.reverse();
        ranked.len() - deaths
    } else {
        deaths
    };
    let nvar = covar.ncols();
    let states = subset_size + 1;
    let square = nvar * nvar;
    let mut log_denoms = vec![f64::NEG_INFINITY; states];
    let mut means = vec![0.0; states * nvar];
    let mut covariances = vec![0.0; states * square];
    let mut delta = vec![0.0; nvar];
    log_denoms[0] = 0.0;

    for (seen, &person) in ranked.iter().enumerate() {
        for size in (1..=subset_size.min(seen + 1)).rev() {
            // State k uses the product of the k greatest risks as its origin.
            // Appending a row to k-1 therefore requires just one risk ratio.
            // With complementary subsets, these are reciprocal risks.
            let relative = if complementary {
                risk[ranked[size - 1]].ratio_log(risk[person])
            } else {
                risk[person].ratio_log(risk[ranked[size - 1]])
            };
            let added = log_denoms[size - 1] + relative;
            if added == f64::NEG_INFINITY {
                if complementary {
                    for variable in 0..nvar {
                        means[size * nvar + variable] += covar[(person, variable)];
                    }
                }
                continue;
            }
            let (total, a, b) = log_weighted_mix(log_denoms[size], added);
            let current_mean = size * nvar;
            let previous_mean = (size - 1) * nvar;
            for variable in 0..nvar {
                let x = covar[(person, variable)];
                let existing = means[current_mean + variable] + if complementary { x } else { 0.0 };
                let added = means[previous_mean + variable] + if complementary { 0.0 } else { x };
                delta[variable] = added - existing;
            }
            for row in 0..nvar {
                for column in 0..nvar {
                    let current = size * square + row * nvar + column;
                    let previous = (size - 1) * square + row * nvar + column;
                    covariances[current] = a * covariances[current]
                        + b * covariances[previous]
                        + a * b * delta[row] * delta[column];
                }
            }
            for variable in 0..nvar {
                let x = covar[(person, variable)];
                means[current_mean + variable] = if a >= b {
                    means[current_mean + variable]
                        + if complementary { x } else { 0.0 }
                        + b * delta[variable]
                } else {
                    means[previous_mean + variable] + if complementary { 0.0 } else { x }
                        - a * delta[variable]
                };
            }
            log_denoms[size] = total;
        }
        if complementary {
            for variable in 0..nvar {
                means[variable] += covar[(person, variable)];
            }
        }
    }
    ExactTiedScaleMoments {
        reference,
        log_relative_denom: log_denoms[subset_size],
        mean: means[subset_size * nvar..(subset_size + 1) * nvar].to_vec(),
        covariance: Array2::from_shape_vec(
            (nvar, nvar),
            covariances[subset_size * square..(subset_size + 1) * square].to_vec(),
        )
        .expect("one subset covariance matrix"),
    }
}

#[derive(Clone)]
pub(crate) struct ExactRiskAccumulator {
    pub log_denom: f64,
    pub weight: LogScale,
    pub mean: Vec<f64>,
    pub covariance: Array2<f64>,
    delta: Vec<f64>,
}

impl ExactRiskAccumulator {
    pub fn new(nvar: usize) -> Self {
        Self {
            log_denom: f64::NEG_INFINITY,
            weight: LogScale::EMPTY,
            mean: vec![0.0; nvar],
            covariance: Array2::zeros((nvar, nvar)),
            delta: vec![0.0; nvar],
        }
    }

    pub fn clear(&mut self) {
        self.log_denom = f64::NEG_INFINITY;
        self.weight = LogScale::EMPTY;
        self.mean.fill(0.0);
        self.covariance.fill(0.0);
    }

    pub fn add(&mut self, person: usize, log_weight: f64, covar: &Array2<f64>) {
        self.add_scale(person, LogScale::from_log(log_weight), covar);
    }

    pub fn add_scale(&mut self, person: usize, weight: LogScale, covar: &Array2<f64>) {
        let row = covar.row(person);
        if let Some(slice) = row.to_slice() {
            self.add_scale_slice(weight, slice);
        } else {
            let owned = row.to_vec();
            self.add_scale_slice(weight, &owned);
        }
    }

    pub fn add_scale_slice(&mut self, weight: LogScale, x: &[f64]) {
        if weight.is_zero() {
            return;
        }
        let nvar = self.mean.len();
        if self.weight.is_zero() {
            self.weight = weight;
            self.log_denom = weight.log_value();
            self.mean.copy_from_slice(x);
            self.covariance.fill(0.0);
            return;
        }
        let (total_log_weight, existing_fraction, added_fraction) = self.weight.mix(weight);
        for ((difference, &xv), &mv) in self.delta.iter_mut().zip(x).zip(&self.mean) {
            *difference = xv - mv;
        }
        let cov_slice = self.covariance.as_slice_mut().expect("standard layout");
        for r in 0..nvar {
            let scaled = added_fraction * self.delta[r];
            for c in 0..=r {
                let val = existing_fraction * cov_slice[r * nvar + c]
                    + (existing_fraction * self.delta[c]) * scaled;
                cov_slice[r * nvar + c] = val;
                cov_slice[c * nvar + r] = val;
            }
        }
        if existing_fraction >= added_fraction {
            for (mean, &difference) in self.mean.iter_mut().zip(&self.delta) {
                *mean += added_fraction * difference;
            }
        } else {
            for ((mean, &xv), &difference) in self.mean.iter_mut().zip(x).zip(&self.delta) {
                *mean = xv - existing_fraction * difference;
            }
        }
        self.weight = total_log_weight;
        self.log_denom = self.weight.log_value();
    }

    pub fn merge_parts(&mut self, weight: LogScale, other_mean: &[f64], other_cov: &Array2<f64>) {
        if weight.is_zero() {
            return;
        }
        let nvar = self.mean.len();
        if self.weight.is_zero() {
            self.weight = weight;
            self.log_denom = weight.log_value();
            self.mean.copy_from_slice(other_mean);
            self.covariance.assign(other_cov);
            return;
        }
        let (total_log_weight, a, b) = self.weight.mix(weight);
        for ((diff, &om), &sm) in self.delta.iter_mut().zip(other_mean).zip(&self.mean) {
            *diff = om - sm;
        }
        let cov_slice = self.covariance.as_slice_mut().expect("standard layout");
        let other_slice = other_cov.as_slice().expect("standard layout");
        for r in 0..nvar {
            let bd_r = b * self.delta[r];
            for c in 0..=r {
                let idx = r * nvar + c;
                let val = a * cov_slice[idx] + b * other_slice[idx] + (a * self.delta[c]) * bd_r;
                cov_slice[idx] = val;
                cov_slice[c * nvar + r] = val;
            }
        }
        if a >= b {
            for (sm, &diff) in self.mean.iter_mut().zip(&self.delta) {
                *sm += b * diff;
            }
        } else {
            for ((sm, &om), &diff) in self.mean.iter_mut().zip(other_mean).zip(&self.delta) {
                *sm = om - a * diff;
            }
        }
        self.weight = total_log_weight;
        self.log_denom = self.weight.log_value();
    }
}

/// Linear-weight Welford accumulator for growing exact risk sets when `log_risk` spread <= 256.
/// Avoids `LogScale::mix` (`ln_1p` + extra `exp`) per row while preserving full Welford stability.
pub(crate) struct LinearRiskAccumulator {
    shift: f64,
    weight: f64,
    pub mean: Vec<f64>,
    pub covariance: Array2<f64>,
    delta: Vec<f64>,
}

impl LinearRiskAccumulator {
    pub fn new(nvar: usize, shift: f64) -> Self {
        Self {
            shift,
            weight: 0.0,
            mean: vec![0.0; nvar],
            covariance: Array2::zeros((nvar, nvar)),
            delta: vec![0.0; nvar],
        }
    }

    pub fn log_denom(&self) -> f64 {
        if self.weight == 0.0 {
            f64::NEG_INFINITY
        } else {
            self.shift + self.weight.ln()
        }
    }

    #[inline]
    pub fn add(&mut self, log_weight: f64, x: &[f64]) {
        let w = (log_weight - self.shift).exp();
        if w == 0.0 {
            return;
        }
        let nvar = self.mean.len();
        if self.weight == 0.0 {
            self.weight = w;
            self.mean.copy_from_slice(x);
            return;
        }
        let total = self.weight + w;
        let inv = 1.0 / total;
        let a = self.weight * inv;
        let b = w * inv;
        for ((diff, &xv), &mv) in self.delta.iter_mut().zip(x).zip(&self.mean) {
            *diff = xv - mv;
        }
        let cov_slice = self.covariance.as_slice_mut().expect("standard layout");
        for r in 0..nvar {
            let bd_r = b * self.delta[r];
            for c in 0..=r {
                let val = a * cov_slice[r * nvar + c] + (a * self.delta[c]) * bd_r;
                cov_slice[r * nvar + c] = val;
                cov_slice[c * nvar + r] = val;
            }
        }
        if a >= b {
            for (mv, &diff) in self.mean.iter_mut().zip(&self.delta) {
                *mv += b * diff;
            }
        } else {
            for ((mv, &xv), &diff) in self.mean.iter_mut().zip(x).zip(&self.delta) {
                *mv = xv - a * diff;
            }
        }
        self.weight = total;
    }
}

/// Block size for the additive linear-scale segment tree: 4000 rows fit in 256 leaves (~24 KB,
/// entirely L1d-resident on M4), and leaf toggling uses O(1) pure add/sub when `log_risk` spread
/// is small or pure addition over the 16-row block otherwise.
const ADDITIVE_BLOCK_SIZE: usize = 16;

enum RiskTreeStorage {
    Uninitialized,
    /// Interleaved `(w, wx[0..p], wxx[0..tri])` segment tree in L1-friendly AoS layout.
    /// Zero divisions, zero `exp`/`ln_1p` in internal merges; automatically upgrades to
    /// exact Welford if `E[x^2] - E[x]^2` ever exhibits cancellation at the root.
    Additive {
        shift: f64,
        leaf_base: usize,
        stride: usize,
        anchor: Vec<f64>,
        nodes: Vec<f64>,
        leaf_dirty: Vec<bool>,
        leaf_rebuild: Vec<bool>,
        leaf_pending: Vec<usize>,
        /// Last active state applied into `nodes` per local row, so multiple toggles before
        /// `refresh()` cancel cleanly without double-adding or stray subtractions.
        applied: Vec<bool>,
        /// Precomputed `(log_risk[row] - shift).exp()` per local row.
        row_weights: Vec<f64>,
    },
    Log {
        weights: Vec<LogScale>,
        means: Vec<f64>,
        covariances: Vec<f64>,
    },
}

pub(crate) struct ExactRiskTree {
    first_row: usize,
    nvar: usize,
    tri: usize,
    active: Vec<bool>,
    active_count: usize,
    active_pos_xor: usize,
    leaf_base: usize,
    dirty: Vec<bool>,
    pending: Vec<usize>,
    level_nodes: Vec<usize>,
    next_nodes: Vec<usize>,
    storage: RiskTreeStorage,
    root_weight: LogScale,
    root_mean: Vec<f64>,
    root_cov: Array2<f64>,
    delta: Vec<f64>,
}

impl ExactRiskTree {
    pub fn new(first_row: usize, nrows: usize, nvar: usize) -> Self {
        let leaf_base = nrows.max(1).next_power_of_two();
        let tri = nvar * (nvar + 1) / 2;
        Self {
            first_row,
            nvar,
            tri,
            active: vec![false; nrows],
            active_count: 0,
            active_pos_xor: 0,
            leaf_base,
            dirty: vec![false; nrows],
            pending: Vec::new(),
            level_nodes: Vec::new(),
            next_nodes: Vec::new(),
            storage: RiskTreeStorage::Uninitialized,
            root_weight: LogScale::EMPTY,
            root_mean: vec![0.0; nvar],
            root_cov: Array2::zeros((nvar, nvar)),
            delta: vec![0.0; nvar],
        }
    }

    pub fn len(&self) -> usize {
        self.active_count
    }

    pub fn active_rows(&self) -> impl Iterator<Item = usize> + '_ {
        self.active
            .iter()
            .enumerate()
            .filter_map(|(row, &active)| active.then_some(self.first_row + row))
    }

    pub fn set_active(&mut self, row: usize, active: bool) {
        let position = row - self.first_row;
        debug_assert_ne!(self.active[position], active);
        self.active[position] = active;
        self.active_pos_xor ^= position;
        if active {
            self.active_count += 1;
        } else {
            self.active_count -= 1;
        }
        if !self.dirty[position] {
            self.dirty[position] = true;
            self.pending.push(position);
        }
    }

    pub fn refresh(&mut self, log_risk: &[f64], covar: &Array2<f64>) {
        if matches!(self.storage, RiskTreeStorage::Uninitialized) {
            self.init_from_log_risk(log_risk, covar);
        }
        if self.pending.is_empty() {
            return;
        }
        match &self.storage {
            RiskTreeStorage::Additive { .. } => {
                if !self.refresh_additive(log_risk, covar) {
                    // Root variance showed covariate cancellation (e.g. shifted large x):
                    // rebuild all currently active rows into exact Welford `Log` tree.
                    self.upgrade_additive_to_log(log_risk, covar);
                }
            }
            RiskTreeStorage::Log { .. } => {
                self.refresh_log(|row| LogScale::from_log(log_risk[row]), covar);
            }
            RiskTreeStorage::Uninitialized => unreachable!(),
        }
    }

    fn init_log_storage(&mut self) {
        let nodes = 2 * self.leaf_base;
        self.storage = RiskTreeStorage::Log {
            weights: vec![LogScale::EMPTY; nodes],
            means: vec![0.0; nodes * self.nvar],
            covariances: vec![0.0; nodes * self.tri],
        };
    }

    fn init_from_log_risk(&mut self, log_risk: &[f64], covar: &Array2<f64>) {
        let nrows = self.active.len();
        let nvar = self.nvar;
        let tri = self.tri;
        let linear_bounds = if nrows > 0 {
            let slice = &log_risk[self.first_row..self.first_row + nrows];
            let (low, high) = slice
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                    (lo.min(v), hi.max(v))
                });
            (low.is_finite() && high.is_finite() && high - low <= LINEAR_LOG_SPREAD)
                .then_some((low, high))
        } else {
            None
        };
        let Some((_low, high)) = linear_bounds else {
            self.init_log_storage();
            return;
        };

        // Check if covariates are moderately bounded so additive `(w, wx, wxx)` around the
        // stratum mean cannot overflow `dx * dx`.
        let covar_layout = covar.as_standard_layout();
        let covar_slice = covar_layout.as_slice().expect("standard layout");
        let mut anchor = vec![0.0; nvar];
        if nvar > 0 {
            for pos in 0..nrows {
                let row = self.first_row + pos;
                let xr = &covar_slice[row * nvar..(row + 1) * nvar];
                for (a, &xv) in anchor.iter_mut().zip(xr) {
                    *a += xv;
                }
            }
            let inv_n = 1.0 / nrows as f64;
            for a in &mut anchor {
                *a *= inv_n;
            }
        }
        let mut max_dx = 0.0_f64;
        if nvar > 0 {
            for pos in 0..nrows {
                let row = self.first_row + pos;
                let xr = &covar_slice[row * nvar..(row + 1) * nvar];
                for (&xv, &av) in xr.iter().zip(&anchor) {
                    max_dx = max_dx.max((xv - av).abs());
                }
            }
        }

        if anchor.iter().all(|v| v.is_finite()) && max_dx.is_finite() && max_dx <= 1e6 {
            let blocks = nrows.div_ceil(ADDITIVE_BLOCK_SIZE);
            let leaf_base = blocks.max(1).next_power_of_two();
            let stride = 1 + nvar + tri;
            let row_weights: Vec<f64> = log_risk[self.first_row..self.first_row + nrows]
                .iter()
                .map(|&v| (v - high).exp())
                .collect();
            self.storage = RiskTreeStorage::Additive {
                shift: high,
                leaf_base,
                stride,
                anchor,
                nodes: vec![0.0; 2 * leaf_base * stride],
                leaf_dirty: vec![false; blocks],
                leaf_rebuild: vec![false; blocks],
                leaf_pending: Vec::new(),
                applied: vec![false; nrows],
                row_weights,
            };
        } else {
            self.init_log_storage();
        }
    }

    fn upgrade_additive_to_log(&mut self, log_risk: &[f64], covar: &Array2<f64>) {
        self.init_log_storage();
        self.pending.clear();
        self.dirty.fill(false);
        for pos in 0..self.active.len() {
            if self.active[pos] {
                self.dirty[pos] = true;
                self.pending.push(pos);
            }
        }
        if self.pending.is_empty() {
            self.root_weight = LogScale::EMPTY;
            self.root_mean.fill(0.0);
            self.root_cov.fill(0.0);
        } else {
            self.refresh_log(|row| LogScale::from_log(log_risk[row]), covar);
        }
    }

    fn refresh_additive(&mut self, log_risk: &[f64], covar: &Array2<f64>) -> bool {
        let nvar = self.nvar;
        let first_row = self.first_row;
        let nrows = self.active.len();
        let covar_layout = covar.as_standard_layout();
        let covar_slice = covar_layout.as_slice().expect("standard layout");
        let RiskTreeStorage::Additive {
            shift,
            leaf_base,
            stride,
            anchor,
            nodes,
            leaf_dirty,
            leaf_rebuild,
            leaf_pending,
            applied,
            row_weights,
        } = &mut self.storage
        else {
            unreachable!();
        };
        let shift = *shift;
        let leaf_base = *leaf_base;
        let stride = *stride;

        leaf_pending.clear();
        // Pure-addition updates only: activations add directly in O(1), while any deactivation
        // marks its 16-row leaf block for a pure-addition rebuild (zero subtraction drift and
        // immune to multi-toggle false->true->false / true->false->true sequences).
        for pos in self.pending.drain(..) {
            self.dirty[pos] = false;
            let now = self.active[pos];
            if now == applied[pos] {
                continue;
            }
            applied[pos] = now;
            let block = pos / ADDITIVE_BLOCK_SIZE;
            if !leaf_dirty[block] {
                leaf_dirty[block] = true;
                leaf_rebuild[block] = false;
                leaf_pending.push(block);
            }
            if !now {
                leaf_rebuild[block] = true;
            } else if !leaf_rebuild[block] {
                let node = leaf_base + block;
                let slot = &mut nodes[node * stride..(node + 1) * stride];
                let row = first_row + pos;
                let xr = &covar_slice[row * nvar..(row + 1) * nvar];
                add_row_to_additive_node(slot, row_weights[pos], xr, anchor, nvar);
            }
        }
        for &block in leaf_pending.iter() {
            leaf_dirty[block] = false;
            if leaf_rebuild[block] {
                leaf_rebuild[block] = false;
                let node = leaf_base + block;
                let slot = &mut nodes[node * stride..(node + 1) * stride];
                slot.fill(0.0);
                let start = block * ADDITIVE_BLOCK_SIZE;
                let end = (start + ADDITIVE_BLOCK_SIZE).min(nrows);
                for (pos, &rw) in row_weights.iter().enumerate().take(end).skip(start) {
                    if self.active[pos] {
                        let row = first_row + pos;
                        let xr = &covar_slice[row * nvar..(row + 1) * nvar];
                        add_row_to_additive_node(slot, rw, xr, anchor, nvar);
                    }
                }
            }
        }

        // Propagate dirty leaves to the root.
        self.level_nodes.clear();
        for &block in leaf_pending.iter() {
            self.level_nodes.push(leaf_base + block);
        }
        propagate_dirty_nodes(&mut self.level_nodes, &mut self.next_nodes, 8, |parent| {
            merge_additive_node(nodes, parent, stride);
        });

        if self.active_count == 0 {
            self.root_weight = LogScale::EMPTY;
            self.root_mean.fill(0.0);
            self.root_cov.fill(0.0);
            return true;
        }
        if self.active_count == 1 {
            let row = first_row + self.active_pos_xor;
            self.root_weight = LogScale::from_log(log_risk[row]);
            if nvar > 0 {
                self.root_mean
                    .copy_from_slice(&covar_slice[row * nvar..(row + 1) * nvar]);
                self.root_cov.fill(0.0);
            }
            return true;
        }

        let root = &nodes[stride..2 * stride];
        let w = root[0];
        if !(w > 0.0 && w.is_finite()) {
            return false;
        }
        self.root_weight = LogScale::new(shift, w.ln());
        if nvar == 0 {
            return true;
        }
        let inv_w = 1.0 / w;
        let wx = &root[1..1 + nvar];
        let wxx = &root[1 + nvar..stride];
        for i in 0..nvar {
            let dm = wx[i] * inv_w;
            self.delta[i] = dm;
            self.root_mean[i] = anchor[i] + dm;
        }
        let cov_out = self.root_cov.as_slice_mut().expect("standard layout");
        let mut k = 0;
        for i in 0..nvar {
            let dm_i = self.delta[i];
            for j in 0..=i {
                let s2 = wxx[k] * inv_w;
                let prod = dm_i * self.delta[j];
                let val = s2 - prod;
                if i == j {
                    // Guard against E[dx^2] - E[dx]^2 cancellation when active rows cluster far
                    // from the stratum anchor.
                    if val < 0.0 || (s2 > 0.0 && val < 1e-4 * s2) {
                        return false;
                    }
                }
                cov_out[i * nvar + j] = val;
                cov_out[j * nvar + i] = val;
                k += 1;
            }
        }
        true
    }

    pub fn refresh_scales(&mut self, risk: &[LogScale], covar: &Array2<f64>) {
        if matches!(self.storage, RiskTreeStorage::Uninitialized) {
            self.init_log_storage();
        }
        if self.pending.is_empty() {
            return;
        }
        debug_assert!(matches!(self.storage, RiskTreeStorage::Log { .. }));
        self.refresh_log(|row| risk[row], covar);
    }

    fn refresh_log(&mut self, risk: impl Fn(usize) -> LogScale, covar: &Array2<f64>) {
        let nvar = self.nvar;
        let tri = self.tri;
        let leaf_base = self.leaf_base;
        let first_row = self.first_row;
        let covar_layout = covar.as_standard_layout();
        let covar_slice = covar_layout.as_slice().expect("standard layout");
        let RiskTreeStorage::Log {
            weights,
            means,
            covariances,
        } = &mut self.storage
        else {
            unreachable!();
        };

        self.level_nodes.clear();
        for pos in self.pending.drain(..) {
            self.dirty[pos] = false;
            let node = leaf_base + pos;
            if self.active[pos] {
                let row = first_row + pos;
                let w = risk(row);
                weights[node] = w;
                if nvar > 0 {
                    if w.is_zero() {
                        means[node * nvar..(node + 1) * nvar].fill(0.0);
                    } else {
                        means[node * nvar..(node + 1) * nvar]
                            .copy_from_slice(&covar_slice[row * nvar..(row + 1) * nvar]);
                    }
                    covariances[node * tri..(node + 1) * tri].fill(0.0);
                }
            } else {
                weights[node] = LogScale::EMPTY;
            }
            self.level_nodes.push(node);
        }

        propagate_dirty_nodes(&mut self.level_nodes, &mut self.next_nodes, 4, |parent| {
            merge_log_node(
                parent,
                nvar,
                tri,
                weights,
                means,
                covariances,
                &mut self.delta,
            );
        });

        self.root_weight = weights[1];
        if weights[1].is_zero() {
            self.root_mean.fill(0.0);
            self.root_cov.fill(0.0);
        } else if nvar > 0 {
            self.root_mean.copy_from_slice(&means[nvar..2 * nvar]);
            unpack_lower_tri(&covariances[tri..2 * tri], nvar, &mut self.root_cov);
        }
    }

    pub fn log_denom(&self) -> f64 {
        self.root_weight.log_value()
    }

    pub fn weight(&self) -> LogScale {
        self.root_weight
    }

    pub fn mean(&self) -> &[f64] {
        &self.root_mean
    }

    pub fn covariance(&self) -> ArrayView2<'_, f64> {
        self.root_cov.view()
    }
}

#[inline]
fn add_row_to_additive_node(slot: &mut [f64], w: f64, xr: &[f64], anchor: &[f64], nvar: usize) {
    slot[0] += w;
    match nvar {
        0 => {}
        1 => {
            let d0 = xr[0] - anchor[0];
            let wd0 = w * d0;
            slot[1] += wd0;
            slot[2] += wd0 * d0;
        }
        2 => {
            let d0 = xr[0] - anchor[0];
            let d1 = xr[1] - anchor[1];
            let wd0 = w * d0;
            let wd1 = w * d1;
            slot[1] += wd0;
            slot[2] += wd1;
            slot[3] += wd0 * d0;
            slot[4] += wd1 * d0;
            slot[5] += wd1 * d1;
        }
        _ => {
            for i in 0..nvar {
                slot[1 + i] += w * (xr[i] - anchor[i]);
            }
            let mut k = 1 + nvar;
            for i in 0..nvar {
                let wdi = w * (xr[i] - anchor[i]);
                for j in 0..=i {
                    slot[k] += wdi * (xr[j] - anchor[j]);
                    k += 1;
                }
            }
        }
    }
}

#[inline(always)]
fn merge_additive_node(nodes: &mut [f64], node: usize, stride: usize) {
    let dst_off = node * stride;
    let left_off = 2 * node * stride;
    let right_off = left_off + stride;
    for k in 0..stride {
        nodes[dst_off + k] = nodes[left_off + k] + nodes[right_off + k];
    }
}

#[inline]
fn unpack_lower_tri(tri_vals: &[f64], nvar: usize, dst: &mut Array2<f64>) {
    let out = dst.as_slice_mut().expect("standard layout");
    let mut k = 0;
    for i in 0..nvar {
        for j in 0..=i {
            let val = tri_vals[k];
            out[i * nvar + j] = val;
            out[j * nvar + i] = val;
            k += 1;
        }
    }
}

#[inline(always)]
fn propagate_dirty_nodes(
    level_nodes: &mut Vec<usize>,
    next_nodes: &mut Vec<usize>,
    direct_limit: usize,
    mut merge_parent: impl FnMut(usize),
) {
    if level_nodes.len() <= direct_limit {
        for &leaf in level_nodes.iter() {
            let mut node = leaf;
            while node > 1 {
                node >>= 1;
                merge_parent(node);
            }
        }
        return;
    }
    while !level_nodes.is_empty() {
        next_nodes.clear();
        for &node in level_nodes.iter() {
            if node > 1 {
                next_nodes.push(node >> 1);
            }
        }
        if next_nodes.is_empty() {
            break;
        }
        next_nodes.sort_unstable();
        next_nodes.dedup();
        for &parent in next_nodes.iter() {
            merge_parent(parent);
        }
        std::mem::swap(level_nodes, next_nodes);
    }
}

#[inline]
fn merge_log_node(
    node: usize,
    nvar: usize,
    tri: usize,
    weights: &mut [LogScale],
    means: &mut [f64],
    covariances: &mut [f64],
    delta: &mut [f64],
) {
    let left = 2 * node;
    let right = left + 1;
    let wl = weights[left];
    let wr = weights[right];
    if wl.is_zero() || wr.is_zero() {
        let source = if wl.is_zero() { right } else { left };
        weights[node] = weights[source];
        if !weights[source].is_zero() && nvar > 0 {
            means.copy_within(source * nvar..(source + 1) * nvar, node * nvar);
            covariances.copy_within(source * tri..(source + 1) * tri, node * tri);
        }
        return;
    }
    let (total, a, b) = wl.mix(wr);
    weights[node] = total;
    if nvar == 0 {
        return;
    }
    let lm = left * nvar;
    let rm = right * nvar;
    let nm = node * nvar;
    let lc = left * tri;
    let rc = right * tri;
    let nc = node * tri;
    for i in 0..nvar {
        let d = means[rm + i] - means[lm + i];
        delta[i] = d;
        means[nm + i] = if a >= b {
            means[lm + i] + b * d
        } else {
            means[rm + i] - a * d
        };
    }
    let mut k = 0;
    for (i, &d_i) in delta.iter().enumerate().take(nvar) {
        let bd_i = b * d_i;
        for &d_j in &delta[..=i] {
            covariances[nc + k] =
                a * covariances[lc + k] + b * covariances[rc + k] + (a * d_j) * bd_i;
            k += 1;
        }
    }
}

fn log_weighted_mix(lhs: f64, rhs: f64) -> (f64, f64, f64) {
    if lhs == f64::NEG_INFINITY {
        return (rhs, 0.0, 1.0);
    }
    if rhs == f64::NEG_INFINITY {
        return (lhs, 1.0, 0.0);
    }
    let ratio = (-(lhs - rhs).abs()).exp();
    let total = lhs.max(rhs) + ratio.ln_1p();
    let smaller = ratio / (1.0 + ratio);
    let larger = 1.0 / (1.0 + ratio);
    if lhs >= rhs {
        (total, larger, smaller)
    } else {
        (total, smaller, larger)
    }
}

const LINEAR_LOG_SPREAD: f64 = 256.0;
const LINEAR_DENOM_LIMIT: f64 = f64::from_bits((1023 + 256) << 52);

pub(crate) fn exact_tied_moments(
    risk_indices: &[usize],
    deaths: usize,
    log_risk: &[f64],
    covar: &Array2<f64>,
) -> ExactTiedMoments {
    debug_assert!(deaths <= risk_indices.len());
    let (low, high) = risk_indices.iter().fold(
        (f64::INFINITY, f64::NEG_INFINITY),
        |(low, high), &person| (low.min(log_risk[person]), high.max(log_risk[person])),
    );
    if risk_indices.is_empty() || high - low > LINEAR_LOG_SPREAD || (high - low).is_nan() {
        log_space_tied_moments(risk_indices, deaths, log_risk, covar)
    } else if deaths > risk_indices.len() / 2 {
        linear_tied_moments::<true>(risk_indices, deaths, log_risk, covar, low)
    } else {
        linear_tied_moments::<false>(risk_indices, deaths, log_risk, covar, high)
    }
}

fn binary_exponent(value: f64) -> i32 {
    ((value.to_bits() >> 52) & 0x7ff) as i32 - 1023
}

fn power_of_two(exponent: i32) -> f64 {
    f64::from_bits(((1023 + exponent) as u64) << 52)
}

fn linear_tied_moments<const COMPLEMENTARY: bool>(
    risk_indices: &[usize],
    deaths: usize,
    log_risk: &[f64],
    covar: &Array2<f64>,
    log_shift: f64,
) -> ExactTiedMoments {
    let nvar = covar.ncols();
    let rows = covar.as_standard_layout();
    let rows = rows.as_slice().expect("standard layout");
    let subset_size = if COMPLEMENTARY {
        risk_indices.len() - deaths
    } else {
        deaths
    };
    let mut sums = LinearSubsetSums::<COMPLEMENTARY>::new(subset_size, nvar, log_shift);
    for &person in risk_indices {
        sums.add(log_risk[person], &rows[person * nvar..(person + 1) * nvar]);
    }
    sums.moments(subset_size, deaths)
}

pub(crate) type ExactTiedSweep = LinearSubsetSums<false>;

pub(crate) struct LinearSubsetSums<const COMPLEMENTARY: bool> {
    nvar: usize,
    log_shift: f64,
    seen: usize,
    total_log_risk: f64,
    denoms: Vec<f64>,
    ratios: Vec<f64>,
    exponents: Vec<i64>,
    means: Vec<f64>,
    covariances: Vec<f64>,
    delta: Vec<f64>,
}

impl<const COMPLEMENTARY: bool> LinearSubsetSums<COMPLEMENTARY> {
    pub fn new(levels: usize, nvar: usize, log_shift: f64) -> Self {
        let states = levels + 1;
        let mut denoms = vec![0.0; states];
        denoms[0] = 1.0;
        Self {
            nvar,
            log_shift,
            seen: 0,
            total_log_risk: 0.0,
            denoms,
            ratios: vec![1.0; states],
            exponents: vec![0; states],
            means: vec![0.0; states * nvar],
            covariances: vec![0.0; states * nvar * nvar],
            delta: vec![0.0; nvar],
        }
    }

    pub fn levels(&self) -> usize {
        self.denoms.len() - 1
    }

    #[allow(clippy::needless_range_loop)]
    pub fn add(&mut self, log_risk: f64, x: &[f64]) {
        let nvar = self.nvar;
        let square = nvar * nvar;
        let states = self.denoms.len();
        let centered = log_risk - self.log_shift;
        let weight = if COMPLEMENTARY {
            self.total_log_risk += centered;
            (-centered).exp()
        } else {
            centered.exp()
        };
        let max_size = (states - 1).min(self.seen + 1);
        self.seen += 1;
        let delta = &mut self.delta;
        for size in (1..=max_size).rev() {
            if self.denoms[size] == 0.0 {
                self.exponents[size] = self.exponents[size - 1];
                self.ratios[size] = 1.0;
            }
            let added = weight * self.denoms[size - 1] * self.ratios[size];
            let total = self.denoms[size] + added;
            let inverse = 1.0 / total;
            let existing_fraction = self.denoms[size] * inverse;
            let added_fraction = added * inverse;

            let (lower_means, upper_means) = self.means.split_at_mut(size * nvar);
            let previous_mean = &lower_means[(size - 1) * nvar..];
            let current_mean = &mut upper_means[..nvar];
            for variable in 0..nvar {
                let (existing, added) = if COMPLEMENTARY {
                    (
                        current_mean[variable] + x[variable],
                        previous_mean[variable],
                    )
                } else {
                    (
                        current_mean[variable],
                        previous_mean[variable] + x[variable],
                    )
                };
                delta[variable] = added - existing;
            }

            let (lower, upper) = self.covariances.split_at_mut(size * square);
            let previous = &lower[(size - 1) * square..];
            let current = &mut upper[..square];
            for row in 0..nvar {
                let scaled = existing_fraction * added_fraction * delta[row];
                for column in 0..=row {
                    let cell = row * nvar + column;
                    current[cell] = existing_fraction * current[cell]
                        + added_fraction * previous[cell]
                        + scaled * delta[column];
                }
            }

            if existing_fraction >= added_fraction {
                for variable in 0..nvar {
                    let existing = if COMPLEMENTARY {
                        current_mean[variable] + x[variable]
                    } else {
                        current_mean[variable]
                    };
                    current_mean[variable] = existing + added_fraction * delta[variable];
                }
            } else {
                for variable in 0..nvar {
                    let added = if COMPLEMENTARY {
                        previous_mean[variable]
                    } else {
                        previous_mean[variable] + x[variable]
                    };
                    current_mean[variable] = added - existing_fraction * delta[variable];
                }
            }

            self.denoms[size] = total;
            if !(1.0..=LINEAR_DENOM_LIMIT).contains(&total) {
                let exponent = binary_exponent(total);
                let scale = power_of_two(-exponent);
                self.denoms[size] *= scale;
                self.exponents[size] += i64::from(exponent);
                self.ratios[size] *= scale;
                if size + 1 < states {
                    self.ratios[size + 1] *= power_of_two(exponent);
                }
            }
        }
        if COMPLEMENTARY {
            for (mean, &value) in self.means[..nvar].iter_mut().zip(x) {
                *mean += value;
            }
        }
    }

    pub fn moments(&self, size: usize, deaths: usize) -> ExactTiedMoments {
        let nvar = self.nvar;
        let square = nvar * nvar;
        let covariances = &self.covariances[size * square..(size + 1) * square];
        let mut covariance = Array2::zeros((nvar, nvar));
        for row in 0..nvar {
            for column in 0..=row {
                let value = covariances[row * nvar + column];
                covariance[(row, column)] = value;
                covariance[(column, row)] = value;
            }
        }
        ExactTiedMoments {
            log_denom: self.denoms[size].ln()
                + self.exponents[size] as f64 * std::f64::consts::LN_2
                + self.total_log_risk
                + deaths as f64 * self.log_shift,
            mean: self.means[size * nvar..(size + 1) * nvar].to_vec(),
            covariance,
        }
    }
}

pub(crate) fn linear_sweep_shift(log_risk: &[f64]) -> Option<f64> {
    let (low, high) = log_risk
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &value| {
            (low.min(value), high.max(value))
        });
    (!log_risk.is_empty() && high - low <= LINEAR_LOG_SPREAD).then_some(high)
}

pub(crate) fn sweep_levels(stratum_rows: usize, tied: &mut [(usize, usize)]) -> usize {
    tied.sort_unstable_by_key(|&(deaths, _)| std::cmp::Reverse(deaths));
    let separate = |deaths: usize, nrisk: usize| (nrisk * deaths) as f64;
    let mut larger = 0.0;
    let (mut best_levels, mut best_cost) = (0, f64::INFINITY);
    let mut index = 0;
    while index < tied.len() {
        let levels = tied[index].0;
        let cost = (stratum_rows * levels) as f64 + larger;
        if cost < best_cost {
            (best_levels, best_cost) = (levels, cost);
        }
        while index < tied.len() && tied[index].0 == levels {
            larger += separate(tied[index].0, tied[index].1);
            index += 1;
        }
    }
    if larger <= best_cost { 0 } else { best_levels }
}

fn log_space_tied_moments(
    risk_indices: &[usize],
    deaths: usize,
    log_risk: &[f64],
    covar: &Array2<f64>,
) -> ExactTiedMoments {
    let nvar = covar.ncols();
    let complementary = deaths > risk_indices.len() / 2;
    let log_shift = if complementary {
        log_risk[risk_indices[0]]
    } else {
        0.0
    };
    let subset_size = if complementary {
        risk_indices.len() - deaths
    } else {
        deaths
    };
    let states = subset_size + 1;
    let mut log_denoms = vec![f64::NEG_INFINITY; states];
    let mut means = vec![0.0; states * nvar];
    let mut covariances = vec![0.0; states * nvar * nvar];
    let mut delta = vec![0.0; nvar];
    let mut total_log_risk = 0.0;
    log_denoms[0] = 0.0;

    for (seen, &person) in risk_indices.iter().enumerate() {
        let log_weight = if complementary {
            let centered = log_risk[person] - log_shift;
            total_log_risk += centered;
            -centered
        } else {
            log_risk[person]
        };
        let max_size = subset_size.min(seen + 1);
        for size in (1..=max_size).rev() {
            let added_log_weight = log_denoms[size - 1] + log_weight;
            if added_log_weight == f64::NEG_INFINITY {
                continue;
            }

            let existing_log_weight = log_denoms[size];
            let (total_log_weight, existing_fraction, added_fraction) =
                log_weighted_mix(existing_log_weight, added_log_weight);
            let current_mean_offset = size * nvar;
            let previous_mean_offset = (size - 1) * nvar;

            for variable in 0..nvar {
                let x = covar[(person, variable)];
                let existing =
                    means[current_mean_offset + variable] + if complementary { x } else { 0.0 };
                let added =
                    means[previous_mean_offset + variable] + if complementary { 0.0 } else { x };
                delta[variable] = added - existing;
            }

            let current_covariance_offset = size * nvar * nvar;
            let previous_covariance_offset = (size - 1) * nvar * nvar;
            for row in 0..nvar {
                for column in 0..nvar {
                    let current = current_covariance_offset + row * nvar + column;
                    let previous = previous_covariance_offset + row * nvar + column;
                    covariances[current] = existing_fraction * covariances[current]
                        + added_fraction * covariances[previous]
                        + existing_fraction * added_fraction * delta[row] * delta[column];
                }
            }
            for variable in 0..nvar {
                let x = covar[(person, variable)];
                means[current_mean_offset + variable] = if existing_fraction >= added_fraction {
                    means[current_mean_offset + variable]
                        + if complementary { x } else { 0.0 }
                        + added_fraction * delta[variable]
                } else {
                    means[previous_mean_offset + variable] + if complementary { 0.0 } else { x }
                        - existing_fraction * delta[variable]
                };
            }
            log_denoms[size] = total_log_weight;
        }
        if complementary {
            for variable in 0..nvar {
                means[variable] += covar[(person, variable)];
            }
        }
    }

    let mean_offset = subset_size * nvar;
    let covariance_offset = subset_size * nvar * nvar;
    let mut covariance = Array2::zeros((nvar, nvar));
    for row in 0..nvar {
        for column in 0..nvar {
            covariance[(row, column)] = covariances[covariance_offset + row * nvar + column];
        }
    }

    ExactTiedMoments {
        log_denom: log_denoms[subset_size] + total_log_risk + deaths as f64 * log_shift,
        mean: means[mean_offset..mean_offset + nvar].to_vec(),
        covariance,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() < tolerance,
            "expected {expected:.16e}, got {actual:.16e}"
        );
    }

    #[test]
    fn moments_match_hand_computed_two_death_set() {
        let covar = Array2::from_shape_vec((3, 2), vec![1.0, 0.0, 0.0, 2.0, 3.0, 4.0]).unwrap();
        let log_risk = [2.0_f64.ln(), 3.0_f64.ln(), 5.0_f64.ln()];

        let moments = exact_tied_moments(&[0, 1, 2], 2, &log_risk, &covar);

        assert_close(moments.log_denom, 31.0_f64.ln(), 1e-14);
        assert_close(moments.mean[0], 91.0 / 31.0, 1e-14);
        assert_close(moments.mean[1], 142.0 / 31.0, 1e-14);
        assert_close(
            moments.covariance[(0, 0)],
            301.0 / 31.0 - (91.0 / 31.0_f64).powi(2),
            1e-14,
        );
        assert_close(
            moments.covariance[(1, 0)],
            442.0 / 31.0 - 91.0 * 142.0 / 31.0_f64.powi(2),
            1e-14,
        );
        assert_close(
            moments.covariance[(1, 1)],
            724.0 / 31.0 - (142.0 / 31.0_f64).powi(2),
            1e-14,
        );
    }

    #[test]
    fn log_weight_shift_changes_only_the_denominator() {
        let covar = Array2::from_shape_vec((4, 1), vec![-1.0, 0.5, 2.0, 4.0]).unwrap();
        let base_logs = vec![-2.0, -0.5, 0.25, 1.5];
        let shifted_logs: Vec<f64> = base_logs.iter().map(|value| value + 1_000.0).collect();

        let base = exact_tied_moments(&[0, 1, 2, 3], 2, &base_logs, &covar);
        let shifted = exact_tied_moments(&[0, 1, 2, 3], 2, &shifted_logs, &covar);

        assert_close(shifted.log_denom - base.log_denom, 2_000.0, 1e-12);
        assert_close(shifted.mean[0], base.mean[0], 1e-12);
        assert_close(shifted.covariance[(0, 0)], base.covariance[(0, 0)], 1e-12);
    }

    #[test]
    fn singleton_accumulator_matches_dynamic_programming() {
        let covar = Array2::from_shape_vec((4, 2), vec![-1.0, 0.25, 0.5, 2.0, 2.0, -0.5, 4.0, 1.5])
            .unwrap();
        let log_risk = vec![998.0, 999.5, 1_000.25, 1_001.5];
        let expected = exact_tied_moments(&[0, 1, 2, 3], 1, &log_risk, &covar);
        let mut actual = ExactRiskAccumulator::new(2);
        for (person, &log_weight) in log_risk.iter().enumerate() {
            actual.add(person, log_weight, &covar);
        }

        assert_close(actual.log_denom, expected.log_denom, 1e-12);
        for variable in 0..2 {
            assert_close(actual.mean[variable], expected.mean[variable], 1e-12);
            for other in 0..2 {
                assert_close(
                    actual.covariance[(variable, other)],
                    expected.covariance[(variable, other)],
                    1e-12,
                );
            }
        }
    }

    #[test]
    fn running_sweep_matches_each_growing_risk_set() {
        let n = 40;
        let covar = Array2::from_shape_fn((n, 2), |(row, column)| {
            ((row * 7 + column * 3) % 11) as f64 / 4.0 - 1.0
        });
        let log_risk: Vec<f64> = (0..n)
            .map(|row| ((row * 5) % 13) as f64 / 3.0 - 2.0)
            .collect();
        let order: Vec<usize> = (0..n).rev().collect();
        let mut sweep = ExactTiedSweep::new(6, 2, 3.0);
        for (seen, &person) in order.iter().enumerate() {
            sweep.add(log_risk[person], covar.row(person).as_slice().unwrap());
            let nrisk = seen + 1;
            for deaths in 2..=6.min(nrisk / 2) {
                let actual = sweep.moments(deaths, deaths);
                let expected = exact_tied_moments(&order[..nrisk], deaths, &log_risk, &covar);
                assert_close(actual.log_denom, expected.log_denom, 1e-11);
                for i in 0..2 {
                    assert_close(actual.mean[i], expected.mean[i], 1e-12);
                    for j in 0..2 {
                        assert_close(
                            actual.covariance[(i, j)],
                            expected.covariance[(i, j)],
                            1e-12,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn running_sweep_rescales_large_risk_sets() {
        let n = 3_000;
        let covar = Array2::from_shape_fn((n, 1), |(row, _)| if row % 2 == 0 { -1.0 } else { 1.0 });
        let mut sweep = ExactTiedSweep::new(400, 1, 0.0);
        for row in 0..n {
            sweep.add(0.0, covar.row(row).as_slice().unwrap());
        }
        let moments = sweep.moments(400, 400);
        let log_binomial: f64 = (0..400)
            .map(|k| ((n - k) as f64).ln() - ((k + 1) as f64).ln())
            .sum();
        assert_close(moments.log_denom, log_binomial, 1e-9);
        assert_close(moments.mean[0], 0.0, 1e-10);
        let variance = 400.0 * (n - 400) as f64 / (n - 1) as f64;
        assert_close(moments.covariance[(0, 0)], variance, 1e-8);
    }

    #[test]
    fn sweep_levels_balance_the_sweep_against_separate_ties() {
        assert_eq!(sweep_levels(1_000, &mut []), 0);
        assert_eq!(sweep_levels(1_000, &mut [(3, 900), (5, 800), (2, 700)]), 5);
        assert_eq!(
            sweep_levels(1_000, &mut [(3, 900), (2, 800), (300, 600)]),
            3
        );
        assert_eq!(sweep_levels(1_000, &mut [(2, 4)]), 0);
    }

    #[test]
    fn selecting_the_entire_risk_set_has_zero_covariance() {
        let covar = Array2::from_shape_vec((3, 1), vec![0.2, 1.5, -0.4]).unwrap();
        let log_risk = vec![700.0, -700.0, 0.0];

        let moments = exact_tied_moments(&[0, 1, 2], 3, &log_risk, &covar);

        assert_close(moments.log_denom, 0.0, 1e-12);
        assert_close(moments.mean[0], 1.3, 1e-12);
        assert_eq!(moments.covariance[(0, 0)], 0.0);
    }

    #[test]
    fn large_balanced_tie_remains_finite() {
        let n = 1_050;
        let deaths = n / 2;
        let covar =
            Array2::from_shape_vec((n, 1), (0..n).map(|idx| (idx % 2) as f64).collect()).unwrap();
        let log_risk = vec![0.0; n];

        let moments = exact_tied_moments(&(0..n).collect::<Vec<_>>(), deaths, &log_risk, &covar);

        assert!(moments.log_denom.is_finite());
        assert!(moments.mean[0].is_finite());
        assert!(moments.covariance[(0, 0)].is_finite());
        assert!(moments.covariance[(0, 0)] > 0.0);
    }

    fn enumerated_moments(
        risk_indices: &[usize],
        deaths: usize,
        log_risk: &[f64],
        covar: &Array2<f64>,
    ) -> ExactTiedMoments {
        let nvar = covar.ncols();
        let subsets: Vec<(f64, Vec<f64>)> = (0u32..1 << risk_indices.len())
            .filter(|mask| mask.count_ones() as usize == deaths)
            .map(|mask| {
                let mut log_weight = 0.0;
                let mut x = vec![0.0; nvar];
                for (i, &row) in risk_indices.iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        log_weight += log_risk[row];
                        for (j, value) in x.iter_mut().enumerate() {
                            *value += covar[(row, j)];
                        }
                    }
                }
                (log_weight, x)
            })
            .collect();
        let shift = subsets
            .iter()
            .map(|(log_weight, _)| *log_weight)
            .fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = subsets
            .iter()
            .map(|(log_weight, _)| (log_weight - shift).exp())
            .sum();
        let mut mean = vec![0.0; nvar];
        for (log_weight, x) in &subsets {
            let weight = (log_weight - shift).exp() / total;
            for (j, value) in mean.iter_mut().enumerate() {
                *value += weight * x[j];
            }
        }
        let mut covariance = Array2::zeros((nvar, nvar));
        for (log_weight, x) in &subsets {
            let weight = (log_weight - shift).exp() / total;
            for i in 0..nvar {
                for j in 0..nvar {
                    covariance[(i, j)] += weight * (x[i] - mean[i]) * (x[j] - mean[j]);
                }
            }
        }
        ExactTiedMoments {
            log_denom: shift + total.ln(),
            mean,
            covariance,
        }
    }

    #[test]
    fn all_subset_sizes_match_exhaustive_weighted_enumeration() {
        let covar = Array2::from_shape_vec(
            (7, 2),
            vec![
                -1.0, 0.25, 0.5, 2.0, 2.0, -0.5, 4.0, 1.5, 0.25, -2.0, 0.75, 3.0, -0.5, 0.0,
            ],
        )
        .unwrap();
        let risk_indices = [6, 0, 4, 2, 5];
        for shift in [-1_000.0, 0.0, 1_000.0] {
            let log_risk: Vec<f64> = [-2.0, -0.5, 0.25, 1.5, 3.0, -1.25, 0.75]
                .iter()
                .map(|weight| weight + shift)
                .collect();
            for deaths in 0..=risk_indices.len() {
                let actual = exact_tied_moments(&risk_indices, deaths, &log_risk, &covar);
                let expected = enumerated_moments(&risk_indices, deaths, &log_risk, &covar);
                assert_close(actual.log_denom, expected.log_denom, 1e-11);
                for i in 0..2 {
                    assert_close(actual.mean[i], expected.mean[i], 1e-11);
                    for j in 0..2 {
                        assert_close(
                            actual.covariance[(i, j)],
                            expected.covariance[(i, j)],
                            1e-11,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn complementary_moments_keep_tiny_covariance_across_orders_and_log_shifts() {
        let covar = Array2::from_shape_vec(
            (5, 2),
            vec![-1.0, 0.25, 0.5, 2.0, 2.0, -0.5, 0.25, -2.0, 0.75, 3.0],
        )
        .unwrap();
        for shift in [-10_000.0, 0.0, 10_000.0] {
            let log_risk: Vec<f64> = [-40.0, 0.0, 40.0, 1.0, -1.0]
                .iter()
                .map(|value| value + shift)
                .collect();
            let expected = enumerated_moments(&[0, 1, 2, 3, 4], 4, &log_risk, &covar);
            for rows in [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [2, 4, 0, 3, 1]] {
                let actual = exact_tied_moments(&rows, 4, &log_risk, &covar);
                assert_close(actual.log_denom, expected.log_denom, 1e-10);
                for i in 0..2 {
                    assert_close(actual.mean[i], expected.mean[i], 1e-12);
                    for j in 0..2 {
                        let reference = expected.covariance[(i, j)];
                        assert_close(
                            actual.covariance[(i, j)],
                            reference,
                            reference.abs() * 1e-12,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn singleton_moments_keep_small_probability_when_the_dominant_row_arrives_last() {
        let covar = Array2::from_shape_vec((2, 1), vec![0.0, 1.0]).unwrap();
        let log_risk = [0.0, 40.0];
        let minority_probability = (-40.0_f64).exp();
        let expected = minority_probability / (1.0 + minority_probability).powi(2);
        let mut moments = ExactRiskAccumulator::new(1);
        moments.add(0, log_risk[0], &covar);
        moments.add(1, log_risk[1], &covar);
        assert_close(moments.covariance[(0, 0)], expected, expected * 1e-12);
        let tied = exact_tied_moments(&[0, 1], 1, &log_risk, &covar);
        assert_close(tied.covariance[(0, 0)], expected, expected * 1e-12);
    }

    #[test]
    fn dominant_probability_preserves_mean_across_large_covariate_contrasts() {
        let mut covar = Array2::zeros((17, 1));
        covar[(0, 0)] = 1e20;
        covar[(16, 0)] = 2.0;
        for shift in [-1_000.0, 0.0, 1_000.0] {
            let mut log_risk = vec![shift; 17];
            log_risk[0] -= 100.0;
            let expected = enumerated_moments(&[0, 16], 1, &log_risk, &covar);
            assert_eq!(expected.mean[0], 2.0);
            for rows in [[0, 16], [16, 0]] {
                let mut accumulator = ExactRiskAccumulator::new(1);
                for row in rows {
                    accumulator.add(row, log_risk[row], &covar);
                }
                assert_close(accumulator.mean[0], expected.mean[0], 1e-12);
                assert_close(
                    accumulator.covariance[(0, 0)],
                    expected.covariance[(0, 0)],
                    expected.covariance[(0, 0)] * 1e-12,
                );
                let tied = exact_tied_moments(&rows, 1, &log_risk, &covar);
                assert_close(tied.mean[0], expected.mean[0], 1e-12);
                assert_close(
                    tied.covariance[(0, 0)],
                    expected.covariance[(0, 0)],
                    expected.covariance[(0, 0)] * 1e-12,
                );
            }
            let mut tree = ExactRiskTree::new(0, 17, 1);
            tree.set_active(0, true);
            tree.set_active(16, true);
            tree.refresh(&log_risk, &covar);
            assert_close(tree.mean()[0], expected.mean[0], 1e-12);
            assert_close(
                tree.covariance()[(0, 0)],
                expected.covariance[(0, 0)],
                expected.covariance[(0, 0)] * 1e-12,
            );
        }
    }

    #[test]
    fn complementary_mean_preserves_selected_rows_when_excluded_covariates_are_large() {
        let covar = Array2::from_shape_vec((3, 1), vec![1e20, 2.0, 3.0]).unwrap();
        for shift in [-1_000.0, 0.0, 1_000.0] {
            let log_risk = [shift - 100.0, shift, shift];
            let expected = enumerated_moments(&[0, 1, 2], 2, &log_risk, &covar);
            assert_eq!(expected.mean[0], 5.0);
            for rows in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                let actual = exact_tied_moments(&rows, 2, &log_risk, &covar);
                assert_close(actual.log_denom, expected.log_denom, 1e-11);
                assert_close(actual.mean[0], expected.mean[0], 1e-12);
                assert_close(
                    actual.covariance[(0, 0)],
                    expected.covariance[(0, 0)],
                    expected.covariance[(0, 0)] * 1e-12,
                );
            }
        }
    }

    #[test]
    fn nearly_complete_large_tie_matches_uniform_subset_moments() {
        let n = 10_000;
        let covar = Array2::from_shape_fn((n, 2), |(row, column)| match column {
            0 => {
                if row % 2 == 0 {
                    -1.0
                } else {
                    1.0
                }
            }
            _ => (row % 5) as f64 - 2.0,
        });
        let moments = exact_tied_moments(&(0..n).collect::<Vec<_>>(), n - 1, &vec![0.0; n], &covar);
        assert_close(moments.log_denom, (n as f64).ln(), 1e-11);
        assert_close(moments.mean[0], 0.0, 1e-11);
        assert_close(moments.mean[1], 0.0, 1e-11);
        assert_close(moments.covariance[(0, 0)], 1.0, 1e-11);
        assert_close(moments.covariance[(1, 1)], 2.0, 1e-11);
        assert_close(moments.covariance[(0, 1)], 0.0, 1e-11);
        assert_close(
            moments.covariance[(0, 1)],
            moments.covariance[(1, 0)],
            1e-11,
        );
    }

    #[test]
    fn blocked_tree_preserves_survivors_when_a_dominant_other_block_leaves() {
        let n = 66;
        let mut covar = Array2::zeros((n, 2));
        for (row, values) in [
            (0, [100.0, -50.0]),
            (17, [0.0, 0.0]),
            (34, [1.0, 0.0]),
            (65, [-1.0, 1.0]),
        ] {
            for column in 0..2 {
                covar[(row, column)] = values[column];
            }
        }
        for shift in [-1_000.0, 0.0, 1_000.0] {
            let log_risk: Vec<f64> = (0..n).map(|row| covar[(row, 0)] + shift).collect();
            let mut tree = ExactRiskTree::new(0, n, 2);
            for row in [0, 17, 34, 65] {
                tree.set_active(row, true);
            }
            tree.refresh(&log_risk, &covar);
            let expected = enumerated_moments(&[0, 17, 34, 65], 1, &log_risk, &covar);
            for i in 0..2 {
                for j in 0..2 {
                    let reference = expected.covariance[(i, j)];
                    assert_close(
                        tree.covariance()[(i, j)],
                        reference,
                        reference.abs() * 1e-12,
                    );
                }
            }
            tree.set_active(0, false);
            tree.refresh(&log_risk, &covar);
            let expected = enumerated_moments(&[17, 34, 65], 1, &log_risk, &covar);
            assert_eq!(tree.len(), 3);
            assert_eq!(tree.active_rows().collect::<Vec<_>>(), vec![17, 34, 65]);
            assert_close(tree.log_denom(), expected.log_denom, 1e-11);
            for i in 0..2 {
                assert_close(tree.mean()[i], expected.mean[i], 1e-11);
                for j in 0..2 {
                    assert_close(
                        tree.covariance()[(i, j)],
                        expected.covariance[(i, j)],
                        1e-11,
                    );
                }
            }
            for row in [17, 34, 65] {
                tree.set_active(row, false);
            }
            tree.set_active(17, true);
            tree.set_active(17, false);
            tree.refresh(&log_risk, &covar);
            assert_eq!(tree.len(), 0);
            assert_eq!(tree.log_denom(), f64::NEG_INFINITY);
            assert!(tree.mean().iter().all(|&value| value == 0.0));
            assert!(tree.covariance().iter().all(|&value| value == 0.0));
            tree.set_active(65, true);
            tree.refresh(&log_risk, &covar);
            assert_eq!(tree.len(), 1);
            assert_eq!(tree.log_denom(), log_risk[65]);
            assert_eq!(tree.mean(), &[-1.0, 1.0]);
            assert!(tree.covariance().iter().all(|&value| value == 0.0));
        }
    }

    #[test]
    fn blocked_tree_retains_scalar_denominators_for_zero_column_models() {
        let covar = Array2::zeros((40, 0));
        let log_risk = vec![1_000.0; 40];
        let mut tree = ExactRiskTree::new(0, 40, 0);
        for row in 0..40 {
            tree.set_active(row, true);
        }
        tree.refresh(&log_risk, &covar);
        assert_close(tree.log_denom(), 1_000.0 + 40.0_f64.ln(), 1e-11);
        assert!(tree.mean().is_empty());
        assert_eq!(tree.covariance().dim(), (0, 0));
    }

    #[test]
    fn paired_risk_moments_keep_weights_and_multiplicity_at_large_origins() {
        let covar = Array2::from_shape_vec((3, 1), vec![0.0, 1.0, 4.0]).unwrap();
        for origin in [-1e308, -1e16, 1e16, 1e308] {
            let risk = [
                LogScale::new(origin, 0.0),
                LogScale::new(origin, 3.0_f64.ln()),
                LogScale::new(origin, 2.0_f64.ln()),
            ];
            let expected_mean = 11.0 / 6.0;
            let expected_variance = 35.0 / 6.0 - expected_mean * expected_mean;
            for order in [[0, 1, 2], [2, 1, 0], [1, 0, 2]] {
                let mut accumulator = ExactRiskAccumulator::new(1);
                for row in order {
                    accumulator.add_scale(row, risk[row], &covar);
                }
                assert_close(accumulator.weight.log_mass, 6.0_f64.ln(), 1e-14);
                assert_close(accumulator.mean[0], expected_mean, 1e-14);
                assert_close(accumulator.covariance[(0, 0)], expected_variance, 1e-14);
            }
        }
    }

    #[test]
    fn exact_paired_subsets_keep_small_contributions_with_huge_common_origins() {
        let covar = Array2::from_shape_vec(
            (5, 2),
            vec![0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 3.0, -1.0, -1.0, 2.0],
        )
        .unwrap();
        let small = [0.1, -0.3, 0.7, 0.2, -0.1];
        let rows = [0, 1, 2, 3, 4];
        for deaths in 1..=5 {
            let expected = exact_tied_moments(&rows, deaths, &small, &covar);
            for origin in [-1e308, -1e16, 1e16, 1e308] {
                let risks = small.map(|value| LogScale::new(origin, value));
                let actual = exact_tied_moments_scales(&rows, deaths, &risks, &covar);
                let expected_ll = small[..deaths].iter().sum::<f64>() - expected.log_denom;
                assert_close(actual.log_likelihood(&risks[..deaths]), expected_ll, 1e-13);
                for row in 0..2 {
                    assert_close(actual.mean[row], expected.mean[row], 1e-13);
                    for column in 0..2 {
                        assert_close(
                            actual.covariance[(row, column)],
                            expected.covariance[(row, column)],
                            1e-13,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exact_paired_subsets_preserve_ties_across_opposite_extreme_origins() {
        // The two high-risk rows must be selected. One of three low-risk rows
        // is then selected with probabilities 1/6, 2/6, and 3/6.
        let covar = Array2::from_shape_vec((5, 1), vec![1.0, 2.0, 0.0, 1.0, 4.0]).unwrap();
        let expected_mean: f64 = 3.0 + 14.0 / 6.0;
        let expected_variance: f64 = 50.0 / 6.0 - (14.0_f64 / 6.0).powi(2);
        for origin in [1e16, 1e308] {
            let risks = [
                LogScale::new(origin, 0.1),
                LogScale::new(origin, 0.2),
                LogScale::new(-origin, 0.0),
                LogScale::new(-origin, 2.0_f64.ln()),
                LogScale::new(-origin, 3.0_f64.ln()),
            ];
            for rows in [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0]] {
                let moments = exact_tied_moments_scales(&rows, 3, &risks, &covar);
                assert_close(moments.mean[0], expected_mean, 1e-13);
                assert_close(moments.covariance[(0, 0)], expected_variance, 1e-13);
                for (row, probability) in [(2, 1.0 / 6.0), (3, 2.0 / 6.0), (4, 0.5)] {
                    assert_close(
                        moments
                            .log_likelihood(&[risks[0], risks[row], risks[1]])
                            .exp(),
                        probability,
                        1e-14,
                    );
                }
            }
        }
    }

    #[test]
    fn paired_risk_tree_preserves_new_risk_sets_after_large_origin_changes() {
        let n = 65;
        let covar = Array2::from_shape_fn((n, 1), |(row, _)| row as f64);
        for huge in [-1e308, -1e16, 1e16, 1e308] {
            let mut risks = vec![LogScale::from_log(0.0); n];
            for row in [32, 48, 64] {
                risks[row] = LogScale::from_log(huge);
            }
            let mut tree = ExactRiskTree::new(0, n, 1);
            for rows in [[0, 16, 31], [32, 48, 64], [0, 16, 31]] {
                for row in rows {
                    tree.set_active(row, true);
                }
                tree.refresh_scales(&risks, &covar);
                let mean = rows.iter().map(|&row| row as f64).sum::<f64>() / 3.0;
                let variance = rows
                    .iter()
                    .map(|&row| (row as f64 - mean).powi(2))
                    .sum::<f64>()
                    / 3.0;
                assert_close(tree.weight().log_mass, 3.0_f64.ln(), 1e-14);
                assert_close(tree.mean()[0], mean, 1e-13);
                assert_close(tree.covariance()[(0, 0)], variance, 1e-12);
                for row in rows {
                    tree.set_active(row, false);
                }
                tree.refresh_scales(&risks, &covar);
                assert!(tree.weight().is_zero());
            }
        }
    }

    #[test]
    fn additive_risk_tree_handles_double_toggles_and_large_dx_removal_exactly() {
        // Double-toggle false->true->false and true->false->true before refresh() at active_count >= 2.
        let log_risk = [0.0, 0.2, -0.3, 0.1, 0.05];
        let covar = Array2::from_shape_vec((5, 1), vec![0.0, 1.0, 2.0, 3.0, 1e4]).unwrap();
        let mut tree = ExactRiskTree::new(0, 5, 1);

        // Activate {0, 1, 3}, plus toggle row 2 false->true->false before first refresh.
        tree.set_active(0, true);
        tree.set_active(1, true);
        tree.set_active(2, true);
        tree.set_active(2, false);
        tree.set_active(3, true);
        tree.refresh(&log_risk, &covar);

        let mut expected = ExactRiskAccumulator::new(1);
        for row in [0, 1, 3] {
            expected.add(row, log_risk[row], &covar);
        }
        assert_close(tree.log_denom(), expected.log_denom, 1e-14);
        assert_close(tree.mean()[0], expected.mean[0], 1e-14);
        assert_close(
            tree.covariance()[(0, 0)],
            expected.covariance[(0, 0)],
            1e-13,
        );

        // Now toggle active row 1 true->false->true and add+remove large-dx row 4 before refresh.
        tree.set_active(1, false);
        tree.set_active(1, true);
        tree.set_active(4, true);
        tree.refresh(&log_risk, &covar);
        tree.set_active(4, false);
        tree.refresh(&log_risk, &covar);
        assert_close(tree.log_denom(), expected.log_denom, 1e-14);
        assert_close(tree.mean()[0], expected.mean[0], 1e-14);
        assert_close(
            tree.covariance()[(0, 0)],
            expected.covariance[(0, 0)],
            1e-13,
        );

        // Adding then removing a huge-dx row leaving >= 2 identical rows must give exact zero variance.
        let flat_covar = Array2::from_shape_vec((4, 1), vec![0.0, 0.0, 0.0, 1e5]).unwrap();
        let flat_risk = [0.0; 4];
        let mut flat_tree = ExactRiskTree::new(0, 4, 1);
        for row in 0..4 {
            flat_tree.set_active(row, true);
        }
        flat_tree.refresh(&flat_risk, &flat_covar);
        flat_tree.set_active(3, false);
        flat_tree.refresh(&flat_risk, &flat_covar);
        assert_close(flat_tree.log_denom(), 3.0_f64.ln(), 1e-14);
        assert_eq!(flat_tree.mean()[0], 0.0);
        assert_eq!(flat_tree.covariance()[(0, 0)], 0.0);
    }

    #[test]
    fn agexact_handles_censored_interval_entering_and_exiting_between_deaths() {
        use crate::regression::cox_optimizer::{CoxFitBuilder, TieMethod};

        let entry = [0.0, 0.0, 5.0, 0.0];
        let stop = [10.0, 10.0, 8.0, 4.0];
        let status = [0, 0, 0, 1];
        let covar = Array2::from_shape_vec((4, 1), vec![0.0, 1.0, 2.0, 3.0]).unwrap();
        let mut fit = CoxFitBuilder::new(&stop, &status, covar.view())
            .entry_times(&entry)
            .method(TieMethod::Exact)
            .max_iter(0)
            .doscale(vec![false])
            .initial_beta(vec![0.0])
            .build()
            .unwrap();
        fit.fit().unwrap();
        let res = fit.results();
        // At t = 4, active risk set is {0, 1, 3} with x = {0, 1, 3}, beta = 0.
        // Row 2 has (5, 8] which enters and exits before t = 4 without a refresh in between.
        let expected_ll = -3.0_f64.ln();
        let expected_mean = 4.0 / 3.0;
        let expected_u = 3.0 - expected_mean;
        let expected_var = ((0.0_f64 - expected_mean).powi(2)
            + (1.0 - expected_mean).powi(2)
            + (3.0 - expected_mean).powi(2))
            / 3.0;
        assert_close(res.loglik[0], expected_ll, 1e-14);
        assert_close(res.score[0], expected_u, 1e-14);
        assert_close(res.var[(0, 0)], 1.0 / expected_var, 1e-13);
    }
}
