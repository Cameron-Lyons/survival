//! Active risk sets and interval integrals without exponentiating log predictors.
//!
//! Tree nodes retain their own scale. Removing a dominant risk therefore exposes
//! the smaller risks still present, even when a single stratum spans thousands
//! of log units. This path is reserved for extreme inputs; ordinary kernels keep
//! their established arithmetic.

use crate::core::risk_sweep::sort_rows_by_u64_key;
use crate::core::time_order::total_order_key;
use crate::error::{SurvivalError, SurvivalResult};
use crate::regression::exact_ties::{ExactRiskAccumulator, ExactRiskTree};
use crate::regression::log_scale::LogScale;
use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, ArrayView2, s};

mod common_entry;
pub(crate) use common_entry::has_common_entry;

pub(crate) fn needs_log_risk(lp: &[f64], weights: &[f64]) -> bool {
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_weight, mut max_weight) = (f64::INFINITY, 0.0_f64);
    for (&value, &weight) in lp.iter().zip(weights) {
        if !(-200.0..=200.0).contains(&value) || !(1e-100..=1e100).contains(&weight) {
            return true;
        }
        low = low.min(value);
        high = high.max(value);
        min_weight = min_weight.min(weight);
        max_weight = max_weight.max(weight);
    }
    if lp.is_empty() {
        return false;
    }
    let lower = low + min_weight.ln();
    let upper = high + max_weight.ln();
    // Many large rows can erase a small active set when future entrants are
    // subtracted. Include their possible aggregate mass, not only the row span.
    lower < -200.0 || upper > 200.0 || upper - lower + (lp.len() as f64).ln() > 30.0
}

#[inline]
fn weighted_mean(left: f64, right: f64, a: f64, b: f64) -> f64 {
    if a == 0.0 {
        return right;
    }
    if b == 0.0 {
        return left;
    }
    let difference = right - left;
    if !difference.is_finite() {
        return a * left + b * right;
    }
    if a >= b {
        left + b * difference
    } else {
        right - a * difference
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LogMoments {
    pub weight: LogScale,
    pub mean: Vec<f64>,
    degree: f64,
}

impl LogMoments {
    pub fn new(nvar: usize) -> Self {
        Self::new_with_degree(nvar, 1.0)
    }

    pub fn new_with_degree(nvar: usize, degree: f64) -> Self {
        Self {
            weight: LogScale::EMPTY,
            mean: vec![0.0; nvar],
            degree,
        }
    }

    #[inline]
    pub fn add(&mut self, weight: LogScale, mean: &[f64]) {
        if weight.is_zero() {
            return;
        }
        if self.weight.is_zero() {
            self.weight = weight;
            self.mean.copy_from_slice(mean);
            return;
        }
        let (total, a, b) = self.weight.mix_degree(weight, self.degree);
        for (left, &right) in self.mean.iter_mut().zip(mean) {
            *left = weighted_mean(*left, right, a, b);
        }
        self.weight = total;
    }
}

/// Log-weighted means, with replacement and interval queries in O(p log n).
#[derive(Debug, Clone)]
pub(crate) struct LogMomentTree {
    base: usize,
    nvar: usize,
    weight: Vec<LogScale>,
    mean: Vec<f64>,
    degree: f64,
}

impl LogMomentTree {
    pub fn new(nrows: usize, nvar: usize) -> Self {
        Self::new_with_degree(nrows, nvar, 1.0)
    }

    pub fn new_with_degree(nrows: usize, nvar: usize, degree: f64) -> Self {
        let base = nrows.max(1).next_power_of_two();
        Self {
            base,
            nvar,
            weight: vec![LogScale::EMPTY; 2 * base],
            mean: vec![0.0; 2 * base * nvar],
            degree,
        }
    }

    pub fn set(&mut self, row: usize, weight: LogScale, mean: &[f64]) {
        let mut node = self.base + row;
        self.weight[node] = weight;
        self.mean[node * self.nvar..(node + 1) * self.nvar].copy_from_slice(mean);
        while node > 1 {
            node /= 2;
            let (left, right) = (2 * node, 2 * node + 1);
            if self.weight[left].is_zero() || self.weight[right].is_zero() {
                let source = if self.weight[left].is_zero() {
                    right
                } else {
                    left
                };
                self.weight[node] = self.weight[source];
                self.mean.copy_within(
                    source * self.nvar..(source + 1) * self.nvar,
                    node * self.nvar,
                );
                continue;
            }
            let (total, a, b) = self.weight[left].mix_degree(self.weight[right], self.degree);
            self.weight[node] = total;
            for j in 0..self.nvar {
                let l = self.mean[left * self.nvar + j];
                let r = self.mean[right * self.nvar + j];
                self.mean[node * self.nvar + j] = weighted_mean(l, r, a, b);
            }
        }
    }

    pub fn weight(&self) -> LogScale {
        self.weight[1]
    }

    pub fn mean(&self) -> &[f64] {
        &self.mean[self.nvar..2 * self.nvar]
    }

    pub fn range(&self, first: usize, end: usize) -> LogMoments {
        let (mut left, mut right) = (self.base + first, self.base + end);
        let mut result = LogMoments::new_with_degree(self.nvar, self.degree);
        while left < right {
            if left % 2 == 1 {
                result.add(
                    self.weight[left],
                    &self.mean[left * self.nvar..(left + 1) * self.nvar],
                );
                left += 1;
            }
            if right % 2 == 1 {
                right -= 1;
                result.add(
                    self.weight[right],
                    &self.mean[right * self.nvar..(right + 1) * self.nvar],
                );
            }
            left /= 2;
            right /= 2;
        }
        result
    }
}

pub(crate) struct LogRiskTime<'a> {
    pub time: f64,
    pub rows_at_time: &'a [usize],
    pub deaths: &'a [usize],
    pub nrisk: usize,
    pub risk_weight: f64,
    pub denom: LogScale,
    pub mean: &'a [f64],
    pub death_risk: LogScale,
    pub nondeath_risk: LogScale,
    pub nondeath_mean: &'a [f64],
    pub death_mean: &'a [f64],
    pub death_weight: f64,
    pub log_death_weight: f64,
    pub covariance: Option<ArrayView2<'a, f64>>,
    pub nondeath_covariance: Option<ArrayView2<'a, f64>>,
    pub death_covariance: Option<ArrayView2<'a, f64>>,
}

impl LogRiskTime<'_> {
    #[inline]
    fn nondeath_dominates(&self) -> bool {
        !self.nondeath_risk.is_zero()
            && !self.death_risk.is_zero()
            && self.nondeath_risk.log_mass.is_finite()
            && self.death_risk.log_mass.is_finite()
            && self.nondeath_risk.ratio_log(self.death_risk) > 60.0
    }

    #[inline]
    pub fn efron_denom(&self, step: usize) -> LogScale {
        if step == 0 {
            return self.denom;
        }
        if self.nondeath_dominates() {
            return self.nondeath_risk;
        }
        self.efron_parts(step).0
    }

    #[inline]
    pub fn efron_mean(&self, step: usize, out: &mut [f64]) {
        if step == 0 {
            out.copy_from_slice(self.mean);
            return;
        }
        if self.nondeath_dominates()
            && self
                .nondeath_mean
                .iter()
                .zip(self.death_mean)
                .all(|(&s, &d)| (d - s).abs() <= 1e8)
        {
            out.copy_from_slice(self.nondeath_mean);
            return;
        }
        let (_, a, b) = self.efron_parts(step);
        for ((out, &survivor), &death) in
            out.iter_mut().zip(self.nondeath_mean).zip(self.death_mean)
        {
            *out = weighted_mean(survivor, death, a, b);
        }
    }

    #[inline]
    fn efron_parts(&self, step: usize) -> (LogScale, f64, f64) {
        let fraction = step as f64 / self.deaths.len() as f64;
        let death = self.death_risk.shifted((-fraction).ln_1p());
        self.nondeath_risk.mix(death)
    }

    /// Covariance of the positive mixture of survivors and remaining tied deaths.
    pub fn efron_covariance(&self, step: usize, out: &mut Array2<f64>) {
        if step == 0 {
            out.assign(&self.covariance.expect("covariance sweep"));
            return;
        }
        let (_, a, b) = self.efron_parts(step);
        let survivor = self.nondeath_covariance.expect("covariance sweep");
        let death = self.death_covariance.expect("covariance sweep");
        if a == 0.0 {
            out.assign(&death);
            return;
        }
        if b == 0.0 {
            out.assign(&survivor);
            return;
        }
        for i in 0..self.mean.len() {
            for j in 0..self.mean.len() {
                out[(i, j)] = a * survivor[(i, j)]
                    + b * death[(i, j)]
                    + a * b
                        * (self.nondeath_mean[i] - self.death_mean[i])
                        * (self.nondeath_mean[j] - self.death_mean[j]);
            }
        }
    }
}

pub(crate) struct LogRiskSweep<'a> {
    pub stop: &'a [f64],
    pub entry: Option<&'a [f64]>,
    pub status: &'a [i32],
    pub x: ArrayView2<'a, f64>,
    pub weights: &'a [f64],
    /// Unweighted log risk, in original row order.
    pub log_risk: &'a [f64],
    /// Original row indices belonging to one stratum, in any order.
    pub rows: &'a [usize],
}

impl LogRiskSweep<'_> {
    pub fn for_each_time(
        &self,
        callback: impl FnMut(LogRiskTime<'_>) -> SurvivalResult<()>,
    ) -> SurvivalResult<()> {
        self.walk(None, false, callback)
    }

    pub fn for_each_time_scales(
        &self,
        log_risk: &[LogScale],
        callback: impl FnMut(LogRiskTime<'_>) -> SurvivalResult<()>,
    ) -> SurvivalResult<()> {
        self.walk(Some(log_risk), false, callback)
    }

    pub fn for_each_time_with_covariance(
        &self,
        callback: impl FnMut(LogRiskTime<'_>) -> SurvivalResult<()>,
    ) -> SurvivalResult<()> {
        self.walk_with_options(None, true, true, callback)
    }

    pub fn for_each_time_with_covariance_scales(
        &self,
        log_risk: &[LogScale],
        callback: impl FnMut(LogRiskTime<'_>) -> SurvivalResult<()>,
    ) -> SurvivalResult<()> {
        self.walk_with_options(Some(log_risk), true, true, callback)
    }

    pub fn for_each_time_with_covariance_mode(
        &self,
        scales: Option<&[LogScale]>,
        need_nondeath: bool,
        callback: impl FnMut(LogRiskTime<'_>) -> SurvivalResult<()>,
    ) -> SurvivalResult<()> {
        self.walk_with_options(scales, true, need_nondeath, callback)
    }

    fn walk(
        &self,
        scales: Option<&[LogScale]>,
        covariance: bool,
        callback: impl FnMut(LogRiskTime<'_>) -> SurvivalResult<()>,
    ) -> SurvivalResult<()> {
        self.walk_with_options(scales, covariance, true, callback)
    }

    fn sorted_positions(&self, times: &[f64]) -> Vec<usize> {
        let n = self.rows.len();
        if self
            .rows
            .windows(2)
            .all(|w| times[w[0]].total_cmp(&times[w[1]]).is_le())
        {
            return (0..n).collect();
        }
        if u32::try_from(n).is_ok() {
            let mut keyed: Vec<(u64, u32)> = self
                .rows
                .iter()
                .enumerate()
                .map(|(pos, &row)| (total_order_key(times[row]), pos as u32))
                .collect();
            sort_rows_by_u64_key(&mut keyed);
            keyed.into_iter().map(|(_, pos)| pos as usize).collect()
        } else {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| times[self.rows[a]].total_cmp(&times[self.rows[b]]));
            order
        }
    }

    fn walk_with_options(
        &self,
        scales: Option<&[LogScale]>,
        covariance: bool,
        need_nondeath: bool,
        mut callback: impl FnMut(LogRiskTime<'_>) -> SurvivalResult<()>,
    ) -> SurvivalResult<()> {
        let n = self.rows.len();
        let p = self.x.ncols();
        let order = self.sorted_positions(self.stop);
        let log_risk = self.validated_log_risks(scales)?;
        if has_common_entry(self.rows, self.stop, self.entry) {
            if !covariance {
                if n < 128 {
                    return self.walk_common_entry(&order, &log_risk, callback);
                }
                return self.walk_common_entry_fast(&order, &log_risk, callback);
            }
            return self.walk_common_entry_covariance(&order, &log_risk, need_nondeath, callback);
        }
        let by_start = self.entry.map(|entry| self.sorted_positions(entry));
        let mut risk = LogMomentTree::new(n, p);
        let mut weight = LogMomentTree::new(n, 0);
        let x_layout = self.x.as_standard_layout();
        let x_flat = x_layout.as_slice().expect("standard layout");
        let mut local_x = Array2::<f64>::zeros((n, p));
        if p > 0 {
            let local_slice = local_x.as_slice_mut().expect("contiguous");
            for (pos, &row) in self.rows.iter().enumerate() {
                local_slice[pos * p..(pos + 1) * p]
                    .copy_from_slice(&x_flat[row * p..(row + 1) * p]);
            }
        }
        let local_x_slice = local_x.as_slice().expect("contiguous");
        let row_x = |pos: usize| &local_x_slice[pos * p..(pos + 1) * p];
        let mut covariance_tree = covariance.then(|| ExactRiskTree::new(0, n, p));
        if self.entry.is_none() {
            for (position, &row) in self.rows.iter().enumerate() {
                risk.set(position, log_risk[position], row_x(position));
                weight.set(position, LogScale::from_log(self.weights[row].ln()), &[]);
                if let Some(tree) = &mut covariance_tree {
                    tree.set_active(position, true);
                }
            }
        }
        let mut nrisk = if self.entry.is_none() { n } else { 0 };
        let (mut entered, mut departed, mut first) = (0, 0, 0);
        let mut rows_at_time = Vec::new();
        let mut deaths = Vec::new();
        let mut death_risk = LogMoments::new(p);
        let mut death_weight = LogMoments::new(0);
        let mut death_covariance = covariance.then(|| ExactRiskAccumulator::new(p));
        let mut live_cov_buf = covariance.then(|| Array2::<f64>::zeros((p, p)));
        let mut nondeath_cov_buf =
            (covariance && need_nondeath).then(|| Array2::<f64>::zeros((p, p)));
        let mut live_mean_buf = vec![0.0; p];
        let mut nondeath_mean_buf = vec![0.0; p];
        while first < n {
            let time = self.stop[self.rows[order[first]]];
            let mut end = first + 1;
            while end < n && self.stop[self.rows[order[end]]] == time {
                end += 1;
            }
            if let (Some(entry), Some(by_start)) = (self.entry, &by_start) {
                while entered < n && entry[self.rows[by_start[entered]]] < time {
                    let position = by_start[entered];
                    risk.set(position, log_risk[position], row_x(position));
                    weight.set(
                        position,
                        LogScale::from_log(self.weights[self.rows[position]].ln()),
                        &[],
                    );
                    if let Some(tree) = &mut covariance_tree {
                        tree.set_active(position, true);
                    }
                    nrisk += 1;
                    entered += 1;
                }
            }
            while departed < n && self.stop[self.rows[order[departed]]] < time {
                let position = order[departed];
                if !need_nondeath || self.status[self.rows[position]] != 1 {
                    risk.set(position, LogScale::EMPTY, row_x(position));
                    if let Some(tree) = &mut covariance_tree {
                        tree.set_active(position, false);
                    }
                }
                weight.set(position, LogScale::EMPTY, &[]);
                nrisk -= 1;
                departed += 1;
            }
            rows_at_time.clear();
            deaths.clear();
            death_risk.weight = LogScale::EMPTY;
            death_risk.mean.fill(0.0);
            death_weight.weight = LogScale::EMPTY;
            if let Some(dc) = &mut death_covariance {
                dc.clear();
            }
            for &position in &order[first..end] {
                let row = self.rows[position];
                rows_at_time.push(row);
                if self.status[row] == 1 {
                    deaths.push(row);
                    death_risk.add(log_risk[position], row_x(position));
                    death_weight.add(LogScale::from_log(self.weights[row].ln()), &[]);
                    if need_nondeath && let Some(moment) = &mut death_covariance {
                        moment.add_scale_slice(log_risk[position], row_x(position));
                    }
                }
            }
            let live_denom = risk.weight();
            live_mean_buf.copy_from_slice(risk.mean());
            if live_denom.is_zero() && !death_weight.weight.is_zero() {
                return Err(SurvivalError::invalid_input(
                    "positive-weight events require a positive risk-set sum",
                ));
            }
            let live_has_cov =
                if let (Some(tree), Some(buf)) = (&mut covariance_tree, &mut live_cov_buf) {
                    if !deaths.is_empty() || need_nondeath {
                        tree.refresh_scales(&log_risk, &local_x);
                        buf.assign(&tree.covariance());
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };

            let (nondeath_risk, has_nondeath_cov) = if need_nondeath && !deaths.is_empty() {
                // Remove departing deaths permanently (they depart before the next time step),
                // avoiding redundant remove + re-insert + remove churn.
                for &position in &order[first..end] {
                    if self.status[self.rows[position]] == 1 {
                        risk.set(position, LogScale::EMPTY, row_x(position));
                        if let Some(tree) = &mut covariance_tree {
                            tree.set_active(position, false);
                        }
                    }
                }
                nondeath_mean_buf.copy_from_slice(risk.mean());
                let has_nd_cov = if let (Some(tree), Some(buf)) =
                    (&mut covariance_tree, &mut nondeath_cov_buf)
                {
                    tree.refresh_scales(&log_risk, &local_x);
                    buf.assign(&tree.covariance());
                    true
                } else {
                    false
                };
                (risk.weight(), has_nd_cov)
            } else {
                nondeath_mean_buf.copy_from_slice(&live_mean_buf);
                (live_denom, false)
            };

            callback(LogRiskTime {
                time,
                rows_at_time: &rows_at_time,
                deaths: &deaths,
                nrisk,
                risk_weight: weight.weight().exp_at(0.0),
                denom: live_denom,
                mean: &live_mean_buf,
                death_risk: death_risk.weight,
                nondeath_risk,
                nondeath_mean: &nondeath_mean_buf,
                death_mean: &death_risk.mean,
                death_weight: death_weight.weight.exp_at(0.0),
                log_death_weight: death_weight.weight.log_value(),
                covariance: live_has_cov.then(|| live_cov_buf.as_ref().expect("cov buf").view()),
                nondeath_covariance: if has_nondeath_cov {
                    nondeath_cov_buf.as_ref().map(|v| v.view())
                } else if covariance && deaths.is_empty() && live_has_cov {
                    live_cov_buf.as_ref().map(|v| v.view())
                } else {
                    None
                },
                death_covariance: death_covariance
                    .as_ref()
                    .map(|value| value.covariance.view()),
            })?;
            first = end;
        }
        Ok(())
    }

    fn has_ordinary_weights(&self) -> bool {
        self.rows.iter().all(|&row| {
            let w = self.weights[row];
            w == 0.0 || (1e-100..=1e100).contains(&w)
        })
    }

    /// Zero-per-time-allocation common-entry reverse sweep without covariance.
    fn walk_common_entry_fast(
        &self,
        order: &[usize],
        log_risk: &[LogScale],
        mut callback: impl FnMut(LogRiskTime<'_>) -> SurvivalResult<()>,
    ) -> SurvivalResult<()> {
        let n = order.len();
        let p = self.x.ncols();
        let x_layout = self.x.as_standard_layout();
        let x_flat = x_layout.as_slice().expect("standard layout");
        let ordinary_weights = self.has_ordinary_weights();
        let ordinary_x = p == 0
            || self.rows.iter().all(|&row| {
                x_flat[row * p..(row + 1) * p]
                    .iter()
                    .all(|&v| v.is_finite() && v.abs() <= 1e150)
            });

        let mut risk = LogMoments::new(p);
        let mut nondeath = LogMoments::new(p);
        let mut death = LogMoments::new(p);
        let mut total_w = WeightAccum::new(ordinary_weights);

        struct LinearBand {
            count: usize,
            anchor: LogScale,
            w: f64,
            wx: Vec<f64>,
        }
        impl LinearBand {
            fn new(p: usize) -> Self {
                Self {
                    count: 0,
                    anchor: LogScale::EMPTY,
                    w: 0.0,
                    wx: vec![0.0; p],
                }
            }
            #[inline]
            fn flush_into(&mut self, dst: &mut LogMoments) {
                if self.count == 0 {
                    return;
                }
                if self.count == 1 {
                    dst.add(self.anchor, &self.wx);
                } else {
                    let inv_w = 1.0 / self.w;
                    for v in &mut self.wx {
                        *v *= inv_w;
                    }
                    dst.add(self.anchor.shifted(self.w.ln()), &self.wx);
                }
                self.count = 0;
                self.w = 0.0;
            }
            #[inline]
            fn add(&mut self, scale: LogScale, x_row: &[f64], dst: &mut LogMoments) {
                if scale.is_zero() {
                    return;
                }
                if !scale.origin.is_finite()
                    || !scale.origin_correction.is_finite()
                    || !scale.log_mass.is_finite()
                {
                    self.flush_into(dst);
                    dst.add(scale, x_row);
                    return;
                }
                const BAND_HALF_WIDTH: f64 = 16.0;
                if self.count > 0 && self.w < 1e100 {
                    let diff = scale.ratio_log(self.anchor);
                    if diff.is_finite() && diff.abs() <= BAND_HALF_WIDTH {
                        let r = diff.exp();
                        self.w += r;
                        self.count += 1;
                        for (dst_x, &xv) in self.wx.iter_mut().zip(x_row) {
                            *dst_x += r * xv;
                        }
                        return;
                    }
                }
                if self.count > 0 {
                    self.flush_into(dst);
                }
                self.count = 1;
                self.anchor = scale;
                self.w = 1.0;
                self.wx.copy_from_slice(x_row);
            }
        }
        let mut nondeath_band = LinearBand::new(p);
        let mut death_band = LinearBand::new(p);

        struct FlatRecord {
            time: f64,
            rows_start: usize,
            rows_end: usize,
            deaths_start: usize,
            deaths_end: usize,
            nrisk: usize,
            risk_weight: f64,
            denom: LogScale,
            nondeath_risk: LogScale,
            death_risk: LogScale,
            death_weight: f64,
            log_death_weight: f64,
            death_weight_zero: bool,
        }

        let mut records = Vec::new();
        let mut rows_buf = Vec::with_capacity(n);
        let mut deaths_buf = Vec::new();
        let mut mean_buf = Vec::new();
        let mut nondeath_mean_buf = Vec::new();
        let mut death_mean_buf = Vec::new();

        let mut end = n;
        while end > 0 {
            let time = self.stop[self.rows[order[end - 1]]];
            let mut first = end - 1;
            while first > 0 && self.stop[self.rows[order[first - 1]]] == time {
                first -= 1;
            }
            let rows_start = rows_buf.len();
            let deaths_start = deaths_buf.len();
            nondeath.weight = risk.weight;
            nondeath.mean.copy_from_slice(&risk.mean);
            death.weight = LogScale::EMPTY;
            death.mean.fill(0.0);
            let mut death_w = WeightAccum::new(ordinary_weights);

            for &position in &order[first..end] {
                let row = self.rows[position];
                rows_buf.push(row);
                let x_row = &x_flat[row * p..(row + 1) * p];
                let w = self.weights[row];
                total_w.add(w);
                if self.status[row] == 1 {
                    deaths_buf.push(row);
                    if ordinary_x {
                        death_band.add(log_risk[position], x_row, &mut death);
                    } else {
                        death.add(log_risk[position], x_row);
                    }
                    death_w.add(w);
                } else if ordinary_x {
                    nondeath_band.add(log_risk[position], x_row, &mut nondeath);
                } else {
                    nondeath.add(log_risk[position], x_row);
                }
            }
            if ordinary_x {
                nondeath_band.flush_into(&mut nondeath);
                death_band.flush_into(&mut death);
            }
            risk.weight = nondeath.weight;
            risk.mean.copy_from_slice(&nondeath.mean);
            if !death.weight.is_zero() {
                risk.add(death.weight, &death.mean);
            }

            mean_buf.extend_from_slice(&risk.mean);
            nondeath_mean_buf.extend_from_slice(&nondeath.mean);
            death_mean_buf.extend_from_slice(&death.mean);

            let (dw, ldw, dw_zero) = death_w.summary();
            records.push(FlatRecord {
                time,
                rows_start,
                rows_end: rows_buf.len(),
                deaths_start,
                deaths_end: deaths_buf.len(),
                nrisk: n - first,
                risk_weight: total_w.value(),
                denom: risk.weight,
                nondeath_risk: nondeath.weight,
                death_risk: death.weight,
                death_weight: dw,
                log_death_weight: ldw,
                death_weight_zero: dw_zero,
            });
            end = first;
        }

        for (idx, rec) in records.iter().enumerate().rev() {
            if rec.denom.is_zero() && !rec.death_weight_zero {
                return Err(SurvivalError::invalid_input(
                    "positive-weight events require a positive risk-set sum",
                ));
            }
            let m_off = idx * p;
            callback(LogRiskTime {
                time: rec.time,
                rows_at_time: &rows_buf[rec.rows_start..rec.rows_end],
                deaths: &deaths_buf[rec.deaths_start..rec.deaths_end],
                nrisk: rec.nrisk,
                risk_weight: rec.risk_weight,
                denom: rec.denom,
                mean: &mean_buf[m_off..m_off + p],
                death_risk: rec.death_risk,
                nondeath_risk: rec.nondeath_risk,
                nondeath_mean: &nondeath_mean_buf[m_off..m_off + p],
                death_mean: &death_mean_buf[m_off..m_off + p],
                death_weight: rec.death_weight,
                log_death_weight: rec.log_death_weight,
                covariance: None,
                nondeath_covariance: None,
                death_covariance: None,
            })?;
        }
        Ok(())
    }

    /// Common-entry backward suffix sweep with covariance (zero segment trees, pure additions,
    /// scale-banded GEMM batching for tied blocks).
    fn walk_common_entry_covariance(
        &self,
        order: &[usize],
        log_risk: &[LogScale],
        need_nondeath: bool,
        mut callback: impl FnMut(LogRiskTime<'_>) -> SurvivalResult<()>,
    ) -> SurvivalResult<()> {
        let n = order.len();
        let p = self.x.ncols();
        let x_layout = self.x.as_standard_layout();
        let x_flat = x_layout.as_slice().expect("standard layout");
        let ordinary_weights = self.has_ordinary_weights();

        struct CovRecord {
            time: f64,
            rows_start: usize,
            rows_end: usize,
            deaths_start: usize,
            deaths_end: usize,
            nrisk: usize,
            risk_weight: f64,
            denom: LogScale,
            mean: Vec<f64>,
            covariance: Option<Array2<f64>>,
            nondeath_risk: LogScale,
            nondeath_mean: Vec<f64>,
            nondeath_covariance: Option<Array2<f64>>,
            death_risk: LogScale,
            death_mean: Vec<f64>,
            death_covariance: Option<Array2<f64>>,
            death_weight: f64,
            log_death_weight: f64,
            death_weight_zero: bool,
        }

        let mut records = Vec::new();
        let mut rows_buf = Vec::with_capacity(n);
        let mut deaths_buf = Vec::new();
        let mut risk_acc = ExactRiskAccumulator::new(p);
        let mut death_acc = ExactRiskAccumulator::new(p);
        let mut batch_censor = Vec::new();
        let mut batch_death = Vec::new();
        let mut batch_all = Vec::new();
        let mut scratch = BandScratch::new(p);
        let mut total_w = WeightAccum::new(ordinary_weights);

        let mut end = n;
        while end > 0 {
            let time = self.stop[self.rows[order[end - 1]]];
            let mut first = end - 1;
            while first > 0 && self.stop[self.rows[order[first - 1]]] == time {
                first -= 1;
            }
            let rows_start = rows_buf.len();
            let deaths_start = deaths_buf.len();
            batch_censor.clear();
            batch_death.clear();
            batch_all.clear();
            let mut death_w = WeightAccum::new(ordinary_weights);

            for &position in &order[first..end] {
                let row = self.rows[position];
                rows_buf.push(row);
                let w = self.weights[row];
                total_w.add(w);
                if self.status[row] == 1 {
                    deaths_buf.push(row);
                    batch_death.push(position);
                    death_w.add(w);
                } else {
                    batch_censor.push(position);
                }
                if !need_nondeath {
                    batch_all.push(position);
                }
            }

            let has_deaths = !batch_death.is_empty();
            let (nondeath_risk, nondeath_mean, nondeath_cov, death_risk, death_mean, death_cov) =
                if !need_nondeath {
                    accumulate_positions_banded(
                        &mut risk_acc,
                        &batch_all,
                        self.rows,
                        log_risk,
                        x_flat,
                        p,
                        &mut scratch,
                    );
                    (
                        risk_acc.weight,
                        Vec::new(),
                        None,
                        LogScale::EMPTY,
                        Vec::new(),
                        None,
                    )
                } else {
                    accumulate_positions_banded(
                        &mut risk_acc,
                        &batch_censor,
                        self.rows,
                        log_risk,
                        x_flat,
                        p,
                        &mut scratch,
                    );
                    let nd_risk = risk_acc.weight;
                    let nd_mean = risk_acc.mean.clone();
                    let nd_cov = has_deaths.then(|| risk_acc.covariance.clone());
                    death_acc.clear();
                    if has_deaths {
                        accumulate_positions_banded(
                            &mut death_acc,
                            &batch_death,
                            self.rows,
                            log_risk,
                            x_flat,
                            p,
                            &mut scratch,
                        );
                        risk_acc.merge_parts(
                            death_acc.weight,
                            &death_acc.mean,
                            &death_acc.covariance,
                        );
                    }
                    (
                        nd_risk,
                        nd_mean,
                        nd_cov,
                        death_acc.weight,
                        death_acc.mean.clone(),
                        has_deaths.then(|| death_acc.covariance.clone()),
                    )
                };

            let (dw, ldw, dw_zero) = death_w.summary();
            records.push(CovRecord {
                time,
                rows_start,
                rows_end: rows_buf.len(),
                deaths_start,
                deaths_end: deaths_buf.len(),
                nrisk: n - first,
                risk_weight: total_w.value(),
                denom: risk_acc.weight,
                mean: risk_acc.mean.clone(),
                covariance: (has_deaths || need_nondeath).then(|| risk_acc.covariance.clone()),
                nondeath_risk,
                nondeath_mean,
                nondeath_covariance: nondeath_cov,
                death_risk,
                death_mean,
                death_covariance: death_cov,
                death_weight: dw,
                log_death_weight: ldw,
                death_weight_zero: dw_zero,
            });
            end = first;
        }

        let empty_mean = vec![0.0; p];
        for rec in records.iter().rev() {
            if rec.denom.is_zero() && !rec.death_weight_zero {
                return Err(SurvivalError::invalid_input(
                    "positive-weight events require a positive risk-set sum",
                ));
            }
            callback(LogRiskTime {
                time: rec.time,
                rows_at_time: &rows_buf[rec.rows_start..rec.rows_end],
                deaths: &deaths_buf[rec.deaths_start..rec.deaths_end],
                nrisk: rec.nrisk,
                risk_weight: rec.risk_weight,
                denom: rec.denom,
                mean: &rec.mean,
                death_risk: rec.death_risk,
                nondeath_risk: rec.nondeath_risk,
                nondeath_mean: if rec.nondeath_mean.is_empty() {
                    &rec.mean
                } else {
                    &rec.nondeath_mean
                },
                death_mean: if rec.death_mean.is_empty() {
                    &empty_mean
                } else {
                    &rec.death_mean
                },
                death_weight: rec.death_weight,
                log_death_weight: rec.log_death_weight,
                covariance: rec.covariance.as_ref().map(|v| v.view()),
                nondeath_covariance: rec.nondeath_covariance.as_ref().map(|v| v.view()),
                death_covariance: rec.death_covariance.as_ref().map(|v| v.view()),
            })?;
        }
        Ok(())
    }

    fn validated_log_risks(&self, scales: Option<&[LogScale]>) -> SurvivalResult<Vec<LogScale>> {
        self.rows
            .iter()
            .map(|&row| {
                let predictor = scales.map_or_else(
                    || LogScale::from_log(self.log_risk[row]),
                    |values| values[row],
                );
                let w = self.weights[row];
                if !predictor.origin.is_finite()
                    || !predictor.origin_correction.is_finite()
                    || !predictor.log_mass.is_finite()
                    || !w.is_finite()
                    || w < 0.0
                {
                    return Err(SurvivalError::invalid_input(
                        "Cox log risks and weights must be finite, with nonnegative weights",
                    ));
                }
                Ok(if w == 1.0 {
                    predictor
                } else {
                    predictor.shifted(w.ln())
                })
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
struct WeightAccum {
    ordinary: bool,
    sum: f64,
    log: LogScale,
}

impl WeightAccum {
    #[inline]
    fn new(ordinary: bool) -> Self {
        Self {
            ordinary,
            sum: 0.0,
            log: LogScale::EMPTY,
        }
    }

    #[inline]
    fn add(&mut self, w: f64) {
        if self.ordinary {
            self.sum += w;
        } else {
            self.log = self.log.mix(LogScale::from_log(w.ln())).0;
        }
    }

    #[inline]
    fn value(self) -> f64 {
        if self.ordinary {
            self.sum
        } else {
            self.log.exp_at(0.0)
        }
    }

    #[inline]
    fn summary(self) -> (f64, f64, bool) {
        if self.ordinary {
            (
                self.sum,
                if self.sum == 0.0 {
                    f64::NEG_INFINITY
                } else {
                    self.sum.ln()
                },
                self.sum == 0.0,
            )
        } else {
            (
                self.log.exp_at(0.0),
                self.log.log_value(),
                self.log.is_zero(),
            )
        }
    }
}

struct BandScratch {
    remaining: Vec<usize>,
    band: Vec<usize>,
    rest: Vec<usize>,
    rel_w: Vec<f64>,
    band_mean: Vec<f64>,
    band_cov: Array2<f64>,
    dx: Array2<f64>,
    wdx: Array2<f64>,
}

impl BandScratch {
    fn new(p: usize) -> Self {
        Self {
            remaining: Vec::new(),
            band: Vec::new(),
            rest: Vec::new(),
            rel_w: Vec::new(),
            band_mean: vec![0.0; p],
            band_cov: Array2::zeros((p, p)),
            dx: Array2::zeros((0, 0)),
            wdx: Array2::zeros((0, 0)),
        }
    }
}

/// Accumulates a batch of positions into `acc` using scale-banded centered GEMM
/// (`DX^T * (w/W * DX)`) for bands with `>= 8` rows and `p >= 4`, falling back
/// to exact Welford `add_scale_slice` for small bands or extreme covariate magnitudes.
fn accumulate_positions_banded(
    acc: &mut ExactRiskAccumulator,
    positions: &[usize],
    rows: &[usize],
    log_risk: &[LogScale],
    x_flat: &[f64],
    p: usize,
    scratch: &mut BandScratch,
) {
    if positions.is_empty() {
        return;
    }
    if positions.len() < 8 || p < 4 {
        for &pos in positions {
            let row = rows[pos];
            acc.add_scale_slice(log_risk[pos], &x_flat[row * p..(row + 1) * p]);
        }
        return;
    }

    scratch.remaining.clear();
    scratch.remaining.extend(
        positions
            .iter()
            .copied()
            .filter(|&pos| !log_risk[pos].is_zero()),
    );

    while scratch.remaining.len() >= 8 {
        let mut anchor = log_risk[scratch.remaining[0]];
        for &pos in &scratch.remaining[1..] {
            let w = log_risk[pos];
            if w.ratio_log(anchor) > 0.0 {
                anchor = w;
            }
        }
        if anchor.log_mass.is_infinite() {
            for &pos in &scratch.remaining {
                let row = rows[pos];
                acc.add_scale_slice(log_risk[pos], &x_flat[row * p..(row + 1) * p]);
            }
            return;
        }

        scratch.band.clear();
        scratch.rest.clear();
        scratch.rel_w.clear();
        for &pos in &scratch.remaining {
            let diff = log_risk[pos].ratio_log(anchor);
            if (-200.0..=0.0).contains(&diff) {
                scratch.band.push(pos);
                scratch.rel_w.push(diff.exp());
            } else {
                scratch.rest.push(pos);
            }
        }

        if scratch.band.len() < 8 {
            for &pos in &scratch.band {
                let row = rows[pos];
                acc.add_scale_slice(log_risk[pos], &x_flat[row * p..(row + 1) * p]);
            }
            std::mem::swap(&mut scratch.remaining, &mut scratch.rest);
            continue;
        }

        let mut total_w = 0.0;
        scratch.band_mean.fill(0.0);
        for (&pos, &rw) in scratch.band.iter().zip(&scratch.rel_w) {
            total_w += rw;
            let row = rows[pos];
            let xr = &x_flat[row * p..(row + 1) * p];
            for (m, &xv) in scratch.band_mean.iter_mut().zip(xr) {
                *m += rw * xv;
            }
        }
        let inv_w = 1.0 / total_w;
        for m in &mut scratch.band_mean {
            *m *= inv_w;
        }
        let mean_ok =
            total_w > 0.0 && total_w.is_finite() && scratch.band_mean.iter().all(|v| v.is_finite());

        let mut gemm_ok = mean_ok;
        if gemm_ok {
            let band_len = scratch.band.len();
            let block_rows = band_len.min(2048);
            if scratch.dx.nrows() < block_rows || scratch.dx.ncols() != p {
                scratch.dx = Array2::zeros((block_rows, p));
                scratch.wdx = Array2::zeros((block_rows, p));
            }
            scratch.band_cov.fill(0.0);
            let mut offset = 0;
            while offset < band_len {
                let len = (band_len - offset).min(block_rows);
                let dx_slice = scratch.dx.as_slice_mut().expect("contiguous");
                let wdx_slice = scratch.wdx.as_slice_mut().expect("contiguous");
                let mut max_abs_dx = 0.0_f64;
                for r in 0..len {
                    let pos = scratch.band[offset + r];
                    let row = rows[pos];
                    let norm_w = scratch.rel_w[offset + r] * inv_w;
                    let xr = &x_flat[row * p..(row + 1) * p];
                    let dst_dx = &mut dx_slice[r * p..(r + 1) * p];
                    let dst_wdx = &mut wdx_slice[r * p..(r + 1) * p];
                    for (((&xv, &mv), d), wd) in xr
                        .iter()
                        .zip(&scratch.band_mean)
                        .zip(dst_dx.iter_mut())
                        .zip(dst_wdx.iter_mut())
                    {
                        let diff = xv - mv;
                        max_abs_dx = max_abs_dx.max(diff.abs());
                        *d = diff;
                        *wd = norm_w * diff;
                    }
                }
                if !max_abs_dx.is_finite() || max_abs_dx > 1e140 {
                    gemm_ok = false;
                    break;
                }
                let dx_v = scratch.dx.slice(s![..len, ..]);
                let wdx_v = scratch.wdx.slice(s![..len, ..]);
                general_mat_mul(1.0, &dx_v.t(), &wdx_v, 1.0, &mut scratch.band_cov);
                offset += len;
            }
        }

        if gemm_ok && scratch.band_cov.iter().all(|v| v.is_finite()) {
            let band_weight = anchor.shifted(total_w.ln());
            acc.merge_parts(band_weight, &scratch.band_mean, &scratch.band_cov);
        } else {
            for &pos in &scratch.band {
                let row = rows[pos];
                acc.add_scale_slice(log_risk[pos], &x_flat[row * p..(row + 1) * p]);
            }
        }
        std::mem::swap(&mut scratch.remaining, &mut scratch.rest);
    }

    for &pos in &scratch.remaining {
        let row = rows[pos];
        acc.add_scale_slice(log_risk[pos], &x_flat[row * p..(row + 1) * p]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removal_and_interval_queries_recover_tiny_remaining_moments() {
        let mut tree = LogMomentTree::new(4, 1);
        for (row, (weight, mean)) in [(1000., 2.), (-1000., -1.), (999., 3.), (-999., 1.)]
            .into_iter()
            .enumerate()
        {
            tree.set(row, LogScale::from_log(weight), &[mean]);
        }
        let alone = tree.range(1, 2);
        assert_eq!(alone.weight.log_value(), -1000.);
        assert_eq!(alone.mean, [-1.]);
        tree.set(0, LogScale::EMPTY, &[2.]);
        tree.set(2, LogScale::EMPTY, &[3.]);
        let expected = (-1_f64).exp();
        assert!((tree.weight().log_value() - (-999. + expected.ln_1p())).abs() < 1e-12);
        assert!((tree.mean()[0] - (1. - expected) / (1. + expected)).abs() < 1e-15);
    }

    #[test]
    fn efron_moments_mix_survivors_positively_when_deaths_dominate() {
        let deaths = vec![0; 1000];
        let moment = LogRiskTime {
            time: 1.,
            rows_at_time: &deaths,
            deaths: &deaths,
            nrisk: 1001,
            risk_weight: 1001.,
            denom: LogScale::from_log((-30_f64).exp().ln_1p()),
            mean: &[1.],
            death_risk: LogScale::from_log(0.),
            nondeath_risk: LogScale::from_log(-30.),
            nondeath_mean: &[-1.],
            death_mean: &[1.],
            death_weight: 1000.,
            log_death_weight: 1000_f64.ln(),
            covariance: None,
            nondeath_covariance: None,
            death_covariance: None,
        };
        let mut mean = [0.];
        moment.efron_mean(999, &mut mean);
        let survivor = (-30_f64).exp();
        let death = 1. - 999. / 1000.;
        assert!((mean[0] - (death - survivor) / (death + survivor)).abs() < 2e-16);
        assert!((moment.efron_denom(999).log_value() - (death + survivor).ln()).abs() < 1e-15);
    }

    #[test]
    fn ordinary_preflight_uses_bounds_without_exponentiating_rows() {
        assert!(!needs_log_risk(&[-2., 0., 3.], &[1., 0.5, 2.]));
        assert!(needs_log_risk(&[-100., 100.], &[1., 1.]));
        assert!(needs_log_risk(&[1000., 1000.], &[1., 1.]));
        assert!(needs_log_risk(&[0., 0.], &[1e-100, 1e100]));
        assert!(!needs_log_risk(&[], &[]));
    }

    #[test]
    fn finite_opposite_covariate_means_do_not_overflow_their_difference() {
        let mut moments = LogMoments::new(1);
        moments.add(LogScale::from_log(1000.), &[1e308]);
        moments.add(LogScale::from_log(1000.), &[-1e308]);
        assert_eq!(moments.mean, [0.]);
    }

    #[test]
    fn dynamic_origins_preserve_multiplicity_weights_and_squared_integrals() {
        for origin in [1e16, -1e16, 1e308, -1e308] {
            let mut tree = LogMomentTree::new(3, 1);
            for (row, (weight, mean)) in [(1_f64, 0.), (3., 2.), (2., 5.)].into_iter().enumerate() {
                tree.set(row, LogScale::new(origin, weight.ln()), &[mean]);
            }
            assert!((tree.weight().exp_at(-origin) - 6.).abs() < 1e-14);
            assert!((tree.mean()[0] - 16. / 6.).abs() < 1e-14);
            assert!((tree.range(0, 2).mean[0] - 1.5).abs() < 1e-14);
            tree.set(2, LogScale::EMPTY, &[5.]);
            assert!((tree.weight().exp_at(-origin) - 4.).abs() < 1e-14);

            let mut integrals = LogMomentTree::new_with_degree(2, 0, 2.);
            integrals.set(0, LogScale::new(-origin, 0.5_f64.ln()), &[]);
            integrals.set(1, LogScale::new(-origin, 0.25_f64.ln()), &[]);
            assert!((integrals.range(0, 2).weight.exp_at_degree(origin, 2.) - 0.75).abs() < 1e-15);
        }
    }

    #[test]
    fn compensated_origins_do_not_absorb_small_risk_masses() {
        let predictor = LogScale::from_predictor_parts(1e308, 1e292);
        let inverse = LogScale::from_predictor_parts(-1e308, -1e292);
        let mut tree = LogMomentTree::new(3, 1);
        for (row, (weight, mean)) in [(1_f64, 0.), (3., 2.), (2., 5.)].into_iter().enumerate() {
            tree.set(row, predictor.shifted(weight.ln()), &[mean]);
        }
        assert!((tree.weight().exp_at_scale(inverse) - 6.).abs() < 1e-14);
        assert!((tree.mean()[0] - 16. / 6.).abs() < 1e-14);
        let increment = tree.weight().reciprocal(0.);
        let mut variance = LogMomentTree::new_with_degree(2, 0, 2.);
        let square = LogScale::new_parts(
            increment.origin,
            increment.origin_correction,
            2. * increment.log_mass,
        );
        variance.set(0, square, &[]);
        variance.set(1, square, &[]);
        assert!((variance.weight().exp_at_scale_degree(predictor, 2.) - 2. / 36.).abs() < 1e-15);
    }

    #[test]
    fn large_common_entry_sweep_handles_extreme_covariates_without_overflow() {
        let n = 200;
        let stop: Vec<f64> = (0..n).map(|i| (i / 20 + 1) as f64).collect();
        let status: Vec<i32> = (0..n).map(|i| i32::from(i % 2 == 0)).collect();
        let x = Array2::from_shape_fn(
            (n, 2),
            |(i, j)| {
                if j == 0 || i % 2 == 0 { 1e308 } else { -1e308 }
            },
        );
        let weights = vec![1.0; n];
        let log_risk = vec![0.0; n];
        let rows: Vec<usize> = (0..n).collect();
        let sweep = LogRiskSweep {
            stop: &stop,
            entry: None,
            status: &status,
            x: x.view(),
            weights: &weights,
            log_risk: &log_risk,
            rows: &rows,
        };
        let mut visited = 0usize;
        sweep
            .for_each_time(|event| {
                visited += 1;
                assert!(event.mean[0].is_finite() && (event.mean[0] - 1e308).abs() <= 1e295);
                assert!(event.mean[1].is_finite() && event.mean[1].abs() <= 1e295);
                assert!(event.death_mean[0].is_finite());
                assert!(event.nondeath_mean[0].is_finite());
                Ok(())
            })
            .unwrap();
        assert_eq!(visited, 10);
    }
}
