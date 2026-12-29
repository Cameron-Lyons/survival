use crate::core::time_order::total_order_key;
use crate::error::{SurvivalError, SurvivalResult};
use crate::regression::cox_gram::GRAM_MIN_VARIABLES;
use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, ArrayView2, ArrayViewMut2, s};

/// Stable adaptive LSD radix sort on `(key, row)` pairs, falling back to
/// in-place `sort_unstable` when `n < 128` or keys span `>= 4` differing bytes
/// (where comparison sort beats multi-pass radix sort on continuous `f64`s).
pub(crate) fn sort_rows_by_u64_key(items: &mut [(u64, u32)]) {
    let n = items.len();
    if n <= 1 {
        return;
    }
    let first_key = items[0].0;
    let mut sorted = true;
    let mut monotone_idx = true;
    let mut diff = 0u64;
    let mut prev = items[0];
    for &item in &items[1..] {
        if item.0 < prev.0 {
            sorted = false;
        }
        if item.1 <= prev.1 {
            monotone_idx = false;
        }
        prev = item;
        diff |= item.0 ^ first_key;
    }
    if sorted {
        return;
    }
    let active_bytes = (0..64)
        .step_by(8)
        .filter(|&shift| ((diff >> shift) & 0xff) != 0)
        .count();
    if n < 128 || (active_bytes >= 4 && monotone_idx) {
        if monotone_idx {
            items.sort_unstable();
        } else {
            items.sort_by_key(|&(k, _)| k);
        }
        return;
    }
    let mut active_shifts = [0u32; 8];
    let mut n_active = 0usize;
    for shift in (0..64u32).step_by(8) {
        if ((diff >> shift) & 0xff) != 0 {
            active_shifts[n_active] = shift;
            n_active += 1;
        }
    }
    let mut hists = [[0usize; 256]; 8];
    for &(k, _) in items.iter() {
        for p in 0..n_active {
            hists[p][((k >> active_shifts[p]) & 0xff) as usize] += 1;
        }
    }
    let mut buf = vec![(0u64, 0u32); n];
    let mut in_buf = false;
    for p in 0..n_active {
        let shift = active_shifts[p];
        type RadixEntry = (u64, u32);
        let (src, dst): (&[RadixEntry], &mut [RadixEntry]) = if in_buf {
            (&buf, items)
        } else {
            (items, &mut buf)
        };
        let counts = &mut hists[p];
        let mut offset = 0usize;
        for c in counts.iter_mut() {
            let count = *c;
            *c = offset;
            offset += count;
        }
        for &item in src {
            let b = ((item.0 >> shift) & 0xff) as usize;
            let pos = counts[b];
            counts[b] = pos + 1;
            dst[pos] = item;
        }
        in_buf = !in_buf;
    }
    if in_buf {
        items.copy_from_slice(&buf);
    }
}

/// Returns `rows` stably sorted in ascending order of `times[row]`, using
/// adaptive radix sort when `times.len()` fits in `u32`.
pub(crate) fn sort_rows_by_time(times: &[f64], rows: &[usize]) -> Vec<usize> {
    if rows
        .windows(2)
        .all(|w| times[w[0]].total_cmp(&times[w[1]]).is_le())
    {
        return rows.to_vec();
    }
    if u32::try_from(times.len()).is_ok() {
        let mut keyed: Vec<(u64, u32)> = rows
            .iter()
            .map(|&row| (total_order_key(times[row]), row as u32))
            .collect();
        sort_rows_by_u64_key(&mut keyed);
        keyed.into_iter().map(|(_, row)| row as usize).collect()
    } else {
        let mut order = rows.to_vec();
        order.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
        order
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RiskSetSums {
    pub count: usize,
    pub weight: f64,
    pub denom: f64,
    pub a: Vec<f64>,
    pub cmat: Vec<f64>,
}

impl RiskSetSums {
    pub(crate) fn zeros(nvar: usize, second_moments: bool) -> Self {
        Self {
            count: 0,
            weight: 0.0,
            denom: 0.0,
            a: vec![0.0; nvar],
            cmat: if second_moments {
                vec![0.0; nvar * nvar]
            } else {
                Vec::new()
            },
        }
    }

    pub(crate) fn clear(&mut self) {
        self.count = 0;
        self.weight = 0.0;
        self.denom = 0.0;
        self.a.fill(0.0);
        self.cmat.fill(0.0);
    }

    #[inline]
    pub(crate) fn add(&mut self, weight: f64, risk: f64, x: &[f64]) {
        self.count += 1;
        self.weight += weight;
        self.accumulate(risk, x);
    }

    #[inline]
    pub(crate) fn remove(&mut self, weight: f64, risk: f64, x: &[f64]) {
        self.count -= 1;
        if self.count == 0 {
            self.clear();
        } else {
            self.weight -= weight;
            self.accumulate(-risk, x);
        }
    }

    #[inline]
    pub(crate) fn add_scalar_only(&mut self, weight: f64, risk: f64) {
        self.count += 1;
        self.weight += weight;
        self.denom += risk;
    }

    #[inline(always)]
    fn accumulate_first_fixed<const P: usize>(&mut self, risk: f64, x: &[f64]) {
        for (a, &xi) in self.a[..P].iter_mut().zip(&x[..P]) {
            *a += risk * xi;
        }
    }

    #[inline(always)]
    fn accumulate_both_fixed<const P: usize>(&mut self, risk: f64, x: &[f64]) {
        let a = &mut self.a[..P];
        let cmat = &mut self.cmat[..P * P];
        let xv = &x[..P];
        for i in 0..P {
            let ri = risk * xv[i];
            a[i] += ri;
            let base = i * P;
            for j in 0..=i {
                cmat[base + j] += ri * xv[j];
            }
        }
    }

    #[inline]
    fn accumulate(&mut self, risk: f64, x: &[f64]) {
        self.denom += risk;
        let nvar = x.len();
        if self.cmat.is_empty() {
            match nvar {
                0 => {}
                1 => self.accumulate_first_fixed::<1>(risk, x),
                2 => self.accumulate_first_fixed::<2>(risk, x),
                3 => self.accumulate_first_fixed::<3>(risk, x),
                4 => self.accumulate_first_fixed::<4>(risk, x),
                _ => {
                    for (a, &xi) in self.a.iter_mut().zip(x) {
                        *a += risk * xi;
                    }
                }
            }
            return;
        }
        match nvar {
            0 => {}
            1 => self.accumulate_both_fixed::<1>(risk, x),
            2 => self.accumulate_both_fixed::<2>(risk, x),
            3 => self.accumulate_both_fixed::<3>(risk, x),
            4 => self.accumulate_both_fixed::<4>(risk, x),
            _ => {
                for (i, (a, &xi)) in self.a.iter_mut().zip(x).enumerate() {
                    let risk_xi = risk * xi;
                    *a += risk_xi;
                    for (c, &xj) in self.cmat[i * nvar..i * nvar + i + 1].iter_mut().zip(x) {
                        *c += risk_xi * xj;
                    }
                }
            }
        }
    }

    /// Batched update for `rows` with signed risk factors (`sign = +1.0` for add, `-1.0` for remove)
    /// using BLAS GEMM for `cmat` when `nvar >= GRAM_MIN_VARIABLES`.
    fn accumulate_batch(
        &mut self,
        batch_rows: &[usize],
        weights: &[f64],
        risks: &[f64],
        x_flat: &[f64],
        nvar: usize,
        sign: f64,
        bx: &mut Array2<f64>,
        bwx: &mut Array2<f64>,
    ) {
        if batch_rows.is_empty() {
            return;
        }
        if sign < 0.0 && self.count == batch_rows.len() {
            self.clear();
            return;
        }
        if sign > 0.0 {
            self.count += batch_rows.len();
        } else {
            self.count -= batch_rows.len();
        }
        let block_cap = bx.nrows();
        let mut offset = 0;
        while offset < batch_rows.len() {
            let len = (batch_rows.len() - offset).min(block_cap);
            let slice = &batch_rows[offset..offset + len];
            let bx_slice = bx.as_slice_mut().expect("contiguous");
            let bwx_slice = bwx.as_slice_mut().expect("contiguous");
            for (r, &row) in slice.iter().enumerate() {
                let w = weights[row];
                let wr = w * risks[row];
                self.weight += sign * w;
                let signed_risk = sign * wr;
                self.denom += signed_risk;
                let xr = &x_flat[row * nvar..(row + 1) * nvar];
                let dst_x = &mut bx_slice[r * nvar..(r + 1) * nvar];
                let dst_wx = &mut bwx_slice[r * nvar..(r + 1) * nvar];
                for (a, (&xi, (dx, dwx))) in self
                    .a
                    .iter_mut()
                    .zip(xr.iter().zip(dst_x.iter_mut().zip(dst_wx.iter_mut())))
                {
                    let rxi = signed_risk * xi;
                    *a += rxi;
                    *dx = xi;
                    *dwx = rxi;
                }
            }
            let bx_view = bx.slice(s![..len, ..]);
            let bwx_view = bwx.slice(s![..len, ..]);
            let mut cmat_view = ArrayViewMut2::from_shape((nvar, nvar), &mut self.cmat)
                .expect("cmat has nvar * nvar entries");
            general_mat_mul(1.0, &bx_view.t(), &bwx_view, 1.0, &mut cmat_view);
            offset += len;
        }
    }

    fn rescale(&mut self, factor: f64) {
        self.denom *= factor;
        for sum in self.a.iter_mut().chain(&mut self.cmat) {
            *sum *= factor;
        }
    }
}

#[derive(Debug)]
pub(crate) struct RecenteredRiskSet {
    pub sums: RiskSetSums,
    etasum: f64,
    pub recenter: f64,
    pub rescales: i32,
}

impl RecenteredRiskSet {
    pub(crate) fn new(nvar: usize) -> Self {
        Self {
            sums: RiskSetSums::zeros(nvar, true),
            etasum: 0.0,
            recenter: 0.0,
            rescales: 0,
        }
    }

    pub(crate) fn restart(&mut self) {
        self.clear();
        self.recenter = 0.0;
    }

    pub(crate) fn clear(&mut self) {
        self.sums.clear();
        self.etasum = 0.0;
    }

    #[inline]
    pub(crate) fn risk(&self, eta: f64, weight: f64) -> f64 {
        (eta - self.recenter).exp() * weight
    }

    #[inline]
    pub(crate) fn add(&mut self, eta: f64, weight: f64, x: &[f64]) -> SurvivalResult<()> {
        self.etasum += eta;
        let mean = self.etasum / (self.sums.count + 1) as f64;
        if (mean - self.recenter).abs() > 200.0 {
            let shift = mean - self.recenter;
            self.recenter = mean;
            self.rescales += 1;
            if self.sums.denom > 0.0 {
                if shift.abs() > 709.0 {
                    return Err(SurvivalError::computation("exp overflow due to covariates"));
                }
                self.sums.rescale((-shift).exp());
            }
        }
        self.sums.add(weight, self.risk(eta, weight), x);
        Ok(())
    }

    #[inline]
    pub(crate) fn remove(&mut self, eta: f64, weight: f64, x: &[f64]) {
        self.sums.remove(weight, self.risk(eta, weight), x);
        self.etasum = if self.sums.count == 0 {
            0.0
        } else {
            self.etasum - eta
        };
    }
}

pub(crate) fn spans_a_death(
    rows: &[usize],
    stop: &[f64],
    entry: &[f64],
    status: &[i32],
) -> Vec<bool> {
    let mut spans = vec![false; rows.len()];
    let mut last_death = f64::NEG_INFINITY;
    let mut end = 0;
    while end < rows.len() {
        let start = end;
        let time = stop[rows[start]];
        while end < rows.len() && stop[rows[end]] == time {
            end += 1;
        }
        if rows[start..end].iter().any(|&row| status[row] == 1) {
            last_death = time;
        }
        for (spans, &row) in spans[start..end].iter_mut().zip(&rows[start..end]) {
            *spans = entry[row] < last_death;
        }
    }
    spans
}

#[derive(Debug)]
pub(crate) struct DeathTime<'a> {
    pub time: f64,
    pub deaths: &'a [usize],
    pub risk_set: &'a RiskSetSums,
    pub tied: &'a RiskSetSums,
}

impl DeathTime<'_> {
    pub fn ndead(&self) -> usize {
        self.deaths.len()
    }

    pub fn efron_denom(&self, j: usize) -> f64 {
        self.risk_set.denom - self.tied.denom * j as f64 / self.ndead() as f64
    }

    pub fn efron_a(&self, j: usize, i: usize) -> f64 {
        self.risk_set.a[i] - self.tied.a[i] * j as f64 / self.ndead() as f64
    }

    pub fn efron_cmat(&self, j: usize, i: usize, k: usize) -> f64 {
        let index = i * self.risk_set.a.len() + k;
        self.risk_set.cmat[index] - self.tied.cmat[index] * j as f64 / self.ndead() as f64
    }
}

pub(crate) struct StratumSweep<'a> {
    pub stop: &'a [f64],
    pub entry: Option<&'a [f64]>,
    pub status: &'a [i32],
    pub x: ArrayView2<'a, f64>,
    pub weights: &'a [f64],
    pub risk: &'a [f64],
    pub rows: &'a [usize],
    pub second_moments: bool,
}

impl StratumSweep<'_> {
    pub fn for_each_death_time(&self, visit: impl FnMut(&DeathTime<'_>)) {
        self.for_each_death_time_opts(true, visit);
    }

    pub fn for_each_death_time_opts(
        &self,
        tied_moments: bool,
        mut visit: impl FnMut(&DeathTime<'_>),
    ) {
        let nvar = self.x.ncols();
        let x = self.x.as_standard_layout();
        let x = x.as_slice().expect("standard layout");
        let row_x = |row: usize| &x[row * nvar..(row + 1) * nvar];
        let rows = self.rows;
        let (joining, leaving) = match self.entry {
            Some(entry) => {
                let spans = spans_a_death(rows, self.stop, entry, self.status);
                let joining: Vec<usize> = rows
                    .iter()
                    .zip(&spans)
                    .rev()
                    .filter_map(|(&row, &spans)| spans.then_some(row))
                    .collect();
                let leaving = if u32::try_from(self.stop.len()).is_ok() {
                    let mut keyed: Vec<(u64, u32)> = joining
                        .iter()
                        .map(|&row| (!total_order_key(entry[row]), row as u32))
                        .collect();
                    sort_rows_by_u64_key(&mut keyed);
                    keyed.into_iter().map(|(_, row)| row as usize).collect()
                } else {
                    let mut leaving = joining.clone();
                    leaving.sort_by(|&l, &r| entry[r].total_cmp(&entry[l]));
                    leaving
                };
                (joining, leaving)
            }
            None => (rows.iter().rev().copied().collect(), Vec::new()),
        };
        let mut risk_set = RiskSetSums::zeros(nvar, self.second_moments);
        let mut tied = RiskSetSums::zeros(nvar, self.second_moments && tied_moments);
        let use_batch_gram = self.second_moments && nvar >= GRAM_MIN_VARIABLES;
        let batch_cap = 2048.min(rows.len().max(1));
        let mut bx = if use_batch_gram {
            Array2::zeros((batch_cap, nvar))
        } else {
            Array2::zeros((0, 0))
        };
        let mut bwx = if use_batch_gram {
            Array2::zeros((batch_cap, nvar))
        } else {
            Array2::zeros((0, 0))
        };
        let (mut joined, mut left) = (0, 0);
        let mut deaths = Vec::new();
        let mut end = rows.len();
        while end > 0 {
            let time = self.stop[rows[end - 1]];
            let mut start = end - 1;
            while start > 0 && self.stop[rows[start - 1]] == time {
                start -= 1;
            }
            let tied_rows = &rows[start..end];
            end = start;
            deaths.clear();
            deaths.extend(
                tied_rows
                    .iter()
                    .copied()
                    .filter(|&row| self.status[row] == 1),
            );
            if deaths.is_empty() {
                continue;
            }
            if let Some(entry) = self.entry {
                let left_start = left;
                while left < leaving.len() && entry[leaving[left]] >= time {
                    left += 1;
                }
                let batch = &leaving[left_start..left];
                if use_batch_gram && batch.len() >= 8 {
                    risk_set.accumulate_batch(
                        batch,
                        self.weights,
                        self.risk,
                        x,
                        nvar,
                        -1.0,
                        &mut bx,
                        &mut bwx,
                    );
                } else {
                    for &row in batch {
                        risk_set.remove(
                            self.weights[row],
                            self.weights[row] * self.risk[row],
                            row_x(row),
                        );
                    }
                }
            }
            let joined_start = joined;
            while joined < joining.len() && self.stop[joining[joined]] >= time {
                joined += 1;
            }
            let batch = &joining[joined_start..joined];
            if use_batch_gram && batch.len() >= 8 {
                risk_set.accumulate_batch(
                    batch,
                    self.weights,
                    self.risk,
                    x,
                    nvar,
                    1.0,
                    &mut bx,
                    &mut bwx,
                );
            } else {
                for &row in batch {
                    risk_set.add(
                        self.weights[row],
                        self.weights[row] * self.risk[row],
                        row_x(row),
                    );
                }
            }
            tied.clear();
            if !tied_moments {
                for &row in &deaths {
                    tied.add_scalar_only(self.weights[row], self.weights[row] * self.risk[row]);
                }
            } else if use_batch_gram && deaths.len() >= 8 {
                tied.accumulate_batch(
                    &deaths,
                    self.weights,
                    self.risk,
                    x,
                    nvar,
                    1.0,
                    &mut bx,
                    &mut bwx,
                );
            } else {
                for &row in &deaths {
                    tied.add(
                        self.weights[row],
                        self.weights[row] * self.risk[row],
                        row_x(row),
                    );
                }
            }
            visit(&DeathTime {
                time,
                deaths: &deaths,
                risk_set: &risk_set,
                tied: &tied,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    #[test]
    fn sweep_visits_death_times_with_the_correct_risk_sets() {
        let stop = [1.0, 2.0, 2.0, 3.0, 4.0];
        let entry = [0.0, 0.0, 1.5, 0.0, 2.5];
        let status = [1, 1, 1, 0, 1];
        let x = arr2(&[[1.0], [2.0], [3.0], [4.0], [5.0]]);
        let weights = [1.0, 2.0, 1.0, 1.0, 1.0];
        let risk = [1.0; 5];
        let rows = [0usize, 1, 2, 3, 4];
        let sweep = StratumSweep {
            stop: &stop,
            entry: Some(&entry),
            status: &status,
            x: x.view(),
            weights: &weights,
            risk: &risk,
            rows: &rows,
            second_moments: true,
        };
        let mut visited = Vec::new();
        sweep.for_each_death_time(|death| {
            visited.push((
                death.time,
                death.deaths.to_vec(),
                death.risk_set.count,
                death.risk_set.denom,
                death.risk_set.a[0],
                death.tied.denom,
            ));
        });
        assert_eq!(visited[0], (4.0, vec![4], 1, 1.0, 5.0, 1.0));
        assert_eq!(visited[1], (2.0, vec![1, 2], 3, 4.0, 11.0, 3.0));
        assert_eq!(visited[2], (1.0, vec![0], 3, 4.0, 9.0, 1.0));
    }

    #[test]
    fn right_censored_sweep_keeps_everyone_with_a_later_stop() {
        let stop = [1.0, 2.0, 2.0];
        let status = [1, 1, 0];
        let x = arr2(&[[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]]);
        let weights = [1.0; 3];
        let risk = [1.0, 2.0, 3.0];
        let rows = [0usize, 1, 2];
        let sweep = StratumSweep {
            stop: &stop,
            entry: None,
            status: &status,
            x: x.view(),
            weights: &weights,
            risk: &risk,
            rows: &rows,
            second_moments: true,
        };
        let mut seen = 0;
        sweep.for_each_death_time(|death| {
            seen += 1;
            if death.time == 2.0 {
                assert_eq!(death.risk_set.denom, 5.0);
                assert_eq!(death.tied.denom, 2.0);
                assert_eq!(death.risk_set.cmat[2], 12.0);
                assert!((death.efron_denom(0) - 5.0).abs() < 1e-12);
            } else {
                assert_eq!(death.risk_set.denom, 6.0);
            }
        });
        assert_eq!(seen, 2);
    }

    #[test]
    fn rows_spanning_no_death_never_join_and_emptied_sets_restart_from_zero() {
        let stop = [1.0, 2.0, 3.0, 1.8, 2.0];
        let entry = [0.0, 1.0, 2.0, 1.2, 0.0];
        let status = [1, 1, 1, 0, 0];
        let x = arr2(&[[1.0], [2.0], [3.0], [4.0], [5.0]]);
        let weights = [1.0; 5];
        let risk = [1.0, 0.5, 1e300, 7.0, 0.25];
        let rows = [0usize, 3, 1, 4, 2];
        assert_eq!(
            spans_a_death(&rows, &stop, &entry, &status),
            vec![true, false, true, true, true]
        );
        let sweep = StratumSweep {
            stop: &stop,
            entry: Some(&entry),
            status: &status,
            x: x.view(),
            weights: &weights,
            risk: &risk,
            rows: &rows,
            second_moments: true,
        };
        let mut visited = Vec::new();
        sweep.for_each_death_time(|death| {
            let cmat = death.risk_set.cmat[0];
            visited.push((death.time, death.risk_set.count, death.risk_set.denom, cmat));
        });
        assert_eq!(visited[0], (3.0, 1, 1e300, 1e300 * 3.0 * 3.0));
        assert_eq!(visited[1], (2.0, 2, 0.75, 2.0 + 6.25));
        assert_eq!(visited[2], (1.0, 2, 1.25, 1.0 + 6.25));
    }

    #[test]
    fn recentering_keeps_huge_linear_predictors_in_range() {
        let mut set = RecenteredRiskSet::new(1);
        set.restart();
        set.add(-750.0, 1.0, &[1.0]).unwrap();
        set.add(-749.0, 2.0, &[2.0]).unwrap();
        assert_eq!(set.rescales, 1);
        assert_eq!(set.recenter, -750.0);
        let (e, e2) = (1.0, 2.0 * 1f64.exp());
        assert!((set.sums.denom - (e + e2)).abs() < 1e-12);
        assert!((set.sums.a[0] - (e + 2.0 * e2)).abs() < 1e-12);
        set.remove(-750.0, 1.0, &[1.0]);
        assert!((set.sums.denom - e2).abs() < 1e-12);
        set.remove(-749.0, 2.0, &[2.0]);
        assert_eq!((set.sums.count, set.sums.denom), (0, 0.0));

        let mut set = RecenteredRiskSet::new(1);
        set.restart();
        set.add(0.0, 1.0, &[0.0]).unwrap();
        let error = set.add(2000.0, 1.0, &[0.0]).unwrap_err();
        assert!(error.to_string().contains("exp overflow due to covariates"));
    }
}
