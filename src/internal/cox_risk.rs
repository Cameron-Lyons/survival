#[derive(Debug, Clone)]
pub(crate) struct CoxRiskSetData {
    pub(crate) cumsum_exp_eta: Vec<f64>,
    pub(crate) cumsum_weighted_x: Vec<f64>,
    pub(crate) cumsum_weighted_x_sq: Vec<f64>,
    pub(crate) risk_set_pos: Vec<usize>,
}

impl CoxRiskSetData {
    pub(crate) fn with_capacity(_n: usize, _p: usize) -> Self {
        Self {
            cumsum_exp_eta: Vec::new(),
            cumsum_weighted_x: Vec::new(),
            cumsum_weighted_x_sq: Vec::new(),
            risk_set_pos: Vec::new(),
        }
    }

    fn resize_for(&mut self, n: usize, p: usize) {
        self.cumsum_exp_eta.resize(n, 0.0);
        self.cumsum_weighted_x.resize(n * p, 0.0);
        self.cumsum_weighted_x_sq.resize(n * p, 0.0);
        self.risk_set_pos.resize(n, 0);
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CoxRiskSetFirstOrderData {
    pub(crate) cumsum_exp_eta: Vec<f64>,
    pub(crate) cumsum_weighted_x: Vec<f64>,
    pub(crate) risk_set_pos: Vec<usize>,
}

impl CoxRiskSetFirstOrderData {
    pub(crate) fn with_capacity(_n: usize, _p: usize) -> Self {
        Self {
            cumsum_exp_eta: Vec::new(),
            cumsum_weighted_x: Vec::new(),
            risk_set_pos: Vec::new(),
        }
    }

    fn resize_for(&mut self, n: usize, p: usize) {
        self.cumsum_exp_eta.resize(n, 0.0);
        self.cumsum_weighted_x.resize(n * p, 0.0);
        self.risk_set_pos.resize(n, 0);
    }
}

fn ensure_sorted_desc_indices(sorted_indices: &mut Vec<usize>, time: &[f64]) {
    let n = time.len();
    let already_sorted = sorted_indices.len() == n
        && sorted_indices.windows(2).all(|w| {
            let ord = time[w[1]].total_cmp(&time[w[0]]);
            ord.is_lt() || (ord.is_eq() && w[0] < w[1])
        });
    if !already_sorted {
        sorted_indices.clear();
        sorted_indices.extend(0..n);
        sorted_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]).then_with(|| a.cmp(&b)));
    }
}

fn build_block_ends(time: &[f64], sorted_indices: &[usize], block_ends: &mut Vec<usize>) {
    let n = sorted_indices.len();
    block_ends.clear();
    let mut start = 0;
    while start < n {
        let current_time = time[sorted_indices[start]];
        let mut end = start + 1;
        while end < n && crate::constants::same_time(time[sorted_indices[end]], current_time) {
            end += 1;
        }
        block_ends.push(end);
        start = end;
    }
}

fn fill_risk_set_pos(time: &[f64], sorted_indices: &[usize], risk_set_pos: &mut [usize]) {
    let n = sorted_indices.len();
    let mut start = 0;
    while start < n {
        let current_time = time[sorted_indices[start]];
        let mut end = start + 1;
        while end < n && crate::constants::same_time(time[sorted_indices[end]], current_time) {
            end += 1;
        }
        let pos = end - 1;
        for &idx in &sorted_indices[start..end] {
            risk_set_pos[idx] = pos;
        }
        start = end;
    }
}

#[derive(Debug, Default)]
pub(crate) struct CoxRiskSetScratch {
    order: CoxRiskOrder,
    running_x: Vec<f64>,
    running_x_sq: Vec<f64>,
}

impl CoxRiskSetScratch {
    pub(crate) fn with_capacity(n: usize, _p: usize) -> Self {
        Self {
            order: CoxRiskOrder {
                sorted_indices: Vec::with_capacity(n),
                block_ends: Vec::with_capacity(n),
            },
            running_x: Vec::new(),
            running_x_sq: Vec::new(),
        }
    }

    fn ensure_order(&mut self, time: &[f64]) {
        ensure_sorted_desc_indices(&mut self.order.sorted_indices, time);
        build_block_ends(time, &self.order.sorted_indices, &mut self.order.block_ends);
    }
}

#[derive(Debug, Default)]
pub(crate) struct CoxRiskSetFirstOrderScratch {
    order: CoxRiskOrder,
    running_x: Vec<f64>,
    ws: CoxRiskWorkspace,
}

impl CoxRiskSetFirstOrderScratch {
    pub(crate) fn with_capacity(n: usize, _p: usize) -> Self {
        Self {
            order: CoxRiskOrder {
                sorted_indices: Vec::with_capacity(n),
                block_ends: Vec::with_capacity(n),
            },
            running_x: Vec::new(),
            ws: CoxRiskWorkspace::with_capacity(n, 0),
        }
    }

    fn ensure_order(&mut self, time: &[f64]) {
        ensure_sorted_desc_indices(&mut self.order.sorted_indices, time);
        build_block_ends(time, &self.order.sorted_indices, &mut self.order.block_ends);
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct CoxRiskOrder {
    pub(crate) sorted_indices: Vec<usize>,
    pub(crate) block_ends: Vec<usize>,
}

impl CoxRiskOrder {
    pub(crate) fn from_times(time: &[f64]) -> Self {
        let n = time.len();
        let mut sorted_indices: Vec<usize> = (0..n).collect();
        sorted_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]).then_with(|| a.cmp(&b)));
        let mut block_ends = Vec::with_capacity(n);
        build_block_ends(time, &sorted_indices, &mut block_ends);
        Self {
            sorted_indices,
            block_ends,
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct CoxRiskWorkspace {
    pub(crate) block_risk_sum: Vec<f64>,
    pub(crate) block_event_wt: Vec<f64>,
    pub(crate) block_cum_haz: Vec<f64>,
    pub(crate) grad_weights: Vec<f64>,
    pub(crate) running_s1: Vec<f64>,
}

impl CoxRiskWorkspace {
    pub(crate) fn with_capacity(n: usize, p: usize) -> Self {
        Self {
            block_risk_sum: Vec::with_capacity(n),
            block_event_wt: Vec::with_capacity(n),
            block_cum_haz: Vec::with_capacity(n),
            grad_weights: Vec::with_capacity(n),
            running_s1: Vec::with_capacity(p),
        }
    }
}

pub(crate) fn compute_cox_deviance_ordered(
    order: &CoxRiskOrder,
    status: &[i32],
    weights: &[f64],
    eta: &[f64],
    shift: f64,
    exp_eta: &[f64],
) -> f64 {
    let mut running_exp = 0.0;
    let mut loglik = 0.0;
    let mut start = 0;
    for &end in &order.block_ends {
        for &idx in &order.sorted_indices[start..end] {
            running_exp += weights[idx] * exp_eta[idx];
        }
        if running_exp > 0.0 {
            let ln_risk = running_exp.ln();
            for &idx in &order.sorted_indices[start..end] {
                if status[idx] == 1 {
                    loglik += weights[idx] * (eta[idx] - shift - ln_risk);
                }
            }
        }
        start = end;
    }
    -2.0 * loglik
}

pub(crate) fn compute_cox_deviance_with_scratch(
    time: &[f64],
    status: &[i32],
    weights: &[f64],
    eta: &[f64],
    shift: f64,
    exp_eta: &[f64],
    scratch: &mut CoxRiskSetScratch,
) -> f64 {
    scratch.ensure_order(time);
    compute_cox_deviance_ordered(&scratch.order, status, weights, eta, shift, exp_eta)
}

#[inline]
fn compute_cox_gradient_core(
    order: &CoxRiskOrder,
    x: &[f64],
    n: usize,
    p: usize,
    gradient: &mut [f64],
    ws: &mut CoxRiskWorkspace,
    row_at: impl Fn(usize, usize) -> (i32, f64, f64),
) {
    debug_assert_eq!(x.len(), n * p);
    debug_assert_eq!(gradient.len(), p);
    gradient.fill(0.0);
    if n == 0 || p == 0 {
        return;
    }

    let n_blocks = order.block_ends.len();
    ws.block_risk_sum.resize(n_blocks, 0.0);
    ws.block_event_wt.resize(n_blocks, 0.0);
    ws.grad_weights.resize(n, 0.0);

    let mut running_exp = 0.0;
    let mut start = 0;
    for (b, &end) in order.block_ends.iter().enumerate() {
        let mut ev_wt = 0.0;
        for r in start..end {
            let (st, w, e) = row_at(r, order.sorted_indices[r]);
            running_exp += w * e;
            if st == 1 {
                ev_wt += w;
            }
        }
        ws.block_risk_sum[b] = running_exp;
        ws.block_event_wt[b] = ev_wt;
        start = end;
    }

    let mut cum_haz = 0.0;
    for b in (0..n_blocks).rev() {
        let end = order.block_ends[b];
        let b_start = if b == 0 { 0 } else { order.block_ends[b - 1] };
        let r_b = ws.block_risk_sum[b];
        if r_b > 0.0 {
            cum_haz += ws.block_event_wt[b] / r_b;
        }
        for r in b_start..end {
            let idx = order.sorted_indices[r];
            let (st, w, e) = row_at(r, idx);
            let is_ev = st == 1 && r_b > 0.0;
            ws.grad_weights[idx] = w * (f64::from(u8::from(is_ev)) - e * cum_haz);
        }
    }

    for (row, &gw) in x.chunks_exact(p).zip(ws.grad_weights.iter()) {
        if gw == 0.0 {
            continue;
        }
        for (g, &xval) in gradient.iter_mut().zip(row.iter()) {
            *g += gw * xval;
        }
    }
}

pub(crate) fn compute_cox_gradient_with_first_order_scratch(
    x: &[f64],
    n: usize,
    p: usize,
    time: &[f64],
    status: &[i32],
    weights: &[f64],
    exp_eta: &[f64],
    gradient: &mut [f64],
    scratch: &mut CoxRiskSetFirstOrderScratch,
) {
    scratch.ensure_order(time);
    compute_cox_gradient_ordered(
        &scratch.order,
        x,
        n,
        p,
        status,
        weights,
        exp_eta,
        gradient,
        &mut scratch.ws,
    );
}

pub(crate) fn compute_cox_gradient_ordered(
    order: &CoxRiskOrder,
    x: &[f64],
    n: usize,
    p: usize,
    status: &[i32],
    weights: &[f64],
    exp_eta: &[f64],
    gradient: &mut [f64],
    ws: &mut CoxRiskWorkspace,
) {
    compute_cox_gradient_core(order, x, n, p, gradient, ws, |_, idx| {
        (status[idx], weights[idx], exp_eta[idx])
    });
}

pub(crate) fn compute_cox_gradient_ordered_sorted_exp(
    order: &CoxRiskOrder,
    x: &[f64],
    n: usize,
    p: usize,
    status_sorted: &[i32],
    weights_sorted: &[f64],
    exp_eta_sorted: &[f64],
    gradient: &mut [f64],
    ws: &mut CoxRiskWorkspace,
) {
    compute_cox_gradient_core(order, x, n, p, gradient, ws, |r, _| {
        (status_sorted[r], weights_sorted[r], exp_eta_sorted[r])
    });
}

pub(crate) fn compute_cox_gradient_hessian_packed_sorted(
    block_ends: &[usize],
    x_sorted: &[f64],
    k: usize,
    status_sorted: &[i32],
    weights_sorted: &[f64],
    exp_eta_sorted: &[f64],
    gradient: &mut [f64],
    hessian_diag: &mut [f64],
    ws: &mut CoxRiskWorkspace,
) {
    debug_assert_eq!(gradient.len(), k);
    debug_assert_eq!(hessian_diag.len(), k);
    gradient.fill(0.0);
    hessian_diag.fill(0.0);
    if k == 0 || status_sorted.is_empty() {
        return;
    }

    let n_blocks = block_ends.len();
    ws.block_risk_sum.resize(n_blocks, 0.0);
    ws.block_event_wt.resize(n_blocks, 0.0);
    ws.block_cum_haz.resize(n_blocks, 0.0);
    ws.running_s1.resize(k, 0.0);
    ws.running_s1.fill(0.0);

    let mut running_exp = 0.0;
    let mut start = 0;
    for (b, &end) in block_ends.iter().enumerate() {
        let mut ev_wt = 0.0;
        for r in start..end {
            running_exp += weights_sorted[r] * exp_eta_sorted[r];
            if status_sorted[r] == 1 {
                ev_wt += weights_sorted[r];
            }
        }
        ws.block_risk_sum[b] = running_exp;
        ws.block_event_wt[b] = ev_wt;
        start = end;
    }

    let mut cum_haz = 0.0;
    for b in (0..n_blocks).rev() {
        let r_b = ws.block_risk_sum[b];
        if r_b > 0.0 {
            cum_haz += ws.block_event_wt[b] / r_b;
        }
        ws.block_cum_haz[b] = cum_haz;
    }

    let running_s1 = &mut ws.running_s1[..k];
    let grad = &mut gradient[..k];
    let hess = &mut hessian_diag[..k];

    let mut start = 0;
    for (b, &end) in block_ends.iter().enumerate() {
        let r_b = ws.block_risk_sum[b];
        let d_b = ws.block_event_wt[b];
        let h_b = ws.block_cum_haz[b];

        for r in start..end {
            let row = &x_sorted[r * k..(r + 1) * k];
            let w = weights_sorted[r];
            let we = w * exp_eta_sorted[r];
            let u = we * h_b;
            let g_coeff = if status_sorted[r] == 1 && r_b > 0.0 {
                w - u
            } else {
                -u
            };
            for j in 0..k {
                let xval = row[j];
                running_s1[j] += we * xval;
                grad[j] += g_coeff * xval;
                hess[j] += u * xval * xval;
            }
        }

        if d_b > 0.0 && r_b > 0.0 {
            let inv_r = 1.0 / r_b;
            let use_mul = inv_r.is_finite();
            for (h, &s1) in hess.iter_mut().zip(running_s1.iter()) {
                let x_bar = if use_mul { s1 * inv_r } else { s1 / r_b };
                *h -= d_b * x_bar * x_bar;
            }
        }

        start = end;
    }
}

pub(crate) fn cox_risk_shift(eta: &[f64], weights: &[f64]) -> f64 {
    let shift = eta
        .iter()
        .zip(weights.iter())
        .filter_map(|(&eta_i, &weight)| (weight > 0.0 && eta_i.is_finite()).then_some(eta_i))
        .fold(f64::NEG_INFINITY, f64::max);

    if shift.is_finite() { shift } else { 0.0 }
}

#[cfg(test)]
pub(crate) fn shifted_exp_eta(eta: &[f64], weights: &[f64]) -> Vec<f64> {
    let shift = cox_risk_shift(eta, weights);
    shifted_exp_eta_with_shift(eta, weights, shift)
}

#[cfg(test)]
pub(crate) fn shifted_exp_eta_with_shift(eta: &[f64], weights: &[f64], shift: f64) -> Vec<f64> {
    eta.iter()
        .zip(weights.iter())
        .map(|(&eta_i, &weight)| {
            if weight > 0.0 {
                (eta_i - shift).exp()
            } else {
                0.0
            }
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn precompute_cox_risk_set_cumsum(
    x: &[f64],
    n: usize,
    p: usize,
    time: &[f64],
    weights: &[f64],
    exp_eta: &[f64],
) -> CoxRiskSetData {
    let mut risk_data = CoxRiskSetData::with_capacity(n, p);
    let mut scratch = CoxRiskSetScratch::with_capacity(n, p);
    precompute_cox_risk_set_cumsum_into(
        x,
        n,
        p,
        time,
        weights,
        exp_eta,
        &mut risk_data,
        &mut scratch,
    );
    risk_data
}

pub(crate) fn precompute_cox_risk_set_cumsum_into(
    x: &[f64],
    n: usize,
    p: usize,
    time: &[f64],
    weights: &[f64],
    exp_eta: &[f64],
    risk_data: &mut CoxRiskSetData,
    scratch: &mut CoxRiskSetScratch,
) {
    debug_assert_eq!(x.len(), n * p);
    risk_data.resize_for(n, p);
    scratch.running_x.resize(p, 0.0);
    scratch.running_x.fill(0.0);
    scratch.running_x_sq.resize(p, 0.0);
    scratch.running_x_sq.fill(0.0);
    ensure_sorted_desc_indices(&mut scratch.order.sorted_indices, time);

    let mut running_exp = 0.0;
    for (pos, &idx) in scratch.order.sorted_indices.iter().enumerate() {
        let weighted_exp = weights[idx] * exp_eta[idx];
        running_exp += weighted_exp;

        for col in 0..p {
            let xij = x[idx * p + col];
            scratch.running_x[col] += weighted_exp * xij;
            scratch.running_x_sq[col] += weighted_exp * xij * xij;
        }

        risk_data.cumsum_exp_eta[pos] = running_exp;
        let row_start = pos * p;
        risk_data.cumsum_weighted_x[row_start..row_start + p].copy_from_slice(&scratch.running_x);
        risk_data.cumsum_weighted_x_sq[row_start..row_start + p]
            .copy_from_slice(&scratch.running_x_sq);
    }

    fill_risk_set_pos(
        time,
        &scratch.order.sorted_indices,
        &mut risk_data.risk_set_pos,
    );
}

pub(crate) fn precompute_cox_risk_set_first_order_cumsum_into(
    x: &[f64],
    n: usize,
    p: usize,
    time: &[f64],
    weights: &[f64],
    exp_eta: &[f64],
    risk_data: &mut CoxRiskSetFirstOrderData,
    scratch: &mut CoxRiskSetFirstOrderScratch,
) {
    debug_assert_eq!(x.len(), n * p);
    risk_data.resize_for(n, p);
    scratch.running_x.resize(p, 0.0);
    scratch.running_x.fill(0.0);
    ensure_sorted_desc_indices(&mut scratch.order.sorted_indices, time);

    let mut running_exp = 0.0;
    for (pos, &idx) in scratch.order.sorted_indices.iter().enumerate() {
        let weighted_exp = weights[idx] * exp_eta[idx];
        running_exp += weighted_exp;

        for col in 0..p {
            scratch.running_x[col] += weighted_exp * x[idx * p + col];
        }

        risk_data.cumsum_exp_eta[pos] = running_exp;
        let row_start = pos * p;
        risk_data.cumsum_weighted_x[row_start..row_start + p].copy_from_slice(&scratch.running_x);
    }

    fill_risk_set_pos(
        time,
        &scratch.order.sorted_indices,
        &mut risk_data.risk_set_pos,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cox_risk_shift_ignores_zero_weight_and_non_finite_values() {
        let eta = [1.0, 5.0, f64::INFINITY, 3.0];
        let weights = [1.0, 0.0, 1.0, 2.0];

        assert_eq!(cox_risk_shift(&eta, &weights), 3.0);
        assert_eq!(cox_risk_shift(&[f64::INFINITY], &[1.0]), 0.0);
        assert_eq!(cox_risk_shift(&[10.0], &[0.0]), 0.0);
    }

    #[test]
    fn shifted_exp_eta_skips_zero_weight_values() {
        let eta = [2.0, f64::INFINITY, 4.0];
        let weights = [1.0, 0.0, 0.0];

        assert_eq!(shifted_exp_eta(&eta, &weights), vec![1.0, 0.0, 0.0]);
    }

    #[test]
    fn precompute_cox_risk_set_cumsum_ignores_zero_weight_non_finite_eta() {
        let x = [1.0, 2.0];
        let time = [1.0, 2.0];
        let weights = [1.0, 0.0];
        let eta = [0.0, f64::INFINITY];
        let exp_eta = shifted_exp_eta(&eta, &weights);

        let risk_data = precompute_cox_risk_set_cumsum(&x, 2, 1, &time, &weights, &exp_eta);

        assert_eq!(risk_data.cumsum_exp_eta, vec![0.0, 1.0]);
        assert_eq!(risk_data.cumsum_weighted_x, vec![0.0, 1.0]);
    }

    #[test]
    fn precompute_cox_risk_set_cumsum_groups_equal_times() {
        let x = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
        let time = [1.0, 2.0, 2.0];
        let weights = [1.0, 1.0, 1.0];
        let exp_eta = [1.0, 1.0, 1.0];

        let risk_data = precompute_cox_risk_set_cumsum(&x, 3, 2, &time, &weights, &exp_eta);

        assert_eq!(risk_data.cumsum_exp_eta, vec![1.0, 2.0, 3.0]);
        assert_eq!(risk_data.risk_set_pos, vec![2, 1, 1]);
        assert_eq!(risk_data.cumsum_weighted_x[2..4], [5.0, 50.0]);
        assert_eq!(risk_data.cumsum_weighted_x_sq[2..4], [13.0, 1300.0]);
    }

    #[test]
    fn precompute_cox_risk_set_first_order_cumsum_groups_equal_times() {
        let x = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
        let time = [1.0, 2.0, 2.0];
        let weights = [1.0, 1.0, 1.0];
        let exp_eta = [1.0, 1.0, 1.0];
        let mut risk_data = CoxRiskSetFirstOrderData::with_capacity(3, 2);
        let mut scratch = CoxRiskSetFirstOrderScratch::with_capacity(3, 2);

        precompute_cox_risk_set_first_order_cumsum_into(
            &x,
            3,
            2,
            &time,
            &weights,
            &exp_eta,
            &mut risk_data,
            &mut scratch,
        );

        assert_eq!(risk_data.cumsum_exp_eta, vec![1.0, 2.0, 3.0]);
        assert_eq!(risk_data.risk_set_pos, vec![2, 1, 1]);
        assert_eq!(risk_data.cumsum_weighted_x[2..4], [5.0, 50.0]);
    }

    #[test]
    fn precompute_cox_risk_set_cumsum_into_reuses_buffers() {
        let x = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
        let time = [1.0, 2.0, 2.0];
        let weights = [1.0, 1.0, 1.0];
        let exp_eta = [1.0, 1.0, 1.0];
        let mut risk_data = CoxRiskSetData::with_capacity(3, 2);
        let mut scratch = CoxRiskSetScratch::with_capacity(3, 2);

        precompute_cox_risk_set_cumsum_into(
            &x,
            3,
            2,
            &time,
            &weights,
            &exp_eta,
            &mut risk_data,
            &mut scratch,
        );

        assert_eq!(risk_data.cumsum_exp_eta, vec![1.0, 2.0, 3.0]);
        assert_eq!(risk_data.risk_set_pos, vec![2, 1, 1]);
        assert_eq!(risk_data.cumsum_weighted_x[2..4], [5.0, 50.0]);
        assert_eq!(risk_data.cumsum_weighted_x_sq[2..4], [13.0, 1300.0]);
    }

    #[test]
    fn ordered_gradient_hessian_and_deviance_match_cumsum_reference() {
        let mut rng = crate::internal::rng::Rng::with_seed(909);
        let (n, p) = (80, 8);
        let x: Vec<f64> = (0..n * p).map(|_| rng.f64() * 2.0 - 1.0).collect();
        let time: Vec<f64> = (0..n).map(|_| (rng.usize(1..=25) as f64) * 0.5).collect();
        let status: Vec<i32> = (0..n).map(|_| i32::from(rng.f64() < 0.65)).collect();
        let weights: Vec<f64> = (0..n)
            .map(|i| if i % 15 == 0 { 0.0 } else { 0.5 + rng.f64() })
            .collect();
        let eta: Vec<f64> = (0..n).map(|_| rng.f64() * 4.0 - 2.0).collect();
        let shift = cox_risk_shift(&eta, &weights);
        let exp_eta = shifted_exp_eta_with_shift(&eta, &weights, shift);

        let risk_data = precompute_cox_risk_set_cumsum(&x, n, p, &time, &weights, &exp_eta);
        let mut ref_grad = vec![0.0; p];
        let mut ref_hess = vec![0.0; p];
        let mut ref_ll = 0.0;
        for i in 0..n {
            if status[i] != 1 {
                continue;
            }
            let pos = risk_data.risk_set_pos[i];
            let rs = risk_data.cumsum_exp_eta[pos];
            if rs <= 0.0 {
                continue;
            }
            ref_ll += weights[i] * (eta[i] - shift - rs.ln());
            for j in 0..p {
                let x_bar = risk_data.cumsum_weighted_x[pos * p + j] / rs;
                let x_sq_bar = risk_data.cumsum_weighted_x_sq[pos * p + j] / rs;
                ref_grad[j] += weights[i] * (x[i * p + j] - x_bar);
                ref_hess[j] += weights[i] * (x_sq_bar - x_bar * x_bar);
            }
        }

        let order = CoxRiskOrder::from_times(&time);
        let mut ws = CoxRiskWorkspace::with_capacity(n, p);
        let mut grad = vec![0.0; p];
        let mut hess = vec![0.0; p];

        let dev = compute_cox_deviance_ordered(&order, &status, &weights, &eta, shift, &exp_eta);
        assert!((dev + 2.0 * ref_ll).abs() < 1e-11);

        compute_cox_gradient_ordered(
            &order, &x, n, p, &status, &weights, &exp_eta, &mut grad, &mut ws,
        );
        for j in 0..p {
            assert!((grad[j] - ref_grad[j]).abs() < 1e-11);
        }

        let mut x_sorted = Vec::with_capacity(n * p);
        let mut status_sorted = Vec::with_capacity(n);
        let mut weights_sorted = Vec::with_capacity(n);
        let mut exp_eta_sorted = Vec::with_capacity(n);
        for &idx in &order.sorted_indices {
            x_sorted.extend_from_slice(&x[idx * p..(idx + 1) * p]);
            status_sorted.push(status[idx]);
            weights_sorted.push(weights[idx]);
            exp_eta_sorted.push(exp_eta[idx]);
        }
        compute_cox_gradient_hessian_packed_sorted(
            &order.block_ends,
            &x_sorted,
            p,
            &status_sorted,
            &weights_sorted,
            &exp_eta_sorted,
            &mut grad,
            &mut hess,
            &mut ws,
        );
        for j in 0..p {
            assert!((grad[j] - ref_grad[j]).abs() < 1e-11);
            assert!((hess[j] - ref_hess[j]).abs() < 1e-11);
        }
    }
}
