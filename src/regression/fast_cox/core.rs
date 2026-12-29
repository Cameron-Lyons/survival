// Keep mod.rs imports used without touching fast_cox/mod.rs.
const _: () = {
    let _ = precompute_cox_risk_set_cumsum_into;
    let _ = precompute_cox_risk_set_first_order_cumsum_into;
};

struct FastCoxData<'a> {
    x: &'a [f64],
    n: usize,
    p: usize,
    time: &'a [f64],
    status: &'a [i32],
    weights: &'a [f64],
    offset: &'a [f64],
}

struct FastCoxDescentConfig<'a> {
    lambda: f64,
    l1_ratio: f64,
    max_iter: usize,
    tol: f64,
    beta_init: Option<&'a [f64]>,
    screening: ScreeningRule,
    active_set_update_freq: usize,
    lambda_prev: Option<f64>,
    lambda_max: f64,
}

fn linear_predictors_into(data: &FastCoxData, beta: &[f64], eta: &mut [f64]) {
    debug_assert_eq!(eta.len(), data.n);
    eta.copy_from_slice(data.offset);
    let mut nonzeros = 0usize;
    for &b in beta {
        if b != 0.0 {
            nonzeros += 1;
        }
    }
    if nonzeros == 0 {
        return;
    }
    let p = data.p;
    if nonzeros * 4 <= p {
        for (j, &b) in beta.iter().enumerate() {
            if b == 0.0 {
                continue;
            }
            for (i, eta_i) in eta.iter_mut().enumerate() {
                *eta_i += data.x[i * p + j] * b;
            }
        }
    } else {
        for (eta_i, row) in eta.iter_mut().zip(data.x.chunks_exact(p)) {
            let mut value = *eta_i;
            for (&xv, &b) in row.iter().zip(beta.iter()) {
                value += xv * b;
            }
            *eta_i = value;
        }
    }
}

fn linear_predictors_sorted_into(
    order: &crate::internal::cox_risk::CoxRiskOrder,
    data: &FastCoxData,
    beta: &[f64],
    eta_sorted: &mut [f64],
) {
    let p = data.p;
    let mut nonzeros: Vec<(usize, f64)> = Vec::new();
    for (j, &b) in beta.iter().enumerate() {
        if b != 0.0 {
            nonzeros.push((j, b));
        }
    }
    if nonzeros.is_empty() {
        for (dst, &idx) in eta_sorted.iter_mut().zip(order.sorted_indices.iter()) {
            *dst = data.offset[idx];
        }
    } else if nonzeros.len() * 4 <= p {
        for (dst, &idx) in eta_sorted.iter_mut().zip(order.sorted_indices.iter()) {
            let row = &data.x[idx * p..(idx + 1) * p];
            let mut v = data.offset[idx];
            for &(j, b) in &nonzeros {
                v += row[j] * b;
            }
            *dst = v;
        }
    } else {
        for (dst, &idx) in eta_sorted.iter_mut().zip(order.sorted_indices.iter()) {
            let row = &data.x[idx * p..(idx + 1) * p];
            let mut v = data.offset[idx];
            for (&xv, &b) in row.iter().zip(beta.iter()) {
                v += xv * b;
            }
            *dst = v;
        }
    }
}

fn shifted_exp_eta_with_shift_into(eta: &[f64], weights: &[f64], shift: f64, target: &mut [f64]) {
    debug_assert_eq!(target.len(), eta.len());
    debug_assert_eq!(weights.len(), eta.len());
    for ((target_value, &eta_i), &weight) in target.iter_mut().zip(eta.iter()).zip(weights.iter()) {
        *target_value = if weight > 0.0 {
            (eta_i - shift).exp()
        } else {
            0.0
        };
    }
}

#[cfg(test)]
fn compute_gradient_hessian_diag_fast(
    data: &FastCoxData,
    beta: &[f64],
    active_set: Option<&[usize]>,
) -> (Vec<f64>, Vec<f64>) {
    let order = crate::internal::cox_risk::CoxRiskOrder::from_times(data.time);
    let cols: Vec<usize> = match active_set {
        Some(fs) => fs.to_vec(),
        None => (0..data.p).collect(),
    };
    let k = cols.len();
    let status_sorted: Vec<i32> = order
        .sorted_indices
        .iter()
        .map(|&i| data.status[i])
        .collect();
    let weights_sorted: Vec<f64> = order
        .sorted_indices
        .iter()
        .map(|&i| data.weights[i])
        .collect();
    let mut x_sorted = Vec::with_capacity(data.n * k);
    pack_active_x_sorted(&order, data.x, data.p, &cols, &mut x_sorted);
    let mut eta_sorted = vec![0.0; data.n];
    let mut exp_eta_sorted = vec![0.0; data.n];
    linear_predictors_sorted_into(&order, data, beta, &mut eta_sorted);
    let shift = cox_risk_shift(&eta_sorted, &weights_sorted);
    shifted_exp_eta_with_shift_into(&eta_sorted, &weights_sorted, shift, &mut exp_eta_sorted);

    let mut active_grad = vec![0.0; k];
    let mut active_hess = vec![0.0; k];
    let mut ws = crate::internal::cox_risk::CoxRiskWorkspace::with_capacity(data.n, k);
    crate::internal::cox_risk::compute_cox_gradient_hessian_packed_sorted(
        &order.block_ends,
        &x_sorted,
        k,
        &status_sorted,
        &weights_sorted,
        &exp_eta_sorted,
        &mut active_grad,
        &mut active_hess,
        &mut ws,
    );
    let mut gradient = vec![0.0; data.p];
    let mut hessian_diag = vec![0.0; data.p];
    for (a, &j) in cols.iter().enumerate() {
        gradient[j] = active_grad[a];
        hessian_diag[j] = active_hess[a];
    }
    (gradient, hessian_diag)
}

fn compute_gradient_at_zero_fast_into(
    data: &FastCoxData,
    gradient: &mut [f64],
    eta: &mut [f64],
    exp_eta: &mut [f64],
    _risk_data: &mut CoxRiskSetFirstOrderData,
    risk_scratch: &mut CoxRiskSetFirstOrderScratch,
) {
    debug_assert_eq!(gradient.len(), data.p);
    debug_assert_eq!(eta.len(), data.n);
    debug_assert_eq!(exp_eta.len(), data.n);

    eta.copy_from_slice(data.offset);
    let shift = cox_risk_shift(eta, data.weights);
    shifted_exp_eta_with_shift_into(eta, data.weights, shift, exp_eta);

    crate::internal::cox_risk::compute_cox_gradient_with_first_order_scratch(
        data.x,
        data.n,
        data.p,
        data.time,
        data.status,
        data.weights,
        exp_eta,
        gradient,
        risk_scratch,
    );
}

fn apply_strong_screening_into(
    gradient: &[f64],
    lambda: f64,
    lambda_prev: Option<f64>,
    beta: &[f64],
    p: usize,
    active_set: &mut Vec<usize>,
) {
    let threshold = match lambda_prev {
        Some(lp) => 2.0 * lambda - lp,
        None => lambda,
    };

    active_set.clear();
    active_set.extend((0..p).filter(|&j| {
        beta[j].abs() > crate::constants::DIVISION_FLOOR || gradient[j].abs() >= threshold
    }));
}

fn apply_safe_screening_into(
    gradient: &[f64],
    lambda: f64,
    beta: &[f64],
    p: usize,
    active_set: &mut Vec<usize>,
) {
    active_set.clear();
    active_set.extend((0..p).filter(|&j| {
        beta[j].abs() > crate::constants::DIVISION_FLOOR || gradient[j].abs() >= lambda
    }));
}

fn apply_edpp_screening_into(
    gradient: &[f64],
    lambda: f64,
    lambda_max: f64,
    beta: &[f64],
    p: usize,
    active_set: &mut Vec<usize>,
) {
    let threshold = lambda * (1.0 - (lambda / lambda_max).min(1.0));

    active_set.clear();
    active_set.extend((0..p).filter(|&j| {
        beta[j].abs() > crate::constants::DIVISION_FLOOR || gradient[j].abs() >= threshold
    }));
}

fn compute_cox_deviance(data: &FastCoxData, beta: &[f64]) -> f64 {
    let mut eta = vec![0.0; data.n];
    let mut exp_eta = vec![0.0; data.n];
    let mut risk_scratch = CoxRiskSetScratch::with_capacity(data.n, 0);
    linear_predictors_into(data, beta, &mut eta);
    let risk_shift = cox_risk_shift(&eta, data.weights);
    shifted_exp_eta_with_shift_into(&eta, data.weights, risk_shift, &mut exp_eta);
    crate::internal::cox_risk::compute_cox_deviance_with_scratch(
        data.time,
        data.status,
        data.weights,
        &eta,
        risk_shift,
        &exp_eta,
        &mut risk_scratch,
    )
}

fn compute_cox_deviance_into(
    data: &FastCoxData,
    beta: &[f64],
    eta: &mut [f64],
    exp_eta: &mut [f64],
    _risk_data: &mut CoxRiskSetData,
    risk_scratch: &mut CoxRiskSetScratch,
) -> f64 {
    debug_assert_eq!(eta.len(), data.n);
    debug_assert_eq!(exp_eta.len(), data.n);
    linear_predictors_into(data, beta, eta);
    let risk_shift = cox_risk_shift(eta, data.weights);
    shifted_exp_eta_with_shift_into(eta, data.weights, risk_shift, exp_eta);
    crate::internal::cox_risk::compute_cox_deviance_with_scratch(
        data.time,
        data.status,
        data.weights,
        eta,
        risk_shift,
        exp_eta,
        risk_scratch,
    )
}

fn pack_active_x_sorted(
    order: &crate::internal::cox_risk::CoxRiskOrder,
    x: &[f64],
    p: usize,
    active_set: &[usize],
    x_active_sorted: &mut Vec<f64>,
) {
    let n = order.sorted_indices.len();
    let k = active_set.len();
    x_active_sorted.clear();
    x_active_sorted.reserve(n * k);
    for &idx in &order.sorted_indices {
        let row = &x[idx * p..(idx + 1) * p];
        for &j in active_set {
            x_active_sorted.push(row[j]);
        }
    }
}

fn cyclic_coordinate_descent_fast(
    data: &FastCoxData,
    config: FastCoxDescentConfig,
) -> (Vec<f64>, usize, bool, usize, usize) {
    let n = data.n;
    let p = data.p;
    let mut beta = config
        .beta_init
        .map(|b| b.to_vec())
        .unwrap_or_else(|| vec![0.0; p]);

    let l1_penalty = config.lambda * config.l1_ratio;
    let l2_penalty = config.lambda * (1.0 - config.l1_ratio);

    // Pre-sort time once for the entire coordinate-descent solve.
    let order = crate::internal::cox_risk::CoxRiskOrder::from_times(data.time);
    let status_sorted: Vec<i32> = order
        .sorted_indices
        .iter()
        .map(|&i| data.status[i])
        .collect();
    let weights_sorted: Vec<f64> = order
        .sorted_indices
        .iter()
        .map(|&i| data.weights[i])
        .collect();

    let mut gradient = vec![0.0; p];
    let mut eta_sorted = vec![0.0; n];
    let mut exp_eta_sorted = vec![0.0; n];
    let mut ws = crate::internal::cox_risk::CoxRiskWorkspace::with_capacity(n, p);

    linear_predictors_sorted_into(&order, data, &beta, &mut eta_sorted);
    let shift = cox_risk_shift(&eta_sorted, &weights_sorted);
    shifted_exp_eta_with_shift_into(&eta_sorted, &weights_sorted, shift, &mut exp_eta_sorted);

    // Initial screening only requires full gradient (no Hessian or n*p risk-set matrices).
    crate::internal::cox_risk::compute_cox_gradient_ordered_sorted_exp(
        &order,
        data.x,
        n,
        p,
        &status_sorted,
        &weights_sorted,
        &exp_eta_sorted,
        &mut gradient,
        &mut ws,
    );

    let mut active_set = Vec::with_capacity(p);
    match config.screening {
        ScreeningRule::None => active_set.extend(0..p),
        ScreeningRule::Safe => {
            apply_safe_screening_into(&gradient, config.lambda, &beta, p, &mut active_set)
        }
        ScreeningRule::Strong => apply_strong_screening_into(
            &gradient,
            config.lambda,
            config.lambda_prev,
            &beta,
            p,
            &mut active_set,
        ),
        ScreeningRule::EDPP => apply_edpp_screening_into(
            &gradient,
            config.lambda,
            config.lambda_max,
            &beta,
            p,
            &mut active_set,
        ),
    };

    let screened_out = p - active_set.len();

    let mut x_active_sorted: Vec<f64> = Vec::new();
    let mut active_grad: Vec<f64> = Vec::new();
    let mut active_hess: Vec<f64> = Vec::new();
    let mut changed_active: Vec<(usize, f64)> = Vec::new();
    pack_active_x_sorted(&order, data.x, p, &active_set, &mut x_active_sorted);

    let mut converged = false;
    let mut n_iter = 0;
    let mut kkt_violations = Vec::with_capacity(p);
    let mut new_active = Vec::with_capacity(p);
    let mut exp_fresh = true;

    let refresh_exp = |exp_fresh: &mut bool, eta_sorted: &[f64], exp_eta_sorted: &mut [f64]| {
        if !*exp_fresh {
            let shift = cox_risk_shift(eta_sorted, &weights_sorted);
            shifted_exp_eta_with_shift_into(eta_sorted, &weights_sorted, shift, exp_eta_sorted);
            *exp_fresh = true;
        }
    };

    for iter in 0..config.max_iter {
        n_iter = iter + 1;
        let k = active_set.len();

        refresh_exp(&mut exp_fresh, &eta_sorted, &mut exp_eta_sorted);

        active_grad.resize(k, 0.0);
        active_hess.resize(k, 0.0);
        crate::internal::cox_risk::compute_cox_gradient_hessian_packed_sorted(
            &order.block_ends,
            &x_active_sorted,
            k,
            &status_sorted,
            &weights_sorted,
            &exp_eta_sorted,
            &mut active_grad,
            &mut active_hess,
            &mut ws,
        );

        let mut max_change: f64 = 0.0;
        changed_active.clear();
        for (a, &j) in active_set.iter().enumerate() {
            let h_jj = active_hess[a] + l2_penalty;
            if h_jj.abs() < crate::constants::DIVISION_FLOOR {
                continue;
            }

            let old_beta = beta[j];
            let z = active_grad[a] + active_hess[a] * old_beta;
            let new_beta = soft_threshold(z, l1_penalty) / h_jj;
            let delta = new_beta - old_beta;
            if delta != 0.0 {
                beta[j] = new_beta;
                max_change = max_change.max(delta.abs());
                changed_active.push((a, delta));
            }
        }

        if !changed_active.is_empty() {
            if iter % 64 == 63 {
                linear_predictors_sorted_into(&order, data, &beta, &mut eta_sorted);
            } else if changed_active.len() * 4 <= k {
                for &(a, delta) in &changed_active {
                    for r in 0..n {
                        eta_sorted[r] += x_active_sorted[r * k + a] * delta;
                    }
                }
            } else {
                for (r, row) in x_active_sorted.chunks_exact(k).enumerate() {
                    let mut inc = 0.0;
                    for &(a, delta) in &changed_active {
                        inc += row[a] * delta;
                    }
                    eta_sorted[r] += inc;
                }
            }
            exp_fresh = false;
        }

        if max_change < config.tol {
            refresh_exp(&mut exp_fresh, &eta_sorted, &mut exp_eta_sorted);

            // KKT check only needs gradient over all p features.
            crate::internal::cox_risk::compute_cox_gradient_ordered_sorted_exp(
                &order,
                data.x,
                n,
                p,
                &status_sorted,
                &weights_sorted,
                &exp_eta_sorted,
                &mut gradient,
                &mut ws,
            );

            kkt_violations.clear();
            kkt_violations.extend((0..p).filter(|&j| {
                if beta[j].abs() > crate::constants::DIVISION_FLOOR {
                    false
                } else {
                    gradient[j].abs() > l1_penalty * 1.01
                }
            }));

            if kkt_violations.is_empty() {
                converged = true;
                break;
            } else {
                active_set.extend(kkt_violations.iter().copied());
                active_set.sort();
                active_set.dedup();
                pack_active_x_sorted(&order, data.x, p, &active_set, &mut x_active_sorted);
            }
        }

        if iter % config.active_set_update_freq == 0 && iter > 0 {
            refresh_exp(&mut exp_fresh, &eta_sorted, &mut exp_eta_sorted);

            // Active-set refresh only needs gradient over all p features.
            crate::internal::cox_risk::compute_cox_gradient_ordered_sorted_exp(
                &order,
                data.x,
                n,
                p,
                &status_sorted,
                &weights_sorted,
                &exp_eta_sorted,
                &mut gradient,
                &mut ws,
            );

            new_active.clear();
            new_active.extend((0..p).filter(|&j| {
                beta[j].abs() > crate::constants::DIVISION_FLOOR
                    || gradient[j].abs() >= l1_penalty * 0.5
            }));

            if !new_active.is_empty() && new_active != active_set {
                std::mem::swap(&mut active_set, &mut new_active);
                pack_active_x_sorted(&order, data.x, p, &active_set, &mut x_active_sorted);
            }
        }
    }

    let active_set_size = active_set.len();
    (beta, n_iter, converged, screened_out, active_set_size)
}
