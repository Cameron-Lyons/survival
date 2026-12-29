fn shapley_kernel_weight_table(n_features: usize) -> Vec<f64> {
    let n = n_features as f64;
    (0..=n_features)
        .map(|k| {
            if k == 0 || k == n_features {
                f64::INFINITY
            } else {
                let k_f = k as f64;
                let binom = binomial(n_features, k) as f64;
                (n - 1.0) / (binom * k_f * (n - k_f))
            }
        })
        .collect()
}

#[cfg(test)]
fn compute_shapley_kernel_weights(n_features: usize, coalition_sizes: &[usize]) -> Vec<f64> {
    let table = shapley_kernel_weight_table(n_features);
    coalition_sizes
        .iter()
        .map(|&k| table.get(k).copied().unwrap_or(f64::INFINITY))
        .collect()
}

fn binomial(n: usize, k: usize) -> u64 {
    if k > n {
        return 0;
    }
    if k == 0 || k == n {
        return 1;
    }
    let k = k.min(n - k);
    let mut result: u64 = 1;
    for i in 0..k {
        result = result.saturating_mul((n - i) as u64) / ((i + 1) as u64);
    }
    result
}

fn sample_coalitions(
    n_features: usize,
    n_coalitions: usize,
    seed: u64,
) -> (Vec<Vec<bool>>, Vec<usize>) {
    let mut rng = crate::internal::rng::Rng::with_seed(seed);

    let mut coalitions = Vec::with_capacity(n_coalitions);
    let mut coalition_sizes = Vec::with_capacity(n_coalitions);

    coalitions.push(vec![false; n_features]);
    coalition_sizes.push(0);

    coalitions.push(vec![true; n_features]);
    coalition_sizes.push(n_features);

    let n_remaining = n_coalitions.saturating_sub(2);
    let mut indices: Vec<usize> = vec![0; n_features];

    for _ in 0..n_remaining {
        let target_size = if rng.bool() {
            let half = n_features / 2;
            let offset = rng.usize(0..=(n_features / 4).max(1));
            if rng.bool() {
                (half + offset).min(n_features - 1)
            } else {
                half.saturating_sub(offset).max(1)
            }
        } else {
            rng.usize(1..n_features)
        };

        let mut coalition = vec![false; n_features];
        for (i, slot) in indices.iter_mut().enumerate() {
            *slot = i;
        }
        for i in (1..n_features).rev() {
            let j = rng.usize(0..=i);
            indices.swap(i, j);
        }
        for &idx in indices.iter().take(target_size) {
            coalition[idx] = true;
        }

        coalitions.push(coalition);
        coalition_sizes.push(target_size);
    }

    (coalitions, coalition_sizes)
}

/// Directly computes the Shapley WLS projection weights `w_shap = (X^T W X + reg I)^{-1} X^T W z`
/// where `z[c] = coalition_sizes[c] / n_features`, using the exact same coalition sampling RNG
/// sequence as `sample_coalitions` without materializing `coalitions` or `x_matrix`.
///
/// Returns `None` if no coalition has a finite positive kernel weight (e.g., `n_coalitions <= 2`
/// or `n_features <= 1`), in which case all SHAP values are identically `0.0`.
fn compute_shap_linear_weights(
    n_features: usize,
    n_coalitions: usize,
    seed: u64,
) -> Option<Vec<f64>> {
    if n_features == 0 {
        return Some(Vec::new());
    }
    let n_remaining = n_coalitions.saturating_sub(2);
    if n_remaining == 0 {
        return None;
    }

    let weight_table = shapley_kernel_weight_table(n_features);
    let mut rng = crate::internal::rng::Rng::with_seed(seed);

    let mut xtwx = vec![0.0; n_features * n_features];
    let mut xtwz = vec![0.0; n_features];
    let mut indices: Vec<usize> = vec![0; n_features];
    let inv_n_features = 1.0 / n_features as f64;
    let mut any_finite = false;

    for _ in 0..n_remaining {
        let target_size = if rng.bool() {
            let half = n_features / 2;
            let offset = rng.usize(0..=(n_features / 4).max(1));
            if rng.bool() {
                (half + offset).min(n_features - 1)
            } else {
                half.saturating_sub(offset).max(1)
            }
        } else {
            rng.usize(1..n_features)
        };

        for (i, slot) in indices.iter_mut().enumerate() {
            *slot = i;
        }
        for i in (1..n_features).rev() {
            let j = rng.usize(0..=i);
            indices.swap(i, j);
        }

        let w = weight_table[target_size];
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        any_finite = true;

        let wz = w * (target_size as f64 * inv_n_features);
        let active = &indices[..target_size];
        for (a_pos, &j) in active.iter().enumerate() {
            xtwz[j] += wz;
            let row_j = j * n_features;
            xtwx[row_j + j] += w;
            for &k in &active[(a_pos + 1)..] {
                xtwx[row_j + k] += w;
                xtwx[k * n_features + j] += w;
            }
        }
    }

    if !any_finite {
        return None;
    }

    let reg = 1e-8;
    for j in 0..n_features {
        xtwx[j * n_features + j] += reg;
    }

    Some(solve_positive_definite(&mut xtwx, &xtwz, n_features))
}

fn compute_base_value(
    predictions_background: &[f64],
    n_background: usize,
    n_times: usize,
) -> Vec<f64> {
    let mut base_value = vec![0.0; n_times];
    if n_times == 0 {
        return base_value;
    }
    for bg in 0..n_background {
        let row = &predictions_background[bg * n_times..(bg + 1) * n_times];
        for t in 0..n_times {
            base_value[t] += row[t];
        }
    }
    let denom = n_background as f64;
    for v in &mut base_value {
        *v /= denom;
    }
    base_value
}

#[cfg(test)]
fn weighted_least_squares(
    x_matrix: &[f64],
    y: &[f64],
    weights: &[f64],
    n_rows: usize,
    n_cols: usize,
) -> Vec<f64> {
    let mut xtwx = vec![0.0; n_cols * n_cols];
    let mut xtwy = vec![0.0; n_cols];

    for i in 0..n_rows {
        let w = weights[i];
        if !w.is_finite() || w <= 0.0 {
            continue;
        }

        let row = &x_matrix[i * n_cols..(i + 1) * n_cols];
        let wy = w * y[i];
        for j in 0..n_cols {
            let xij = row[j];
            if xij == 0.0 {
                continue;
            }
            let wxij = w * xij;
            xtwy[j] += wy * xij;
            let row_j = j * n_cols;
            xtwx[row_j + j] += wxij * xij;
            for k in (j + 1)..n_cols {
                let val = wxij * row[k];
                xtwx[row_j + k] += val;
                xtwx[k * n_cols + j] += val;
            }
        }
    }

    let reg = 1e-8;
    for j in 0..n_cols {
        xtwx[j * n_cols + j] += reg;
    }

    solve_positive_definite(&mut xtwx, &xtwy, n_cols)
}

fn solve_positive_definite(a: &mut [f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 0.0 {
                    l[i * n + j] = 1e-10;
                } else {
                    l[i * n + j] = sum.sqrt();
                }
            } else {
                l[i * n + j] = sum / l[j * n + j].max(1e-10);
            }
        }
    }

    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for j in 0..i {
            sum -= l[i * n + j] * y[j];
        }
        y[i] = sum / l[i * n + i].max(1e-10);
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for j in (i + 1)..n {
            sum -= l[j * n + i] * x[j];
        }
        x[i] = sum / l[i * n + i].max(1e-10);
    }

    x
}
