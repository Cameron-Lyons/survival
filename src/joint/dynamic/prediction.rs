#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]

pub struct DynamicPredictionResult {
    #[pyo3(get)]
    pub time_points: Vec<f64>,
    #[pyo3(get)]
    pub survival_mean: Vec<f64>,
    #[pyo3(get)]
    pub survival_lower: Vec<f64>,
    #[pyo3(get)]
    pub survival_upper: Vec<f64>,
    #[pyo3(get)]
    pub cumulative_risk: Vec<f64>,
    #[pyo3(get)]
    pub conditional_survival: Vec<f64>,
    #[pyo3(get)]
    pub auc: f64,
    #[pyo3(get)]
    pub brier_score: f64,
}

#[pyfunction]
#[pyo3(signature = (
    beta_long,
    gamma_surv,
    alpha,
    random_effects,
    baseline_hazard,
    baseline_times,
    y_history,
    times_history,
    x_long_fixed,
    n_history,
    n_long_vars,
    x_surv,
    n_surv_vars,
    landmark_time,
    prediction_times,
    n_monte_carlo=500
))]
pub fn dynamic_prediction(
    beta_long: Vec<f64>,
    gamma_surv: Vec<f64>,
    alpha: f64,
    random_effects: Vec<f64>,
    baseline_hazard: Vec<f64>,
    baseline_times: Vec<f64>,
    y_history: Vec<f64>,
    times_history: Vec<f64>,
    x_long_fixed: Vec<f64>,
    n_history: usize,
    n_long_vars: usize,
    x_surv: Vec<f64>,
    n_surv_vars: usize,
    landmark_time: f64,
    prediction_times: Vec<f64>,
    n_monte_carlo: usize,
) -> PyResult<DynamicPredictionResult> {
    if y_history.len() != times_history.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "y_history and times_history must have the same length",
        ));
    }
    if n_history != y_history.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "n_history must match y_history length",
        ));
    }
    if n_surv_vars != x_surv.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "n_surv_vars must match x_surv length",
        ));
    }
    if baseline_hazard.len() != baseline_times.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "baseline_hazard and baseline_times must have the same length",
        ));
    }
    if n_monte_carlo == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "n_monte_carlo must be > 0",
        ));
    }
    if n_long_vars > x_long_fixed.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "n_long_vars cannot exceed x_long_fixed length",
        ));
    }
    crate::joint::detach_gil(move || {
        let b0 = random_effects.first().copied().unwrap_or(0.0);
        let b1 = random_effects.get(1).copied().unwrap_or(0.0);

        let prediction_times_filtered: Vec<f64> = prediction_times
            .into_iter()
            .filter(|&t| t > landmark_time)
            .collect();

        let n_times = prediction_times_filtered.len();

        let mut base_eta_surv = 0.0;
        for (k, &xk) in x_surv.iter().enumerate() {
            if k < gamma_surv.len() {
                base_eta_surv += gamma_surv[k] * xk;
            }
        }

        let denom_hist = n_history.max(1) as f64;
        let n_beta_used = n_long_vars.min(beta_long.len());
        let mut base_m = 0.0;
        if n_beta_used > 0 && n_history > 0 {
            let mut x_sum = vec![0.0; n_beta_used];
            for i in 0..n_history {
                let row = &x_long_fixed[i * n_long_vars..i * n_long_vars + n_beta_used];
                for j in 0..n_beta_used {
                    x_sum[j] += row[j];
                }
            }
            for j in 0..n_beta_used {
                base_m += beta_long[j] * (x_sum[j] / denom_hist);
            }
        }
        let base_eta = base_eta_surv + alpha * base_m;

        let mut active_base: Vec<(f64, f64)> = baseline_times
            .iter()
            .zip(baseline_hazard.iter())
            .filter_map(|(&bt, &bh)| (bt > landmark_time).then_some((bt, bh)))
            .collect();
        active_base.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut pref_haz = Vec::with_capacity(active_base.len() + 1);
        pref_haz.push(0.0);
        let mut acc_h = 0.0;
        for &(_, bh) in &active_base {
            acc_h += bh;
            pref_haz.push(acc_h);
        }

        let base_cum_haz: Vec<f64> = prediction_times_filtered
            .iter()
            .map(|&t| {
                let idx = active_base.partition_point(|&(bt, _)| bt <= t);
                pref_haz[idx]
            })
            .collect();

        let eval_mc = |mc_idx: usize| {
            let mut rng = crate::internal::rng::Rng::with_seed(mc_idx as u64);

            let b0_sample = b0 + 0.1 * sample_normal(&mut rng);
            let b1_sample = b1 + 0.05 * sample_normal(&mut rng);
            let eta_b0 = base_eta + alpha * b0_sample;
            let alpha_b1 = alpha * b1_sample;

            let mut row = Vec::with_capacity(n_times);
            for t_idx in 0..n_times {
                let eta = eta_b0 + alpha_b1 * prediction_times_filtered[t_idx];
                let cum_hazard = base_cum_haz[t_idx] * eta.exp();
                row.push((-cum_hazard).exp());
            }
            row
        };
        let survival_samples: Vec<Vec<f64>> =
            if n_monte_carlo > 1 && n_monte_carlo.saturating_mul(n_times) >= 4_096 {
                (0..n_monte_carlo).into_par_iter().map(eval_mc).collect()
            } else {
                (0..n_monte_carlo).map(eval_mc).collect()
            };

        let lower_idx = ((n_monte_carlo as f64 * 0.025) as usize).min(n_monte_carlo - 1);
        let upper_idx = ((n_monte_carlo as f64 * 0.975) as usize).min(n_monte_carlo - 1);
        let inv_mc = 1.0 / n_monte_carlo as f64;

        let mut survival_mean = Vec::with_capacity(n_times);
        let mut survival_lower = Vec::with_capacity(n_times);
        let mut survival_upper = Vec::with_capacity(n_times);
        let mut vals = vec![0.0; n_monte_carlo];

        for t in 0..n_times {
            let mut sum = 0.0;
            for (mc, sample) in survival_samples.iter().enumerate() {
                let v = sample[t];
                vals[mc] = v;
                sum += v;
            }
            survival_mean.push(sum * inv_mc);

            let upper = *vals.select_nth_unstable_by(upper_idx, f64::total_cmp).1;
            let lower = if lower_idx == upper_idx {
                upper
            } else {
                *vals[..=upper_idx]
                    .select_nth_unstable_by(lower_idx, f64::total_cmp)
                    .1
            };
            survival_lower.push(lower);
            survival_upper.push(upper);
        }

        let cumulative_risk: Vec<f64> = survival_mean.iter().map(|&s| 1.0 - s).collect();

        let s_landmark = if !survival_mean.is_empty() {
            survival_mean[0]
        } else {
            1.0
        };
        let conditional_survival: Vec<f64> = survival_mean
            .iter()
            .map(|&s| if s_landmark > 0.0 { s / s_landmark } else { s })
            .collect();

        Ok(DynamicPredictionResult {
            time_points: prediction_times_filtered,
            survival_mean,
            survival_lower,
            survival_upper,
            cumulative_risk,
            conditional_survival,
            auc: 0.0,
            brier_score: 0.0,
        })
    })
}

#[pyfunction]
#[pyo3(signature = (
    beta_long,
    gamma_surv,
    alpha,
    baseline_hazard,
    baseline_times,
    y_observed,
    times_observed,
    x_long_fixed,
    n_obs,
    n_long_vars,
    x_surv,
    n_surv_vars,
    event_time,
    event_status,
    horizon
))]
pub fn dynamic_auc(
    beta_long: Vec<f64>,
    gamma_surv: Vec<f64>,
    alpha: f64,
    baseline_hazard: Vec<f64>,
    baseline_times: Vec<f64>,
    y_observed: Vec<f64>,
    times_observed: Vec<f64>,
    x_long_fixed: Vec<f64>,
    n_obs: usize,
    n_long_vars: usize,
    x_surv: Vec<f64>,
    n_surv_vars: usize,
    event_time: Vec<f64>,
    event_status: Vec<i32>,
    horizon: f64,
) -> PyResult<f64> {
    if baseline_hazard.len() != baseline_times.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "baseline_hazard and baseline_times must have the same length",
        ));
    }
    if !y_observed.is_empty() && y_observed.len() != times_observed.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "y_observed and times_observed must have the same length when y_observed is provided",
        ));
    }
    let n_subjects = event_time.len();
    if event_status.len() != n_subjects {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "event_time and event_status must have the same length",
        ));
    }
    if n_obs != n_subjects {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "n_obs must match number of subjects in event_time",
        ));
    }
    if n_surv_vars == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "n_surv_vars must be > 0",
        ));
    }
    if x_surv.len() != n_subjects * n_surv_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x_surv length must be n_obs * n_surv_vars",
        ));
    }
    if n_long_vars > 0 && x_long_fixed.len() < n_subjects * n_long_vars {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "x_long_fixed length must be at least n_obs * n_long_vars",
        ));
    }

    crate::joint::detach_gil(move || {
        let risk_scores: Vec<f64> = (0..n_subjects)
            .map(|i| {
                let mut eta = 0.0;
                for (k, &xk) in x_surv[i * n_surv_vars..(i + 1) * n_surv_vars]
                    .iter()
                    .enumerate()
                {
                    if k < gamma_surv.len() {
                        eta += gamma_surv[k] * xk;
                    }
                }

                let mut m_t = 0.0;

                for (j, &bj) in beta_long.iter().enumerate() {
                    if j < n_long_vars && i * n_long_vars + j < x_long_fixed.len() {
                        m_t += bj * x_long_fixed[i * n_long_vars + j];
                    }
                }

                eta += alpha * m_t;
                eta
            })
            .collect();

        let auc =
            concordance_index_with_horizon(&risk_scores, &event_time, &event_status, Some(horizon));

        Ok(auc)
    })
}

#[pyfunction]
#[pyo3(signature = (
    survival_predictions,
    event_time,
    event_status,
    prediction_times
))]
pub fn dynamic_brier_score(
    survival_predictions: Vec<Vec<f64>>,
    event_time: Vec<f64>,
    event_status: Vec<i32>,
    prediction_times: Vec<f64>,
) -> PyResult<Vec<f64>> {
    crate::joint::detach_gil(move || {
        let n_subjects = event_time.len();
        let n_times = prediction_times.len();

        let eval_brier = |t_idx: usize| {
            let t = prediction_times[t_idx];
            let mut score_sum = 0.0;
            let mut weight_sum = 0.0;

            for i in 0..n_subjects {
                let pred = if t_idx < survival_predictions[i].len() {
                    survival_predictions[i][t_idx]
                } else {
                    0.5
                };

                let outcome = if event_time[i] <= t && event_status[i] == 1 {
                    0.0
                } else if event_time[i] > t {
                    1.0
                } else {
                    continue;
                };

                let diff = pred - outcome;
                score_sum += diff * diff;
                weight_sum += 1.0;
            }

            if weight_sum > 0.0 {
                score_sum / weight_sum
            } else {
                0.0
            }
        };
        let brier_scores: Vec<f64> = if n_times > 1 && n_times.saturating_mul(n_subjects) >= 16_384
        {
            (0..n_times).into_par_iter().map(eval_brier).collect()
        } else {
            (0..n_times).map(eval_brier).collect()
        };

        Ok(brier_scores)
    })
}
