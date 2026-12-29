#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SensitivityBoundsConfig {
    #[pyo3(get, set)]
    pub gamma_range: Vec<f64>,
    #[pyo3(get, set)]
    pub n_grid: usize,
    #[pyo3(get, set)]
    pub method: String,
}

#[pymethods]
impl SensitivityBoundsConfig {
    #[new]
    #[pyo3(signature = (gamma_range=None, n_grid=100, method="rosenbaum"))]
    pub fn new(gamma_range: Option<Vec<f64>>, n_grid: usize, method: &str) -> Self {
        SensitivityBoundsConfig {
            gamma_range: gamma_range.unwrap_or_else(|| vec![1.0, 1.5, 2.0, 2.5, 3.0]),
            n_grid,
            method: method.to_string(),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SensitivityBoundsResult {
    #[pyo3(get)]
    pub gamma_values: Vec<f64>,
    #[pyo3(get)]
    pub survival_lower: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub survival_upper: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub rmst_lower: Vec<f64>,
    #[pyo3(get)]
    pub rmst_upper: Vec<f64>,
    #[pyo3(get)]
    pub hazard_ratio_lower: Vec<f64>,
    #[pyo3(get)]
    pub hazard_ratio_upper: Vec<f64>,
    #[pyo3(get)]
    pub eval_times: Vec<f64>,
    #[pyo3(get)]
    pub point_estimate: f64,
}

#[pyfunction]
#[pyo3(signature = (time, event, treatment, covariates, tau, config))]
pub fn sensitivity_bounds_survival(
    time: Vec<f64>,
    event: Vec<i32>,
    treatment: Vec<i32>,
    covariates: Vec<f64>,
    tau: f64,
    config: &SensitivityBoundsConfig,
) -> PyResult<SensitivityBoundsResult> {
    let n = time.len();
    if event.len() != n || treatment.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All input vectors must have the same length",
        ));
    }
    if !covariates.is_empty() && (n == 0 || !covariates.len().is_multiple_of(n)) {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates must be empty or have length n_obs * n_covariates",
        ));
    }

    let config = config.clone();

    Ok(crate::causal::detach_gil(move || {
        let max_time = tau.min(time.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
        let eval_times: Vec<f64> = (0..config.n_grid)
            .map(|i| (i as f64 + 1.0) / config.n_grid as f64 * max_time)
            .collect();

        let mut treated_time = Vec::new();
        let mut treated_event = Vec::new();
        let mut control_time = Vec::new();
        let mut control_event = Vec::new();
        for i in 0..n {
            if treatment[i] == 1 {
                treated_time.push(time[i]);
                treated_event.push(event[i]);
            } else if treatment[i] == 0 {
                control_time.push(time[i]);
                control_event.push(event[i]);
            }
        }

        let km_treated = estimate_km(&treated_time, &treated_event, &eval_times);
        let km_control = estimate_km(&control_time, &control_event, &eval_times);

        let point_estimate = compute_rmst(&km_treated, &eval_times, tau)
            - compute_rmst(&km_control, &eval_times, tau);

        // Hoist invariant point hazard ratio outside the gamma loop.
        let hr_point = estimate_hazard_ratio(&time, &event, &treatment);

        let n_gamma = config.gamma_range.len();
        let mut survival_lower = Vec::with_capacity(n_gamma);
        let mut survival_upper = Vec::with_capacity(n_gamma);
        let mut rmst_lower = Vec::with_capacity(n_gamma);
        let mut rmst_upper = Vec::with_capacity(n_gamma);
        let mut hazard_ratio_lower = Vec::with_capacity(n_gamma);
        let mut hazard_ratio_upper = Vec::with_capacity(n_gamma);

        for &gamma in &config.gamma_range {
            let adjustment = (gamma - 1.0) / (gamma + 1.0);

            let surv_lower: Vec<f64> = km_treated
                .iter()
                .zip(km_control.iter())
                .map(|(&st, &sc)| {
                    let diff = st - sc;
                    (diff - adjustment * (1.0 - st.min(sc))).clamp(-1.0, 1.0)
                })
                .collect();

            let surv_upper: Vec<f64> = km_treated
                .iter()
                .zip(km_control.iter())
                .map(|(&st, &sc)| {
                    let diff = st - sc;
                    (diff + adjustment * st.min(sc)).clamp(-1.0, 1.0)
                })
                .collect();

            rmst_lower.push(point_estimate - adjustment * tau * 0.5);
            rmst_upper.push(point_estimate + adjustment * tau * 0.5);

            hazard_ratio_lower.push(hr_point / gamma);
            hazard_ratio_upper.push(hr_point * gamma);

            survival_lower.push(surv_lower);
            survival_upper.push(surv_upper);
        }

        SensitivityBoundsResult {
            gamma_values: config.gamma_range,
            survival_lower,
            survival_upper,
            rmst_lower,
            rmst_upper,
            hazard_ratio_lower,
            hazard_ratio_upper,
            eval_times,
            point_estimate,
        }
    }))
}

fn compute_rmst(survival: &[f64], times: &[f64], tau: f64) -> f64 {
    let mut rmst = 0.0;
    let mut prev_time = 0.0;

    for (i, &t) in times.iter().enumerate() {
        if t > tau {
            break;
        }
        let dt = t - prev_time;
        let s = if i > 0 { survival[i - 1] } else { 1.0 };
        rmst += s * dt;
        prev_time = t;
    }

    rmst
}

fn estimate_hazard_ratio(time: &[f64], event: &[i32], treatment: &[i32]) -> f64 {
    let n = time.len();
    let mut sorted_indices: Vec<usize> = (0..n).collect();
    sorted_indices.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    let is_binary = treatment.iter().all(|&t| t == 0 || t == 1);
    let mut beta = 0.0_f64;

    if is_binary {
        let mut event_terms: Vec<(f64, f64, f64)> = Vec::new();
        let mut r1 = 0.0;
        let mut r0 = 0.0;
        for &i in &sorted_indices {
            if treatment[i] == 1 {
                r1 += 1.0;
            } else {
                r0 += 1.0;
            }
            if event[i] == 1 {
                event_terms.push((r1, r0, treatment[i] as f64));
            }
        }
        for _ in 0..50 {
            let exp_beta = beta.clamp(-700.0, 700.0).exp();
            let mut gradient = 0.0;
            let mut hessian = 0.0;
            for &(er1, er0, t_i) in &event_terms {
                let w1 = exp_beta * er1;
                let risk_sum = w1 + er0;
                if risk_sum > 0.0 {
                    let t_bar = w1 / risk_sum;
                    gradient += t_i - t_bar;
                    hessian += t_bar * (1.0 - t_bar);
                }
            }
            if hessian.abs() > crate::constants::DIVISION_FLOOR {
                let new_beta = (beta + gradient / hessian).clamp(-10.0, 10.0);
                let change = (new_beta - beta).abs();
                beta = new_beta;
                if change < 1e-12 {
                    break;
                }
            } else {
                break;
            }
        }
    } else {
        for _ in 0..50 {
            let mut gradient = 0.0;
            let mut hessian = 0.0;
            let mut risk_sum = 0.0;
            let mut weighted_t = 0.0;
            let mut weighted_tt = 0.0;

            for &i in &sorted_indices {
                let t_i = treatment[i] as f64;
                let exp_bt = (beta * t_i).clamp(-700.0, 700.0).exp();

                risk_sum += exp_bt;
                weighted_t += exp_bt * t_i;
                weighted_tt += exp_bt * t_i * t_i;

                if event[i] == 1 && risk_sum > 0.0 {
                    let inv_risk = 1.0 / risk_sum;
                    let t_bar = weighted_t * inv_risk;
                    let tt_bar = weighted_tt * inv_risk;
                    gradient += t_i - t_bar;
                    hessian += tt_bar - t_bar * t_bar;
                }
            }

            if hessian.abs() > crate::constants::DIVISION_FLOOR {
                let new_beta = (beta + gradient / hessian).clamp(-10.0, 10.0);
                let change = (new_beta - beta).abs();
                beta = new_beta;
                if change < 1e-12 {
                    break;
                }
            } else {
                break;
            }
        }
    }

    beta.exp()
}
