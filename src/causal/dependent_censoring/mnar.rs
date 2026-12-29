#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct MNARSurvivalConfig {
    #[pyo3(get, set)]
    pub delta_range: Vec<f64>,
    #[pyo3(get, set)]
    pub pattern: String,
}

#[pymethods]
impl MNARSurvivalConfig {
    #[new]
    #[pyo3(signature = (delta_range=None, pattern="tilt"))]
    pub fn new(delta_range: Option<Vec<f64>>, pattern: &str) -> Self {
        MNARSurvivalConfig {
            delta_range: delta_range.unwrap_or_else(|| vec![-1.0, -0.5, 0.0, 0.5, 1.0]),
            pattern: pattern.to_string(),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct MNARSurvivalResult {
    #[pyo3(get)]
    pub delta_values: Vec<f64>,
    #[pyo3(get)]
    pub adjusted_survival: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub adjusted_rmst: Vec<f64>,
    #[pyo3(get)]
    pub adjusted_median: Vec<f64>,
    #[pyo3(get)]
    pub eval_times: Vec<f64>,
    #[pyo3(get)]
    pub reference_survival: Vec<f64>,
}

#[pyfunction]
#[pyo3(signature = (time, event, covariates, config))]
pub fn mnar_sensitivity_survival(
    time: Vec<f64>,
    event: Vec<i32>,
    covariates: Vec<f64>,
    config: &MNARSurvivalConfig,
) -> PyResult<MNARSurvivalResult> {
    let n = time.len();
    if event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and event must have same length",
        ));
    }
    if !covariates.is_empty() && (n == 0 || !covariates.len().is_multiple_of(n)) {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "covariates must be empty or have length n_obs * n_covariates",
        ));
    }

    let config = config.clone();

    Ok(crate::causal::detach_gil(move || {
        let max_time = time.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let n_grid = 100;
        let eval_times: Vec<f64> = (0..n_grid)
            .map(|i| (i as f64 + 1.0) / n_grid as f64 * max_time)
            .collect();

        let mut sorted_indices: Vec<usize> = (0..n).collect();
        sorted_indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

        let time_sorted: Vec<f64> = sorted_indices.iter().map(|&i| time[i]).collect();
        let event_sorted: Vec<i32> = sorted_indices.iter().map(|&i| event[i]).collect();

        let reference_survival = estimate_km_presorted(&time, &event, &sorted_indices, &eval_times);

        let inv_max_time = 1.0 / max_time;
        let eval_delta = |&delta: &f64| {
            let mut weights_sorted = Vec::with_capacity(n);
            let mut total_weight = 0.0;
            for pos in 0..n {
                let w = if event_sorted[pos] == 0 {
                    (delta * time_sorted[pos] * inv_max_time).exp()
                } else {
                    1.0
                };
                total_weight += w;
                weights_sorted.push(w);
            }

            let adj_surv = estimate_weighted_km_sorted(
                &time_sorted,
                &event_sorted,
                &weights_sorted,
                total_weight,
                &eval_times,
            );

            let rmst = compute_rmst(&adj_surv, &eval_times, max_time);

            let median = adj_surv
                .iter()
                .zip(eval_times.iter())
                .find(|(s, _)| **s <= 0.5)
                .map(|(_, t)| *t)
                .unwrap_or(max_time);

            (adj_surv, rmst, median)
        };
        let per_delta: Vec<(Vec<f64>, f64, f64)> =
            if config.delta_range.len() > 1 && n * config.delta_range.len() >= 4096 {
                config.delta_range.par_iter().map(eval_delta).collect()
            } else {
                config.delta_range.iter().map(eval_delta).collect()
            };

        let mut adjusted_survival = Vec::with_capacity(per_delta.len());
        let mut adjusted_rmst = Vec::with_capacity(per_delta.len());
        let mut adjusted_median = Vec::with_capacity(per_delta.len());
        for (surv, rmst, med) in per_delta {
            adjusted_survival.push(surv);
            adjusted_rmst.push(rmst);
            adjusted_median.push(med);
        }

        MNARSurvivalResult {
            delta_values: config.delta_range,
            adjusted_survival,
            adjusted_rmst,
            adjusted_median,
            eval_times,
            reference_survival,
        }
    }))
}

fn estimate_weighted_km_sorted(
    time_sorted: &[f64],
    event_sorted: &[i32],
    weights_sorted: &[f64],
    total_weight: f64,
    eval_times: &[f64],
) -> Vec<f64> {
    let n = time_sorted.len();
    let mut survival = 1.0;
    let mut at_risk_weight = total_weight;
    let mut pos = 0usize;
    let mut out = Vec::with_capacity(eval_times.len());

    for &t in eval_times {
        while pos < n && time_sorted[pos] <= t {
            let w = weights_sorted[pos];
            if event_sorted[pos] == 1 {
                survival *= 1.0 - w / at_risk_weight;
            }
            at_risk_weight -= w;
            pos += 1;
        }
        out.push(survival);
    }

    out
}
