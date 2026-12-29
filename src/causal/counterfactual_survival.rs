use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CounterfactualSurvivalConfig {
    #[pyo3(get, set)]
    pub representation_dim: usize,
    #[pyo3(get, set)]
    pub hidden_dims: Vec<usize>,
    #[pyo3(get, set)]
    pub balance_alpha: f64,
    #[pyo3(get, set)]
    pub learning_rate: f64,
    #[pyo3(get, set)]
    pub n_epochs: usize,
    #[pyo3(get, set)]
    pub batch_size: usize,
    #[pyo3(get, set)]
    pub dropout_rate: f64,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl CounterfactualSurvivalConfig {
    #[new]
    #[pyo3(signature = (
        representation_dim=64,
        hidden_dims=None,
        balance_alpha=1.0,
        learning_rate=0.001,
        n_epochs=100,
        batch_size=64,
        dropout_rate=0.1,
        seed=None
    ))]
    pub fn new(
        representation_dim: usize,
        hidden_dims: Option<Vec<usize>>,
        balance_alpha: f64,
        learning_rate: f64,
        n_epochs: usize,
        batch_size: usize,
        dropout_rate: f64,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if representation_dim == 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "representation_dim must be positive",
            ));
        }
        Ok(Self {
            representation_dim,
            hidden_dims: hidden_dims.unwrap_or_else(|| vec![128, 64]),
            balance_alpha,
            learning_rate,
            n_epochs,
            batch_size,
            dropout_rate,
            seed,
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CounterfactualSurvivalResult {
    #[pyo3(get)]
    pub ite: Vec<f64>,
    #[pyo3(get)]
    pub survival_treated: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub survival_control: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub time_points: Vec<f64>,
    #[pyo3(get)]
    pub ate: f64,
    #[pyo3(get)]
    pub ate_rmst: f64,
}

#[pymethods]
impl CounterfactualSurvivalResult {
    fn __repr__(&self) -> String {
        format!(
            "CounterfactualSurvivalResult(n_samples={}, ate={:.4}, ate_rmst={:.4})",
            self.ite.len(),
            self.ate,
            self.ate_rmst
        )
    }
}

fn compute_balance_shifts(covariates: &[Vec<f64>], treatment: &[i32]) -> (Vec<f64>, Vec<f64>) {
    if covariates.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let dim = covariates[0].len();
    let mut treated_sum = vec![0.0; dim];
    let mut control_sum = vec![0.0; dim];
    let mut n_t = 0usize;
    let mut n_c = 0usize;

    for (cov, &t) in covariates.iter().zip(treatment.iter()) {
        if t == 1 {
            n_t += 1;
            for (acc, &v) in treated_sum.iter_mut().zip(cov.iter()) {
                *acc += v;
            }
        } else if t == 0 {
            n_c += 1;
            for (acc, &v) in control_sum.iter_mut().zip(cov.iter()) {
                *acc += v;
            }
        }
    }

    let inv_t = if n_t > 0 { 1.0 / n_t as f64 } else { 0.0 };
    let inv_c = if n_c > 0 { 1.0 / n_c as f64 } else { 0.0 };

    let mut shift_treated = vec![0.0; dim];
    let mut shift_control = vec![0.0; dim];
    for d in 0..dim {
        let tm = treated_sum[d] * inv_t;
        let cm = control_sum[d] * inv_c;
        let gm = 0.5 * (tm + cm);
        shift_treated[d] = gm - tm;
        shift_control[d] = gm - cm;
    }

    (shift_treated, shift_control)
}

#[inline]
fn predict_survival_from_lp(linear_pred: f64, time_points: &[f64]) -> Vec<f64> {
    let neg_rate = -0.1 * linear_pred.exp();
    time_points
        .iter()
        .map(|&t| (neg_rate * t).exp().clamp(0.0, 1.0))
        .collect()
}

fn compute_rmst(survival: &[f64], time_points: &[f64]) -> f64 {
    if survival.len() < 2 || time_points.len() < 2 {
        return 0.0;
    }

    let mut rmst = 0.0;
    for i in 1..survival.len().min(time_points.len()) {
        let dt = time_points[i] - time_points[i - 1];
        let avg_surv = (survival[i] + survival[i - 1]) * 0.5;
        rmst += avg_surv * dt;
    }
    rmst
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    treatment,
    time,
    event,
    time_points,
    config=None
))]
pub fn estimate_counterfactual_survival(
    covariates: Vec<Vec<f64>>,
    treatment: Vec<i32>,
    time: Vec<f64>,
    event: Vec<i32>,
    time_points: Vec<f64>,
    config: Option<CounterfactualSurvivalConfig>,
) -> PyResult<CounterfactualSurvivalResult> {
    let _config = match config {
        Some(config) => config,
        None => CounterfactualSurvivalConfig::new(64, None, 1.0, 0.001, 100, 64, 0.1, None)?,
    };

    let n = covariates.len();
    if n == 0 || treatment.len() != n || time.len() != n || event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Input arrays must have the same non-zero length",
        ));
    }

    Ok(crate::causal::detach_gil(move || {
        let dim = covariates[0].len();
        let (shift_treated, shift_control) = compute_balance_shifts(&covariates, &treatment);

        let inv_dim = if dim > 0 { 1.0 / dim as f64 } else { 0.0 };
        let coefficients_treated: Vec<f64> =
            (0..dim).map(|i| 0.1 * (i as f64 + 1.0) * inv_dim).collect();
        let coefficients_control: Vec<f64> = (0..dim)
            .map(|i| 0.05 * (i as f64 + 1.0) * inv_dim)
            .collect();

        let n_times = time_points.len();
        let eval_row = |(cov, &t): (&Vec<f64>, &i32)| {
            let shift = if t == 1 {
                &shift_treated
            } else {
                &shift_control
            };
            let mut lp_t = 0.0;
            let mut lp_c = 0.0;
            for d in 0..dim {
                let r = cov[d] + shift[d];
                lp_t += r * coefficients_treated[d];
                lp_c += r * coefficients_control[d];
            }
            let s_t = predict_survival_from_lp(lp_t, &time_points);
            let s_c = predict_survival_from_lp(lp_c, &time_points);
            let ite_i = compute_rmst(&s_t, &time_points) - compute_rmst(&s_c, &time_points);
            (s_t, s_c, ite_i)
        };
        let rows: Vec<(Vec<f64>, Vec<f64>, f64)> = if n * n_times.max(1) >= 4096 {
            covariates
                .par_iter()
                .zip(treatment.par_iter())
                .map(eval_row)
                .collect()
        } else {
            covariates
                .iter()
                .zip(treatment.iter())
                .map(eval_row)
                .collect()
        };

        let mut survival_treated = Vec::with_capacity(n);
        let mut survival_control = Vec::with_capacity(n);
        let mut ite = Vec::with_capacity(n);
        let mut avg_surv_t = vec![0.0; n_times];
        let mut avg_surv_c = vec![0.0; n_times];
        let mut ite_sum = 0.0;

        for (s_t, s_c, ite_i) in rows {
            for k in 0..n_times {
                avg_surv_t[k] += s_t[k];
                avg_surv_c[k] += s_c[k];
            }
            ite_sum += ite_i;
            survival_treated.push(s_t);
            survival_control.push(s_c);
            ite.push(ite_i);
        }

        let inv_n = 1.0 / n as f64;
        let ate = ite_sum * inv_n;
        for k in 0..n_times {
            avg_surv_t[k] *= inv_n;
            avg_surv_c[k] *= inv_n;
        }
        let ate_rmst =
            compute_rmst(&avg_surv_t, &time_points) - compute_rmst(&avg_surv_c, &time_points);

        CounterfactualSurvivalResult {
            ite,
            survival_treated,
            survival_control,
            time_points,
            ate,
            ate_rmst,
        }
    }))
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct TVSurvCausConfig {
    #[pyo3(get, set)]
    pub hidden_dim: usize,
    #[pyo3(get, set)]
    pub num_rnn_layers: usize,
    #[pyo3(get, set)]
    pub balance_lambda: f64,
    #[pyo3(get, set)]
    pub learning_rate: f64,
    #[pyo3(get, set)]
    pub n_epochs: usize,
    #[pyo3(get, set)]
    pub dropout_rate: f64,
}

#[pymethods]
impl TVSurvCausConfig {
    #[new]
    #[pyo3(signature = (
        hidden_dim=64,
        num_rnn_layers=2,
        balance_lambda=1.0,
        learning_rate=0.001,
        n_epochs=100,
        dropout_rate=0.1
    ))]
    pub fn new(
        hidden_dim: usize,
        num_rnn_layers: usize,
        balance_lambda: f64,
        learning_rate: f64,
        n_epochs: usize,
        dropout_rate: f64,
    ) -> Self {
        Self {
            hidden_dim,
            num_rnn_layers,
            balance_lambda,
            learning_rate,
            n_epochs,
            dropout_rate,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct TVSurvCausResult {
    #[pyo3(get)]
    pub counterfactual_survival: Vec<Vec<Vec<f64>>>,
    #[pyo3(get)]
    pub time_varying_ite: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub time_points: Vec<f64>,
    #[pyo3(get)]
    pub treatment_times: Vec<f64>,
}

#[pyfunction]
#[pyo3(signature = (
    covariates_sequence,
    treatment_sequence,
    _time,
    _event,
    time_points,
    config=None
))]
pub fn estimate_tv_survcaus(
    covariates_sequence: Vec<Vec<Vec<f64>>>,
    treatment_sequence: Vec<Vec<i32>>,
    _time: Vec<f64>,
    _event: Vec<i32>,
    time_points: Vec<f64>,
    config: Option<TVSurvCausConfig>,
) -> PyResult<TVSurvCausResult> {
    let _config = config.unwrap_or_else(|| TVSurvCausConfig::new(64, 2, 1.0, 0.001, 100, 0.1));

    let n = covariates_sequence.len();
    if n == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Input must be non-empty",
        ));
    }

    Ok(crate::causal::detach_gil(move || {
        let n_time_steps = covariates_sequence[0].len();
        let treatment_times: Vec<f64> = (0..n_time_steps).map(|t| t as f64).collect();

        let eval_seq = |(cov_seq, treat_seq): (&Vec<Vec<f64>>, &Vec<i32>)| {
            let dim = if cov_seq.is_empty() {
                0
            } else {
                cov_seq[0].len()
            };
            let mut hidden_state = vec![0.0; dim];
            let mut surv_seq = Vec::with_capacity(cov_seq.len());
            let mut ite_seq = Vec::with_capacity(cov_seq.len());
            let mut decay = 1.0;

            for (cov, &treat) in cov_seq.iter().zip(treat_seq.iter()) {
                let treat_mult = if treat == 1 { 1.1 } else { 1.0 };
                let mut repr_sum = 0.0;
                for (h, &c) in hidden_state.iter_mut().zip(cov.iter()) {
                    let val = (c * 0.6 + *h * 0.4 * decay) * treat_mult;
                    *h = val;
                    repr_sum += val;
                }
                decay *= 0.9;

                let linear_pred = repr_sum / dim as f64;
                let neg_rate = -0.1 * linear_pred.abs();
                let surv: Vec<f64> = time_points
                    .iter()
                    .map(|&t| (neg_rate * t).exp().clamp(0.0, 1.0))
                    .collect();
                let rmst = compute_rmst(&surv, &time_points);
                surv_seq.push(surv);
                ite_seq.push(rmst);
            }

            (surv_seq, ite_seq)
        };
        let (counterfactual_survival, time_varying_ite): (Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>) =
            if n * n_time_steps.max(1) * time_points.len().max(1) >= 4096 {
                covariates_sequence
                    .par_iter()
                    .zip(treatment_sequence.par_iter())
                    .map(eval_seq)
                    .unzip()
            } else {
                covariates_sequence
                    .iter()
                    .zip(treatment_sequence.iter())
                    .map(eval_seq)
                    .unzip()
            };

        TVSurvCausResult {
            counterfactual_survival,
            time_varying_ite,
            time_points,
            treatment_times,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_default() {
        let config =
            CounterfactualSurvivalConfig::new(64, None, 1.0, 0.001, 100, 64, 0.1, None).unwrap();
        assert_eq!(config.representation_dim, 64);
        assert_eq!(config.hidden_dims, vec![128, 64]);
    }

    #[test]
    fn test_rmst() {
        let survival = vec![1.0, 0.9, 0.8, 0.7, 0.6];
        let time_points = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let rmst = compute_rmst(&survival, &time_points);
        assert!(rmst > 0.0);
        assert!(rmst < 4.0);
    }
}
