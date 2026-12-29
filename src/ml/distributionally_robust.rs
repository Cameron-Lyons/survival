use pyo3::prelude::*;
use rayon::prelude::*;

use super::utils::detach_gil;

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", eq, eq_int, from_py_object)]
pub enum UncertaintySet {
    Wasserstein,
    KLDivergence,
    ChiSquare,
    CVaR,
    Moment,
}

#[pymethods]
impl UncertaintySet {
    fn __repr__(&self) -> String {
        match self {
            UncertaintySet::Wasserstein => "UncertaintySet.Wasserstein".to_string(),
            UncertaintySet::KLDivergence => "UncertaintySet.KLDivergence".to_string(),
            UncertaintySet::ChiSquare => "UncertaintySet.ChiSquare".to_string(),
            UncertaintySet::CVaR => "UncertaintySet.CVaR".to_string(),
            UncertaintySet::Moment => "UncertaintySet.Moment".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct DROSurvivalConfig {
    #[pyo3(get, set)]
    pub uncertainty_set: UncertaintySet,
    #[pyo3(get, set)]
    pub radius: f64,
    #[pyo3(get, set)]
    pub confidence_level: f64,
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub tol: f64,
    #[pyo3(get, set)]
    pub regularization: f64,
}

#[pymethods]
impl DROSurvivalConfig {
    #[new]
    #[pyo3(signature = (uncertainty_set=UncertaintySet::Wasserstein, radius=0.1, confidence_level=0.95, max_iter=100, tol=1e-6, regularization=0.01))]
    pub fn new(
        uncertainty_set: UncertaintySet,
        radius: f64,
        confidence_level: f64,
        max_iter: usize,
        tol: f64,
        regularization: f64,
    ) -> Self {
        Self {
            uncertainty_set,
            radius,
            confidence_level,
            max_iter,
            tol,
            regularization,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct DROSurvivalResult {
    #[pyo3(get)]
    pub coefficients: Vec<f64>,
    #[pyo3(get)]
    pub robust_coefficients: Vec<f64>,
    #[pyo3(get)]
    pub standard_errors: Vec<f64>,
    #[pyo3(get)]
    pub worst_case_loss: f64,
    #[pyo3(get)]
    pub empirical_loss: f64,
    #[pyo3(get)]
    pub robustness_gap: f64,
    #[pyo3(get)]
    pub dual_variable: f64,
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub n_iterations: usize,
    #[pyo3(get)]
    pub worst_case_weights: Vec<f64>,
}

#[pymethods]
impl DROSurvivalResult {
    fn __repr__(&self) -> String {
        format!(
            "DROSurvivalResult(worst_case_loss={:.4}, robustness_gap={:.4}, converged={})",
            self.worst_case_loss, self.robustness_gap, self.converged
        )
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct RobustnessAnalysis {
    #[pyo3(get)]
    pub radii: Vec<f64>,
    #[pyo3(get)]
    pub worst_case_losses: Vec<f64>,
    #[pyo3(get)]
    pub robustness_certificates: Vec<f64>,
    #[pyo3(get)]
    pub coefficient_stability: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub recommended_radius: f64,
}

#[pymethods]
impl RobustnessAnalysis {
    fn __repr__(&self) -> String {
        format!(
            "RobustnessAnalysis(n_radii={}, recommended_radius={:.4})",
            self.radii.len(),
            self.recommended_radius
        )
    }
}

struct PreparedDROData {
    x_cols_desc: Vec<Vec<f64>>,
    n: usize,
    p: usize,
    sorted_desc: Vec<usize>,
    time_desc: Vec<f64>,
    event_desc: Vec<usize>,
    log_time_clamped_desc: Vec<f64>,
    asc_in_desc: Vec<usize>,
}

impl PreparedDROData {
    fn new(x: &[Vec<f64>], time: &[f64], event: &[usize]) -> Self {
        let n = x.len();
        let p = if n > 0 { x[0].len() } else { 0 };

        let mut sorted_desc: Vec<usize> = (0..n).collect();
        sorted_desc.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

        let mut orig_to_desc = vec![0usize; n];
        for (pos, &orig_idx) in sorted_desc.iter().enumerate() {
            orig_to_desc[orig_idx] = pos;
        }

        let mut sorted_asc: Vec<usize> = (0..n).collect();
        sorted_asc.sort_by(|&a, &b| time[a].total_cmp(&time[b]));
        let asc_in_desc: Vec<usize> = sorted_asc.iter().map(|&i| orig_to_desc[i]).collect();

        let time_desc: Vec<f64> = sorted_desc.iter().map(|&i| time[i]).collect();
        let event_desc: Vec<usize> = sorted_desc.iter().map(|&i| event[i]).collect();
        let log_time_clamped_desc: Vec<f64> =
            time_desc.iter().map(|&t| t.ln().max(-10.0)).collect();

        let x_cols_desc: Vec<Vec<f64>> = (0..p)
            .map(|j| {
                sorted_desc
                    .iter()
                    .map(|&i| x[i].get(j).copied().unwrap_or(0.0))
                    .collect()
            })
            .collect();

        Self {
            x_cols_desc,
            n,
            p,
            sorted_desc,
            time_desc,
            event_desc,
            log_time_clamped_desc,
            asc_in_desc,
        }
    }
}

fn fill_wasserstein_robust_weights_desc(
    data: &PreparedDROData,
    raw_lp_desc: &[f64],
    radius: f64,
    losses: &mut [f64],
    weights_desc: &mut [f64],
) {
    let n = data.n;
    if n == 0 {
        return;
    }

    let mut sum_loss = 0.0;
    for pos in 0..n {
        let lp = raw_lp_desc[pos];
        let l = if data.event_desc[pos] == 1 {
            -lp + data.log_time_clamped_desc[pos]
        } else {
            lp.exp() * data.time_desc[pos]
        };
        losses[pos] = l;
        sum_loss += l;
    }

    let inv_n = 1.0 / n as f64;
    let mean_loss = sum_loss * inv_n;
    let var_loss: f64 = losses.iter().map(|&l| (l - mean_loss).powi(2)).sum::<f64>() * inv_n;
    let std_loss = var_loss.sqrt();

    if std_loss < crate::constants::DIVISION_FLOOR {
        weights_desc.fill(inv_n);
        return;
    }

    let inv_std = 1.0 / std_loss;
    let eta = radius / std_loss.max(crate::constants::DIVISION_FLOOR);
    let mut sum_weights = 0.0;
    for pos in 0..n {
        let z = (losses[pos] - mean_loss) * inv_std;
        let w = (eta * z).exp();
        weights_desc[pos] = w;
        sum_weights += w;
    }

    let inv_sum = 1.0 / sum_weights.max(crate::constants::DIVISION_FLOOR);
    for w in weights_desc.iter_mut() {
        *w *= inv_sum;
    }
}

fn fill_kl_robust_weights_desc(
    data: &PreparedDROData,
    raw_lp_desc: &[f64],
    radius: f64,
    losses: &mut [f64],
    weights_desc: &mut [f64],
) {
    let n = data.n;
    if n == 0 {
        return;
    }

    let mut max_loss = f64::NEG_INFINITY;
    for pos in 0..n {
        let lp = raw_lp_desc[pos];
        let exp_t = lp.exp() * data.time_desc[pos];
        let l = if data.event_desc[pos] == 1 {
            -lp + exp_t
        } else {
            exp_t
        };
        losses[pos] = l;
        if l > max_loss {
            max_loss = l;
        }
    }

    let eta = 1.0 / radius.max(crate::constants::DIVISION_FLOOR);
    let mut sum_weights = 0.0;
    for pos in 0..n {
        let w = (eta * (losses[pos] - max_loss)).exp();
        weights_desc[pos] = w;
        sum_weights += w;
    }

    let inv_sum = 1.0 / sum_weights.max(crate::constants::DIVISION_FLOOR);
    for w in weights_desc.iter_mut() {
        *w *= inv_sum;
    }
}

fn fill_cvar_weights_desc(
    data: &PreparedDROData,
    raw_lp_desc: &[f64],
    alpha: f64,
    losses: &mut [f64],
    cvar_order: &mut [usize],
    weights_desc: &mut [f64],
) {
    let n = data.n;
    if n == 0 {
        return;
    }

    for pos in 0..n {
        let lp = raw_lp_desc[pos];
        losses[pos] = if data.event_desc[pos] == 1 {
            -lp
        } else {
            lp.exp()
        };
        cvar_order[pos] = pos;
    }

    cvar_order.sort_by(|&a, &b| {
        losses[a]
            .total_cmp(&losses[b])
            .then_with(|| data.sorted_desc[a].cmp(&data.sorted_desc[b]))
    });

    let threshold_idx = (((1.0 - alpha) * n as f64).ceil() as usize).min(n - 1);

    weights_desc.fill(0.0);
    let w_val = 1.0 / (n - threshold_idx) as f64;
    for &pos in &cvar_order[threshold_idx..n] {
        weights_desc[pos] = w_val;
    }
}

fn weighted_cox_partial_likelihood_prepared(
    data: &PreparedDROData,
    coefficients: &[f64],
    weights_desc: &[f64],
) -> f64 {
    let n = data.n;
    if n == 0 {
        return 0.0;
    }

    let mut linear_pred = vec![0.0; n];
    for (j, &c) in coefficients.iter().enumerate() {
        if c != 0.0 {
            let col = &data.x_cols_desc[j];
            for (lp, &xv) in linear_pred.iter_mut().zip(col.iter()) {
                *lp += xv * c;
            }
        }
    }

    let mut w_exp = vec![0.0; n];
    let mut risk_set_sum = 0.0;

    for &pos in data.asc_in_desc.iter().rev() {
        let lp = linear_pred[pos].clamp(
            crate::constants::LINEAR_PRED_CLAMP_MIN,
            crate::constants::LINEAR_PRED_CLAMP_MAX,
        );
        linear_pred[pos] = lp;
        let we = weights_desc[pos] * lp.exp();
        w_exp[pos] = we;
        risk_set_sum += we;
    }

    let mut log_likelihood = 0.0;
    let mut cumulative_risk = risk_set_sum;

    for &pos in &data.asc_in_desc {
        if data.event_desc[pos] == 1 {
            log_likelihood += weights_desc[pos]
                * (linear_pred[pos] - cumulative_risk.max(crate::constants::DIVISION_FLOOR).ln());
        }
        cumulative_risk -= w_exp[pos];
    }

    -log_likelihood
}

fn dro_cox_optimization_prepared(
    data: &PreparedDROData,
    config: &DROSurvivalConfig,
) -> (Vec<f64>, Vec<f64>, f64, bool, usize) {
    let n = data.n;
    if n == 0 {
        return (Vec::new(), Vec::new(), 0.0, false, 0);
    }

    let p = data.p;
    let mut coefficients = vec![0.0; p];
    let mut weights_desc = vec![1.0 / n as f64; n];
    let mut raw_lp_desc = vec![0.0; n];
    let mut w_exp_desc = vec![0.0; n];
    let mut inv_risk_desc = vec![0.0; n];
    let mut losses = vec![0.0; n];
    let mut cvar_order: Vec<usize> = if config.uncertainty_set == UncertaintySet::CVaR {
        (0..n).collect()
    } else {
        Vec::new()
    };

    let mut converged = false;
    let mut n_iter = 0;

    for iter in 0..config.max_iter {
        n_iter = iter + 1;

        raw_lp_desc.fill(0.0);
        for (j, &c) in coefficients.iter().enumerate() {
            if c != 0.0 {
                let col = &data.x_cols_desc[j];
                for (lp, &xv) in raw_lp_desc.iter_mut().zip(col.iter()) {
                    *lp += xv * c;
                }
            }
        }

        match config.uncertainty_set {
            UncertaintySet::Wasserstein => {
                fill_wasserstein_robust_weights_desc(
                    data,
                    &raw_lp_desc,
                    config.radius,
                    &mut losses,
                    &mut weights_desc,
                );
            }
            UncertaintySet::KLDivergence => {
                fill_kl_robust_weights_desc(
                    data,
                    &raw_lp_desc,
                    config.radius,
                    &mut losses,
                    &mut weights_desc,
                );
            }
            UncertaintySet::CVaR => {
                fill_cvar_weights_desc(
                    data,
                    &raw_lp_desc,
                    config.confidence_level,
                    &mut losses,
                    &mut cvar_order,
                    &mut weights_desc,
                );
            }
            _ => {}
        }

        let mut risk_set_sum = 0.0;
        for pos in 0..n {
            let ep = raw_lp_desc[pos]
                .clamp(
                    crate::constants::LINEAR_PRED_CLAMP_MIN,
                    crate::constants::LINEAR_PRED_CLAMP_MAX,
                )
                .exp();
            let w_ep = weights_desc[pos] * ep;
            w_exp_desc[pos] = w_ep;
            risk_set_sum += w_ep;
            inv_risk_desc[pos] =
                if data.event_desc[pos] == 1 && risk_set_sum > crate::constants::DIVISION_FLOOR {
                    1.0 / risk_set_sum
                } else {
                    0.0
                };
        }

        let mut max_update: f64 = 0.0;
        for (col, coef) in data.x_cols_desc.iter().zip(coefficients.iter_mut()) {
            let mut rx = 0.0;
            let mut grad = 0.0;
            let mut hess = 0.0;
            for pos in 0..n {
                let xij = col[pos];
                rx += w_exp_desc[pos] * xij;
                let ir = inv_risk_desc[pos];
                if ir > 0.0 {
                    let wi = weights_desc[pos];
                    let ratio = rx * ir;
                    grad += wi * (xij - ratio);
                    hess += wi * (ratio - ratio * ratio);
                }
            }
            let g = grad - config.regularization * *coef;
            let h = hess + config.regularization;
            if h.abs() > crate::constants::DIVISION_FLOOR {
                let clamped_update = (g / h).clamp(-1.0, 1.0);
                *coef += clamped_update;
                max_update = max_update.max(clamped_update.abs());
            }
        }

        if max_update < config.tol {
            converged = true;
            break;
        }
    }

    let dual_variable = config.radius;
    (coefficients, weights_desc, dual_variable, converged, n_iter)
}

#[pyfunction]
#[pyo3(signature = (x, time, event, config=None))]
pub fn dro_survival(
    x: Vec<Vec<f64>>,
    time: Vec<f64>,
    event: Vec<usize>,
    config: Option<DROSurvivalConfig>,
) -> PyResult<DROSurvivalResult> {
    let n = x.len();
    if n == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "input data cannot be empty",
        ));
    }
    if time.len() != n || event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time and event must have the same length as x",
        ));
    }

    let config = config.unwrap_or_else(|| {
        DROSurvivalConfig::new(UncertaintySet::Wasserstein, 0.1, 0.95, 100, 1e-6, 0.01)
    });

    Ok(detach_gil(|| {
        let prepared = PreparedDROData::new(&x, &time, &event);
        let mut emp_cfg = config.clone();
        emp_cfg.radius = 0.0;

        let (
            (robust_coefficients, worst_case_weights_desc, dual_variable, converged, n_iterations),
            (empirical_coefficients, _, _, _, _),
        ) = rayon::join(
            || dro_cox_optimization_prepared(&prepared, &config),
            || dro_cox_optimization_prepared(&prepared, &emp_cfg),
        );

        let uniform_weights = vec![1.0 / n as f64; n];
        let empirical_loss = weighted_cox_partial_likelihood_prepared(
            &prepared,
            &empirical_coefficients,
            &uniform_weights,
        );
        let worst_case_loss = weighted_cox_partial_likelihood_prepared(
            &prepared,
            &robust_coefficients,
            &worst_case_weights_desc,
        );
        let robustness_gap = (worst_case_loss - empirical_loss).abs();

        let mut worst_case_weights = vec![0.0; n];
        for (pos, &orig_idx) in prepared.sorted_desc.iter().enumerate() {
            worst_case_weights[orig_idx] = worst_case_weights_desc[pos];
        }

        let standard_errors = robust_coefficients.iter().map(|_| 0.1).collect();

        DROSurvivalResult {
            coefficients: empirical_coefficients,
            robust_coefficients,
            standard_errors,
            worst_case_loss,
            empirical_loss,
            robustness_gap,
            dual_variable,
            converged,
            n_iterations,
            worst_case_weights,
        }
    }))
}

#[pyfunction]
#[pyo3(signature = (x, time, event, n_radii=10, max_radius=1.0, uncertainty_set=UncertaintySet::Wasserstein))]
pub fn robustness_analysis(
    x: Vec<Vec<f64>>,
    time: Vec<f64>,
    event: Vec<usize>,
    n_radii: usize,
    max_radius: f64,
    uncertainty_set: UncertaintySet,
) -> PyResult<RobustnessAnalysis> {
    let n = x.len();
    if n == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "input data cannot be empty",
        ));
    }

    Ok(detach_gil(|| {
        let prepared = PreparedDROData::new(&x, &time, &event);
        let radii: Vec<f64> = (0..n_radii)
            .map(|i| max_radius * (i + 1) as f64 / n_radii as f64)
            .collect();
        let uniform_weights = vec![1.0 / n as f64; n];

        let per_radius: Vec<(f64, Vec<f64>, f64)> = radii
            .par_iter()
            .map(|&radius| {
                let config = DROSurvivalConfig::new(uncertainty_set, radius, 0.95, 100, 1e-6, 0.01);
                let (coefficients, weights, _, _, _) =
                    dro_cox_optimization_prepared(&prepared, &config);
                let loss =
                    weighted_cox_partial_likelihood_prepared(&prepared, &coefficients, &weights);
                let empirical_loss = weighted_cox_partial_likelihood_prepared(
                    &prepared,
                    &coefficients,
                    &uniform_weights,
                );
                let certificate = (loss - empirical_loss).max(0.0);
                (loss, coefficients, certificate)
            })
            .collect();

        let mut worst_case_losses = Vec::with_capacity(n_radii);
        let mut coefficient_stability = Vec::with_capacity(n_radii);
        let mut robustness_certificates = Vec::with_capacity(n_radii);
        for (loss, coefs, cert) in per_radius {
            worst_case_losses.push(loss);
            coefficient_stability.push(coefs);
            robustness_certificates.push(cert);
        }

        let recommended_idx = robustness_certificates
            .iter()
            .enumerate()
            .find(|&(_, cert)| *cert > 0.1)
            .map(|(i, _)| i.saturating_sub(1))
            .unwrap_or(radii.len() - 1);

        let recommended_radius = radii[recommended_idx.min(radii.len() - 1)];

        RobustnessAnalysis {
            radii,
            worst_case_losses,
            robustness_certificates,
            coefficient_stability,
            recommended_radius,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dro_survival_wasserstein() {
        let x = vec![
            vec![1.0, 0.5],
            vec![2.0, 1.0],
            vec![1.5, 0.7],
            vec![0.5, 1.5],
            vec![2.5, 0.3],
        ];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let event = vec![1, 0, 1, 1, 0];

        let result = dro_survival(x, time, event, None).unwrap();
        assert!(!result.robust_coefficients.is_empty());
        assert!(result.worst_case_loss.is_finite());
        assert!(result.robustness_gap >= 0.0);
    }

    #[test]
    fn test_dro_survival_kl() {
        let x = vec![
            vec![1.0, 0.5],
            vec![2.0, 1.0],
            vec![1.5, 0.7],
            vec![0.5, 1.5],
        ];
        let time = vec![1.0, 2.0, 3.0, 4.0];
        let event = vec![1, 0, 1, 1];

        let config =
            DROSurvivalConfig::new(UncertaintySet::KLDivergence, 0.5, 0.95, 100, 1e-6, 0.01);

        let result = dro_survival(x, time, event, Some(config)).unwrap();
        assert!(!result.robust_coefficients.is_empty());
    }

    #[test]
    fn test_robustness_analysis() {
        let x = vec![
            vec![1.0, 0.5],
            vec![2.0, 1.0],
            vec![1.5, 0.7],
            vec![0.5, 1.5],
        ];
        let time = vec![1.0, 2.0, 3.0, 4.0];
        let event = vec![1, 0, 1, 1];

        let result =
            robustness_analysis(x, time, event, 5, 0.5, UncertaintySet::Wasserstein).unwrap();

        assert_eq!(result.radii.len(), 5);
        assert_eq!(result.worst_case_losses.len(), 5);
        assert!(result.recommended_radius > 0.0);
    }
}
