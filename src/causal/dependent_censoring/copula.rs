#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]

pub enum CopulaType {
    Clayton,
    Frank,
    Gumbel,
    Gaussian,
    Independent,
}

#[cfg(any(test, feature = "python"))]
#[pymethods]
impl CopulaType {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "clayton" => Ok(CopulaType::Clayton),
            "frank" => Ok(CopulaType::Frank),
            "gumbel" => Ok(CopulaType::Gumbel),
            "gaussian" | "normal" => Ok(CopulaType::Gaussian),
            "independent" | "indep" => Ok(CopulaType::Independent),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown copula type",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CopulaCensoringConfig {
    #[pyo3(get, set)]
    pub copula_type: CopulaType,
    #[pyo3(get, set)]
    pub theta: Option<f64>,
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub tol: f64,
    #[pyo3(get, set)]
    pub n_grid: usize,
}

#[pymethods]
impl CopulaCensoringConfig {
    #[new]
    #[pyo3(signature = (copula_type=CopulaType::Clayton, theta=None, max_iter=100, tol=1e-6, n_grid=100))]
    pub fn new(
        copula_type: CopulaType,
        theta: Option<f64>,
        max_iter: usize,
        tol: f64,
        n_grid: usize,
    ) -> Self {
        CopulaCensoringConfig {
            copula_type,
            theta,
            max_iter,
            tol,
            n_grid,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CopulaCensoringResult {
    #[pyo3(get)]
    pub theta: f64,
    #[pyo3(get)]
    pub theta_se: f64,
    #[pyo3(get)]
    pub kendall_tau: f64,
    #[pyo3(get)]
    pub marginal_survival_t: Vec<f64>,
    #[pyo3(get)]
    pub marginal_survival_c: Vec<f64>,
    #[pyo3(get)]
    pub joint_survival: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub eval_times: Vec<f64>,
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[pyo3(get)]
    pub aic: f64,
    #[pyo3(get)]
    pub n_iter: usize,
    #[pyo3(get)]
    pub converged: bool,
}

fn copula_density(u: f64, v: f64, theta: f64, copula_type: &CopulaType) -> f64 {
    let u = u.clamp(
        crate::constants::DIVISION_FLOOR,
        1.0 - crate::constants::DIVISION_FLOOR,
    );
    let v = v.clamp(
        crate::constants::DIVISION_FLOOR,
        1.0 - crate::constants::DIVISION_FLOOR,
    );

    match copula_type {
        CopulaType::Clayton => {
            if theta <= 0.0 {
                return 1.0;
            }
            let a = u.powf(-theta) + v.powf(-theta) - 1.0;
            if a <= 0.0 {
                return crate::constants::DIVISION_FLOOR;
            }
            (1.0 + theta) * (u * v).powf(-theta - 1.0) * a.powf(-2.0 - 1.0 / theta)
        }
        CopulaType::Frank => {
            if theta.abs() < crate::constants::DIVISION_FLOOR {
                return 1.0;
            }
            let a = (-theta).exp() - 1.0;
            let b = (-theta * u).exp() - 1.0;
            let c = (-theta * v).exp() - 1.0;
            let d = (-theta).exp() - 1.0;
            -theta * a * (-theta * (u + v)).exp() / (d + b * c / a).powi(2)
        }
        CopulaType::Gumbel => {
            if theta <= 1.0 {
                return 1.0;
            }
            let lu = (-u.ln()).powf(theta);
            let lv = (-v.ln()).powf(theta);
            let s = lu + lv;
            let c = (-s.powf(1.0 / theta)).exp();
            let term1 = s.powf(2.0 / theta - 2.0);
            let term2 = (lu * lv).powf(1.0 - 1.0 / theta);
            let term3 = (theta - 1.0 + s.powf(1.0 / theta)) / (u * v);
            c * term1 * term2 * term3
        }
        CopulaType::Gaussian => {
            let rho = theta.clamp(-0.999, 0.999);
            let x = probit(u);
            let y = probit(v);
            let det = 1.0 - rho * rho;
            let exp_term = -(x * x + y * y - 2.0 * rho * x * y) / (2.0 * det);
            (1.0 / (2.0 * std::f64::consts::PI * det.sqrt())) * exp_term.exp()
                / (normal_pdf(x) * normal_pdf(y)).max(crate::constants::DIVISION_FLOOR)
        }
        CopulaType::Independent => 1.0,
    }
}

fn copula_cdf(u: f64, v: f64, theta: f64, copula_type: &CopulaType) -> f64 {
    let u = u.clamp(
        crate::constants::DIVISION_FLOOR,
        1.0 - crate::constants::DIVISION_FLOOR,
    );
    let v = v.clamp(
        crate::constants::DIVISION_FLOOR,
        1.0 - crate::constants::DIVISION_FLOOR,
    );

    match copula_type {
        CopulaType::Clayton => {
            if theta <= 0.0 {
                return u * v;
            }
            let a = u.powf(-theta) + v.powf(-theta) - 1.0;
            if a <= 0.0 {
                return 0.0;
            }
            a.powf(-1.0 / theta)
        }
        CopulaType::Frank => {
            if theta.abs() < crate::constants::DIVISION_FLOOR {
                return u * v;
            }
            let a = ((-theta * u).exp() - 1.0) * ((-theta * v).exp() - 1.0);
            let b = (-theta).exp() - 1.0;
            -theta.recip() * (1.0 + a / b).ln()
        }
        CopulaType::Gumbel => {
            if theta <= 1.0 {
                return u * v;
            }
            let lu = (-u.ln()).powf(theta);
            let lv = (-v.ln()).powf(theta);
            (-(lu + lv).powf(1.0 / theta)).exp()
        }
        CopulaType::Gaussian => {
            let rho = theta.clamp(-0.999, 0.999);
            let x = probit(u);
            let y = probit(v);
            bivariate_normal_cdf(x, y, rho)
        }
        CopulaType::Independent => u * v,
    }
}

fn probit(p: f64) -> f64 {
    crate::internal::statistical::normal_inverse_cdf(p.clamp(
        crate::constants::DIVISION_FLOOR,
        1.0 - crate::constants::DIVISION_FLOOR,
    ))
}

fn bivariate_normal_cdf(x: f64, y: f64, rho: f64) -> f64 {
    if rho.abs() < crate::constants::DIVISION_FLOOR {
        return normal_cdf(x) * normal_cdf(y);
    }

    let a = -x;
    let b = -y;
    let r = rho;

    let mut sum = 0.0;
    let weights = [
        0.24914704581340277,
        0.2491470458134028,
        0.2334925365383548,
        0.2334925365383548,
        0.2031674267230659,
        0.2031674267230659,
    ];
    let points = [
        -0.2011940939974345,
        0.2011940939974345,
        -0.3941513470775634,
        0.3941513470775634,
        -0.5709721726085388,
        0.5709721726085388,
    ];

    for i in 0..6 {
        let t = points[i];
        let z = (1.0 + t) / 2.0;
        let rt = (1.0 - r * r * z * z).sqrt();
        let term1 = normal_cdf((b - r * a * z) / rt);
        let term2 = normal_cdf((a - r * b * z) / rt);
        sum += weights[i] * (term1 * normal_pdf(a * z) + term2 * normal_pdf(b * z));
    }

    let result = normal_cdf(a) * normal_cdf(b) + r * sum / 4.0;
    result.clamp(0.0, 1.0)
}

fn kendall_tau_from_theta(theta: f64, copula_type: &CopulaType) -> f64 {
    match copula_type {
        CopulaType::Clayton => theta / (theta + 2.0),
        CopulaType::Frank => {
            if theta.abs() < crate::constants::DIVISION_FLOOR {
                0.0
            } else {
                1.0 - 4.0 / theta * (1.0 - debye_1(theta))
            }
        }
        CopulaType::Gumbel => 1.0 - 1.0 / theta,
        CopulaType::Gaussian => 2.0 / std::f64::consts::PI * theta.asin(),
        CopulaType::Independent => 0.0,
    }
}

fn debye_1(x: f64) -> f64 {
    if x.abs() < crate::constants::DIVISION_FLOOR {
        return 1.0;
    }
    let n = 100;
    let mut sum = 0.0;
    for i in 1..=n {
        let t = i as f64 / n as f64 * x;
        sum += t / (t.exp() - 1.0) * (x / n as f64);
    }
    sum / x
}

#[pyfunction]
#[pyo3(signature = (time, event, censoring_indicator, covariates, config))]
pub fn copula_censoring_model(
    time: Vec<f64>,
    event: Vec<i32>,
    censoring_indicator: Vec<i32>,
    covariates: Vec<f64>,
    config: &CopulaCensoringConfig,
) -> PyResult<CopulaCensoringResult> {
    let n = time.len();
    if event.len() != n || censoring_indicator.len() != n {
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
        let max_time = time.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let n_grid = config.n_grid;
        let eval_times: Vec<f64> = (0..n_grid)
            .map(|i| (i as f64 + 1.0) / n_grid as f64 * max_time)
            .collect();

        let mut sorted_indices: Vec<usize> = (0..n).collect();
        sorted_indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

        let marginal_survival_t =
            estimate_km_presorted(&time, &event, &sorted_indices, &eval_times);
        let marginal_survival_c =
            estimate_km_presorted(&time, &censoring_indicator, &sorted_indices, &eval_times);

        // Bin observations by eval_times grid cell once (O(n log n_grid)), collapsing the inner
        // MLE loop from O(max_iter * n * n_grid) to O(max_iter * n_grid).
        let mut cnt_ev = vec![0usize; n_grid];
        let mut cnt_cens = vec![0usize; n_grid];
        let mut cnt_other = vec![0usize; n_grid];

        for i in 0..n {
            let idx = eval_times
                .partition_point(|&t| t < time[i])
                .min(n_grid.saturating_sub(1));
            if event[i] == 1 && censoring_indicator[i] == 0 {
                cnt_ev[idx] += 1;
            } else if event[i] == 0 && censoring_indicator[i] == 1 {
                cnt_cens[idx] += 1;
            } else {
                cnt_other[idx] += 1;
            }
        }

        struct GridBin {
            u: f64,
            v: f64,
            f_t: f64,
            f_c: f64,
            cnt_ev: f64,
            cnt_cens: f64,
            cnt_other: f64,
            cnt_tot: f64,
        }

        let mut bins = Vec::with_capacity(n_grid);
        for g in 0..n_grid {
            let tot = cnt_ev[g] + cnt_cens[g] + cnt_other[g];
            if tot == 0 {
                continue;
            }
            let s_t = marginal_survival_t[g].clamp(
                crate::constants::DIVISION_FLOOR,
                1.0 - crate::constants::DIVISION_FLOOR,
            );
            let s_c = marginal_survival_c[g].clamp(
                crate::constants::DIVISION_FLOOR,
                1.0 - crate::constants::DIVISION_FLOOR,
            );
            let f_t = if g > 0 {
                (marginal_survival_t[g - 1] - s_t).max(crate::constants::DIVISION_FLOOR)
            } else {
                (1.0 - s_t).max(crate::constants::DIVISION_FLOOR)
            };
            let f_c = if g > 0 {
                (marginal_survival_c[g - 1] - s_c).max(crate::constants::DIVISION_FLOOR)
            } else {
                (1.0 - s_c).max(crate::constants::DIVISION_FLOOR)
            };
            bins.push(GridBin {
                u: 1.0 - s_t,
                v: 1.0 - s_c,
                f_t,
                f_c,
                cnt_ev: cnt_ev[g] as f64,
                cnt_cens: cnt_cens[g] as f64,
                cnt_other: cnt_other[g] as f64,
                cnt_tot: tot as f64,
            });
        }

        let mut theta = config.theta.unwrap_or(1.0);
        let mut converged = false;
        let mut n_iter = 0;
        let mut prev_loglik = f64::NEG_INFINITY;
        let eps = 0.01;
        let inv_2eps = 1.0 / (2.0 * eps);
        let inv_eps2 = 1.0 / (eps * eps);

        for iter in 0..config.max_iter {
            n_iter = iter + 1;

            let mut loglik = 0.0;
            let mut gradient = 0.0;
            let mut hessian = 0.0;

            for bin in &bins {
                let c_curr = copula_density(bin.u, bin.v, theta, &config.copula_type);
                if bin.cnt_ev > 0.0 {
                    loglik += bin.cnt_ev * (bin.f_t * c_curr).max(1e-300).ln();
                }
                if bin.cnt_cens > 0.0 {
                    loglik += bin.cnt_cens * (bin.f_c * c_curr).max(1e-300).ln();
                }
                if bin.cnt_other > 0.0 {
                    let c_cdf = copula_cdf(bin.u, bin.v, theta, &config.copula_type);
                    let joint_surv = 1.0 - bin.u - bin.v + c_cdf;
                    loglik += bin.cnt_other * joint_surv.max(1e-300).ln();
                }

                if c_curr > crate::constants::DIVISION_FLOOR {
                    let c_plus = copula_density(bin.u, bin.v, theta + eps, &config.copula_type);
                    let c_minus = copula_density(bin.u, bin.v, theta - eps, &config.copula_type);
                    let d1 = (c_plus - c_minus) * inv_2eps / c_curr;
                    let d2 = ((c_plus - 2.0 * c_curr + c_minus) * inv_eps2) / c_curr - d1 * d1;
                    gradient += bin.cnt_tot * d1;
                    hessian += bin.cnt_tot * d2;
                }
            }

            if hessian.abs() > crate::constants::DIVISION_FLOOR {
                let update = gradient / (-hessian).max(crate::constants::DIVISION_FLOOR);
                theta += 0.5 * update;
                theta = match config.copula_type {
                    CopulaType::Clayton => theta.clamp(0.01, 50.0),
                    CopulaType::Frank => theta.clamp(-50.0, 50.0),
                    CopulaType::Gumbel => theta.clamp(1.01, 50.0),
                    CopulaType::Gaussian => theta.clamp(-0.99, 0.99),
                    CopulaType::Independent => 0.0,
                };
            }

            if (loglik - prev_loglik).abs() < config.tol {
                converged = true;
                break;
            }
            prev_loglik = loglik;
        }

        let kendall_tau = kendall_tau_from_theta(theta, &config.copula_type);

        let eval_row = |i: usize| {
            let u = 1.0 - marginal_survival_t[i];
            (0..n_grid)
                .map(|j| {
                    let v = 1.0 - marginal_survival_c[j];
                    let c_cdf = copula_cdf(u, v, theta, &config.copula_type);
                    (1.0 - u - v + c_cdf).clamp(0.0, 1.0)
                })
                .collect()
        };
        let joint_survival: Vec<Vec<f64>> = if n_grid >= 64 {
            (0..n_grid).into_par_iter().map(eval_row).collect()
        } else {
            (0..n_grid).map(eval_row).collect()
        };

        let theta_se = 0.1;
        let n_params = 1;
        let aic = -2.0 * prev_loglik + 2.0 * n_params as f64;

        CopulaCensoringResult {
            theta,
            theta_se,
            kendall_tau,
            marginal_survival_t,
            marginal_survival_c,
            joint_survival,
            eval_times,
            log_likelihood: prev_loglik,
            aic,
            n_iter,
            converged,
        }
    }))
}

fn estimate_km_presorted(
    time: &[f64],
    event: &[i32],
    sorted_indices: &[usize],
    eval_times: &[f64],
) -> Vec<f64> {
    let n = sorted_indices.len();
    let mut survival = 1.0;
    let mut at_risk = n as f64;
    let mut pos = 0usize;
    let mut out = Vec::with_capacity(eval_times.len());

    for &t in eval_times {
        while pos < n {
            let idx = sorted_indices[pos];
            if time[idx] > t {
                break;
            }
            if event[idx] == 1 {
                survival *= 1.0 - 1.0 / at_risk;
            }
            at_risk -= 1.0;
            pos += 1;
        }
        out.push(survival);
    }

    out
}

fn estimate_km(time: &[f64], event: &[i32], eval_times: &[f64]) -> Vec<f64> {
    let n = time.len();
    let mut sorted_indices: Vec<usize> = (0..n).collect();
    sorted_indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));
    estimate_km_presorted(time, event, &sorted_indices, eval_times)
}
