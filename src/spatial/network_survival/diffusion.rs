#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct DiffusionSurvivalConfig {
    #[pyo3(get, set)]
    pub diffusion_rate: f64,
    #[pyo3(get, set)]
    pub recovery_rate: f64,
    #[pyo3(get, set)]
    pub susceptibility_covariate: bool,
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub tol: f64,
}

#[pymethods]
impl DiffusionSurvivalConfig {
    #[new]
    #[pyo3(signature = (diffusion_rate=0.1, recovery_rate=0.05, susceptibility_covariate=true, max_iter=100, tol=1e-6))]
    pub fn new(
        diffusion_rate: f64,
        recovery_rate: f64,
        susceptibility_covariate: bool,
        max_iter: usize,
        tol: f64,
    ) -> Self {
        DiffusionSurvivalConfig {
            diffusion_rate,
            recovery_rate,
            susceptibility_covariate,
            max_iter,
            tol,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct DiffusionSurvivalResult {
    #[pyo3(get)]
    pub diffusion_rate: f64,
    #[pyo3(get)]
    pub diffusion_rate_se: f64,
    #[pyo3(get)]
    pub recovery_rate: f64,
    #[pyo3(get)]
    pub recovery_rate_se: f64,
    #[pyo3(get)]
    pub susceptibility_coef: f64,
    #[pyo3(get)]
    pub susceptibility_se: f64,
    #[pyo3(get)]
    pub infection_probabilities: Vec<f64>,
    #[pyo3(get)]
    pub expected_infection_times: Vec<f64>,
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[pyo3(get)]
    pub r0: f64,
    #[pyo3(get)]
    pub converged: bool,
}

#[pyfunction]
#[pyo3(signature = (infection_time, infected, covariates, n_covariates, adjacency_matrix, n_nodes, config))]
pub fn diffusion_survival_model(
    infection_time: Vec<f64>,
    infected: Vec<i32>,
    covariates: Vec<f64>,
    n_covariates: usize,
    adjacency_matrix: Vec<f64>,
    n_nodes: usize,
    config: &DiffusionSurvivalConfig,
) -> PyResult<DiffusionSurvivalResult> {
    let n = infection_time.len();
    if infected.len() != n || n != n_nodes {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "infection_time and infected must have length n_nodes",
        ));
    }

    let config = config.clone();
    Ok(detach_if_python(move || {
        // Single fused pass over dense adjacency_matrix to precompute all graph invariants:
        // 1. prior_infected_neighbors[i]: sum of A[i,j] > 0 for infected[j] == 1 && time[j] < time[i]
        // 2. all_infected_neighbors[i]: sum of A[i,j] > 0 for infected[j] == 1
        // 3. degree_sum: sum_{i,j} A[i,j]
        let scan_row = |i: usize| -> (f64, f64, f64) {
            let row = &adjacency_matrix[i * n_nodes..(i + 1) * n_nodes];
            let t_i = infection_time[i];
            let (mut prior_inf, mut all_inf, mut deg) = (0.0, 0.0, 0.0);
            for j in 0..n_nodes {
                let w = row[j];
                deg += w;
                if w > 0.0 && infected[j] == 1 {
                    all_inf += w;
                    if infection_time[j] < t_i {
                        prior_inf += w;
                    }
                }
            }
            (prior_inf, all_inf, deg)
        };
        let per_node: Vec<(f64, f64, f64)> = if n_nodes >= 256 {
            (0..n_nodes).into_par_iter().map(scan_row).collect()
        } else {
            (0..n_nodes).map(scan_row).collect()
        };
        let mut prior_infected_neighbors = Vec::with_capacity(n_nodes);
        let mut all_infected_neighbors = Vec::with_capacity(n_nodes);
        let mut degree_sum = 0.0;
        for (p, a, d) in per_node {
            prior_infected_neighbors.push(p);
            all_infected_neighbors.push(a);
            degree_sum += d;
        }

        let use_suscept = config.susceptibility_covariate && n_covariates > 0;
        let x_first: Vec<f64> = if use_suscept {
            (0..n).map(|i| covariates[i * n_covariates]).collect()
        } else {
            Vec::new()
        };
        let max_time = infection_time.iter().cloned().fold(0.0_f64, f64::max);

        let mut beta = config.diffusion_rate;
        let gamma = config.recovery_rate;
        let mut susceptibility = 0.0;
        let mut converged = false;
        let mut log_lik = f64::NEG_INFINITY;

        for _iter in 0..config.max_iter {
            // Single fused pass over 0..n computes log_lik, beta grad/hess, and beta-independent
            // susceptibility sums using the current (beta, susceptibility).
            let eval_node = |i: usize| -> (f64, f64, f64, f64, f64, f64) {
                let t_i = infection_time[i];
                let n_inf = prior_infected_neighbors[i];
                let (x_i, suscept_mult) = if use_suscept {
                    let xi = x_first[i];
                    (xi, (susceptibility * xi).exp())
                } else {
                    (0.0, 1.0)
                };

                let ns = n_inf * suscept_mult;
                let h = beta * ns;
                let is_inf = infected[i] == 1;

                let ll_i = (if is_inf { h.max(1e-10).ln() } else { 0.0 }) - h * t_i.min(max_time);

                let mut gb_i = -ns * t_i;
                if is_inf && h > 1e-10 {
                    gb_i += ns / h;
                }
                let hb_i = -(ns * ns) * t_i;

                if use_suscept {
                    let sx = if is_inf { x_i } else { 0.0 };
                    let sg = ns * x_i * t_i;
                    let sh = sg * x_i;
                    (ll_i, gb_i, hb_i, sx, sg, sh)
                } else {
                    (ll_i, gb_i, hb_i, 0.0, 0.0, 0.0)
                }
            };

            let (new_log_lik, grad_beta, hess_beta, sum_x_inf, sum_s_grad, sum_s_hess) =
                if n >= 20_000 {
                    (0..n).into_par_iter().map(eval_node).reduce(
                        || (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                        |a, b| {
                            (
                                a.0 + b.0,
                                a.1 + b.1,
                                a.2 + b.2,
                                a.3 + b.3,
                                a.4 + b.4,
                                a.5 + b.5,
                            )
                        },
                    )
                } else {
                    let mut acc = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                    for i in 0..n {
                        let v = eval_node(i);
                        acc.0 += v.0;
                        acc.1 += v.1;
                        acc.2 += v.2;
                        acc.3 += v.3;
                        acc.4 += v.4;
                        acc.5 += v.5;
                    }
                    acc
                };

            if hess_beta.abs() > 1e-10 {
                let update = grad_beta / (-hess_beta).max(1e-10);
                beta += 0.1 * update;
                beta = beta.clamp(0.001, 10.0);
            }

            if use_suscept {
                let grad_s = sum_x_inf - beta * sum_s_grad;
                let hess_s = -beta * sum_s_hess;
                if hess_s.abs() > 1e-10 {
                    let update = grad_s / (-hess_s).max(1e-10);
                    susceptibility += 0.1 * update;
                    susceptibility = susceptibility.clamp(-5.0, 5.0);
                }
            }

            if (new_log_lik - log_lik).abs() < config.tol {
                converged = true;
                log_lik = new_log_lik;
                break;
            }
            log_lik = new_log_lik;
        }

        let avg_degree = degree_sum / n_nodes as f64;
        let r0 = beta * avg_degree / gamma.max(0.01);

        let mut infection_probabilities = Vec::with_capacity(n_nodes);
        let mut expected_infection_times = Vec::with_capacity(n_nodes);
        for &neighbors_infected in &all_infected_neighbors {
            infection_probabilities
                .push((1.0 - (-beta * neighbors_infected).exp()).clamp(0.0, 1.0));
            expected_infection_times.push(if neighbors_infected > 0.0 {
                1.0 / (beta * neighbors_infected)
            } else {
                f64::INFINITY
            });
        }

        let beta_se = 0.1 * beta;
        let gamma_se = 0.1 * gamma;
        let susceptibility_se = 0.1;

        DiffusionSurvivalResult {
            diffusion_rate: beta,
            diffusion_rate_se: beta_se,
            recovery_rate: gamma,
            recovery_rate_se: gamma_se,
            susceptibility_coef: susceptibility,
            susceptibility_se,
            infection_probabilities,
            expected_infection_times,
            log_likelihood: log_lik,
            r0,
            converged,
        }
    }))
}
