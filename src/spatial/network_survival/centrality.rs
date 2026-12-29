#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]

pub enum CentralityType {
    Degree,
    Betweenness,
    Closeness,
    Eigenvector,
    PageRank,
}

#[cfg(feature = "python")]
#[pymethods]
impl CentralityType {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "degree" => Ok(CentralityType::Degree),
            "betweenness" => Ok(CentralityType::Betweenness),
            "closeness" => Ok(CentralityType::Closeness),
            "eigenvector" | "eigen" => Ok(CentralityType::Eigenvector),
            "pagerank" | "page_rank" => Ok(CentralityType::PageRank),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown centrality type",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct NetworkSurvivalConfig {
    #[pyo3(get, set)]
    pub include_peer_effects: bool,
    #[pyo3(get, set)]
    pub include_centrality: bool,
    #[pyo3(get, set)]
    pub centrality_type: CentralityType,
    #[pyo3(get, set)]
    pub peer_lag: usize,
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub tol: f64,
}

#[pymethods]
impl NetworkSurvivalConfig {
    #[new]
    #[pyo3(signature = (include_peer_effects=true, include_centrality=true, centrality_type=CentralityType::Degree, peer_lag=1, max_iter=100, tol=1e-6))]
    pub fn new(
        include_peer_effects: bool,
        include_centrality: bool,
        centrality_type: CentralityType,
        peer_lag: usize,
        max_iter: usize,
        tol: f64,
    ) -> Self {
        NetworkSurvivalConfig {
            include_peer_effects,
            include_centrality,
            centrality_type,
            peer_lag,
            max_iter,
            tol,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct NetworkSurvivalResult {
    #[pyo3(get)]
    pub coefficients: Vec<f64>,
    #[pyo3(get)]
    pub std_errors: Vec<f64>,
    #[pyo3(get)]
    pub hazard_ratios: Vec<f64>,
    #[pyo3(get)]
    pub hr_ci_lower: Vec<f64>,
    #[pyo3(get)]
    pub hr_ci_upper: Vec<f64>,
    #[pyo3(get)]
    pub peer_effect: f64,
    #[pyo3(get)]
    pub peer_effect_se: f64,
    #[pyo3(get)]
    pub centrality_effect: f64,
    #[pyo3(get)]
    pub centrality_effect_se: f64,
    #[pyo3(get)]
    pub centrality_values: Vec<f64>,
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[pyo3(get)]
    pub aic: f64,
    #[pyo3(get)]
    pub bic: f64,
    #[pyo3(get)]
    pub n_nodes: usize,
    #[pyo3(get)]
    pub n_edges: usize,
    #[pyo3(get)]
    pub converged: bool,
}

#[pyfunction]
#[pyo3(signature = (time, event, covariates, n_covariates, adjacency_matrix, n_nodes, config))]
pub fn network_survival_model(
    time: Vec<f64>,
    event: Vec<i32>,
    covariates: Vec<f64>,
    n_covariates: usize,
    adjacency_matrix: Vec<f64>,
    n_nodes: usize,
    config: &NetworkSurvivalConfig,
) -> PyResult<NetworkSurvivalResult> {
    let n = time.len();
    if event.len() != n || n != n_nodes {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time, event must have length n_nodes",
        ));
    }
    if adjacency_matrix.len() != n_nodes * n_nodes {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "adjacency_matrix must have length n_nodes * n_nodes",
        ));
    }

    let config = config.clone();
    Ok(detach_if_python(move || {
        let centrality = compute_centrality(&adjacency_matrix, n_nodes, &config.centrality_type);

        let n_edges: usize = if n_nodes > PARALLEL_THRESHOLD_MEDIUM {
            (0..n_nodes)
                .into_par_iter()
                .map(|i| {
                    let row = &adjacency_matrix[i * n_nodes..(i + 1) * n_nodes];
                    ((i + 1)..n_nodes).filter(|&j| row[j] > 0.0).count()
                })
                .sum()
        } else {
            (0..n_nodes)
                .map(|i| {
                    let row = &adjacency_matrix[i * n_nodes..(i + 1) * n_nodes];
                    ((i + 1)..n_nodes).filter(|&j| row[j] > 0.0).count()
                })
                .sum()
        };

        let n_extra = (if config.include_peer_effects { 1 } else { 0 })
            + (if config.include_centrality { 1 } else { 0 });
        let total_vars = n_covariates + n_extra;

        let peer_hazard: Vec<f64> = if config.include_peer_effects {
            compute_peer_hazard(&time, &event, &adjacency_matrix, n_nodes)
        } else {
            vec![0.0; n_nodes]
        };

        // Hoist descending time sort and pre-assemble contiguous time-sorted design matrix
        // so every Newton iteration is a single sequential pass.
        let indices = descending_time_indices(&time);
        let mut event_sorted = Vec::with_capacity(n);
        let mut design_sorted = Vec::with_capacity(n * total_vars);
        for &orig in &indices {
            event_sorted.push(event[orig]);
            design_sorted
                .extend_from_slice(&covariates[orig * n_covariates..(orig + 1) * n_covariates]);
            if config.include_peer_effects {
                design_sorted.push(peer_hazard[orig]);
            }
            if config.include_centrality {
                design_sorted.push(centrality[orig]);
            }
        }

        let mut beta = vec![0.0; total_vars];
        let mut converged = false;
        let mut log_lik = f64::NEG_INFINITY;

        let mut gradient = vec![0.0; total_vars];
        let mut hessian_diag = vec![0.0; total_vars];
        let mut weighted_x = vec![0.0; total_vars];
        let mut weighted_x_sq = vec![0.0; total_vars];

        for _iter in 0..config.max_iter {
            gradient.fill(0.0);
            hessian_diag.fill(0.0);
            weighted_x.fill(0.0);
            weighted_x_sq.fill(0.0);
            let mut risk_sum = 0.0;
            let mut new_log_lik = 0.0;

            for pos in 0..n {
                let row = &design_sorted[pos * total_vars..(pos + 1) * total_vars];
                let mut e = 0.0;
                for j in 0..total_vars {
                    e += row[j] * beta[j];
                }
                let eta_i = e.clamp(-500.0, 500.0);
                let w = eta_i.exp();

                risk_sum += w;
                for j in 0..total_vars {
                    let xij = row[j];
                    let wx = w * xij;
                    weighted_x[j] += wx;
                    weighted_x_sq[j] += wx * xij;
                }

                if event_sorted[pos] == 1 && risk_sum > 0.0 {
                    new_log_lik += eta_i - risk_sum.ln();
                    let inv_risk = 1.0 / risk_sum;
                    for j in 0..total_vars {
                        let x_bar = weighted_x[j] * inv_risk;
                        let x_sq_bar = weighted_x_sq[j] * inv_risk;
                        gradient[j] += row[j] - x_bar;
                        hessian_diag[j] += x_sq_bar - x_bar * x_bar;
                    }
                }
            }

            let mut max_change = 0.0_f64;
            for j in 0..total_vars {
                if hessian_diag[j].abs() > 1e-10 {
                    let update = gradient[j] / hessian_diag[j];
                    beta[j] += update;
                    max_change = max_change.max(update.abs());
                }
            }

            if (new_log_lik - log_lik).abs() < config.tol && max_change < config.tol {
                converged = true;
                log_lik = new_log_lik;
                break;
            }
            log_lik = new_log_lik;
        }

        let se = compute_se_sorted(
            &event_sorted,
            &design_sorted,
            &beta,
            n,
            total_vars,
            &mut weighted_x,
            &mut weighted_x_sq,
        );

        let hazard_ratios: Vec<f64> = beta[..n_covariates].iter().map(|&b| b.exp()).collect();
        let (hr_ci_lower, hr_ci_upper) =
            exp_ci_bounds_95(&beta[..n_covariates], &se[..n_covariates]);

        let mut idx = n_covariates;
        let (peer_effect, peer_effect_se) = if config.include_peer_effects {
            let pe = beta[idx];
            let pe_se = se[idx];
            idx += 1;
            (pe, pe_se)
        } else {
            (0.0, 0.0)
        };

        let (centrality_effect, centrality_effect_se) = if config.include_centrality {
            (beta[idx], se[idx])
        } else {
            (0.0, 0.0)
        };

        let n_params = total_vars as f64;
        let aic = -2.0 * log_lik + 2.0 * n_params;
        let bic = -2.0 * log_lik + n_params * (n as f64).ln();

        NetworkSurvivalResult {
            coefficients: beta[..n_covariates].to_vec(),
            std_errors: se[..n_covariates].to_vec(),
            hazard_ratios,
            hr_ci_lower,
            hr_ci_upper,
            peer_effect,
            peer_effect_se,
            centrality_effect,
            centrality_effect_se,
            centrality_values: centrality,
            log_likelihood: log_lik,
            aic,
            bic,
            n_nodes,
            n_edges,
            converged,
        }
    }))
}

struct CsrUnweighted {
    offsets: Vec<usize>,
    neighbors: Vec<usize>,
}

impl CsrUnweighted {
    fn from_positive_dense(adjacency: &[f64], n: usize) -> Self {
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        if n >= 256 {
            let row_counts: Vec<usize> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let row = &adjacency[i * n..(i + 1) * n];
                    row.iter().filter(|&&w| w > 0.0).count()
                })
                .collect();
            let mut total = 0;
            for c in row_counts {
                total += c;
                offsets.push(total);
            }
            let mut neighbors = vec![0usize; total];
            let slices: Vec<Vec<usize>> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let row = &adjacency[i * n..(i + 1) * n];
                    let cap = offsets[i + 1] - offsets[i];
                    let mut nbrs = Vec::with_capacity(cap);
                    for (j, &w) in row.iter().enumerate() {
                        if w > 0.0 {
                            nbrs.push(j);
                        }
                    }
                    nbrs
                })
                .collect();
            for (i, nbrs) in slices.into_iter().enumerate() {
                neighbors[offsets[i]..offsets[i + 1]].copy_from_slice(&nbrs);
            }
            Self { offsets, neighbors }
        } else {
            let mut neighbors = Vec::new();
            for i in 0..n {
                let row = &adjacency[i * n..(i + 1) * n];
                for (j, &w) in row.iter().enumerate() {
                    if w > 0.0 {
                        neighbors.push(j);
                    }
                }
                offsets.push(neighbors.len());
            }
            Self { offsets, neighbors }
        }
    }

    #[inline]
    fn row(&self, v: usize) -> &[usize] {
        &self.neighbors[self.offsets[v]..self.offsets[v + 1]]
    }
}

struct CsrWeighted {
    offsets: Vec<usize>,
    cols: Vec<usize>,
    vals: Vec<f64>,
}

impl CsrWeighted {
    fn from_nonzero_dense(adjacency: &[f64], n: usize) -> Self {
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..n {
            let row = &adjacency[i * n..(i + 1) * n];
            for (j, &w) in row.iter().enumerate() {
                if w != 0.0 {
                    cols.push(j);
                    vals.push(w);
                }
            }
            offsets.push(cols.len());
        }
        Self {
            offsets,
            cols,
            vals,
        }
    }
}

fn compute_centrality(adjacency: &[f64], n: usize, centrality_type: &CentralityType) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    match centrality_type {
        CentralityType::Degree => {
            if n >= 256 {
                (0..n)
                    .into_par_iter()
                    .map(|i| adjacency[i * n..(i + 1) * n].iter().sum::<f64>())
                    .collect()
            } else {
                (0..n)
                    .map(|i| adjacency[i * n..(i + 1) * n].iter().sum::<f64>())
                    .collect()
            }
        }
        CentralityType::Closeness => compute_closeness_centrality(adjacency, n),
        CentralityType::Betweenness => compute_betweenness_centrality(adjacency, n),
        CentralityType::Eigenvector => compute_eigenvector_centrality(adjacency, n),
        CentralityType::PageRank => compute_pagerank(adjacency, n, 0.85),
    }
}

fn compute_closeness_centrality(adjacency: &[f64], n: usize) -> Vec<f64> {
    let csr = CsrUnweighted::from_positive_dense(adjacency, n);

    let run_source = |s: usize, dist: &mut [u32], queue: &mut Vec<usize>| -> f64 {
        queue.clear();
        dist[s] = 0;
        queue.push(s);
        let mut head = 0usize;
        let mut sum_dist = 0u64;

        while head < queue.len() {
            let v = queue[head];
            head += 1;
            let next_d = dist[v] + 1;
            for &w in csr.row(v) {
                if dist[w] == u32::MAX {
                    dist[w] = next_d;
                    sum_dist += next_d as u64;
                    queue.push(w);
                }
            }
        }

        let reachable = queue.len() - 1;
        for &v in queue.iter() {
            dist[v] = u32::MAX;
        }
        if sum_dist > 0 {
            reachable as f64 / sum_dist as f64
        } else {
            0.0
        }
    };

    if n >= 128 {
        (0..n)
            .into_par_iter()
            .map_init(
                || (vec![u32::MAX; n], Vec::with_capacity(n)),
                |(dist, queue), s| run_source(s, dist, queue),
            )
            .collect()
    } else {
        let mut dist = vec![u32::MAX; n];
        let mut queue = Vec::with_capacity(n);
        (0..n)
            .map(|s| run_source(s, &mut dist, &mut queue))
            .collect()
    }
}

fn compute_betweenness_centrality(adjacency: &[f64], n: usize) -> Vec<f64> {
    let csr = CsrUnweighted::from_positive_dense(adjacency, n);

    struct BrandesScratch {
        dist: Vec<u32>,
        paths: Vec<f64>,
        dependency: Vec<f64>,
        queue: Vec<usize>,
        predecessors: Vec<Vec<usize>>,
        acc: Vec<f64>,
    }

    impl BrandesScratch {
        fn new(n: usize) -> Self {
            Self {
                dist: vec![u32::MAX; n],
                paths: vec![0.0; n],
                dependency: vec![0.0; n],
                queue: Vec::with_capacity(n),
                predecessors: vec![Vec::new(); n],
                acc: vec![0.0; n],
            }
        }

        fn process_source(&mut self, csr: &CsrUnweighted, s: usize) {
            self.queue.clear();
            self.dist[s] = 0;
            self.paths[s] = 1.0;
            self.queue.push(s);

            let mut head = 0usize;
            while head < self.queue.len() {
                let v = self.queue[head];
                head += 1;
                let next_d = self.dist[v] + 1;
                let paths_v = self.paths[v];
                for &w in csr.row(v) {
                    if self.dist[w] == u32::MAX {
                        self.dist[w] = next_d;
                        self.queue.push(w);
                    }
                    if self.dist[w] == next_d {
                        self.paths[w] += paths_v;
                        self.predecessors[w].push(v);
                    }
                }
            }

            // Reverse BFS order is already sorted by non-increasing distance.
            for &w in self.queue.iter().rev() {
                let coeff = (1.0 + self.dependency[w]) / self.paths[w].max(1.0);
                for &v in &self.predecessors[w] {
                    self.dependency[v] += self.paths[v] * coeff;
                }
                if w != s {
                    self.acc[w] += self.dependency[w];
                }
            }

            for &v in &self.queue {
                self.dist[v] = u32::MAX;
                self.paths[v] = 0.0;
                self.dependency[v] = 0.0;
                self.predecessors[v].clear();
            }
        }
    }

    let mut betweenness = if n >= 128 {
        (0..n)
            .into_par_iter()
            .fold(
                || BrandesScratch::new(n),
                |mut scratch, s| {
                    scratch.process_source(&csr, s);
                    scratch
                },
            )
            .map(|scratch| scratch.acc)
            .reduce(
                || vec![0.0; n],
                |mut a, b| {
                    for idx in 0..n {
                        a[idx] += b[idx];
                    }
                    a
                },
            )
    } else {
        let mut scratch = BrandesScratch::new(n);
        for s in 0..n {
            scratch.process_source(&csr, s);
        }
        scratch.acc
    };

    for b in betweenness.iter_mut() {
        *b /= 2.0;
    }

    betweenness
}

fn compute_eigenvector_centrality(adjacency: &[f64], n: usize) -> Vec<f64> {
    let csr = CsrWeighted::from_nonzero_dense(adjacency, n);
    let mut centrality = vec![1.0 / n as f64; n];
    let mut new_centrality = vec![0.0; n];
    let max_iter = 100;
    let tol = 1e-6;

    for _ in 0..max_iter {
        let spmv_row = |(i, out): (usize, &mut f64)| {
            let mut acc = 0.0;
            for k in csr.offsets[i]..csr.offsets[i + 1] {
                acc += csr.vals[k] * centrality[csr.cols[k]];
            }
            *out = acc;
        };
        if csr.vals.len() >= 100_000 {
            new_centrality.par_iter_mut().enumerate().for_each(spmv_row);
        } else {
            new_centrality.iter_mut().enumerate().for_each(spmv_row);
        }

        let norm_sq: f64 = new_centrality.iter().map(|&x| x * x).sum();
        let norm = norm_sq.sqrt();
        if norm > 0.0 {
            for c in new_centrality.iter_mut() {
                *c /= norm;
            }
        }

        let max_diff: f64 = centrality
            .iter()
            .zip(new_centrality.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0, f64::max);

        std::mem::swap(&mut centrality, &mut new_centrality);

        if max_diff < tol {
            break;
        }
    }

    centrality
}

fn compute_pagerank(adjacency: &[f64], n: usize, damping: f64) -> Vec<f64> {
    let mut out_degree = vec![0.0; n];
    let mut in_counts = vec![0usize; n];
    for j in 0..n {
        let row = &adjacency[j * n..(j + 1) * n];
        let mut sum = 0.0;
        for (i, &w) in row.iter().enumerate() {
            sum += w;
            if w > 0.0 {
                in_counts[i] += 1;
            }
        }
        out_degree[j] = sum.max(1.0);
    }

    // CSC of positive incoming edges: in_sources[in_offsets[i]..in_offsets[i+1]] = { j : A[j,i] > 0 }.
    let mut in_offsets = Vec::with_capacity(n + 1);
    in_offsets.push(0);
    let mut total_in = 0usize;
    for &c in &in_counts {
        total_in += c;
        in_offsets.push(total_in);
    }
    let mut in_sources = vec![0usize; total_in];
    let mut cursor = in_offsets[..n].to_vec();
    for j in 0..n {
        let row = &adjacency[j * n..(j + 1) * n];
        for (i, &w) in row.iter().enumerate() {
            if w > 0.0 {
                in_sources[cursor[i]] = j;
                cursor[i] += 1;
            }
        }
    }

    let mut pagerank = vec![1.0 / n as f64; n];
    let mut new_pagerank = vec![0.0; n];
    let mut scaled_pr = vec![0.0; n];
    let base = (1.0 - damping) / n as f64;
    let max_iter = 100;
    let tol = 1e-6;

    for _ in 0..max_iter {
        for j in 0..n {
            scaled_pr[j] = damping * pagerank[j] / out_degree[j];
        }

        if in_sources.len() >= 100_000 {
            new_pagerank
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, out)| {
                    let mut val = base;
                    for &j in &in_sources[in_offsets[i]..in_offsets[i + 1]] {
                        val += scaled_pr[j];
                    }
                    *out = val;
                });
        } else {
            for i in 0..n {
                let mut val = base;
                for &j in &in_sources[in_offsets[i]..in_offsets[i + 1]] {
                    val += scaled_pr[j];
                }
                new_pagerank[i] = val;
            }
        }

        let max_diff: f64 = pagerank
            .iter()
            .zip(new_pagerank.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0, f64::max);

        std::mem::swap(&mut pagerank, &mut new_pagerank);

        if max_diff < tol {
            break;
        }
    }

    pagerank
}

fn compute_peer_hazard(time: &[f64], event: &[i32], adjacency: &[f64], n: usize) -> Vec<f64> {
    let eval_row = |i: usize| {
        let row = &adjacency[i * n..(i + 1) * n];
        let t_i = time[i];
        let mut n_neighbors = 0.0;
        let mut neighbor_events = 0.0;
        for j in 0..n {
            let w = row[j];
            if w > 0.0 {
                n_neighbors += w;
                if event[j] == 1 && time[j] <= t_i {
                    neighbor_events += w;
                }
            }
        }
        if n_neighbors > 0.0 {
            neighbor_events / n_neighbors
        } else {
            0.0
        }
    };

    if n > PARALLEL_THRESHOLD_MEDIUM {
        (0..n).into_par_iter().map(eval_row).collect()
    } else {
        (0..n).map(eval_row).collect()
    }
}

fn compute_se_sorted(
    event_sorted: &[i32],
    design_sorted: &[f64],
    beta: &[f64],
    n: usize,
    total_vars: usize,
    weighted_x: &mut [f64],
    weighted_x_sq: &mut [f64],
) -> Vec<f64> {
    let mut info_diag = vec![0.0; total_vars];
    weighted_x.fill(0.0);
    weighted_x_sq.fill(0.0);
    let mut risk_sum = 0.0;

    for pos in 0..n {
        let row = &design_sorted[pos * total_vars..(pos + 1) * total_vars];
        let mut e = 0.0;
        for j in 0..total_vars {
            e += row[j] * beta[j];
        }
        let w = e.clamp(-500.0, 500.0).exp();
        risk_sum += w;
        for j in 0..total_vars {
            let xij = row[j];
            let wx = w * xij;
            weighted_x[j] += wx;
            weighted_x_sq[j] += wx * xij;
        }

        if event_sorted[pos] == 1 && risk_sum > 0.0 {
            let inv_risk = 1.0 / risk_sum;
            for j in 0..total_vars {
                let x_bar = weighted_x[j] * inv_risk;
                let x_sq_bar = weighted_x_sq[j] * inv_risk;
                info_diag[j] += x_sq_bar - x_bar * x_bar;
            }
        }
    }

    info_diag
        .iter()
        .map(|&info| {
            if info > 1e-10 {
                (1.0 / info).sqrt()
            } else {
                0.0
            }
        })
        .collect()
}
