#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct NetworkHeterogeneityResult {
    #[pyo3(get)]
    pub community_hazard_ratios: Vec<f64>,
    #[pyo3(get)]
    pub within_community_correlation: f64,
    #[pyo3(get)]
    pub between_community_effect: f64,
    #[pyo3(get)]
    pub modularity: f64,
    #[pyo3(get)]
    pub community_assignments: Vec<usize>,
    #[pyo3(get)]
    pub log_likelihood: f64,
}

#[pyfunction]
#[pyo3(signature = (time, event, adjacency_matrix, n_nodes, n_communities=None))]
pub fn network_heterogeneity_survival(
    time: Vec<f64>,
    event: Vec<i32>,
    adjacency_matrix: Vec<f64>,
    n_nodes: usize,
    n_communities: Option<usize>,
) -> PyResult<NetworkHeterogeneityResult> {
    let n = time.len();
    if event.len() != n || n != n_nodes {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time, event must have length n_nodes",
        ));
    }

    let k = n_communities.unwrap_or(3);
    if k == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "n_communities must be positive",
        ));
    }

    Ok(detach_if_python(move || {
        let csr = CsrWeighted::from_nonzero_dense(&adjacency_matrix, n_nodes);
        let (communities, modularity) = detect_communities_csr(&csr, n_nodes, k);

        // Single O(n) pass for community hazard ratios.
        let mut comm_events = vec![0.0; k];
        let mut comm_time = vec![0.0; k];
        let mut comm_members = vec![0usize; k];
        let mut total_events = 0.0;
        let mut total_time_all = 0.0;
        for i in 0..n {
            let c = communities[i];
            let ev = event[i] as f64;
            let ti = time[i];
            comm_members[c] += 1;
            comm_events[c] += ev;
            comm_time[c] += ti;
            total_events += ev;
            total_time_all += ti;
        }

        let overall_rate = total_events / total_time_all;
        let mut community_hazard_ratios = Vec::with_capacity(k);
        for c in 0..k {
            let mut rate = if comm_members[c] == 0 {
                1.0
            } else if comm_time[c] > 0.0 {
                comm_events[c] / comm_time[c]
            } else {
                0.0
            };
            if overall_rate > 0.0 {
                rate /= overall_rate;
            }
            community_hazard_ratios.push(rate);
        }

        let within_correlation =
            compute_within_community_correlation_csr(&time, &event, &communities, &csr, n_nodes);
        let between_effect =
            compute_between_community_effect_csr(&time, &event, &communities, &csr, n_nodes);
        let log_lik =
            compute_community_loglik(&time, &event, &communities, &community_hazard_ratios);

        NetworkHeterogeneityResult {
            community_hazard_ratios,
            within_community_correlation: within_correlation,
            between_community_effect: between_effect,
            modularity,
            community_assignments: communities,
            log_likelihood: log_lik,
        }
    }))
}

fn detect_communities_csr(csr: &CsrWeighted, n: usize, k: usize) -> (Vec<usize>, f64) {
    let mut communities = vec![0; n];
    for (i, community) in communities.iter_mut().enumerate().take(n) {
        *community = i % k;
    }

    let mut degree = vec![0.0; n];
    let mut degree_sum = 0.0;
    for (i, deg_slot) in degree.iter_mut().enumerate().take(n) {
        let d: f64 = csr.vals[csr.offsets[i]..csr.offsets[i + 1]].iter().sum();
        *deg_slot = d;
        degree_sum += d;
    }
    let total_edges = degree_sum / 2.0;
    let two_m = 2.0 * total_edges;

    let mut sum_tot = vec![0.0; k];
    let mut sum_in_by_c = vec![0.0; k];

    if total_edges >= 1e-10 {
        for _ in 0..50 {
            // Refresh community degree sums cleanly once per outer pass to avoid drift.
            sum_tot.fill(0.0);
            for i in 0..n {
                sum_tot[communities[i]] += degree[i];
            }

            let mut changed = false;
            for i in 0..n {
                let current_community = communities[i];
                let k_i = degree[i];

                sum_in_by_c.fill(0.0);
                let start = csr.offsets[i];
                let end = csr.offsets[i + 1];
                for edge_idx in start..end {
                    let j = csr.cols[edge_idx];
                    sum_in_by_c[communities[j]] += csr.vals[edge_idx];
                }

                let mut best_community = current_community;
                let mut best_delta = 0.0;

                for c in 0..k {
                    if c == current_community {
                        continue;
                    }
                    let delta = (sum_in_by_c[c] - k_i * sum_tot[c] / two_m) / two_m;
                    if delta > best_delta {
                        best_delta = delta;
                        best_community = c;
                    }
                }

                if best_community != current_community {
                    sum_tot[current_community] -= k_i;
                    sum_tot[best_community] += k_i;
                    communities[i] = best_community;
                    changed = true;
                }
            }

            if !changed {
                break;
            }
        }
    }

    let modularity = compute_modularity_csr(csr, &degree, &communities, n, total_edges, k);
    (communities, modularity)
}

fn compute_modularity_csr(
    csr: &CsrWeighted,
    degree: &[f64],
    communities: &[usize],
    n: usize,
    total_edges: f64,
    k: usize,
) -> f64 {
    if total_edges < 1e-10 {
        return 0.0;
    }

    let two_m = 2.0 * total_edges;
    let mut sum_tot = vec![0.0; k];
    let mut within_edge_weight = 0.0;

    for i in 0..n {
        let ci = communities[i];
        sum_tot[ci] += degree[i];
        let start = csr.offsets[i];
        let end = csr.offsets[i + 1];
        for edge_idx in start..end {
            if communities[csr.cols[edge_idx]] == ci {
                within_edge_weight += csr.vals[edge_idx];
            }
        }
    }

    let expected_within: f64 = sum_tot.iter().map(|&s| s * s).sum::<f64>() / two_m;
    (within_edge_weight - expected_within) / two_m
}

fn compute_within_community_correlation_csr(
    time: &[f64],
    event: &[i32],
    communities: &[usize],
    csr: &CsrWeighted,
    n: usize,
) -> f64 {
    let eval_node = |i: usize| -> (f64, f64) {
        let mut local_pairs = 0.0;
        let mut local_concordant = 0.0;
        let ci = communities[i];
        let ti = time[i];
        let ei = event[i];
        let start = csr.offsets[i];
        let end = csr.offsets[i + 1];
        for edge_idx in start..end {
            let j = csr.cols[edge_idx];
            if j > i && csr.vals[edge_idx] > 0.0 && communities[j] == ci {
                local_pairs += 1.0;
                if (ti < time[j] && ei == 1) || (time[j] < ti && event[j] == 1) {
                    local_concordant += 1.0;
                }
            }
        }
        (local_pairs, local_concordant)
    };

    let (within_pairs, within_concordant) = if n > PARALLEL_THRESHOLD_MEDIUM {
        (0..n)
            .into_par_iter()
            .map(eval_node)
            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
    } else {
        let mut pairs = 0.0;
        let mut concordant = 0.0;
        for i in 0..n {
            let (p, c) = eval_node(i);
            pairs += p;
            concordant += c;
        }
        (pairs, concordant)
    };

    if within_pairs > 0.0 {
        within_concordant / within_pairs
    } else {
        0.0
    }
}

fn compute_between_community_effect_csr(
    time: &[f64],
    event: &[i32],
    communities: &[usize],
    csr: &CsrWeighted,
    n: usize,
) -> f64 {
    let eval_node = |i: usize| -> (f64, f64) {
        let ci = communities[i];
        let ti = time[i];
        let mut n_between_neighbors_events = 0.0;
        let mut n_between_neighbors = 0.0;

        let start = csr.offsets[i];
        let end = csr.offsets[i + 1];
        for edge_idx in start..end {
            if csr.vals[edge_idx] > 0.0 {
                let j = csr.cols[edge_idx];
                if communities[j] != ci {
                    n_between_neighbors += 1.0;
                    if event[j] == 1 && time[j] <= ti {
                        n_between_neighbors_events += 1.0;
                    }
                }
            }
        }

        if n_between_neighbors > 0.0 {
            (n_between_neighbors_events / n_between_neighbors, 1.0)
        } else {
            (0.0, 0.0)
        }
    };

    let (between_effect, n_between) = if n > PARALLEL_THRESHOLD_MEDIUM {
        (0..n)
            .into_par_iter()
            .map(eval_node)
            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
    } else {
        let mut effect = 0.0;
        let mut count = 0.0;
        for i in 0..n {
            let (e, c) = eval_node(i);
            effect += e;
            count += c;
        }
        (effect, count)
    };

    if n_between > 0.0 {
        between_effect / n_between
    } else {
        0.0
    }
}

fn compute_community_loglik(
    time: &[f64],
    event: &[i32],
    communities: &[usize],
    community_rates: &[f64],
) -> f64 {
    let n = time.len();
    if n > PARALLEL_THRESHOLD_MEDIUM {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let c = communities[i];
                let lambda = community_rates[c].max(1e-10);
                let event_term = if event[i] == 1 { lambda.ln() } else { 0.0 };
                event_term - lambda * time[i]
            })
            .sum()
    } else {
        let mut log_lik = 0.0;
        for i in 0..n {
            let c = communities[i];
            let lambda = community_rates[c].max(1e-10);
            if event[i] == 1 {
                log_lik += lambda.ln();
            }
            log_lik -= lambda * time[i];
        }
        log_lik
    }
}
