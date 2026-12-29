#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ConcordanceComparisonResult {
    #[pyo3(get)]
    pub c_index_1: f64,
    #[pyo3(get)]
    pub c_index_2: f64,
    #[pyo3(get)]
    pub difference: f64,
    #[pyo3(get)]
    pub variance_diff: f64,
    #[pyo3(get)]
    pub std_error_diff: f64,
    #[pyo3(get)]
    pub z_statistic: f64,
    #[pyo3(get)]
    pub p_value: f64,
    #[pyo3(get)]
    pub ci_lower: f64,
    #[pyo3(get)]
    pub ci_upper: f64,
}

#[cfg(feature = "python")]
#[pymethods]
impl ConcordanceComparisonResult {
    #[new]
    fn new(
        c_index_1: f64,
        c_index_2: f64,
        difference: f64,
        variance_diff: f64,
        std_error_diff: f64,
        z_statistic: f64,
        p_value: f64,
        ci_lower: f64,
        ci_upper: f64,
    ) -> Self {
        Self {
            c_index_1,
            c_index_2,
            difference,
            variance_diff,
            std_error_diff,
            z_statistic,
            p_value,
            ci_lower,
            ci_upper,
        }
    }
}

/// O(n log n) Fenwick-tree computation of concordant sum, total comparable pairs, and
/// per-subject influence vector `influence[i] = sum_j contrib(i,j) - sum_k contrib(k,i)`
/// for a single risk score vector.
fn uno_comparison_single_score(
    subjects_asc: &[(f64, usize)],
    event_weights: &[f64],
    risk_score: &[f64],
) -> (f64, f64, Vec<f64>) {
    let n = subjects_asc.len();
    let (n_ranks, risk_ranks) = uno_dense_risk_ranks(risk_score);

    let mut subjects_packed: Vec<(f64, usize, usize)> = Vec::with_capacity(n);
    let mut events_packed: Vec<(f64, usize, usize, f64)> = Vec::new();
    for &(t, idx) in subjects_asc {
        let r = risk_ranks[idx];
        subjects_packed.push((t, r, idx));
        let w = event_weights[idx];
        if w > 0.0 {
            events_packed.push((t, r, idx, w));
        }
    }

    // Pass 1 (descending time): for each event i, count later subjects j with lower/tied/higher risk.
    let mut later_counts = FenwickTree::new(n_ranks);
    let mut at_rank = vec![0.0; n_ranks];
    let mut subj_rev = n;
    let mut concordant = 0.0;
    let mut total_pairs = 0.0;
    let mut influence = vec![0.0; n];

    for &(ev_t, ev_r, ev_idx, weight) in events_packed.iter().rev() {
        while subj_rev > 0 && after_event_time(subjects_packed[subj_rev - 1].0, ev_t) {
            subj_rev -= 1;
            let sr = subjects_packed[subj_rev].1;
            later_counts.update(sr, 1.0);
            at_rank[sr] += 1.0;
        }
        let (lower, tied, higher) = uno_rank_counts_fast(&later_counts, &at_rank, ev_r);
        let contrib_sum = weight * (lower + 0.5 * tied);
        concordant += contrib_sum;
        total_pairs += weight * (lower + tied + higher);
        influence[ev_idx] += contrib_sum;
    }

    // Pass 2 (ascending time): for each subject j, subtract weights of earlier events i
    // where risk[i] > risk[j] (weight) or risk[i] == risk[j] (0.5 * weight).
    let mut earlier_weights = FenwickTree::new(n_ranks);
    at_rank.fill(0.0);
    let mut ev_cursor = 0usize;
    let n_ev = events_packed.len();
    for &(s_t, s_r, s_idx) in &subjects_packed {
        while ev_cursor < n_ev && after_event_time(s_t, events_packed[ev_cursor].0) {
            let (_, er, _, ew) = events_packed[ev_cursor];
            earlier_weights.update(er, ew);
            at_rank[er] += ew;
            ev_cursor += 1;
        }
        let (_lower, tied, higher) = uno_rank_counts_fast(&earlier_weights, &at_rank, s_r);
        influence[s_idx] -= higher + 0.5 * tied;
    }

    (concordant, total_pairs, influence)
}

pub(crate) fn compare_uno_c_indices_core(
    time: &[f64],
    status: &[i32],
    risk_score_1: &[f64],
    risk_score_2: &[f64],
    tau: Option<f64>,
) -> ConcordanceComparisonResult {
    let n = time.len();

    if n == 0 {
        return ConcordanceComparisonResult {
            c_index_1: 0.5,
            c_index_2: 0.5,
            difference: 0.0,
            variance_diff: 0.0,
            std_error_diff: 0.0,
            z_statistic: 0.0,
            p_value: 1.0,
            ci_lower: 0.0,
            ci_upper: 0.0,
        };
    }

    let tau_val = tau.unwrap_or_else(|| time.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let (subjects_asc, event_weights) = uno_sorted_subjects_and_weights(time, status, tau_val);

    let ((concordant_1, total_pairs, influence_1), (concordant_2, _, influence_2)) = if n >= 2048 {
        rayon::join(
            || uno_comparison_single_score(&subjects_asc, &event_weights, risk_score_1),
            || uno_comparison_single_score(&subjects_asc, &event_weights, risk_score_2),
        )
    } else {
        (
            uno_comparison_single_score(&subjects_asc, &event_weights, risk_score_1),
            uno_comparison_single_score(&subjects_asc, &event_weights, risk_score_2),
        )
    };

    let c_index_1 = if total_pairs > 0.0 {
        concordant_1 / total_pairs
    } else {
        0.5
    };

    let c_index_2 = if total_pairs > 0.0 {
        concordant_2 / total_pairs
    } else {
        0.5
    };

    let difference = c_index_1 - c_index_2;

    let variance_diff = if total_pairs > 0.0 {
        let n_f = n as f64;
        let inv_total = 1.0 / total_pairs;
        let mut var_sum = 0.0;

        for k in 0..n {
            let diff_inf = (influence_1[k] - influence_2[k]) * inv_total;
            var_sum += diff_inf * diff_inf;
        }

        var_sum / n_f
    } else {
        0.0
    };

    let std_error_diff = variance_diff.sqrt();

    let z_statistic = if std_error_diff > 1e-10 {
        difference / std_error_diff
    } else {
        0.0
    };

    let p_value = 2.0 * normal_sf(z_statistic.abs());

    let (ci_lower, ci_upper) = normal_ci_95(difference, std_error_diff);

    ConcordanceComparisonResult {
        c_index_1,
        c_index_2,
        difference,
        variance_diff,
        std_error_diff,
        z_statistic,
        p_value,
        ci_lower,
        ci_upper,
    }
}

#[pyfunction]
#[pyo3(signature = (time, status, risk_score_1, risk_score_2, tau=None))]
pub fn compare_uno_c_indices(
    time: Vec<f64>,
    status: Vec<i32>,
    risk_score_1: Vec<f64>,
    risk_score_2: Vec<f64>,
    tau: Option<f64>,
) -> PyResult<ConcordanceComparisonResult> {
    let n = time.len();
    if n != status.len() || n != risk_score_1.len() || n != risk_score_2.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All input vectors must have the same length",
        ));
    }
    validate_uno_time_status(&time, &status)?;
    validate_uno_risk_score(&risk_score_1, "risk_score_1")?;
    validate_uno_risk_score(&risk_score_2, "risk_score_2")?;
    validate_uno_tau(tau)?;

    Ok(compare_uno_c_indices_core(
        &time,
        &status,
        &risk_score_1,
        &risk_score_2,
        tau,
    ))
}
