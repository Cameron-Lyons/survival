#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", str, get_all, from_py_object)]

pub struct UnoCIndexResult {
    pub c_index: f64,
    pub concordant: f64,
    pub discordant: f64,
    pub tied_risk: f64,
    pub comparable_pairs: f64,
    pub variance: f64,
    pub std_error: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub tau: f64,
}

impl fmt::Display for UnoCIndexResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "UnoCIndexResult(c_index={:.4}, se={:.4}, ci=[{:.4}, {:.4}])",
            self.c_index, self.std_error, self.ci_lower, self.ci_upper
        )
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl UnoCIndexResult {
    #[new]
    fn new(
        c_index: f64,
        concordant: f64,
        discordant: f64,
        tied_risk: f64,
        comparable_pairs: f64,
        variance: f64,
        std_error: f64,
        ci_lower: f64,
        ci_upper: f64,
        tau: f64,
    ) -> Self {
        Self {
            c_index,
            concordant,
            discordant,
            tied_risk,
            comparable_pairs,
            variance,
            std_error,
            ci_lower,
            ci_upper,
            tau,
        }
    }
}

struct UnoCIndexAccumulator {
    concordant: f64,
    discordant: f64,
    tied: f64,
    total_weight: f64,
    influence_sums: Vec<f64>,
}

impl UnoCIndexAccumulator {
    fn new(n: usize) -> Self {
        Self {
            concordant: 0.0,
            discordant: 0.0,
            tied: 0.0,
            total_weight: 0.0,
            influence_sums: vec![0.0; n],
        }
    }
}

#[cfg(test)]
fn uno_event_weights(
    time: &[f64],
    status: &[i32],
    km_times: &[f64],
    km_values: &[f64],
    tau: f64,
) -> Vec<f64> {
    time.iter()
        .enumerate()
        .map(|(idx, &event_time)| {
            if status[idx] != 1 || !at_or_before_tau(event_time, tau) {
                return 0.0;
            }
            let censoring_survival =
                km_step_prob_at(event_time, km_times, km_values).max(IPCW_SURVIVAL_FLOOR);
            1.0 / (censoring_survival * censoring_survival)
        })
        .collect()
}

fn uno_c_index_ranked_accumulator_precomputed(
    subjects_asc: &[(f64, usize)],
    event_weights: &[f64],
    n_ranks: usize,
    risk_ranks: &[usize],
) -> UnoCIndexAccumulator {
    let n = subjects_asc.len();

    // Pack contiguous (time, rank, orig_idx, weight) in ascending time order for cache-friendly sweeps.
    let mut subjects_packed: Vec<(f64, u32, u32)> = Vec::with_capacity(n);
    let mut events_packed: Vec<(f64, u32, u32, f64)> = Vec::new();
    for &(t, idx) in subjects_asc {
        let r = risk_ranks[idx] as u32;
        subjects_packed.push((t, r, idx as u32));
        let w = event_weights[idx];
        if w > 0.0 {
            events_packed.push((t, r, idx as u32, w));
        }
    }

    let forward_pass = || {
        let mut later_risk_counts = FenwickU32::new(n_ranks);
        let mut at_rank = vec![0u32; n_ranks];
        let mut subj_rev = n;
        let mut concordant = 0.0;
        let mut discordant = 0.0;
        let mut tied = 0.0;
        let mut total_weight = 0.0;
        let mut inf_ev = vec![0.0; n];
        for &(ev_t, ev_r_u32, ev_idx, weight) in events_packed.iter().rev() {
            while subj_rev > 0 && after_event_time(subjects_packed[subj_rev - 1].0, ev_t) {
                subj_rev -= 1;
                let sr = subjects_packed[subj_rev].1 as usize;
                later_risk_counts.update(sr, 1);
                at_rank[sr] += 1;
            }
            let ev_r = ev_r_u32 as usize;
            let lower_u = if ev_r > 0 {
                later_risk_counts.prefix_sum(ev_r - 1)
            } else {
                0
            };
            let t_u = at_rank[ev_r];
            let higher_u = later_risk_counts.total() - lower_u - t_u;
            let lower = f64::from(lower_u);
            let t_cnt = f64::from(t_u);
            let higher = f64::from(higher_u);
            concordant += weight * lower;
            discordant += weight * higher;
            tied += weight * t_cnt;
            total_weight += weight * f64::from(later_risk_counts.total());
            inf_ev[ev_idx as usize] = weight * (lower - higher);
        }
        (concordant, discordant, tied, total_weight, inf_ev)
    };

    let backward_pass = || {
        let mut earlier_event_weights = FenwickTree::new(n_ranks);
        let mut at_rank = vec![0.0; n_ranks];
        let mut ev_cursor = 0usize;
        let n_ev = events_packed.len();
        let mut inf_subj = vec![0.0; n];
        for &(s_t, s_r, s_idx) in &subjects_packed {
            while ev_cursor < n_ev && after_event_time(s_t, events_packed[ev_cursor].0) {
                let (_, er, _, ew) = events_packed[ev_cursor];
                earlier_event_weights.update(er as usize, ew);
                at_rank[er as usize] += ew;
                ev_cursor += 1;
            }
            let (lower, _tied, higher) =
                uno_rank_counts_fast(&earlier_event_weights, &at_rank, s_r as usize);
            inf_subj[s_idx as usize] = lower - higher;
        }
        inf_subj
    };

    let ((concordant, discordant, tied, total_weight, mut influence_sums), inf_subj) = if n >= 4096
    {
        rayon::join(forward_pass, backward_pass)
    } else {
        (forward_pass(), backward_pass())
    };

    for (dst, src) in influence_sums.iter_mut().zip(inf_subj) {
        *dst += src;
    }

    UnoCIndexAccumulator {
        concordant,
        discordant,
        tied,
        total_weight,
        influence_sums,
    }
}

#[cfg(test)]
fn uno_c_index_ranked_accumulator(
    time: &[f64],
    risk_score: &[f64],
    event_weights: &[f64],
) -> UnoCIndexAccumulator {
    let mut subjects_asc: Vec<(f64, usize)> =
        time.iter().enumerate().map(|(idx, &t)| (t, idx)).collect();
    subjects_asc.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let (n_ranks, risk_ranks) = uno_dense_risk_ranks(risk_score);
    uno_c_index_ranked_accumulator_precomputed(&subjects_asc, event_weights, n_ranks, &risk_ranks)
}

#[cfg(test)]
fn uno_c_index_quadratic_accumulator(
    time: &[f64],
    risk_score: &[f64],
    event_weights: &[f64],
) -> UnoCIndexAccumulator {
    let mut accumulator = UnoCIndexAccumulator::new(time.len());
    for i in 0..time.len() {
        let weight = event_weights[i];
        if weight == 0.0 {
            continue;
        }
        for j in 0..time.len() {
            if i == j || !after_event_time(time[j], time[i]) {
                continue;
            }
            accumulator.total_weight += weight;
            if risk_score[i] > risk_score[j] {
                accumulator.concordant += weight;
                accumulator.influence_sums[i] += weight;
                accumulator.influence_sums[j] -= weight;
            } else if risk_score[i] < risk_score[j] {
                accumulator.discordant += weight;
                accumulator.influence_sums[i] -= weight;
                accumulator.influence_sums[j] += weight;
            } else {
                accumulator.tied += weight;
            }
        }
    }
    accumulator
}

fn uno_c_index_result(accumulator: UnoCIndexAccumulator, n: usize, tau: f64) -> UnoCIndexResult {
    let c_index = if accumulator.total_weight > 0.0 {
        (accumulator.concordant + 0.5 * accumulator.tied) / accumulator.total_weight
    } else {
        0.5
    };

    let variance = if accumulator.total_weight > 0.0 {
        let n_f = n as f64;
        let inv_total = 1.0 / accumulator.total_weight;
        let mut var_sum = 0.0;

        for &inf in &accumulator.influence_sums {
            let normalized_inf = inf * inv_total;
            var_sum += normalized_inf * normalized_inf;
        }

        var_sum / n_f
    } else {
        0.0
    };

    let std_error = variance.sqrt();
    let (ci_lower, ci_upper) = clamped_normal_ci_95(c_index, std_error, 0.0, 1.0);

    UnoCIndexResult {
        c_index,
        concordant: accumulator.concordant,
        discordant: accumulator.discordant,
        tied_risk: accumulator.tied,
        comparable_pairs: accumulator.total_weight,
        variance,
        std_error,
        ci_lower,
        ci_upper,
        tau,
    }
}

pub(crate) fn uno_c_index_core(
    time: &[f64],
    status: &[i32],
    risk_score: &[f64],
    tau: Option<f64>,
) -> UnoCIndexResult {
    let n = time.len();
    if n == 0 {
        return uno_c_index_result(UnoCIndexAccumulator::new(0), 0, 0.0);
    }

    let tau_val = tau.unwrap_or_else(|| time.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let ((subjects_asc, event_weights), (n_ranks, risk_ranks)) = if n >= 4096 {
        rayon::join(
            || uno_sorted_subjects_and_weights(time, status, tau_val),
            || uno_dense_risk_ranks(risk_score),
        )
    } else {
        (
            uno_sorted_subjects_and_weights(time, status, tau_val),
            uno_dense_risk_ranks(risk_score),
        )
    };
    uno_c_index_result(
        uno_c_index_ranked_accumulator_precomputed(
            &subjects_asc,
            &event_weights,
            n_ranks,
            &risk_ranks,
        ),
        n,
        tau_val,
    )
}

#[cfg(test)]
fn uno_c_index_core_quadratic(
    time: &[f64],
    status: &[i32],
    risk_score: &[f64],
    tau: Option<f64>,
) -> UnoCIndexResult {
    let n = time.len();
    if n == 0 {
        return uno_c_index_result(UnoCIndexAccumulator::new(0), 0, 0.0);
    }

    let tau_val = tau.unwrap_or_else(|| time.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let (km_times, km_values) = compute_censoring_km(time, status);
    let event_weights = uno_event_weights(time, status, &km_times, &km_values, tau_val);
    uno_c_index_result(
        uno_c_index_quadratic_accumulator(time, risk_score, &event_weights),
        n,
        tau_val,
    )
}

#[pyfunction]
#[pyo3(signature = (time, status, risk_score, tau=None))]
pub fn uno_c_index(
    time: Vec<f64>,
    status: Vec<i32>,
    risk_score: Vec<f64>,
    tau: Option<f64>,
) -> PyResult<UnoCIndexResult> {
    if time.len() != status.len() || time.len() != risk_score.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time, status, and risk_score must have the same length",
        ));
    }
    validate_uno_time_status(&time, &status)?;
    validate_uno_risk_score(&risk_score, "risk_score")?;
    validate_uno_tau(tau)?;

    Ok(uno_c_index_core(&time, &status, &risk_score, tau))
}
