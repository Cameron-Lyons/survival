#[pyfunction]
pub fn landmarking_analysis(
    event_time: Vec<f64>,
    event_status: Vec<i32>,
    covariates: Vec<f64>,
    n_subjects: usize,
    n_vars: usize,
    landmark_times: Vec<f64>,
    horizon: f64,
) -> PyResult<Vec<(f64, Vec<f64>, f64)>> {
    crate::joint::detach_gil(move || {
        let fit_landmark = |lm: f64| -> Option<(f64, Vec<f64>, f64)> {
            let mut eligible: Vec<usize> =
                (0..n_subjects).filter(|&i| event_time[i] > lm).collect();

            let n_lm = eligible.len();
            if n_lm < 10 {
                return None;
            }

            let cap = horizon - lm;
            eligible.sort_by(|&a, &b| {
                let ta = (event_time[a] - lm).min(cap);
                let tb = (event_time[b] - lm).min(cap);
                tb.total_cmp(&ta)
            });

            let mut lm_time = Vec::with_capacity(n_lm);
            let mut lm_status = Vec::with_capacity(n_lm);
            let mut lm_x = Vec::with_capacity(n_lm * n_vars);

            for &i in &eligible {
                lm_time.push((event_time[i] - lm).min(cap));
                lm_status.push(if event_time[i] <= horizon && event_status[i] == 1 {
                    1
                } else {
                    0
                });
                lm_x.extend_from_slice(&covariates[i * n_vars..(i + 1) * n_vars]);
            }

            let mut beta = vec![0.0; n_vars];
            let mut gradient = vec![0.0; n_vars];
            let mut hessian_diag = vec![0.0; n_vars];
            let mut weighted_x = vec![0.0; n_vars];
            let mut weighted_x_sq = vec![0.0; n_vars];

            for _ in 0..50 {
                gradient.fill(0.0);
                hessian_diag.fill(0.0);
                weighted_x.fill(0.0);
                weighted_x_sq.fill(0.0);

                let mut risk_sum = 0.0;

                for i in 0..n_lm {
                    let row = &lm_x[i * n_vars..(i + 1) * n_vars];
                    let mut e = 0.0;
                    for j in 0..n_vars {
                        e += row[j] * beta[j];
                    }
                    let exp_e = e.clamp(-700.0, 700.0).exp();

                    risk_sum += exp_e;
                    for j in 0..n_vars {
                        let xij = row[j];
                        let wx = exp_e * xij;
                        weighted_x[j] += wx;
                        weighted_x_sq[j] += wx * xij;
                    }

                    if lm_status[i] == 1 && risk_sum > 0.0 {
                        let inv_risk = 1.0 / risk_sum;
                        for j in 0..n_vars {
                            let x_bar = weighted_x[j] * inv_risk;
                            let x_sq_bar = weighted_x_sq[j] * inv_risk;
                            gradient[j] += row[j] - x_bar;
                            hessian_diag[j] += x_sq_bar - x_bar * x_bar;
                        }
                    }
                }

                let mut max_delta = 0.0f64;
                for j in 0..n_vars {
                    if hessian_diag[j].abs() > 1e-10 {
                        let step = gradient[j] / hessian_diag[j];
                        beta[j] += step;
                        max_delta = max_delta.max(step.abs());
                    }
                }

                if max_delta < 1e-12 {
                    break;
                }
            }

            let concordance = compute_concordance(&lm_time, &lm_status, &lm_x, n_lm, n_vars, &beta);

            Some((lm, beta, concordance))
        };

        let lm_work = landmark_times
            .len()
            .saturating_mul(n_subjects)
            .saturating_mul(n_vars.max(1));
        let results: Vec<(f64, Vec<f64>, f64)> = if landmark_times.len() > 1 && lm_work >= 4_096 {
            landmark_times
                .into_par_iter()
                .filter_map(fit_landmark)
                .collect()
        } else {
            landmark_times
                .into_iter()
                .filter_map(fit_landmark)
                .collect()
        };

        Ok(results)
    })
}

fn compute_concordance(
    time: &[f64],
    status: &[i32],
    x: &[f64],
    n: usize,
    p: usize,
    beta: &[f64],
) -> f64 {
    let risk_scores: Vec<f64> = (0..n)
        .map(|i| {
            let row = &x[i * p..(i + 1) * p];
            let mut eta = 0.0;
            for j in 0..p {
                eta += row[j] * beta[j];
            }
            eta
        })
        .collect();

    concordance_index_with_horizon(&risk_scores, time, status, None)
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct TimeVaryingAUCResult {
    #[pyo3(get)]
    pub times: Vec<f64>,
    #[pyo3(get)]
    pub auc_values: Vec<f64>,
    #[pyo3(get)]
    pub auc_lower: Vec<f64>,
    #[pyo3(get)]
    pub auc_upper: Vec<f64>,
    #[pyo3(get)]
    pub integrated_auc: f64,
    #[pyo3(get)]
    pub n_cases: Vec<usize>,
    #[pyo3(get)]
    pub n_controls: Vec<usize>,
}

struct SortedAucData {
    sorted_valid: Vec<(f64, f64, i32, f64)>,
    nan_items: Vec<(f64, i32, f64)>,
}

impl SortedAucData {
    fn new(
        risk_scores: &[f64],
        event_time: &[f64],
        event_status: &[i32],
        weights: Option<&[f64]>,
    ) -> Self {
        let n = risk_scores.len();
        let mut sorted_valid = Vec::with_capacity(n);
        let mut nan_items = Vec::new();
        for i in 0..n {
            let w = weights.map_or(1.0, |ws| ws[i]);
            let r = risk_scores[i];
            if r.is_nan() {
                nan_items.push((event_time[i], event_status[i], w));
            } else {
                sorted_valid.push((r, event_time[i], event_status[i], w));
            }
        }
        sorted_valid.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        Self {
            sorted_valid,
            nan_items,
        }
    }

    #[inline]
    fn sweep(&self, lower_t: f64, horizon_t: f64, is_incident: bool) -> (f64, usize, usize) {
        let is_case =
            |et: f64, es: i32| es == 1 && et <= horizon_t && (!is_incident || et > lower_t);
        let (mut n_cases, mut n_controls) = (0usize, 0usize);
        let (mut total_case_w, mut total_ctrl_w) = (0.0, 0.0);
        for &(et, es, w) in &self.nan_items {
            if is_case(et, es) {
                n_cases += 1;
                total_case_w += w;
            } else if et > horizon_t {
                n_controls += 1;
                total_ctrl_w += w;
            }
        }

        let n_valid = self.sorted_valid.len();
        let (mut p_lt, mut p_tie) = (0usize, 0usize);
        let (mut w_lt, mut w_tie_cum, mut weighted_concordant) = (0.0, 0.0, 0.0);
        for &(rc, et, es, w) in &self.sorted_valid {
            if is_case(et, es) {
                n_cases += 1;
                total_case_w += w;
                while p_lt < n_valid && self.sorted_valid[p_lt].0 < rc {
                    if self.sorted_valid[p_lt].1 > horizon_t {
                        w_lt += self.sorted_valid[p_lt].3;
                    }
                    p_lt += 1;
                }
                if p_tie < p_lt {
                    p_tie = p_lt;
                    w_tie_cum = w_lt;
                }
                while p_tie < n_valid && (rc - self.sorted_valid[p_tie].0).abs() < 1e-10 {
                    if self.sorted_valid[p_tie].1 > horizon_t {
                        w_tie_cum += self.sorted_valid[p_tie].3;
                    }
                    p_tie += 1;
                }
                weighted_concordant += w * (w_lt + 0.5 * (w_tie_cum - w_lt));
            } else if et > horizon_t {
                n_controls += 1;
                total_ctrl_w += w;
            }
        }
        let total_weight = total_case_w * total_ctrl_w;
        let auc = if n_cases == 0 || n_controls == 0 || total_weight <= 0.0 {
            0.5
        } else {
            weighted_concordant / total_weight
        };
        (auc, n_cases, n_controls)
    }
}

#[pyfunction]
#[pyo3(signature = (risk_scores, event_time, event_status, eval_times, prediction_window, method="cumulative/dynamic"))]
pub fn time_varying_auc(
    risk_scores: Vec<f64>,
    event_time: Vec<f64>,
    event_status: Vec<i32>,
    eval_times: Vec<f64>,
    prediction_window: f64,
    method: &str,
) -> PyResult<TimeVaryingAUCResult> {
    let n = risk_scores.len();
    if event_time.len() != n || event_status.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All input vectors must have the same length",
        ));
    }

    let is_incident = method == "incident/dynamic";

    crate::joint::detach_gil(move || {
        let data = SortedAucData::new(&risk_scores, &event_time, &event_status, None);

        let eval_one = |&t: &f64| -> (f64, f64, f64, usize, usize) {
            let (auc, n_cases, n_controls) = data.sweep(t, t + prediction_window, is_incident);
            if n_cases == 0 || n_controls == 0 {
                return (0.5, 0.0, 1.0, n_cases, n_controls);
            }
            let se = (auc * (1.0 - auc) / n_cases.min(n_controls) as f64).sqrt();
            let (lower, upper) = clamped_normal_ci_95(auc, se, 0.0, 1.0);
            (auc, lower, upper, n_cases, n_controls)
        };

        let per_time: Vec<(f64, f64, f64, usize, usize)> =
            if eval_times.len() > 1 && eval_times.len().saturating_mul(n) >= 16_384 {
                eval_times.par_iter().map(eval_one).collect()
            } else {
                eval_times.iter().map(eval_one).collect()
            };

        let mut auc_values = Vec::with_capacity(eval_times.len());
        let mut auc_lower = Vec::with_capacity(eval_times.len());
        let mut auc_upper = Vec::with_capacity(eval_times.len());
        let mut n_cases_vec = Vec::with_capacity(eval_times.len());
        let mut n_controls_vec = Vec::with_capacity(eval_times.len());

        for (auc, lower, upper, nc, nctrl) in per_time {
            auc_values.push(auc);
            auc_lower.push(lower);
            auc_upper.push(upper);
            n_cases_vec.push(nc);
            n_controls_vec.push(nctrl);
        }

        let integrated_auc = if eval_times.len() > 1 {
            let mut integral = 0.0;
            let mut total_weight = 0.0;
            for i in 1..eval_times.len() {
                let dt = eval_times[i] - eval_times[i - 1];
                let weight = (n_cases_vec[i] + n_cases_vec[i - 1]) as f64 / 2.0;
                integral += (auc_values[i] + auc_values[i - 1]) / 2.0 * dt * weight;
                total_weight += dt * weight;
            }
            if total_weight > 0.0 {
                integral / total_weight
            } else {
                auc_values.iter().sum::<f64>() / auc_values.len() as f64
            }
        } else if !auc_values.is_empty() {
            auc_values[0]
        } else {
            0.5
        };

        Ok(TimeVaryingAUCResult {
            times: eval_times,
            auc_values,
            auc_lower,
            auc_upper,
            integrated_auc,
            n_cases: n_cases_vec,
            n_controls: n_controls_vec,
        })
    })
}

struct DynamicFenwick {
    tree: Vec<u64>,
}

impl DynamicFenwick {
    fn new(size: usize) -> Self {
        Self {
            tree: vec![0; size + 1],
        }
    }

    #[inline]
    fn add(&mut self, mut idx: usize, delta: u64) {
        let n = self.tree.len();
        while idx < n {
            self.tree[idx] += delta;
            idx += idx & idx.wrapping_neg();
        }
    }

    #[inline]
    fn sum(&self, mut idx: usize) -> u64 {
        let mut s = 0u64;
        while idx > 0 {
            s += self.tree[idx];
            idx &= idx - 1;
        }
        s
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct DynamicCIndexResult {
    #[pyo3(get)]
    pub c_index: f64,
    #[pyo3(get)]
    pub se: f64,
    #[pyo3(get)]
    pub lower: f64,
    #[pyo3(get)]
    pub upper: f64,
    #[pyo3(get)]
    pub n_concordant: usize,
    #[pyo3(get)]
    pub n_discordant: usize,
    #[pyo3(get)]
    pub n_tied: usize,
    #[pyo3(get)]
    pub n_pairs: usize,
    #[pyo3(get)]
    pub time_dependent_c: Vec<f64>,
    #[pyo3(get)]
    pub eval_times: Vec<f64>,
}

#[pyfunction]
#[pyo3(signature = (risk_scores, event_time, event_status, landmark_time, horizon, eval_times=None))]
pub fn dynamic_c_index(
    risk_scores: Vec<f64>,
    event_time: Vec<f64>,
    event_status: Vec<i32>,
    landmark_time: f64,
    horizon: f64,
    eval_times: Option<Vec<f64>>,
) -> PyResult<DynamicCIndexResult> {
    let n = risk_scores.len();
    if event_time.len() != n || event_status.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All input vectors must have the same length",
        ));
    }

    crate::joint::detach_gil(move || {
        let eligible: Vec<usize> = (0..n).filter(|&i| event_time[i] > landmark_time).collect();

        let default_times: Vec<f64> = {
            let min_t = event_time
                .iter()
                .filter(|&&t| t > landmark_time)
                .cloned()
                .fold(f64::INFINITY, f64::min);
            let max_t = horizon;
            (0..10)
                .map(|i| min_t + (max_t - min_t) * i as f64 / 9.0)
                .collect()
        };
        let times = eval_times.unwrap_or(default_times);

        let all_finite = !horizon.is_nan()
            && eligible
                .iter()
                .all(|&i| event_time[i].is_finite() && risk_scores[i].is_finite());

        let (concordant, discordant, tied, total_pairs, time_dependent_c) = if all_finite {
            let m = eligible.len();
            if m < 2 {
                (0usize, 0usize, 0usize, 0usize, vec![0.5; times.len()])
            } else {
                let mut unique_scores: Vec<f64> =
                    eligible.iter().map(|&i| risk_scores[i]).collect();
                unique_scores.sort_unstable_by(f64::total_cmp);
                unique_scores.dedup();
                let n_unique = unique_scores.len();

                let mut order: Vec<usize> = eligible.clone();
                order.sort_unstable_by(|&a, &b| event_time[b].total_cmp(&event_time[a]));

                let mut bit = DynamicFenwick::new(n_unique);
                let mut total_in_tree = 0u64;

                let mut conc = 0u64;
                let mut disc = 0u64;
                let mut tie_cnt = 0u64;
                let mut pairs = 0u64;

                let mut event_contribs: Vec<(f64, u128, u64)> = Vec::new();

                let mut pos = 0usize;
                while pos < m {
                    let t_group = event_time[order[pos]];
                    let mut end = pos + 1;
                    while end < m && event_time[order[end]] == t_group {
                        end += 1;
                    }

                    let mut group_conc_2x = 0u128;
                    let mut group_pairs = 0u64;
                    let mut any_event = false;

                    for &i in &order[pos..end] {
                        if event_status[i] != 1 {
                            continue;
                        }
                        any_event = true;
                        let ri = risk_scores[i];
                        let rank_i = unique_scores.partition_point(|&u| u < ri) + 1;

                        let less = bit.sum(rank_i - 1);
                        let le = bit.sum(rank_i);
                        let eq = le - less;
                        let greater = total_in_tree - le;

                        if t_group < horizon {
                            conc += less;
                            disc += greater;
                            tie_cnt += eq;
                            pairs += total_in_tree;
                        }

                        let tie_upper_rank =
                            unique_scores.partition_point(|&u| u < ri || (ri - u).abs() < 1e-10);
                        let near_tie = bit.sum(tie_upper_rank) - less;
                        group_conc_2x += 2 * u128::from(less) + u128::from(near_tie);
                        group_pairs += total_in_tree;
                    }

                    if any_event {
                        event_contribs.push((t_group, group_conc_2x, group_pairs));
                    }

                    for &j in &order[pos..end] {
                        let rj = risk_scores[j];
                        let rank_j = unique_scores.partition_point(|&u| u < rj) + 1;
                        bit.add(rank_j, 1);
                        total_in_tree += 1;
                    }

                    pos = end;
                }

                event_contribs.reverse();
                let n_ev = event_contribs.len();
                let mut ev_times = Vec::with_capacity(n_ev);
                let mut cum_conc_2x = Vec::with_capacity(n_ev + 1);
                let mut cum_pairs = Vec::with_capacity(n_ev + 1);
                cum_conc_2x.push(0u128);
                cum_pairs.push(0u64);
                let mut acc_c = 0u128;
                let mut acc_p = 0u64;
                for (et, c2, p) in event_contribs {
                    ev_times.push(et);
                    acc_c += c2;
                    acc_p += p;
                    cum_conc_2x.push(acc_c);
                    cum_pairs.push(acc_p);
                }

                let td_c: Vec<f64> = times
                    .iter()
                    .map(|&t| {
                        if t.is_nan() {
                            return 0.5;
                        }
                        let idx = ev_times.partition_point(|&et| et <= t);
                        let p = cum_pairs[idx];
                        if p > 0 {
                            (cum_conc_2x[idx] as f64 * 0.5) / p as f64
                        } else {
                            0.5
                        }
                    })
                    .collect();

                (
                    conc as usize,
                    disc as usize,
                    tie_cnt as usize,
                    pairs as usize,
                    td_c,
                )
            }
        } else {
            let (mut concordant, mut discordant, mut tied, mut total_pairs) = (0, 0, 0, 0);
            for (idx_i, &i) in eligible.iter().enumerate() {
                for &j in eligible.iter().skip(idx_i + 1) {
                    let (ti, tj) = (event_time[i].min(horizon), event_time[j].min(horizon));
                    let (a, b) = if event_status[i] == 1 && event_time[i] <= horizon && ti < tj {
                        (i, j)
                    } else if event_status[j] == 1 && event_time[j] <= horizon && tj < ti {
                        (j, i)
                    } else {
                        continue;
                    };
                    total_pairs += 1;
                    if risk_scores[a] > risk_scores[b] {
                        concordant += 1;
                    } else if risk_scores[a] < risk_scores[b] {
                        discordant += 1;
                    } else {
                        tied += 1;
                    }
                }
            }

            let td_c: Vec<f64> = times
                .iter()
                .map(|&t| {
                    let (mut conc, mut pairs) = (0.0, 0.0);
                    for (idx_i, &i) in eligible.iter().enumerate() {
                        for &j in eligible.iter().skip(idx_i + 1) {
                            for (a, b) in [(i, j), (j, i)] {
                                if event_status[a] == 1
                                    && event_time[a] <= t
                                    && event_time[b] > event_time[a]
                                {
                                    pairs += 1.0;
                                    if risk_scores[a] > risk_scores[b] {
                                        conc += 1.0;
                                    } else if (risk_scores[a] - risk_scores[b]).abs() < 1e-10 {
                                        conc += 0.5;
                                    }
                                }
                            }
                        }
                    }
                    if pairs > 0.0 { conc / pairs } else { 0.5 }
                })
                .collect();

            (concordant, discordant, tied, total_pairs, td_c)
        };

        let c_index = if total_pairs > 0 {
            (concordant as f64 + 0.5 * tied as f64) / total_pairs as f64
        } else {
            0.5
        };

        let se = if total_pairs > 10 {
            (c_index * (1.0 - c_index) / total_pairs as f64).sqrt()
        } else {
            0.0
        };

        let (lower, upper) = clamped_normal_ci_95(c_index, se, 0.0, 1.0);

        Ok(DynamicCIndexResult {
            c_index,
            se,
            lower,
            upper,
            n_concordant: concordant,
            n_discordant: discordant,
            n_tied: tied,
            n_pairs: total_pairs,
            time_dependent_c,
            eval_times: times,
        })
    })
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct IPCWAUCResult {
    #[pyo3(get)]
    pub times: Vec<f64>,
    #[pyo3(get)]
    pub auc_values: Vec<f64>,
    #[pyo3(get)]
    pub auc_se: Vec<f64>,
    #[pyo3(get)]
    pub integrated_auc: f64,
    #[pyo3(get)]
    pub ipcw_weights: Vec<f64>,
}

#[pyfunction]
#[pyo3(signature = (risk_scores, event_time, event_status, eval_times))]
pub fn ipcw_auc(
    risk_scores: Vec<f64>,
    event_time: Vec<f64>,
    event_status: Vec<i32>,
    eval_times: Vec<f64>,
) -> PyResult<IPCWAUCResult> {
    let n = risk_scores.len();
    if event_time.len() != n || event_status.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All input vectors must have the same length",
        ));
    }

    crate::joint::detach_gil(move || {
        let mut sorted_indices: Vec<usize> = (0..n).collect();
        sorted_indices.sort_by(|&a, &b| event_time[a].total_cmp(&event_time[b]));

        let mut km_surv = vec![1.0; n];
        let mut at_risk = n as f64;
        let mut prev_surv = 1.0;

        for &i in sorted_indices.iter() {
            if event_status[i] == 0 {
                let d = 1.0;
                prev_surv *= 1.0 - d / at_risk;
            }
            km_surv[i] = prev_surv.max(0.01);
            at_risk -= 1.0;
        }

        let ipcw_weights_raw: Vec<f64> = (0..n).map(|i| 1.0 / km_surv[i]).collect();

        let max_weight = ipcw_weights_raw
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let ipcw_weights: Vec<f64> = ipcw_weights_raw.iter().map(|&w| w / max_weight).collect();

        let data = SortedAucData::new(
            &risk_scores,
            &event_time,
            &event_status,
            Some(&ipcw_weights),
        );

        let eval_one = |&t: &f64| -> (f64, f64) {
            let (auc, n_cases, n_controls) = data.sweep(t, t, false);
            if n_cases == 0 || n_controls == 0 {
                return (0.5, 0.0);
            }
            let se = (auc * (1.0 - auc) / (n_cases.min(n_controls) as f64).max(1.0)).sqrt();
            (auc, se)
        };

        let per_time: Vec<(f64, f64)> =
            if eval_times.len() > 1 && eval_times.len().saturating_mul(n) >= 16_384 {
                eval_times.par_iter().map(eval_one).collect()
            } else {
                eval_times.iter().map(eval_one).collect()
            };

        let mut auc_values = Vec::with_capacity(eval_times.len());
        let mut auc_se = Vec::with_capacity(eval_times.len());
        for (auc, se) in per_time {
            auc_values.push(auc);
            auc_se.push(se);
        }

        let integrated_auc = if !auc_values.is_empty() {
            auc_values.iter().sum::<f64>() / auc_values.len() as f64
        } else {
            0.5
        };

        Ok(IPCWAUCResult {
            times: eval_times,
            auc_values,
            auc_se,
            integrated_auc,
            ipcw_weights,
        })
    })
}
