use crate::qol::detach_if_python;
use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct QTWISTResult {
    #[pyo3(get)]
    pub qtwist: f64,
    #[pyo3(get)]
    pub tox: f64,
    #[pyo3(get)]
    pub twistt: f64,
    #[pyo3(get)]
    pub rel: f64,
    #[pyo3(get)]
    pub total_time: f64,
    #[pyo3(get)]
    pub utility_tox: f64,
    #[pyo3(get)]
    pub utility_rel: f64,
    #[pyo3(get)]
    pub qtwist_difference: Option<f64>,
    #[pyo3(get)]
    pub ci_lower: Option<f64>,
    #[pyo3(get)]
    pub ci_upper: Option<f64>,
}

#[inline]
fn subject_qtwist_components(
    time_i: f64,
    tox_start_i: Option<f64>,
    tox_end_i: Option<f64>,
    relapse_i: Option<f64>,
    tau_val: f64,
) -> (f64, f64, f64, f64) {
    let obs_time = time_i.min(tau_val);
    let tox_duration = match (tox_start_i, tox_end_i) {
        (Some(start), Some(end)) => (end.min(obs_time) - start.max(0.0)).max(0.0),
        (Some(start), None) => (obs_time - start.max(0.0)).max(0.0),
        _ => 0.0,
    };
    let relapse_duration = match relapse_i {
        Some(rel) if rel < obs_time => obs_time - rel,
        _ => 0.0,
    };
    let twistt_duration = (obs_time - tox_duration - relapse_duration).max(0.0);
    (tox_duration, twistt_duration, relapse_duration, obs_time)
}

fn qtwist_analysis_slice(
    time: &[f64],
    toxicity_start: &[Option<f64>],
    toxicity_end: &[Option<f64>],
    relapse_time: &[Option<f64>],
    utility_tox: f64,
    utility_rel: f64,
    tau: Option<f64>,
) -> QTWISTResult {
    let n = time.len();
    let tau_val = tau.unwrap_or_else(|| time.iter().copied().fold(0.0, f64::max));

    let mut total_tox = 0.0;
    let mut total_twistt = 0.0;
    let mut total_rel = 0.0;
    let mut total_time_sum = 0.0;

    for i in 0..n {
        let (tox, twistt, rel, obs) = subject_qtwist_components(
            time[i],
            toxicity_start[i],
            toxicity_end[i],
            relapse_time[i],
            tau_val,
        );
        total_tox += tox;
        total_twistt += twistt;
        total_rel += rel;
        total_time_sum += obs;
    }

    let inv_n = 1.0 / n as f64;
    let mean_tox = total_tox * inv_n;
    let mean_twistt = total_twistt * inv_n;
    let mean_rel = total_rel * inv_n;
    let mean_total = total_time_sum * inv_n;

    let qtwist = utility_tox * mean_tox + mean_twistt + utility_rel * mean_rel;

    QTWISTResult {
        qtwist,
        tox: mean_tox,
        twistt: mean_twistt,
        rel: mean_rel,
        total_time: mean_total,
        utility_tox,
        utility_rel,
        qtwist_difference: None,
        ci_lower: None,
        ci_upper: None,
    }
}

#[derive(Clone, Copy)]
struct CompactSubjectQTwist {
    time: f64,
    tox_start: Option<f64>,
    tox_end: Option<f64>,
    relapse: Option<f64>,
    q_at_full_tau: f64,
}

fn build_qtwist_subjects(
    time: &[f64],
    tox_start: &[Option<f64>],
    tox_end: &[Option<f64>],
    relapse: &[Option<f64>],
    utility_tox: f64,
    utility_rel: f64,
    full_tau: f64,
) -> Vec<CompactSubjectQTwist> {
    (0..time.len())
        .map(|i| {
            let (tox, twistt, rel, _) =
                subject_qtwist_components(time[i], tox_start[i], tox_end[i], relapse[i], full_tau);
            CompactSubjectQTwist {
                time: time[i],
                tox_start: tox_start[i],
                tox_end: tox_end[i],
                relapse: relapse[i],
                q_at_full_tau: utility_tox * tox + twistt + utility_rel * rel,
            }
        })
        .collect()
}

#[inline]
fn eval_dynamic_arm_boot(
    subj: &[CompactSubjectQTwist],
    full_tau: f64,
    utility_tox: f64,
    utility_rel: f64,
    rng: &mut crate::internal::rng::Rng,
    idx_buf: &mut Vec<usize>,
) -> f64 {
    let n = subj.len();
    idx_buf.clear();
    let mut max_t = 0.0f64;
    let mut sum_fast = 0.0;
    for _ in 0..n {
        let idx = rng.usize(0..n);
        idx_buf.push(idx);
        let s = &subj[idx];
        max_t = max_t.max(s.time);
        sum_fast += s.q_at_full_tau;
    }
    let sum = if max_t == full_tau {
        sum_fast
    } else {
        idx_buf
            .iter()
            .map(|&idx| {
                let s = &subj[idx];
                let (tox, twistt, rel, _) =
                    subject_qtwist_components(s.time, s.tox_start, s.tox_end, s.relapse, max_t);
                utility_tox * tox + twistt + utility_rel * rel
            })
            .sum()
    };
    sum / n as f64
}

#[pyfunction]
#[pyo3(signature = (
    time,
    status,
    toxicity_start,
    toxicity_end,
    relapse_time,
    utility_tox=0.5,
    utility_rel=0.5,
    tau=None
))]
pub fn qtwist_analysis(
    time: Vec<f64>,
    status: Vec<i32>,
    toxicity_start: Vec<Option<f64>>,
    toxicity_end: Vec<Option<f64>>,
    relapse_time: Vec<Option<f64>>,
    utility_tox: f64,
    utility_rel: f64,
    tau: Option<f64>,
) -> PyResult<QTWISTResult> {
    let n = time.len();
    if status.len() != n
        || toxicity_start.len() != n
        || toxicity_end.len() != n
        || relapse_time.len() != n
    {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All input arrays must have same length",
        ));
    }

    Ok(detach_if_python(move || {
        qtwist_analysis_slice(
            &time,
            &toxicity_start,
            &toxicity_end,
            &relapse_time,
            utility_tox,
            utility_rel,
            tau,
        )
    }))
}

#[pyfunction]
#[pyo3(signature = (
    time_treated,
    status_treated,
    tox_start_treated,
    tox_end_treated,
    relapse_treated,
    time_control,
    status_control,
    tox_start_control,
    tox_end_control,
    relapse_control,
    utility_tox=0.5,
    utility_rel=0.5,
    tau=None,
    n_bootstrap=1000
))]
pub fn qtwist_comparison(
    time_treated: Vec<f64>,
    status_treated: Vec<i32>,
    tox_start_treated: Vec<Option<f64>>,
    tox_end_treated: Vec<Option<f64>>,
    relapse_treated: Vec<Option<f64>>,
    time_control: Vec<f64>,
    status_control: Vec<i32>,
    tox_start_control: Vec<Option<f64>>,
    tox_end_control: Vec<Option<f64>>,
    relapse_control: Vec<Option<f64>>,
    utility_tox: f64,
    utility_rel: f64,
    tau: Option<f64>,
    n_bootstrap: usize,
) -> PyResult<(QTWISTResult, QTWISTResult, f64, f64, f64)> {
    let n_treated = time_treated.len();
    if status_treated.len() != n_treated
        || tox_start_treated.len() != n_treated
        || tox_end_treated.len() != n_treated
        || relapse_treated.len() != n_treated
    {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All input arrays must have same length",
        ));
    }
    let n_control = time_control.len();
    if status_control.len() != n_control
        || tox_start_control.len() != n_control
        || tox_end_control.len() != n_control
        || relapse_control.len() != n_control
    {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All input arrays must have same length",
        ));
    }

    Ok(detach_if_python(move || {
        let result_treated = qtwist_analysis_slice(
            &time_treated,
            &tox_start_treated,
            &tox_end_treated,
            &relapse_treated,
            utility_tox,
            utility_rel,
            tau,
        );
        let result_control = qtwist_analysis_slice(
            &time_control,
            &tox_start_control,
            &tox_end_control,
            &relapse_control,
            utility_tox,
            utility_rel,
            tau,
        );
        let qtwist_diff = result_treated.qtwist - result_control.qtwist;

        if n_bootstrap == 0 || n_treated == 0 || n_control == 0 {
            return (
                result_treated,
                result_control,
                qtwist_diff,
                qtwist_diff,
                qtwist_diff,
            );
        }

        let use_parallel =
            n_bootstrap >= 64 && n_bootstrap.saturating_mul(n_treated + n_control) >= 50_000;
        let mut boot_diffs: Vec<f64> = if let Some(tau_val) = tau {
            let scores = |time: &[f64],
                          ts: &[Option<f64>],
                          te: &[Option<f64>],
                          rel: &[Option<f64>]|
             -> Vec<f64> {
                (0..time.len())
                    .map(|i| {
                        let (tox, twistt, r, _) =
                            subject_qtwist_components(time[i], ts[i], te[i], rel[i], tau_val);
                        utility_tox * tox + twistt + utility_rel * r
                    })
                    .collect()
            };
            let q_t = scores(
                &time_treated,
                &tox_start_treated,
                &tox_end_treated,
                &relapse_treated,
            );
            let q_c = scores(
                &time_control,
                &tox_start_control,
                &tox_end_control,
                &relapse_control,
            );
            let inv_nt = 1.0 / n_treated as f64;
            let inv_nc = 1.0 / n_control as f64;
            let eval_boot = |b: usize| {
                let mut rng = crate::internal::rng::Rng::with_seed(b as u64);
                let mut sum_t = 0.0;
                for _ in 0..n_treated {
                    sum_t += q_t[rng.usize(0..n_treated)];
                }
                let mut sum_c = 0.0;
                for _ in 0..n_control {
                    sum_c += q_c[rng.usize(0..n_control)];
                }
                sum_t * inv_nt - sum_c * inv_nc
            };
            if use_parallel {
                (0..n_bootstrap).into_par_iter().map(eval_boot).collect()
            } else {
                (0..n_bootstrap).map(eval_boot).collect()
            }
        } else {
            let full_tau_t = time_treated.iter().copied().fold(0.0, f64::max);
            let full_tau_c = time_control.iter().copied().fold(0.0, f64::max);
            let subj_t = build_qtwist_subjects(
                &time_treated,
                &tox_start_treated,
                &tox_end_treated,
                &relapse_treated,
                utility_tox,
                utility_rel,
                full_tau_t,
            );
            let subj_c = build_qtwist_subjects(
                &time_control,
                &tox_start_control,
                &tox_end_control,
                &relapse_control,
                utility_tox,
                utility_rel,
                full_tau_c,
            );
            let eval_boot = |b: usize, idx_t: &mut Vec<usize>, idx_c: &mut Vec<usize>| {
                let mut rng = crate::internal::rng::Rng::with_seed(b as u64);
                eval_dynamic_arm_boot(
                    &subj_t,
                    full_tau_t,
                    utility_tox,
                    utility_rel,
                    &mut rng,
                    idx_t,
                ) - eval_dynamic_arm_boot(
                    &subj_c,
                    full_tau_c,
                    utility_tox,
                    utility_rel,
                    &mut rng,
                    idx_c,
                )
            };
            if use_parallel {
                (0..n_bootstrap)
                    .into_par_iter()
                    .map_init(
                        || (Vec::with_capacity(n_treated), Vec::with_capacity(n_control)),
                        |(idx_t, idx_c), b| eval_boot(b, idx_t, idx_c),
                    )
                    .collect()
            } else {
                let mut idx_t = Vec::with_capacity(n_treated);
                let mut idx_c = Vec::with_capacity(n_control);
                (0..n_bootstrap)
                    .map(|b| eval_boot(b, &mut idx_t, &mut idx_c))
                    .collect()
            }
        };

        boot_diffs.sort_unstable_by(f64::total_cmp);

        let ci_lower = boot_diffs[((n_bootstrap as f64 * 0.025) as usize).min(n_bootstrap - 1)];
        let ci_upper = boot_diffs[((n_bootstrap as f64 * 0.975) as usize).min(n_bootstrap - 1)];

        (
            result_treated,
            result_control,
            qtwist_diff,
            ci_lower,
            ci_upper,
        )
    }))
}

#[pyfunction]
pub fn qtwist_sensitivity(
    time: Vec<f64>,
    status: Vec<i32>,
    toxicity_start: Vec<Option<f64>>,
    toxicity_end: Vec<Option<f64>>,
    relapse_time: Vec<Option<f64>>,
    utility_tox_range: Vec<f64>,
    utility_rel_range: Vec<f64>,
    tau: Option<f64>,
) -> PyResult<Vec<(f64, f64, f64)>> {
    Ok(detach_if_python(move || {
        let n = time.len();
        if status.len() != n
            || toxicity_start.len() != n
            || toxicity_end.len() != n
            || relapse_time.len() != n
        {
            return Vec::new();
        }

        // Compute mean_tox, mean_twistt, mean_rel ONCE; Q-TWiST is linear in (u_tox, u_rel).
        let base = qtwist_analysis_slice(
            &time,
            &toxicity_start,
            &toxicity_end,
            &relapse_time,
            0.0,
            0.0,
            tau,
        );
        let mean_tox = base.tox;
        let mean_twistt = base.twistt;
        let mean_rel = base.rel;

        let mut results = Vec::with_capacity(utility_tox_range.len() * utility_rel_range.len());
        for &u_tox in &utility_tox_range {
            for &u_rel in &utility_rel_range {
                let qtwist = u_tox * mean_tox + mean_twistt + u_rel * mean_rel;
                results.push((u_tox, u_rel, qtwist));
            }
        }
        results
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qtwist_basic() {
        let time = vec![10.0, 15.0, 20.0, 25.0];
        let status = vec![1, 0, 1, 0];
        let tox_start = vec![Some(1.0), Some(2.0), None, Some(1.0)];
        let tox_end = vec![Some(5.0), Some(7.0), None, Some(3.0)];
        let relapse = vec![None, None, Some(15.0), None];

        let result =
            qtwist_analysis(time, status, tox_start, tox_end, relapse, 0.5, 0.5, None).unwrap();

        assert!(result.qtwist >= 0.0);
        assert!(result.tox >= 0.0);
        assert!(result.twistt >= 0.0);
    }
}
