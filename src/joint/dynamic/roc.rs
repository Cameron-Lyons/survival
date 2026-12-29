#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct TimeDependentROCResult {
    #[pyo3(get)]
    pub times: Vec<f64>,
    #[pyo3(get)]
    pub sensitivity: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub specificity: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub thresholds: Vec<f64>,
    #[pyo3(get)]
    pub auc: Vec<f64>,
    #[pyo3(get)]
    pub optimal_threshold: Vec<f64>,
}

#[pyfunction]
#[pyo3(signature = (risk_scores, event_time, event_status, eval_times, n_thresholds=100))]
pub fn time_dependent_roc(
    risk_scores: Vec<f64>,
    event_time: Vec<f64>,
    event_status: Vec<i32>,
    eval_times: Vec<f64>,
    n_thresholds: usize,
) -> PyResult<TimeDependentROCResult> {
    crate::joint::detach_gil(move || {
        let n = risk_scores.len();

        let min_risk = risk_scores.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_risk = risk_scores
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);

        let thresholds: Vec<f64> = (0..n_thresholds)
            .map(|i| min_risk + (max_risk - min_risk) * i as f64 / (n_thresholds - 1) as f64)
            .collect();

        let span = max_risk - min_risk;
        let step = if n_thresholds > 1 {
            span / (n_thresholds - 1) as f64
        } else {
            0.0
        };
        let uniform_ok = n_thresholds > 1
            && step > 0.0
            && step.is_finite()
            && min_risk.is_finite()
            && max_risk.is_finite();
        let inv_step = if uniform_ok { 1.0 / step } else { 0.0 };

        // For each observation i, bucket[i] is the smallest k in 0..=n_thresholds such that
        // risk_scores[i] < thresholds[k] (or u32::MAX if risk_scores[i] is NaN).
        let buckets: Vec<u32> = risk_scores
            .iter()
            .map(|&r| {
                if r.is_nan() {
                    return u32::MAX;
                }
                let mut k = if uniform_ok {
                    if r <= min_risk {
                        0
                    } else if r >= max_risk {
                        n_thresholds
                    } else {
                        (((r - min_risk) * inv_step) as usize).min(n_thresholds - 1)
                    }
                } else {
                    thresholds.partition_point(|&th| th <= r)
                };
                while k > 0 && r < thresholds[k - 1] {
                    k -= 1;
                }
                while k < n_thresholds && r >= thresholds[k] {
                    k += 1;
                }
                k as u32
            })
            .collect();

        let eval_one = |&t: &f64| -> (Vec<f64>, Vec<f64>, f64, f64) {
            let mut n_cases = 0usize;
            let mut n_controls = 0usize;
            let mut n_case_valid = 0usize;
            let mut case_hist = vec![0usize; n_thresholds + 1];
            let mut ctrl_hist = vec![0usize; n_thresholds + 1];

            for i in 0..n {
                let et = event_time[i];
                let es = event_status[i];
                let b = buckets[i];
                if et <= t && es == 1 {
                    n_cases += 1;
                    if b != u32::MAX {
                        n_case_valid += 1;
                        case_hist[b as usize] += 1;
                    }
                } else if et > t {
                    n_controls += 1;
                    if b != u32::MAX {
                        ctrl_hist[b as usize] += 1;
                    }
                }
            }

            if n_cases == 0 || n_controls == 0 {
                return (
                    vec![0.0; n_thresholds],
                    vec![1.0; n_thresholds],
                    0.5,
                    thresholds[n_thresholds / 2],
                );
            }

            let mut sens = Vec::with_capacity(n_thresholds);
            let mut spec = Vec::with_capacity(n_thresholds);
            let mut max_youden = f64::NEG_INFINITY;
            let mut opt_thresh = thresholds[0];

            let n_cases_f = n_cases as f64;
            let n_controls_f = n_controls as f64;
            let mut cases_below = 0usize;
            let mut ctrls_below = 0usize;

            for k in 0..n_thresholds {
                let thresh = thresholds[k];
                cases_below += case_hist[k];
                ctrls_below += ctrl_hist[k];

                let (tp, tn) = if thresh.is_nan() {
                    (0usize, 0usize)
                } else {
                    (n_case_valid - cases_below, ctrls_below)
                };

                let sensitivity_val = tp as f64 / n_cases_f;
                let specificity_val = tn as f64 / n_controls_f;

                sens.push(sensitivity_val);
                spec.push(specificity_val);

                let youden = sensitivity_val + specificity_val - 1.0;
                if youden > max_youden {
                    max_youden = youden;
                    opt_thresh = thresh;
                }
            }

            let mut auc = 0.0;
            for i in 1..n_thresholds {
                let dx = (1.0 - spec[i - 1]) - (1.0 - spec[i]);
                let dy = (sens[i - 1] + sens[i]) / 2.0;
                auc += dx * dy;
            }

            (sens, spec, auc.abs(), opt_thresh)
        };

        let per_time: Vec<(Vec<f64>, Vec<f64>, f64, f64)> =
            if eval_times.len() > 1 && eval_times.len().saturating_mul(n) >= 200_000 {
                eval_times.par_iter().map(eval_one).collect()
            } else {
                eval_times.iter().map(eval_one).collect()
            };

        let mut all_sensitivity = Vec::with_capacity(eval_times.len());
        let mut all_specificity = Vec::with_capacity(eval_times.len());
        let mut all_auc = Vec::with_capacity(eval_times.len());
        let mut optimal_thresholds = Vec::with_capacity(eval_times.len());

        for (sens, spec, auc, opt) in per_time {
            all_sensitivity.push(sens);
            all_specificity.push(spec);
            all_auc.push(auc);
            optimal_thresholds.push(opt);
        }

        Ok(TimeDependentROCResult {
            times: eval_times,
            sensitivity: all_sensitivity,
            specificity: all_specificity,
            thresholds,
            auc: all_auc,
            optimal_threshold: optimal_thresholds,
        })
    })
}
