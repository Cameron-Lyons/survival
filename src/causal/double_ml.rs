use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::BTreeMap;

use crate::constants::{DIVISION_FLOOR, normal_ci_95};
use crate::internal::statistical::normal_sf;

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct DoubleMLConfig {
    #[pyo3(get, set)]
    pub n_folds: usize,
    #[pyo3(get, set)]
    pub n_rep: usize,
    #[pyo3(get, set)]
    pub score: String,
    #[pyo3(get, set)]
    pub trimming_threshold: f64,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl DoubleMLConfig {
    #[new]
    #[pyo3(signature = (
        n_folds=5,
        n_rep=1,
        score=None,
        trimming_threshold=0.01,
        seed=None
    ))]
    pub fn new(
        n_folds: usize,
        n_rep: usize,
        score: Option<String>,
        trimming_threshold: f64,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if n_folds < 2 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "n_folds must be at least 2",
            ));
        }
        Ok(Self {
            n_folds,
            n_rep,
            score: score.unwrap_or_else(|| "ATE".to_string()),
            trimming_threshold,
            seed,
        })
    }
}

fn create_folds(n: usize, n_folds: usize, rng: &mut crate::internal::rng::Rng) -> Vec<Vec<usize>> {
    let mut indices: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut indices);

    let fold_size = n / n_folds;
    let remainder = n % n_folds;

    let mut folds = Vec::with_capacity(n_folds);
    let mut start = 0;

    for i in 0..n_folds {
        let extra = if i < remainder { 1 } else { 0 };
        let end = start + fold_size + extra;
        folds.push(indices[start..end].to_vec());
        start = end;
    }

    folds
}

fn fit_nuisance_predict_test(
    x_flat: &[f64],
    n_features: usize,
    y: &[f64],
    train_idx: &[usize],
    test_idx: &[usize],
) -> Vec<(usize, f64)> {
    let n_train = train_idx.len();
    let inv_n_train = 1.0 / n_train as f64;

    let mut x_mean = vec![0.0; n_features];
    let mut y_mean = 0.0;

    for &i in train_idx {
        let row = &x_flat[i * n_features..(i + 1) * n_features];
        for j in 0..n_features {
            x_mean[j] += row[j];
        }
        y_mean += y[i];
    }

    for m in &mut x_mean {
        *m *= inv_n_train;
    }
    y_mean *= inv_n_train;

    // Only diagonal xtx[j][j] is used, so compute in O(n_train * p) with zero per-row allocations.
    let mut xtx_diag = vec![0.01; n_features];
    let mut xty = vec![0.0; n_features];

    for &i in train_idx {
        let row = &x_flat[i * n_features..(i + 1) * n_features];
        let yi_centered = y[i] - y_mean;
        for j in 0..n_features {
            let x_c = row[j] - x_mean[j];
            xtx_diag[j] += x_c * x_c;
            xty[j] += x_c * yi_centered;
        }
    }

    let mut beta = vec![0.0; n_features];
    for j in 0..n_features {
        if xtx_diag[j].abs() > crate::constants::DIVISION_FLOOR {
            beta[j] = xty[j] / xtx_diag[j];
        }
    }

    let intercept = y_mean
        - x_mean
            .iter()
            .zip(beta.iter())
            .map(|(&m, &b)| m * b)
            .sum::<f64>();

    test_idx
        .iter()
        .map(|&i| {
            let row = &x_flat[i * n_features..(i + 1) * n_features];
            let mut pred = intercept;
            for j in 0..n_features {
                pred += row[j] * beta[j];
            }
            (i, y[i] - pred)
        })
        .collect()
}

fn fit_propensity_model_flat(
    x_flat: &[f64],
    n: usize,
    n_features: usize,
    d: &[i32],
    trimming: f64,
) -> Vec<f64> {
    let inv_n = 1.0 / n as f64;
    let mut x_mean = vec![0.0; n_features];
    let mut d_mean = 0.0;

    for i in 0..n {
        let row = &x_flat[i * n_features..(i + 1) * n_features];
        for j in 0..n_features {
            x_mean[j] += row[j];
        }
        d_mean += d[i] as f64;
    }

    for m in &mut x_mean {
        *m *= inv_n;
    }
    d_mean *= inv_n;

    let mut num = vec![0.0; n_features];
    let mut denom = vec![0.0; n_features];
    for i in 0..n {
        let row = &x_flat[i * n_features..(i + 1) * n_features];
        let d_c = d[i] as f64 - d_mean;
        for j in 0..n_features {
            let x_c = row[j] - x_mean[j];
            num[j] += x_c * d_c;
            denom[j] += x_c * x_c;
        }
    }

    let mut beta = vec![0.0; n_features];
    for j in 0..n_features {
        if denom[j].abs() > crate::constants::DIVISION_FLOOR {
            beta[j] = num[j] / denom[j];
        }
    }

    let intercept = -x_mean
        .iter()
        .zip(beta.iter())
        .map(|(&m, &b)| m * b)
        .sum::<f64>();

    (0..n)
        .map(|i| {
            let row = &x_flat[i * n_features..(i + 1) * n_features];
            let mut logit = intercept;
            for j in 0..n_features {
                logit += row[j] * beta[j];
            }
            let prob = 1.0 / (1.0 + (-logit).exp());
            prob.clamp(trimming, 1.0 - trimming)
        })
        .collect()
}

fn double_ml_survival_core(
    x_flat: &[f64],
    n: usize,
    n_features: usize,
    treatment: &[i32],
    outcome: &[f64],
    config: &DoubleMLConfig,
) -> DoubleMLResult {
    let mut rng = crate::internal::rng::Rng::new();
    if let Some(seed) = config.seed {
        rng.seed(seed);
    }

    let propensity =
        fit_propensity_model_flat(x_flat, n, n_features, treatment, config.trimming_threshold);
    let weights: Vec<f64> = (0..n)
        .map(|i| {
            if treatment[i] == 1 {
                1.0 / propensity[i]
            } else {
                -1.0 / (1.0 - propensity[i])
            }
        })
        .collect();

    let all_folds: Vec<Vec<Vec<usize>>> = (0..config.n_rep)
        .map(|_| create_folds(n, config.n_folds, &mut rng))
        .collect();

    let parallel_work = n * n_features.max(1) >= 2048;
    let eval_rep = |folds: &Vec<Vec<usize>>| {
        let eval_fold = |fold_idx: usize| {
            let test_fold = &folds[fold_idx];
            let mut train_idx = Vec::with_capacity(n - test_fold.len());
            for (i, f) in folds.iter().enumerate() {
                if i != fold_idx {
                    train_idx.extend_from_slice(f);
                }
            }
            fit_nuisance_predict_test(x_flat, n_features, outcome, &train_idx, test_fold)
        };
        let fold_resids: Vec<Vec<(usize, f64)>> = if parallel_work {
            (0..folds.len()).into_par_iter().map(eval_fold).collect()
        } else {
            (0..folds.len()).map(eval_fold).collect()
        };

        let mut scores = vec![0.0; n];
        for resids in fold_resids {
            for (i, y_resid) in resids {
                scores[i] = y_resid * weights[i];
            }
        }
        scores
    };
    let rep_scores: Vec<Vec<f64>> = if parallel_work && all_folds.len() > 1 {
        all_folds.par_iter().map(eval_rep).collect()
    } else {
        all_folds.iter().map(eval_rep).collect()
    };

    let mut all_scores = Vec::with_capacity(n * config.n_rep);
    for s in rep_scores {
        all_scores.extend(s);
    }

    let ate = all_scores.iter().sum::<f64>() / all_scores.len() as f64;

    let var: f64 =
        all_scores.iter().map(|&s| (s - ate).powi(2)).sum::<f64>() / (all_scores.len() - 1) as f64;
    let se = (var / all_scores.len() as f64).sqrt();

    let z = ate / se.max(DIVISION_FLOOR);
    let pvalue = 2.0 * normal_sf(z.abs());

    let (ci_lower, ci_upper) = normal_ci_95(ate, se);

    DoubleMLResult {
        ate,
        se,
        ci_lower,
        ci_upper,
        pvalue,
        n_obs: n,
        scores: all_scores,
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct DoubleMLResult {
    #[pyo3(get)]
    pub ate: f64,
    #[pyo3(get)]
    pub se: f64,
    #[pyo3(get)]
    pub ci_lower: f64,
    #[pyo3(get)]
    pub ci_upper: f64,
    #[pyo3(get)]
    pub pvalue: f64,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub scores: Vec<f64>,
}

#[pymethods]
impl DoubleMLResult {
    fn __repr__(&self) -> String {
        format!(
            "DoubleMLResult(ATE={:.4}, SE={:.4}, p={:.4})",
            self.ate, self.se, self.pvalue
        )
    }

    #[cfg(feature = "python")]
    fn is_significant(&self, alpha: f64) -> bool {
        self.pvalue < alpha
    }
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    treatment,
    outcome,
    time,
    event,
    config=None
))]
pub fn double_ml_survival(
    covariates: Vec<Vec<f64>>,
    treatment: Vec<i32>,
    outcome: Vec<f64>,
    time: Vec<f64>,
    event: Vec<i32>,
    config: Option<DoubleMLConfig>,
) -> PyResult<DoubleMLResult> {
    let config = match config {
        Some(config) => config,
        None => DoubleMLConfig::new(5, 1, None, 0.01, None)?,
    };

    let n = covariates.len();
    if n == 0 || treatment.len() != n || outcome.len() != n || time.len() != n || event.len() != n {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "All inputs must have the same non-zero length",
        ));
    }

    Ok(crate::causal::detach_gil(move || {
        let n_features = covariates[0].len();
        let mut x_flat = Vec::with_capacity(n * n_features);
        for row in &covariates {
            x_flat.extend_from_slice(&row[..n_features]);
        }
        drop(covariates);

        double_ml_survival_core(&x_flat, n, n_features, &treatment, &outcome, &config)
    }))
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct CATEResult {
    #[pyo3(get)]
    pub cate_estimates: Vec<f64>,
    #[pyo3(get)]
    pub cate_se: Vec<f64>,
    #[pyo3(get)]
    pub group_labels: Vec<String>,
    #[pyo3(get)]
    pub group_sizes: Vec<usize>,
}

#[pymethods]
impl CATEResult {
    fn __repr__(&self) -> String {
        format!("CATEResult(n_groups={})", self.group_labels.len())
    }
}

#[pyfunction]
#[pyo3(signature = (
    covariates,
    treatment,
    outcome,
    time,
    event,
    group_variable,
    config=None
))]
pub fn double_ml_cate(
    covariates: Vec<Vec<f64>>,
    treatment: Vec<i32>,
    outcome: Vec<f64>,
    time: Vec<f64>,
    event: Vec<i32>,
    group_variable: Vec<i32>,
    config: Option<DoubleMLConfig>,
) -> PyResult<CATEResult> {
    let config = match config {
        Some(config) => config,
        None => DoubleMLConfig::new(5, 1, None, 0.01, None)?,
    };

    let n = covariates.len();
    if n == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Inputs must not be empty",
        ));
    }

    let _ = (&time, &event);

    Ok(crate::causal::detach_gil(move || {
        let n_features = covariates[0].len();
        let mut groups: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (i, &g) in group_variable.iter().enumerate() {
            groups.entry(g).or_default().push(i);
        }

        let eligible_groups: Vec<(i32, Vec<usize>)> = groups
            .into_iter()
            .filter(|(_, idx)| idx.len() >= 10)
            .collect();

        let eval_group = |(group, indices): &(i32, Vec<usize>)| {
            let m = indices.len();
            let mut gx = Vec::with_capacity(m * n_features);
            let mut gt = Vec::with_capacity(m);
            let mut go = Vec::with_capacity(m);
            for &i in indices {
                gx.extend_from_slice(&covariates[i][..n_features]);
                gt.push(treatment[i]);
                go.push(outcome[i]);
            }
            let res = double_ml_survival_core(&gx, m, n_features, &gt, &go, &config);
            (res.ate, res.se, format!("group_{}", group), m)
        };
        let group_results: Vec<(f64, f64, String, usize)> =
            if eligible_groups.len() > 1 && n * n_features.max(1) >= 2048 {
                eligible_groups.par_iter().map(eval_group).collect()
            } else {
                eligible_groups.iter().map(eval_group).collect()
            };

        let mut cate_estimates = Vec::with_capacity(group_results.len());
        let mut cate_se = Vec::with_capacity(group_results.len());
        let mut group_labels = Vec::with_capacity(group_results.len());
        let mut group_sizes = Vec::with_capacity(group_results.len());

        for (est, se, label, sz) in group_results {
            cate_estimates.push(est);
            cate_se.push(se);
            group_labels.push(label);
            group_sizes.push(sz);
        }

        CATEResult {
            cate_estimates,
            cate_se,
            group_labels,
            group_sizes,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_validation() {
        let result = DoubleMLConfig::new(1, 1, None, 0.01, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_create_folds() {
        let mut rng = crate::internal::rng::Rng::new();
        rng.seed(42);
        let folds = create_folds(100, 5, &mut rng);
        assert_eq!(folds.len(), 5);
        let total: usize = folds.iter().map(|f| f.len()).sum();
        assert_eq!(total, 100);
    }

    #[test]
    fn test_double_ml_survival_basic() {
        let covariates = vec![
            vec![1.0, 0.5],
            vec![0.0, 1.0],
            vec![1.5, 0.3],
            vec![0.2, 0.8],
            vec![1.1, 0.6],
            vec![0.3, 1.2],
            vec![0.9, 0.4],
            vec![0.5, 0.9],
            vec![1.3, 0.7],
            vec![0.1, 1.1],
        ];
        let treatment = vec![1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
        let outcome = vec![2.0, 1.0, 2.5, 1.5, 3.0, 0.5, 2.2, 1.3, 2.8, 0.8];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let event = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];

        let config = DoubleMLConfig::new(2, 1, None, 0.01, Some(42)).unwrap();
        let result =
            double_ml_survival(covariates, treatment, outcome, time, event, Some(config)).unwrap();

        assert!(result.ate.is_finite());
        assert!(result.se >= 0.0);
        assert!(result.pvalue >= 0.0 && result.pvalue <= 1.0);
        assert!(result.ci_lower <= result.ate);
        assert!(result.ci_upper >= result.ate);
        assert_eq!(result.n_obs, 10);
        assert!(!result.scores.is_empty());
    }

    #[test]
    fn test_double_ml_survival_empty_input() {
        let result = double_ml_survival(vec![], vec![], vec![], vec![], vec![], None);
        assert!(result.is_err());
    }

    #[test]
    fn test_double_ml_survival_dimension_mismatch() {
        let covariates = vec![vec![1.0], vec![2.0]];
        let treatment = vec![1, 0, 1];
        let outcome = vec![1.0, 2.0];
        let time = vec![1.0, 2.0];
        let event = vec![1, 0];
        let result = double_ml_survival(covariates, treatment, outcome, time, event, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_double_ml_multiple_reps() {
        let covariates = vec![
            vec![1.0],
            vec![2.0],
            vec![3.0],
            vec![4.0],
            vec![5.0],
            vec![6.0],
            vec![7.0],
            vec![8.0],
            vec![9.0],
            vec![10.0],
        ];
        let treatment = vec![1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
        let outcome = vec![2.0, 1.0, 2.5, 1.5, 3.0, 0.5, 2.2, 1.3, 2.8, 0.8];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let event = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];

        let config = DoubleMLConfig::new(2, 3, None, 0.01, Some(42)).unwrap();
        let result =
            double_ml_survival(covariates, treatment, outcome, time, event, Some(config)).unwrap();

        assert_eq!(result.scores.len(), 30);
    }

    #[test]
    fn test_double_ml_cate_basic() {
        let n = 40;
        let covariates: Vec<Vec<f64>> = (0..n).map(|i| vec![i as f64 / n as f64]).collect();
        let treatment: Vec<i32> = (0..n).map(|i| i % 2).collect();
        let outcome: Vec<f64> = (0..n).map(|i| 1.0 + 0.5 * (i % 2) as f64).collect();
        let time: Vec<f64> = (0..n).map(|i| (i + 1) as f64).collect();
        let event: Vec<i32> = (0..n).map(|i| if i % 3 == 0 { 0 } else { 1 }).collect();
        let group_variable: Vec<i32> = (0..n).map(|i| if i < n / 2 { 0 } else { 1 }).collect();

        let result = double_ml_cate(
            covariates,
            treatment,
            outcome,
            time,
            event,
            group_variable,
            None,
        )
        .unwrap();

        assert!(!result.group_labels.is_empty());
        assert_eq!(result.cate_estimates.len(), result.group_labels.len());
        assert_eq!(result.cate_se.len(), result.group_labels.len());
        assert_eq!(result.group_sizes.len(), result.group_labels.len());
    }

    #[test]
    fn test_create_folds_odd_n() {
        let mut rng = crate::internal::rng::Rng::new();
        rng.seed(123);
        let folds = create_folds(7, 3, &mut rng);
        assert_eq!(folds.len(), 3);
        let total: usize = folds.iter().map(|f| f.len()).sum();
        assert_eq!(total, 7);

        let mut all_indices: Vec<usize> = folds.into_iter().flatten().collect();
        all_indices.sort();
        assert_eq!(all_indices, (0..7).collect::<Vec<_>>());
    }
}
