use pyo3::prelude::*;
use rayon::prelude::*;

#[cfg(any(test, feature = "python"))]
use crate::constants::TIME_EPSILON;
use crate::constants::{Z_SCORE_90, Z_SCORE_95, Z_SCORE_99, clamped_normal_ci_bounds, same_time};
use crate::internal::validation::{validate_finite, validate_no_nan, validate_non_negative};
use pyo3::exceptions::PyValueError;

type StateProbabilityCube = Vec<Vec<Vec<f64>>>;

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum VarianceEstimator {
    Greenwood,
    Aalen,
    Bootstrap,
}

#[cfg(feature = "python")]
#[pymethods]
impl VarianceEstimator {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "greenwood" => Ok(VarianceEstimator::Greenwood),
            "aalen" => Ok(VarianceEstimator::Aalen),
            "bootstrap" => Ok(VarianceEstimator::Bootstrap),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown variance estimator. Use 'greenwood', 'aalen', or 'bootstrap'",
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum TransitionType {
    Standard,
    MarkovIllnessDeath,
    Progressive,
    Custom,
}

#[cfg(feature = "python")]
#[pymethods]
impl TransitionType {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "standard" => Ok(TransitionType::Standard),
            "markov" | "illness_death" | "illnessdeath" => Ok(TransitionType::MarkovIllnessDeath),
            "progressive" => Ok(TransitionType::Progressive),
            "custom" => Ok(TransitionType::Custom),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown transition type",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct AalenJohansenExtendedConfig {
    #[pyo3(get, set)]
    pub variance_estimator: VarianceEstimator,
    #[pyo3(get, set)]
    pub transition_type: TransitionType,
    #[pyo3(get, set)]
    pub n_bootstrap: usize,
    #[pyo3(get, set)]
    pub confidence_level: f64,
    #[pyo3(get, set)]
    pub compute_sojourn: bool,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl AalenJohansenExtendedConfig {
    #[new]
    #[pyo3(signature = (
        variance_estimator=VarianceEstimator::Greenwood,
        transition_type=TransitionType::Standard,
        n_bootstrap=200,
        confidence_level=0.95,
        compute_sojourn=true,
        seed=None
    ))]
    pub fn new(
        variance_estimator: VarianceEstimator,
        transition_type: TransitionType,
        n_bootstrap: usize,
        confidence_level: f64,
        compute_sojourn: bool,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if !confidence_level.is_finite() || !(0.0..1.0).contains(&confidence_level) {
            return Err(PyValueError::new_err(
                "confidence_level must be between 0 and 1",
            ));
        }
        if variance_estimator == VarianceEstimator::Bootstrap && n_bootstrap == 0 {
            return Err(PyValueError::new_err(
                "n_bootstrap must be positive when using bootstrap variance",
            ));
        }

        Ok(AalenJohansenExtendedConfig {
            variance_estimator,
            transition_type,
            n_bootstrap,
            confidence_level,
            compute_sojourn,
            seed,
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct TransitionMatrix {
    #[pyo3(get)]
    pub time: f64,
    #[pyo3(get)]
    pub matrix: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub n_at_risk: Vec<usize>,
    #[pyo3(get)]
    pub n_transitions: Vec<Vec<usize>>,
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct AalenJohansenExtendedResult {
    #[pyo3(get)]
    pub time: Vec<f64>,
    #[pyo3(get)]
    pub state_probs: Vec<Vec<Vec<f64>>>,
    #[pyo3(get)]
    pub variance: Vec<Vec<Vec<f64>>>,
    #[pyo3(get)]
    pub ci_lower: Vec<Vec<Vec<f64>>>,
    #[pyo3(get)]
    pub ci_upper: Vec<Vec<Vec<f64>>>,
    #[pyo3(get)]
    pub transition_matrices: Vec<TransitionMatrix>,
    #[pyo3(get)]
    pub cumulative_incidence: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub expected_sojourn: Option<Vec<f64>>,
    #[pyo3(get)]
    pub n_states: usize,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub n_events: usize,
}

#[pymethods]
impl AalenJohansenExtendedResult {
    fn __repr__(&self) -> String {
        format!(
            "AalenJohansenExtendedResult(n_states={}, n_times={}, n_obs={})",
            self.n_states,
            self.time.len(),
            self.n_obs
        )
    }

    #[cfg(any(test, feature = "python"))]
    fn get_cif(&self, to_state: usize) -> PyResult<Vec<f64>> {
        if to_state >= self.n_states {
            return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                "to_state out of range",
            ));
        }
        Ok(self.cumulative_incidence[to_state].clone())
    }

    #[cfg(feature = "python")]
    fn get_state_prob(&self, from_state: usize, to_state: usize) -> PyResult<Vec<f64>> {
        if from_state >= self.n_states || to_state >= self.n_states {
            return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                "state index out of range",
            ));
        }
        Ok(self
            .state_probs
            .iter()
            .map(|mat| mat[from_state][to_state])
            .collect())
    }

    #[cfg(feature = "python")]
    fn interpolate_at(&self, query_time: f64) -> Vec<Vec<f64>> {
        if self.time.is_empty() {
            return vec![vec![0.0; self.n_states]; self.n_states];
        }

        let idx = self
            .time
            .iter()
            .position(|&t| t > query_time + TIME_EPSILON)
            .unwrap_or(self.time.len())
            .saturating_sub(1);

        self.state_probs[idx].clone()
    }
}

fn compute_transition_matrix(
    from_state: &[usize],
    to_state: &[usize],
    time: &[f64],
    n_states: usize,
    event_time: f64,
) -> (Vec<Vec<f64>>, Vec<usize>, Vec<Vec<usize>>) {
    let mut transitions = vec![vec![0usize; n_states]; n_states];
    let mut n_at_risk = vec![0usize; n_states];

    for (i, &t) in time.iter().enumerate() {
        if same_time(t, event_time) {
            let from = from_state[i];
            let to = to_state[i];
            if from < n_states && to < n_states {
                transitions[from][to] += 1;
            }
        }
    }

    for &fs in from_state {
        if fs < n_states {
            n_at_risk[fs] += 1;
        }
    }

    let mut matrix = vec![vec![0.0; n_states]; n_states];

    for from in 0..n_states {
        if n_at_risk[from] > 0 {
            for to in 0..n_states {
                if from == to {
                    let out_transitions: usize = (0..n_states)
                        .filter(|&k| k != from)
                        .map(|k| transitions[from][k])
                        .sum();
                    matrix[from][to] = 1.0 - (out_transitions as f64 / n_at_risk[from] as f64);
                } else {
                    matrix[from][to] = transitions[from][to] as f64 / n_at_risk[from] as f64;
                }
            }
        } else {
            matrix[from][from] = 1.0;
        }
    }

    (matrix, n_at_risk, transitions)
}

fn matrix_multiply(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut result = vec![vec![0.0; n]; n];

    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                result[i][j] += a[i][k] * b[k][j];
            }
        }
    }

    result
}

fn identity_matrix(n: usize) -> Vec<Vec<f64>> {
    let mut mat = vec![vec![0.0; n]; n];
    for (i, row) in mat.iter_mut().enumerate().take(n) {
        row[i] = 1.0;
    }
    mat
}

fn compute_greenwood_variance(
    state_probs: &[Vec<Vec<f64>>],
    transition_matrices: &[TransitionMatrix],
    n_states: usize,
) -> Vec<Vec<Vec<f64>>> {
    let n_times = state_probs.len();
    let mut variance = vec![vec![vec![0.0; n_states]; n_states]; n_times];

    for t in 0..n_times {
        let p = &state_probs[t];

        for i in 0..n_states {
            for (j, variance_ij) in variance[t][i].iter_mut().enumerate().take(n_states) {
                let mut var_ij = 0.0;

                for tm in transition_matrices.iter().take(t + 1) {
                    for (k, &p_ik) in p[i].iter().enumerate().take(n_states) {
                        if tm.n_at_risk[k] > 1 {
                            let n_k = tm.n_at_risk[k] as f64;
                            let p_kj = tm.matrix[k][j];
                            var_ij += p_ik * p_ik * p_kj * (1.0 - p_kj) / (n_k - 1.0);
                        }
                    }
                }

                *variance_ij = var_ij.max(0.0);
            }
        }
    }

    variance
}

fn compute_aalen_variance(
    state_probs: &[Vec<Vec<f64>>],
    transition_matrices: &[TransitionMatrix],
    n_states: usize,
) -> Vec<Vec<Vec<f64>>> {
    let n_times = state_probs.len();
    let mut variance = vec![vec![vec![0.0; n_states]; n_states]; n_times];

    for t in 0..n_times {
        let p = &state_probs[t];

        for i in 0..n_states {
            for (j, variance_ij) in variance[t][i].iter_mut().enumerate().take(n_states) {
                let mut var_ij = 0.0;

                for tm in transition_matrices.iter().take(t + 1) {
                    for (k, &p_ik) in p[i].iter().enumerate().take(n_states) {
                        if tm.n_at_risk[k] > 0 {
                            let n_k = tm.n_at_risk[k] as f64;
                            let n_kj = tm.n_transitions[k][j] as f64;
                            if n_k > 0.0 {
                                var_ij += p_ik * p_ik * n_kj * (n_k - n_kj) / (n_k * n_k * n_k);
                            }
                        }
                    }
                }

                *variance_ij = var_ij.max(0.0);
            }
        }
    }

    variance
}

#[allow(clippy::too_many_arguments)]
fn compute_bootstrap_variance(
    from_state: &[usize],
    to_state: &[usize],
    time: &[f64],
    n_states: usize,
    unique_times: &[f64],
    n_bootstrap: usize,
    seed: u64,
) -> Vec<Vec<Vec<f64>>> {
    let n = from_state.len();
    let n_times = unique_times.len();

    let bootstrap_results: Vec<Vec<Vec<Vec<f64>>>> = (0..n_bootstrap)
        .into_par_iter()
        .map(|b| {
            let mut rng = crate::internal::rng::Rng::with_seed(seed + b as u64);

            let indices: Vec<usize> = (0..n).map(|_| rng.usize(0..n)).collect();

            let boot_from: Vec<usize> = indices.iter().map(|&i| from_state[i]).collect();
            let boot_to: Vec<usize> = indices.iter().map(|&i| to_state[i]).collect();
            let boot_time: Vec<f64> = indices.iter().map(|&i| time[i]).collect();

            let mut p_current = identity_matrix(n_states);
            let mut probs = Vec::with_capacity(n_times);

            for &ut in unique_times {
                let (trans_mat, _, _) =
                    compute_transition_matrix(&boot_from, &boot_to, &boot_time, n_states, ut);
                p_current = matrix_multiply(&p_current, &trans_mat);
                probs.push(p_current.clone());
            }

            probs
        })
        .collect();

    let mut variance = vec![vec![vec![0.0; n_states]; n_states]; n_times];

    for t in 0..n_times {
        for i in 0..n_states {
            for j in 0..n_states {
                let values: Vec<f64> = bootstrap_results.iter().map(|r| r[t][i][j]).collect();
                let mean = values.iter().sum::<f64>() / n_bootstrap as f64;
                let var = values.iter().map(|&v| (v - mean).powi(2)).sum::<f64>()
                    / (n_bootstrap - 1).max(1) as f64;
                variance[t][i][j] = var;
            }
        }
    }

    variance
}

fn compute_expected_sojourn(
    time: &[f64],
    state_probs: &[Vec<Vec<f64>>],
    n_states: usize,
) -> Vec<f64> {
    let n_times = time.len();
    let mut sojourn = vec![0.0; n_states];

    if n_times < 2 {
        return sojourn;
    }

    for state in 0..n_states {
        let mut total = 0.0;

        for t in 1..n_times {
            let dt = time[t] - time[t - 1];
            let p_state = state_probs[t - 1][0][state];
            total += dt * p_state;
        }

        sojourn[state] = total;
    }

    sojourn
}

fn unique_transition_times(time: &[f64]) -> Vec<f64> {
    let mut unique_times = time.to_vec();
    unique_times.sort_by(|a, b| a.total_cmp(b));
    unique_times.dedup_by(|a, b| same_time(*a, *b));
    unique_times
}

fn validate_survfitaj_config(config: &AalenJohansenExtendedConfig) -> PyResult<()> {
    if !config.confidence_level.is_finite() || !(0.0..1.0).contains(&config.confidence_level) {
        return Err(PyValueError::new_err(
            "confidence_level must be between 0 and 1",
        ));
    }
    if config.variance_estimator == VarianceEstimator::Bootstrap && config.n_bootstrap == 0 {
        return Err(PyValueError::new_err(
            "n_bootstrap must be positive when using bootstrap variance",
        ));
    }
    Ok(())
}

fn validate_survfitaj_inputs(
    from_state: &[usize],
    to_state: &[usize],
    time: &[f64],
    weights: Option<&[f64]>,
) -> PyResult<()> {
    let n = from_state.len();
    if to_state.len() != n || time.len() != n {
        return Err(PyValueError::new_err(
            "from_state, to_state, and time must have equal length",
        ));
    }

    validate_no_nan(time, "time")?;
    validate_finite(time, "time")?;
    validate_non_negative(time, "time")?;

    if let Some(weights) = weights {
        if weights.len() != n {
            return Err(PyValueError::new_err("weights must have length n_obs"));
        }
        validate_no_nan(weights, "weights")?;
        validate_finite(weights, "weights")?;
        validate_non_negative(weights, "weights")?;
    }

    Ok(())
}

#[pyfunction]
#[pyo3(signature = (from_state, to_state, time, config, weights=None))]
pub fn survfitaj_extended(
    from_state: Vec<usize>,
    to_state: Vec<usize>,
    time: Vec<f64>,
    config: &AalenJohansenExtendedConfig,
    weights: Option<Vec<f64>>,
) -> PyResult<AalenJohansenExtendedResult> {
    let n = from_state.len();
    validate_survfitaj_config(config)?;
    validate_survfitaj_inputs(&from_state, &to_state, &time, weights.as_deref())?;

    let n_states = from_state
        .iter()
        .chain(to_state.iter())
        .max()
        .map(|&m| m + 1)
        .unwrap_or(2);

    let unique_times = unique_transition_times(&time);

    let mut transition_matrices = Vec::with_capacity(unique_times.len());
    let mut p_current = identity_matrix(n_states);
    let mut state_probs = Vec::with_capacity(unique_times.len());

    for &ut in &unique_times {
        let (trans_mat, n_at_risk, n_transitions) =
            compute_transition_matrix(&from_state, &to_state, &time, n_states, ut);

        transition_matrices.push(TransitionMatrix {
            time: ut,
            matrix: trans_mat.clone(),
            n_at_risk,
            n_transitions,
        });

        p_current = matrix_multiply(&p_current, &trans_mat);
        state_probs.push(p_current.clone());
    }

    let variance = match config.variance_estimator {
        VarianceEstimator::Greenwood => {
            compute_greenwood_variance(&state_probs, &transition_matrices, n_states)
        }
        VarianceEstimator::Aalen => {
            compute_aalen_variance(&state_probs, &transition_matrices, n_states)
        }
        VarianceEstimator::Bootstrap => {
            let seed = config.seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED);
            compute_bootstrap_variance(
                &from_state,
                &to_state,
                &time,
                n_states,
                &unique_times,
                config.n_bootstrap,
                seed,
            )
        }
    };

    let z = match config.confidence_level {
        c if c >= 0.99 => Z_SCORE_99,
        c if c >= 0.95 => Z_SCORE_95,
        c if c >= 0.90 => Z_SCORE_90,
        _ => Z_SCORE_95,
    };

    let (ci_lower, ci_upper): (StateProbabilityCube, StateProbabilityCube) = variance
        .iter()
        .zip(state_probs.iter())
        .map(|(var, probs)| {
            let row_intervals: Vec<(Vec<f64>, Vec<f64>)> = var
                .iter()
                .zip(probs.iter())
                .map(|(var_row, prob_row)| {
                    let std_errors: Vec<f64> = var_row.iter().map(|&v| v.sqrt()).collect();
                    clamped_normal_ci_bounds(prob_row, &std_errors, z, 0.0, 1.0)
                })
                .collect();
            row_intervals.into_iter().unzip()
        })
        .unzip();

    let cumulative_incidence: Vec<Vec<f64>> = (0..n_states)
        .map(|j| state_probs.iter().map(|p| p[0][j]).collect())
        .collect();

    let expected_sojourn = if config.compute_sojourn {
        Some(compute_expected_sojourn(
            &unique_times,
            &state_probs,
            n_states,
        ))
    } else {
        None
    };

    let n_events = to_state
        .iter()
        .zip(from_state.iter())
        .filter(|(to, from)| **to != **from)
        .count();

    Ok(AalenJohansenExtendedResult {
        time: unique_times,
        state_probs,
        variance,
        ci_lower,
        ci_upper,
        transition_matrices,
        cumulative_incidence,
        expected_sojourn,
        n_states,
        n_obs: n,
        n_events,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config() {
        let config = AalenJohansenExtendedConfig::new(
            VarianceEstimator::Greenwood,
            TransitionType::Standard,
            200,
            0.95,
            true,
            None,
        )
        .unwrap();
        assert_eq!(config.n_bootstrap, 200);
    }

    #[test]
    fn test_config_validation() {
        assert!(
            AalenJohansenExtendedConfig::new(
                VarianceEstimator::Greenwood,
                TransitionType::Standard,
                200,
                1.5,
                true,
                None
            )
            .is_err()
        );
        assert!(
            AalenJohansenExtendedConfig::new(
                VarianceEstimator::Greenwood,
                TransitionType::Standard,
                200,
                f64::NAN,
                true,
                None
            )
            .is_err()
        );
    }

    #[test]
    fn test_identity_matrix() {
        let id = identity_matrix(3);
        assert_eq!(id[0][0], 1.0);
        assert_eq!(id[0][1], 0.0);
        assert_eq!(id[1][1], 1.0);
    }

    #[test]
    fn test_matrix_multiply() {
        let a = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let b = vec![vec![5.0, 6.0], vec![7.0, 8.0]];
        let c = matrix_multiply(&a, &b);

        assert!((c[0][0] - 19.0).abs() < 1e-10);
        assert!((c[0][1] - 22.0).abs() < 1e-10);
        assert!((c[1][0] - 43.0).abs() < 1e-10);
        assert!((c[1][1] - 50.0).abs() < 1e-10);
    }

    #[test]
    fn test_survfitaj_basic() {
        let from_state = vec![0, 0, 0, 1, 1];
        let to_state = vec![1, 2, 0, 2, 1];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];

        let config = AalenJohansenExtendedConfig::new(
            VarianceEstimator::Greenwood,
            TransitionType::Standard,
            10,
            0.95,
            true,
            None,
        )
        .unwrap();

        let result = survfitaj_extended(from_state, to_state, time, &config, None).unwrap();

        assert!(result.n_states >= 3);
        assert_eq!(result.time.len(), 5);
        assert!(!result.state_probs.is_empty());
    }

    #[test]
    fn test_survfitaj_weighted_inputs_preserve_current_outputs() {
        let from_state = vec![0, 0, 0, 1, 1];
        let to_state = vec![1, 2, 0, 2, 1];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let config = AalenJohansenExtendedConfig::new(
            VarianceEstimator::Greenwood,
            TransitionType::Standard,
            10,
            0.95,
            true,
            None,
        )
        .unwrap();

        let unweighted = survfitaj_extended(
            from_state.clone(),
            to_state.clone(),
            time.clone(),
            &config,
            None,
        )
        .unwrap();
        let weighted = survfitaj_extended(
            from_state,
            to_state,
            time,
            &config,
            Some(vec![2.0, 0.5, 1.5, 3.0, 0.25]),
        )
        .unwrap();

        assert_eq!(weighted.time, unweighted.time);
        assert_eq!(weighted.state_probs, unweighted.state_probs);
        assert_eq!(weighted.variance, unweighted.variance);
        assert_eq!(weighted.ci_lower, unweighted.ci_lower);
        assert_eq!(weighted.ci_upper, unweighted.ci_upper);
        assert_eq!(
            weighted.cumulative_incidence,
            unweighted.cumulative_incidence
        );
        assert_eq!(weighted.expected_sojourn, unweighted.expected_sojourn);
        assert_eq!(
            weighted.transition_matrices.len(),
            unweighted.transition_matrices.len()
        );
        for (weighted_transition, unweighted_transition) in weighted
            .transition_matrices
            .iter()
            .zip(unweighted.transition_matrices.iter())
        {
            assert_eq!(weighted_transition.time, unweighted_transition.time);
            assert_eq!(weighted_transition.matrix, unweighted_transition.matrix);
            assert_eq!(
                weighted_transition.n_at_risk,
                unweighted_transition.n_at_risk
            );
            assert_eq!(
                weighted_transition.n_transitions,
                unweighted_transition.n_transitions
            );
        }
    }

    #[test]
    fn test_cif() {
        let from_state = vec![0, 0, 0, 0, 0];
        let to_state = vec![1, 1, 2, 0, 2];
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];

        let config = AalenJohansenExtendedConfig::new(
            VarianceEstimator::Aalen,
            TransitionType::Standard,
            10,
            0.95,
            false,
            None,
        )
        .unwrap();

        let result = survfitaj_extended(from_state, to_state, time, &config, None).unwrap();

        let cif_1 = result.get_cif(1).unwrap();
        assert_eq!(cif_1.len(), result.time.len());
    }

    #[test]
    fn test_survfitaj_groups_near_tied_transition_times() {
        let from_state = vec![0, 0, 0];
        let to_state = vec![1, 2, 0];
        let time = vec![1.0, 1.0 + TIME_EPSILON / 2.0, 2.0];
        let config = AalenJohansenExtendedConfig::new(
            VarianceEstimator::Greenwood,
            TransitionType::Standard,
            10,
            0.95,
            false,
            None,
        )
        .unwrap();

        let result = survfitaj_extended(from_state, to_state, time, &config, None).unwrap();

        assert_eq!(result.time.len(), 2);
        assert!((result.time[0] - 1.0).abs() < TIME_EPSILON);
        assert_eq!(result.transition_matrices[0].n_transitions[0][1], 1);
        assert_eq!(result.transition_matrices[0].n_transitions[0][2], 1);
        assert!((result.transition_matrices[0].matrix[0][0] - 1.0 / 3.0).abs() < 1e-12);
        assert!((result.transition_matrices[0].matrix[0][1] - 1.0 / 3.0).abs() < 1e-12);
        assert!((result.transition_matrices[0].matrix[0][2] - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_survfitaj_rejects_malformed_public_inputs() {
        let config = AalenJohansenExtendedConfig::new(
            VarianceEstimator::Greenwood,
            TransitionType::Standard,
            10,
            0.95,
            false,
            None,
        )
        .unwrap();

        let err = survfitaj_extended(vec![0], vec![1, 2], vec![1.0], &config, None).unwrap_err();
        assert!(
            err.to_string()
                .contains("from_state, to_state, and time must have equal length")
        );

        let err = survfitaj_extended(
            vec![0, 0],
            vec![1, 2],
            vec![1.0, f64::INFINITY],
            &config,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("time contains non-finite"));

        let err = survfitaj_extended(
            vec![0, 0],
            vec![1, 2],
            vec![1.0, 2.0],
            &config,
            Some(vec![1.0]),
        )
        .unwrap_err();
        assert!(err.to_string().contains("weights must have length n_obs"));

        let err = survfitaj_extended(
            vec![0, 0],
            vec![1, 2],
            vec![1.0, 2.0],
            &config,
            Some(vec![1.0, -1.0]),
        )
        .unwrap_err();
        assert!(err.to_string().contains("weights contains negative value"));

        let invalid_config = AalenJohansenExtendedConfig {
            variance_estimator: VarianceEstimator::Bootstrap,
            transition_type: TransitionType::Standard,
            n_bootstrap: 0,
            confidence_level: 0.95,
            compute_sojourn: false,
            seed: None,
        };
        let err = survfitaj_extended(
            vec![0, 0],
            vec![1, 2],
            vec![1.0, 2.0],
            &invalid_config,
            None,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("n_bootstrap must be positive when using bootstrap variance")
        );
    }
}
