use crate::internal::rng::Rng;
use burn::tensor::{Device, Tensor};

/// Releases the Python GIL while executing `f` when compiled with the `python`
/// feature and invoked on a thread currently holding the GIL. Preserves all
/// pure-Rust and PyO3 function signatures untouched.
#[inline]
pub(crate) fn detach_gil<T: Send, F: FnOnce() -> T + Send>(f: F) -> T {
    #[cfg(feature = "python")]
    {
        // SAFETY: `Py_IsInitialized` is safe to call from any thread without holding
        // the GIL; `PyGILState_Check` is only invoked once the interpreter is known
        // to be initialized and performs a read-only check for the current thread.
        if unsafe { pyo3::ffi::Py_IsInitialized() != 0 && pyo3::ffi::PyGILState_Check() != 0 } {
            let mut f = Some(f);
            if let Some(res) = pyo3::Python::try_attach(|py| {
                let f = f.take().expect("detach_gil closure called once");
                py.detach(f)
            }) {
                return res;
            }
            return f.take().expect("detach_gil closure fallback")();
        }
    }
    f()
}

#[allow(deprecated)]
pub(crate) fn training_device() -> Device {
    Device::ndarray().autodiff()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TrainValidationSplit {
    pub train_indices: Vec<usize>,
    pub val_indices: Vec<usize>,
}

#[derive(Debug, Clone)]
pub(crate) struct EarlyStopping<T> {
    best_metric: f64,
    best_state: Option<T>,
    patience: Option<usize>,
    epochs_without_improvement: usize,
}

impl<T> EarlyStopping<T> {
    pub(crate) fn new(patience: Option<usize>) -> Self {
        Self {
            best_metric: f64::INFINITY,
            best_state: None,
            patience,
            epochs_without_improvement: 0,
        }
    }

    pub(crate) fn record<F>(&mut self, metric: f64, build_state: F)
    where
        F: FnOnce() -> T,
    {
        if metric < self.best_metric {
            self.best_metric = metric;
            self.epochs_without_improvement = 0;
            self.best_state = Some(build_state());
        } else {
            self.epochs_without_improvement += 1;
        }
    }

    pub(crate) fn should_stop(&self) -> bool {
        self.patience
            .is_some_and(|patience| self.epochs_without_improvement >= patience)
    }

    pub(crate) fn into_best_state(self) -> Option<T> {
        self.best_state
    }
}

#[inline]
pub(crate) fn shuffle_indices(indices: &mut [usize], rng: &mut Rng) {
    for i in (1..indices.len()).rev() {
        let j = rng.usize(0..=i);
        indices.swap(i, j);
    }
}

pub(crate) fn train_validation_split_indices(
    n_obs: usize,
    validation_fraction: f64,
    rng: &mut Rng,
) -> TrainValidationSplit {
    let mut shuffled_indices: Vec<usize> = (0..n_obs).collect();
    shuffle_indices(&mut shuffled_indices, rng);

    let n_val = ((n_obs as f64) * validation_fraction)
        .floor()
        .clamp(0.0, n_obs as f64) as usize;
    let n_train = n_obs.saturating_sub(n_val);

    TrainValidationSplit {
        train_indices: shuffled_indices[..n_train].to_vec(),
        val_indices: shuffled_indices[n_train..].to_vec(),
    }
}

pub(crate) fn shuffled_epoch_indices(train_indices: &[usize], rng: &mut Rng) -> Vec<usize> {
    let mut epoch_indices = train_indices.to_vec();
    shuffle_indices(&mut epoch_indices, rng);
    epoch_indices
}

pub(crate) fn gelu<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let sqrt_2 = (2.0_f32).sqrt();
    let cdf = (x.clone() / sqrt_2).erf().add_scalar(1.0) * 0.5;
    x * cdf
}

pub(crate) fn layer_norm(x: Tensor<2>, gamma: Tensor<1>, beta: Tensor<1>, eps: f32) -> Tensor<2> {
    let [_batch, hidden] = x.dims();
    let mean = x.clone().mean_dim(1);
    let var = x.clone().var(1);
    let x_norm = (x - mean) / (var + eps).sqrt();
    let gamma_expanded: Tensor<2> = gamma.reshape([1, hidden]);
    let beta_expanded: Tensor<2> = beta.reshape([1, hidden]);
    x_norm * gamma_expanded + beta_expanded
}

#[inline]
pub(crate) fn gelu_cpu(x: f64) -> f64 {
    x * crate::internal::statistical::normal_cdf(x)
}

#[cfg(test)]
#[inline]
pub(crate) fn layer_norm_cpu(x: &[f64], gamma: &[f32], beta: &[f32], eps: f32) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    layer_norm_cpu_into(x, gamma, beta, eps, &mut out);
    out
}

#[inline]
pub(crate) fn layer_norm_cpu_into(
    x: &[f64],
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
    out: &mut Vec<f64>,
) {
    out.clear();
    let n = x.len();
    if n == 0 {
        return;
    }
    let inv_n = 1.0 / n as f64;
    let mean: f64 = x.iter().sum::<f64>() * inv_n;
    let var: f64 = x.iter().map(|&xi| (xi - mean).powi(2)).sum::<f64>() * inv_n;
    let inv_std = 1.0 / (var + eps as f64).sqrt();

    out.reserve(n);
    for (i, &xi) in x.iter().enumerate() {
        let g = gamma.get(i).map_or(1.0, |&v| v as f64);
        let b = beta.get(i).map_or(0.0, |&v| v as f64);
        out.push((xi - mean) * inv_std * g + b);
    }
}

pub(crate) fn tensor_to_vec_f32(t: Tensor<2>) -> Vec<f32> {
    let [rows, cols] = t.dims();
    let data = t.into_data();
    data.try_into_vec()
        .unwrap_or_else(|_| vec![0.0; rows * cols])
}

pub(crate) fn param_to_vec_f32<const D: usize>(param: &burn::module::Param<Tensor<D>>) -> Vec<f32> {
    param
        .val()
        .without_autodiff()
        .into_data()
        .try_into_vec()
        .unwrap_or_default()
}

pub(crate) fn linear_weight_and_bias_f32(layer: &burn::nn::Linear) -> (Vec<f32>, Vec<f32>) {
    (
        tensor_to_vec_f32(layer.weight.val().without_autodiff()),
        layer.bias.as_ref().map_or_else(Vec::new, param_to_vec_f32),
    )
}

#[cfg(test)]
#[inline]
pub(crate) fn linear_forward(
    x: &[f64],
    w: &[f32],
    b: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> Vec<f64> {
    let mut result = Vec::with_capacity(out_dim);
    linear_forward_into(x, w, b, in_dim, out_dim, &mut result);
    result
}

#[inline]
pub(crate) fn linear_forward_into(
    x: &[f64],
    w: &[f32],
    b: &[f32],
    in_dim: usize,
    out_dim: usize,
    out: &mut Vec<f64>,
) {
    out.clear();
    out.reserve(out_dim);
    let k_len = in_dim.min(x.len());
    let x_slice = &x[..k_len];
    let chunks = k_len / 4;
    let rem_start = chunks * 4;
    for j in 0..out_dim {
        let mut s0 = b.get(j).map_or(0.0, |&v| v as f64);
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut s3 = 0.0;
        let row_start = j * in_dim;
        let w_row = &w[row_start..row_start + k_len];
        for c in 0..chunks {
            let k = c * 4;
            s0 += x_slice[k] * w_row[k] as f64;
            s1 += x_slice[k + 1] * w_row[k + 1] as f64;
            s2 += x_slice[k + 2] * w_row[k + 2] as f64;
            s3 += x_slice[k + 3] * w_row[k + 3] as f64;
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        for k in rem_start..k_len {
            sum += x_slice[k] * w_row[k] as f64;
        }
        out.push(sum);
    }
}

#[inline]
pub(crate) fn relu_vec(x: &mut [f64]) {
    for v in x.iter_mut() {
        *v = v.max(0.0);
    }
}

pub(crate) fn compute_duration_bins(times: &[f64], num_durations: usize) -> (Vec<usize>, Vec<f64>) {
    let n = times.len();
    let mut sorted_indices: Vec<usize> = (0..n).collect();
    sorted_indices.sort_by(|&a, &b| times[a].total_cmp(&times[b]));

    let mut cuts = Vec::with_capacity(num_durations + 1);
    cuts.push(0.0);

    for i in 1..num_durations {
        let idx = (i * n / num_durations).min(n - 1);
        cuts.push(times[sorted_indices[idx]]);
    }
    cuts.push(times[sorted_indices[n - 1]] * 1.001);

    let duration_bins: Vec<usize> = times
        .iter()
        .map(
            |&t| match cuts[1..].binary_search_by(|cut| cut.total_cmp(&t)) {
                Ok(idx) => (idx + 1).min(num_durations - 1),
                Err(idx) => idx.min(num_durations - 1),
            },
        )
        .collect();

    (duration_bins, cuts)
}

pub(crate) fn compute_baseline_hazard(
    time: &[f64],
    status: &[i32],
    risk_scores: &[f64],
    unique_times: &[f64],
) -> Vec<f64> {
    let n = time.len();

    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

    let exp_risks: Vec<f64> = risk_scores
        .iter()
        .map(|&r| r.clamp(-700.0, 700.0).exp())
        .collect();

    let mut risk_sum = exp_risks.iter().sum::<f64>();
    let mut baseline_hazard = Vec::with_capacity(unique_times.len());
    let mut cum_haz = 0.0;

    let mut time_idx = 0;

    for &ut in unique_times {
        while time_idx < n && time[indices[time_idx]] <= ut {
            let idx = indices[time_idx];
            if status[idx] == 1 && risk_sum > 0.0 {
                cum_haz += 1.0 / risk_sum;
            }
            risk_sum -= exp_risks[idx];
            time_idx += 1;
        }
        baseline_hazard.push(cum_haz);
    }

    baseline_hazard
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_forward() {
        let x = vec![1.0, 2.0];
        let w = vec![0.5f32, 0.5, 0.25, 0.25];
        let b = vec![0.1f32, 0.2];
        let result = linear_forward(&x, &w, &b, 2, 2);
        assert!((result[0] - 1.6).abs() < 1e-6);
        assert!((result[1] - 0.95).abs() < 1e-6);
    }

    #[test]
    fn test_relu_vec() {
        let mut x = vec![-1.0, 0.0, 1.0, -0.5, 2.0];
        relu_vec(&mut x);
        assert_eq!(x, vec![0.0, 0.0, 1.0, 0.0, 2.0]);
    }

    #[test]
    fn test_compute_duration_bins() {
        let times = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let (bins, cuts) = compute_duration_bins(&times, 5);

        assert_eq!(bins.len(), 10);
        assert_eq!(cuts.len(), 6);

        for &bin in &bins {
            assert!(bin < 5);
        }
    }

    #[test]
    fn test_train_validation_split_is_reproducible() {
        let mut rng_a = Rng::with_seed(42);
        let mut rng_b = Rng::with_seed(42);

        let split_a = train_validation_split_indices(10, 0.2, &mut rng_a);
        let split_b = train_validation_split_indices(10, 0.2, &mut rng_b);

        assert_eq!(split_a, split_b);
        assert_eq!(split_a.train_indices.len(), 8);
        assert_eq!(split_a.val_indices.len(), 2);
    }

    #[test]
    fn test_early_stopping_tracks_best_metric() {
        let mut early_stopping = EarlyStopping::new(Some(2));
        early_stopping.record(3.0, || 30);
        early_stopping.record(2.0, || 20);
        early_stopping.record(2.5, || 25);
        early_stopping.record(2.6, || 26);

        assert!(early_stopping.should_stop());
        assert_eq!(early_stopping.into_best_state(), Some(20));
    }
}
