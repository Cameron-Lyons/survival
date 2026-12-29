use burn::{
    module::Module,
    nn::{Dropout, DropoutConfig, Linear, LinearConfig},
    optim::{AdamConfig, GradientsParams},
    prelude::*,
    tensor::activation::relu,
};
use pyo3::prelude::*;
use rayon::prelude::*;

use super::config_validation::{ensure_open_unit_interval, ensure_positive_usize};
#[cfg(test)]
use super::utils::layer_norm_cpu;
use super::utils::{
    EarlyStopping, compute_duration_bins, detach_gil, gelu, gelu_cpu, layer_norm,
    layer_norm_cpu_into, linear_forward_into, linear_weight_and_bias_f32, param_to_vec_f32,
    relu_vec, shuffled_epoch_indices, tensor_to_vec_f32, train_validation_split_indices,
};

include!("common.rs");
include!("network.rs");
include!("loss.rs");
include!("weights.rs");
include!("api.rs");
include!("tests.rs");
