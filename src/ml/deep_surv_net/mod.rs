use burn::{
    module::Module,
    nn::{Dropout, DropoutConfig, Linear, LinearConfig},
    optim::{AdamConfig, GradientsParams},
    prelude::*,
    tensor::activation::{relu, tanh},
};
use pyo3::prelude::*;
use rayon::prelude::*;

use super::config_validation::{
    ensure_matrix_capacity, ensure_nonnegative_f32, ensure_open_unit_interval, ensure_positive_f32,
    ensure_positive_usize, ensure_vec_capacity,
};
use super::input_validation::{
    validate_deep_training_values, validate_prediction_input, validate_training_shape,
};
use super::utils::{
    EarlyStopping, compute_baseline_hazard, detach_gil, linear_weight_and_bias_f32,
    shuffled_epoch_indices, tensor_to_vec_f32, train_validation_split_indices,
};

include!("common.rs");
include!("network.rs");
include!("training.rs");
include!("api.rs");
include!("tests.rs");
