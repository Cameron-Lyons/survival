use crate::ml::{
    Activation, DeepSurvConfig, GBSurvLoss, GradientBoostSurvivalConfig, SurvivalForestConfig,
    SurvivalForestInput,
};

pub(super) fn deep_config() -> DeepSurvConfig {
    DeepSurvConfig {
        hidden_layers: vec![2],
        activation: Activation::Tanh,
        dropout_rate: 0.0,
        learning_rate: 0.01,
        batch_size: 6,
        n_epochs: 1,
        l2_reg: 0.0,
        seed: Some(42),
        early_stopping_patience: None,
        validation_fraction: 0.0,
    }
}

pub(super) fn boost_config() -> GradientBoostSurvivalConfig {
    GradientBoostSurvivalConfig {
        n_estimators: 2,
        learning_rate: 0.1,
        max_depth: 2,
        min_samples_split: 2,
        min_samples_leaf: 1,
        subsample: 1.0,
        max_features: None,
        loss: GBSurvLoss::CoxPH,
        dropout_rate: 0.0,
        seed: Some(42),
    }
}

pub(super) fn forest_config() -> SurvivalForestConfig {
    SurvivalForestConfig {
        n_trees: 2,
        max_depth: Some(2),
        min_node_size: 1,
        sample_fraction: 1.0,
        seed: Some(42),
        oob_error: false,
        ..SurvivalForestConfig::default()
    }
}

pub(super) fn training_input() -> SurvivalForestInput {
    SurvivalForestInput {
        x: vec![1.0, 0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0, 1.5, 0.5],
        n_obs: 6,
        n_vars: 2,
        time: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        status: vec![1, 1, 0, 1, 0, 1],
    }
}
