pub(crate) mod active_learning;
pub(crate) mod adversarial_robustness;
pub(crate) mod attention_cox;
pub(crate) mod config_validation;
pub(crate) mod contrastive;
pub(crate) mod cox_time;
pub(crate) mod deep_pamm;
pub(crate) mod deep_surv_net;
pub(crate) mod deephit_net;
pub(crate) mod differential_privacy;
pub(crate) mod distributionally_robust;
pub(crate) mod dynamic_deephit_net;
pub(crate) mod dysurv;
pub(crate) mod ensemble_surv;
pub(crate) mod federated_learning;
pub(crate) mod forest;
pub(crate) mod galee_net;
pub(crate) mod gpu_acceleration;
pub(crate) mod gradient_boost;
pub(crate) mod graph_surv;
pub(crate) mod input_validation;
pub(crate) mod knowledge_distillation;
pub(crate) mod multimodal_surv;
pub(crate) mod neural_mtlr;
pub(crate) mod neural_ode_surv;
pub(crate) mod recurrent_surv;
pub(crate) mod state_space_surv;
pub(crate) mod streaming_survival;
pub(crate) mod survival_transformer;
pub(crate) mod survtrace_net;
pub(crate) mod temporal_fusion;
pub(crate) mod tracer_net;
pub(crate) mod transfer_learning;
pub(crate) mod utils;

#[cfg(test)]
mod config_tests;
#[cfg(test)]
mod dimension_tests;
#[cfg(test)]
mod input_value_tests;
#[cfg(test)]
mod test_support;

pub use active_learning::{
    ActiveLearningConfig, ActiveLearningResult, AdaptiveDesignResult, LogrankPowerResult,
    LogrankSampleSizeResult, QBCResult, active_learning_selection, group_sequential_analysis,
    power_logrank, query_by_committee, sample_size_logrank,
};
pub use adversarial_robustness::{
    AdversarialAttackConfig, AdversarialAttackResult, AdversarialDefenseConfig, AdversarialExample,
    AttackType, DefenseType, RobustSurvivalModel, RobustnessEvaluation,
    adversarial_training_survival, evaluate_robustness, generate_adversarial_examples,
};
pub use attention_cox::{AttentionCoxConfig, AttentionCoxModel, fit_attention_cox};
pub use contrastive::{
    ContrastiveSurv, ContrastiveSurvConfig, ContrastiveSurvResult, SurvivalLossType,
    contrastive_surv,
};
pub use cox_time::{CoxTimeConfig, CoxTimeModel, fit_cox_time};
pub use deep_pamm::{DeepPAMMConfig, DeepPAMMModel, fit_deep_pamm};
pub use deep_surv_net::{Activation, DeepSurv, DeepSurvConfig, deep_surv};
pub use deephit_net::{DeepHit, DeepHitConfig, deephit};
pub use differential_privacy::{
    DPConfig, DPCoxResult, DPHistogramResult, DPSurvivalResult, LocalDPResult, dp_cox_regression,
    dp_histogram, dp_kaplan_meier, local_dp_mean,
};
pub use distributionally_robust::{
    DROSurvivalConfig, DROSurvivalResult, RobustnessAnalysis, UncertaintySet, dro_survival,
    robustness_analysis,
};
pub use dynamic_deephit_net::{
    DynamicDeepHit, DynamicDeepHitConfig, TemporalType, dynamic_deephit,
};
pub use dysurv::{
    DySurvConfig, DySurvModel, DynamicRiskResult, dynamic_risk_prediction, fit_dysurv,
};
pub use ensemble_surv::{
    BlendingResult, ComponentwiseBoostingConfig, ComponentwiseBoostingResult, StackingConfig,
    StackingResult, SuperLearnerConfig, SuperLearnerResult, blending_survival,
    componentwise_boosting, stacking_survival, super_learner_survival,
};
pub use federated_learning::{
    FederatedConfig, FederatedSurvivalResult, PrivacyAccountant, SecureAggregationResult,
    federated_cox, secure_aggregate,
};
pub use forest::{
    SplitRule, SurvivalForest, SurvivalForestConfig, SurvivalForestInput, survival_forest,
};
pub use galee_net::{GALEE, GALEEConfig, GALEEResult, UnimodalConstraint, galee};
pub use gpu_acceleration::{
    BatchPredictionResult, ComputeBackend, DeviceInfo, GPUConfig, ParallelCoxResult,
    batch_predict_survival, benchmark_compute_backend, get_available_devices, is_gpu_available,
    parallel_cox_regression, parallel_matrix_operations,
};
pub use gradient_boost::{
    GBSurvLoss, GradientBoostSurvival, GradientBoostSurvivalConfig, gradient_boost_survival,
};
pub use graph_surv::{GraphSurvConfig, GraphSurvModel, fit_graph_surv};
pub use knowledge_distillation::{
    DistillationConfig, DistillationResult, DistilledSurvivalModel, PruningResult,
    distill_survival_model, prune_survival_model,
};
pub use multimodal_surv::{
    FusionStrategy, MultimodalSurvConfig, MultimodalSurvModel, fit_multimodal_surv,
};
pub use neural_mtlr::{NeuralMTLRConfig, NeuralMTLRModel, fit_neural_mtlr};
pub use neural_ode_surv::{NeuralODESurvConfig, NeuralODESurvModel, fit_neural_ode_surv};
pub use recurrent_surv::{
    LongitudinalSurvConfig, LongitudinalSurvModel, RecurrentSurvConfig, RecurrentSurvModel,
    fit_longitudinal_surv, fit_recurrent_surv,
};
pub use state_space_surv::{MambaSurvConfig, MambaSurvModel, fit_mamba_surv};
pub use streaming_survival::{
    ConceptDriftDetector, StreamingCoxConfig, StreamingCoxModel, StreamingKaplanMeier,
};
pub use survival_transformer::{
    SurvivalTransformerConfig, SurvivalTransformerModel, fit_survival_transformer,
};
pub use survtrace_net::{SurvTrace, SurvTraceActivation, SurvTraceConfig, survtrace};
pub use temporal_fusion::{TFTConfig, TemporalFusionTransformer, fit_temporal_fusion_transformer};
pub use tracer_net::{Tracer, TracerConfig, tracer};
pub use transfer_learning::{
    DomainAdaptationResult, PretrainedSurvivalModel, TransferLearningConfig, TransferStrategy,
    TransferredModel, compute_domain_distance, pretrain_survival_model, transfer_survival_model,
};
