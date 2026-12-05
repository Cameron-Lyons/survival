mod bindings;
mod brier;
mod curves;
mod fitting;
mod log_curves;
mod prediction;
mod scaling;
mod types;

pub use bindings::coxph_fit;
pub use types::{
    Basehaz, CoxNewData, CoxPHFit, CoxPrediction, CoxSurvfitCurve, CoxTermsPrediction, CoxphData,
    CoxphOptions, PredictReference, SurvfitOptions,
};

#[cfg(feature = "python")]
pub(crate) use bindings::newdata_from_python;
#[cfg(test)]
pub(crate) use fitting::linear_predictor_concordance;
pub(crate) use fitting::{FittedCox, centre_offset_by_stratum, fit_cox_engine, nocenter_columns};
pub(crate) use prediction::{default_assign, validate_assign};
pub(crate) use scaling::{
    RiskPredictors, predictor_origin_scales, predictor_origins, predictor_scales,
};
pub(crate) use types::SortedRows;

#[cfg(test)]
mod input_tests;
#[cfg(test)]
mod prediction_rows_tests;
#[cfg(test)]
mod tests;
