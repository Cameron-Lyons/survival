#[cfg(any(test, feature = "python"))]
use ndarray::{ArrayView1, ArrayView2};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::internal::cox_risk::{
    CoxRiskSetData, CoxRiskSetFirstOrderData, CoxRiskSetFirstOrderScratch, CoxRiskSetScratch,
    cox_risk_shift, precompute_cox_risk_set_cumsum_into,
    precompute_cox_risk_set_first_order_cumsum_into,
};
use crate::internal::matrix::{
    standardize_or_borrow_row_major_matrix, standardize_row_major_matrix,
};
use crate::internal::statistical::soft_threshold;
use crate::{SurvivalError, SurvivalResult};

include!("types.rs");
include!("core.rs");
include!("api.rs");
include!("tests.rs");
