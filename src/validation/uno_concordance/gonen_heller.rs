#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", str, get_all, from_py_object)]
pub struct GonenHellerResult {
    pub cpe: f64,
    pub n_pairs: usize,
    pub n_ties: usize,
    pub variance: f64,
    pub std_error: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
}

impl fmt::Display for GonenHellerResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GonenHellerResult(cpe={:.4}, se={:.4}, ci=[{:.4}, {:.4}])",
            self.cpe, self.std_error, self.ci_lower, self.ci_upper
        )
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl GonenHellerResult {
    #[new]
    fn new(
        cpe: f64,
        n_pairs: usize,
        n_ties: usize,
        variance: f64,
        std_error: f64,
        ci_lower: f64,
        ci_upper: f64,
    ) -> Self {
        Self {
            cpe,
            n_pairs,
            n_ties,
            variance,
            std_error,
            ci_lower,
            ci_upper,
        }
    }
}

pub(crate) fn gonen_heller_core(linear_predictor: &[f64]) -> GonenHellerResult {
    let n = linear_predictor.len();

    if n < 2 {
        return GonenHellerResult {
            cpe: 0.5,
            n_pairs: 0,
            n_ties: 0,
            variance: 0.0,
            std_error: 0.0,
            ci_lower: 0.5,
            ci_upper: 0.5,
        };
    }

    // Sort linear predictors ascending so:
    // 1. Ties (|diff| < 1e-10) are contiguous at the start of each row's window.
    // 2. Far pairs (diff > 37.0) have exp(-diff) < 1e-16 => contribution == 1.0, deriv == 0.0 in O(1).
    // 3. Near pairs (diff <= 37.0) compute exp(lp_a - lp_b) via precomputed per-block
    //    exponentials (zero exp() calls inside the inner loop!).
    let mut sorted_lp: Vec<f64> = linear_predictor.to_vec();
    sorted_lp.sort_unstable_by(f64::total_cmp);

    const BLOCK_WIDTH: f64 = 32.0;
    const FAR_CUTOFF: f64 = 37.0;
    const TIE_EPS: f64 = 1e-10;
    let exp_neg_block = (-BLOCK_WIDTH).exp();
    let exp_neg_2block = (-2.0 * BLOCK_WIDTH).exp();

    let mut block_id: Vec<i64> = Vec::with_capacity(n);
    let mut e_pos: Vec<f64> = Vec::with_capacity(n);
    let mut e_neg: Vec<f64> = Vec::with_capacity(n);
    for &lp in &sorted_lp {
        let b = (lp / BLOCK_WIDTH).floor();
        let rem = lp - b * BLOCK_WIDTH;
        block_id.push(b as i64);
        e_pos.push(rem.exp());
        e_neg.push((-rem).exp());
    }

    let exp_pair = |lo: usize, hi: usize| -> f64 {
        match block_id[hi] - block_id[lo] {
            0 => e_pos[lo] * e_neg[hi],
            1 => (e_pos[lo] * exp_neg_block) * e_neg[hi],
            2 => (e_pos[lo] * exp_neg_2block) * e_neg[hi],
            _ => (sorted_lp[lo] - sorted_lp[hi]).exp(),
        }
    };

    // Compute per-sorted-index totals and influence: for sorted a < b, lp[a] <= lp[b],
    // so diff = lp[a] - lp[b] <= 0 => influence[a] -= deriv, influence[b] += deriv.
    let eval_row = |a: usize| -> (f64, usize, usize, f64) {
        let lp_a = sorted_lp[a];
        let after_ties = (a + 1) + sorted_lp[a + 1..].partition_point(|&v| v - lp_a < TIE_EPS);
        let far_start =
            after_ties + sorted_lp[after_ties..].partition_point(|&v| v - lp_a <= FAR_CUTOFF);

        let mut row_sum = (n - far_start) as f64;
        let mut neg_deriv_a = 0.0;
        for b in after_ties..far_start {
            let contrib = 1.0 / (1.0 + exp_pair(a, b));
            row_sum += contrib;
            neg_deriv_a += contrib * (1.0 - contrib);
        }

        let before_ties = sorted_lp[..a].partition_point(|&v| lp_a - v >= TIE_EPS);
        let near_start = sorted_lp[..before_ties].partition_point(|&v| lp_a - v > FAR_CUTOFF);
        let mut pos_deriv_a = 0.0;
        for b in near_start..before_ties {
            let contrib = 1.0 / (1.0 + exp_pair(b, a));
            pos_deriv_a += contrib * (1.0 - contrib);
        }

        let inf = pos_deriv_a - neg_deriv_a;
        (row_sum, n - after_ties, after_ties - (a + 1), inf * inf)
    };

    let merge = |a: (f64, usize, usize, f64), b: (f64, usize, usize, f64)| {
        (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3)
    };
    let (total_sum, total_pairs, total_ties, var_numer) = if n >= 256 {
        (0..n)
            .into_par_iter()
            .map(eval_row)
            .reduce(|| (0.0, 0, 0, 0.0), merge)
    } else {
        (0..n).map(eval_row).fold((0.0, 0, 0, 0.0), merge)
    };

    let cpe = if total_pairs > 0 {
        total_sum / total_pairs as f64
    } else {
        0.5
    };

    let variance = if total_pairs > 0 {
        let pairs_f = total_pairs as f64;
        var_numer / (pairs_f * pairs_f * n as f64)
    } else {
        0.0
    };

    let std_error = variance.sqrt();
    let (ci_lower, ci_upper) = clamped_normal_ci_95(cpe, std_error, 0.0, 1.0);

    GonenHellerResult {
        cpe,
        n_pairs: total_pairs,
        n_ties: total_ties,
        variance,
        std_error,
        ci_lower,
        ci_upper,
    }
}

#[pyfunction]
pub fn gonen_heller_concordance(linear_predictor: Vec<f64>) -> PyResult<GonenHellerResult> {
    if linear_predictor.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "linear_predictor must not be empty",
        ));
    }
    validate_no_nan(&linear_predictor, "linear_predictor")?;
    validate_finite(&linear_predictor, "linear_predictor")?;

    Ok(gonen_heller_core(&linear_predictor))
}
