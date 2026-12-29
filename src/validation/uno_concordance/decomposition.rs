#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", str, get_all, from_py_object)]
pub struct CIndexDecompositionResult {
    pub c_index: f64,
    pub c_index_ee: f64,
    pub c_index_ec: f64,
    pub alpha: f64,
    pub n_event_event_pairs: usize,
    pub n_event_censored_pairs: usize,
    pub concordant_ee: f64,
    pub concordant_ec: f64,
    pub discordant_ee: f64,
    pub discordant_ec: f64,
    pub tied_ee: f64,
    pub tied_ec: f64,
}

impl fmt::Display for CIndexDecompositionResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CIndexDecomposition(C={:.4}, C_ee={:.4}, C_ec={:.4}, alpha={:.4})",
            self.c_index, self.c_index_ee, self.c_index_ec, self.alpha
        )
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl CIndexDecompositionResult {
    #[new]
    fn new(
        c_index: f64,
        c_index_ee: f64,
        c_index_ec: f64,
        alpha: f64,
        n_event_event_pairs: usize,
        n_event_censored_pairs: usize,
        concordant_ee: f64,
        concordant_ec: f64,
        discordant_ee: f64,
        discordant_ec: f64,
        tied_ee: f64,
        tied_ec: f64,
    ) -> Self {
        Self {
            c_index,
            c_index_ee,
            c_index_ec,
            alpha,
            n_event_event_pairs,
            n_event_censored_pairs,
            concordant_ee,
            concordant_ec,
            discordant_ee,
            discordant_ec,
            tied_ee,
            tied_ec,
        }
    }
}

pub(crate) fn c_index_decomposition_core(
    time: &[f64],
    status: &[i32],
    risk_score: &[f64],
    tau: Option<f64>,
) -> CIndexDecompositionResult {
    let n = time.len();

    if n == 0 {
        return CIndexDecompositionResult {
            c_index: 0.5,
            c_index_ee: 0.5,
            c_index_ec: 0.5,
            alpha: 0.5,
            n_event_event_pairs: 0,
            n_event_censored_pairs: 0,
            concordant_ee: 0.0,
            concordant_ec: 0.0,
            discordant_ee: 0.0,
            discordant_ec: 0.0,
            tied_ee: 0.0,
            tied_ec: 0.0,
        };
    }

    let tau_val = tau.unwrap_or_else(|| time.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let (subjects_asc, event_weights) = uno_sorted_subjects_and_weights(time, status, tau_val);
    let (n_ranks, risk_ranks) = uno_dense_risk_ranks(risk_score);

    // O(n log n) Fenwick sweep separating later event-event (ee) vs event-censored (ec) subjects.
    let mut later_ee = FenwickTree::new(n_ranks);
    let mut at_rank_ee = vec![0.0; n_ranks];
    let mut later_ec = FenwickTree::new(n_ranks);
    let mut at_rank_ec = vec![0.0; n_ranks];

    let mut concordant_ee = 0.0;
    let mut concordant_ec = 0.0;
    let mut discordant_ee = 0.0;
    let mut discordant_ec = 0.0;
    let mut tied_ee = 0.0;
    let mut tied_ec = 0.0;
    let mut n_ee_pairs = 0usize;
    let mut n_ec_pairs = 0usize;

    let mut subj_rev = n;
    for &(ev_t, ev_idx) in subjects_asc.iter().rev() {
        let weight = event_weights[ev_idx];
        if weight == 0.0 {
            continue;
        }
        while subj_rev > 0 && after_event_time(subjects_asc[subj_rev - 1].0, ev_t) {
            subj_rev -= 1;
            let (st, s_idx) = subjects_asc[subj_rev];
            let sr = risk_ranks[s_idx];
            if status[s_idx] == 1 && at_or_before_tau(st, tau_val) {
                later_ee.update(sr, 1.0);
                at_rank_ee[sr] += 1.0;
            } else {
                later_ec.update(sr, 1.0);
                at_rank_ec[sr] += 1.0;
            }
        }
        let er = risk_ranks[ev_idx];
        let (low_ee, tie_ee, high_ee) = uno_rank_counts_fast(&later_ee, &at_rank_ee, er);
        n_ee_pairs += (low_ee + tie_ee + high_ee) as usize;
        concordant_ee += weight * low_ee;
        discordant_ee += weight * high_ee;
        tied_ee += weight * tie_ee;

        let (low_ec, tie_ec, high_ec) = uno_rank_counts_fast(&later_ec, &at_rank_ec, er);
        n_ec_pairs += (low_ec + tie_ec + high_ec) as usize;
        concordant_ec += weight * low_ec;
        discordant_ec += weight * high_ec;
        tied_ec += weight * tie_ec;
    }

    let total_ee = concordant_ee + discordant_ee + tied_ee;
    let total_ec = concordant_ec + discordant_ec + tied_ec;
    let total_pairs = total_ee + total_ec;

    let c_index_ee = if total_ee > 0.0 {
        (concordant_ee + 0.5 * tied_ee) / total_ee
    } else {
        0.5
    };

    let c_index_ec = if total_ec > 0.0 {
        (concordant_ec + 0.5 * tied_ec) / total_ec
    } else {
        0.5
    };

    let c_index = if total_pairs > 0.0 {
        (concordant_ee + concordant_ec + 0.5 * (tied_ee + tied_ec)) / total_pairs
    } else {
        0.5
    };

    let correctly_ordered_ee = concordant_ee + 0.5 * tied_ee;
    let correctly_ordered_ec = concordant_ec + 0.5 * tied_ec;
    let total_correctly_ordered = correctly_ordered_ee + correctly_ordered_ec;

    let alpha = if total_correctly_ordered > 0.0 {
        correctly_ordered_ee / total_correctly_ordered
    } else {
        0.5
    };

    CIndexDecompositionResult {
        c_index,
        c_index_ee,
        c_index_ec,
        alpha,
        n_event_event_pairs: n_ee_pairs,
        n_event_censored_pairs: n_ec_pairs,
        concordant_ee,
        concordant_ec,
        discordant_ee,
        discordant_ec,
        tied_ee,
        tied_ec,
    }
}

#[pyfunction]
#[pyo3(signature = (time, status, risk_score, tau=None))]
pub fn c_index_decomposition(
    time: Vec<f64>,
    status: Vec<i32>,
    risk_score: Vec<f64>,
    tau: Option<f64>,
) -> PyResult<CIndexDecompositionResult> {
    if time.len() != status.len() || time.len() != risk_score.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "time, status, and risk_score must have the same length",
        ));
    }
    validate_uno_time_status(&time, &status)?;
    validate_uno_risk_score(&risk_score, "risk_score")?;
    validate_uno_tau(tau)?;

    Ok(c_index_decomposition_core(&time, &status, &risk_score, tau))
}
