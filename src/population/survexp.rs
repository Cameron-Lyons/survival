use super::ratetable::RateTable;
use super::survexp_fit::survexp_fit;
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatMatrix, FloatVec, IntVec};
use crate::internal::step::sort_unique;
use crate::internal::validation::{validate_finite, validate_length, validate_non_negative};
use ndarray::Array2;
use pyo3::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurvexpMethod {
    Ederer,
    Hakulinen,
    Conditional,
    IndividualH,
    IndividualS,
}

impl SurvexpMethod {
    pub fn parse(value: &str) -> SurvivalResult<Self> {
        match value {
            "ederer" => Ok(Self::Ederer),
            "hakulinen" => Ok(Self::Hakulinen),
            "conditional" => Ok(Self::Conditional),
            "individual.h" => Ok(Self::IndividualH),
            "individual.s" => Ok(Self::IndividualS),
            _ => Err(SurvivalError::invalid_input(
                "method must be 'ederer', 'hakulinen', 'conditional', 'individual.h' or 'individual.s'",
            )),
        }
    }

    pub fn default_for(cohort: bool, conditional: bool, has_response: bool) -> Self {
        if !cohort {
            Self::IndividualS
        } else if conditional {
            Self::Conditional
        } else if has_response {
            Self::Hakulinen
        } else {
            Self::Ederer
        }
    }

    fn is_individual(self) -> bool {
        matches!(self, Self::IndividualH | Self::IndividualS)
    }

    fn name(self) -> &'static str {
        match self {
            Self::Ederer => "ederer",
            Self::Hakulinen => "hakulinen",
            Self::Conditional => "conditional",
            Self::IndividualH => "individual.h",
            Self::IndividualS => "individual.s",
        }
    }
}

pub struct SurvexpInput<'a> {
    pub positions: &'a Array2<f64>,
    pub y: Option<&'a [f64]>,
    pub group: Option<&'a [usize]>,
    pub times: Option<&'a [f64]>,
    pub method: Option<SurvexpMethod>,
    pub cohort: bool,
    pub conditional: bool,
    pub scale: f64,
}

#[doc = " Expected survival curves (`ntime x ngroup`) or, for the individual"]
#[doc = " methods, one value per subject in `surv[i][0]` with empty `time` and"]
#[doc = " `n_risk`."]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct SurvExpResult {
    #[pyo3(get)]
    pub time: Vec<f64>,
    #[pyo3(get)]
    pub surv: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub n_risk: Vec<Vec<f64>>,
    #[doc = " R's label: `Ederer` without a response, `conditional` when the"]
    #[doc = " `conditional` argument was set, `cohort` otherwise; the individual"]
    #[doc = " methods report their own name."]
    #[pyo3(get)]
    pub method: String,
}

#[cfg(feature = "python")]
#[pymethods]
impl SurvExpResult {
    #[doc = " Pickle and copy support (see `internal::pickle`)."]
    #[cfg(feature = "python")]
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<crate::internal::pickle::Reduced<'py>> {
        crate::internal::pickle::reduce(py, self)
    }

    #[doc = " Independent writable NumPy snapshots; curve matrices are time by group."]
    fn to_arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use numpy::IntoPyArray;
        let output = pyo3::types::PyDict::new(py);
        output.set_item("time", self.time.clone().into_pyarray(py))?;
        for (name, values) in [("surv", &self.surv), ("n_risk", &self.n_risk)] {
            output.set_item(
                name,
                FloatMatrix::from_rows(values.clone())?
                    .into_inner()
                    .into_pyarray(py),
            )?;
        }
        output.set_item("method", &self.method)?;
        Ok(output)
    }
}

pub fn survexp(ratetable: &RateTable, input: SurvexpInput<'_>) -> SurvivalResult<SurvExpResult> {
    let n = input.positions.nrows();
    if n == 0 {
        return Err(SurvivalError::invalid_input("Data set has 0 rows"));
    }
    if input.scale.is_nan() || input.scale <= 0.0 || !input.scale.is_finite() {
        return Err(SurvivalError::invalid_input("scale must be a value > 0"));
    }
    if let Some(times) = input.times {
        validate_finite(times, "times")?;
        if times.iter().any(|&t| t < 0.0) {
            return Err(SurvivalError::invalid_input("Invalid time point requested"));
        }
        if times.windows(2).any(|w| w[1] < w[0]) {
            return Err(SurvivalError::invalid_input(
                "Times must be in increasing order",
            ));
        }
    }
    if let Some(y) = input.y {
        validate_length(n, y.len(), "y")?;
        validate_finite(y, "y")?;
        validate_non_negative(y, "y")?;
    }
    let method = input.method.unwrap_or_else(|| {
        SurvexpMethod::default_for(input.cohort, input.conditional, input.y.is_some())
    });
    if input.y.is_none() && method != SurvexpMethod::Ederer {
        return Err(SurvivalError::invalid_input(
            "a response is required in the formula unless method='ederer'",
        ));
    }
    let group = match input.group {
        Some(group) => {
            validate_length(n, group.len(), "group")?;
            group.to_vec()
        }
        None => vec![0; n],
    };

    if method.is_individual() {
        let y = input.y.ok_or_else(|| {
            SurvivalError::invalid_input(
                "for individual survival an observation time must be given",
            )
        })?;
        let max_y = y.iter().copied().fold(0.0, f64::max);
        let ids: Vec<usize> = (0..n).collect();
        let fit = survexp_fit(&ids, input.positions, Some(y), &[max_y], true, ratetable)?;
        let surv = fit
            .surv
            .row(0)
            .iter()
            .map(|&s| {
                if method == SurvexpMethod::IndividualS {
                    vec![s]
                } else {
                    vec![-s.ln()]
                }
            })
            .collect();
        return Ok(SurvExpResult {
            time: Vec::new(),
            surv,
            n_risk: Vec::new(),
            method: method.name().to_string(),
        });
    }

    let dedup_sorted = |values: &[f64]| {
        let mut unique = Vec::with_capacity(values.len());
        for &t in values {
            if unique.last() != Some(&t) {
                unique.push(t);
            }
        }
        unique
    };
    let (newtime, y) = match (input.y, input.times) {
        (None, None) => {
            return Err(SurvivalError::invalid_input(
                "either a times argument or a response is needed",
            ));
        }
        (None, Some(times)) => {
            let max_time = times.last().copied().unwrap_or(0.0).max(0.0);
            (dedup_sorted(times), vec![max_time; n])
        }
        (Some(y), None) => (sort_unique(y.iter().copied()), y.to_vec()),
        (Some(y), Some(times)) => {
            let max_time = times.last().copied().unwrap_or(0.0).max(0.0);
            let mut early: Vec<f64> = y.iter().copied().filter(|&t| t < max_time).collect();
            if early.is_empty() {
                (dedup_sorted(times), y.to_vec())
            } else {
                early.sort_unstable_by(f64::total_cmp);
                early.dedup();
                let mut merged = Vec::with_capacity(times.len() + early.len());
                let (mut i, mut j) = (0, 0);
                while i < times.len() && j < early.len() {
                    let val = if times[i] <= early[j] {
                        i += 1;
                        times[i - 1]
                    } else {
                        j += 1;
                        early[j - 1]
                    };
                    if merged.last() != Some(&val) {
                        merged.push(val);
                    }
                }
                for &v in times[i..].iter().chain(&early[j..]) {
                    if merged.last() != Some(&v) {
                        merged.push(v);
                    }
                }
                (merged, y.to_vec())
            }
        }
    };
    let fit = survexp_fit(
        &group,
        input.positions,
        Some(&y),
        &newtime,
        method == SurvexpMethod::Conditional,
        ratetable,
    )?;
    let n_groups = fit.surv.ncols();
    let sf = fit
        .surv
        .as_slice()
        .expect("survexp_fit output is row-major");
    let nf = fit.n.as_slice().expect("survexp_fit output is row-major");

    let (time, surv, n_risk) = match input.times {
        None => {
            let (surv, n_risk) = if n_groups == 1 {
                (
                    sf.iter().map(|&v| vec![v]).collect(),
                    nf.iter().map(|&v| vec![v as f64]).collect(),
                )
            } else {
                (
                    sf.chunks_exact(n_groups).map(<[f64]>::to_vec).collect(),
                    nf.chunks_exact(n_groups)
                        .map(|r| r.iter().map(|&v| v as f64).collect())
                        .collect(),
                )
            };
            (fit.times, surv, n_risk)
        }
        Some(times) => {
            let mut surv = Vec::with_capacity(times.len());
            let mut n_risk = Vec::with_capacity(times.len());
            let mut keep = 0;
            for &t in times {
                while keep < fit.times.len() && fit.times[keep] < t {
                    keep += 1;
                }
                if fit.times.get(keep) != Some(&t) {
                    return Err(SurvivalError::computation(
                        "requested time missing from fit",
                    ));
                }
                if n_groups == 1 {
                    surv.push(vec![sf[keep]]);
                    n_risk.push(vec![nf[keep] as f64]);
                } else {
                    let base = keep * n_groups;
                    surv.push(sf[base..base + n_groups].to_vec());
                    n_risk.push(
                        nf[base..base + n_groups]
                            .iter()
                            .map(|&v| v as f64)
                            .collect(),
                    );
                }
            }
            (times.to_vec(), surv, n_risk)
        }
    };
    debug_assert!(surv.iter().all(|row| row.len() == n_groups));
    let label = if input.y.is_none() {
        "Ederer"
    } else if input.conditional {
        "conditional"
    } else {
        "cohort"
    };
    let scaled_time = if input.scale == 1.0 {
        time
    } else {
        time.into_iter().map(|t| t / input.scale).collect()
    };
    Ok(SurvExpResult {
        time: scaled_time,
        surv,
        n_risk,
        method: label.to_string(),
    })
}

#[doc = " Python entry point of [`survexp`]: `positions` is `match_ratetable(...).r`,"]
#[doc = " `group` zero-based curve numbers, `method` one of R's choices or `None`."]
#[doc = " The kernel runs with the GIL released."]
#[cfg(feature = "python")]
#[pyfunction(name = "survexp")]
#[pyo3(signature = (ratetable, positions, y=None, group=None, times=None, method=None, cohort=true, conditional=false, scale=1.0))]
pub(crate) fn survexp_py(
    py: Python<'_>,
    ratetable: &RateTable,
    positions: FloatMatrix,
    y: Option<FloatVec>,
    group: Option<IntVec>,
    times: Option<FloatVec>,
    method: Option<&str>,
    cohort: bool,
    conditional: bool,
    scale: f64,
) -> PyResult<SurvExpResult> {
    let n = positions.nrow();
    let positions = positions.into_shape(n, ratetable.ndim(), "positions")?;
    let method = method.map(SurvexpMethod::parse).transpose()?;
    let group: Option<Vec<usize>> = group
        .map(|values| {
            values
                .iter()
                .map(|&v| {
                    usize::try_from(v).map_err(|_| {
                        SurvivalError::invalid_input("group codes must be nonnegative")
                    })
                })
                .collect::<SurvivalResult<Vec<usize>>>()
        })
        .transpose()?;
    let input = SurvexpInput {
        positions: &positions,
        y: y.as_deref(),
        group: group.as_deref(),
        times: times.as_deref(),
        method,
        cohort,
        conditional,
        scale,
    };
    Ok(py.detach(|| survexp(ratetable, input))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::population::ratetable::DimType;
    use crate::population::ratetable_data::survexp_us_table;

    fn table() -> RateTable {
        RateTable::try_new(
            vec![2],
            vec!["age".into()],
            vec![vec!["0".into(), "10".into()]],
            vec![Some(vec![0.0, 10.0])],
            vec![DimType::Continuous],
            vec![0.01, 0.03],
        )
        .unwrap()
    }

    fn input<'a>(
        positions: &'a Array2<f64>,
        y: Option<&'a [f64]>,
        times: Option<&'a [f64]>,
        method: Option<SurvexpMethod>,
    ) -> SurvexpInput<'a> {
        SurvexpInput {
            positions,
            y,
            group: None,
            times,
            method,
            cohort: true,
            conditional: false,
            scale: 1.0,
        }
    }

    #[test]
    fn ederer_follows_everyone_to_the_last_time() {
        let table = table();
        let positions = ndarray::arr2(&[[0.0], [5.0]]);
        let out = survexp(&table, input(&positions, None, Some(&[0.0, 10.0]), None)).unwrap();
        assert_eq!(out.method, "Ederer");
        assert_eq!(out.time, vec![0.0, 10.0]);
        assert_eq!(out.surv[0], vec![1.0]);
        let expected = ((-0.1f64).exp() + (-(0.05f64 + 0.15)).exp()) / 2.0;
        assert!((out.surv[1][0] - expected).abs() < 1e-12);
        assert_eq!(out.n_risk, vec![vec![2.0], vec![2.0]]);
    }

    #[test]
    fn requested_times_retain_duplicates_when_follow_up_adds_fit_rows() {
        let table = table();
        let positions = ndarray::arr2(&[[0.0], [5.0], [3.0], [8.0]]);
        let y = [1.25, 4.5, 10.0, 14.0];
        let group = [0, 1, 0, 1];
        let times = [-0.0, 0.0, 2.0, 2.0, 7.0, 10.0, 15.0, 15.0];
        let grid = [0.0, 1.25, 2.0, 4.5, 7.0, 10.0, 14.0, 15.0];

        for method in [
            SurvexpMethod::Ederer,
            SurvexpMethod::Hakulinen,
            SurvexpMethod::Conditional,
        ] {
            let expected = survexp_fit(
                &group,
                &positions,
                Some(&y),
                &grid,
                method == SurvexpMethod::Conditional,
                &table,
            )
            .unwrap();
            let mut args = input(&positions, Some(&y), Some(&times), Some(method));
            args.group = Some(&group);
            args.scale = 2.0;
            let actual = survexp(&table, args).unwrap();
            assert_eq!(actual.time, times.map(|t| t / 2.0));
            assert!(actual.time[0].is_sign_negative());
            assert!(actual.time[1].is_sign_positive());
            for (row, &time) in times.iter().enumerate() {
                let source = grid.iter().position(|&value| value == time).unwrap();
                assert_eq!(actual.surv[row], expected.surv.row(source).to_vec());
                assert_eq!(
                    actual.n_risk[row],
                    expected.n.row(source).map(|&value| value as f64).to_vec()
                );
            }
        }
    }

    #[test]
    fn dense_requested_grid_matches_constant_population_hazard() {
        let table = RateTable::try_new(
            vec![1],
            vec!["age".into()],
            vec![vec!["0".into()]],
            vec![Some(vec![0.0])],
            vec![DimType::Continuous],
            vec![1e-5],
        )
        .unwrap();
        let positions = ndarray::arr2(&[[0.0]]);
        let times: Vec<f64> = (0..8192).flat_map(|step| [step as f64 / 8.0; 2]).collect();
        let actual = survexp(&table, input(&positions, None, Some(&times), None)).unwrap();
        assert_eq!(actual.time, times);
        for (row, &time) in times.iter().enumerate() {
            assert!((actual.surv[row][0] - (-1e-5 * time).exp()).abs() < 1e-12);
            assert_eq!(actual.n_risk[row], [1.0]);
            if row % 2 == 1 {
                assert_eq!(actual.surv[row], actual.surv[row - 1]);
            }
        }
    }

    #[test]
    fn hakulinen_uses_observed_follow_up_and_requested_times() {
        let table = table();
        let positions = ndarray::arr2(&[[0.0], [0.0]]);
        let y = [5.0, 20.0];
        let out = survexp(
            &table,
            input(
                &positions,
                Some(&y),
                Some(&[0.0, 10.0]),
                Some(SurvexpMethod::Hakulinen),
            ),
        )
        .unwrap();
        assert_eq!(out.method, "cohort");
        assert_eq!(out.time, vec![0.0, 10.0]);
        assert_eq!(out.n_risk, vec![vec![2.0], vec![1.0]]);
        assert!((out.surv[1][0] - (-0.1f64).exp()).abs() < 1e-12);

        let default_times = survexp(&table, input(&positions, Some(&y), None, None)).unwrap();
        assert_eq!(default_times.time, vec![5.0, 20.0]);
        assert_eq!(default_times.n_risk, vec![vec![2.0], vec![1.0]]);
    }

    #[test]
    fn conditional_label_follows_the_argument_not_the_method() {
        let table = table();
        let positions = ndarray::arr2(&[[0.0]]);
        let y = [5.0];
        let mut args = input(
            &positions,
            Some(&y),
            Some(&[5.0]),
            Some(SurvexpMethod::Conditional),
        );
        assert_eq!(survexp(&table, args).unwrap().method, "cohort");
        args = input(&positions, Some(&y), Some(&[5.0]), None);
        args.conditional = true;
        let out = survexp(&table, args).unwrap();
        assert_eq!(out.method, "conditional");
        assert!((out.surv[0][0] - (-0.05f64).exp()).abs() < 1e-12);
    }

    #[test]
    fn individual_methods_return_one_value_per_subject() {
        let table = table();
        let positions = ndarray::arr2(&[[0.0], [5.0]]);
        let y = [10.0, 10.0];
        let mut args = input(&positions, Some(&y), None, None);
        args.cohort = false;
        let out = survexp(&table, args).unwrap();
        assert_eq!(out.method, "individual.s");
        assert!(out.time.is_empty());
        assert!((out.surv[0][0] - (-0.1f64).exp()).abs() < 1e-12);
        assert!((out.surv[1][0] - (-0.2f64).exp()).abs() < 1e-12);
        let hazard = survexp(
            &table,
            input(&positions, Some(&y), None, Some(SurvexpMethod::IndividualH)),
        )
        .unwrap();
        assert!((hazard.surv[1][0] - 0.2).abs() < 1e-12);
    }

    #[test]
    fn groups_give_one_column_each_and_scale_divides_time() {
        let table = table();
        let positions = ndarray::arr2(&[[0.0], [5.0]]);
        let group = [1usize, 0];
        let mut args = input(&positions, None, Some(&[10.0]), None);
        args.group = Some(&group);
        args.scale = 10.0;
        let out = survexp(&table, args).unwrap();
        assert_eq!(out.time, vec![1.0]);
        assert!((out.surv[0][1] - (-0.1f64).exp()).abs() < 1e-12);
        assert!((out.surv[0][0] - (-0.2f64).exp()).abs() < 1e-12);
        assert_eq!(out.n_risk, vec![vec![1.0, 1.0]]);
    }

    #[test]
    fn rejects_invalid_requests() {
        let table = table();
        let positions = ndarray::arr2(&[[0.0]]);
        assert!(survexp(&table, input(&positions, None, None, None)).is_err());
        assert!(
            survexp(
                &table,
                input(
                    &positions,
                    None,
                    Some(&[1.0]),
                    Some(SurvexpMethod::Hakulinen)
                )
            )
            .is_err()
        );
        assert!(survexp(&table, input(&positions, None, Some(&[2.0, 1.0]), None)).is_err());
        assert!(survexp(&table, input(&positions, None, Some(&[-1.0]), None)).is_err());
        let off_table = ndarray::arr2(&[[109.0 * 365.25, 5.0, 18262.0]]);
        let message = survexp(
            survexp_us_table(),
            input(&off_table, None, Some(&[0.0, 100.0]), None),
        )
        .unwrap_err()
        .to_string();
        assert!(
            message.contains("The variable sex is out of range"),
            "{message}"
        );
        assert!(SurvexpMethod::parse("individual").is_err());
        assert_eq!(
            SurvexpMethod::default_for(true, false, true),
            SurvexpMethod::Hakulinen
        );
    }
}
