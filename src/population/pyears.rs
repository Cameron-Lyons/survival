use super::match_ratetable::align_us_year_axis_validated;
use super::pystep::{PystepTable, pystep, pystep_cell};
use super::ratetable::RateTable;
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatMatrix, FloatVec};
use crate::internal::validation::{validate_finite, validate_length, validate_non_negative};
use ndarray::Array2;
use pyo3::prelude::*;
use rayon::prelude::*;

const EPS_FRACTION: f64 = 1e-8;

#[derive(Debug, Clone, PartialEq)]
pub struct PyearsFollowup {
    pub start: Option<Vec<f64>>,
    pub stop: Vec<f64>,
    pub event: Option<Vec<f64>>,
}

impl PyearsFollowup {
    fn validate(&self) -> SurvivalResult<usize> {
        let n = self.stop.len();
        validate_finite(&self.stop, "time")?;
        if let Some(start) = &self.start {
            validate_length(n, start.len(), "start")?;
            validate_finite(start, "start")?;
        } else {
            validate_non_negative(&self.stop, "time")?;
        }
        if let Some(event) = &self.event {
            validate_length(n, event.len(), "event")?;
            validate_finite(event, "event")?;
        }
        Ok(n)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PyearsCategories {
    pub factors: Vec<i32>,
    pub dims: Vec<usize>,
    pub cuts: Vec<Vec<f64>>,
    pub data: Array2<f64>,
}

impl PyearsCategories {
    fn validate(&self, n: usize) -> SurvivalResult<usize> {
        let ndim = self.factors.len();
        validate_length(ndim, self.dims.len(), "dims")?;
        validate_length(ndim, self.cuts.len(), "cuts")?;
        if self.data.nrows() != n || self.data.ncols() != ndim {
            return Err(SurvivalError::invalid_input(format!(
                "category data must be {n} x {ndim}, got {} x {}",
                self.data.nrows(),
                self.data.ncols()
            )));
        }
        let n_cells = self.dims.iter().try_fold(1usize, |size, &dim| {
            size.checked_mul(dim)
                .filter(|&cells| cells <= isize::MAX as usize / size_of::<f64>())
                .ok_or_else(|| {
                    SurvivalError::invalid_input("category dimensions exceed addressable memory")
                })
        })?;
        for (d, (&factor, &dim)) in self.factors.iter().zip(&self.dims).enumerate() {
            if dim == 0 {
                return Err(SurvivalError::invalid_input(
                    "every category dimension must have at least one level",
                ));
            }
            match factor {
                1 => {
                    if self.data.column(d).iter().any(|&code| {
                        !code.is_finite() || code.fract() != 0.0 || code < 1.0 || code > dim as f64
                    }) {
                        return Err(SurvivalError::invalid_input(format!(
                            "factor codes of category {} must be integers between 1 and {dim}",
                            d + 1
                        )));
                    }
                }
                0 => {
                    let cuts = &self.cuts[d];
                    validate_length(dim + 1, cuts.len(), "cutpoints")?;
                    validate_finite(cuts, "cutpoints")?;
                    if cuts.windows(2).any(|w| w[1] <= w[0]) {
                        return Err(SurvivalError::invalid_input(
                            "tcut cutpoints must be strictly increasing",
                        ));
                    }
                    if self.data.column(d).iter().any(|v| !v.is_finite()) {
                        return Err(SurvivalError::invalid_input("tcut values must be finite"));
                    }
                }
                _ => {
                    return Err(SurvivalError::invalid_input(
                        "category factor flags must be 0 (tcut) or 1 (factor)",
                    ));
                }
            }
        }
        Ok(n_cells)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyearsExpect {
    Event,
    Pyears,
}

#[cfg(any(test, feature = "python"))]
impl PyearsExpect {
    fn parse(value: &str) -> SurvivalResult<Self> {
        match value {
            "event" => Ok(Self::Event),
            "pyears" => Ok(Self::Pyears),
            _ => Err(SurvivalError::invalid_input(
                "expect must be 'event' or 'pyears'",
            )),
        }
    }
}

#[doc = " The per-cell tables of R's `pyears` (column-major over `dims`)."]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct PyearsResult {
    #[doc = " Person-years per cell, divided by `scale`."]
    #[pyo3(get)]
    pub pyears: Vec<f64>,
    #[doc = " Number of observations contributing to each cell."]
    #[pyo3(get)]
    pub n: Vec<f64>,
    #[doc = " Observed events per cell (a `Surv` response only)."]
    #[pyo3(get)]
    pub event: Option<Vec<f64>>,
    #[doc = " Expected events (or expected person-years) per cell (rate table only)."]
    #[pyo3(get)]
    pub expected: Option<Vec<f64>>,
    #[doc = " Person-years that fell outside the observed table, divided by `scale`."]
    #[pyo3(get)]
    pub offtable: f64,
    #[doc = " Extent of each category dimension."]
    #[pyo3(get)]
    pub dims: Vec<usize>,
    #[doc = " Number of observations tabulated."]
    #[pyo3(get)]
    pub observations: usize,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyearsResult {
    #[doc = " Pickle and copy support (see `internal::pickle`)."]
    #[cfg(feature = "python")]
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<crate::internal::pickle::Reduced<'py>> {
        crate::internal::pickle::reduce(py, self)
    }

    #[doc = " Independent writable NumPy snapshots of the column-major cell tables."]
    fn to_arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use numpy::IntoPyArray;
        let result = pyo3::types::PyDict::new(py);
        result.set_item("pyears", self.pyears.clone().into_pyarray(py))?;
        result.set_item("n", self.n.clone().into_pyarray(py))?;
        result.set_item(
            "event",
            self.event.as_ref().map(|v| v.clone().into_pyarray(py)),
        )?;
        result.set_item(
            "expected",
            self.expected.as_ref().map(|v| v.clone().into_pyarray(py)),
        )?;
        result.set_item("offtable", self.offtable)?;
        result.set_item("observations", self.observations)?;
        result.set_item(
            "dims",
            self.dims
                .iter()
                .map(|&v| v as i64)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        Ok(result)
    }
}

pub struct PyearsRatetable<'a> {
    pub table: &'a RateTable,
    pub positions: Array2<f64>,
}

fn advance(position: &mut [f64], factors: &[i32], time: f64) {
    for (value, &factor) in position.iter_mut().zip(factors) {
        if factor != 1 {
            *value += time;
        }
    }
}

struct PyearsCells {
    pyears: Vec<f64>,
    pn: Vec<f64>,
    pcount: Vec<f64>,
    pexpect: Vec<f64>,
    offtable: f64,
}

impl PyearsCells {
    fn new(n_cells: usize, has_event: bool, has_expected: bool) -> Self {
        Self {
            pyears: vec![0.0; n_cells],
            pn: vec![0.0; n_cells],
            pcount: if has_event {
                vec![0.0; n_cells]
            } else {
                Vec::new()
            },
            pexpect: if has_expected {
                vec![0.0; n_cells]
            } else {
                Vec::new()
            },
            offtable: 0.0,
        }
    }

    fn merge(&mut self, other: Self) {
        for (a, b) in self.pyears.iter_mut().zip(other.pyears) {
            *a += b;
        }
        for (a, b) in self.pn.iter_mut().zip(other.pn) {
            *a += b;
        }
        for (a, b) in self.pcount.iter_mut().zip(other.pcount) {
            *a += b;
        }
        for (a, b) in self.pexpect.iter_mut().zip(other.pexpect) {
            *a += b;
        }
        self.offtable += other.offtable;
    }
}

fn accumulate_pyears_range(
    range: std::ops::Range<usize>,
    followup: &PyearsFollowup,
    weights: Option<&[f64]>,
    categories: &PyearsCategories,
    observed: &PystepTable<'_>,
    expected: Option<(&PystepTable<'_>, &[f64], &Array2<f64>)>,
    method: PyearsExpect,
    eps: f64,
    cells: &mut PyearsCells,
) {
    let start = followup.start.as_deref();
    let event = followup.event.as_deref();
    let odim = categories.factors.len();
    let edim = expected.map_or(0, |(table, _, _)| table.factors.len());
    let mut data = vec![0.0; odim];
    let mut data2 = vec![0.0; edim];
    let mut limits2 = vec![0.0; edim];

    for i in range {
        let entry = start.map_or(0.0, |s| s[i]);
        let w = weights.map_or(1.0, |ws| ws[i]);
        for (j, value) in data.iter_mut().enumerate() {
            *value = categories.data[[i, j]];
            if categories.factors[j] != 1 {
                *value += entry;
            }
        }
        if let Some((table, _, positions)) = expected {
            for (j, value) in data2.iter_mut().enumerate() {
                *value = positions[[i, j]];
                if table.factors[j] != 1 {
                    *value += entry;
                }
            }
        }
        let mut cell2_rate = 0.0;
        let mut cell2_left = 0.0;
        let mut timeleft = followup.stop[i] - entry;
        let mut cumhaz: f64 = 0.0;
        let mut index = None;

        if timeleft <= eps && event.is_some() {
            index = pystep(observed, &data, 1.0).index;
        }

        while timeleft > eps {
            let step = pystep(observed, &data, timeleft);
            let thiscell = step.time;
            index = step.index;
            if let Some(cell) = step.index {
                cells.pyears[cell] += thiscell * w;
                cells.pn[cell] += 1.0;

                if let Some((table, rates, _)) = expected {
                    let mut etime = thiscell;
                    let mut hazard: f64 = 0.0;
                    let mut temp = 0.0;
                    while etime > 0.0 {
                        if cell2_left <= 0.0 {
                            let expected_cell = pystep_cell(table, &data2, &mut limits2);
                            cell2_rate = rates[expected_cell.index.unwrap_or(0)];
                            cell2_left = expected_cell.time;
                        }
                        let et2 = etime.min(cell2_left);
                        let lambda = cell2_rate;
                        if method == PyearsExpect::Pyears {
                            let survival_loss = if lambda == 0.0 {
                                et2
                            } else {
                                -(-lambda * et2).exp_m1() / lambda
                            };
                            temp += (-hazard).exp() * survival_loss;
                        }
                        hazard += lambda * et2;
                        cell2_left = f64::INFINITY;
                        for ((value, &limit), &factor) in
                            data2.iter_mut().zip(&limits2).zip(table.factors)
                        {
                            if factor != 1 {
                                *value += et2;
                                cell2_left = cell2_left.min(limit - *value);
                            }
                        }
                        etime -= et2;
                    }
                    cells.pexpect[cell] += match method {
                        PyearsExpect::Event => hazard * w,
                        PyearsExpect::Pyears => (-cumhaz).exp() * temp * w,
                    };
                    cumhaz += hazard;
                }
            } else {
                cells.offtable += thiscell * w;
                if let Some((table, _, _)) = expected {
                    advance(&mut data2, table.factors, thiscell);
                    cell2_left = 0.0;
                }
            }
            advance(&mut data, &categories.factors, thiscell);
            timeleft -= thiscell;
        }
        if let (Some(cell), Some(ev)) = (index, event) {
            cells.pcount[cell] += ev[i] * w;
        }
    }
}

fn run_pyears_chunks(
    n: usize,
    min_chunk: usize,
    n_cells: usize,
    has_event: bool,
    has_expected: bool,
    parallel: bool,
    accumulate: impl Fn(std::ops::Range<usize>, &mut PyearsCells) + Sync,
) -> PyearsCells {
    if parallel {
        let chunk = (n / (rayon::current_num_threads() * 4)).max(min_chunk);
        let n_chunks = n.div_ceil(chunk);
        return (0..n_chunks)
            .into_par_iter()
            .fold(
                || PyearsCells::new(n_cells, has_event, has_expected),
                |mut cells, c| {
                    let lo = c * chunk;
                    accumulate(lo..(lo + chunk).min(n), &mut cells);
                    cells
                },
            )
            .reduce(
                || PyearsCells::new(n_cells, has_event, has_expected),
                |mut a, b| {
                    a.merge(b);
                    a
                },
            );
    }
    let mut cells = PyearsCells::new(n_cells, has_event, has_expected);
    accumulate(0..n, &mut cells);
    cells
}

fn pyears1(
    followup: &PyearsFollowup,
    weights: Option<&[f64]>,
    categories: &PyearsCategories,
    expected: Option<(&PystepTable<'_>, &[f64], &Array2<f64>)>,
    method: PyearsExpect,
    n_cells: usize,
) -> PyearsCells {
    let n = followup.stop.len();
    let start = followup.start.as_deref();
    let timeleft_of = |i: usize| start.map_or(followup.stop[i], |s| followup.stop[i] - s[i]);
    let weight_of = |i: usize| weights.map_or(1.0, |w| w[i]);
    let odim = categories.factors.len();
    let ocut_slices: Vec<&[f64]> = categories.cuts.iter().map(Vec::as_slice).collect();
    let observed = PystepTable {
        factors: &categories.factors,
        dims: &categories.dims,
        cuts: &ocut_slices,
        edge: false,
    };

    let eps = (0..n)
        .map(timeleft_of)
        .filter(|&t| t > 0.0)
        .fold(0.0, |acc: f64, t| if acc == 0.0 { t } else { acc.min(t) })
        * EPS_FRACTION;

    let has_event = followup.event.is_some();
    let has_expected = expected.is_some();

    if expected.is_none() && categories.factors.iter().all(|&factor| factor == 1) {
        let mut strides = Vec::with_capacity(odim);
        let mut stride = 1;
        for &dim in &categories.dims {
            strides.push(stride);
            stride *= dim;
        }
        return run_pyears_chunks(
            n,
            4096,
            n_cells,
            has_event,
            false,
            n >= 32_768 && n_cells <= 65_536,
            |range, cells| {
                let event = followup.event.as_deref();
                for i in range {
                    let mut cell = 0usize;
                    for (j, &s) in strides.iter().enumerate() {
                        cell += (categories.data[[i, j]] as usize - 1) * s;
                    }
                    let elapsed = timeleft_of(i);
                    let w = weight_of(i);
                    if elapsed > eps {
                        cells.pyears[cell] += elapsed * w;
                        cells.pn[cell] += 1.0;
                    }
                    if let Some(ev) = event {
                        cells.pcount[cell] += ev[i] * w;
                    }
                }
            },
        );
    }

    run_pyears_chunks(
        n,
        512,
        n_cells,
        has_event,
        has_expected,
        n >= 4_096 && n_cells <= 65_536,
        |range, cells| {
            accumulate_pyears_range(
                range, followup, weights, categories, &observed, expected, method, eps, cells,
            );
        },
    )
}

pub fn pyears(
    followup: &PyearsFollowup,
    weights: Option<&[f64]>,
    categories: &PyearsCategories,
    ratetable: Option<PyearsRatetable<'_>>,
    expect: PyearsExpect,
    scale: f64,
) -> SurvivalResult<PyearsResult> {
    let n = followup.validate()?;
    if n == 0 {
        return Err(SurvivalError::invalid_input("Data set has 0 observations"));
    }
    if scale.is_nan() || scale <= 0.0 || !scale.is_finite() {
        return Err(SurvivalError::invalid_input("scale must be a value > 0"));
    }
    if let Some(values) = weights {
        validate_length(n, values.len(), "weights")?;
        validate_finite(values, "weights")?;
    }
    let n_cells = categories.validate(n)?;

    let aligned_positions = match &ratetable {
        Some(rt) => {
            if rt.positions.nrows() != n {
                return Err(SurvivalError::invalid_input(
                    "ratetable positions must have one row per observation",
                ));
            }
            rt.table.validate_positions(&rt.positions)?;
            if rt.table.us_year_dimension().is_some() {
                let mut positions = rt.positions.clone();
                align_us_year_axis_validated(rt.table, &mut positions)?;
                Some(positions)
            } else {
                None
            }
        }
        None => None,
    };
    let cells = match &ratetable {
        Some(rt) => {
            let pos_ref = aligned_positions.as_ref().unwrap_or(&rt.positions);
            let factors = rt.table.factor_flags();
            let cuts = rt.table.cut_slices();
            let table = PystepTable {
                factors: &factors,
                dims: &rt.table.dims,
                cuts: &cuts,
                edge: true,
            };
            pyears1(
                followup,
                weights,
                categories,
                Some((&table, &rt.table.rates, pos_ref)),
                expect,
                n_cells,
            )
        }
        None => pyears1(followup, weights, categories, None, expect, n_cells),
    };

    let expected = ratetable.map(|_| {
        let divisor = if expect == PyearsExpect::Pyears {
            scale
        } else {
            1.0
        };
        cells.pexpect.iter().map(|e| e / divisor).collect()
    });
    Ok(PyearsResult {
        pyears: cells.pyears.iter().map(|p| p / scale).collect(),
        n: cells.pn,
        event: followup.event.as_ref().map(|_| cells.pcount),
        expected,
        offtable: cells.offtable / scale,
        dims: categories.dims.clone(),
        observations: n,
    })
}

#[doc = " Python entry point of [`pyears`]: `categories_data` and"]
#[doc = " `ratetable_positions` have one row per observation, the latter being"]
#[doc = " `match_ratetable(...).r`."]
#[cfg(feature = "python")]
#[pyfunction(name = "pyears")]
#[pyo3(signature = (
    stop,
    start=None,
    event=None,
    weights=None,
    factors=Vec::new(),
    dims=Vec::new(),
    cuts=Vec::new(),
    categories_data=None,
    ratetable=None,
    ratetable_positions=None,
    expect="event",
    scale=365.25,
))]
pub(crate) fn pyears_py(
    py: Python<'_>,
    stop: FloatVec,
    start: Option<FloatVec>,
    event: Option<FloatVec>,
    weights: Option<FloatVec>,
    factors: Vec<i32>,
    dims: Vec<usize>,
    cuts: Vec<Vec<f64>>,
    categories_data: Option<FloatMatrix>,
    ratetable: Option<&RateTable>,
    ratetable_positions: Option<FloatMatrix>,
    expect: &str,
    scale: f64,
) -> PyResult<PyearsResult> {
    let n = stop.len();
    let followup = PyearsFollowup {
        start: start.map(FloatVec::into_inner),
        stop: stop.into_inner(),
        event: event.map(FloatVec::into_inner),
    };
    let data = match categories_data {
        Some(data) => data.into_shape(n, factors.len(), "categories_data")?,
        None => Array2::zeros((n, 0)),
    };
    let categories = PyearsCategories {
        data,
        factors,
        dims,
        cuts,
    };
    let ratetable = match (ratetable, ratetable_positions) {
        (Some(table), Some(positions)) => Some(PyearsRatetable {
            positions: positions.into_shape(n, table.ndim(), "ratetable_positions")?,
            table,
        }),
        (None, None) => None,
        _ => {
            return Err(SurvivalError::invalid_input(
                "ratetable and ratetable_positions must be given together",
            )
            .into());
        }
    };
    let expect = PyearsExpect::parse(expect)?;
    Ok(py.detach(|| {
        pyears(
            &followup,
            weights.as_deref(),
            &categories,
            ratetable,
            expect,
            scale,
        )
    })?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::population::ratetable::DimType;
    use crate::population::ratetable_data::survexp_us_table;

    fn tcut_categories(cuts: Vec<f64>, values: Vec<f64>) -> PyearsCategories {
        let n = values.len();
        PyearsCategories {
            factors: vec![0],
            dims: vec![cuts.len() - 1],
            cuts: vec![cuts],
            data: Array2::from_shape_vec((n, 1), values).unwrap(),
        }
    }

    fn right(stop: Vec<f64>, event: Vec<f64>) -> PyearsFollowup {
        PyearsFollowup {
            start: None,
            stop,
            event: Some(event),
        }
    }

    #[test]
    fn fixed_categories_match_the_general_interval_stepper() {
        let data = ndarray::arr2(&[[1., 1.], [2., 2.], [3., 1.], [1., 2.], [3., 2.]]);
        let fixed = PyearsCategories {
            factors: vec![1, 1],
            dims: vec![3, 2],
            cuts: vec![vec![], vec![]],
            data: data.clone(),
        };
        let mut with_time = Array2::zeros((5, 3));
        for i in 0..5 {
            for j in 0..2 {
                with_time[[i, j]] = data[[i, j]];
            }
        }
        let stepped = PyearsCategories {
            factors: vec![1, 1, 0],
            dims: vec![3, 2, 1],
            cuts: vec![vec![], vec![], vec![-1000., 1000.]],
            data: with_time,
        };
        let followup = PyearsFollowup {
            start: Some(vec![0., 2., 3., 1., 8.]),
            stop: vec![10., 5., 3., 7., 9.],
            event: Some(vec![1., 0., 1., 2., 1.]),
        };
        for weights in [None, Some([2., 0., 3., -1., 0.5].as_slice())] {
            let expected =
                pyears(&followup, weights, &stepped, None, PyearsExpect::Event, 2.).unwrap();
            let actual = pyears(&followup, weights, &fixed, None, PyearsExpect::Event, 2.).unwrap();
            assert_eq!(actual.pyears, expected.pyears);
            assert_eq!(actual.n, expected.n);
            assert_eq!(actual.event, expected.event);
            assert_eq!(actual.offtable, 0.);
        }
    }

    #[test]
    fn oversized_category_tables_fail_before_allocation() {
        for dims in [
            vec![usize::MAX, 2],
            vec![isize::MAX as usize / size_of::<f64>() + 1, 1],
        ] {
            let categories = PyearsCategories {
                factors: vec![1, 1],
                dims,
                cuts: vec![vec![], vec![]],
                data: ndarray::arr2(&[[1., 1.]]),
            };
            let error = pyears(
                &right(vec![1.], vec![1.]),
                None,
                &categories,
                None,
                PyearsExpect::Event,
                1.,
            )
            .unwrap_err();
            assert!(error.to_string().contains("addressable memory"));
        }
    }

    #[test]
    fn tcut_person_time_and_events_match_reference_cells() {
        let out = pyears(
            &right(vec![25.0, 8.0], vec![1.0, 0.0]),
            None,
            &tcut_categories(vec![0.0, 10.0, 20.0, 30.0], vec![0.0, 5.0]),
            None,
            PyearsExpect::Event,
            1.0,
        )
        .unwrap();
        assert_eq!(out.pyears, vec![15.0, 13.0, 5.0]);
        assert_eq!(out.n, vec![2.0, 2.0, 1.0]);
        assert_eq!(out.event, Some(vec![0.0, 0.0, 1.0]));
        assert_eq!(out.expected, None);
        assert_eq!(out.offtable, 0.0);
        assert_eq!(out.observations, 2);
    }

    #[test]
    fn off_table_time_is_tracked_and_scaled() {
        let out = pyears(
            &right(vec![10.0, 10.0, 10.0], vec![1.0, 1.0, 1.0]),
            None,
            &tcut_categories(vec![0.0, 10.0, 20.0, 30.0], vec![-5.0, 25.0, 35.0]),
            None,
            PyearsExpect::Event,
            2.0,
        )
        .unwrap();
        assert_eq!(out.pyears, vec![2.5, 0.0, 2.5]);
        assert_eq!(out.n, vec![1.0, 0.0, 1.0]);
        assert_eq!(out.event, Some(vec![1.0, 0.0, 0.0]));
        assert_eq!(out.offtable, 10.0);
    }

    #[test]
    fn tcut_and_factor_dimensions_use_column_major_output_order() {
        let categories = PyearsCategories {
            factors: vec![0, 1],
            dims: vec![4, 2],
            cuts: vec![vec![0.0, 10.0, 20.0, 30.0, 40.0], vec![]],
            data: ndarray::arr2(&[[0.0, 1.0], [5.0, 2.0], [15.0, 1.0]]),
        };
        let out = pyears(
            &right(vec![25.0, 8.0, 12.0], vec![1.0, 0.0, 1.0]),
            None,
            &categories,
            None,
            PyearsExpect::Event,
            1.0,
        )
        .unwrap();
        assert_eq!(out.pyears, vec![10.0, 15.0, 12.0, 0.0, 5.0, 3.0, 0.0, 0.0]);
        assert_eq!(out.n, vec![1.0, 2.0, 2.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
        assert_eq!(
            out.event,
            Some(vec![0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        );
        assert_eq!(out.dims, vec![4, 2]);
    }

    #[test]
    fn no_categories_tabulate_into_a_single_cell_with_weights_and_start() {
        let categories = PyearsCategories {
            factors: vec![],
            dims: vec![],
            cuts: vec![],
            data: Array2::zeros((2, 0)),
        };
        let followup = PyearsFollowup {
            start: Some(vec![2.0, 0.0]),
            stop: vec![12.0, 3.0],
            event: Some(vec![1.0, 1.0]),
        };
        let out = pyears(
            &followup,
            Some(&[2.0, 1.0]),
            &categories,
            None,
            PyearsExpect::Event,
            1.0,
        )
        .unwrap();
        assert_eq!(out.pyears, vec![23.0]);
        assert_eq!(out.n, vec![2.0]);
        assert_eq!(out.event, Some(vec![3.0]));
    }

    #[test]
    fn zero_follow_up_events_are_still_counted_in_their_cell() {
        let out = pyears(
            &right(vec![0.0, 5.0], vec![1.0, 0.0]),
            None,
            &tcut_categories(vec![0.0, 10.0], vec![3.0, 3.0]),
            None,
            PyearsExpect::Event,
            1.0,
        )
        .unwrap();
        assert_eq!(out.pyears, vec![5.0]);
        assert_eq!(out.n, vec![1.0]);
        assert_eq!(out.event, Some(vec![1.0]));
    }

    #[test]
    fn expected_events_integrate_the_rate_table_hazard() {
        let table = RateTable::try_new(
            vec![2],
            vec!["age".into()],
            vec![vec!["0".into(), "10".into()]],
            vec![Some(vec![0.0, 10.0])],
            vec![DimType::Continuous],
            vec![0.1, 0.3],
        )
        .unwrap();
        let categories = tcut_categories(vec![0.0, 100.0], vec![0.0]);
        let ratetable = PyearsRatetable {
            table: &table,
            positions: ndarray::arr2(&[[5.0]]),
        };
        let events = pyears(
            &right(vec![10.0], vec![1.0]),
            None,
            &categories,
            Some(ratetable),
            PyearsExpect::Event,
            1.0,
        )
        .unwrap();
        assert!((events.expected.as_ref().unwrap()[0] - 2.0).abs() < 1e-12);

        let ratetable = PyearsRatetable {
            table: &table,
            positions: ndarray::arr2(&[[5.0]]),
        };
        let person_years = pyears(
            &right(vec![10.0], vec![1.0]),
            None,
            &categories,
            Some(ratetable),
            PyearsExpect::Pyears,
            1.0,
        )
        .unwrap();
        let expected =
            (1.0 - (-0.5f64).exp()) / 0.1 + (-0.5f64).exp() * (1.0 - (-1.5f64).exp()) / 0.3;
        assert!((person_years.expected.as_ref().unwrap()[0] - expected).abs() < 1e-12);
    }

    #[test]
    fn rate_table_positions_are_checked_before_indexing_the_rates() {
        let table = survexp_us_table();
        let categories = tcut_categories(vec![0.0, 1000.0], vec![0.0]);
        let followup = right(vec![100.0], vec![0.0]);
        let attempt = |row: [f64; 3]| {
            pyears(
                &followup,
                None,
                &categories,
                Some(PyearsRatetable {
                    table,
                    positions: ndarray::arr2(&[row]),
                }),
                PyearsExpect::Event,
                1.0,
            )
        };
        let entry = 109.0 * 365.25;
        assert!(attempt([entry, 1.0, 18262.0]).is_ok());
        for sex in [5.0, 0.0, 1.5, f64::NAN] {
            let message = attempt([entry, sex, 18262.0]).unwrap_err().to_string();
            assert!(message.contains("The variable sex"), "{message}");
        }
        assert!(
            attempt([f64::NAN, 1.0, 18262.0])
                .unwrap_err()
                .to_string()
                .contains("age contains missing values")
        );
        assert!(
            attempt([entry, 1.0, f64::INFINITY])
                .unwrap_err()
                .to_string()
                .contains("year must be finite")
        );
        let wrong_width = pyears(
            &followup,
            None,
            &categories,
            Some(PyearsRatetable {
                table,
                positions: ndarray::arr2(&[[entry, 1.0]]),
            }),
            PyearsExpect::Event,
            1.0,
        );
        assert!(wrong_width.is_err());
    }

    #[test]
    fn rejects_malformed_inputs() {
        let categories = tcut_categories(vec![0.0, 10.0], vec![3.0]);
        let err = |followup: PyearsFollowup, weights: Option<&[f64]>, scale: f64| {
            pyears(
                &followup,
                weights,
                &categories,
                None,
                PyearsExpect::Event,
                scale,
            )
            .unwrap_err()
            .to_string()
        };
        assert!(err(right(vec![], vec![]), None, 1.0).contains("0 observations"));
        assert!(err(right(vec![-1.0], vec![0.0]), None, 1.0).contains("negative"));
        assert!(err(right(vec![1.0], vec![0.0]), Some(&[1.0, 2.0]), 1.0).contains("weights"));
        assert!(err(right(vec![1.0], vec![0.0]), None, 0.0).contains("scale"));
        let bad_codes = PyearsCategories {
            factors: vec![1],
            dims: vec![2],
            cuts: vec![vec![]],
            data: ndarray::arr2(&[[3.0]]),
        };
        assert!(
            pyears(
                &right(vec![1.0], vec![0.0]),
                None,
                &bad_codes,
                None,
                PyearsExpect::Event,
                1.0
            )
            .is_err()
        );
        assert!(PyearsExpect::parse("events").is_err());
    }
}
