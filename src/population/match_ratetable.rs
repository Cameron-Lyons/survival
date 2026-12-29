use super::ratetable::{DimType, RateTable, start_of_year};
use crate::data_prep::id_value::FxHashMap;
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::FloatVec;
use ndarray::Array2;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "python", derive(pyo3::FromPyObject))]
pub enum RatetableColumn {
    #[cfg_attr(feature = "python", pyo3(transparent))]
    Numeric(Vec<f64>),
    #[cfg_attr(feature = "python", pyo3(transparent))]
    Labels(Vec<String>),
}

#[cfg(feature = "python")]
#[derive(pyo3::FromPyObject)]
pub(crate) enum PyRatetableColumn {
    #[pyo3(transparent)]
    Numeric(FloatVec),
    #[pyo3(transparent)]
    Labels(Vec<String>),
}

#[cfg(feature = "python")]
impl From<PyRatetableColumn> for RatetableColumn {
    fn from(column: PyRatetableColumn) -> Self {
        match column {
            PyRatetableColumn::Numeric(values) => Self::Numeric(values.into_inner()),
            PyRatetableColumn::Labels(labels) => Self::Labels(labels),
        }
    }
}

impl RatetableColumn {
    fn len(&self) -> usize {
        match self {
            Self::Numeric(values) => values.len(),
            Self::Labels(values) => values.len(),
        }
    }
}

#[doc = " The result of `match.ratetable`: `r` has one row per subject and one"]
#[doc = " column per rate-table dimension (in the table's order); factor columns"]
#[doc = " hold R's one-based level subscripts, the others the numeric values."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct MatchRatetableResult {
    #[pyo3(get)]
    pub r: Vec<Vec<f64>>,
    #[doc = " The table's cutpoints after `ratetableDate` (already day counts)."]
    #[pyo3(get)]
    pub cutpoints: Vec<Option<Vec<f64>>>,
}

struct LevelMatcher {
    exact: FxHashMap<String, usize>,
    folded: Vec<String>,
}

impl LevelMatcher {
    fn new(levels: &[String]) -> Self {
        let folded: Vec<String> = levels.iter().map(|s| s.to_lowercase()).collect();
        let mut exact: FxHashMap<String, usize> =
            FxHashMap::with_capacity_and_hasher(levels.len(), Default::default());
        for (i, label) in folded.iter().enumerate() {
            exact
                .entry(label.clone())
                .and_modify(|code| *code = 0)
                .or_insert(i + 1);
        }
        Self { exact, folded }
    }

    fn find_folded(&self, folded_value: &str) -> Option<usize> {
        if let Some(&code) = self.exact.get(folded_value) {
            return Some(code);
        }
        let mut found = None;
        for (i, candidate) in self.folded.iter().enumerate() {
            if candidate.starts_with(folded_value) {
                if found.is_some() {
                    return Some(0);
                }
                found = Some(i + 1);
            }
        }
        found
    }

    fn find(&self, value: &str) -> Option<usize> {
        let bytes = value.as_bytes();
        if bytes.len() <= 64 && bytes.is_ascii() {
            let mut buf = [0u8; 64];
            for (dst, &src) in buf[..bytes.len()].iter_mut().zip(bytes) {
                *dst = src.to_ascii_lowercase();
            }
            let folded =
                std::str::from_utf8(&buf[..bytes.len()]).expect("ASCII bytes remain valid UTF-8");
            self.find_folded(folded)
        } else {
            let folded = value.to_lowercase();
            self.find_folded(&folded)
        }
    }
}

#[inline]
fn resolve_new_label(dimid: &str, matcher: &LevelMatcher, label: &str) -> SurvivalResult<usize> {
    match matcher.find(label) {
        None => Err(SurvivalError::invalid_input(format!(
            "Levels do not match for ratetable() variable {dimid}"
        ))),
        Some(0) => Err(SurvivalError::invalid_input(format!(
            "Non-unique ratetable match for variable {dimid}"
        ))),
        Some(code) => Ok(code),
    }
}

fn resolve_labels_serial<T>(
    dimid: &str,
    matcher: &LevelMatcher,
    labels: &[String],
    mut emit: impl FnMut(usize, usize) -> T,
) -> SurvivalResult<()> {
    let mut small: [(&str, usize); 4] = [("", 0); 4];
    let mut small_len = 0usize;
    let mut codes: FxHashMap<&str, usize> = FxHashMap::default();
    let mut use_map = false;
    for (row, label) in labels.iter().enumerate() {
        let s = label.as_str();
        let cached = if !use_map {
            small[..small_len]
                .iter()
                .find_map(|&(seen, code)| (seen == s).then_some(code))
        } else {
            codes.get(s).copied()
        };
        let code = match cached {
            Some(code) => code,
            None => {
                let code = resolve_new_label(dimid, matcher, s)?;
                if !use_map && small_len < 4 {
                    small[small_len] = (s, code);
                    small_len += 1;
                } else {
                    if !use_map {
                        codes.reserve(32);
                        for &(k, v) in &small[..small_len] {
                            codes.insert(k, v);
                        }
                        use_map = true;
                    }
                    codes.insert(s, code);
                }
                code
            }
        };
        emit(row, code);
    }
    Ok(())
}

fn resolve_labels_into_f64_col(
    dimid: &str,
    levels: &[String],
    labels: &[String],
    r_flat: &mut [f64],
    ndim: usize,
    dim: usize,
) -> SurvivalResult<()> {
    const PAR_THRESHOLD: usize = 16_384;
    const WARMUP: usize = 4_096;
    const CHUNK_ROWS: usize = 4_096;

    let matcher = LevelMatcher::new(levels);
    if labels.len() < PAR_THRESHOLD {
        return resolve_labels_serial(dimid, &matcher, labels, |row, code| {
            r_flat[row * ndim + dim] = code as f64;
        });
    }

    let warm_n = labels.len().min(levels.len().clamp(128, 2048).min(WARMUP));
    let mut shared: FxHashMap<&str, usize> =
        FxHashMap::with_capacity_and_hasher(levels.len().min(4096), Default::default());
    for (row, label) in labels[..warm_n].iter().enumerate() {
        let s = label.as_str();
        let code = match shared.get(s) {
            Some(&code) => code,
            None => {
                let code = resolve_new_label(dimid, &matcher, s)?;
                shared.insert(s, code);
                code
            }
        };
        r_flat[row * ndim + dim] = code as f64;
    }

    let rest_labels = &labels[warm_n..];
    let rest_out = &mut r_flat[warm_n * ndim..];
    rest_labels
        .par_chunks(CHUNK_ROWS)
        .zip(rest_out.par_chunks_mut(CHUNK_ROWS * ndim))
        .try_for_each_init(
            FxHashMap::<&str, usize>::default,
            |local, (chunk_labels, chunk_out)| -> SurvivalResult<()> {
                for (i, label) in chunk_labels.iter().enumerate() {
                    let s = label.as_str();
                    let code = if let Some(&c) = shared.get(s) {
                        c
                    } else if let Some(&c) = local.get(s) {
                        c
                    } else {
                        let c = resolve_new_label(dimid, &matcher, s)?;
                        local.insert(s, c);
                        c
                    };
                    chunk_out[i * ndim + dim] = code as f64;
                }
                Ok(())
            },
        )
}

pub fn match_levels(
    table: &RateTable,
    dimension: usize,
    labels: &[String],
) -> SurvivalResult<Vec<usize>> {
    table.validate()?;
    if dimension >= table.ndim() {
        return Err(SurvivalError::invalid_input(
            "rate-table dimension out of range",
        ));
    }
    let name = &table.dimid[dimension];
    if table.types[dimension] != DimType::Factor {
        return Err(SurvivalError::invalid_input(format!(
            "for this ratetable, {name} must be a continuous variable"
        )));
    }
    let matcher = LevelMatcher::new(&table.dimnames[dimension]);
    let mut codes = Vec::with_capacity(labels.len());
    resolve_labels_serial(name, &matcher, labels, |_, code| codes.push(code))?;
    Ok(codes)
}

pub fn match_ratetable(
    table: &RateTable,
    names: &[String],
    columns: &[RatetableColumn],
) -> SurvivalResult<Array2<f64>> {
    table.validate()?;
    if names.len() != columns.len() {
        return Err(SurvivalError::invalid_input(
            "rmap names and columns must have the same length",
        ));
    }
    let n = columns.first().map_or(0, RatetableColumn::len);
    if columns.iter().any(|c| c.len() != n) {
        return Err(SurvivalError::invalid_input(
            "all rmap variables must have the same length",
        ));
    }
    let ndim = table.ndim();
    let mut ord = Vec::with_capacity(ndim);
    for id in &table.dimid {
        let positions: Vec<usize> = names
            .iter()
            .enumerate()
            .filter(|(_, name)| *name == id)
            .map(|(i, _)| i)
            .collect();
        match positions.as_slice() {
            [] => {
                return Err(SurvivalError::invalid_input(format!(
                    "Argument '{id}' needed by the ratetable was not found in the data"
                )));
            }
            [single] => ord.push(*single),
            _ => {
                return Err(SurvivalError::invalid_input(
                    "A ratetable argument appears twice in the data",
                ));
            }
        }
    }
    if ord.iter().collect::<HashSet<_>>().len() != ord.len() {
        return Err(SurvivalError::invalid_input(
            "A ratetable argument appears twice in the data",
        ));
    }

    let mut r = Array2::<f64>::zeros((n, ndim));
    let r_flat = r.as_slice_mut().expect("zeros are row-major");
    let mut has_numeric = false;
    for (dim, &column) in ord.iter().enumerate() {
        let dimid = &table.dimid[dim];
        let dim_type = table.types[dim];
        let levels = &table.dimnames[dim];
        match &columns[column] {
            RatetableColumn::Labels(labels) => {
                if dim_type != DimType::Factor {
                    return Err(SurvivalError::invalid_input(format!(
                        "for this ratetable, {dimid} must be a continuous variable"
                    )));
                }
                resolve_labels_into_f64_col(dimid, levels, labels, r_flat, ndim, dim)?;
            }
            RatetableColumn::Numeric(values) => {
                has_numeric = true;
                if ndim == 1 {
                    r_flat.copy_from_slice(values);
                } else {
                    for (row, &value) in values.iter().enumerate() {
                        r_flat[row * ndim + dim] = value;
                    }
                }
            }
        }
    }
    if has_numeric {
        table.validate_positions_validated(&r)?;
    }
    Ok(r)
}

pub fn align_us_year_axis(table: &RateTable, r: &mut Array2<f64>) -> SurvivalResult<()> {
    table.validate()?;
    align_us_year_axis_validated(table, r)
}

pub(crate) fn align_us_year_axis_validated(
    table: &RateTable,
    r: &mut Array2<f64>,
) -> SurvivalResult<()> {
    if table.us_year_dimension().is_none() {
        return Ok(());
    }
    let (Some(age), Some(year)) = (
        table.dimid.iter().position(|id| id == "age"),
        table.dimid.iter().position(|id| id == "year"),
    ) else {
        return Err(SurvivalError::invalid_input(
            "ratetable does not have expected shape",
        ));
    };
    if age >= r.ncols() || year >= r.ncols() {
        return Err(SurvivalError::invalid_input(
            "ratetable positions do not contain the age and year columns",
        ));
    }
    for mut row in r.rows_mut() {
        let birth_date = row[year] - row[age];
        let offset = birth_date - start_of_year(birth_date)?;
        row[year] -= offset;
    }
    Ok(())
}

#[doc = " Python entry point of [`match_ratetable`]."]
#[cfg(feature = "python")]
#[pyfunction(name = "match_ratetable")]
#[pyo3(signature = (ratetable, names, columns))]
pub(crate) fn match_ratetable_py(
    py: Python<'_>,
    ratetable: &RateTable,
    names: Vec<String>,
    columns: Vec<PyRatetableColumn>,
) -> PyResult<MatchRatetableResult> {
    let columns: Vec<RatetableColumn> = columns.into_iter().map(Into::into).collect();
    let r = py.detach(|| match_ratetable(ratetable, &names, &columns))?;
    Ok(MatchRatetableResult {
        r: r.rows().into_iter().map(|row| row.to_vec()).collect(),
        cutpoints: ratetable.cutpoints.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::population::ratetable_data::survexp_usr_table;

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn labels_match_case_insensitively_and_by_unique_prefix() {
        let table = survexp_usr_table();
        let r = match_ratetable(
            table,
            &strings(&["year", "race", "sex", "age"]),
            &[
                RatetableColumn::Numeric(vec![9496.0, 9526.0]),
                RatetableColumn::Labels(strings(&["White", "b"])),
                RatetableColumn::Numeric(vec![1.0, 2.0]),
                RatetableColumn::Numeric(vec![27028.5, 24837.0]),
            ],
        )
        .unwrap();
        assert_eq!(r.shape(), [2, 4]);
        assert_eq!(r.row(0).to_vec(), vec![27028.5, 1.0, 1.0, 9496.0]);
        assert_eq!(r.row(1).to_vec(), vec![24837.0, 2.0, 2.0, 9526.0]);
        assert_eq!(
            LevelMatcher::new(&strings(&["male", "female"])).find("m"),
            Some(1)
        );
        assert_eq!(
            LevelMatcher::new(&strings(&["male", "female"])).find("e"),
            None
        );
        assert_eq!(
            LevelMatcher::new(&strings(&["ab", "ac"])).find("a"),
            Some(0)
        );
    }

    #[test]
    fn exact_matches_win_but_duplicates_are_ambiguous() {
        let matcher = LevelMatcher::new(&strings(&["a", "ab", "Male", "MALE", "女性"]));
        assert_eq!(matcher.find("a"), Some(1));
        assert_eq!(matcher.find("ma"), Some(0));
        assert_eq!(matcher.find("male"), Some(0));
        assert_eq!(matcher.find("女"), Some(5));
        assert_eq!(matcher.find(""), Some(0));
    }

    #[test]
    fn declared_levels_are_validated_independently_of_observations() {
        let table = survexp_usr_table();
        assert_eq!(
            table.match_levels(1, &strings(&["F", "m"])).unwrap(),
            vec![2, 1]
        );
        assert!(
            table
                .match_levels(1, &strings(&["male", "unknown"]))
                .unwrap_err()
                .to_string()
                .contains("Levels do not match")
        );
        assert!(
            table
                .match_levels(0, &strings(&["1"]))
                .unwrap_err()
                .to_string()
                .contains("continuous variable")
        );
        assert!(table.match_levels(4, &[]).is_err());
        assert_eq!(table.match_levels(1, &[]).unwrap(), Vec::<usize>::new());
    }

    #[test]
    fn duplicate_dimension_identifiers_cannot_reuse_the_same_input() {
        let table = RateTable::try_new(
            vec![1, 1],
            strings(&["group", "group"]),
            vec![strings(&["a"]); 2],
            vec![None; 2],
            vec![DimType::Factor; 2],
            vec![0.1],
        )
        .unwrap();
        let error = match_ratetable(
            &table,
            &strings(&["group"]),
            &[RatetableColumn::Numeric(vec![1.0])],
        )
        .unwrap_err();
        assert!(error.to_string().contains("appears twice"));
    }

    #[test]
    fn us_year_axis_moves_entry_back_to_the_birthday() {
        let table = survexp_usr_table();
        let age = 9496.0 - (-8966.0);
        let mut r = ndarray::arr2(&[[age, 1.0, 1.0, 9496.0]]);
        align_us_year_axis(table, &mut r).unwrap();
        assert_eq!(r[[0, 3]], 9496.0 - 165.0);
        assert_eq!(r[[0, 0]], age);

        let mut plain = RateTable::try_new(
            vec![1],
            vec!["year".into()],
            vec![vec!["x".into()]],
            vec![Some(vec![0.0])],
            vec![DimType::UsYear],
            vec![0.1],
        )
        .unwrap();
        let mut r = ndarray::arr2(&[[1.0]]);
        assert!(align_us_year_axis(&plain, &mut r).is_err());
        plain.types[0] = DimType::Date;
        assert!(align_us_year_axis(&plain, &mut r).is_ok());
    }

    #[test]
    fn us_year_axis_rejects_unrepresentable_birth_dates() {
        let table = survexp_usr_table();
        for age in [f64::MAX, -f64::MAX] {
            let mut positions = ndarray::arr2(&[[age, 1.0, 1.0, 0.0]]);
            assert!(align_us_year_axis(table, &mut positions).is_err());
        }
    }

    #[test]
    fn errors_follow_r() {
        let table = survexp_usr_table();
        let err = |names: &[&str], columns: Vec<RatetableColumn>| {
            match_ratetable(table, &strings(names), &columns)
                .unwrap_err()
                .to_string()
        };
        let one = || RatetableColumn::Numeric(vec![1.0]);
        assert!(
            err(&["age", "sex", "year"], vec![one(), one(), one()])
                .contains("'race' needed by the ratetable was not found")
        );
        assert!(
            err(
                &["age", "sex", "race", "year", "age"],
                vec![one(), one(), one(), one(), one()]
            )
            .contains("appears twice")
        );
        assert!(
            err(
                &["age", "sex", "race", "year"],
                vec![
                    one(),
                    one(),
                    one(),
                    RatetableColumn::Labels(strings(&["x"]))
                ]
            )
            .contains("year must be a continuous variable")
        );
        assert!(
            err(
                &["age", "sex", "race", "year"],
                vec![
                    one(),
                    one(),
                    RatetableColumn::Labels(strings(&["green"])),
                    one()
                ]
            )
            .contains("Levels do not match")
        );
        assert!(
            err(
                &["age", "sex", "race", "year"],
                vec![one(), RatetableColumn::Numeric(vec![3.0]), one(), one()]
            )
            .contains("sex is out of range")
        );
        assert!(
            err(
                &["age", "sex", "race", "year"],
                vec![
                    one(),
                    one(),
                    one(),
                    RatetableColumn::Numeric(vec![1.0, 2.0])
                ]
            )
            .contains("same length")
        );
    }
}
