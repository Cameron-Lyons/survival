use crate::error::{SurvivalError, SurvivalResult};
use pyo3::prelude::*;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub struct StrataVariable {
    pub name: String,
    pub levels: Vec<String>,
    pub codes: Vec<Option<usize>>,
}

#[doc = " The strata factor."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct StrataResult {
    #[doc = " Zero-based stratum of each observation, `None` where any component"]
    #[doc = " is missing (and `na_group` is off)."]
    #[pyo3(get)]
    pub codes: Vec<Option<usize>>,
    #[doc = " Label of each observed stratum, in level order."]
    #[pyo3(get)]
    pub levels: Vec<String>,
    #[doc = " Number of observations in each stratum."]
    #[pyo3(get)]
    pub counts: Vec<usize>,
}

fn pad_to_common_width(labels: &mut [String]) {
    let width = labels.iter().map(|s| s.chars().count()).max().unwrap_or(0);
    for label in labels.iter_mut() {
        let short = width - label.chars().count();
        label.extend(std::iter::repeat_n(' ', short));
    }
}

pub fn strata(
    variables: &[StrataVariable],
    na_group: bool,
    shortlabel: bool,
    sep: &str,
) -> SurvivalResult<StrataResult> {
    let Some(first) = variables.first() else {
        return Err(SurvivalError::invalid_input(
            "strata needs at least one variable",
        ));
    };
    let n = first.codes.len();
    if variables.iter().any(|v| v.codes.len() != n) {
        return Err(SurvivalError::invalid_input(
            "all arguments must be the same length",
        ));
    }
    let mut labels: Vec<Vec<String>> = Vec::with_capacity(variables.len());
    let mut codes: Vec<Vec<Option<usize>>> = Vec::with_capacity(variables.len());
    for (k, variable) in variables.iter().enumerate() {
        if variable
            .codes
            .iter()
            .flatten()
            .any(|&code| code >= variable.levels.len())
        {
            return Err(SurvivalError::invalid_input(format!(
                "strata codes of {} exceed its level count",
                variable.name
            )));
        }
        let mut level_labels: Vec<String> = if shortlabel {
            variable.levels.clone()
        } else {
            variable
                .levels
                .iter()
                .map(|level| format!("{}={}", variable.name, level))
                .collect()
        };
        let mut level_codes = variable.codes.clone();
        if na_group && level_codes.iter().any(Option::is_none) {
            let na_code = variable.levels.len();
            level_labels.push(if shortlabel {
                "NA".to_string()
            } else {
                format!("{}=NA", variable.name)
            });
            for code in level_codes.iter_mut() {
                code.get_or_insert(na_code);
            }
        }
        if !shortlabel && k > 0 {
            pad_to_common_width(&mut level_labels);
        }
        labels.push(level_labels);
        codes.push(level_codes);
    }

    // Fast path 1: single variable — direct O(n + k) counting table without BTreeMap or Vec<usize> per row.
    if codes.len() == 1 {
        let var_codes = &codes[0];
        let var_labels = &labels[0];
        let k = var_labels.len();
        let mut level_counts = vec![0usize; k];
        for &c in var_codes {
            if let Some(code) = c {
                level_counts[code] += 1;
            }
        }
        let mut remap = vec![0usize; k];
        let mut levels = Vec::new();
        let mut counts = Vec::new();
        for lvl in 0..k {
            if level_counts[lvl] > 0 {
                remap[lvl] = levels.len();
                levels.push(var_labels[lvl].clone());
                counts.push(level_counts[lvl]);
            }
        }
        let out_codes = var_codes
            .iter()
            .map(|&c| c.map(|code| remap[code]))
            .collect();
        return Ok(StrataResult {
            codes: out_codes,
            levels,
            counts,
        });
    }

    // Fast path 2: multiple variables whose mixed-radix product fits in u64.
    let radices: Vec<u64> = labels.iter().map(|l| l.len().max(1) as u64).collect();
    if let Some(total) = radices.iter().try_fold(1u64, |acc, &r| acc.checked_mul(r)) {
        let row_keys: Vec<Option<u64>> = (0..n)
            .map(|row| {
                let mut key = 0u64;
                for (var_codes, &radix) in codes.iter().zip(&radices) {
                    key = key * radix + var_codes[row]? as u64;
                }
                Some(key)
            })
            .collect();
        let mut parts: Vec<&str> = vec![""; labels.len()];
        let mut format_combo = |mut rem: u64| {
            for k in (0..labels.len()).rev() {
                let r = radices[k];
                parts[k] = labels[k][(rem % r) as usize].as_str();
                rem /= r;
            }
            parts.join(sep)
        };
        if total <= 65_536 {
            let mut combo_counts = vec![0usize; total as usize];
            for key in row_keys.iter().flatten() {
                combo_counts[*key as usize] += 1;
            }
            let mut remap = vec![0usize; total as usize];
            let (mut levels, mut counts) = (Vec::new(), Vec::new());
            for (combo, &cnt) in combo_counts.iter().enumerate() {
                if cnt > 0 {
                    remap[combo] = levels.len();
                    levels.push(format_combo(combo as u64));
                    counts.push(cnt);
                }
            }
            let out_codes = row_keys
                .into_iter()
                .map(|k| k.map(|key| remap[key as usize]))
                .collect();
            return Ok(StrataResult {
                codes: out_codes,
                levels,
                counts,
            });
        }
        let mut observed: BTreeMap<u64, usize> = BTreeMap::new();
        for &key in row_keys.iter().flatten() {
            *observed.entry(key).or_insert(0) += 1;
        }
        let mut levels = Vec::with_capacity(observed.len());
        let mut counts = Vec::with_capacity(observed.len());
        let mut position: super::id_value::FxHashMap<u64, usize> =
            super::id_value::FxHashMap::with_capacity_and_hasher(
                observed.len(),
                Default::default(),
            );
        for (index, (&key, &count)) in observed.iter().enumerate() {
            levels.push(format_combo(key));
            counts.push(count);
            position.insert(key, index);
        }
        let out_codes = row_keys
            .into_iter()
            .map(|k| k.map(|key| position[&key]))
            .collect();
        return Ok(StrataResult {
            codes: out_codes,
            levels,
            counts,
        });
    }

    let mut observed: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
    let mut tuples: Vec<Option<Vec<usize>>> = Vec::with_capacity(n);
    for row in 0..n {
        let tuple: Option<Vec<usize>> = codes.iter().map(|c| c[row]).collect();
        if let Some(tuple) = &tuple {
            *observed.entry(tuple.clone()).or_insert(0) += 1;
        }
        tuples.push(tuple);
    }
    let mut levels = Vec::with_capacity(observed.len());
    let mut counts = Vec::with_capacity(observed.len());
    let mut position: BTreeMap<&Vec<usize>, usize> = BTreeMap::new();
    for (index, (tuple, count)) in observed.iter().enumerate() {
        let label: Vec<&str> = tuple
            .iter()
            .enumerate()
            .map(|(k, &code)| labels[k][code].as_str())
            .collect();
        levels.push(label.join(sep));
        counts.push(*count);
        position.insert(tuple, index);
    }
    let codes = tuples
        .iter()
        .map(|tuple| tuple.as_ref().map(|t| position[t]))
        .collect();
    Ok(StrataResult {
        codes,
        levels,
        counts,
    })
}

#[cfg(feature = "python")]
#[derive(Debug)]
pub(crate) struct PyStrataCodes(Vec<Option<usize>>);

#[cfg(feature = "python")]
fn try_extract_signed_int<'py, T>(obj: pyo3::Borrowed<'_, 'py, PyAny>) -> Option<Vec<Option<usize>>>
where
    T: numpy::Element + Copy + Into<i64>,
{
    use numpy::{PyArray1, PyArrayMethods, PyUntypedArrayMethods};

    let array = obj.cast::<PyArray1<T>>().ok()?;
    if !array.is_aligned() || array.strides()[0] % (std::mem::size_of::<T>() as isize) != 0 {
        return None;
    }
    let ro = array.readonly();
    if let Ok(slice) = ro.as_slice() {
        return Some(
            slice
                .iter()
                .map(|&v| usize::try_from(v.into()).ok())
                .collect(),
        );
    }
    let view = ro.as_array();
    let mut out = Vec::with_capacity(view.len());
    for &v in view {
        out.push(usize::try_from(v.into()).ok());
    }
    Some(out)
}

#[cfg(feature = "python")]
fn try_extract_unsigned_int<'py, T>(
    obj: pyo3::Borrowed<'_, 'py, PyAny>,
) -> Option<Vec<Option<usize>>>
where
    T: numpy::Element + Copy,
    usize: TryFrom<T>,
{
    use numpy::{PyArray1, PyArrayMethods, PyUntypedArrayMethods};

    let array = obj.cast::<PyArray1<T>>().ok()?;
    if !array.is_aligned() || array.strides()[0] % (std::mem::size_of::<T>() as isize) != 0 {
        return None;
    }
    let ro = array.readonly();
    if let Ok(slice) = ro.as_slice() {
        return Some(slice.iter().map(|&v| usize::try_from(v).ok()).collect());
    }
    let view = ro.as_array();
    let mut out = Vec::with_capacity(view.len());
    for &v in view {
        out.push(usize::try_from(v).ok());
    }
    Some(out)
}

#[cfg(feature = "python")]
impl<'py> FromPyObject<'_, 'py> for PyStrataCodes {
    type Error = PyErr;

    fn extract(obj: pyo3::Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if obj.is_exact_instance_of::<numpy::PyUntypedArray>()
            && let Some(codes) = try_extract_signed_int::<i64>(obj)
                .or_else(|| try_extract_signed_int::<i32>(obj))
                .or_else(|| try_extract_unsigned_int::<usize>(obj))
                .or_else(|| try_extract_unsigned_int::<u32>(obj))
                .or_else(|| try_extract_signed_int::<i16>(obj))
                .or_else(|| try_extract_signed_int::<i8>(obj))
        {
            return Ok(Self(codes));
        }
        Ok(Self(obj.extract()?))
    }
}

#[doc = " Python entry point of [`strata`]: parallel lists of names, level labels"]
#[doc = " and per-observation codes."]
#[cfg(feature = "python")]
#[pyfunction(name = "strata")]
#[pyo3(signature = (names, levels, codes, na_group=false, shortlabel=false, sep=", "))]
pub(crate) fn strata_py(
    py: Python<'_>,
    names: Vec<String>,
    levels: Vec<Vec<String>>,
    codes: Vec<PyStrataCodes>,
    na_group: bool,
    shortlabel: bool,
    sep: &str,
) -> PyResult<StrataResult> {
    if names.len() != levels.len() || names.len() != codes.len() {
        return Err(SurvivalError::invalid_input(
            "names, levels and codes must have one entry per variable",
        )
        .into());
    }
    let variables: Vec<StrataVariable> = names
        .into_iter()
        .zip(levels)
        .zip(codes)
        .map(|((name, levels), codes)| StrataVariable {
            name,
            levels,
            codes: codes.0,
        })
        .collect();
    Ok(py.detach(|| strata(&variables, na_group, shortlabel, sep))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn variable(name: &str, levels: &[&str], codes: &[Option<usize>]) -> StrataVariable {
        StrataVariable {
            name: name.to_string(),
            levels: levels.iter().map(|s| s.to_string()).collect(),
            codes: codes.to_vec(),
        }
    }

    #[test]
    fn single_variable_levels_are_named_and_counted() {
        let result = strata(
            &[variable(
                "x",
                &["1", "2", "3"],
                &[Some(1), Some(0), Some(1), Some(2), Some(0)],
            )],
            false,
            false,
            ", ",
        )
        .unwrap();
        assert_eq!(
            result.codes,
            vec![Some(1), Some(0), Some(1), Some(2), Some(0)]
        );
        assert_eq!(result.levels, vec!["x=1", "x=2", "x=3"]);
        assert_eq!(result.counts, vec![2, 2, 1]);
    }

    #[test]
    fn combinations_are_ordered_lexicographically_and_unused_ones_dropped() {
        let result = strata(
            &[
                variable("a", &["1", "2"], &[Some(1), Some(0), Some(1), None]),
                variable("b", &["x", "yy"], &[Some(1), Some(0), Some(0), Some(0)]),
            ],
            false,
            false,
            ", ",
        )
        .unwrap();
        assert_eq!(result.codes, vec![Some(2), Some(0), Some(1), None]);
        assert_eq!(result.levels, vec!["a=1, b=x ", "a=2, b=x ", "a=2, b=yy"]);
        assert_eq!(result.counts, vec![1, 1, 1]);

        let short = strata(
            &[
                variable("a", &["1", "2"], &[Some(1), Some(0)]),
                variable("b", &["x", "yy"], &[Some(1), Some(0)]),
            ],
            false,
            true,
            "/",
        )
        .unwrap();
        assert_eq!(short.levels, vec!["1/x", "2/yy"]);
    }

    #[test]
    fn na_group_adds_a_level() {
        let result = strata(
            &[variable("g", &["a"], &[Some(0), None, None])],
            true,
            false,
            ", ",
        )
        .unwrap();
        assert_eq!(result.codes, vec![Some(0), Some(1), Some(1)]);
        assert_eq!(result.levels, vec!["g=a", "g=NA"]);
        assert_eq!(result.counts, vec![1, 2]);
    }

    #[test]
    fn rejects_bad_shapes() {
        assert!(strata(&[], false, false, ", ").is_err());
        assert!(
            strata(
                &[
                    variable("a", &["1"], &[Some(0), Some(0)]),
                    variable("b", &["1"], &[Some(0)])
                ],
                false,
                false,
                ", "
            )
            .is_err()
        );
        assert!(strata(&[variable("a", &["1"], &[Some(1)])], false, false, ", ").is_err());
    }
}

#[cfg(all(test, feature = "python"))]
mod python_tests {
    use super::*;
    use pyo3::ffi::c_str;
    use pyo3::types::PyDict;

    #[test]
    fn py_strata_codes_handles_unaligned_and_masked_arrays() {
        Python::initialize();
        Python::attach(|py| {
            let globals = PyDict::new(py);
            py.run(
                c_str!(
                    r#"
import numpy as np
dt8 = np.dtype([("pad", "u1"), ("code", "i8")], align=False)
buf8 = np.empty(4, dtype=dt8)
buf8["pad"] = 0x7f
buf8["code"] = [0, 1, 0, 1]
unaligned_i64 = buf8["code"]

dt4 = np.dtype([("pad", "u1"), ("code", "i4")], align=False)
buf4 = np.empty(4, dtype=dt4)
buf4["pad"] = 0x7f
buf4["code"] = [1, 0, 1, 0]
unaligned_i32 = buf4["code"]

aligned_i64 = np.array([0, 1, 1, 0], dtype=np.int64)
aligned_i32 = np.array([1, 0, 0, 1], dtype=np.int32)
masked_i64 = np.ma.array([0, 1, 0], dtype=np.int64, mask=[False, True, False])
masked_i32 = np.ma.array([0, 1, 0], dtype=np.int32, mask=[False, True, False])
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();

            for (name, expected) in [
                ("unaligned_i64", vec![Some(0), Some(1), Some(0), Some(1)]),
                ("unaligned_i32", vec![Some(1), Some(0), Some(1), Some(0)]),
                ("aligned_i64", vec![Some(0), Some(1), Some(1), Some(0)]),
                ("aligned_i32", vec![Some(1), Some(0), Some(0), Some(1)]),
            ] {
                let got: PyStrataCodes =
                    globals.get_item(name).unwrap().unwrap().extract().unwrap();
                assert_eq!(got.0, expected, "{name}");
            }
            for name in ["masked_i64", "masked_i32"] {
                let err = globals
                    .get_item(name)
                    .unwrap()
                    .unwrap()
                    .extract::<PyStrataCodes>()
                    .unwrap_err();
                assert!(
                    err.is_instance_of::<pyo3::exceptions::PyTypeError>(py),
                    "{name}"
                );
            }
        });
    }
}
