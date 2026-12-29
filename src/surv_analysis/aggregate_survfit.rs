use super::aggregate_arithmetic::{r_mean, r_row_mean, r_sum};
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatArray3, FloatMatrix};
use crate::internal::validation::validate_length;
use ndarray::{Array2, Array3};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::cmp::Ordering;

const PARALLEL_WORK_THRESHOLD: usize = 16_384;
const DIRECT_TABLE_LIMIT: usize = 262_144;
const NEG_ZERO_BITS: u64 = (-0.0_f64).to_bits();

/// Floyd-Rivest selection on a NaN-free, `-0.0`-free slice of `f64` using hardware FP `<`.
fn floyd_rivest_select(slice: &mut [f64], k: usize) {
    let mut left = 0usize;
    let mut right = slice.len() - 1;
    while right > left {
        if right - left > 600 {
            let n = (right - left + 1) as f64;
            let i = (k - left + 1) as f64;
            let z = n.ln();
            let s = 0.5 * (2.0 * z / 3.0).exp();
            let sd = 0.5 * (z * s * (n - s) / n).sqrt() * if i < n / 2.0 { -1.0 } else { 1.0 };
            let new_left = (k as f64 - i * s / n + sd).floor().max(left as f64) as usize;
            let new_right = (k as f64 + (n - i) * s / n + sd).floor().min(right as f64) as usize;
            floyd_rivest_select(&mut slice[new_left..=new_right], k - new_left);
            // Fall through to partition around slice[k].
        } else {
            let sub = &mut slice[left..=right];
            sub.select_nth_unstable_by(k - left, |a, b| {
                if a < b {
                    Ordering::Less
                } else if a > b {
                    Ordering::Greater
                } else {
                    Ordering::Equal
                }
            });
            return;
        }

        let t = slice[k];
        let mut i = left;
        let mut j = right;
        slice.swap(left, k);
        if slice[right] > t {
            slice.swap(left, right);
        }
        while i < j {
            slice.swap(i, j);
            i += 1;
            j -= 1;
            while slice[i] < t {
                i += 1;
            }
            while slice[j] > t {
                j -= 1;
            }
        }
        if slice[left] == t {
            slice.swap(left, j);
        } else {
            j += 1;
            slice.swap(j, right);
        }
        if j <= k {
            left = j + 1;
        }
        if k <= j {
            right = j.saturating_sub(1);
        }
    }
}

fn fast_median(values: &mut [f64], has_nan: bool, has_neg_zero: bool) -> f64 {
    if has_nan {
        return f64::NAN;
    }
    let half = values.len() / 2;
    let even = values.len().is_multiple_of(2);
    if has_neg_zero {
        let (lower, middle, _) = values.select_nth_unstable_by(half, f64::total_cmp);
        if even {
            let lower = lower
                .iter()
                .copied()
                .max_by(f64::total_cmp)
                .expect("an even group has a lower middle value");
            (lower + *middle) / 2.0
        } else {
            *middle
        }
    } else {
        floyd_rivest_select(values, half);
        let middle = values[half];
        if even {
            let lower = values[..half]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            (lower + middle) / 2.0
        } else {
            middle
        }
    }
}

const MAX_SAFE_NORMAL: f64 = f64::MAX / 4.0;

#[derive(Clone, Copy)]
struct NormalAcc {
    sum: f64,
    correction: f64,
    /// Bit 0: saw positive, Bit 1: saw negative, Bit 2: saw subnormal/non-finite/oversized.
    flags: u32,
}

impl NormalAcc {
    const ZERO: Self = Self {
        sum: 0.0,
        correction: 0.0,
        flags: 0,
    };

    #[inline(always)]
    fn push(&mut self, value: f64) {
        let av = value.abs();
        let bad = (av < f64::MIN_POSITIVE && av != 0.0) || av > MAX_SAFE_NORMAL || av.is_nan();
        self.flags |=
            u32::from(value > 0.0) | (u32::from(value < 0.0) << 1) | (u32::from(bad) << 2);
        let next = self.sum + value;
        let diff = if self.sum.abs() >= av {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.correction += diff;
        self.sum = next;
    }

    #[inline]
    fn is_mixed_or_bad(&self) -> bool {
        (self.flags & 4) != 0 || (self.flags & 3) == 3
    }

    #[inline]
    fn finish_sum(&self, count: usize) -> Option<f64> {
        if self.is_mixed_or_bad()
            || count > 1 << 20
            || !self.sum.is_finite()
            || self.sum.abs() > MAX_SAFE_NORMAL
        {
            return None;
        }
        Some(self.sum + self.correction)
    }

    #[inline]
    fn finish_mean(&self, count: usize) -> Option<f64> {
        if self.is_mixed_or_bad()
            || count <= 2
            || count > 1 << 20
            || !self.sum.is_finite()
            || self.sum.abs() > MAX_SAFE_NORMAL
            || !self.correction.is_finite()
        {
            return None;
        }
        let n = count as f64;
        let mean = self.sum / n + self.correction / n;
        if self.sum != 0.0 && !mean.is_normal() {
            return None;
        }
        Some(mean)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AggregateFun {
    #[default]
    DefaultMean,
    Mean,
    Median,
    Min,
    Max,
    Sum,
}

impl AggregateFun {
    pub fn parse(name: &str) -> SurvivalResult<Self> {
        match name {
            "mean" => Ok(Self::Mean),
            "median" => Ok(Self::Median),
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            "sum" => Ok(Self::Sum),
            other => Err(SurvivalError::invalid_input(format!(
                "FUN must be one of mean, median, min, max or sum; got {other:?}"
            ))),
        }
    }

    #[cfg(test)]
    fn apply(self, values: &mut [f64]) -> f64 {
        if matches!(self, Self::DefaultMean | Self::Mean) {
            return r_mean(values);
        }
        if self == Self::Sum {
            return r_sum(values);
        }
        let mut has_nan = false;
        let mut has_neg_zero = false;
        for &value in values.iter() {
            if value.is_nan() {
                has_nan = true;
                break;
            }
            if value.to_bits() == NEG_ZERO_BITS {
                has_neg_zero = true;
            }
        }
        if has_nan {
            return f64::NAN;
        }
        match self {
            Self::DefaultMean | Self::Mean | Self::Sum => {
                unreachable!("handled before the NaN scan")
            }
            Self::Median => fast_median(values, false, has_neg_zero),
            Self::Min => values.iter().copied().fold(f64::INFINITY, f64::min),
            Self::Max => values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        }
    }
}

#[doc = " One element of R's `by` list after `as.factor`: a level code per data"]
#[doc = " column (`codes[j]` indexes `levels`) and, for a named list, the element's"]
#[doc = " name."]
#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct GroupingFactor {
    #[pyo3(get)]
    pub name: Option<String>,
    #[pyo3(get)]
    pub codes: Vec<usize>,
    #[pyo3(get)]
    pub levels: Vec<String>,
}

impl GroupingFactor {
    pub fn try_new(
        codes: Vec<usize>,
        levels: Vec<String>,
        name: Option<String>,
    ) -> SurvivalResult<Self> {
        let factor = Self {
            name,
            codes,
            levels,
        };
        factor.validate_codes()?;
        Ok(factor)
    }

    fn validate_codes(&self) -> SurvivalResult<()> {
        if let Some((index, &code)) = self
            .codes
            .iter()
            .enumerate()
            .find(|&(_, &code)| code >= self.levels.len())
        {
            return Err(SurvivalError::invalid_input(format!(
                "by: level code {code} at index {index} is not below the number of levels {}",
                self.levels.len()
            )));
        }
        Ok(())
    }
}

#[pymethods]
impl GroupingFactor {
    #[new]
    #[pyo3(signature = (codes, levels, name=None))]
    pub fn new(codes: Vec<usize>, levels: Vec<String>, name: Option<String>) -> PyResult<Self> {
        Ok(Self::try_new(codes, levels, name)?)
    }
}

#[doc = " The `newdata` of the aggregated object: one row per group with the level"]
#[doc = " label of every grouping variable."]
#[derive(Debug, Clone, PartialEq, Eq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct AggregateGroups {
    #[doc = " The column names: the names of `by`, `Group.k` for an unnamed element"]
    #[doc = " of a list, or the single column `aggregate` for a bare vector."]
    #[pyo3(get)]
    pub names: Vec<String>,
    #[doc = " `labels[group][column]`."]
    #[pyo3(get)]
    pub labels: Vec<Vec<String>>,
}

#[doc = " The collapsed columns of the aggregated survfit object."]
#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct AggregateSurvfitResult {
    #[doc = " `surv[time][group]`; absent when the object had no `surv`."]
    #[pyo3(get)]
    pub surv: Option<Vec<Vec<f64>>>,
    #[doc = " `pstate[time][group][state]`; absent when the object had no `pstate`."]
    #[pyo3(get)]
    pub pstate: Option<Vec<Vec<Vec<f64>>>>,
    #[doc = " The group labels; `None` without `by` (or when every column falls"]
    #[doc = " in one group), where R drops the group dimension and `newdata`."]
    #[pyo3(get)]
    pub newdata: Option<AggregateGroups>,
}

struct Grouping {
    group_of: Vec<u32>,
    counts: Vec<usize>,
    positions: Vec<u32>,
    bounds: Vec<usize>,
    n_data: usize,
    n_groups: usize,
    newdata: Option<AggregateGroups>,
}

impl Grouping {
    fn new(
        n_data: usize,
        index: Vec<u32>,
        counts: Option<Vec<usize>>,
        n_groups: usize,
        newdata: Option<AggregateGroups>,
        need_positions: bool,
    ) -> Self {
        let counts = counts.unwrap_or_else(|| {
            let mut c = vec![0usize; n_groups];
            if n_groups == 1 {
                c[0] = n_data;
            } else {
                for &g in &index {
                    c[g as usize] += 1;
                }
            }
            c
        });
        let mut bounds = vec![0usize; n_groups + 1];
        for g in 0..n_groups {
            bounds[g + 1] = bounds[g] + counts[g];
        }
        let positions = if need_positions && n_groups > 1 {
            let mut next: Vec<u32> = bounds[..n_groups].iter().map(|&b| b as u32).collect();
            index
                .iter()
                .map(|&group| {
                    let slot = &mut next[group as usize];
                    let position = *slot;
                    *slot += 1;
                    position
                })
                .collect()
        } else {
            Vec::new()
        };
        Self {
            group_of: index,
            counts,
            positions,
            bounds,
            n_data,
            n_groups,
            newdata,
        }
    }
}

fn data_margin(surv: Option<&Array2<f64>>, pstate: Option<&Array3<f64>>) -> SurvivalResult<usize> {
    match (surv, pstate) {
        (None, None) => Err(SurvivalError::invalid_input(
            "aggregate.survfit needs a surv or a pstate matrix",
        )),
        (Some(surv), None) => Ok(surv.ncols()),
        (None, Some(pstate)) => Ok(pstate.dim().1),
        (Some(surv), Some(pstate)) => {
            let (n_time, n_data, _) = pstate.dim();
            validate_length(surv.nrows(), n_time, "pstate times")?;
            validate_length(surv.ncols(), n_data, "pstate data margin")?;
            Ok(n_data)
        }
    }
}

fn grouping(
    by: &[GroupingFactor],
    n_data: usize,
    need_positions: bool,
) -> SurvivalResult<Grouping> {
    if by.is_empty() {
        return Ok(Grouping::new(
            n_data,
            Vec::new(),
            Some(vec![n_data]),
            1,
            None,
            false,
        ));
    }
    for factor in by {
        validate_length(n_data, factor.codes.len(), "by")?;
        factor.validate_codes()?;
    }
    let (index, counts, labels) = group_combinations(by, n_data);
    if labels.len() == 1 {
        return Ok(Grouping::new(
            n_data,
            Vec::new(),
            Some(vec![n_data]),
            1,
            None,
            false,
        ));
    }

    let names: Vec<String> = if by.len() == 1 && by[0].name.is_none() {
        vec!["aggregate".to_string()]
    } else {
        by.iter()
            .enumerate()
            .map(|(k, factor)| {
                factor
                    .name
                    .clone()
                    .unwrap_or_else(|| format!("Group.{}", k + 1))
            })
            .collect()
    };
    Ok(Grouping::new(
        n_data,
        index,
        counts,
        labels.len(),
        Some(AggregateGroups { names, labels }),
        need_positions,
    ))
}

fn group_combinations(
    by: &[GroupingFactor],
    n_data: usize,
) -> (Vec<u32>, Option<Vec<usize>>, Vec<Vec<String>>) {
    let mut stride = 1usize;
    for factor in by {
        let Some(next_stride) = stride.checked_mul(factor.levels.len()) else {
            let (index, labels) = group_combinations_by_tuple(by, n_data);
            return (index, None, labels);
        };
        stride = next_stride;
    }

    let keys: std::borrow::Cow<'_, [usize]> = if let [factor] = by {
        std::borrow::Cow::Borrowed(&factor.codes)
    } else {
        let mut keys = vec![0usize; n_data];
        let mut s = 1usize;
        for factor in by {
            if s == 1 {
                keys.copy_from_slice(&factor.codes);
            } else {
                for (key, &code) in keys.iter_mut().zip(&factor.codes) {
                    *key += code * s;
                }
            }
            s *= factor.levels.len();
        }
        std::borrow::Cow::Owned(keys)
    };

    let decode_label = |mut rest: usize| -> Vec<String> {
        by.iter()
            .map(|factor| {
                let code = rest % factor.levels.len();
                rest /= factor.levels.len();
                factor.levels[code].clone()
            })
            .collect()
    };

    if stride <= n_data.max(65_536) && stride <= DIRECT_TABLE_LIMIT {
        let mut raw_counts = vec![0usize; stride];
        for &key in keys.iter() {
            raw_counts[key] += 1;
        }
        let mut remap = vec![0u32; stride];
        let mut counts = Vec::new();
        let mut labels = Vec::new();
        let mut identity = true;
        for (key, &cnt) in raw_counts.iter().enumerate() {
            if cnt > 0 {
                let g = labels.len();
                if g != key {
                    identity = false;
                }
                remap[key] = g as u32;
                counts.push(cnt);
                labels.push(decode_label(key));
            }
        }
        let index: Vec<u32> = if identity {
            keys.iter().map(|&k| k as u32).collect()
        } else {
            keys.iter().map(|&key| remap[key]).collect()
        };
        return (index, Some(counts), labels);
    }

    let mut present = keys.to_vec();
    present.sort_unstable();
    present.dedup();
    let index: Vec<u32> = keys
        .iter()
        .map(|key| present.binary_search(key).expect("every key is present") as u32)
        .collect();
    let labels = present.iter().map(|&key| decode_label(key)).collect();
    (index, None, labels)
}

fn group_combinations_by_tuple(
    by: &[GroupingFactor],
    n_data: usize,
) -> (Vec<u32>, Vec<Vec<String>>) {
    let mut order: Vec<usize> = (0..n_data).collect();
    order.sort_unstable_by(|&a, &b| {
        by.iter()
            .rev()
            .map(|factor| factor.codes[a])
            .cmp(by.iter().rev().map(|factor| factor.codes[b]))
    });
    let mut index = vec![0u32; n_data];
    let mut labels = Vec::new();
    for (position, &row) in order.iter().enumerate() {
        if position == 0
            || by
                .iter()
                .any(|factor| factor.codes[row] != factor.codes[order[position - 1]])
        {
            labels.push(
                by.iter()
                    .map(|factor| factor.levels[factor.codes[row]].clone())
                    .collect(),
            );
        }
        index[row] = (labels.len() - 1) as u32;
    }
    (index, labels)
}

fn gather(grouping: &Grouping, column: impl Fn(usize) -> f64, scratch: &mut [f64]) {
    if grouping.n_groups == 1 {
        for (j, slot) in scratch.iter_mut().enumerate() {
            *slot = column(j);
        }
    } else {
        for (j, &position) in grouping.positions.iter().enumerate() {
            scratch[position as usize] = column(j);
        }
    }
}

fn collapse<E>(
    grouping: &Grouping,
    fun: &mut impl FnMut(&mut [f64]) -> Result<f64, E>,
    column: impl Fn(usize) -> f64,
    scratch: &mut [f64],
) -> Result<Vec<f64>, E> {
    gather(grouping, column, scratch);
    grouping
        .bounds
        .windows(2)
        .map(|range| fun(&mut scratch[range[0]..range[1]]))
        .collect()
}

fn prepare_grouping(
    surv: Option<&Array2<f64>>,
    pstate: Option<&Array3<f64>>,
    by: &[GroupingFactor],
    need_positions: bool,
) -> SurvivalResult<Grouping> {
    let n_data = data_margin(surv, pstate)?;
    if n_data == 0 {
        return Err(SurvivalError::invalid_input(
            "survfit object does not have a 'data' margin",
        ));
    }
    grouping(by, n_data, need_positions)
}

#[derive(Clone, Copy)]
enum CurveComponent {
    Survival,
    StateProbabilities,
}

fn aggregate_curves<E>(
    surv: Option<&Array2<f64>>,
    pstate: Option<&Array3<f64>>,
    grouping: Grouping,
    scratch: &mut [f64],
    fun: &mut impl FnMut(CurveComponent, &mut [f64]) -> Result<f64, E>,
    state_first: bool,
) -> Result<AggregateSurvfitResult, E> {
    let surv = surv
        .map(|surv| {
            let n_data = surv.ncols();
            if let Some(slice) = surv.as_slice() {
                (0..surv.nrows())
                    .map(|t| {
                        let row = &slice[t * n_data..(t + 1) * n_data];
                        if grouping.n_groups == 1 {
                            scratch[..n_data].copy_from_slice(row);
                        } else {
                            for (&v, &pos) in row.iter().zip(grouping.positions.iter()) {
                                scratch[pos as usize] = v;
                            }
                        }
                        grouping
                            .bounds
                            .windows(2)
                            .map(|range| {
                                fun(CurveComponent::Survival, &mut scratch[range[0]..range[1]])
                            })
                            .collect()
                    })
                    .collect::<Result<Vec<_>, E>>()
            } else {
                (0..surv.nrows())
                    .map(|t| {
                        collapse(
                            &grouping,
                            &mut |values| fun(CurveComponent::Survival, values),
                            |j| surv[[t, j]],
                            scratch,
                        )
                    })
                    .collect::<Result<Vec<_>, E>>()
            }
        })
        .transpose()?;
    let pstate = pstate
        .map(|pstate| {
            let (n_time, _, n_state) = pstate.dim();
            if n_time == 0 {
                return Ok(Vec::new());
            }
            let mut result: Vec<_> = (0..n_time)
                .map(|_| vec![vec![0.0; n_state]; grouping.n_groups])
                .collect();
            if state_first {
                for s in 0..n_state {
                    for (t, row) in result.iter_mut().enumerate() {
                        let values = collapse(
                            &grouping,
                            &mut |values| fun(CurveComponent::StateProbabilities, values),
                            |j| pstate[[t, j, s]],
                            scratch,
                        )?;
                        for (group, value) in row.iter_mut().zip(values) {
                            group[s] = value;
                        }
                    }
                }
            } else {
                for (t, row) in result.iter_mut().enumerate() {
                    for s in 0..n_state {
                        let values = collapse(
                            &grouping,
                            &mut |values| fun(CurveComponent::StateProbabilities, values),
                            |j| pstate[[t, j, s]],
                            scratch,
                        )?;
                        for (group, value) in row.iter_mut().zip(values) {
                            group[s] = value;
                        }
                    }
                }
            }
            Ok(result)
        })
        .transpose()?;
    Ok(AggregateSurvfitResult {
        surv,
        pstate,
        newdata: grouping.newdata,
    })
}

#[inline]
fn median_of_scattered_groups(
    grouping: &Grouping,
    scratch: &mut [f64],
    any_nan: bool,
    any_neg_zero: bool,
) -> Vec<f64> {
    let n_groups = grouping.n_groups;
    if !any_nan && !any_neg_zero {
        (0..n_groups)
            .map(|g| {
                let start = grouping.bounds[g];
                let end = grouping.bounds[g + 1];
                fast_median(&mut scratch[start..end], false, false)
            })
            .collect()
    } else {
        (0..n_groups)
            .map(|g| {
                let start = grouping.bounds[g];
                let end = grouping.bounds[g + 1];
                let slice = &mut scratch[start..end];
                let mut g_nan = false;
                let mut g_neg_zero = false;
                for &v in slice.iter() {
                    if v.is_nan() {
                        g_nan = true;
                        break;
                    }
                    if v.to_bits() == NEG_ZERO_BITS {
                        g_neg_zero = true;
                    }
                }
                fast_median(slice, g_nan, g_neg_zero)
            })
            .collect()
    }
}

#[inline]
fn reduce_sum_or_mean(
    grouping: &Grouping,
    n_data: usize,
    read: impl Fn(usize) -> f64,
    is_mean: bool,
    use_row_mean: bool,
) -> Vec<f64> {
    let finish = |acc: &NormalAcc, count: usize| {
        if is_mean {
            acc.finish_mean(count)
        } else {
            acc.finish_sum(count)
        }
    };
    let fallback = |vals: &[f64]| {
        if !is_mean {
            r_sum(vals)
        } else if use_row_mean {
            r_row_mean(vals)
        } else {
            r_mean(vals)
        }
    };
    let n_groups = grouping.n_groups;
    if n_groups == 1 {
        let mut acc = NormalAcc::ZERO;
        for j in 0..n_data {
            acc.push(read(j));
        }
        if let Some(val) = finish(&acc, n_data) {
            vec![val]
        } else {
            let vals: Vec<f64> = (0..n_data).map(&read).collect();
            vec![fallback(&vals)]
        }
    } else {
        let mut accs = vec![NormalAcc::ZERO; n_groups];
        for (j, &g) in grouping.group_of.iter().enumerate() {
            accs[g as usize].push(read(j));
        }
        let mut out = vec![0.0; n_groups];
        let mut needs_fallback = vec![false; n_groups];
        let mut any_fallback = false;
        for g in 0..n_groups {
            if let Some(val) = finish(&accs[g], grouping.counts[g]) {
                out[g] = val;
            } else {
                needs_fallback[g] = true;
                any_fallback = true;
            }
        }
        if any_fallback {
            let mut bufs: Vec<Vec<f64>> = (0..n_groups)
                .map(|g| {
                    if needs_fallback[g] {
                        Vec::with_capacity(grouping.counts[g])
                    } else {
                        Vec::new()
                    }
                })
                .collect();
            for (j, &g) in grouping.group_of.iter().enumerate() {
                let gu = g as usize;
                if needs_fallback[gu] {
                    bufs[gu].push(read(j));
                }
            }
            for g in 0..n_groups {
                if needs_fallback[g] {
                    out[g] = if is_mean {
                        r_mean(&bufs[g])
                    } else {
                        r_sum(&bufs[g])
                    };
                }
            }
        }
        out
    }
}

#[inline]
fn reduce_minmax(
    grouping: &Grouping,
    n_data: usize,
    read: impl Fn(usize) -> f64,
    is_max: bool,
) -> Vec<f64> {
    let init = if is_max {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    let step = |a: f64, b: f64| if is_max { a.max(b) } else { a.min(b) };
    let n_groups = grouping.n_groups;
    if n_groups == 1 {
        let mut best = init;
        for j in 0..n_data {
            let v = read(j);
            if v.is_nan() {
                return vec![f64::NAN];
            }
            best = step(best, v);
        }
        vec![best]
    } else {
        let mut best = vec![init; n_groups];
        let mut has_nan = vec![false; n_groups];
        for (j, &g) in grouping.group_of.iter().enumerate() {
            let v = read(j);
            let gu = g as usize;
            if v.is_nan() {
                has_nan[gu] = true;
            } else {
                best[gu] = step(best[gu], v);
            }
        }
        for g in 0..n_groups {
            if has_nan[g] {
                best[g] = f64::NAN;
            }
        }
        best
    }
}

#[inline]
fn reduce_row_builtin(
    grouping: &Grouping,
    fun: AggregateFun,
    use_row_mean: bool,
    n_data: usize,
    read: impl Fn(usize) -> f64,
    scratch: &mut Vec<f64>,
) -> Vec<f64> {
    let n_groups = grouping.n_groups;
    match fun {
        AggregateFun::Median => {
            if scratch.len() < n_data {
                scratch.resize(n_data, 0.0);
            }
            if n_groups == 1 {
                let mut has_nan = false;
                let mut has_neg_zero = false;
                for (j, slot) in scratch.iter_mut().enumerate().take(n_data) {
                    let v = read(j);
                    if v.is_nan() {
                        has_nan = true;
                        break;
                    }
                    if v.to_bits() == NEG_ZERO_BITS {
                        has_neg_zero = true;
                    }
                    *slot = v;
                }
                vec![fast_median(&mut scratch[..n_data], has_nan, has_neg_zero)]
            } else {
                let mut any_nan = false;
                let mut any_neg_zero = false;
                for (j, &pos) in grouping.positions.iter().enumerate() {
                    let v = read(j);
                    scratch[pos as usize] = v;
                    if v.is_nan() {
                        any_nan = true;
                    } else if v.to_bits() == NEG_ZERO_BITS {
                        any_neg_zero = true;
                    }
                }
                median_of_scattered_groups(grouping, scratch, any_nan, any_neg_zero)
            }
        }
        AggregateFun::Sum => reduce_sum_or_mean(grouping, n_data, read, false, false),
        AggregateFun::DefaultMean | AggregateFun::Mean => {
            reduce_sum_or_mean(grouping, n_data, read, true, use_row_mean)
        }
        AggregateFun::Min => reduce_minmax(grouping, n_data, read, false),
        AggregateFun::Max => reduce_minmax(grouping, n_data, read, true),
    }
}

pub fn aggregate_survfit(
    surv: Option<&Array2<f64>>,
    pstate: Option<&Array3<f64>>,
    by: &[GroupingFactor],
    fun: AggregateFun,
) -> SurvivalResult<AggregateSurvfitResult> {
    let need_positions = fun == AggregateFun::Median;
    let grouping = prepare_grouping(surv, pstate, by, need_positions)?;
    let n_data = grouping.n_data;
    let n_groups = grouping.n_groups;
    let use_row_mean = fun == AggregateFun::DefaultMean && n_groups == 1;
    let init_scratch = || {
        if need_positions {
            vec![0.0; n_data]
        } else {
            Vec::new()
        }
    };

    let surv_out = surv.map(|surv| {
        let n_time = surv.nrows();
        let contiguous = surv.as_slice();
        let run_row = |t: usize, scratch: &mut Vec<f64>| {
            if let Some(slice) = contiguous {
                let row = &slice[t * n_data..(t + 1) * n_data];
                if fun == AggregateFun::Median && n_groups == 1 {
                    if scratch.len() < n_data {
                        scratch.resize(n_data, 0.0);
                    }
                    let mut has_neg_zero = false;
                    for &v in row {
                        if v.is_nan() {
                            return vec![f64::NAN];
                        }
                        if v.to_bits() == NEG_ZERO_BITS {
                            has_neg_zero = true;
                        }
                    }
                    scratch[..n_data].copy_from_slice(row);
                    return vec![fast_median(&mut scratch[..n_data], false, has_neg_zero)];
                }
                reduce_row_builtin(&grouping, fun, use_row_mean, n_data, |j| row[j], scratch)
            } else {
                reduce_row_builtin(
                    &grouping,
                    fun,
                    use_row_mean,
                    n_data,
                    |j| surv[[t, j]],
                    scratch,
                )
            }
        };
        if n_time > 1
            && n_time * n_data >= PARALLEL_WORK_THRESHOLD
            && rayon::current_num_threads() > 1
        {
            (0..n_time)
                .into_par_iter()
                .map_init(init_scratch, |scratch, t| run_row(t, scratch))
                .collect()
        } else {
            let mut scratch = init_scratch();
            (0..n_time).map(|t| run_row(t, &mut scratch)).collect()
        }
    });

    let pstate_out = pstate.map(|pstate| {
        let (n_time, _, n_state) = pstate.dim();
        if n_time == 0 {
            return Vec::new();
        }
        let contiguous = pstate.as_slice();
        // Fast fused single-pass deinterleave + scatter for contiguous C-order pstate median.
        if fun == AggregateFun::Median
            && (2..=8).contains(&n_state)
            && let Some(slice) = contiguous
            && n_time * n_data * n_state >= PARALLEL_WORK_THRESHOLD
            && rayon::current_num_threads() > 1
        {
            let stride_t = n_data * n_state;
            let positions = &grouping.positions;
            return (0..n_time)
                .into_par_iter()
                .map_init(
                    || vec![0.0_f64; n_state * n_data],
                    |buf, t| {
                        let t_slice = &slice[t * stride_t..(t + 1) * stride_t];
                        let mut any_nan = [false; 8];
                        let mut any_neg_zero = [false; 8];
                        if n_groups == 1 {
                            for (j, chunk) in t_slice.chunks_exact(n_state).enumerate() {
                                for s in 0..n_state {
                                    let v = chunk[s];
                                    buf[s * n_data + j] = v;
                                    if v.is_nan() {
                                        any_nan[s] = true;
                                    } else if v.to_bits() == NEG_ZERO_BITS {
                                        any_neg_zero[s] = true;
                                    }
                                }
                            }
                        } else if n_state == 3 {
                            let (b0, rest) = buf.split_at_mut(n_data);
                            let (b1, b2) = rest.split_at_mut(n_data);
                            let b2 = &mut b2[..n_data];
                            for (chunk, &pos) in t_slice.chunks_exact(3).zip(positions.iter()) {
                                let p = pos as usize;
                                for (s, (&v, dst)) in chunk
                                    .iter()
                                    .zip([&mut b0[p], &mut b1[p], &mut b2[p]])
                                    .enumerate()
                                {
                                    *dst = v;
                                    if v.is_nan() {
                                        any_nan[s] = true;
                                    } else if v.to_bits() == NEG_ZERO_BITS {
                                        any_neg_zero[s] = true;
                                    }
                                }
                            }
                        } else {
                            for (chunk, &pos) in t_slice.chunks_exact(n_state).zip(positions.iter())
                            {
                                let p = pos as usize;
                                for s in 0..n_state {
                                    let v = chunk[s];
                                    buf[s * n_data + p] = v;
                                    if v.is_nan() {
                                        any_nan[s] = true;
                                    } else if v.to_bits() == NEG_ZERO_BITS {
                                        any_neg_zero[s] = true;
                                    }
                                }
                            }
                        }
                        let mut time_row = vec![vec![0.0; n_state]; n_groups];
                        for s in 0..n_state {
                            let s_buf = &mut buf[s * n_data..(s + 1) * n_data];
                            let vals = if n_groups == 1 {
                                vec![fast_median(s_buf, any_nan[s], any_neg_zero[s])]
                            } else {
                                median_of_scattered_groups(
                                    &grouping,
                                    s_buf,
                                    any_nan[s],
                                    any_neg_zero[s],
                                )
                            };
                            for (group, val) in time_row.iter_mut().zip(vals) {
                                group[s] = val;
                            }
                        }
                        time_row
                    },
                )
                .collect();
        }

        let run_cell = |t: usize, s: usize, scratch: &mut Vec<f64>| {
            if let Some(slice) = contiguous {
                let base = t * n_data * n_state + s;
                reduce_row_builtin(
                    &grouping,
                    fun,
                    false,
                    n_data,
                    |j| slice[base + j * n_state],
                    scratch,
                )
            } else {
                reduce_row_builtin(
                    &grouping,
                    fun,
                    false,
                    n_data,
                    |j| pstate[[t, j, s]],
                    scratch,
                )
            }
        };
        let total_cells = n_time * n_state;
        let cells: Vec<Vec<f64>> = if total_cells > 1
            && total_cells * n_data >= PARALLEL_WORK_THRESHOLD
            && rayon::current_num_threads() > 1
        {
            (0..total_cells)
                .into_par_iter()
                .map_init(init_scratch, |scratch, cell| {
                    run_cell(cell / n_state, cell % n_state, scratch)
                })
                .collect()
        } else {
            let mut scratch = init_scratch();
            (0..total_cells)
                .map(|cell| run_cell(cell / n_state, cell % n_state, &mut scratch))
                .collect()
        };
        let mut result: Vec<_> = (0..n_time)
            .map(|_| vec![vec![0.0; n_state]; n_groups])
            .collect();
        for (cell, values) in cells.into_iter().enumerate() {
            let (t, s) = (cell / n_state, cell % n_state);
            for (group, value) in result[t].iter_mut().zip(values) {
                group[s] = value;
            }
        }
        result
    });

    Ok(AggregateSurvfitResult {
        surv: surv_out,
        pstate: pstate_out,
        newdata: grouping.newdata,
    })
}

pub fn aggregate_survfit_with(
    surv: Option<&Array2<f64>>,
    pstate: Option<&Array3<f64>>,
    by: &[GroupingFactor],
    mut fun: impl FnMut(&[f64]) -> SurvivalResult<f64>,
) -> SurvivalResult<AggregateSurvfitResult> {
    let grouping = prepare_grouping(surv, pstate, by, true)?;
    let mut scratch = vec![0.0; grouping.n_data];
    collapse(
        &grouping,
        &mut |values| fun(values),
        |j| (j + 1) as f64,
        &mut scratch,
    )?;
    aggregate_curves(
        surv,
        pstate,
        grouping,
        &mut scratch,
        &mut |_, values| fun(values),
        true,
    )
}

#[doc = " Python binding of [`aggregate_survfit`], or [`aggregate_survfit_with`] for"]
#[doc = " a callable receiving a fresh one-dimensional NumPy array per invocation."]
#[doc = " Named built-ins run detached; Python callbacks retain the GIL and their"]
#[doc = " original exceptions. A callback must return a real numeric scalar or a"]
#[doc = " numeric NumPy array containing one element."]
#[cfg(feature = "python")]
#[pyfunction(name = "aggregate_survfit")]
#[pyo3(signature = (surv=None, pstate=None, by=None, fun=None, **_kwargs))]
pub(crate) fn aggregate_survfit_py(
    py: Python<'_>,
    surv: Option<FloatMatrix>,
    pstate: Option<FloatArray3>,
    by: Option<Vec<GroupingFactor>>,
    fun: Option<Py<PyAny>>,
    _kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<AggregateSurvfitResult> {
    use numpy::PyArray1;
    use pyo3::types::PyString;

    let surv = surv.map(FloatMatrix::into_inner);
    let pstate = pstate.map(FloatArray3::into_inner);
    let by = by.unwrap_or_default();
    let Some(fun) = fun else {
        return Ok(py.detach(|| {
            aggregate_survfit(
                surv.as_ref(),
                pstate.as_ref(),
                &by,
                AggregateFun::DefaultMean,
            )
        })?);
    };
    let fun = fun.bind(py);
    if let Ok(name) = fun.cast::<PyString>() {
        let fun = AggregateFun::parse(name.to_str()?)?;
        return Ok(py.detach(|| aggregate_survfit(surv.as_ref(), pstate.as_ref(), &by, fun))?);
    }
    if !fun.is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "FUN must be a supported name or a callable",
        ));
    }
    let grouping = prepare_grouping(surv.as_ref(), pstate.as_ref(), &by, true)?;
    let mut scratch = vec![0.0; grouping.n_data];
    gather(&grouping, |j| (j + 1) as f64, &mut scratch);
    let checked = grouping
        .bounds
        .windows(2)
        .map(|range| fun.call1((PyArray1::from_slice(py, &scratch[range[0]..range[1]]),)))
        .collect::<PyResult<Vec<_>>>()?;
    let numpy_number = py.import("numpy")?.getattr("number")?;
    for value in checked {
        python_scalar(&value, &numpy_number)?;
    }
    aggregate_curves(
        surv.as_ref(),
        pstate.as_ref(),
        grouping,
        &mut scratch,
        &mut |_, values| {
            let value = fun.call1((PyArray1::from_slice(py, values),))?;
            python_scalar(&value, &numpy_number)
        },
        true,
    )
}

#[cfg(feature = "python")]
fn python_scalar(value: &Bound<'_, PyAny>, numpy_number: &Bound<'_, PyAny>) -> PyResult<f64> {
    use numpy::{PyUntypedArray, PyUntypedArrayMethods};
    use pyo3::types::{PyBool, PyFloat, PyInt};

    let invalid =
        || pyo3::exceptions::PyValueError::new_err("FUN must return a single value summary");
    if value.is_instance_of::<PyBool>() {
        return Err(invalid());
    }
    if value.is_instance_of::<PyFloat>() || value.is_instance_of::<PyInt>() {
        return value.extract::<f64>();
    }
    if let Ok(array) = value.cast::<PyUntypedArray>() {
        if array.len() != 1 {
            return Err(invalid());
        }
    } else if !value.is_instance(numpy_number)? {
        return Err(invalid());
    }
    let kind = value
        .getattr("dtype")?
        .getattr("kind")?
        .extract::<String>()?;
    if !matches!(kind.as_str(), "i" | "u" | "f") {
        return Err(invalid());
    }
    value.call_method0("item")?.extract::<f64>()
}

#[cfg(feature = "python")]
#[cfg(not(feature = "python"))]
pub fn aggregate_survfit_py(
    py: Python<'_>,
    surv: Option<FloatMatrix>,
    pstate: Option<FloatArray3>,
    by: Option<Vec<GroupingFactor>>,
    fun: Option<&str>,
) -> PyResult<AggregateSurvfitResult> {
    let surv = surv.map(FloatMatrix::into_inner);
    let pstate = pstate.map(FloatArray3::into_inner);
    let by = by.unwrap_or_default();
    let fun = fun
        .map(AggregateFun::parse)
        .transpose()?
        .unwrap_or_default();
    Ok(py.detach(|| aggregate_survfit(surv.as_ref(), pstate.as_ref(), &by, fun))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sorted_median(mut values: Vec<f64>) -> f64 {
        if values.iter().any(|value| value.is_nan()) {
            return f64::NAN;
        }
        values.sort_by(f64::total_cmp);
        let half = values.len() / 2;
        if values.len().is_multiple_of(2) {
            (values[half - 1] + values[half]) / 2.0
        } else {
            values[half]
        }
    }

    fn assert_same_float(actual: f64, expected: f64) {
        assert!(
            actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()),
            "{actual:?} != {expected:?}"
        );
    }

    #[test]
    fn selected_median_matches_sorting_for_odd_even_ties_and_nonfinite_values() {
        for n in 1..=257 {
            let ordered: Vec<f64> = (0..n).map(|j| j as f64 / n as f64).collect();
            let scrambled: Vec<f64> = (0..n)
                .map(|j| ((j * 7919 + n * 101) % 100003) as f64 / 100003.0)
                .collect();
            let mut with_nonfinite = scrambled.clone();
            with_nonfinite[0] = f64::INFINITY;
            if n > 1 {
                with_nonfinite[1] = f64::NEG_INFINITY;
            }
            let mut with_nan = scrambled.clone();
            with_nan[n / 2] = f64::NAN;
            for mut values in [
                ordered.clone(),
                ordered.into_iter().rev().collect(),
                scrambled,
                (0..n).map(|j| (j % 3) as f64).collect(),
                (0..n)
                    .map(|j| if j % 2 == 0 { -0.0 } else { 0.0 })
                    .collect(),
                with_nonfinite,
                with_nan,
            ] {
                let expected = sorted_median(values.clone());
                let actual = AggregateFun::Median.apply(&mut values);
                assert_same_float(actual, expected);
            }
        }
    }

    #[test]
    fn grouped_medians_preserve_members_on_strided_curves_and_multistate_arrays() {
        let n = 257;
        let value = |t: usize, j: usize, s: usize| {
            ((j * 7919 + t * 101 + s * 37) % 100003) as f64 / 100003.0
        };
        let surv = Array2::from_shape_fn((n, 5), |(j, t)| value(t, j, 0)).reversed_axes();
        let pstate = Array3::from_shape_fn((5, n, 3), |(t, j, s)| value(t, j, s));
        let codes: Vec<usize> = (0..n).map(|j| if j % 3 == 0 { 2 } else { j % 2 }).collect();
        let by = [GroupingFactor::try_new(
            codes.clone(),
            vec!["a".into(), "b".into(), "c".into(), "unused".into()],
            None,
        )
        .unwrap()];
        let result =
            aggregate_survfit(Some(&surv), Some(&pstate), &by, AggregateFun::Median).unwrap();
        for t in 0..5 {
            for group in 0..3 {
                let members: Vec<usize> = (0..n).filter(|&j| codes[j] == group).collect();
                assert_same_float(
                    result.surv.as_ref().unwrap()[t][group],
                    sorted_median(members.iter().map(|&j| surv[[t, j]]).collect()),
                );
                for s in 0..3 {
                    assert_same_float(
                        result.pstate.as_ref().unwrap()[t][group][s],
                        sorted_median(members.iter().map(|&j| pstate[[t, j, s]]).collect()),
                    );
                }
            }
        }
        assert_eq!(result.newdata.unwrap().labels.len(), 3);
    }

    #[test]
    fn many_declared_factor_levels_preserve_first_variable_fastest_order() {
        let by: Vec<GroupingFactor> = (0..usize::BITS)
            .map(|factor| GroupingFactor {
                name: None,
                codes: if factor == 0 {
                    vec![0, 1, 0, 0]
                } else if factor + 1 == usize::BITS {
                    vec![1, 0, 0, 1]
                } else {
                    vec![0; 4]
                },
                levels: vec!["a".into(), "b".into()],
            })
            .collect();
        let surv = Array2::from_shape_vec((2, 4), vec![9., 3., 1., 7., 8., 4., 2., 6.]).unwrap();
        let result = aggregate_survfit(Some(&surv), None, &by, AggregateFun::Median).unwrap();
        assert_eq!(
            result.surv.unwrap(),
            vec![vec![1., 3., 8.], vec![2., 4., 7.]]
        );
        let labels = result.newdata.unwrap().labels;
        assert!(labels[0].iter().all(|label| label == "a"));
        assert_eq!(labels[1][0], "b");
        assert!(labels[1][1..].iter().all(|label| label == "a"));
        assert_eq!(labels[2].last().unwrap(), "b");
        assert!(
            labels[2][..labels[2].len() - 1]
                .iter()
                .all(|label| label == "a")
        );
    }

    fn surv() -> Array2<f64> {
        Array2::from_shape_vec(
            (4, 3),
            vec![
                0.9, 0.8, 0.7, 0.95, 0.85, 0.6, 0.8, 0.5, 0.4, 0.7, 0.65, 0.3,
            ],
        )
        .unwrap()
        .reversed_axes()
    }

    fn by_ab() -> GroupingFactor {
        GroupingFactor::try_new(
            vec![1, 0, 1, 0],
            vec!["a".to_string(), "b".to_string()],
            None,
        )
        .unwrap()
    }

    fn assert_rows_close(actual: &[Vec<f64>], expected: &[&[f64]]) {
        assert_eq!(actual.len(), expected.len());
        for (row, (left, right)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(left.len(), right.len(), "row {row}");
            for (col, (a, e)) in left.iter().zip(right.iter()).enumerate() {
                assert!(
                    (a - e).abs() < 1e-12 || (a.is_nan() && e.is_nan()),
                    "row {row} col {col}: {a} != {e}"
                );
            }
        }
    }

    #[test]
    fn plain_average_matches_r() {
        let result = aggregate_survfit(Some(&surv()), None, &[], AggregateFun::Mean).unwrap();
        assert_rows_close(result.surv.as_ref().unwrap(), &[&[0.8375], &[0.7], &[0.5]]);
        assert!(result.pstate.is_none());
        assert!(result.newdata.is_none());
    }

    #[test]
    fn grouped_summaries_match_r() {
        let surv = surv();
        let by = [by_ab()];
        let mean = aggregate_survfit(Some(&surv), None, &by, AggregateFun::Mean).unwrap();
        assert_rows_close(
            mean.surv.as_ref().unwrap(),
            &[&[0.825, 0.85], &[0.75, 0.65], &[0.45, 0.55]],
        );
        assert_eq!(
            mean.newdata.unwrap(),
            AggregateGroups {
                names: vec!["aggregate".to_string()],
                labels: vec![vec!["a".to_string()], vec!["b".to_string()]],
            }
        );
        let median = aggregate_survfit(Some(&surv), None, &by, AggregateFun::Median).unwrap();
        assert_rows_close(
            median.surv.as_ref().unwrap(),
            &[&[0.825, 0.85], &[0.75, 0.65], &[0.45, 0.55]],
        );
        let max = aggregate_survfit(Some(&surv), None, &by, AggregateFun::Max).unwrap();
        assert_rows_close(
            max.surv.as_ref().unwrap(),
            &[&[0.95, 0.9], &[0.85, 0.8], &[0.6, 0.7]],
        );
        let min = aggregate_survfit(Some(&surv), None, &by, AggregateFun::Min).unwrap();
        assert_rows_close(
            min.surv.as_ref().unwrap(),
            &[&[0.7, 0.8], &[0.65, 0.5], &[0.3, 0.4]],
        );
    }

    #[test]
    fn two_grouping_variables_order_the_first_fastest() {
        let h = GroupingFactor::try_new(
            vec![0, 0, 1, 0],
            vec!["1".to_string(), "2".to_string()],
            Some("h".to_string()),
        )
        .unwrap();
        let mut g = by_ab();
        g.name = Some("g".to_string());
        let result =
            aggregate_survfit(Some(&surv()), None, &[g, h.clone()], AggregateFun::Mean).unwrap();
        assert_rows_close(
            result.surv.as_ref().unwrap(),
            &[&[0.825, 0.9, 0.8], &[0.75, 0.8, 0.5], &[0.45, 0.7, 0.4]],
        );
        let newdata = result.newdata.unwrap();
        assert_eq!(newdata.names, vec!["g", "h"]);
        assert_eq!(
            newdata.labels,
            vec![vec!["a", "1"], vec!["b", "1"], vec!["b", "2"]]
        );
        let unnamed = aggregate_survfit(Some(&surv()), None, &[by_ab(), h], AggregateFun::Mean)
            .unwrap()
            .newdata
            .unwrap();
        assert_eq!(unnamed.names, vec!["Group.1", "h"]);
    }

    #[test]
    fn a_single_group_drops_back_to_the_plain_average() {
        let by = GroupingFactor::try_new(vec![0; 4], vec!["2".to_string()], None).unwrap();
        let result = aggregate_survfit(Some(&surv()), None, &[by], AggregateFun::Mean).unwrap();
        assert_rows_close(result.surv.as_ref().unwrap(), &[&[0.8375], &[0.7], &[0.5]]);
        assert!(result.newdata.is_none());
    }

    #[test]
    fn pstate_is_collapsed_per_state() {
        let mut pstate = Array3::zeros((3, 4, 3));
        for s in 0..3 {
            for j in 0..4 {
                for t in 0..3 {
                    pstate[[t, j, s]] = 0.01 * (1 + t + 3 * j + 12 * s) as f64;
                }
            }
        }
        let plain = aggregate_survfit(None, Some(&pstate), &[], AggregateFun::Mean).unwrap();
        let plain = plain.pstate.unwrap();
        assert_eq!(plain.len(), 3);
        assert_rows_close(&plain[0], &[&[0.055, 0.175, 0.295]]);
        assert_rows_close(&plain[2], &[&[0.075, 0.195, 0.315]]);
        let grouped =
            aggregate_survfit(None, Some(&pstate), &[by_ab()], AggregateFun::Mean).unwrap();
        let grouped = grouped.pstate.unwrap();
        assert_rows_close(&grouped[0], &[&[0.07, 0.19, 0.31], &[0.04, 0.16, 0.28]]);
        assert_rows_close(&grouped[1], &[&[0.08, 0.20, 0.32], &[0.05, 0.17, 0.29]]);
        assert_rows_close(&grouped[2], &[&[0.09, 0.21, 0.33], &[0.06, 0.18, 0.30]]);
    }

    #[test]
    fn callback_validation_order_and_scratch_match_r() {
        let surv = Array2::from_shape_fn((2, 4), |(t, j)| (10 * (t + 1) + j) as f64);
        let pstate =
            Array3::from_shape_fn((2, 4, 2), |(t, j, s)| (100 * (s + 1) + 10 * t + j) as f64);
        let before_surv = surv.clone();
        let before_pstate = pstate.clone();
        let mut calls = Vec::new();
        let mut buffers = Vec::new();
        let result = aggregate_survfit_with(Some(&surv), Some(&pstate), &[by_ab()], |values| {
            calls.push(values.to_vec());
            buffers.push(values.as_ptr());
            Ok(calls.len() as f64)
        })
        .unwrap();
        assert_eq!(
            calls,
            vec![
                vec![2., 4.],
                vec![1., 3.],
                vec![11., 13.],
                vec![10., 12.],
                vec![21., 23.],
                vec![20., 22.],
                vec![101., 103.],
                vec![100., 102.],
                vec![111., 113.],
                vec![110., 112.],
                vec![201., 203.],
                vec![200., 202.],
                vec![211., 213.],
                vec![210., 212.],
            ]
        );
        for (call, &pointer) in buffers.iter().enumerate() {
            assert_eq!(pointer, buffers[call % 2]);
        }
        assert_eq!(result.surv.unwrap(), vec![vec![3., 4.], vec![5., 6.]]);
        assert_eq!(
            result.pstate.unwrap(),
            vec![
                vec![vec![7., 11.], vec![8., 12.]],
                vec![vec![9., 13.], vec![10., 14.]]
            ]
        );
        assert_eq!(surv, before_surv);
        assert_eq!(pstate, before_pstate);
    }

    #[test]
    fn callback_errors_stop_validation_or_curve_evaluation() {
        let curves = surv();
        let error = SurvivalError::computation("custom summary failed");
        for fail_at in [1, 2, 3, 5] {
            let mut calls = 0;
            let actual = aggregate_survfit_with(Some(&curves), None, &[by_ab()], |_| {
                calls += 1;
                if calls == fail_at {
                    Err(error.clone())
                } else {
                    Ok(0.0)
                }
            })
            .unwrap_err();
            assert_eq!(actual, error);
            assert_eq!(calls, fail_at);
        }
        let mut calls = 0;
        let short = GroupingFactor::try_new(vec![0], vec!["a".into()], None).unwrap();
        assert!(
            aggregate_survfit_with(Some(&curves), None, &[short], |_| {
                calls += 1;
                Ok(0.0)
            })
            .is_err()
        );
        assert_eq!(calls, 0);
    }

    #[test]
    fn callback_accepts_nonfinite_scalar_summaries() {
        for expected in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let result =
                aggregate_survfit_with(Some(&surv()), None, &[], |_| Ok(expected)).unwrap();
            for row in result.surv.unwrap() {
                assert_same_float(row[0], expected);
            }
        }
    }

    #[test]
    fn empty_time_and_state_axes_preserve_shapes_without_state_allocation() {
        let by =
            [GroupingFactor::try_new(vec![1, 0, 1], vec!["a".into(), "b".into()], None).unwrap()];
        let pstate = Array3::from_shape_vec((0, 3, 1usize << 28), Vec::new()).unwrap();
        let named = aggregate_survfit(None, Some(&pstate), &by, AggregateFun::Sum).unwrap();
        assert!(named.pstate.unwrap().is_empty());
        let mut calls = 0;
        let custom = aggregate_survfit_with(None, Some(&pstate), &by, |values| {
            calls += 1;
            assert_eq!(values, if calls == 1 { &[2.][..] } else { &[1., 3.][..] });
            Ok(0.0)
        })
        .unwrap();
        assert_eq!(calls, 2);
        assert!(custom.pstate.unwrap().is_empty());
        let no_states = Array3::zeros((2, 3, 0));
        calls = 0;
        let result = aggregate_survfit_with(None, Some(&no_states), &by, |_| {
            calls += 1;
            Ok(0.0)
        })
        .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(result.pstate.unwrap(), vec![vec![Vec::<f64>::new(); 2]; 2]);
    }

    #[test]
    fn sum_and_mean_match_r_on_exceptional_values() {
        let curves = Array2::from_shape_vec(
            (6, 4),
            vec![
                1e16,
                1.,
                -1e16,
                0.,
                1e300,
                1.,
                -1e300,
                0.,
                1e308,
                1e308,
                -1e308,
                0.,
                f64::INFINITY,
                1.,
                2.,
                3.,
                f64::NEG_INFINITY,
                1.,
                2.,
                3.,
                f64::INFINITY,
                f64::NEG_INFINITY,
                1.,
                2.,
            ],
        )
        .unwrap();
        let totals = aggregate_survfit(Some(&curves), None, &[], AggregateFun::Sum).unwrap();
        let means = aggregate_survfit(Some(&curves), None, &[], AggregateFun::Mean).unwrap();
        for (row, expected) in totals.surv.unwrap().iter().zip([
            1.,
            0.,
            1e308,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ]) {
            assert_same_float(row[0], expected);
        }
        for (row, expected) in means.surv.unwrap().iter().zip([
            0.25,
            0.,
            2.5e307,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ]) {
            assert_same_float(row[0], expected);
        }
        assert_eq!(AggregateFun::parse("sum").unwrap(), AggregateFun::Sum);
    }

    #[test]
    fn default_uses_row_means_only_for_ungrouped_survival() {
        let values = vec![f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, 1.];
        let surv = Array2::from_shape_vec((1, 5), values.clone()).unwrap();
        let pstate = Array3::from_shape_vec((1, 5, 1), values.clone()).unwrap();
        let constant = [GroupingFactor::try_new(vec![0; 5], vec!["same".into()], None).unwrap()];
        for by in [&[][..], &constant[..]] {
            let result =
                aggregate_survfit(Some(&surv), Some(&pstate), by, AggregateFun::default()).unwrap();
            assert_same_float(result.surv.unwrap()[0][0], 0.2);
            assert_same_float(result.pstate.unwrap()[0][0][0], 0.36);
        }
        let explicit = aggregate_survfit(Some(&surv), None, &[], AggregateFun::Mean).unwrap();
        assert_same_float(explicit.surv.unwrap()[0][0], 0.36);
        let surv =
            Array2::from_shape_vec((1, 10), [values.clone(), values.clone()].concat()).unwrap();
        let by = [GroupingFactor::try_new(
            vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            vec!["a".into(), "b".into()],
            None,
        )
        .unwrap()];
        let grouped = aggregate_survfit(Some(&surv), None, &by, AggregateFun::DefaultMean).unwrap();
        assert_eq!(grouped.surv.unwrap(), vec![vec![0.36, 0.36]]);
    }

    #[test]
    fn na_propagates_like_r() {
        let mut surv = surv();
        surv[[1, 0]] = f64::NAN;
        let max = aggregate_survfit(Some(&surv), None, &[by_ab()], AggregateFun::Max).unwrap();
        assert_rows_close(
            max.surv.as_ref().unwrap(),
            &[&[0.95, 0.9], &[0.85, f64::NAN], &[0.6, 0.7]],
        );
        let mean = aggregate_survfit(Some(&surv), None, &[], AggregateFun::Mean).unwrap();
        assert_rows_close(
            mean.surv.as_ref().unwrap(),
            &[&[0.8375], &[f64::NAN], &[0.5]],
        );
    }

    #[test]
    fn rejects_bad_inputs() {
        let err = aggregate_survfit(None, None, &[], AggregateFun::Mean).unwrap_err();
        assert!(err.to_string().contains("surv or a pstate"));
        let short =
            GroupingFactor::try_new(vec![0, 1], vec!["a".into(), "b".into()], None).unwrap();
        let err = aggregate_survfit(Some(&surv()), None, &[short], AggregateFun::Mean).unwrap_err();
        assert!(err.to_string().contains("by length mismatch"));
        assert!(GroupingFactor::try_new(vec![0, 2], vec!["a".into(), "b".into()], None).is_err());
        assert!(AggregateFun::parse("sd").is_err());
        let pstate = Array3::zeros((3, 2, 2));
        let err =
            aggregate_survfit(Some(&surv()), Some(&pstate), &[], AggregateFun::Mean).unwrap_err();
        assert!(err.to_string().contains("pstate data margin"));
        for invalid in [
            GroupingFactor {
                name: None,
                codes: vec![0, 1, 0, 2],
                levels: vec!["a".into(), "b".into()],
            },
            GroupingFactor {
                name: None,
                codes: vec![0; 4],
                levels: vec![],
            },
        ] {
            let err = aggregate_survfit(Some(&surv()), None, &[invalid], AggregateFun::Median)
                .unwrap_err();
            assert!(err.to_string().contains("by: level code"));
        }
        let empty_surv = Array2::zeros((2, 0));
        let empty_pstate = Array3::zeros((2, 0, 3));
        for (surv, pstate) in [(Some(&empty_surv), None), (None, Some(&empty_pstate))] {
            let err = aggregate_survfit(surv, pstate, &[], AggregateFun::Median).unwrap_err();
            assert!(err.to_string().contains("does not have a 'data' margin"));
        }
    }
}
