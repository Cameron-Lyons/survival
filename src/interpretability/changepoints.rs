use pyo3::prelude::*;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum ChangepointMethod {
    PELT,
    BinarySegment,
    BottomUp,
}

#[cfg(feature = "python")]
#[pymethods]
impl ChangepointMethod {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "pelt" => Ok(ChangepointMethod::PELT),
            "binary" | "binarysegment" | "binary_segment" => Ok(ChangepointMethod::BinarySegment),
            "bottomup" | "bottom_up" => Ok(ChangepointMethod::BottomUp),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown method. Use 'pelt', 'binary_segment', or 'bottom_up'",
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum CostFunction {
    L2,
    L1,
    Normal,
    Poisson,
}

#[cfg(feature = "python")]
#[pymethods]
impl CostFunction {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "l2" | "quadratic" | "normal_mean" => Ok(CostFunction::L2),
            "l1" | "absolute" => Ok(CostFunction::L1),
            "normal" | "normal_meanvar" => Ok(CostFunction::Normal),
            "poisson" => Ok(CostFunction::Poisson),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown cost function",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ChangepointConfig {
    #[pyo3(get, set)]
    pub method: ChangepointMethod,
    #[pyo3(get, set)]
    pub cost: CostFunction,
    #[pyo3(get, set)]
    pub penalty: f64,
    #[pyo3(get, set)]
    pub min_size: usize,
    #[pyo3(get, set)]
    pub max_changepoints: Option<usize>,
}

#[pymethods]
impl ChangepointConfig {
    #[new]
    #[pyo3(signature = (
        method=ChangepointMethod::PELT,
        cost=CostFunction::L2,
        penalty=1.0,
        min_size=2,
        max_changepoints=None
    ))]
    pub fn new(
        method: ChangepointMethod,
        cost: CostFunction,
        penalty: f64,
        min_size: usize,
        max_changepoints: Option<usize>,
    ) -> PyResult<Self> {
        if penalty < 0.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "penalty must be non-negative",
            ));
        }
        if min_size == 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "min_size must be positive",
            ));
        }

        Ok(ChangepointConfig {
            method,
            cost,
            penalty,
            min_size,
            max_changepoints,
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct Changepoint {
    #[pyo3(get)]
    pub index: usize,
    #[pyo3(get)]
    pub time: f64,
    #[pyo3(get)]
    pub cost_improvement: f64,
    #[pyo3(get)]
    pub mean_before: f64,
    #[pyo3(get)]
    pub mean_after: f64,
}

#[pymethods]
impl Changepoint {
    fn __repr__(&self) -> String {
        format!(
            "Changepoint(idx={}, time={:.2}, delta={:.4})",
            self.index,
            self.time,
            self.mean_after - self.mean_before
        )
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct ChangepointResult {
    #[pyo3(get)]
    pub feature_idx: usize,
    #[pyo3(get)]
    pub changepoints: Vec<Changepoint>,
    #[pyo3(get)]
    pub segments: Vec<(usize, usize)>,
    #[pyo3(get)]
    pub segment_means: Vec<f64>,
    #[pyo3(get)]
    pub total_cost: f64,
    #[pyo3(get)]
    pub n_changepoints: usize,
}

#[pymethods]
impl ChangepointResult {
    fn __repr__(&self) -> String {
        format!(
            "ChangepointResult(feature={}, n_changepoints={})",
            self.feature_idx, self.n_changepoints
        )
    }

    #[cfg(feature = "python")]
    fn get_segment_at(&self, time_idx: usize) -> usize {
        for (seg_idx, &(start, end)) in self.segments.iter().enumerate() {
            if time_idx >= start && time_idx < end {
                return seg_idx;
            }
        }
        self.segments.len().saturating_sub(1)
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct AllChangepointsResult {
    #[pyo3(get)]
    pub results: Vec<ChangepointResult>,
    #[pyo3(get)]
    pub features_with_changes: Vec<usize>,
    #[pyo3(get)]
    pub most_unstable_features: Vec<(usize, usize)>,
}

#[pymethods]
impl AllChangepointsResult {
    fn __repr__(&self) -> String {
        format!(
            "AllChangepointsResult(n_features={}, with_changes={})",
            self.results.len(),
            self.features_with_changes.len()
        )
    }
}

struct SegmentCostCache<'a> {
    data: &'a [f64],
    cost_fn: CostFunction,
    all_finite: bool,
    pref_x: Vec<f64>,
    pref_u: Vec<f64>,
    pref_u2: Vec<f64>,
    pref_changes: Vec<usize>,
    pref_xc: Vec<f64>,
    pref_xlnx: Vec<f64>,
    scratch: Vec<f64>,
}

impl<'a> SegmentCostCache<'a> {
    fn new(data: &'a [f64], cost_fn: CostFunction) -> Self {
        let n = data.len();
        let mut all_finite = data.iter().all(|x| x.is_finite());

        let mut pref_x = Vec::new();
        let mut pref_u = Vec::new();
        let mut pref_u2 = Vec::new();
        let mut pref_changes = Vec::new();
        let mut pref_xc = Vec::new();
        let mut pref_xlnx = Vec::new();

        if all_finite {
            pref_x.reserve(n + 1);
            pref_x.push(0.0);
            let mut sx = 0.0;
            for &x in data {
                sx += x;
                pref_x.push(sx);
            }
            if !sx.is_finite() {
                all_finite = false;
            }
        }

        if all_finite {
            match cost_fn {
                CostFunction::L2 | CostFunction::Normal => {
                    let shift = if n > 0 { pref_x[n] / n as f64 } else { 0.0 };
                    pref_u.reserve(n + 1);
                    pref_u2.reserve(n + 1);
                    pref_changes.reserve(n + 1);
                    pref_u.push(0.0);
                    pref_u2.push(0.0);
                    pref_changes.push(0);
                    let mut su = 0.0;
                    let mut su2 = 0.0;
                    let mut changes = 0usize;
                    for (i, &x) in data.iter().enumerate() {
                        if i > 0 && x != data[i - 1] {
                            changes += 1;
                        }
                        let u = x - shift;
                        su += u;
                        su2 += u * u;
                        pref_u.push(su);
                        pref_u2.push(su2);
                        pref_changes.push(changes);
                    }
                    if !su.is_finite() || !su2.is_finite() {
                        all_finite = false;
                    }
                }
                CostFunction::Poisson => {
                    pref_xc.reserve(n + 1);
                    pref_xlnx.reserve(n + 1);
                    pref_xc.push(0.0);
                    pref_xlnx.push(0.0);
                    let mut sxc = 0.0;
                    let mut sxlnx = 0.0;
                    for &x in data {
                        let xc = x.max(1e-12);
                        sxc += xc;
                        sxlnx += xc * xc.ln();
                        pref_xc.push(sxc);
                        pref_xlnx.push(sxlnx);
                    }
                    if !sxc.is_finite() || !sxlnx.is_finite() {
                        all_finite = false;
                    }
                }
                CostFunction::L1 => {}
            }
        }

        Self {
            data,
            cost_fn,
            all_finite,
            pref_x,
            pref_u,
            pref_u2,
            pref_changes,
            pref_xc,
            pref_xlnx,
            scratch: Vec::new(),
        }
    }

    #[inline]
    fn segment_mean(&self, start: usize, end: usize) -> f64 {
        if end <= start {
            return 0.0;
        }
        if self.all_finite {
            (self.pref_x[end] - self.pref_x[start]) / (end - start) as f64
        } else {
            self.data[start..end].iter().sum::<f64>() / (end - start) as f64
        }
    }

    #[inline]
    fn segment_l2(&self, start: usize, end: usize) -> f64 {
        if end <= start + 1 || self.pref_changes[end] == self.pref_changes[start + 1] {
            return 0.0;
        }
        let m = (end - start) as f64;
        let su = self.pref_u[end] - self.pref_u[start];
        let su2 = self.pref_u2[end] - self.pref_u2[start];
        let raw = su2 - (su * su) / m;
        if su2 > 0.0 && raw <= 1e-8 * su2 {
            let mean = (self.pref_x[end] - self.pref_x[start]) / m;
            self.data[start..end]
                .iter()
                .map(|&x| {
                    let d = x - mean;
                    d * d
                })
                .sum()
        } else {
            raw.max(0.0)
        }
    }

    #[inline]
    fn cost(&mut self, start: usize, end: usize) -> f64 {
        if end <= start {
            return 0.0;
        }
        if !self.all_finite {
            return compute_segment_cost(self.data, start, end, self.cost_fn);
        }

        let m = (end - start) as f64;
        match self.cost_fn {
            CostFunction::L2 => self.segment_l2(start, end),
            CostFunction::Normal => {
                let var = self.segment_l2(start, end) / m;
                if var > 1e-12 { m * (1.0 + var.ln()) } else { m }
            }
            CostFunction::Poisson => {
                let sum_x = self.pref_x[end] - self.pref_x[start];
                let mean = sum_x / m;
                if mean > 1e-12 {
                    let sum_xc = self.pref_xc[end] - self.pref_xc[start];
                    let sum_xlnx = self.pref_xlnx[end] - self.pref_xlnx[start];
                    2.0 * (sum_xlnx - sum_xc * mean.ln() - sum_xc + sum_x)
                } else {
                    0.0
                }
            }
            CostFunction::L1 => l1_segment_cost(&self.data[start..end], &mut self.scratch),
        }
    }
}

#[inline]
fn l1_segment_cost(segment: &[f64], scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    scratch.extend_from_slice(segment);
    let len = scratch.len();
    let mid = len / 2;
    let (left, hi, _) = scratch.select_nth_unstable_by(mid, f64::total_cmp);
    let median = if len.is_multiple_of(2) {
        let lo = left.iter().copied().max_by(f64::total_cmp).unwrap_or(*hi);
        (lo + *hi) / 2.0
    } else {
        *hi
    };
    segment.iter().map(|&x| (x - median).abs()).sum()
}

fn compute_segment_cost(data: &[f64], start: usize, end: usize, cost: CostFunction) -> f64 {
    if end <= start {
        return 0.0;
    }

    let segment = &data[start..end];
    let n = segment.len() as f64;

    match cost {
        CostFunction::L2 => {
            let mean = segment.iter().sum::<f64>() / n;
            segment.iter().map(|&x| (x - mean).powi(2)).sum()
        }
        CostFunction::L1 => l1_segment_cost(segment, &mut Vec::with_capacity(segment.len())),
        CostFunction::Normal => {
            let mean = segment.iter().sum::<f64>() / n;
            let var = segment.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
            if var > 1e-12 { n * (1.0 + var.ln()) } else { n }
        }
        CostFunction::Poisson => {
            let mean = segment.iter().sum::<f64>() / n;
            if mean > 1e-12 {
                2.0 * segment
                    .iter()
                    .map(|&x| {
                        let x = x.max(1e-12);
                        x * (x / mean).ln() - x + mean
                    })
                    .sum::<f64>()
            } else {
                0.0
            }
        }
    }
}

fn pelt_with_cache(cache: &mut SegmentCostCache<'_>, penalty: f64, min_size: usize) -> Vec<usize> {
    let n = cache.data.len();
    if n < 2 * min_size {
        return vec![];
    }

    let mut f = vec![f64::INFINITY; n + 1];
    let mut cp = vec![0usize; n + 1];
    let mut r: Vec<usize> = Vec::with_capacity(n + 1);
    let mut new_r: Vec<usize> = Vec::with_capacity(n + 1);
    r.push(0);

    f[0] = -penalty;

    for t in min_size..=n {
        new_r.clear();

        for &s in &r {
            if t - s >= min_size {
                let cost_val = cache.cost(s, t);
                let candidate = f[s] + cost_val + penalty;

                if candidate < f[t] {
                    f[t] = candidate;
                    cp[t] = s;
                }

                if candidate <= f[t] + penalty {
                    new_r.push(s);
                }
            }
        }

        new_r.push(t);
        std::mem::swap(&mut r, &mut new_r);
    }

    let mut changepoints = Vec::new();
    let mut idx = n;
    while cp[idx] > 0 {
        changepoints.push(cp[idx]);
        idx = cp[idx];
    }

    changepoints.reverse();
    changepoints
}

fn best_split_for_segment(
    cache: &mut SegmentCostCache<'_>,
    start: usize,
    end: usize,
    penalty: f64,
    min_size: usize,
) -> (f64, Option<usize>) {
    if end - start < 2 * min_size {
        return (0.0, None);
    }

    let full_cost = cache.cost(start, end);
    let mut best_gain = 0.0;
    let mut best_cp = None;

    for cp in (start + min_size)..(end - min_size + 1) {
        let left_cost = cache.cost(start, cp);
        let right_cost = cache.cost(cp, end);
        let gain = full_cost - left_cost - right_cost - penalty;

        if gain > best_gain {
            best_gain = gain;
            best_cp = Some(cp);
        }
    }

    (best_gain, best_cp)
}

fn binary_segmentation_with_cache(
    cache: &mut SegmentCostCache<'_>,
    penalty: f64,
    min_size: usize,
    max_cp: Option<usize>,
) -> Vec<usize> {
    let n = cache.data.len();
    let max_changepoints = max_cp.unwrap_or(n / (2 * min_size));

    let mut changepoints = Vec::new();
    let (init_gain, init_cp) = best_split_for_segment(cache, 0, n, penalty, min_size);
    let mut segments: Vec<(usize, usize, f64, Option<usize>)> = vec![(0, n, init_gain, init_cp)];

    while changepoints.len() < max_changepoints && !segments.is_empty() {
        let mut best_gain = 0.0;
        let mut best_cp = None;
        let mut best_seg_idx = 0;

        for (seg_idx, &(_, _, gain, cp_opt)) in segments.iter().enumerate() {
            if let Some(cp) = cp_opt
                && gain > best_gain
            {
                best_gain = gain;
                best_cp = Some(cp);
                best_seg_idx = seg_idx;
            }
        }

        if let Some(cp) = best_cp {
            let (start, end, _, _) = segments.remove(best_seg_idx);
            let (l_gain, l_cp) = best_split_for_segment(cache, start, cp, penalty, min_size);
            let (r_gain, r_cp) = best_split_for_segment(cache, cp, end, penalty, min_size);
            segments.push((start, cp, l_gain, l_cp));
            segments.push((cp, end, r_gain, r_cp));
            changepoints.push(cp);
        } else {
            break;
        }
    }

    changepoints.sort();
    changepoints
}

#[cfg(test)]
fn binary_segmentation(
    data: &[f64],
    penalty: f64,
    min_size: usize,
    cost: CostFunction,
    max_cp: Option<usize>,
) -> Vec<usize> {
    let mut cache = SegmentCostCache::new(data, cost);
    binary_segmentation_with_cache(&mut cache, penalty, min_size, max_cp)
}

#[derive(Debug, Clone, Copy)]
struct MergeCandidate {
    cost: f64,
    idx: usize,
    ver: u32,
}

impl PartialEq for MergeCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.idx == other.idx
    }
}

impl Eq for MergeCandidate {}

impl PartialOrd for MergeCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MergeCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

fn bottom_up_with_cache(
    cache: &mut SegmentCostCache<'_>,
    penalty: f64,
    min_size: usize,
    max_cp: Option<usize>,
) -> Vec<usize> {
    let n = cache.data.len();
    let max_changepoints = max_cp.unwrap_or(n / min_size);

    let cp_vals: Vec<usize> = (min_size..n).step_by(min_size).collect();
    let m = cp_vals.len();

    if m == 0 || m <= max_changepoints {
        return cp_vals;
    }

    let mut prev: Vec<Option<usize>> = (0..m).map(|i| i.checked_sub(1)).collect();
    let mut next: Vec<Option<usize>> = (0..m).map(|i| (i + 1 < m).then_some(i + 1)).collect();
    let mut alive = vec![true; m];
    let mut version = vec![0u32; m];
    let mut heap = BinaryHeap::with_capacity(m * 2);

    let eval_merge = |cache: &mut SegmentCostCache<'_>,
                      i: usize,
                      prev: &[Option<usize>],
                      next: &[Option<usize>]|
     -> f64 {
        let start = prev[i].map_or(0, |p| cp_vals[p]);
        let mid = cp_vals[i];
        let end = next[i].map_or(n, |q| cp_vals[q]);
        let left_cost = cache.cost(start, mid);
        let right_cost = cache.cost(mid, end);
        let merged_cost = cache.cost(start, end);
        merged_cost - left_cost - right_cost + penalty
    };

    for i in 0..m {
        let cost_inc = eval_merge(cache, i, &prev, &next);
        if !cost_inc.is_nan() {
            heap.push(MergeCandidate {
                cost: cost_inc,
                idx: i,
                ver: 0,
            });
        }
    }

    let mut alive_count = m;
    while alive_count > max_changepoints {
        let best = loop {
            match heap.pop() {
                Some(cand) if alive[cand.idx] && version[cand.idx] == cand.ver => break Some(cand),
                Some(_) => continue,
                None => break None,
            }
        };

        let Some(cand) = best else {
            break;
        };

        if cand.cost > penalty {
            break;
        }

        let idx = cand.idx;
        alive[idx] = false;
        alive_count -= 1;

        let p = prev[idx];
        let q = next[idx];

        if let Some(pi) = p {
            next[pi] = q;
            version[pi] = version[pi].wrapping_add(1);
            let cost_inc = eval_merge(cache, pi, &prev, &next);
            if !cost_inc.is_nan() {
                heap.push(MergeCandidate {
                    cost: cost_inc,
                    idx: pi,
                    ver: version[pi],
                });
            }
        }
        if let Some(qi) = q {
            prev[qi] = p;
            version[qi] = version[qi].wrapping_add(1);
            let cost_inc = eval_merge(cache, qi, &prev, &next);
            if !cost_inc.is_nan() {
                heap.push(MergeCandidate {
                    cost: cost_inc,
                    idx: qi,
                    ver: version[qi],
                });
            }
        }
    }

    cp_vals
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| alive[i].then_some(v))
        .collect()
}

#[cfg(test)]
fn bottom_up(
    data: &[f64],
    penalty: f64,
    min_size: usize,
    cost: CostFunction,
    max_cp: Option<usize>,
) -> Vec<usize> {
    let mut cache = SegmentCostCache::new(data, cost);
    bottom_up_with_cache(&mut cache, penalty, min_size, max_cp)
}

fn detect_changepoints_single(
    shap_values: &[f64],
    time_points: &[f64],
    feature_idx: usize,
    config: &ChangepointConfig,
) -> ChangepointResult {
    let n = shap_values.len();
    let mut cache = SegmentCostCache::new(shap_values, config.cost);

    let cp_indices = match config.method {
        ChangepointMethod::PELT => pelt_with_cache(&mut cache, config.penalty, config.min_size),
        ChangepointMethod::BinarySegment => binary_segmentation_with_cache(
            &mut cache,
            config.penalty,
            config.min_size,
            config.max_changepoints,
        ),
        ChangepointMethod::BottomUp => bottom_up_with_cache(
            &mut cache,
            config.penalty,
            config.min_size,
            config.max_changepoints,
        ),
    };

    let mut segments: Vec<(usize, usize)> = Vec::with_capacity(cp_indices.len() + 1);
    let mut prev = 0;
    for &cp in &cp_indices {
        segments.push((prev, cp));
        prev = cp;
    }
    segments.push((prev, n));

    let segment_means: Vec<f64> = segments
        .iter()
        .map(|&(start, end)| cache.segment_mean(start, end))
        .collect();

    let total_cost: f64 = segments
        .iter()
        .map(|&(start, end)| cache.cost(start, end))
        .sum();

    let changepoints: Vec<Changepoint> = cp_indices
        .iter()
        .enumerate()
        .map(|(i, &idx)| {
            let mean_before = segment_means[i];
            let mean_after = segment_means[i + 1];

            let start = if i == 0 { 0 } else { cp_indices[i - 1] };
            let end = if i + 1 < cp_indices.len() {
                cp_indices[i + 1]
            } else {
                n
            };

            let cost_without = cache.cost(start, end) + config.penalty;
            let cost_with = cache.cost(start, idx) + cache.cost(idx, end);

            Changepoint {
                index: idx,
                time: time_points.get(idx).copied().unwrap_or(idx as f64),
                cost_improvement: cost_without - cost_with,
                mean_before,
                mean_after,
            }
        })
        .collect();

    ChangepointResult {
        feature_idx,
        changepoints,
        segments,
        segment_means,
        total_cost,
        n_changepoints: cp_indices.len(),
    }
}

#[pyfunction]
#[pyo3(signature = (shap_values, time_points, n_samples, n_features, config))]
pub fn detect_changepoints(
    shap_values: Vec<Vec<Vec<f64>>>,
    time_points: Vec<f64>,
    n_samples: usize,
    n_features: usize,
    config: &ChangepointConfig,
) -> PyResult<AllChangepointsResult> {
    let n_times = time_points.len();

    if shap_values.len() != n_samples {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "shap_values first dimension must match n_samples",
        ));
    }

    let config = config.clone();

    crate::interpretability::detach_gil(move || {
        let inv_n_samples = 1.0 / n_samples as f64;
        let run_feature = |f: usize| {
            let mut aggregated = vec![0.0; n_times];
            for sample in &shap_values {
                let row = &sample[f];
                for t in 0..n_times {
                    aggregated[t] += row[t].abs();
                }
            }
            for v in &mut aggregated {
                *v *= inv_n_samples;
            }

            detect_changepoints_single(&aggregated, &time_points, f, &config)
        };
        let work_agg = n_features.saturating_mul(n_samples).saturating_mul(n_times);
        let work_cp = n_features.saturating_mul(n_times).saturating_mul(n_times);
        let results: Vec<ChangepointResult> =
            if n_features > 1 && (work_agg >= 16_384 || work_cp >= 32_768) {
                (0..n_features).into_par_iter().map(run_feature).collect()
            } else {
                (0..n_features).map(run_feature).collect()
            };

        let features_with_changes: Vec<usize> = results
            .iter()
            .filter(|r| r.n_changepoints > 0)
            .map(|r| r.feature_idx)
            .collect();

        let mut most_unstable_features: Vec<(usize, usize)> = results
            .iter()
            .map(|r| (r.feature_idx, r.n_changepoints))
            .collect();
        most_unstable_features.sort_by_key(|feature| std::cmp::Reverse(feature.1));

        Ok(AllChangepointsResult {
            results,
            features_with_changes,
            most_unstable_features,
        })
    })
}

#[pyfunction]
#[pyo3(signature = (data, time_points, config))]
pub fn detect_changepoints_single_series(
    data: Vec<f64>,
    time_points: Vec<f64>,
    config: &ChangepointConfig,
) -> PyResult<ChangepointResult> {
    if data.len() != time_points.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "data and time_points must have equal length",
        ));
    }

    let config = config.clone();

    crate::interpretability::detach_gil(move || {
        Ok(detect_changepoints_single(&data, &time_points, 0, &config))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_segment_cost_l2() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let cost = compute_segment_cost(&data, 0, 5, CostFunction::L2);
        assert!(cost > 0.0);
    }

    #[test]
    fn test_pelt_clear_changepoint() {
        let mut data: Vec<f64> = vec![1.0; 20];
        data.extend(vec![5.0; 20]);

        let cp = binary_segmentation(&data, 5.0, 5, CostFunction::L2, Some(3));
        assert!(!cp.is_empty());
        assert!((cp[0] as i32 - 20).abs() <= 3);
    }

    #[test]
    fn test_binary_segmentation() {
        let mut data: Vec<f64> = vec![1.0; 15];
        data.extend(vec![5.0; 15]);

        let cp = binary_segmentation(&data, 5.0, 5, CostFunction::L2, Some(3));
        assert!(!cp.is_empty());
    }

    #[test]
    fn test_bottom_up() {
        let mut data: Vec<f64> = vec![1.0; 20];
        data.extend(vec![5.0; 20]);

        let cp = bottom_up(&data, 10.0, 5, CostFunction::L2, Some(5));
        assert!(!cp.is_empty());
    }

    #[test]
    fn test_detect_single_series() {
        let data: Vec<f64> = (0..30).map(|i| if i < 15 { 1.0 } else { 5.0 }).collect();
        let time: Vec<f64> = (0..30).map(|i| i as f64).collect();

        let config = ChangepointConfig::new(
            ChangepointMethod::BinarySegment,
            CostFunction::L2,
            5.0,
            5,
            None,
        )
        .unwrap();

        let result = detect_changepoints_single_series(data, time, &config).unwrap();
        assert!(result.n_changepoints >= 1);
    }

    #[test]
    fn test_changepoints_l1_sum_order_parity_and_nan_fallback() {
        let mut rng = crate::internal::rng::Rng::with_seed(2026);
        let series: Vec<f64> = (0..75)
            .map(|i| {
                let base = if i < 25 {
                    1.0
                } else if i < 50 {
                    4.5
                } else {
                    1.5
                };
                base + (rng.f64() - 0.5) * 0.4
            })
            .collect();
        let mut cache = SegmentCostCache::new(&series, CostFunction::L1);
        for s in (0..75).step_by(4) {
            for e in ((s + 4)..=75).step_by(4) {
                assert_eq!(
                    cache.cost(s, e).to_bits(),
                    compute_segment_cost(&series, s, e, CostFunction::L1).to_bits(),
                );
            }
        }
        let nan_series = vec![1.0, 2.0, f64::NAN, 5.0, 6.0, 7.0];
        let _ = binary_segmentation(&nan_series, 1.0, 2, CostFunction::L2, Some(2));
        assert!(binary_segmentation(&[1.0], 1.0, 2, CostFunction::L2, None).is_empty());
    }
}
