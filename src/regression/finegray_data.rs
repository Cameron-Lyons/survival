use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{BoolVec, FloatVec};
use crate::internal::validation::validate_finite;
use pyo3::prelude::*;
use rayon::prelude::*;

#[doc = " The expanded data; every vector has one entry per output row."]
#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct FineGrayOutput {
    #[doc = " One-based row of the input each output row came from (R's `row`)."]
    #[pyo3(get)]
    pub row: Vec<usize>,
    #[pyo3(get)]
    pub start: Vec<f64>,
    #[pyo3(get)]
    pub end: Vec<f64>,
    #[doc = " The probability weight, 1 except on the added intervals."]
    #[pyo3(get)]
    pub wt: Vec<f64>,
    #[doc = " 0 on a row's own interval, `k` on its `k`-th added one."]
    #[pyo3(get)]
    pub add: Vec<usize>,
}

#[cfg(feature = "python")]
type FineGrayLists<'py> = (
    Vec<Bound<'py, pyo3::types::PyList>>,
    Bound<'py, pyo3::types::PyList>,
    Bound<'py, pyo3::types::PyList>,
    Bound<'py, pyo3::types::PyList>,
    Bound<'py, pyo3::types::PyList>,
    Option<Bound<'py, pyo3::types::PyList>>,
);

#[cfg(feature = "python")]
#[pymethods]
impl FineGrayOutput {
    #[doc = " Independent writable NumPy snapshots for bulk conversion."]
    fn to_arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use numpy::IntoPyArray;
        let result = pyo3::types::PyDict::new(py);
        for (name, values) in [("row", &self.row), ("add", &self.add)] {
            result.set_item(
                name,
                values
                    .iter()
                    .map(|&v| v as i64)
                    .collect::<Vec<_>>()
                    .into_pyarray(py),
            )?;
        }
        for (name, values) in [("start", &self.start), ("end", &self.end), ("wt", &self.wt)] {
            result.set_item(name, values.clone().into_pyarray(py))?;
        }
        Ok(result)
    }

    #[doc = " Build expanded Python list columns directly from Rust buffers."]
    #[pyo3(name = "_build_lists")]
    fn build_lists<'py>(
        &self,
        py: Python<'py>,
        status: crate::internal::numpy_utils::IntVec,
        enum_code: i32,
        include_add: bool,
        columns: Vec<Bound<'py, PyAny>>,
    ) -> PyResult<FineGrayLists<'py>> {
        use pyo3::types::{PyFloat, PyList, PySequence};

        let mut max_row = 0usize;
        for &r in &self.row {
            if r == 0 {
                return Err(
                    SurvivalError::invalid_input("expanded row index must be 1-based").into(),
                );
            }
            max_row = max_row.max(r);
        }
        if max_row > status.len() {
            return Err(SurvivalError::invalid_input(
                "status length is smaller than expanded row index",
            )
            .into());
        }

        let mut out_cols = Vec::with_capacity(columns.len());
        for col in &columns {
            let seq = col.cast::<PySequence>()?;
            let len = seq.len()?;
            if max_row > len {
                return Err(SurvivalError::invalid_input(
                    "column length is smaller than expanded row index",
                )
                .into());
            }
            let items: Vec<Py<PyAny>> = (0..len)
                .map(|i| seq.get_item(i).map(|v| v.unbind()))
                .collect::<PyResult<_>>()?;
            let expanded = PyList::new(py, self.row.iter().map(|&r| items[r - 1].bind(py)))?;
            out_cols.push(expanded);
        }

        const CACHE_SIZE: usize = 4096;
        let mut float_cache: Vec<Option<(u64, Bound<'py, PyFloat>)>> = vec![None; CACHE_SIZE];
        let mut to_pyfloat_list = |values: &[f64]| -> PyResult<Bound<'py, PyList>> {
            PyList::new(
                py,
                values.iter().map(|&v| {
                    let bits = v.to_bits();
                    let slot = (((bits >> 36) ^ (bits >> 48) ^ bits) as usize) & (CACHE_SIZE - 1);
                    match &float_cache[slot] {
                        Some((cached_bits, cached_obj)) if *cached_bits == bits => {
                            cached_obj.clone()
                        }
                        _ => {
                            let fresh = PyFloat::new(py, v);
                            float_cache[slot] = Some((bits, fresh.clone()));
                            fresh
                        }
                    }
                }),
            )
        };

        let start = to_pyfloat_list(&self.start)?;
        let end = to_pyfloat_list(&self.end)?;
        let wt = to_pyfloat_list(&self.wt)?;

        let zero = 0i64.into_pyobject(py)?;
        let one = 1i64.into_pyobject(py)?;
        let is_event: Vec<bool> = status.iter().map(|&s| s == enum_code).collect();
        let fgstatus = PyList::new(
            py,
            self.row
                .iter()
                .map(|&r| if is_event[r - 1] { &one } else { &zero }),
        )?;
        let add = if include_add {
            Some(PyList::new(py, self.add.iter().map(|&v| v as i64))?)
        } else {
            None
        };
        Ok((out_cols, start, end, fgstatus, wt, add))
    }
}

#[inline]
fn find_cut_hinted(ctime: &[f64], stop: f64, prev_cut: usize) -> usize {
    let ncut = ctime.len();
    if prev_cut < ncut {
        if ctime[prev_cut] >= stop {
            if prev_cut == 0 || ctime[prev_cut - 1] < stop {
                return prev_cut;
            }
        } else {
            let next = prev_cut + 1;
            if next == ncut || ctime[next] >= stop {
                return next;
            }
        }
    }
    ctime.partition_point(|&v| v < stop)
}

#[inline]
fn write_weights_exact(dst: &mut [f64], numerators: &[f64], denom: f64) {
    if denom == 1.0 {
        dst.copy_from_slice(numerators);
    } else {
        for (out, &num) in dst.iter_mut().zip(numerators.iter()) {
            *out = num / denom;
        }
    }
}

#[inline]
fn extend_weights_exact(dst: &mut Vec<f64>, numerators: &[f64], denom: f64) {
    if denom == 1.0 {
        dst.extend_from_slice(numerators);
    } else {
        dst.extend(numerators.iter().map(|&num| num / denom));
    }
}

pub fn finegray(
    tstart: &[f64],
    tstop: &[f64],
    ctime: &[f64],
    cprob: &[f64],
    extend: &[bool],
    keep: &[bool],
) -> SurvivalResult<FineGrayOutput> {
    validate_finegray_inputs(tstart, tstop, ctime, cprob, extend, keep)?;
    let n = tstart.len();
    let ncut = ctime.len();

    if n == 0 {
        return Ok(FineGrayOutput {
            row: Vec::new(),
            start: Vec::new(),
            end: Vec::new(),
            wt: Vec::new(),
            add: Vec::new(),
        });
    }

    // Fast path when every cut is kept: avoids allocating `kept` and intermediate gather buffers,
    // and copies directly from contiguous slices of `ctime` and `cprob`.
    if ncut > 0 && keep.iter().all(|&k| k) {
        return finegray_all_kept(tstart, tstop, ctime, cprob, extend);
    }

    let mut kept = Vec::new();
    let mut base = 0usize;
    for chunk in keep.chunks(64) {
        if chunk.iter().any(|&k| k) {
            for (off, &k) in chunk.iter().enumerate() {
                if k {
                    kept.push(base + off);
                }
            }
        }
        base += chunk.len();
    }
    let n_kept = kept.len();

    if n_kept == 0 {
        let mut end = Vec::with_capacity(n);
        let mut prev_cut = 0usize;
        for (&stop, &extended) in tstop.iter().zip(extend.iter()) {
            if extended {
                let cut = find_cut_hinted(ctime, stop, prev_cut);
                prev_cut = cut;
                end.push(if cut == ncut { stop } else { ctime[cut] });
            } else {
                end.push(stop);
            }
        }
        return Ok(FineGrayOutput {
            row: (1..=n).collect(),
            start: tstart.to_vec(),
            end,
            wt: vec![1.0; n],
            add: vec![0; n],
        });
    } else if n_kept == 1 {
        return finegray_single_kept(tstart, tstop, ctime, cprob, extend, kept[0]);
    }

    let mut plans: Vec<(usize, usize)> = Vec::with_capacity(n);
    let mut total = n;
    let mut prev_cut = 0usize;

    // General multi-kept-cut path.
    let mut expanding_rows = 0usize;
    for (&stop, &extended) in tstop.iter().zip(extend.iter()) {
        if extended {
            let cut = find_cut_hinted(ctime, stop, prev_cut);
            prev_cut = cut;
            let first_kept = kept.partition_point(|&k| k <= cut);
            if first_kept < n_kept {
                if cprob[cut] == 0.0 {
                    return Err(SurvivalError::invalid_input(
                        "censoring probability is zero before a selected event",
                    ));
                }
                expanding_rows += 1;
                total = total.checked_add(n_kept - first_kept).ok_or_else(|| {
                    SurvivalError::invalid_input("expanded row count exceeds addressable memory")
                })?;
            }
            plans.push((cut, first_kept));
        } else {
            plans.push((ncut, n_kept));
        }
    }

    // Pre-extract kept slices so every expanded row fills via contiguous memcpy / vectorized div.
    let mut kept_start = Vec::with_capacity(n_kept);
    let mut kept_end = Vec::with_capacity(n_kept);
    let mut kept_cprob = Vec::with_capacity(n_kept);
    for &idx in &kept {
        kept_start.push(if idx > 0 { ctime[idx - 1] } else { 0.0 });
        kept_end.push(ctime[idx]);
        kept_cprob.push(cprob[idx]);
    }

    Ok(fill_finegray(
        tstart,
        tstop,
        ctime,
        cprob,
        &plans,
        &kept_start,
        &kept_end,
        &kept_cprob,
        total,
        expanding_rows,
    ))
}

fn fill_finegray(
    tstart: &[f64],
    tstop: &[f64],
    ctime: &[f64],
    cprob: &[f64],
    plans: &[(usize, usize)],
    kept_start: &[f64],
    kept_end: &[f64],
    kept_cprob: &[f64],
    total: usize,
    expanding_rows: usize,
) -> FineGrayOutput {
    const PARALLEL_TOTAL_THRESHOLD: usize = 262_144;
    if total >= PARALLEL_TOTAL_THRESHOLD && expanding_rows >= 32 {
        return fill_finegray_parallel(
            tstart, tstop, ctime, cprob, plans, kept_start, kept_end, kept_cprob, total,
        );
    }

    let ncut = ctime.len();
    let n_kept = kept_cprob.len();
    let mut out = FineGrayOutput {
        row: Vec::with_capacity(total),
        start: Vec::with_capacity(total),
        end: Vec::with_capacity(total),
        wt: Vec::with_capacity(total),
        add: Vec::with_capacity(total),
    };
    for (i, &(cut, first_kept)) in plans.iter().enumerate() {
        let row_id = i + 1;
        let n_add = n_kept - first_kept;
        out.row.resize(out.row.len() + 1 + n_add, row_id);
        out.start.push(tstart[i]);
        out.wt.push(1.0);
        out.add.extend(0..=n_add);
        if cut == ncut {
            out.end.push(tstop[i]);
            continue;
        }
        out.end.push(ctime[cut]);
        if n_add > 0 {
            out.start.extend_from_slice(&kept_start[first_kept..]);
            out.end.extend_from_slice(&kept_end[first_kept..]);
            extend_weights_exact(&mut out.wt, &kept_cprob[first_kept..], cprob[cut]);
        }
    }
    out
}

fn finegray_single_kept(
    tstart: &[f64],
    tstop: &[f64],
    ctime: &[f64],
    cprob: &[f64],
    extend: &[bool],
    only_kept: usize,
) -> SurvivalResult<FineGrayOutput> {
    let n = tstart.len();
    let ncut = ctime.len();
    let mut cuts = Vec::with_capacity(n);
    let mut total = n;
    let mut prev_cut = 0usize;
    let mut all_unit_denom = true;

    for (&stop, &extended) in tstop.iter().zip(extend.iter()) {
        if extended {
            let cut = find_cut_hinted(ctime, stop, prev_cut);
            prev_cut = cut;
            if cut < only_kept {
                let denom = cprob[cut];
                if denom == 0.0 {
                    return Err(SurvivalError::invalid_input(
                        "censoring probability is zero before a selected event",
                    ));
                }
                if denom != 1.0 {
                    all_unit_denom = false;
                }
                total = total.checked_add(1).ok_or_else(|| {
                    SurvivalError::invalid_input("expanded row count exceeds addressable memory")
                })?;
            }
            cuts.push(cut);
        } else {
            cuts.push(ncut);
        }
    }

    let kept_start = if only_kept > 0 {
        ctime[only_kept - 1]
    } else {
        0.0
    };
    let kept_end = ctime[only_kept];
    let kept_cprob = cprob[only_kept];

    // Fast branchless path when every input row expands by exactly one kept interval.
    if total == n.saturating_mul(2) {
        let mut row = vec![0usize; total];
        for (i, pair) in row.chunks_exact_mut(2).enumerate() {
            let id = i + 1;
            pair[0] = id;
            pair[1] = id;
        }

        let mut start = vec![0.0f64; total];
        for (pair, &s) in start.chunks_exact_mut(2).zip(tstart.iter()) {
            pair[0] = s;
            pair[1] = kept_start;
        }

        let mut end = vec![0.0f64; total];
        for (pair, &cut) in end.chunks_exact_mut(2).zip(cuts.iter()) {
            pair[0] = ctime[cut];
            pair[1] = kept_end;
        }

        let mut wt = vec![0.0f64; total];
        if all_unit_denom {
            for pair in wt.chunks_exact_mut(2) {
                pair[0] = 1.0;
                pair[1] = kept_cprob;
            }
        } else {
            for (pair, &cut) in wt.chunks_exact_mut(2).zip(cuts.iter()) {
                let denom = cprob[cut];
                pair[0] = 1.0;
                pair[1] = if denom == 1.0 {
                    kept_cprob
                } else {
                    kept_cprob / denom
                };
            }
        }

        let mut add = vec![0usize; total];
        for pair in add.chunks_exact_mut(2) {
            pair[0] = 0;
            pair[1] = 1;
        }

        return Ok(FineGrayOutput {
            row,
            start,
            end,
            wt,
            add,
        });
    }

    let plans: Vec<(usize, usize)> = cuts
        .iter()
        .map(|&cut| (cut, usize::from(cut >= only_kept)))
        .collect();
    Ok(fill_finegray(
        tstart,
        tstop,
        ctime,
        cprob,
        &plans,
        &[kept_start],
        &[kept_end],
        &[kept_cprob],
        total,
        total - n,
    ))
}

fn finegray_all_kept(
    tstart: &[f64],
    tstop: &[f64],
    ctime: &[f64],
    cprob: &[f64],
    extend: &[bool],
) -> SurvivalResult<FineGrayOutput> {
    let n = tstart.len();
    let ncut = ctime.len();
    let mut cuts = Vec::with_capacity(n);
    let mut total = n;
    let mut expanding_rows = 0usize;
    let mut prev_cut = 0usize;

    for (&stop, &extended) in tstop.iter().zip(extend.iter()) {
        if extended {
            let cut = find_cut_hinted(ctime, stop, prev_cut);
            prev_cut = cut;
            if cut + 1 < ncut {
                if cprob[cut] == 0.0 {
                    return Err(SurvivalError::invalid_input(
                        "censoring probability is zero before a selected event",
                    ));
                }
                expanding_rows += 1;
                total = total.checked_add(ncut - 1 - cut).ok_or_else(|| {
                    SurvivalError::invalid_input("expanded row count exceeds addressable memory")
                })?;
            }
            cuts.push(cut);
        } else {
            cuts.push(ncut);
        }
    }

    const PARALLEL_TOTAL_THRESHOLD: usize = 262_144;
    if total >= PARALLEL_TOTAL_THRESHOLD && expanding_rows >= 32 {
        let plans: Vec<(usize, usize)> =
            cuts.iter().map(|&cut| (cut, (cut + 1).min(ncut))).collect();
        let mut kept_start = Vec::with_capacity(ncut);
        kept_start.push(0.0);
        kept_start.extend_from_slice(&ctime[..ncut - 1]);
        return Ok(fill_finegray_parallel(
            tstart,
            tstop,
            ctime,
            cprob,
            &plans,
            &kept_start,
            ctime,
            cprob,
            total,
        ));
    }

    let mut out = FineGrayOutput {
        row: Vec::with_capacity(total),
        start: Vec::with_capacity(total),
        end: Vec::with_capacity(total),
        wt: Vec::with_capacity(total),
        add: Vec::with_capacity(total),
    };
    for (i, &cut) in cuts.iter().enumerate() {
        let row_id = i + 1;
        if cut == ncut {
            out.row.push(row_id);
            out.start.push(tstart[i]);
            out.end.push(tstop[i]);
            out.wt.push(1.0);
            out.add.push(0);
            continue;
        }
        let n_add = ncut - 1 - cut;
        out.row.resize(out.row.len() + 1 + n_add, row_id);
        out.start.push(tstart[i]);
        out.end.extend_from_slice(&ctime[cut..ncut]);
        out.wt.push(1.0);
        out.add.extend(0..=n_add);
        if n_add > 0 {
            out.start.extend_from_slice(&ctime[cut..ncut - 1]);
            extend_weights_exact(&mut out.wt, &cprob[cut + 1..ncut], cprob[cut]);
        }
    }
    Ok(out)
}

fn split_mut_chunks<'a, T>(mut slice: &'a mut [T], lens: &[usize]) -> Vec<&'a mut [T]> {
    let mut out = Vec::with_capacity(lens.len());
    for &len in lens {
        let (head, tail) = slice.split_at_mut(len);
        out.push(head);
        slice = tail;
    }
    out
}

fn fill_finegray_parallel(
    tstart: &[f64],
    tstop: &[f64],
    ctime: &[f64],
    cprob: &[f64],
    plans: &[(usize, usize)],
    kept_start: &[f64],
    kept_end: &[f64],
    kept_cprob: &[f64],
    total: usize,
) -> FineGrayOutput {
    let n = plans.len();
    let ncut = ctime.len();
    let n_kept = kept_cprob.len();

    let mut offsets = Vec::with_capacity(n + 1);
    let mut acc = 0usize;
    offsets.push(0);
    for &(_, first_kept) in plans {
        acc += 1 + (n_kept - first_kept);
        offsets.push(acc);
    }

    let n_threads = rayon::current_num_threads().max(1);
    let target_chunk = total.div_ceil(n_threads * 2).max(4096);
    let mut row_ranges: Vec<(usize, usize)> = Vec::new();
    let mut chunk_lens: Vec<usize> = Vec::new();
    let mut r_start = 0usize;
    while r_start < n {
        let base_out = offsets[r_start];
        let mut r_end = r_start + 1;
        while r_end < n && offsets[r_end] - base_out < target_chunk {
            r_end += 1;
        }
        row_ranges.push((r_start, r_end));
        chunk_lens.push(offsets[r_end] - base_out);
        r_start = r_end;
    }

    let mut row = vec![0usize; total];
    let mut start = vec![0.0f64; total];
    let mut end = vec![0.0f64; total];
    let mut wt = vec![0.0f64; total];
    let mut add = vec![0usize; total];

    let mut row_slices = split_mut_chunks(&mut row, &chunk_lens);
    let mut start_slices = split_mut_chunks(&mut start, &chunk_lens);
    let mut end_slices = split_mut_chunks(&mut end, &chunk_lens);
    let mut wt_slices = split_mut_chunks(&mut wt, &chunk_lens);
    let mut add_slices = split_mut_chunks(&mut add, &chunk_lens);

    row_ranges
        .par_iter()
        .zip(row_slices.par_iter_mut())
        .zip(start_slices.par_iter_mut())
        .zip(end_slices.par_iter_mut())
        .zip(wt_slices.par_iter_mut())
        .zip(add_slices.par_iter_mut())
        .for_each(|(((((&(rs, re), r_out), s_out), e_out), w_out), a_out)| {
            let mut pos = 0usize;
            for i in rs..re {
                let (cut, first_kept) = plans[i];
                let n_add = n_kept - first_kept;
                let span = 1 + n_add;
                r_out[pos..pos + span].fill(i + 1);
                s_out[pos] = tstart[i];
                w_out[pos] = 1.0;
                a_out[pos] = 0;
                if cut == ncut {
                    e_out[pos] = tstop[i];
                    pos += 1;
                    continue;
                }
                e_out[pos] = ctime[cut];
                if n_add > 0 {
                    let add_start = pos + 1;
                    let add_end = pos + span;
                    s_out[add_start..add_end].copy_from_slice(&kept_start[first_kept..]);
                    e_out[add_start..add_end].copy_from_slice(&kept_end[first_kept..]);
                    write_weights_exact(
                        &mut w_out[add_start..add_end],
                        &kept_cprob[first_kept..],
                        cprob[cut],
                    );
                    for (k, dst) in a_out[add_start..add_end].iter_mut().enumerate() {
                        *dst = k + 1;
                    }
                }
                pos += span;
            }
        });

    FineGrayOutput {
        row,
        start,
        end,
        wt,
        add,
    }
}

fn validate_finegray_inputs(
    tstart: &[f64],
    tstop: &[f64],
    ctime: &[f64],
    cprob: &[f64],
    extend: &[bool],
    keep: &[bool],
) -> SurvivalResult<()> {
    let n = tstart.len();
    for (name, len) in [("tstop", tstop.len()), ("extend", extend.len())] {
        if len != n {
            return Err(SurvivalError::invalid_input(format!(
                "{name} length ({len}) must match tstart length ({n})"
            )));
        }
    }
    if !tstart
        .iter()
        .zip(tstop.iter())
        .all(|(&s, &e)| s.is_finite() && e.is_finite() && s <= e)
    {
        validate_finite(tstart, "tstart")?;
        validate_finite(tstop, "tstop")?;
        if let Some(idx) = (0..n).find(|&idx| tstart[idx] > tstop[idx]) {
            return Err(SurvivalError::invalid_input(format!(
                "tstart value {} exceeds tstop value {} at index {idx}",
                tstart[idx], tstop[idx]
            )));
        }
    }
    let ncut = ctime.len();
    for (name, len) in [("cprob", cprob.len()), ("keep", keep.len())] {
        if len != ncut {
            return Err(SurvivalError::invalid_input(format!(
                "{name} length ({len}) must match ctime length ({ncut})"
            )));
        }
    }
    let ctime_ok = if ncut == 0 {
        true
    } else {
        ctime[0].is_finite()
            && ctime[ncut - 1].is_finite()
            && ctime.windows(2).all(|pair| pair[0] <= pair[1])
    };
    if !ctime_ok {
        validate_finite(ctime, "ctime")?;
        if ctime.windows(2).any(|pair| pair[1] < pair[0]) {
            return Err(SurvivalError::invalid_input(
                "ctime must be sorted in nondecreasing order",
            ));
        }
    }
    if !cprob.iter().all(|p| (0.0..=1.0).contains(p)) {
        validate_finite(cprob, "cprob")?;
        if let Some(idx) = cprob.iter().position(|p| !(0.0..=1.0).contains(p)) {
            return Err(SurvivalError::invalid_input(format!(
                "cprob must contain values in [0, 1]; found {} at index {idx}",
                cprob[idx]
            )));
        }
    }
    Ok(())
}

#[doc = " Python entry point of [`finegray`]."]
#[cfg(feature = "python")]
#[pyfunction(name = "finegray")]
pub(crate) fn finegray_py(
    py: Python<'_>,
    tstart: FloatVec,
    tstop: FloatVec,
    ctime: FloatVec,
    cprob: FloatVec,
    extend: BoolVec,
    keep: BoolVec,
) -> PyResult<FineGrayOutput> {
    Ok(py.detach(|| finegray(&tstart, &tstop, &ctime, &cprob, &extend, &keep))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compute_finegray_naive(
        tstart: &[f64],
        tstop: &[f64],
        ctime: &[f64],
        cprob: &[f64],
        extend: &[bool],
        keep: &[bool],
    ) -> FineGrayOutput {
        let ncut = ctime.len();
        let mut row = Vec::new();
        let mut start = Vec::new();
        let mut end = Vec::new();
        let mut wt = Vec::new();
        let mut add = Vec::new();

        for (i, ((&original_start, &original_end), &ext)) in tstart
            .iter()
            .zip(tstop.iter())
            .zip(extend.iter())
            .enumerate()
        {
            let is_valid = !original_start.is_nan() && !original_end.is_nan();
            let is_extended = ext && is_valid;
            let (current_end, temp_wt, initial_cut) = if is_extended {
                let mut cut_idx = 0;
                while cut_idx < ncut && ctime[cut_idx] < original_end {
                    cut_idx += 1;
                }
                if cut_idx < ncut {
                    (ctime[cut_idx], cprob[cut_idx], cut_idx)
                } else {
                    (original_end, 1.0, ncut)
                }
            } else {
                (original_end, 1.0, ncut)
            };

            row.push(i + 1);
            start.push(original_start);
            end.push(current_end);
            wt.push(1.0);
            add.push(0);
            if is_extended && initial_cut < ncut {
                let mut iadd = 0;
                for cut_idx in (initial_cut + 1)..ncut {
                    if keep[cut_idx] {
                        iadd += 1;
                        row.push(i + 1);
                        start.push(ctime[cut_idx - 1]);
                        end.push(ctime[cut_idx]);
                        wt.push(cprob[cut_idx] / temp_wt);
                        add.push(iadd);
                    }
                }
            }
        }
        FineGrayOutput {
            row,
            start,
            end,
            wt,
            add,
        }
    }

    fn assert_output_eq(actual: &FineGrayOutput, expected: &FineGrayOutput) {
        assert_eq!(actual.row, expected.row);
        assert_eq!(actual.add, expected.add);
        assert_eq!(
            actual
                .start
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .start
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            actual
                .end
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .end
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            actual
                .wt
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .wt
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn test_finegray_matches_legacy_extension_weights() {
        let ctime = vec![3.0, 4.0, 6.0, 8.0, 9.0];
        let cprob = vec![
            11.0 / 12.0,
            (11.0 / 12.0) * (8.0 / 10.0),
            (11.0 / 12.0) * (8.0 / 10.0) * (5.0 / 6.0),
            (11.0 / 12.0) * (8.0 / 10.0) * (5.0 / 6.0) * (3.0 / 4.0),
            (11.0 / 12.0) * (8.0 / 10.0) * (5.0 / 6.0) * (3.0 / 4.0) * (2.0 / 3.0),
        ];

        let result = finegray(
            &[0.0, 0.0],
            &[4.0, 2.0],
            &ctime,
            &cprob,
            &[true, false],
            &[true, true, true, true, true],
        )
        .unwrap();

        assert_eq!(result.row, vec![1, 1, 1, 1, 2]);
        assert_eq!(result.start, vec![0.0, 4.0, 6.0, 8.0, 0.0]);
        assert_eq!(result.end, vec![4.0, 6.0, 8.0, 9.0, 2.0]);
        assert_eq!(result.add, vec![0, 1, 2, 3, 0]);

        let expected_wt = [1.0, 5.0 / 6.0, 5.0 / 8.0, 5.0 / 12.0, 1.0];
        assert_eq!(result.wt.len(), expected_wt.len());
        for (&actual, &expected) in result.wt.iter().zip(expected_wt.iter()) {
            assert_close(actual, expected, 1e-12);
        }
    }

    #[test]
    fn test_finegray_preserves_duplicate_and_boundary_cut_semantics() {
        let tstart = vec![0.0; 5];
        let tstop = vec![1.0, 1.5, 4.0, 8.0, 0.5];
        let ctime = vec![1.0, 1.0, 2.0, 4.0, 4.0, 7.0];
        let cprob = vec![1.0, 0.9, 0.8, 0.7, 0.6, 0.5];
        let extend = vec![true; 5];
        let keep = vec![false, true, false, false, true, false];

        let result = finegray(&tstart, &tstop, &ctime, &cprob, &extend, &keep).unwrap();

        assert_eq!(result.row, vec![1, 1, 1, 2, 2, 3, 3, 4, 5, 5, 5]);
        assert_eq!(
            result.start,
            vec![0.0, 1.0, 4.0, 0.0, 4.0, 0.0, 4.0, 0.0, 0.0, 1.0, 4.0]
        );
        assert_eq!(
            result.end,
            vec![1.0, 1.0, 4.0, 2.0, 4.0, 4.0, 4.0, 8.0, 1.0, 1.0, 4.0]
        );
        assert_eq!(result.add, vec![0, 1, 2, 0, 1, 0, 1, 0, 0, 1, 2]);
        let expected_wt = vec![
            1.0,
            0.9,
            0.6,
            1.0,
            0.6 / 0.8,
            1.0,
            0.6 / 0.7,
            1.0,
            1.0,
            0.9,
            0.6,
        ];
        assert_eq!(result.wt, expected_wt);
    }

    #[test]
    fn test_finegray_optimized_expansion_matches_naive_reference() {
        for seed in 0..512 {
            let mut rng = crate::internal::rng::Rng::with_seed(seed);
            let n = rng.usize(0..24);
            let ncut = rng.usize(0..20);
            let mut current_cut = -2.0;
            let ctime: Vec<f64> = (0..ncut)
                .map(|_| {
                    current_cut += rng.usize(0..4) as f64;
                    current_cut
                })
                .collect();
            let cprob: Vec<f64> = (0..ncut).map(|idx| 1.0 / (idx as f64 + 1.0)).collect();
            let keep: Vec<bool> = (0..ncut).map(|_| rng.bool()).collect();
            let mut tstop = Vec::with_capacity(n);
            let mut tstart = Vec::with_capacity(n);
            let mut extend = Vec::with_capacity(n);
            for _ in 0..n {
                let stop = if ncut == 0 {
                    rng.usize(0..10) as f64
                } else {
                    match rng.usize(0..4) {
                        0 => ctime[rng.usize(0..ncut)],
                        1 => ctime[0] - 1.0,
                        2 => ctime[ncut - 1] + 1.0,
                        _ => ctime[rng.usize(0..ncut)] + 0.5,
                    }
                };
                tstop.push(stop);
                tstart.push(stop - rng.usize(0..4) as f64);
                extend.push(rng.bool());
            }

            let actual = finegray(&tstart, &tstop, &ctime, &cprob, &extend, &keep).unwrap();
            let expected = compute_finegray_naive(&tstart, &tstop, &ctime, &cprob, &extend, &keep);
            assert_output_eq(&actual, &expected);
        }
    }

    #[test]
    fn test_finegray_public_api_rejects_malformed_inputs() {
        let message = |result: SurvivalResult<FineGrayOutput>| result.unwrap_err().to_string();
        assert!(message(finegray(&[0.0], &[], &[], &[], &[true], &[])).contains("tstop length"));
        assert!(
            message(finegray(&[2.0], &[1.0], &[], &[], &[true], &[])).contains("exceeds tstop")
        );
        assert!(
            message(finegray(
                &[0.0],
                &[1.0],
                &[2.0, 1.0],
                &[1.0, 1.0],
                &[true],
                &[true, true]
            ))
            .contains("ctime must be sorted")
        );
        assert!(
            message(finegray(&[0.0], &[1.0], &[1.0], &[-0.1], &[true], &[true]))
                .contains("cprob must contain values")
        );
        assert!(message(finegray(&[f64::NAN], &[1.0], &[], &[], &[true], &[])).contains("tstart"));
        assert!(
            message(finegray(
                &[0.0],
                &[1.0],
                &[1.0],
                &[f64::NAN],
                &[true],
                &[true]
            ))
            .contains("cprob contains non-finite value")
        );
    }

    #[test]
    fn test_finegray_allows_harmless_zero_probability_tails() {
        let result = finegray(
            &[0.0, 0.0],
            &[1.0, 3.0],
            &[1.0, 2.0, 3.0],
            &[1.0, 0.5, 0.0],
            &[true, true],
            &[true, true, true],
        )
        .unwrap();

        assert_eq!(result.row, vec![1, 1, 1, 2]);
        assert_eq!(result.start, vec![0.0, 1.0, 2.0, 0.0]);
        assert_eq!(result.end, vec![1.0, 2.0, 3.0, 3.0]);
        assert_eq!(result.wt, vec![1.0, 0.5, 0.0, 1.0]);
        assert_eq!(result.add, vec![0, 1, 2, 0]);
    }

    #[test]
    fn test_finegray_rejects_zero_probability_before_later_kept_cut() {
        let error = finegray(
            &[0.0],
            &[2.0],
            &[1.0, 2.0, 3.0],
            &[1.0, 0.0, 0.0],
            &[true],
            &[true, false, true],
        )
        .unwrap_err();

        assert!(error.to_string().contains("probability is zero"));
    }

    #[test]
    fn test_finegray_parallel_and_unit_denom_match_naive_bitwise() {
        // Exercises parallel fill path (total >= 262_144) with non-trivial cprob ratios and
        // verifies exact `.to_bits()` parity against the naive reference.
        let n = 1200usize;
        let ncut = 600usize;
        let ctime: Vec<f64> = (0..ncut).map(|i| (i + 1) as f64).collect();
        let cprob: Vec<f64> = (0..ncut)
            .map(|i| {
                if i == 0 {
                    1.0
                } else {
                    1.0 / (1.0 + 0.003 * i as f64)
                }
            })
            .collect();
        let keep: Vec<bool> = (0..ncut).map(|i| i % 2 == 1).collect();
        let tstart = vec![0.0; n];
        let tstop: Vec<f64> = (0..n).map(|i| ((i * 7) % 100) as f64 + 0.5).collect();
        let extend: Vec<bool> = (0..n).map(|i| i % 9 != 0).collect();

        let actual = finegray(&tstart, &tstop, &ctime, &cprob, &extend, &keep).unwrap();
        assert!(actual.row.len() >= 262_144);
        let expected = compute_finegray_naive(&tstart, &tstop, &ctime, &cprob, &extend, &keep);
        assert_output_eq(&actual, &expected);

        // Also test all_kept parallel path and -0.0 / 1.0 bitwise identity.
        let keep_all = vec![true; ncut];
        let mut cprob_neg_zero = cprob.clone();
        cprob_neg_zero[ncut - 1] = -0.0;
        let actual_all =
            finegray(&tstart, &tstop, &ctime, &cprob_neg_zero, &extend, &keep_all).unwrap();
        let expected_all =
            compute_finegray_naive(&tstart, &tstop, &ctime, &cprob_neg_zero, &extend, &keep_all);
        assert_output_eq(&actual_all, &expected_all);
    }
}
