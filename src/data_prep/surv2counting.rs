#[cfg(feature = "python")]
use super::id_value::IdValue;
use super::id_value::SubjectId;
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::FloatVec;
use crate::internal::validation::{validate_finite, validate_length};
use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Repeated {
    No,
    Yes,
    First,
}

impl Repeated {
    pub fn parse(value: &str) -> SurvivalResult<Self> {
        match value.to_lowercase().as_str() {
            "false" | "no" => Ok(Self::No),
            "true" | "yes" => Ok(Self::Yes),
            "first" => Ok(Self::First),
            _ => Err(SurvivalError::invalid_input(
                "invalid value for repeated option",
            )),
        }
    }
}

#[doc = " Counting-process rows, in the order of the input rows they start from."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct Surv2CountingResult {
    #[doc = " Zero-based input row each interval starts from (all but the last"]
    #[doc = " row of every subject)."]
    #[pyo3(get)]
    pub row: Vec<usize>,
    #[pyo3(get)]
    pub tstart: Vec<f64>,
    #[pyo3(get)]
    pub tstop: Vec<f64>,
    #[doc = " Outcome at `tstop`: 0 censored, otherwise the state code; `None`"]
    #[doc = " keeps a missing status of a plain 0/1 response."]
    #[pyo3(get)]
    pub status: Vec<Option<i32>>,
    #[doc = " The state the subject is in during the interval; absent when the"]
    #[doc = " first row of every subject is censored (ordinary or competing-risks"]
    #[doc = " data)."]
    #[pyo3(get)]
    pub istate: Option<Vec<i32>>,
    #[doc = " For each requested covariate (outer) and output row (inner), the"]
    #[doc = " input row whose value applies: the interval's own start row, or an"]
    #[doc = " earlier row of the subject when that value is missing."]
    #[pyo3(get)]
    pub carry_from: Vec<Vec<usize>>,
    #[doc = " Whether any subject has more than one interval, i.e. the response"]
    #[doc = " is of counting-process rather than right-censored type."]
    #[pyo3(get)]
    pub counting: bool,
}

#[inline]
fn f64_total_key(x: f64) -> u64 {
    let bits = x.to_bits();
    let mask = ((bits as i64) >> 63) as u64;
    bits ^ (mask >> 1) ^ (1u64 << 63)
}

fn finish_packed_runs<K: Ord + Send>(mut packed: Vec<(K, u64, usize)>) -> (Vec<usize>, Vec<usize>) {
    let n = packed.len();
    if n >= 16_384 {
        packed.par_sort_unstable();
    } else {
        packed.sort_unstable();
    }
    let mut isort = Vec::with_capacity(n);
    let mut run_ends = Vec::new();
    for p in 0..n {
        isort.push(packed[p].2);
        if p + 1 == n || packed[p].0 != packed[p + 1].0 {
            run_ends.push(p + 1);
        }
    }
    (isort, run_ends)
}

#[inline]
fn next_interval_status(
    raw: Option<i32>,
    has_states: bool,
    has_istate: bool,
    cur_state: i32,
    repeated: Repeated,
    seen: &mut Vec<i32>,
) -> (Option<i32>, Option<i32>) {
    let mut next_st = if has_states {
        Some(raw.unwrap_or(0))
    } else {
        raw
    };
    if repeated == Repeated::First
        && let Some(sv) = next_st
        && sv != 0
    {
        if seen.contains(&sv) {
            next_st = Some(0);
        } else {
            seen.push(sv);
        }
    }
    let emitted = if repeated == Repeated::No && has_istate && next_st == Some(cur_state) {
        Some(0)
    } else {
        next_st
    };
    (next_st, emitted)
}

/// Returns `(isort, run_ends)` where `isort` is sorted by `(id, time, row)` and
/// `run_ends` lists the exclusive end index in `isort` of each distinct subject run.
fn sort_subject_runs<I: SubjectId>(id: &[I], time: &[f64]) -> (Vec<usize>, Vec<usize>) {
    let n = id.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let mut int_keys: Vec<i64> = Vec::with_capacity(n);
    let (mut all_int, mut non_decreasing, mut prev_int) = (true, true, i64::MIN);
    for item in id {
        if let Some(k) = item.integer_key() {
            if !int_keys.is_empty() && k < prev_int {
                non_decreasing = false;
            }
            prev_int = k;
            int_keys.push(k);
        } else {
            all_int = false;
            break;
        }
    }
    if all_int {
        if non_decreasing {
            let mut isort: Vec<usize> = (0..n).collect();
            let mut run_ends = Vec::new();
            let mut start = 0usize;
            while start < n {
                let k = int_keys[start];
                let mut end = start + 1;
                while end < n && int_keys[end] == k {
                    end += 1;
                }
                if end - start > 1 {
                    let run = &mut isort[start..end];
                    if !run.windows(2).all(|w| time[w[0]] <= time[w[1]]) {
                        run.sort_unstable_by(|&a, &b| {
                            time[a].total_cmp(&time[b]).then_with(|| a.cmp(&b))
                        });
                    }
                }
                run_ends.push(end);
                start = end;
            }
            return (isort, run_ends);
        }
        let packed = (0..n)
            .map(|i| (int_keys[i], f64_total_key(time[i]), i))
            .collect();
        return finish_packed_runs(packed);
    }

    if let Some(str_keys) = id
        .iter()
        .map(SubjectId::str_key)
        .collect::<Option<Vec<_>>>()
    {
        let packed = (0..n)
            .map(|i| (str_keys[i], f64_total_key(time[i]), i))
            .collect();
        return finish_packed_runs(packed);
    }

    let keys: Vec<I::Key> = id.iter().map(SubjectId::key).collect();
    let mut isort: Vec<usize> = (0..n).collect();
    isort.sort_by(|&a, &b| {
        keys[a]
            .cmp(&keys[b])
            .then_with(|| time[a].total_cmp(&time[b]))
    });
    let mut run_ends = Vec::new();
    for p in 0..n {
        if p + 1 == n || keys[isort[p]] != keys[isort[p + 1]] {
            run_ends.push(p + 1);
        }
    }
    (isort, run_ends)
}

pub fn surv2counting<I: SubjectId>(
    id: &[I],
    time: &[f64],
    status: &[Option<i32>],
    has_states: bool,
    repeated: Repeated,
    missing: &[Vec<bool>],
) -> SurvivalResult<Surv2CountingResult> {
    let n = id.len();
    validate_length(n, time.len(), "time")?;
    validate_length(n, status.len(), "status")?;
    validate_finite(time, "time")?;
    for (c, column) in missing.iter().enumerate() {
        if column.len() != n {
            return Err(SurvivalError::invalid_input(format!(
                "missing[{c}] must have one entry per row"
            )));
        }
    }
    if status.iter().flatten().any(|&s| s < 0) {
        return Err(SurvivalError::invalid_input(
            "status codes must be non-negative",
        ));
    }

    // Fast path: large, already-grouped non-decreasing integer IDs with no missing-carry columns.
    // Processes subject-aligned chunks in parallel with zero global sort or `int_keys` copy!
    if n >= 16_384 && missing.is_empty() && id[0].integer_key().is_some() {
        let mut all_int_nondec = true;
        let mut prev_k = i64::MIN;
        for (idx, item) in id.iter().enumerate() {
            match item.integer_key() {
                Some(k) if idx == 0 || k >= prev_k => prev_k = k,
                _ => {
                    all_int_nondec = false;
                    break;
                }
            }
        }
        if all_int_nondec {
            let target_chunks = rayon::current_num_threads().clamp(2, 16);
            // Build subject run endpoints in one fast sequential pass (no Sync bound on I).
            let mut run_ends: Vec<usize> = Vec::with_capacity(n / 4);
            let mut cur_k = id[0].integer_key().unwrap();
            for (i, item) in id.iter().enumerate().take(n).skip(1) {
                let k = item.integer_key().unwrap();
                if k != cur_k {
                    run_ends.push(i);
                    cur_k = k;
                }
            }
            run_ends.push(n);

            let n_runs = run_ends.len();
            let runs_per_chunk = (n_runs / target_chunks).max(256);
            #[allow(clippy::type_complexity)]
            let chunk_res: Vec<(
                bool,
                bool,
                bool,
                Vec<usize>,
                Vec<f64>,
                Vec<f64>,
                Vec<Option<i32>>,
                Vec<i32>,
            )> = (0..n_runs.div_ceil(runs_per_chunk))
                .into_par_iter()
                .map(|c| -> SurvivalResult<_> {
                    let r_lo = c * runs_per_chunk;
                    let r_hi = (r_lo + runs_per_chunk).min(n_runs);
                    let row_lo = if r_lo == 0 { 0 } else { run_ends[r_lo - 1] };
                    let row_hi = run_ends[r_hi - 1];
                    let cap = (row_hi - row_lo).saturating_sub(r_hi - r_lo);
                    let mut c_row = Vec::with_capacity(cap);
                    let mut c_tstart = Vec::with_capacity(cap);
                    let mut c_tstop = Vec::with_capacity(cap);
                    let mut c_status = Vec::with_capacity(cap);
                    let mut c_istate = Vec::with_capacity(cap);
                    let mut c_all_first_cens = true;
                    let mut c_any_first_cens = false;
                    let mut c_counting = false;

                    let mut run_buf: Vec<usize> = Vec::with_capacity(32);
                    let mut seen: Vec<i32> = Vec::new();
                    let norm_status = |raw: Option<i32>| -> Option<i32> {
                        if has_states {
                            Some(raw.unwrap_or(0))
                        } else {
                            raw
                        }
                    };

                    let mut r_start = row_lo;
                    for &r_end in &run_ends[r_lo..r_hi] {
                        let len = r_end - r_start;
                        run_buf.clear();
                        if len == 1 {
                            run_buf.push(r_start);
                        } else {
                            // Fast check for already ascending or descending times within subject!
                            let mut asc = true;
                            let mut desc = true;
                            for p in r_start + 1..r_end {
                                if time[p - 1] > time[p] {
                                    asc = false;
                                }
                                if time[p - 1] < time[p] {
                                    desc = false;
                                }
                            }
                            if asc {
                                run_buf.extend(r_start..r_end);
                            } else if desc {
                                run_buf.extend((r_start..r_end).rev());
                            } else {
                                run_buf.extend(r_start..r_end);
                                run_buf.sort_unstable_by(|&a, &b| {
                                    time[a].total_cmp(&time[b]).then_with(|| a.cmp(&b))
                                });
                            }
                            for p in 1..len {
                                if time[run_buf[p - 1]] == time[run_buf[p]] {
                                    return Err(SurvivalError::invalid_input(
                                        "duplicated time for an id",
                                    ));
                                }
                            }
                        }

                        let first_st = status[run_buf[0]];
                        let first_is_cens = if has_states {
                            first_st.unwrap_or(0) == 0
                        } else {
                            first_st.is_none_or(|s| s == 0)
                        };
                        if first_is_cens {
                            c_any_first_cens = true;
                        } else {
                            c_all_first_cens = false;
                        }

                        if len > 1 {
                            if len > 2 {
                                c_counting = true;
                            }
                            let base_out = c_row.len();
                            c_row.resize(base_out + len - 1, 0);
                            c_tstart.resize(base_out + len - 1, 0.0);
                            c_tstop.resize(base_out + len - 1, 0.0);
                            c_status.resize(base_out + len - 1, None);
                            c_istate.resize(base_out + len - 1, 0);

                            // Since run_buf[0..len-1] are all in r_start..r_end except the last-time row,
                            // sorting (r_start_row, k) puts this subject's intervals directly in original row order!
                            let last_row = run_buf[len - 1];
                            let mut cur_state = 0i32;
                            if repeated == Repeated::First {
                                seen.clear();
                            }
                            let mut prev_st = norm_status(status[run_buf[0]]);
                            if repeated == Repeated::First
                                && let Some(s) = prev_st
                                && s != 0
                            {
                                seen.push(s);
                            }
                            for k in 0..len - 1 {
                                let row_s = run_buf[k];
                                let row_e = run_buf[k + 1];
                                // Direct O(1) output offset inside this subject's contiguous block!
                                let rel = row_s - r_start - usize::from(row_s > last_row);
                                let pos_out = base_out + rel;
                                c_row[pos_out] = row_s;
                                c_tstart[pos_out] = time[row_s];
                                c_tstop[pos_out] = time[row_e];
                                let s = prev_st.unwrap_or(0);
                                if s != 0 {
                                    cur_state = s;
                                }
                                c_istate[pos_out] = cur_state;

                                let (next_st, emitted_st) = next_interval_status(
                                    status[row_e],
                                    has_states,
                                    !first_is_cens,
                                    cur_state,
                                    repeated,
                                    &mut seen,
                                );
                                c_status[pos_out] = emitted_st;
                                prev_st = next_st;
                            }
                        }
                        r_start = r_end;
                    }
                    Ok((
                        c_all_first_cens,
                        c_any_first_cens,
                        c_counting,
                        c_row,
                        c_tstart,
                        c_tstop,
                        c_status,
                        c_istate,
                    ))
                })
                .collect::<SurvivalResult<Vec<_>>>()?;

            let all_first_censored = chunk_res.iter().all(|r| r.0);
            let any_first_censored = chunk_res.iter().any(|r| r.1);
            if !all_first_censored && any_first_censored {
                return Err(SurvivalError::invalid_input(
                    "everyone or no one should have an initial state",
                ));
            }
            let counting = chunk_res.iter().any(|r| r.2);
            let total_out: usize = chunk_res.iter().map(|r| r.3.len()).sum();
            let mut out_row = Vec::with_capacity(total_out);
            let mut tstart = Vec::with_capacity(total_out);
            let mut tstop = Vec::with_capacity(total_out);
            let mut out_status = Vec::with_capacity(total_out);
            let mut istate = (!all_first_censored).then(|| Vec::with_capacity(total_out));
            for (_, _, _, mut r, mut ts, mut te, mut st, mut istate_chunk) in chunk_res {
                out_row.append(&mut r);
                tstart.append(&mut ts);
                tstop.append(&mut te);
                out_status.append(&mut st);
                if let Some(ref mut dst) = istate {
                    dst.append(&mut istate_chunk);
                }
            }
            return Ok(Surv2CountingResult {
                row: out_row,
                tstart,
                tstop,
                status: out_status,
                istate,
                carry_from: Vec::new(),
                counting,
            });
        }
    }

    let (isort, run_ends) = sort_subject_runs(id, time);

    // Pass 1: validate no duplicate times per subject, check initial-state consistency,
    // mark starting rows for O(n) scatter into original row order, and detect `counting`.
    let mut is_start = vec![false; n];
    let mut all_first_censored = true;
    let mut any_first_censored = false;
    let mut counting = false;
    let mut run_start = 0usize;
    let mut n_out = 0usize;
    for &run_end in &run_ends {
        let len = run_end - run_start;
        for p in run_start + 1..run_end {
            if time[isort[p - 1]] == time[isort[p]] {
                return Err(SurvivalError::invalid_input("duplicated time for an id"));
            }
        }
        let first_st = status[isort[run_start]];
        let first_is_cens = if has_states {
            first_st.unwrap_or(0) == 0
        } else {
            first_st.is_none_or(|s| s == 0)
        };
        if first_is_cens {
            any_first_censored = true;
        } else {
            all_first_censored = false;
        }
        if len > 1 {
            if len > 2 {
                counting = true;
            }
            n_out += len - 1;
            for &row in &isort[run_start..run_end - 1] {
                is_start[row] = true;
            }
        }
        run_start = run_end;
    }
    if !all_first_censored && any_first_censored {
        return Err(SurvivalError::invalid_input(
            "everyone or no one should have an initial state",
        ));
    }
    let has_istate = !all_first_censored;

    // O(n) prefix scatter: compute final output index for each starting input row,
    // replacing the second O(n log n) sort completely.
    let mut out_pos = vec![0usize; n];
    let mut out_row = Vec::with_capacity(n_out);
    for (r, &flag) in is_start.iter().enumerate() {
        if flag {
            out_pos[r] = out_row.len();
            out_row.push(r);
        }
    }

    let mut tstart = vec![0.0; n_out];
    let mut tstop = vec![0.0; n_out];
    let mut out_status: Vec<Option<i32>> = vec![None; n_out];
    let mut istate = has_istate.then(|| vec![0i32; n_out]);
    let n_miss = missing.len();
    let mut carry_from: Vec<Vec<usize>> = (0..n_miss).map(|_| vec![0usize; n_out]).collect();
    let mut seen: Vec<i32> = Vec::new();
    let mut last_good = vec![0usize; n_miss];
    let mut has_good = vec![false; n_miss];

    let mut run_start = 0usize;
    for &run_end in &run_ends {
        let len = run_end - run_start;
        if len <= 1 {
            run_start = run_end;
            continue;
        }
        let run = &isort[run_start..run_end];
        if repeated == Repeated::First {
            seen.clear();
        }
        has_good.fill(false);

        let mut cur_state = 0i32;
        let norm_status = |raw: Option<i32>| -> Option<i32> {
            if has_states {
                Some(raw.unwrap_or(0))
            } else {
                raw
            }
        };

        let mut prev_st = norm_status(status[run[0]]);
        if repeated == Repeated::First
            && let Some(s) = prev_st
            && s != 0
        {
            seen.push(s);
        }

        for k in 0..len - 1 {
            let r_start = run[k];
            let r_stop = run[k + 1];
            let pos = out_pos[r_start];

            tstart[pos] = time[r_start];
            tstop[pos] = time[r_stop];

            if let Some(ref mut istate_vec) = istate {
                let s = prev_st.unwrap_or(0);
                if s != 0 {
                    cur_state = s;
                }
                istate_vec[pos] = cur_state;
            }

            let (next_st, emitted_st) = next_interval_status(
                status[r_stop],
                has_states,
                has_istate,
                cur_state,
                repeated,
                &mut seen,
            );
            out_status[pos] = emitted_st;
            prev_st = next_st;

            for c in 0..n_miss {
                if !missing[c][r_start] {
                    last_good[c] = r_start;
                    has_good[c] = true;
                    carry_from[c][pos] = r_start;
                } else if has_good[c] {
                    carry_from[c][pos] = last_good[c];
                } else {
                    carry_from[c][pos] = r_start;
                }
            }
        }
        run_start = run_end;
    }

    Ok(Surv2CountingResult {
        row: out_row,
        tstart,
        tstop,
        status: out_status,
        istate,
        carry_from,
        counting,
    })
}

#[doc = " Python entry point of [`surv2counting`]; `repeated` is `\"false\"`,"]
#[doc = " `\"true\"` or `\"first\"`."]
#[cfg(feature = "python")]
#[pyfunction(name = "surv2counting")]
#[pyo3(signature = (id, time, status, has_states=false, repeated="false", missing=Vec::new()))]
pub(crate) fn surv2counting_py(
    py: Python<'_>,
    id: Vec<IdValue>,
    time: FloatVec,
    status: Vec<Option<i32>>,
    has_states: bool,
    repeated: &str,
    missing: Vec<Vec<bool>>,
) -> PyResult<Surv2CountingResult> {
    if id.iter().any(IdValue::is_missing) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "id and time cannot be missing",
        ));
    }
    let repeated = Repeated::parse(repeated)?;
    Ok(py.detach(|| surv2counting(&id, &time, &status, has_states, repeated, &missing))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subjects_become_intervals_in_original_row_order() {
        let id = [1i64, 2, 1, 1, 2];
        let time = [0.0, 0.0, 5.0, 2.0, 3.0];
        let status = [Some(1), Some(1), Some(3), Some(2), None];
        let out = surv2counting(&id, &time, &status, true, Repeated::No, &[]).unwrap();
        assert_eq!(out.row, vec![0, 1, 3]);
        assert_eq!(out.tstart, vec![0.0, 0.0, 2.0]);
        assert_eq!(out.tstop, vec![2.0, 3.0, 5.0]);
        assert_eq!(out.status, vec![Some(2), Some(0), Some(3)]);
        assert_eq!(out.istate, Some(vec![1, 1, 2]));
        assert!(out.counting);
    }

    #[test]
    fn repeated_states_are_censored_unless_allowed() {
        let id = [1i64, 1, 1];
        let time = [0.0, 1.0, 2.0];
        let status = [Some(1), Some(1), Some(2)];
        let stutter = surv2counting(&id, &time, &status, true, Repeated::No, &[]).unwrap();
        assert_eq!(stutter.status, vec![Some(0), Some(2)]);
        let repeated = surv2counting(&id, &time, &status, true, Repeated::Yes, &[]).unwrap();
        assert_eq!(repeated.status, vec![Some(1), Some(2)]);
        let first = surv2counting(
            &[1i64, 1, 1, 1],
            &[0.0, 1.0, 2.0, 3.0],
            &[Some(1), Some(2), Some(1), Some(2)],
            true,
            Repeated::First,
            &[],
        )
        .unwrap();
        assert_eq!(first.status, vec![Some(2), Some(0), Some(0)]);
        assert_eq!(first.istate, Some(vec![1, 2, 2]));
    }

    #[test]
    fn censored_first_rows_give_no_initial_state_and_right_censored_type() {
        let id = ["a", "a", "b", "b"];
        let time = [0.0, 4.0, 0.0, 6.0];
        let status = [Some(0), Some(1), Some(0), None];
        let out = surv2counting(&id, &time, &status, false, Repeated::No, &[]).unwrap();
        assert_eq!(out.istate, None);
        assert_eq!(out.status, vec![Some(1), None]);
        assert!(!out.counting);
        let mixed = surv2counting(
            &id,
            &time,
            &[Some(1), Some(1), Some(0), Some(1)],
            true,
            Repeated::No,
            &[],
        );
        assert!(mixed.is_err());
    }

    #[test]
    fn missing_covariates_are_carried_forward_within_subject() {
        let id = [1i64, 1, 1, 2, 2];
        let time = [0.0, 1.0, 2.0, 0.0, 1.0];
        let status = [Some(1), Some(0), Some(2), Some(1), Some(2)];
        let missing = vec![vec![false, true, true, true, false]];
        let out = surv2counting(&id, &time, &status, true, Repeated::No, &missing).unwrap();
        assert_eq!(out.row, vec![0, 1, 3]);
        assert_eq!(out.carry_from, vec![vec![0, 0, 3]]);
        assert_eq!(out.istate, Some(vec![1, 1, 1]));
    }

    #[test]
    fn rejects_duplicate_times_and_bad_shapes() {
        assert!(
            surv2counting(
                &[1i64, 1],
                &[0.0, 0.0],
                &[Some(1), Some(1)],
                true,
                Repeated::No,
                &[]
            )
            .is_err()
        );
        assert!(surv2counting(&[1i64], &[], &[Some(1)], true, Repeated::No, &[]).is_err());
        assert!(surv2counting(&[1i64], &[0.0], &[Some(1)], true, Repeated::No, &[vec![]]).is_err());
        assert!(surv2counting(&[1i64], &[0.0], &[Some(-1)], true, Repeated::No, &[]).is_err());
        assert!(Repeated::parse("maybe").is_err());
        assert_eq!(Repeated::parse("FIRST").unwrap(), Repeated::First);
    }
}
