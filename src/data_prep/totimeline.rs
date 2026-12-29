#[cfg(any(test, feature = "python"))]
use super::id_value::IdValue;
use super::id_value::{FastKey, SubjectId};
use crate::error::{SurvivalError, SurvivalResult};
#[cfg(feature = "python")]
use crate::internal::numpy_utils::{FloatVec, IntVec};
use crate::internal::validation::{validate_finite, validate_length};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::mem::MaybeUninit;

#[doc = " Timeline rows."]
#[derive(Debug, Clone, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct TotimelineResult {
    #[doc = " Zero-based input row that supplies the time and state."]
    #[pyo3(get)]
    pub time_row: Vec<usize>,
    #[doc = " Zero-based input row that supplies the covariates (a subject's last"]
    #[doc = " row is repeated for its final time point)."]
    #[pyo3(get)]
    pub covariate_row: Vec<usize>,
    #[pyo3(get)]
    pub time: Vec<f64>,
    #[doc = " State at `time`: `istate` on a subject's first row, the interval's"]
    #[doc = " outcome otherwise (0 for censored)."]
    #[pyo3(get)]
    pub state: Vec<i32>,
}

#[cold]
fn fail_timeline_validation(time1: &[f64], time2: &[f64], order_err: bool) -> SurvivalError {
    if let Err(err) = validate_finite(time1, "time1") {
        return err.into();
    }
    if let Err(err) = validate_finite(time2, "time2") {
        return err.into();
    }
    if order_err {
        return SurvivalError::invalid_input(
            "rows of a subject must be consecutive and in time order",
        );
    }
    unreachable!("fail_timeline_validation called without validation error")
}

fn fill_timeline_chunk(
    run_ends: &[usize],
    first_s: usize,
    time1: &[f64],
    time2: &[f64],
    status: &[i32],
    istate: &[i32],
    out_tr: &mut [MaybeUninit<usize>],
    out_cr: &mut [MaybeUninit<usize>],
    out_t: &mut [MaybeUninit<f64>],
    out_st: &mut [MaybeUninit<i32>],
) {
    let mut s = first_s;
    let mut dst = 0usize;
    for &e in run_ends {
        let len = e - s;
        // SAFETY: callers partition output slices so each run `s..e` occupies
        // exactly `len + 1` slots starting at `dst`, and `e <= time1.len()`.
        unsafe {
            out_tr.get_unchecked_mut(dst).write(s);
            let tr_ptr = out_tr.as_mut_ptr().add(dst + 1).cast::<usize>();
            let cr_ptr = out_cr.as_mut_ptr().add(dst).cast::<usize>();
            for k in 0..len {
                let v = s + k;
                *tr_ptr.add(k) = v;
                *cr_ptr.add(k) = v;
            }
            out_cr.get_unchecked_mut(dst + len).write(e - 1);

            out_t.get_unchecked_mut(dst).write(*time1.get_unchecked(s));
            std::ptr::copy_nonoverlapping(
                time2.as_ptr().add(s),
                out_t.as_mut_ptr().add(dst + 1).cast::<f64>(),
                len,
            );

            out_st
                .get_unchecked_mut(dst)
                .write(*istate.get_unchecked(s));
            std::ptr::copy_nonoverlapping(
                status.as_ptr().add(s),
                out_st.as_mut_ptr().add(dst + 1).cast::<i32>(),
                len,
            );
        }
        dst += len + 1;
        s = e;
    }
    debug_assert_eq!(dst, out_tr.len());
}

fn find_timeline_runs<I: SubjectId>(
    id: &[I],
    time1: &[f64],
    time2: &[f64],
) -> SurvivalResult<Vec<usize>> {
    let n = id.len();
    if !time1[0].is_finite() || !time2[0].is_finite() {
        return Err(fail_timeline_validation(time1, time2, false));
    }
    let mut run_ends = Vec::with_capacity(n.min(1024));
    if let Some(mut prev_key) = id[0].integer_key() {
        let (mut prev_t2, mut all_int) = (time2[0], true);
        for i in 1..n {
            // SAFETY: `totimeline` validated `time1.len() == time2.len() == id.len() == n`,
            // and the loop guarantees `1 <= i < n`.
            let (t1, t2) = unsafe { (*time1.get_unchecked(i), *time2.get_unchecked(i)) };
            if !t1.is_finite() || !t2.is_finite() {
                return Err(fail_timeline_validation(time1, time2, false));
            }
            // SAFETY: `i < n == id.len()`.
            let Some(cur_key) = unsafe { id.get_unchecked(i) }.integer_key() else {
                all_int = false;
                break;
            };
            if cur_key == prev_key {
                if t1 < prev_t2 {
                    return Err(fail_timeline_validation(time1, time2, true));
                }
            } else {
                run_ends.push(i);
                prev_key = cur_key;
            }
            prev_t2 = t2;
        }
        if all_int {
            run_ends.push(n);
            return Ok(run_ends);
        }
        run_ends.clear();
    }

    let (mut prev_key, mut prev_t2) = (FastKey::of(&id[0]), time2[0]);
    for i in 1..n {
        let (t1, t2) = (time1[i], time2[i]);
        if !t1.is_finite() || !t2.is_finite() {
            return Err(fail_timeline_validation(time1, time2, false));
        }
        let cur_key = FastKey::of(&id[i]);
        if cur_key == prev_key {
            if t1 < prev_t2 {
                return Err(fail_timeline_validation(time1, time2, true));
            }
        } else {
            run_ends.push(i);
            prev_key = cur_key;
        }
        prev_t2 = t2;
    }
    run_ends.push(n);
    Ok(run_ends)
}

pub fn totimeline<I: SubjectId>(
    id: &[I],
    time1: &[f64],
    time2: &[f64],
    status: &[i32],
    istate: &[i32],
) -> SurvivalResult<TotimelineResult> {
    let n = id.len();
    validate_length(n, time1.len(), "time1")?;
    validate_length(n, time2.len(), "time2")?;
    validate_length(n, status.len(), "status")?;
    validate_length(n, istate.len(), "istate")?;
    if n == 0 {
        return Ok(TotimelineResult {
            time_row: Vec::new(),
            covariate_row: Vec::new(),
            time: Vec::new(),
            state: Vec::new(),
        });
    }

    // Fused single pass: validate finiteness and within-subject chronological
    // order while recording subject run boundaries so Pass 2 never re-reads `id`.
    let run_ends = find_timeline_runs(id, time1, time2)?;
    let n_runs = run_ends.len();
    let out_len = n + n_runs;

    let mut time_row: Vec<usize> = Vec::with_capacity(out_len);
    let mut covariate_row: Vec<usize> = Vec::with_capacity(out_len);
    let mut time: Vec<f64> = Vec::with_capacity(out_len);
    let mut state: Vec<i32> = Vec::with_capacity(out_len);

    {
        let tr_dst = &mut time_row.spare_capacity_mut()[..out_len];
        let cr_dst = &mut covariate_row.spare_capacity_mut()[..out_len];
        let t_dst = &mut time.spare_capacity_mut()[..out_len];
        let st_dst = &mut state.spare_capacity_mut()[..out_len];

        let threads = if n >= 262_144 && n_runs >= 8 {
            rayon::current_num_threads().min(8)
        } else {
            1
        };

        if threads > 1 {
            let mut tr_rem = tr_dst;
            let mut cr_rem = cr_dst;
            let mut t_rem = t_dst;
            let mut st_rem = st_dst;
            let mut tasks = Vec::with_capacity(threads);
            let mut r_lo = 0usize;
            for c in 0..threads {
                if r_lo >= n_runs {
                    break;
                }
                let r_hi = if c + 1 == threads {
                    n_runs
                } else {
                    let target_row = ((c + 1) * n) / threads;
                    let idx = run_ends.partition_point(|&end| end < target_row);
                    (idx + 1).clamp(r_lo + 1, n_runs)
                };
                let first_s = if r_lo == 0 { 0 } else { run_ends[r_lo - 1] };
                let last_e = run_ends[r_hi - 1];
                let chunk_out_len = (last_e - first_s) + (r_hi - r_lo);
                let (tr_a, tr_b) = tr_rem.split_at_mut(chunk_out_len);
                let (cr_a, cr_b) = cr_rem.split_at_mut(chunk_out_len);
                let (t_a, t_b) = t_rem.split_at_mut(chunk_out_len);
                let (st_a, st_b) = st_rem.split_at_mut(chunk_out_len);
                tr_rem = tr_b;
                cr_rem = cr_b;
                t_rem = t_b;
                st_rem = st_b;
                tasks.push((&run_ends[r_lo..r_hi], first_s, tr_a, cr_a, t_a, st_a));
                r_lo = r_hi;
            }
            tasks
                .into_par_iter()
                .for_each(|(runs, first_s, tr_a, cr_a, t_a, st_a)| {
                    fill_timeline_chunk(
                        runs, first_s, time1, time2, status, istate, tr_a, cr_a, t_a, st_a,
                    );
                });
        } else {
            fill_timeline_chunk(
                &run_ends, 0, time1, time2, status, istate, tr_dst, cr_dst, t_dst, st_dst,
            );
        }
    }

    // SAFETY: `fill_timeline_chunk` initialized every slot in `0..out_len`.
    unsafe {
        time_row.set_len(out_len);
        covariate_row.set_len(out_len);
        time.set_len(out_len);
        state.set_len(out_len);
    }

    Ok(TotimelineResult {
        time_row,
        covariate_row,
        time,
        state,
    })
}

#[doc = " Python entry point of [`totimeline`]."]
#[cfg(feature = "python")]
#[pyfunction(name = "totimeline")]
pub(crate) fn totimeline_py(
    py: Python<'_>,
    id: Vec<IdValue>,
    time1: FloatVec,
    time2: FloatVec,
    status: IntVec,
    istate: IntVec,
) -> PyResult<TotimelineResult> {
    if id.iter().any(IdValue::is_missing) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "id must not contain missing values",
        ));
    }
    Ok(py.detach(|| totimeline(&id, &time1, &time2, &status, &istate))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data_prep::surv2counting::{Repeated, surv2counting};

    #[test]
    fn each_subject_gains_one_row() {
        let out = totimeline(
            &[1i64, 1, 2],
            &[0.0, 2.0, 0.0],
            &[2.0, 5.0, 3.0],
            &[2, 3, 0],
            &[1, 2, 1],
        )
        .unwrap();
        assert_eq!(out.time, vec![0.0, 2.0, 5.0, 0.0, 3.0]);
        assert_eq!(out.state, vec![1, 2, 3, 1, 0]);
        assert_eq!(out.time_row, vec![0, 0, 1, 2, 2]);
        assert_eq!(out.covariate_row, vec![0, 1, 1, 2, 2]);
    }

    #[test]
    fn round_trips_through_surv2counting() {
        let out = totimeline(
            &["a", "a", "b"],
            &[0.0, 2.0, 0.0],
            &[2.0, 5.0, 3.0],
            &[2, 3, 0],
            &[1, 2, 1],
        )
        .unwrap();
        let ids: Vec<&str> = out.time_row.iter().map(|&r| ["a", "a", "b"][r]).collect();
        let status: Vec<Option<i32>> = out.state.iter().map(|&s| Some(s)).collect();
        let back = surv2counting(&ids, &out.time, &status, true, Repeated::No, &[]).unwrap();
        assert_eq!(back.tstart, vec![0.0, 2.0, 0.0]);
        assert_eq!(back.tstop, vec![2.0, 5.0, 3.0]);
        assert_eq!(back.status, vec![Some(2), Some(3), Some(0)]);
        assert_eq!(back.istate, Some(vec![1, 2, 1]));
    }

    #[test]
    fn rejects_unordered_subjects_and_bad_shapes() {
        assert!(totimeline(&[1i64, 1], &[2.0, 0.0], &[3.0, 1.0], &[0, 1], &[1, 1]).is_err());
        assert!(totimeline(&[1i64], &[], &[1.0], &[0], &[1]).is_err());
        // Non-finite check takes precedence over within-subject time order error.
        let err = totimeline(
            &[1i64, 1, 2],
            &[2.0, 0.0, f64::NAN],
            &[3.0, 1.0, 2.0],
            &[0, 1, 0],
            &[1, 1, 1],
        )
        .unwrap_err();
        assert!(err.to_string().contains("time1"));
        assert!(
            totimeline::<i64>(&[], &[], &[], &[], &[])
                .unwrap()
                .time
                .is_empty()
        );
    }

    #[test]
    fn mixed_id_values_and_single_row_subjects_match_expected() {
        let ids = [
            IdValue::Int(1),
            IdValue::Str("a".into()),
            IdValue::Str("a".into()),
        ];
        let out = totimeline(
            &ids,
            &[0.0, 1.0, 3.0],
            &[2.0, 3.0, 5.0],
            &[1, 2, 0],
            &[0, 1, 1],
        )
        .unwrap();
        assert_eq!(out.time_row, vec![0, 0, 1, 1, 2]);
        assert_eq!(out.covariate_row, vec![0, 0, 1, 2, 2]);
        assert_eq!(out.time, vec![0.0, 2.0, 1.0, 3.0, 5.0]);
        assert_eq!(out.state, vec![0, 1, 1, 2, 0]);
    }
}
