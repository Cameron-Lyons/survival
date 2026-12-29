#[cfg(feature = "python")]
use super::id_value::IdValue;
use super::id_value::{FastKey, FxHashMap, FxHasher, SubjectId};
use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::validation::validate_length;
#[cfg(feature = "python")]
use pyo3::prelude::*;
use rayon::prelude::*;
use std::hash::{Hash, Hasher};

#[inline]
fn hash_str_fx(s: &str) -> u64 {
    let mut h = FxHasher::default();
    s.hash(&mut h);
    h.finish()
}

fn partition_str_chunks<const PARTS: usize, const SHIFT: u32>(
    keys: &[&str],
    filter: Option<&[f64]>,
) -> Vec<[Vec<u32>; PARTS]> {
    let n = keys.len();
    let chunk_size = 8192usize;
    let init_cap = chunk_size / PARTS + 32;
    (0..n.div_ceil(chunk_size))
        .into_par_iter()
        .map(|c| {
            let start = c * chunk_size;
            let end = (start + chunk_size).min(n);
            let mut buckets: [Vec<u32>; PARTS] =
                std::array::from_fn(|_| Vec::with_capacity(init_cap));
            for row in start..end {
                if filter.is_none_or(|y| !y[row].is_nan()) {
                    buckets[(hash_str_fx(keys[row]) >> SHIFT) as usize].push(row as u32);
                }
            }
            buckets
        })
        .collect()
}

fn build_csr_from_pairs(
    counts: &[u32],
    pairs: impl IntoIterator<Item = (u32, usize)>,
    y2: &[f64],
) -> (Vec<usize>, Vec<(f64, usize)>) {
    let ng = counts.len();
    let mut offsets = Vec::with_capacity(ng + 1);
    let mut total = 0usize;
    for &c in counts {
        offsets.push(total);
        total += c as usize;
    }
    offsets.push(total);
    let mut cursor = offsets[..ng].to_vec();
    let mut pool = vec![(0.0_f64, 0usize); total];
    for (g, row) in pairs {
        let pos = cursor[g as usize];
        cursor[g as usize] = pos + 1;
        pool[pos] = (y2[row], row);
    }
    for g in 0..ng {
        let (s, e) = (offsets[g], offsets[g + 1]);
        if e - s > 1 {
            pool[s..e].sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        }
    }
    (offsets, pool)
}

/// 16-partition L1/L2-cache parallel hash join for large string subject sets.
fn neardate_strings_parallel(
    s1: &[&str],
    y1: &[f64],
    s2: &[&str],
    y2: &[f64],
    best: NeardateBest,
) -> SurvivalResult<Vec<Option<usize>>> {
    const PARTS: usize = 16;
    const SHIFT: u32 = 60;
    let (ref_chunks, q_chunks) = rayon::join(
        || partition_str_chunks::<PARTS, SHIFT>(s2, Some(y2)),
        || partition_str_chunks::<PARTS, SHIFT>(s1, None),
    );

    type PartitionResult = (bool, Vec<(u32, Option<usize>)>);
    let part_results: Vec<PartitionResult> = (0..PARTS)
        .into_par_iter()
        .map(|p| {
            let ref_len: usize = ref_chunks.iter().map(|c| c[p].len()).sum();
            let q_len: usize = q_chunks.iter().map(|c| c[p].len()).sum();
            if ref_len == 0 || q_len == 0 {
                return (false, Vec::new());
            }

            let mut map: FxHashMap<&str, u32> =
                FxHashMap::with_capacity_and_hasher(ref_len, Default::default());
            let mut counts: Vec<u32> = Vec::with_capacity(ref_len);
            let mut first_row: Vec<u32> = Vec::with_capacity(ref_len);
            let mut ref_rows_local: Vec<(u32, usize)> = Vec::new();
            let mut any_multi = false;

            for chunk in &ref_chunks {
                for &row_u32 in &chunk[p] {
                    let row = row_u32 as usize;
                    let key = s2[row];
                    match map.get(key) {
                        None => {
                            let ng = counts.len() as u32;
                            map.insert(key, ng);
                            counts.push(1);
                            first_row.push(row_u32);
                            if any_multi {
                                ref_rows_local.push((ng, row));
                            }
                        }
                        Some(&g) => {
                            if !any_multi {
                                any_multi = true;
                                ref_rows_local.reserve(ref_len);
                                for (prev_g, &fr) in first_row.iter().enumerate() {
                                    ref_rows_local.push((prev_g as u32, fr as usize));
                                }
                            }
                            counts[g as usize] += 1;
                            ref_rows_local.push((g, row));
                        }
                    }
                }
            }

            let csr = any_multi.then(|| build_csr_from_pairs(&counts, ref_rows_local, y2));
            let mut matched = false;
            let mut answers = Vec::with_capacity(q_len);
            for chunk in &q_chunks {
                for &q_u32 in &chunk[p] {
                    let q = q_u32 as usize;
                    if let Some(&g) = map.get(s1[q]) {
                        matched = true;
                        let date = y1[q];
                        if !date.is_nan() {
                            let ans = match &csr {
                                None => {
                                    let r = first_row[g as usize] as usize;
                                    match_single(y2[r], r, date, best)
                                }
                                Some((offsets, pool)) => lookup_sorted(
                                    &pool[offsets[g as usize]..offsets[g as usize + 1]],
                                    date,
                                    best,
                                ),
                            };
                            if ans.is_some() {
                                answers.push((q_u32, ans));
                            }
                        }
                    }
                }
            }
            (matched, answers)
        })
        .collect();

    if !part_results.iter().any(|(m, _)| *m) {
        return Err(SurvivalError::invalid_input(
            "No valid entries in data set 2",
        ));
    }
    let mut out = vec![None; s1.len()];
    for (_, answers) in part_results {
        for (q, ans) in answers {
            out[q as usize] = ans;
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeardateBest {
    After,
    Prior,
}

impl NeardateBest {
    pub fn parse(value: &str) -> SurvivalResult<Self> {
        match value {
            v if !v.is_empty() && "after".starts_with(v) => Ok(Self::After),
            v if !v.is_empty() && "prior".starts_with(v) => Ok(Self::Prior),
            _ => Err(SurvivalError::invalid_input(
                "best must be 'after' or 'prior'",
            )),
        }
    }
}

#[inline]
fn lookup_sorted(rows: &[(f64, usize)], date: f64, best: NeardateBest) -> Option<usize> {
    if rows.len() == 1 {
        let (d, r) = rows[0];
        return match best {
            NeardateBest::After => (d >= date).then_some(r),
            NeardateBest::Prior => (d <= date).then_some(r),
        };
    }
    match best {
        NeardateBest::After => {
            let pos = rows.partition_point(|(d, _)| *d < date);
            rows.get(pos).map(|(_, row)| *row)
        }
        NeardateBest::Prior => {
            let pos = rows.partition_point(|(d, _)| *d <= date);
            pos.checked_sub(1).map(|p| rows[p].1)
        }
    }
}

#[inline]
fn match_single(cand_date: f64, cand_row: usize, date: f64, best: NeardateBest) -> Option<usize> {
    match best {
        NeardateBest::After => (cand_date >= date).then_some(cand_row),
        NeardateBest::Prior => (cand_date <= date).then_some(cand_row),
    }
}

fn dense_bounds<I: SubjectId>(ids: &[I], max_span: usize) -> Option<(i64, usize)> {
    if ids.is_empty() {
        return None;
    }
    let (mut low, mut high) = (i64::MAX, i64::MIN);
    for id in ids {
        let k = id.integer_key()?;
        low = low.min(k);
        high = high.max(k);
    }
    let span = usize::try_from(high.checked_sub(low)?).ok()?;
    (span <= max_span).then_some((low, span + 1))
}

fn build_and_sort_csr(
    n_groups: usize,
    counts: &[u32],
    row_group: &[u32],
    y2: &[f64],
) -> (Vec<usize>, Vec<(f64, usize)>) {
    let mut offsets = Vec::with_capacity(n_groups + 1);
    let mut total = 0usize;
    for &c in counts {
        offsets.push(total);
        total += c as usize;
    }
    offsets.push(total);

    let mut cursor = offsets[..n_groups].to_vec();
    let mut pool = vec![(0.0_f64, 0usize); total];
    for (row, &g) in row_group.iter().enumerate() {
        if g != u32::MAX {
            let pos = cursor[g as usize];
            cursor[g as usize] = pos + 1;
            pool[pos] = (y2[row], row);
        }
    }

    if total >= 16_384 && n_groups >= 64 {
        // Sort multi-element buckets in parallel by splitting pool into slices per bucket.
        let mut slices: Vec<&mut [(f64, usize)]> = Vec::with_capacity(n_groups);
        let mut rem = pool.as_mut_slice();
        for &c in counts {
            let (head, tail) = rem.split_at_mut(c as usize);
            if head.len() > 1 {
                slices.push(head);
            }
            rem = tail;
        }
        slices.into_par_iter().for_each(|bucket| {
            bucket.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        });
    } else {
        for g in 0..n_groups {
            let s = offsets[g];
            let e = offsets[g + 1];
            if e - s > 1 {
                pool[s..e].sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            }
        }
    }
    (offsets, pool)
}

#[inline(always)]
fn answer_grouped_queries<I: SubjectId>(
    id1: &[I],
    y1: &[f64],
    y2: &[f64],
    best: NeardateBest,
    counts: &[u32],
    first_row: &[u32],
    row_group: &[u32],
    any_multi: bool,
    lookup_g: impl Fn(&I) -> Option<usize>,
) -> SurvivalResult<Vec<Option<usize>>> {
    if !id1.iter().any(|id| lookup_g(id).is_some()) {
        return Err(SurvivalError::invalid_input(
            "No valid entries in data set 2",
        ));
    }
    if !any_multi {
        return Ok(id1
            .iter()
            .zip(y1)
            .map(|(id, &date)| {
                if date.is_nan() {
                    return None;
                }
                let r = first_row[lookup_g(id)?] as usize;
                match_single(y2[r], r, date, best)
            })
            .collect());
    }
    let (offsets, pool) = build_and_sort_csr(counts.len(), counts, row_group, y2);
    Ok(id1
        .iter()
        .zip(y1)
        .map(|(id, &date)| {
            if date.is_nan() {
                return None;
            }
            let g = lookup_g(id)?;
            lookup_sorted(&pool[offsets[g]..offsets[g + 1]], date, best)
        })
        .collect())
}

pub fn neardate<I: SubjectId>(
    id1: &[I],
    y1: &[f64],
    id2: &[I],
    y2: &[f64],
    best: NeardateBest,
) -> SurvivalResult<Vec<Option<usize>>> {
    validate_length(id1.len(), y1.len(), "y1")?;
    validate_length(id2.len(), y2.len(), "y2")?;

    let (n1, n2) = (id1.len(), id2.len());
    if n1 == 0 || n2 == 0 {
        return Err(SurvivalError::invalid_input(
            "No valid entries in data set 2",
        ));
    }

    // Fast path 1: restricted reference indexing when id1 is much smaller than id2.
    if n1 <= n2 / 16 {
        let mut q_map: FxHashMap<FastKey<'_, I::Key>, u32> =
            FxHashMap::with_capacity_and_hasher(n1, Default::default());
        let mut query_groups = Vec::with_capacity(n1);
        let mut n_groups = 0u32;
        for id in id1 {
            let g = *q_map.entry(FastKey::of(id)).or_insert_with(|| {
                let idx = n_groups;
                n_groups += 1;
                idx
            });
            query_groups.push(g);
        }
        let ng = n_groups as usize;
        let mut counts = vec![0u32; ng];
        let mut first_row = vec![0u32; ng];
        let mut matched_rows: Vec<(u32, usize)> = Vec::new();
        let (mut any_multi, mut any_valid) = (false, false);

        let mut record_hit = |g: u32, row: usize| {
            let gu = g as usize;
            if counts[gu] == 0 {
                first_row[gu] = row as u32;
            } else {
                any_multi = true;
            }
            counts[gu] += 1;
            any_valid = true;
            matched_rows.push((g, row));
        };
        if let Some((low, len)) = dense_bounds(id1, n1.saturating_mul(8).max(256)) {
            let mut table = vec![u32::MAX; len];
            for (i, id) in id1.iter().enumerate() {
                table[(id.integer_key().unwrap() - low) as usize] = query_groups[i];
            }
            for (row, (id, &date)) in id2.iter().zip(y2).enumerate() {
                if !date.is_nan()
                    && let Some(k) = id.integer_key()
                    && let Some(off) = k.checked_sub(low).and_then(|d| usize::try_from(d).ok())
                    && let Some(&g) = table.get(off)
                    && g != u32::MAX
                {
                    record_hit(g, row);
                }
            }
        } else {
            for (row, (id, &date)) in id2.iter().zip(y2).enumerate() {
                if !date.is_nan()
                    && let Some(&g) = q_map.get(&FastKey::of(id))
                {
                    record_hit(g, row);
                }
            }
        }
        if !any_valid {
            return Err(SurvivalError::invalid_input(
                "No valid entries in data set 2",
            ));
        }
        let csr = any_multi.then(|| build_csr_from_pairs(&counts, matched_rows, y2));
        return Ok(query_groups
            .iter()
            .zip(y1)
            .map(|(&g, &date)| {
                let gu = g as usize;
                if date.is_nan() || counts[gu] == 0 {
                    return None;
                }
                match &csr {
                    None => {
                        let r = first_row[gu] as usize;
                        match_single(y2[r], r, date, best)
                    }
                    Some((offsets, pool)) => {
                        lookup_sorted(&pool[offsets[gu]..offsets[gu + 1]], date, best)
                    }
                }
            })
            .collect());
    }

    // Fast path 2: dense integer keys in id2 (zero HashMap, zero per-subject Vecs).
    if let Some((low, len)) = dense_bounds(id2, n2.saturating_mul(4).max(256)) {
        let mut table = vec![u32::MAX; len];
        let (mut counts, mut first_row, mut row_group) = (Vec::new(), Vec::new(), Vec::new());
        let mut any_multi = false;
        for (row, (id, &date)) in id2.iter().zip(y2).enumerate() {
            if date.is_nan() {
                if any_multi {
                    row_group.push(u32::MAX);
                }
                continue;
            }
            let slot = (id.integer_key().unwrap() - low) as usize;
            let g = table[slot];
            if g == u32::MAX {
                let ng = counts.len() as u32;
                table[slot] = ng;
                counts.push(1);
                first_row.push(row as u32);
                if any_multi {
                    row_group.push(ng);
                }
            } else {
                if !any_multi {
                    any_multi = true;
                    row_group = vec![u32::MAX; n2];
                    for (prev_g, &fr) in first_row.iter().enumerate() {
                        row_group[fr as usize] = prev_g as u32;
                    }
                    row_group.truncate(row);
                }
                counts[g as usize] += 1;
                row_group.push(g);
            }
        }
        return answer_grouped_queries(
            id1,
            y1,
            y2,
            best,
            &counts,
            &first_row,
            &row_group,
            any_multi,
            |id| {
                let k = id.integer_key()?;
                let off = usize::try_from(k.checked_sub(low)?).ok()?;
                let g = *table.get(off)?;
                (g != u32::MAX).then_some(g as usize)
            },
        );
    }

    // Fast path 3: large string inputs -> 16-partition parallel L1/L2 hash join.
    if n1 >= 32_768
        && n2 >= 32_768
        && n1 <= u32::MAX as usize
        && n2 <= u32::MAX as usize
        && id1[0].str_key().is_some()
        && id2[0].str_key().is_some()
        && let (Some(s1), Some(s2)) = (
            id1.iter()
                .map(SubjectId::str_key)
                .collect::<Option<Vec<_>>>(),
            id2.iter()
                .map(SubjectId::str_key)
                .collect::<Option<Vec<_>>>(),
        )
    {
        return neardate_strings_parallel(&s1, y1, &s2, y2, best);
    }

    // General path (strings, sparse ints, IdValue): borrowed-key FxHashMap + flat CSR.
    let cap = n2.min(1 << 17);
    let mut map: FxHashMap<FastKey<'_, I::Key>, u32> =
        FxHashMap::with_capacity_and_hasher(cap, Default::default());
    let mut counts: Vec<u32> = Vec::with_capacity(cap);
    let mut first_row: Vec<u32> = Vec::with_capacity(cap);
    let mut row_group: Vec<u32> = Vec::new();
    let mut any_multi = false;

    for (row, (id, &date)) in id2.iter().zip(y2).enumerate() {
        if date.is_nan() {
            if any_multi {
                row_group.push(u32::MAX);
            }
            continue;
        }
        let key = FastKey::of(id);
        match map.get(&key) {
            None => {
                let ng = counts.len() as u32;
                map.insert(key, ng);
                counts.push(1);
                first_row.push(row as u32);
                if any_multi {
                    row_group.push(ng);
                }
            }
            Some(&g) => {
                if !any_multi {
                    any_multi = true;
                    row_group = vec![u32::MAX; n2];
                    for (prev_g, &fr) in first_row.iter().enumerate() {
                        row_group[fr as usize] = prev_g as u32;
                    }
                    row_group.truncate(row);
                }
                counts[g as usize] += 1;
                row_group.push(g);
            }
        }
    }
    answer_grouped_queries(
        id1,
        y1,
        y2,
        best,
        &counts,
        &first_row,
        &row_group,
        any_multi,
        |id| map.get(&FastKey::of(id)).map(|&g| g as usize),
    )
}

#[doc = " Subject ids from Python: an int64 array is read without per-element"]
#[doc = " conversion, anything else as int, float or str labels."]
#[cfg(feature = "python")]
pub(crate) enum NeardateIds {
    Ints(Vec<i64>),
    Labels(Vec<IdValue>),
}

#[cfg(feature = "python")]
impl NeardateIds {
    fn into_labels(self) -> Vec<IdValue> {
        match self {
            Self::Ints(values) => values.into_iter().map(IdValue::Int).collect(),
            Self::Labels(values) => values,
        }
    }
}

#[cfg(feature = "python")]
impl<'py> FromPyObject<'_, 'py> for NeardateIds {
    type Error = PyErr;

    fn extract(obj: pyo3::Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        use numpy::PyReadonlyArray1;

        if let Ok(array) = obj.extract::<PyReadonlyArray1<'py, i64>>() {
            return Ok(Self::Ints(array.as_array().to_vec()));
        }
        Ok(Self::Labels(obj.extract()?))
    }
}

#[doc = " Python entry point of [`neardate`]."]
#[cfg(feature = "python")]
#[pyfunction(name = "neardate")]
#[pyo3(signature = (id1, y1, id2, y2, best="after"))]
pub(crate) fn neardate_py(
    py: Python<'_>,
    id1: NeardateIds,
    y1: crate::internal::numpy_utils::FloatVec,
    id2: NeardateIds,
    y2: crate::internal::numpy_utils::FloatVec,
    best: &str,
) -> PyResult<Vec<Option<usize>>> {
    let best = NeardateBest::parse(best)?;
    Ok(py.detach(|| match (id1, id2) {
        (NeardateIds::Ints(id1), NeardateIds::Ints(id2)) => neardate(&id1, &y1, &id2, &y2, best),
        (id1, id2) => neardate(&id1.into_labels(), &y1, &id2.into_labels(), &y2, best),
    })?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc_example() -> (Vec<i64>, Vec<f64>, Vec<i64>, Vec<f64>) {
        (
            vec![1, 1, 2, 2, 2, 3, 4, 4, 5],
            vec![10.0, 20.0, 5.0, 15.0, 25.0, 30.0, 4.0, 12.0, 7.0],
            vec![1, 1, 1, 2, 2, 3, 4, 4, 4, 6],
            vec![8.0, 12.0, 22.0, 4.0, 26.0, 30.0, 3.0, 11.0, 13.0, 1.0],
        )
    }

    fn one_based(indices: &[Option<usize>]) -> Vec<Option<usize>> {
        indices.iter().map(|i| i.map(|v| v + 1)).collect()
    }

    #[test]
    fn matches_the_documentation_example() {
        let (id1, y1, id2, y2) = doc_example();
        let after = neardate(&id1, &y1, &id2, &y2, NeardateBest::After).unwrap();
        assert_eq!(
            one_based(&after),
            vec![
                Some(2),
                Some(3),
                Some(5),
                Some(5),
                Some(5),
                Some(6),
                Some(8),
                Some(9),
                None
            ]
        );
        let prior = neardate(&id1, &y1, &id2, &y2, NeardateBest::Prior).unwrap();
        assert_eq!(
            one_based(&prior),
            vec![
                Some(1),
                Some(2),
                Some(4),
                Some(4),
                Some(4),
                Some(6),
                Some(7),
                Some(8),
                None
            ]
        );
    }

    #[test]
    fn ties_keep_the_first_row_after_and_the_last_row_prior() {
        let after = neardate(
            &[1i64],
            &[10.0],
            &[1, 1],
            &[10.0, 10.0],
            NeardateBest::After,
        )
        .unwrap();
        assert_eq!(after, vec![Some(0)]);
        let prior = neardate(
            &[1i64],
            &[10.0],
            &[1, 1],
            &[10.0, 10.0],
            NeardateBest::Prior,
        )
        .unwrap();
        assert_eq!(prior, vec![Some(1)]);
    }

    #[test]
    fn signed_zero_dates_keep_the_reference_row_tie_order() {
        // survival::neardate(c(1, 1), c(1, 1), c(0, -0), c(0, -0))
        // returns c(1, 1), or c(2, 2) with best = "prior".
        for dates in [[0.0, -0.0], [-0.0, 0.0]] {
            for (best, expected) in [
                (NeardateBest::After, vec![Some(0); 2]),
                (NeardateBest::Prior, vec![Some(1); 2]),
            ] {
                assert_eq!(
                    neardate(&[1i64; 2], &[0.0, -0.0], &[1; 2], &dates, best).unwrap(),
                    expected,
                );
            }
        }
    }

    #[test]
    fn matches_linear_search_with_unqueried_subjects_and_missing_dates() {
        let id1 = ["b", "a", "b", "absent", "b", "a", "a"];
        let y1 = [
            1.0,
            0.0,
            f64::NAN,
            1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            2.0,
        ];
        let id2 = ["unused", "b", "a", "unused", "b", "a", "a", "b", "a"];
        let y2 = [
            1.0,
            1.0,
            0.0,
            2.0,
            1.0,
            -0.0,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ];
        for best in [NeardateBest::After, NeardateBest::Prior] {
            let expected: Vec<_> = id1
                .iter()
                .zip(y1)
                .map(|(id, date)| {
                    let mut found = None;
                    for (row, (candidate_id, &candidate_date)) in id2.iter().zip(&y2).enumerate() {
                        if id != candidate_id {
                            continue;
                        }
                        let is_better = match best {
                            NeardateBest::After => {
                                candidate_date >= date
                                    && found.is_none_or(|previous| candidate_date < y2[previous])
                            }
                            NeardateBest::Prior => {
                                candidate_date <= date
                                    && found.is_none_or(|previous| candidate_date >= y2[previous])
                            }
                        };
                        if is_better {
                            found = Some(row);
                        }
                    }
                    found
                })
                .collect();
            // Extra unrelated rows exercise the restricted reference index.
            for extra in [0, 128] {
                let mut references = id2.to_vec();
                references.extend(std::iter::repeat_n("unused", extra));
                let mut dates = y2.to_vec();
                dates.extend(std::iter::repeat_n(1.0, extra));
                for repeats in [1, 3] {
                    assert_eq!(
                        neardate(
                            &id1.repeat(repeats),
                            &y1.repeat(repeats),
                            &references,
                            &dates,
                            best,
                        )
                        .unwrap(),
                        expected.repeat(repeats),
                    );
                }
            }
        }
    }

    #[test]
    fn missing_dates_never_match_and_prefixes_are_accepted() {
        let after = neardate(
            &["a", "a", "a"],
            &[f64::NAN, 2.0, f64::INFINITY],
            &["a", "a", "a"],
            &[1.0, f64::NAN, f64::INFINITY],
            NeardateBest::After,
        )
        .unwrap();
        assert_eq!(after, vec![None, Some(2), Some(2)]);
        assert_eq!(NeardateBest::parse("a").unwrap(), NeardateBest::After);
        assert_eq!(NeardateBest::parse("pr").unwrap(), NeardateBest::Prior);
        assert!(NeardateBest::parse("").is_err());
        assert!(NeardateBest::parse("closest").is_err());
    }

    #[test]
    fn requires_a_usable_reference_row() {
        assert!(neardate(&[1i64], &[1.0], &[1], &[f64::NAN], NeardateBest::After).is_err());
        assert!(neardate(&[1i64], &[1.0], &[2], &[1.0], NeardateBest::After).is_err());
        assert!(neardate(&[1i64], &[], &[1], &[1.0], NeardateBest::After).is_err());
        assert!(
            neardate(
                &[1i64; 3],
                &[1.0; 3],
                &[1, 2],
                &[f64::NAN, 1.0],
                NeardateBest::After,
            )
            .is_err()
        );
    }
}
