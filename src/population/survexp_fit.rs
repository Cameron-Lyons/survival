use super::match_ratetable::align_us_year_axis_validated;
use super::pystep::{PystepTable, pystep_cell};
use super::ratetable::RateTable;
use crate::error::{SurvivalError, SurvivalResult};
use crate::internal::validation::{validate_finite, validate_length, validate_non_negative};
use ndarray::{Array2, ArrayView1};
use rayon::prelude::*;
use std::borrow::Cow;
use std::ops::Range;

/// Below this many subject-time steps the walk stays on the calling thread.
const PARALLEL_WORK_THRESHOLD: usize = 32_768;
/// Bytes of per-subject increments a block of subjects may hold while it is walked.
/// A subject holds two values per output time, so beyond 2^19 output times a block is
/// one subject, whose walk is long enough to run alone.
const BLOCK_SCRATCH_BYTES: usize = 16 << 20;

struct Pyears3bOutput {
    surv: Array2<f64>,
    n: Array2<usize>,
}

struct Pyears3bSubjects<'a> {
    group: &'a [usize],
    positions: &'a Array2<f64>,
    y: &'a [f64],
}

/// R's `pyears3b` walk of one subject, entering the rate table at `start` and
/// followed for `y`, through the output `times`; `data2` and `limits` are scratch.
/// Calls `emit(j, output_time, esurv_term, wvec_term)` for each reached output time
/// and returns how many output times the subject reaches.
#[inline(always)]
fn walk_subject_with(
    conditional: bool,
    table: &PystepTable<'_>,
    rates: &[f64],
    start: ArrayView1<'_, f64>,
    y: f64,
    times: &[f64],
    data2: &mut [f64],
    limits: &mut [f64],
    mut emit: impl FnMut(usize, f64, f64, f64),
) -> usize {
    for (value, &position) in data2.iter_mut().zip(start) {
        *value = position;
    }
    let mut cell_rate = 0.0;
    let mut cell_left = 0.0;
    let mut cumhaz: f64 = 0.0;
    let mut survival = 1.0;
    let mut timeleft = y;
    let mut time = 0.0;

    for (j, &output_time) in times.iter().enumerate() {
        if timeleft <= 0.0 {
            return j;
        }
        let thiscell = (output_time - time).min(timeleft);

        let mut etime = thiscell;
        let mut hazard = 0.0;
        while etime > 0.0 {
            if cell_left <= 0.0 {
                let cell = pystep_cell(table, data2, limits);
                cell_rate = rates[cell.index.unwrap_or(0)];
                cell_left = cell.time;
            }
            let dt = etime.min(cell_left);
            hazard += dt * cell_rate;
            cell_left = f64::INFINITY;
            for ((value, &limit), &factor) in data2.iter_mut().zip(&*limits).zip(table.factors) {
                if factor != 1 {
                    *value += dt;
                    cell_left = cell_left.min(limit - *value);
                }
            }
            etime -= dt;
        }
        let (esurv_term, wvec_term) = if output_time == 0.0 {
            (if conditional { 0.0 } else { 1.0 }, 1.0)
        } else if conditional {
            (hazard * thiscell, thiscell)
        } else {
            let next = (-(cumhaz + hazard)).exp();
            let pair = (next * thiscell, survival * thiscell);
            survival = next;
            pair
        };
        emit(j, output_time, esurv_term, wvec_term);
        cumhaz += hazard;
        time += thiscell;
        timeleft -= thiscell;
    }
    times.len()
}

/// The walked terms of one block of subjects, `times.len()` slots per subject.
struct BlockIncrements<'a> {
    group: &'a [usize],
    esurv: &'a [f64],
    wvec: &'a [f64],
    reached: &'a [usize],
}

/// Adds a block's terms to the output rows `rows`, held row-major over `n_groups`
/// groups in `esurv`, `wvec` and `nsurv`. Subjects are taken in data order, so each
/// sum receives its terms in the order of R's sequential loop.
fn add_block(
    block: &BlockIncrements<'_>,
    times: &[f64],
    rows: Range<usize>,
    n_groups: usize,
    esurv: &mut [f64],
    wvec: &mut [f64],
    nsurv: &mut [usize],
) {
    let ntime = times.len();
    for (k, (&g, &reached)) in block.group.iter().zip(block.reached).enumerate() {
        let end = reached.clamp(rows.start, rows.end);
        let terms = k * ntime + rows.start..k * ntime + end;
        let row_terms = times[rows.start..end]
            .iter()
            .zip(&block.esurv[terms.clone()])
            .zip(&block.wvec[terms]);
        for (offset, ((&time, &esurv_term), &wvec_term)) in row_terms.enumerate() {
            let cell = offset * n_groups + g;
            if time == 0.0 {
                esurv[cell] = esurv_term;
                wvec[cell] = wvec_term;
            } else {
                esurv[cell] += esurv_term;
                wvec[cell] += wvec_term;
            }
            nsurv[cell] += 1;
        }
    }
}

fn pyears3b(
    conditional: bool,
    table: &PystepTable<'_>,
    rates: &[f64],
    subjects: &Pyears3bSubjects<'_>,
    times: &[f64],
    n_groups: usize,
) -> Pyears3bOutput {
    let block = (BLOCK_SCRATCH_BYTES / (2 * size_of::<f64>() * times.len().max(1))).max(1);
    pyears3b_in_blocks(conditional, table, rates, subjects, times, n_groups, block)
}

/// [`pyears3b`] for `block` subjects at a time: the subjects of a block are walked
/// in parallel into their own terms, which are then added to the shared sums in
/// parallel over output times but in subject order. Each sum is therefore the one
/// R's sequential loop computes, bit for bit.
fn pyears3b_in_blocks(
    conditional: bool,
    table: &PystepTable<'_>,
    rates: &[f64],
    subjects: &Pyears3bSubjects<'_>,
    times: &[f64],
    n_groups: usize,
    block: usize,
) -> Pyears3bOutput {
    let Pyears3bSubjects {
        group,
        positions,
        y,
    } = *subjects;
    let n = y.len();
    let ntime = times.len();
    let edim = table.factors.len();
    let mut esurv = Array2::<f64>::zeros((ntime, n_groups));
    let mut wvec = Array2::<f64>::zeros((ntime, n_groups));
    let mut nsurv = Array2::<usize>::zeros((ntime, n_groups));

    if n > 0 && ntime > 0 && n_groups > 0 {
        let parallel = n.saturating_mul(ntime) >= PARALLEL_WORK_THRESHOLD;
        let esurv_cells = esurv.as_slice_mut().expect("zeros are in standard layout");
        let wvec_cells = wvec.as_slice_mut().expect("zeros are in standard layout");
        let nsurv_cells = nsurv.as_slice_mut().expect("zeros are in standard layout");

        if !parallel {
            let mut data2 = vec![0.0; edim];
            let mut limits = vec![0.0; edim];
            for i in 0..n {
                let g = group[i];
                walk_subject_with(
                    conditional,
                    table,
                    rates,
                    positions.row(i),
                    y[i],
                    times,
                    &mut data2,
                    &mut limits,
                    |j, output_time, esurv_term, wvec_term| {
                        let cell = j * n_groups + g;
                        if output_time == 0.0 {
                            esurv_cells[cell] = esurv_term;
                            wvec_cells[cell] = wvec_term;
                        } else {
                            esurv_cells[cell] += esurv_term;
                            wvec_cells[cell] += wvec_term;
                        }
                        nsurv_cells[cell] += 1;
                    },
                );
            }
        } else {
            let rows_per_task = ntime.div_ceil(4 * rayon::current_num_threads());
            let cells_per_task = rows_per_task * n_groups;
            let block = block.clamp(1, n);
            let mut block_esurv = vec![0.0; block * ntime];
            let mut block_wvec = vec![0.0; block * ntime];
            let mut reached = vec![0; block];

            for first in (0..n).step_by(block) {
                let size = block.min(n - first);
                block_esurv[..size * ntime]
                    .par_chunks_mut(ntime)
                    .zip(block_wvec[..size * ntime].par_chunks_mut(ntime))
                    .zip(reached[..size].par_iter_mut())
                    .enumerate()
                    .for_each_init(
                        || (vec![0.0; edim], vec![0.0; edim]),
                        |(data2, limits), (k, ((esurv, wvec), reached))| {
                            *reached = walk_subject_with(
                                conditional,
                                table,
                                rates,
                                positions.row(first + k),
                                y[first + k],
                                times,
                                data2,
                                limits,
                                |j, _, esurv_term, wvec_term| {
                                    esurv[j] = esurv_term;
                                    wvec[j] = wvec_term;
                                },
                            );
                        },
                    );
                let walked = BlockIncrements {
                    group: &group[first..first + size],
                    esurv: &block_esurv,
                    wvec: &block_wvec,
                    reached: &reached[..size],
                };
                esurv_cells
                    .par_chunks_mut(cells_per_task)
                    .zip(wvec_cells.par_chunks_mut(cells_per_task))
                    .zip(nsurv_cells.par_chunks_mut(cells_per_task))
                    .enumerate()
                    .for_each(|(task, ((esurv, wvec), nsurv))| {
                        let first_row = task * rows_per_task;
                        let rows = first_row..(first_row + rows_per_task).min(ntime);
                        add_block(&walked, times, rows, n_groups, esurv, wvec, nsurv);
                    });
            }
        }
    }

    for (value, &weight) in esurv.iter_mut().zip(wvec.iter()) {
        if weight > 0.0 {
            if conditional {
                *value = (-*value / weight).exp();
            } else {
                *value /= weight;
            }
        } else if conditional {
            *value = (-*value).exp();
        }
    }
    Pyears3bOutput {
        surv: esurv,
        n: nsurv,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SurvexpFit {
    pub times: Vec<f64>,
    pub surv: Array2<f64>,
    pub n: Array2<usize>,
}

pub fn survexp_fit(
    group: &[usize],
    positions: &Array2<f64>,
    y: Option<&[f64]>,
    times: &[f64],
    conditional: bool,
    ratetable: &RateTable,
) -> SurvivalResult<SurvexpFit> {
    let n = positions.nrows();
    ratetable.validate_positions(positions)?;
    validate_length(n, group.len(), "group")?;
    let n_groups = match group.iter().max() {
        Some(g) => g
            .checked_add(1)
            .ok_or_else(|| SurvivalError::invalid_input("group codes exceed addressable memory"))?,
        None => 0,
    };
    validate_finite(times, "times")?;
    validate_non_negative(times, "times")?;
    let times = if times.windows(2).all(|w| w[0] < w[1]) {
        times.to_vec()
    } else {
        let mut sorted = times.to_vec();
        sorted.sort_unstable_by(|a, b| a.total_cmp(b));
        sorted.dedup();
        sorted
    };
    if times.is_empty() {
        return Err(SurvivalError::invalid_input("times must not be empty"));
    }
    n_groups
        .checked_mul(times.len())
        .filter(|&cells| cells <= isize::MAX as usize / size_of::<f64>())
        .ok_or_else(|| SurvivalError::invalid_input("group codes exceed addressable memory"))?;
    let y: Cow<'_, [f64]> = match y {
        Some(values) => {
            validate_length(n, values.len(), "y")?;
            validate_finite(values, "y")?;
            Cow::Borrowed(values)
        }
        None => Cow::Owned(vec![times[times.len() - 1]; n]),
    };

    let aligned_positions;
    let positions_ref = if ratetable.us_year_dimension().is_some() {
        aligned_positions = {
            let mut copy = positions.clone();
            align_us_year_axis_validated(ratetable, &mut copy)?;
            copy
        };
        &aligned_positions
    } else {
        positions
    };
    let factors = ratetable.factor_flags();
    let cuts = ratetable.cut_slices();
    let table = PystepTable {
        factors: &factors,
        dims: &ratetable.dims,
        cuts: &cuts,
        edge: true,
    };
    let subjects = Pyears3bSubjects {
        group,
        positions: positions_ref,
        y: &y,
    };
    let Pyears3bOutput { mut surv, n } = pyears3b(
        conditional,
        &table,
        &ratetable.rates,
        &subjects,
        &times,
        n_groups,
    );
    if times.len() > 1 && n_groups > 0 {
        let flat = surv.as_slice_mut().expect("pyears3b output is row-major");
        if n_groups == 1 {
            let mut running = 1.0;
            for value in flat.iter_mut() {
                running *= *value;
                *value = running;
            }
        } else {
            let (first, rest) = flat.split_at_mut(n_groups);
            let mut prev = first;
            for row in rest.chunks_exact_mut(n_groups) {
                for (dst, &p) in row.iter_mut().zip(prev.iter()) {
                    *dst *= p;
                }
                prev = row;
            }
        }
    }
    Ok(SurvexpFit { times, surv, n })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::population::pystep::pystep;
    use crate::population::ratetable::DimType;
    use crate::population::ratetable_data::survexp_us_table;

    fn constant_table(rates: Vec<f64>, cuts: Vec<f64>) -> RateTable {
        let labels = cuts.iter().map(|c| c.to_string()).collect();
        RateTable::try_new(
            vec![rates.len()],
            vec!["age".into()],
            vec![labels],
            vec![Some(cuts)],
            vec![DimType::Continuous],
            rates,
        )
        .unwrap()
    }

    #[test]
    fn constant_rate_returns_cumulative_survival_and_counts() {
        let table = constant_table(vec![0.1], vec![0.0]);
        let fit = survexp_fit(
            &[0, 0],
            &ndarray::arr2(&[[0.0], [0.0]]),
            Some(&[3.0, 2.0]),
            &[1.0, 2.0, 3.0],
            false,
            &table,
        )
        .unwrap();
        for (k, value) in fit.surv.column(0).iter().enumerate() {
            assert!((value - (-0.1 * (k + 1) as f64).exp()).abs() < 1e-14);
        }
        assert_eq!(fit.n.column(0).to_vec(), vec![2, 2, 1]);
        assert_eq!(fit.times, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn cohort_and_conditional_reductions_are_distinct() {
        let table = constant_table(vec![0.1, 0.3], vec![0.0, 1.0]);
        let x = ndarray::arr2(&[[0.0], [1.0]]);
        let cohort = survexp_fit(&[0, 0], &x, Some(&[1.0, 1.0]), &[1.0], false, &table).unwrap();
        let conditional =
            survexp_fit(&[0, 0], &x, Some(&[1.0, 1.0]), &[1.0], true, &table).unwrap();
        let expected_cohort = ((-0.1f64).exp() + (-0.3f64).exp()) / 2.0;
        assert!((cohort.surv[[0, 0]] - expected_cohort).abs() < 1e-14);
        assert!((conditional.surv[[0, 0]] - (-0.2f64).exp()).abs() < 1e-14);
    }

    #[test]
    fn groups_form_separate_columns_and_times_are_sorted_unique() {
        let table = constant_table(vec![0.1, 0.3], vec![0.0, 1.0]);
        let fit = survexp_fit(
            &[0, 1],
            &ndarray::arr2(&[[0.0], [1.0]]),
            None,
            &[2.0, 1.0, 1.0],
            false,
            &table,
        )
        .unwrap();
        assert_eq!(fit.times, vec![1.0, 2.0]);
        assert!((fit.surv[[0, 0]] - (-0.1f64).exp()).abs() < 1e-14);
        assert!((fit.surv[[0, 1]] - (-0.3f64).exp()).abs() < 1e-14);
        assert!((fit.surv[[1, 0]] - (-0.4f64).exp()).abs() < 1e-14);
        assert_eq!(fit.n, ndarray::arr2(&[[1, 1], [1, 1]]));
    }

    #[test]
    fn time_zero_starts_every_curve_at_one() {
        let table = constant_table(vec![0.1], vec![0.0]);
        let fit = survexp_fit(
            &[0],
            &ndarray::arr2(&[[0.0]]),
            Some(&[5.0]),
            &[0.0, 1.0],
            true,
            &table,
        )
        .unwrap();
        assert_eq!(fit.surv[[0, 0]], 1.0);
        assert!((fit.surv[[1, 0]] - (-0.1f64).exp()).abs() < 1e-14);
    }

    fn pyears3b_c_hazards(
        table: &PystepTable<'_>,
        rates: &[f64],
        start: &[f64],
        y: f64,
        times: &[f64],
    ) -> Vec<(f64, f64)> {
        let mut data2 = start.to_vec();
        let (mut time, mut timeleft) = (0.0, y);
        let mut intervals = Vec::new();
        for &output_time in times {
            if timeleft <= 0.0 {
                break;
            }
            let thiscell = (output_time - time).min(timeleft);
            let (mut etime, mut hazard) = (thiscell, 0.0);
            while etime > 0.0 {
                let step = pystep(table, &data2, etime);
                hazard += step.time * rates[step.index.unwrap()];
                for (k, value) in data2.iter_mut().enumerate() {
                    if table.factors[k] != 1 {
                        *value += step.time;
                    }
                }
                etime -= step.time;
            }
            intervals.push((hazard, thiscell));
            time += thiscell;
            timeleft -= thiscell;
        }
        intervals
    }

    #[test]
    fn cached_cells_take_the_c_codes_steps_exactly() {
        let ratetable = survexp_us_table();
        let factors = ratetable.factor_flags();
        let cuts = ratetable.cut_slices();
        let table = PystepTable {
            factors: &factors,
            dims: &ratetable.dims,
            cuts: &cuts,
            edge: true,
        };
        let times: Vec<f64> = (1..=400).map(|k| k as f64 * 29.7).collect();
        let positions = ndarray::arr2(&[
            [-400.25, 1.0, -3652.5],
            [12345.678, 2.0, 1234.5],
            [21000.1, 1.0, 7305.3],
            [36524.9, 2.0, 11322.75],
        ]);
        let y = [11000.3, 6000.0, 9999.99, 11880.0];
        let subjects = Pyears3bSubjects {
            group: &[0, 1, 2, 3],
            positions: &positions,
            y: &y,
        };
        let fit = pyears3b(true, &table, &ratetable.rates, &subjects, &times, 4);
        for (g, start) in positions.rows().into_iter().enumerate() {
            let intervals =
                pyears3b_c_hazards(&table, &ratetable.rates, &start.to_vec(), y[g], &times);
            for (j, (hazard, thiscell)) in intervals.into_iter().enumerate() {
                assert_eq!(fit.surv[[j, g]], (-(hazard * thiscell) / thiscell).exp());
            }
        }
    }

    /// R's `pyears3b` as one sequential loop over the subjects: the bitwise reference
    /// for the blocked, parallel walk.
    fn pyears3b_reference(
        conditional: bool,
        table: &PystepTable<'_>,
        rates: &[f64],
        subjects: &Pyears3bSubjects<'_>,
        times: &[f64],
        n_groups: usize,
    ) -> Pyears3bOutput {
        let Pyears3bSubjects {
            group,
            positions,
            y,
        } = *subjects;
        let ntime = times.len();
        let edim = table.factors.len();
        let mut esurv = Array2::<f64>::zeros((ntime, n_groups));
        let mut wvec = Array2::<f64>::zeros((ntime, n_groups));
        let mut nsurv = Array2::<usize>::zeros((ntime, n_groups));
        let mut data2 = vec![0.0; edim];
        let mut limits = vec![0.0; edim];
        for i in 0..y.len() {
            for (j, value) in data2.iter_mut().enumerate() {
                *value = positions[[i, j]];
            }
            let mut cell_rate = 0.0;
            let mut cell_left = 0.0;
            let mut cumhaz: f64 = 0.0;
            let mut survival = 1.0;
            let mut timeleft = y[i];
            let g = group[i];
            let mut time = 0.0;
            for (j, &output_time) in times.iter().enumerate() {
                if timeleft <= 0.0 {
                    break;
                }
                let thiscell = (output_time - time).min(timeleft);
                let mut etime = thiscell;
                let mut hazard = 0.0;
                while etime > 0.0 {
                    if cell_left <= 0.0 {
                        let cell = pystep_cell(table, &data2, &mut limits);
                        cell_rate = rates[cell.index.unwrap_or(0)];
                        cell_left = cell.time;
                    }
                    let dt = etime.min(cell_left);
                    hazard += dt * cell_rate;
                    cell_left = f64::INFINITY;
                    for ((value, &limit), &factor) in
                        data2.iter_mut().zip(&limits).zip(table.factors)
                    {
                        if factor != 1 {
                            *value += dt;
                            cell_left = cell_left.min(limit - *value);
                        }
                    }
                    etime -= dt;
                }
                if output_time == 0.0 {
                    wvec[[j, g]] = 1.0;
                    esurv[[j, g]] = if conditional { 0.0 } else { 1.0 };
                } else if conditional {
                    esurv[[j, g]] += hazard * thiscell;
                    wvec[[j, g]] += thiscell;
                } else {
                    let next = (-(cumhaz + hazard)).exp();
                    esurv[[j, g]] += next * thiscell;
                    wvec[[j, g]] += survival * thiscell;
                    survival = next;
                }
                nsurv[[j, g]] += 1;
                cumhaz += hazard;
                time += thiscell;
                timeleft -= thiscell;
            }
        }
        for (value, &weight) in esurv.iter_mut().zip(wvec.iter()) {
            if weight > 0.0 {
                if conditional {
                    *value = (-*value / weight).exp();
                } else {
                    *value /= weight;
                }
            } else if conditional {
                *value = (-*value).exp();
            }
        }
        Pyears3bOutput {
            surv: esurv,
            n: nsurv,
        }
    }

    #[test]
    fn blocked_parallel_walk_matches_the_sequential_loop_bitwise() {
        let mut rng = crate::internal::rng::Rng::with_seed(20_261_116);
        let tables = [
            crate::population::ratetable_data::survexp_us_table(),
            crate::population::ratetable_data::survexp_usr_table(),
        ];
        for ratetable in tables {
            let factors = ratetable.factor_flags();
            let cuts = ratetable.cut_slices();
            let table = PystepTable {
                factors: &factors,
                dims: &ratetable.dims,
                cuts: &cuts,
                edge: true,
            };
            // Few subjects stay serial; the larger cases take the parallel walk, the
            // last with a group per subject as individual survival uses.
            for (n, ntime, n_groups) in [(1, 6, 1), (37, 12, 3), (700, 90, 4), (2500, 30, 2500)] {
                let positions = Array2::from_shape_fn((n, factors.len()), |(_, dim)| {
                    if factors[dim] == 1 {
                        rng.usize(1..=ratetable.dims[dim]) as f64
                    } else {
                        let (low, high) = (cuts[dim][0], cuts[dim][ratetable.dims[dim] - 1]);
                        low - 2000.0 + rng.f64() * (high - low + 4000.0)
                    }
                });
                // Whole days give ties between follow-up and output times; some
                // subjects have no follow-up at all.
                let y: Vec<f64> = (0..n)
                    .map(|_| {
                        if rng.f64() < 0.1 {
                            0.0
                        } else {
                            (rng.f64() * 12_000.0).round()
                        }
                    })
                    .collect();
                let group: Vec<usize> = if n_groups == n {
                    (0..n).collect()
                } else {
                    (0..n).map(|_| rng.usize(0..n_groups)).collect()
                };
                let mut times: Vec<f64> =
                    (0..ntime).map(|_| (rng.f64() * 13_000.0).round()).collect();
                times.extend(y.iter().take(3));
                if n > 1 {
                    times.push(0.0);
                }
                times.sort_by(f64::total_cmp);
                times.dedup();
                let subjects = Pyears3bSubjects {
                    group: &group,
                    positions: &positions,
                    y: &y,
                };
                for conditional in [false, true] {
                    let expected = pyears3b_reference(
                        conditional,
                        &table,
                        &ratetable.rates,
                        &subjects,
                        &times,
                        n_groups,
                    );
                    let expected_bits: Vec<u64> =
                        expected.surv.iter().map(|v| v.to_bits()).collect();
                    let blocked = [1, 7, 64, n].map(|block| {
                        pyears3b_in_blocks(
                            conditional,
                            &table,
                            &ratetable.rates,
                            &subjects,
                            &times,
                            n_groups,
                            block,
                        )
                    });
                    let default = pyears3b(
                        conditional,
                        &table,
                        &ratetable.rates,
                        &subjects,
                        &times,
                        n_groups,
                    );
                    for actual in blocked.iter().chain([&default]) {
                        let bits: Vec<u64> = actual.surv.iter().map(|v| v.to_bits()).collect();
                        assert_eq!(bits, expected_bits, "n {n}, conditional {conditional}");
                        assert_eq!(actual.n, expected.n, "n {n}, conditional {conditional}");
                    }
                }
            }
        }
    }

    #[test]
    fn positions_outside_the_table_are_rejected_not_indexed() {
        let table = survexp_us_table();
        let entry = 109.0 * 365.25;
        let attempt = |row: [f64; 3]| {
            survexp_fit(
                &[0],
                &ndarray::arr2(&[row]),
                None,
                &[0.0, 100.0],
                false,
                table,
            )
        };
        assert!(attempt([entry, 2.0, 18262.0]).is_ok());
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
    }

    #[test]
    fn rejects_bad_shapes_and_negative_times() {
        let table = constant_table(vec![0.1], vec![0.0]);
        let x = ndarray::arr2(&[[0.0]]);
        assert!(survexp_fit(&[0, 0], &x, None, &[1.0], false, &table).is_err());
        assert!(survexp_fit(&[0], &x, None, &[-1.0], false, &table).is_err());
        assert!(survexp_fit(&[0], &x, None, &[], false, &table).is_err());
        assert!(
            survexp_fit(
                &[0],
                &ndarray::arr2(&[[0.0, 1.0]]),
                None,
                &[1.0],
                false,
                &table
            )
            .is_err()
        );
    }
}
