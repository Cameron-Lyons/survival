//! Centring and scaling of the sorted covariates before the iterations, as
//! R's fitters do it.
//!
//! Each column statistic sums over the rows in the order of its column-wise
//! definition, so a few row-major passes over the matrix give the same bits
//! as one strided sweep per column and statistic.

use super::{CoxData, Joining};
use ndarray::{Array1, Array2};
use rayon::prelude::*;

const PARALLEL_SCALE_ROWS: usize = 8_192;
const PARALLEL_SCALE_CELLS: usize = 65_536;

#[derive(Clone, Copy)]
pub(super) enum ScaleKind {
    Coxfit6,
    Agfit4,
    Coxexact,
    Agexact,
}

pub(super) fn scale_center_parts(
    data: &mut CoxData,
    kind: ScaleKind,
    ag_by_stop: Option<&[Joining]>,
    doscale: &[bool],
    means_out: &mut [f64],
    scale_out: &mut [f64],
    beta_out: &mut [f64],
) {
    let CoxData {
        ref mut covar,
        ref weights,
        ref mut predictor_bounds,
        unit_weights,
        ..
    } = *data;
    let nused = covar.nrows();
    let nvar = covar.ncols();
    let (centers, means) = match kind {
        ScaleKind::Coxfit6 => {
            let means = weighted_column_means(covar, weights, unit_weights);
            (means.clone(), means)
        }
        ScaleKind::Agfit4 => {
            let by_stop = ag_by_stop.expect("agfit4 by_stop");
            (
                by_stop
                    .first()
                    .map_or_else(|| vec![0.0; nvar], |first| covar.row(first.row).to_vec()),
                plain_column_means(covar),
            )
        }
        ScaleKind::Coxexact | ScaleKind::Agexact => {
            let means = plain_column_means(covar);
            (means.clone(), means)
        }
    };
    let scales = match kind {
        ScaleKind::Coxfit6 => mean_abs_scales_all(covar, weights, unit_weights, &centers),
        ScaleKind::Agfit4 => {
            let by_stop = ag_by_stop.expect("agfit4 by_stop");
            mean_abs_scales_joining(covar, weights, unit_weights, &centers, by_stop)
        }
        ScaleKind::Coxexact => inverse_sds(covar, &centers),
        ScaleKind::Agexact => vec![1.0; centers.len()],
    };
    for (i, &scaled) in doscale.iter().enumerate() {
        (means_out[i], scale_out[i]) = if scaled {
            (means[i], scales[i])
        } else {
            (0.0, 1.0)
        };
    }
    predictor_bounds.fill(0.0);
    if nvar > 0 {
        let covar_flat = covar.as_slice_mut().expect("row-major covariates");
        let use_parallel =
            nused >= PARALLEL_SCALE_ROWS && nused.saturating_mul(nvar) >= PARALLEL_SCALE_CELLS;
        let scale_chunk = |chunk: &mut [f64]| -> Vec<f64> {
            let mut local_bounds = vec![0.0_f64; nvar];
            for row in chunk.chunks_exact_mut(nvar) {
                for i in 0..nvar {
                    if doscale[i] {
                        row[i] = (row[i] - centers[i]) * scales[i];
                    }
                    local_bounds[i] = local_bounds[i].max(row[i].abs());
                }
            }
            local_bounds
        };
        if use_parallel {
            const CHUNK: usize = 4096;
            let partial_bounds: Vec<Vec<f64>> = covar_flat
                .par_chunks_mut(CHUNK * nvar)
                .map(scale_chunk)
                .collect();
            for lb in partial_bounds {
                for (dst, src) in predictor_bounds.iter_mut().zip(lb) {
                    *dst = dst.max(src);
                }
            }
        } else {
            let lb = scale_chunk(covar_flat);
            predictor_bounds.copy_from_slice(&lb);
        }
    }
    for (beta, &scale) in beta_out.iter_mut().zip(scale_out.iter()) {
        *beta /= scale;
    }
}

/// Case-weighted column means. The sums fold from -0.0 in row order, as
/// `Iterator::sum` folds, so a column of negative zeros keeps its sign.
fn weighted_column_means(
    covar: &Array2<f64>,
    weights: &Array1<f64>,
    unit_weights: bool,
) -> Vec<f64> {
    let n = covar.nrows();
    let nvar = covar.ncols();
    if nvar == 0 {
        return Vec::new();
    }
    let flat = covar.as_slice().expect("row-major covariates");
    let w = weights.as_slice().expect("contiguous");
    if n >= PARALLEL_SCALE_ROWS && n.saturating_mul(nvar) >= PARALLEL_SCALE_CELLS {
        const CHUNK: usize = 4096;
        let parts: Vec<(f64, Vec<f64>)> = flat
            .par_chunks(CHUNK * nvar)
            .zip(w.par_chunks(CHUNK))
            .map(|(xc, wc)| {
                let mut sums = vec![0.0; nvar];
                if unit_weights {
                    accumulate_plain_sums(xc, nvar, &mut sums);
                    (wc.len() as f64, sums)
                } else {
                    let mut wsum = 0.0;
                    for (row, &weight) in xc.chunks_exact(nvar).zip(wc) {
                        wsum += weight;
                        for (s, &v) in sums.iter_mut().zip(row) {
                            *s += weight * v;
                        }
                    }
                    (wsum, sums)
                }
            })
            .collect();
        let mut total_weight = 0.0;
        let mut sums = vec![-0.0; nvar];
        for (pw, ps) in parts {
            total_weight += pw;
            for (s, v) in sums.iter_mut().zip(ps) {
                *s += v;
            }
        }
        return sums.into_iter().map(|sum| sum / total_weight).collect();
    }
    let total_weight: f64 = weights.sum();
    let mut sums = vec![-0.0; nvar];
    for (row, &weight) in flat.chunks_exact(nvar).zip(w) {
        for (sum, &value) in sums.iter_mut().zip(row) {
            *sum += weight * value;
        }
    }
    sums.into_iter().map(|sum| sum / total_weight).collect()
}

#[inline(always)]
fn accumulate_plain_fixed<const P: usize, const ABS: bool>(
    chunk: &[f64],
    centers: &[f64],
    sums: &mut [f64],
) {
    let mut acc = [0.0; P];
    acc.copy_from_slice(&sums[..P]);
    let mut c = [0.0; P];
    if ABS {
        c.copy_from_slice(&centers[..P]);
    }
    for row in chunk.chunks_exact(P) {
        for i in 0..P {
            acc[i] += if ABS { (row[i] - c[i]).abs() } else { row[i] };
        }
    }
    sums[..P].copy_from_slice(&acc);
}

#[inline]
fn accumulate_plain_sums(chunk: &[f64], nvar: usize, sums: &mut [f64]) {
    match nvar {
        1 => accumulate_plain_fixed::<1, false>(chunk, &[], sums),
        2 => accumulate_plain_fixed::<2, false>(chunk, &[], sums),
        3 => accumulate_plain_fixed::<3, false>(chunk, &[], sums),
        4 => accumulate_plain_fixed::<4, false>(chunk, &[], sums),
        _ => {
            for row in chunk.chunks_exact(nvar) {
                for (sum, &value) in sums.iter_mut().zip(row) {
                    *sum += value;
                }
            }
        }
    }
}

/// Plain column means. ndarray sums a strided column in row order from 0.0,
/// as this row-major pass does, but a contiguous one (the lone column of a
/// one-covariate matrix) with an unrolled fold, which that case keeps.
fn plain_column_means(covar: &Array2<f64>) -> Vec<f64> {
    let n = covar.nrows();
    let nvar = covar.ncols();
    let nused = n as f64;
    if nvar == 0 {
        return Vec::new();
    }
    let flat = covar.as_slice().expect("row-major covariates");
    if n >= PARALLEL_SCALE_ROWS && n.saturating_mul(nvar) >= PARALLEL_SCALE_CELLS {
        const CHUNK: usize = 4096;
        let parts: Vec<Vec<f64>> = flat
            .par_chunks(CHUNK * nvar)
            .map(|chunk| {
                let mut sums = vec![0.0; nvar];
                accumulate_plain_sums(chunk, nvar, &mut sums);
                sums
            })
            .collect();
        let mut sums = vec![0.0; nvar];
        for part in parts {
            for (s, v) in sums.iter_mut().zip(part) {
                *s += v;
            }
        }
        return sums.into_iter().map(|sum| sum / nused).collect();
    }
    if nvar == 1 {
        return vec![covar.column(0).sum() / nused];
    }
    let mut sums = vec![0.0; nvar];
    for row in flat.chunks_exact(nvar) {
        for (sum, &value) in sums.iter_mut().zip(row) {
            *sum += value;
        }
    }
    sums.into_iter().map(|sum| sum / nused).collect()
}

#[inline]
fn accumulate_plain_abs_sums(chunk: &[f64], centers: &[f64], sums: &mut [f64]) {
    let nvar = centers.len();
    match nvar {
        1 => accumulate_plain_fixed::<1, true>(chunk, centers, sums),
        2 => accumulate_plain_fixed::<2, true>(chunk, centers, sums),
        3 => accumulate_plain_fixed::<3, true>(chunk, centers, sums),
        4 => accumulate_plain_fixed::<4, true>(chunk, centers, sums),
        _ => {
            for row in chunk.chunks_exact(nvar) {
                for ((sum, &value), &center) in sums.iter_mut().zip(row).zip(centers) {
                    *sum += (value - center).abs();
                }
            }
        }
    }
}

fn finish_mean_abs_scales(weight: f64, abs_sums: Vec<f64>) -> Vec<f64> {
    abs_sums
        .into_iter()
        .map(|abs_sum| if abs_sum > 0.0 { weight / abs_sum } else { 1.0 })
        .collect()
}

/// R's scale `1 / mean(|x - centre|)` for each column over all `0..n` rows.
fn mean_abs_scales_all(
    covar: &Array2<f64>,
    weights: &Array1<f64>,
    unit_weights: bool,
    centers: &[f64],
) -> Vec<f64> {
    let n = covar.nrows();
    let nvar = centers.len();
    if nvar == 0 {
        return Vec::new();
    }
    let flat = covar.as_slice().expect("row-major covariates");
    let w = weights.as_slice().expect("contiguous");
    if n >= PARALLEL_SCALE_ROWS && n.saturating_mul(nvar) >= PARALLEL_SCALE_CELLS {
        const CHUNK: usize = 4096;
        let parts: Vec<(f64, Vec<f64>)> = flat
            .par_chunks(CHUNK * nvar)
            .zip(w.par_chunks(CHUNK))
            .map(|(xc, wc)| {
                let mut abs_sums = vec![0.0; nvar];
                if unit_weights {
                    accumulate_plain_abs_sums(xc, centers, &mut abs_sums);
                    (wc.len() as f64, abs_sums)
                } else {
                    let mut wsum = 0.0;
                    for (row, &case_weight) in xc.chunks_exact(nvar).zip(wc) {
                        wsum += case_weight;
                        for ((sum, &value), &center) in abs_sums.iter_mut().zip(row).zip(centers) {
                            *sum += case_weight * (value - center).abs();
                        }
                    }
                    (wsum, abs_sums)
                }
            })
            .collect();
        let mut weight = 0.0;
        let mut abs_sums = vec![0.0; nvar];
        for (pw, ps) in parts {
            weight += pw;
            for (s, v) in abs_sums.iter_mut().zip(ps) {
                *s += v;
            }
        }
        return finish_mean_abs_scales(weight, abs_sums);
    }
    let mut weight = 0.0;
    let mut abs_sums = vec![0.0; nvar];
    for (row, &case_weight) in flat.chunks_exact(nvar).zip(w) {
        weight += case_weight;
        for ((sum, &value), &center) in abs_sums.iter_mut().zip(row).zip(centers) {
            *sum += case_weight * (value - center).abs();
        }
    }
    finish_mean_abs_scales(weight, abs_sums)
}

/// R's scale `1 / mean(|x - centre|)` for each column over `by_stop` rows.
fn mean_abs_scales_joining(
    covar: &Array2<f64>,
    weights: &Array1<f64>,
    unit_weights: bool,
    centers: &[f64],
    by_stop: &[Joining],
) -> Vec<f64> {
    let m = by_stop.len();
    let nvar = centers.len();
    if nvar == 0 {
        return Vec::new();
    }
    let flat = covar.as_slice().expect("row-major covariates");
    let w = weights.as_slice().expect("contiguous");
    let sum_chunk = |chunk: &[Joining]| -> (f64, Vec<f64>) {
        let mut wsum = 0.0;
        let mut abs_sums = vec![0.0; nvar];
        if unit_weights {
            wsum = chunk.len() as f64;
            for j in chunk {
                let row = &flat[j.row * nvar..(j.row + 1) * nvar];
                for ((sum, &value), &center) in abs_sums.iter_mut().zip(row).zip(centers) {
                    *sum += (value - center).abs();
                }
            }
        } else {
            for j in chunk {
                let case_weight = w[j.row];
                wsum += case_weight;
                let row = &flat[j.row * nvar..(j.row + 1) * nvar];
                for ((sum, &value), &center) in abs_sums.iter_mut().zip(row).zip(centers) {
                    *sum += case_weight * (value - center).abs();
                }
            }
        }
        (wsum, abs_sums)
    };
    let (weight, abs_sums) =
        if m >= PARALLEL_SCALE_ROWS && m.saturating_mul(nvar) >= PARALLEL_SCALE_CELLS {
            let parts: Vec<_> = by_stop.par_chunks(4096).map(sum_chunk).collect();
            let mut weight = 0.0;
            let mut abs_sums = vec![0.0; nvar];
            for (pw, ps) in parts {
                weight += pw;
                for (s, v) in abs_sums.iter_mut().zip(ps) {
                    *s += v;
                }
            }
            (weight, abs_sums)
        } else {
            sum_chunk(by_stop)
        };
    finish_mean_abs_scales(weight, abs_sums)
}

/// coxexact's scale `1 / sd` about the centres. The squares form a contiguous
/// array, which ndarray sums with its unrolled fold.
fn inverse_sds(covar: &Array2<f64>, centers: &[f64]) -> Vec<f64> {
    let nused = covar.nrows() as f64;
    covar
        .columns()
        .into_iter()
        .zip(centers)
        .map(|(column, &center)| {
            let squares = column.mapv(|value| {
                let value = value - center;
                value * value
            });
            let sd = (squares.sum() / (nused - 1.0)).sqrt();
            if sd > 0.0 { 1.0 / sd } else { 1.0 }
        })
        .collect()
}
