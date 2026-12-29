use super::CoxData;
use crate::regression::log_scale::LogScale;
use ndarray::{ArrayView1, ArrayView2};

// At this magnitude a dot-product term can erase an otherwise well-resolved
// covariate effect. Keep this precision threshold separate from risk overflow:
// existing counting-process recentering remains unchanged for ordinary trials.
pub(super) const PREDICTOR_PRECISION_LIMIT: f64 = 67_108_864.0;

pub(crate) fn predictor_bound_needs_anchor(bound: f64) -> bool {
    bound > PREDICTOR_PRECISION_LIMIT
}

pub(crate) fn bounds_need_anchor(bounds: &[f64], beta: &[f64]) -> bool {
    bounds
        .iter()
        .zip(beta)
        .any(|(&bound, &b)| predictor_bound_needs_anchor(bound * b.abs()))
}

pub(crate) fn covariate_anchor_needed(x: ArrayView2<'_, f64>, beta: &[f64]) -> bool {
    let nvar = x.ncols().min(beta.len());
    if nvar == 0 || x.nrows() == 0 {
        return false;
    }
    let mut max_beta = 0.0_f64;
    let mut non_finite_beta = false;
    for &b in &beta[..nvar] {
        let ab = b.abs();
        if !ab.is_finite() {
            non_finite_beta = true;
        } else {
            max_beta = max_beta.max(ab);
        }
    }
    if !non_finite_beta && max_beta == 0.0 {
        return false;
    }
    if let Some(flat) = x.as_slice()
        && x.ncols() == nvar
        && !non_finite_beta
    {
        // Fast 1D vectorizable screen: if every entry satisfies |v| <= limit,
        // then |v * beta[j]| <= PREDICTOR_PRECISION_LIMIT - 1 < limit for all j.
        let safe_bound = (PREDICTOR_PRECISION_LIMIT - 1.0) / max_beta;
        if safe_bound.is_finite() {
            let all_safe = if flat.len() >= 131_072 {
                use rayon::prelude::*;
                flat.par_chunks(16_384)
                    .all(|chunk| chunk.iter().all(|&v| v.abs() <= safe_bound))
            } else {
                flat.iter().all(|&v| v.abs() <= safe_bound)
            };
            if all_safe {
                return false;
            }
        }
        return flat.chunks_exact(nvar).any(|row| {
            row.iter()
                .zip(beta)
                .any(|(&v, &b)| predictor_bound_needs_anchor((v * b).abs()))
        });
    }
    x.rows().into_iter().any(|row| {
        row.iter()
            .zip(beta)
            .any(|(&x, &b)| predictor_bound_needs_anchor((x * b).abs()))
    })
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    if !sum.is_finite() {
        return (sum, 0.0);
    }
    let part = sum - a;
    (sum, (a - (sum - part)) + (b - part))
}

fn compensated_dot(terms: impl Iterator<Item = (f64, f64)> + Clone) -> LogScale {
    let original = terms.clone();
    let (mut high, mut low) = (0.0, 0.0);
    for (difference, b) in terms {
        let product = difference * b;
        if !product.is_finite() {
            return LogScale::from_log(product);
        }
        let (sum, error) = two_sum(high, product);
        if !sum.is_finite() {
            return balanced_dot(original);
        }
        high = sum;
        low += error + difference.mul_add(b, -product);
    }
    let (origin, log_mass) = two_sum(high, low);
    normalized_parts(origin, log_mass)
}

// Only used if the ordinary compensated accumulation overflowed. Add an
// opposite-signed term whenever possible, so finite cancellations happen
// before a same-signed remainder can legitimately exceed f64's range.
fn balanced_dot(terms: impl Iterator<Item = (f64, f64)>) -> LogScale {
    let (mut positive, mut negative) = (Vec::new(), Vec::new());
    for (difference, b) in terms {
        let product = difference * b;
        if !product.is_finite() {
            return LogScale::from_log(product);
        }
        let term = (product, difference.mul_add(b, -product));
        if product >= 0.0 {
            positive.push(term);
        } else {
            negative.push(term);
        }
    }
    let (mut high, mut low) = (0.0, 0.0);
    while !positive.is_empty() || !negative.is_empty() {
        let next = if high > 0.0 {
            negative.pop().or_else(|| positive.pop())
        } else {
            positive.pop().or_else(|| negative.pop())
        };
        let (product, product_error) = next.expect("remaining product");
        let (sum, error) = two_sum(high, product);
        if !sum.is_finite() {
            return LogScale::from_log(sum);
        }
        high = sum;
        low += error + product_error;
    }
    let (origin, log_mass) = two_sum(high, low);
    normalized_parts(origin, log_mass)
}

fn normalized_parts(origin: f64, correction: f64) -> LogScale {
    if origin.is_finite() {
        LogScale::from_predictor_parts(origin, correction)
    } else {
        LogScale::from_log(origin)
    }
}

/// Retain both the large component and its correction until offsets cancel.
pub(crate) fn relative_covariate_scale(
    row: ArrayView1<'_, f64>,
    anchor: &[f64],
    beta: &[f64],
) -> LogScale {
    compensated_dot(
        row.iter()
            .zip(anchor)
            .zip(beta)
            .map(|((&x, &origin), &b)| (x - origin, b)),
    )
}

pub(crate) fn add_predictor_parts(left: LogScale, right: LogScale) -> LogScale {
    if left.log_mass.is_nan() {
        return left;
    }
    if right.log_mass.is_nan() {
        return right;
    }
    let (origin, error) = two_sum(left.origin, right.origin);
    if !origin.is_finite() {
        return LogScale::from_log(origin);
    }
    let (correction, correction_error) = two_sum(left.origin_correction, right.origin_correction);
    let (origin, correction) = two_sum(origin, correction + error);
    let (origin, correction) = two_sum(origin, correction + correction_error);
    if !origin.is_finite() {
        return LogScale::from_log(origin);
    }
    LogScale::new_parts(origin, correction, left.log_mass + right.log_mass)
}

impl CoxData {
    pub(super) fn needs_paired_predictors(&self, beta: &[f64]) -> bool {
        self.large_offset || bounds_need_anchor(&self.predictor_bounds, beta)
    }

    pub(super) fn predictor_scales(&self, beta: &[f64]) -> Vec<LogScale> {
        let mut values = vec![LogScale::EMPTY; self.time.len()];
        let mut start = 0;
        for end in 0..values.len() {
            if self.stratum_end[end] != 1 {
                continue;
            }
            let anchor = self.covar.row(end);
            for (person, value) in values.iter_mut().enumerate().take(end + 1).skip(start) {
                *value = add_predictor_parts(
                    LogScale::from_log(self.offset[person]),
                    relative_covariate_scale(
                        self.covar.row(person),
                        anchor.as_slice().expect("row-major covariates"),
                        beta,
                    ),
                );
            }
            start = end + 1;
        }
        values
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn covariate_low_parts_survive_offset_cancellation_and_are_renormalized() {
        let row = array![1.0, 1.0];
        for (large, small) in [(1e16, 0.3), (1e16, 1e8), (1e308, 1e292)] {
            let covariate = relative_covariate_scale(row.view(), &[0.0, 0.0], &[large, small]);
            let predictor = add_predictor_parts(LogScale::from_log(-large), covariate);
            assert_eq!(predictor.origin, small);
            assert_eq!(predictor.log_mass, 0.0);
            let (two, a, b) = predictor.mix(predictor);
            assert_eq!((a, b), (0.5, 0.5));
            assert_eq!(two.log_mass, 2.0_f64.ln());
        }
    }

    #[test]
    fn compensated_dot_recovers_finite_cancellation_before_reporting_overflow() {
        let row = array![1.0, 1.0, 1.0, 1.0, 1.0];
        let result =
            relative_covariate_scale(row.view(), &[0.; 5], &[1e308, 1e308, 0.3, -1e308, -1e308]);
        assert_eq!(result.log_value(), 0.3);
        let overflow = relative_covariate_scale(row.view(), &[0.; 5], &[1e308; 5]);
        assert_eq!(overflow.log_value(), f64::INFINITY);
        assert_eq!(
            add_predictor_parts(LogScale::from_log(-1e308), LogScale::from_log(-1e308)).log_value(),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn precision_limit_is_two_to_the_26th_and_exclusive() {
        assert_eq!(PREDICTOR_PRECISION_LIMIT, 2.0_f64.powi(26));
        assert!(!predictor_bound_needs_anchor(PREDICTOR_PRECISION_LIMIT));
        assert!(predictor_bound_needs_anchor(
            PREDICTOR_PRECISION_LIMIT.next_up()
        ));
        let half = 2.0_f64.powi(25);
        assert!(!bounds_need_anchor(&[half], &[-2.0]));
        assert!(bounds_need_anchor(&[half], &[(-2.0_f64).next_down()]));
        let row = array![[0.5, PREDICTOR_PRECISION_LIMIT]];
        assert!(!covariate_anchor_needed(row.view(), &[3.0, 1.0]));
        assert!(covariate_anchor_needed(row.view(), &[3.0, -1.5]));
    }

    fn counting_fit(covar: [f64; 6], offset: Option<f64>, scaled: bool) -> super::super::CoxFit {
        let mut builder = super::super::CoxFitBuilder::new(
            array![2., 3., 4., 5., 6., 7.],
            array![1, 0, 1, 1, 0, 1],
            ndarray::Array2::from_shape_vec((6, 1), covar.to_vec()).unwrap(),
        )
        .entry_times(array![0., 1., 0., 2., 1., 3.])
        .doscale(vec![scaled]);
        if let Some(offset) = offset {
            builder = builder.offset(ndarray::Array1::from_elem(6, offset));
        }
        let fit = builder.build().unwrap();
        assert!(matches!(fit.fitter, super::super::Fitter::Agfit4 { .. }));
        fit
    }

    #[test]
    fn ordinary_counting_process_fits_keep_unanchored_predictors_even_when_risks_overflow() {
        let ordinary = counting_fit([0.4, -1.2, 2.5, 0.0, 1.1, -0.7], None, true);
        for beta in [0.0, 1.5, -20.0] {
            assert!(!ordinary.data.needs_paired_predictors(&[beta]));
        }
        assert!(1000.0_f64.exp().is_infinite());
        let overflowing = counting_fit([1000., -1000., 500., 0., 250., -750.], None, false);
        assert!(!overflowing.data.needs_paired_predictors(&[1.0]));
        let imprecise = counting_fit([1e8, 0., 1., 2., 3., 4.], None, false);
        assert!(imprecise.data.needs_paired_predictors(&[1.0]));
        let offset = counting_fit([0.4, -1.2, 2.5, 0.0, 1.1, -0.7], Some(1e8), true);
        assert!(offset.data.needs_paired_predictors(&[0.0]));
    }
}
