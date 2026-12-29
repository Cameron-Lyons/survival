use ndarray::Array2;

use crate::error::{SurvivalError, SurvivalResult};

const STACK_DIM: usize = 8;

/// Accurate (< 1 ULP) branchless Estrin Taylor polynomial for `exp(x) - 1` on `|x| <= 0.5`.
/// Preserves tiny arguments down to `f64::MIN_POSITIVE` without cancellation.
#[inline(always)]
fn expm1_small(x: f64) -> f64 {
    let (x2, x4) = (x * x, (x * x) * (x * x));
    let x8 = x4 * x4;
    let q2 = x.mul_add(1.0 / 6.0, 1.0 / 2.0);
    let q4 = x.mul_add(1.0 / 120.0, 1.0 / 24.0);
    let q6 = x.mul_add(1.0 / 5_040.0, 1.0 / 720.0);
    let q8 = x.mul_add(1.0 / 362_880.0, 1.0 / 40_320.0);
    let q10 = x.mul_add(1.0 / 39_916_800.0, 1.0 / 3_628_800.0);
    let q12 = x.mul_add(1.0 / 6_227_020_800.0, 1.0 / 479_001_600.0);
    let q14 = x.mul_add(1.0 / 1_307_674_368_000.0, 1.0 / 87_178_291_200.0);
    let lo = x4.mul_add(x2.mul_add(q8, q6), x2.mul_add(q4, q2));
    let hi = x4.mul_add(q14, x2.mul_add(q12, q10));
    x2.mul_add(x8.mul_add(hi, lo), x)
}

/// For `x <= 0.0`, computes `(exp(x), -expm1(x))` with a single transcendental
/// evaluation and full precision across both tiny (`-1e-300`) and large (`-700`) rates.
#[inline(always)]
pub(crate) fn exp_and_neg_expm1(x: f64) -> (f64, f64) {
    if x == 0.0 {
        (1.0, 0.0)
    } else if x > -0.5 {
        let em1 = expm1_small(x);
        (1.0 + em1, -em1)
    } else {
        let e = x.exp();
        (e, 1.0 - e)
    }
}

/// First divided difference of `exp`: `(exp(x) - exp(y)) / (x - y)`.
#[inline]
fn exp_phi1(x: f64, y: f64, ex: f64, ey: f64) -> f64 {
    let (a, b, ea, eb) = if x <= y {
        (x, y, ex, ey)
    } else {
        (y, x, ey, ex)
    };
    let delta = b - a;
    if delta == 0.0 {
        ea
    } else if delta < 0.5 {
        ea * (expm1_small(delta) / delta)
    } else {
        (eb - ea) / delta
    }
}

/// Second divided difference of `exp` at `(x, y, z)`, symmetric and cancellation-free.
#[inline]
fn exp_phi2(x: f64, y: f64, z: f64, ex: f64, ey: f64, ez: f64) -> f64 {
    let mut vals = [(x, ex), (y, ey), (z, ez)];
    if vals[0].0 > vals[1].0 {
        vals.swap(0, 1);
    }
    if vals[1].0 > vals[2].0 {
        vals.swap(1, 2);
    }
    if vals[0].0 > vals[1].0 {
        vals.swap(0, 1);
    }
    let ((a, ea), (b, eb), (c, ec)) = (vals[0], vals[1], vals[2]);
    let span = c - a;
    if span < 0.5 {
        let (u, v) = (b - a, span);
        let (mut h, mut u_pow, mut fact, mut sum) = (1.0, 1.0, 2.0, 0.5);
        for k in 3..=18 {
            u_pow *= u;
            h = h * v + u_pow;
            fact *= k as f64;
            let term = h / fact;
            sum += term;
            if term <= sum * 1e-17 {
                break;
            }
        }
        ea * sum
    } else {
        (exp_phi1(b, c, eb, ec) - exp_phi1(a, b, ea, eb)) / span
    }
}

#[inline]
fn exp_diag(d: f64) -> f64 {
    if d == 0.0 { 1.0 } else { d.exp() }
}

#[inline]
fn expm_2x2_upper(a: &[f64], out: &mut [f64]) {
    let (d0, t01, d1) = (a[0], a[1], a[3]);
    let (e0, e1) = (exp_diag(d0), exp_diag(d1));
    out[0] = e0;
    out[1] = if t01 == 0.0 {
        0.0
    } else {
        t01 * exp_phi1(d0, d1, e0, e1)
    };
    out[2] = 0.0;
    out[3] = e1;
}

#[inline]
fn expm_3x3_upper(a: &[f64], out: &mut [f64]) {
    let (d0, t01, t02, d1, t12, d2) = (a[0], a[1], a[2], a[4], a[5], a[8]);
    let (e0, e1, e2) = (exp_diag(d0), exp_diag(d1), exp_diag(d2));
    let e01 = if t01 == 0.0 {
        0.0
    } else {
        t01 * exp_phi1(d0, d1, e0, e1)
    };
    let e12 = if t12 == 0.0 {
        0.0
    } else {
        t12 * exp_phi1(d1, d2, e1, e2)
    };
    let direct = if t02 == 0.0 {
        0.0
    } else {
        t02 * exp_phi1(d0, d2, e0, e2)
    };
    let indirect = if t01 == 0.0 || t12 == 0.0 {
        0.0
    } else {
        t01 * t12 * exp_phi2(d0, d1, d2, e0, e1, e2)
    };
    out.copy_from_slice(&[e0, e01, direct + indirect, 0.0, e1, e12, 0.0, 0.0, e2]);
}

#[inline]
fn try_acyclic_3x3(a: &[f64], out: &mut [f64]) -> bool {
    if a[3] == 0.0 && a[6] == 0.0 && a[7] == 0.0 {
        expm_3x3_upper(a, out);
        return true;
    }
    const PERMS: [[usize; 3]; 5] = [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    for p in PERMS {
        if a[p[1] * 3 + p[0]] == 0.0 && a[p[2] * 3 + p[0]] == 0.0 && a[p[2] * 3 + p[1]] == 0.0 {
            let mut permuted = [0.0; 9];
            for i in 0..3 {
                for j in i..3 {
                    permuted[i * 3 + j] = a[p[i] * 3 + p[j]];
                }
            }
            let mut exp_p = [0.0; 9];
            expm_3x3_upper(&permuted, &mut exp_p);
            out.fill(0.0);
            for i in 0..3 {
                for j in i..3 {
                    out[p[i] * 3 + p[j]] = exp_p[i * 3 + j];
                }
            }
            return true;
        }
    }
    false
}

#[inline]
fn exp_and_departed(rate: f64) -> (f64, f64) {
    if rate <= 0.0 {
        exp_and_neg_expm1(rate)
    } else {
        (rate.exp(), -rate.exp_m1())
    }
}

/// Zero-allocation (for `n <= 8`) flat row-major matrix exponential for CTMC rate matrices.
pub(crate) fn survexpm_flat(n: usize, a: &[f64], out: &mut [f64]) -> SurvivalResult<()> {
    debug_assert_eq!(a.len(), n * n);
    debug_assert_eq!(out.len(), n * n);
    if n == 0 {
        return Ok(());
    }

    let (mut dep_count, mut dep_row) = (0usize, 0usize);
    for j in 0..n {
        if a[j * n + j] != 0.0 {
            dep_row = j;
            dep_count += 1;
            if dep_count > 1 {
                break;
            }
        }
    }
    if dep_count <= 1 {
        out.fill(0.0);
        for i in 0..n {
            out[i * n + i] = 1.0;
        }
        if dep_count == 1 {
            let j = dep_row;
            let (e, departed) = exp_and_departed(a[j * n + j]);
            out[j * n + j] = e;
            let row = &a[j * n..(j + 1) * n];
            let total: f64 = row
                .iter()
                .enumerate()
                .filter_map(|(k, &v)| (k != j).then_some(v))
                .sum();
            let scale = departed / total;
            for (k, (&val, dst)) in row.iter().zip(&mut out[j * n..(j + 1) * n]).enumerate() {
                if k != j {
                    *dst = val * scale;
                }
            }
        }
        return Ok(());
    }

    let (mut recv_count, mut recv_col) = (0usize, 0usize);
    for k in 0..n {
        if (0..n).any(|i| a[i * n + k] > 0.0) {
            recv_col = k;
            recv_count += 1;
            if recv_count > 1 {
                break;
            }
        }
    }
    if recv_count == 1 {
        let k = recv_col;
        out.fill(0.0);
        for i in 0..n {
            let (e, dep) = exp_and_departed(-a[i * n + k]);
            out[i * n + i] = e;
            if i != k {
                out[i * n + k] = dep;
            }
        }
        return Ok(());
    }

    if n == 2 {
        if a[2] == 0.0 {
            expm_2x2_upper(a, out);
            return Ok(());
        } else if a[1] == 0.0 {
            let mut ep = [0.0; 4];
            expm_2x2_upper(&[a[3], a[2], 0.0, a[0]], &mut ep);
            out.copy_from_slice(&[ep[3], 0.0, ep[1], ep[0]]);
            return Ok(());
        }
    } else if n == 3 && try_acyclic_3x3(a, out) {
        return Ok(());
    }

    pade_flat(n, a, out)
}

fn apply_flat(
    a: &Array2<f64>,
    f: impl FnOnce(usize, &[f64], &mut [f64]) -> SurvivalResult<()>,
) -> SurvivalResult<Array2<f64>> {
    let n = a.nrows();
    if n == 0 {
        return Ok(Array2::zeros((0, 0)));
    }
    let mut out = vec![0.0; n * n];
    if let Some(slice) = a.as_slice() {
        f(n, slice, &mut out)?;
    } else {
        let flat: Vec<f64> = a.iter().copied().collect();
        f(n, &flat, &mut out)?;
    }
    Ok(Array2::from_shape_vec((n, n), out).expect("square n x n shape"))
}

pub(crate) fn survexpm(a: &Array2<f64>) -> SurvivalResult<Array2<f64>> {
    apply_flat(a, survexpm_flat)
}

const PADE_LOW: [&[f64]; 4] = [
    &[120.0, 60.0, 12.0, 1.0],
    &[30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0],
    &[
        17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0,
    ],
    &[
        17643225600.0,
        8821612800.0,
        2075673600.0,
        302702400.0,
        30270240.0,
        2162160.0,
        110880.0,
        3960.0,
        90.0,
        1.0,
    ],
];

const PADE_LOW_NORM: [f64; 4] = [0.015, 0.25, 0.95, 2.1];

const PADE_13: [f64; 14] = [
    64764752532480000.0,
    32382376266240000.0,
    7771770303897600.0,
    1187353796428800.0,
    129060195264000.0,
    10559470521600.0,
    670442572800.0,
    33522128640.0,
    1323241920.0,
    40840800.0,
    960960.0,
    16380.0,
    182.0,
    1.0,
];

#[inline]
fn matmul_flat(n: usize, a: &[f64], b: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for i in 0..n {
        let a_row = &a[i * n..(i + 1) * n];
        let o_row = &mut out[i * n..(i + 1) * n];
        for (k, &aik) in a_row.iter().enumerate() {
            if aik != 0.0 {
                let b_row = &b[k * n..(k + 1) * n];
                for (dst, &bkj) in o_row.iter_mut().zip(b_row) {
                    *dst += aik * bkj;
                }
            }
        }
    }
}

/// Direct partial-pivoting Gaussian elimination solving `lhs * X = rhs` in place (`rhs` becomes `X`).
fn solve_in_place(n: usize, lhs: &mut [f64], rhs: &mut [f64]) -> SurvivalResult<()> {
    for col in 0..n {
        let (mut pivot_row, mut pivot_abs) = (col, lhs[col * n + col].abs());
        for row in (col + 1)..n {
            let cand = lhs[row * n + col].abs();
            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = row;
            }
        }
        if pivot_abs == 0.0 || !pivot_abs.is_finite() {
            return Err(SurvivalError::singular_columns(
                "matrix exponential Padé solve",
                vec![col],
            ));
        }
        if pivot_row != col {
            for j in col..n {
                lhs.swap(col * n + j, pivot_row * n + j);
            }
            for j in 0..n {
                rhs.swap(col * n + j, pivot_row * n + j);
            }
        }
        let inv_pivot = 1.0 / lhs[col * n + col];
        let (lhs_head, lhs_tail) = lhs.split_at_mut((col + 1) * n);
        let lhs_piv = &lhs_head[col * n + col + 1..(col + 1) * n];
        let (rhs_head, rhs_tail) = rhs.split_at_mut((col + 1) * n);
        let rhs_piv = &rhs_head[col * n..(col + 1) * n];
        for (l_row, r_row) in lhs_tail
            .chunks_exact_mut(n)
            .zip(rhs_tail.chunks_exact_mut(n))
        {
            let factor = l_row[col] * inv_pivot;
            if factor != 0.0 {
                for (dst, &piv) in l_row[col + 1..].iter_mut().zip(lhs_piv) {
                    *dst -= factor * piv;
                }
                for (dst, &piv) in r_row.iter_mut().zip(rhs_piv) {
                    *dst -= factor * piv;
                }
            }
        }
    }
    for row in (0..n).rev() {
        let inv_diag = 1.0 / lhs[row * n + row];
        let l_row = &lhs[row * n..(row + 1) * n];
        let (rhs_head, rhs_tail) = rhs.split_at_mut((row + 1) * n);
        let r_row = &mut rhs_head[row * n..(row + 1) * n];
        for (offset, lower_rhs) in rhs_tail.chunks_exact(n).enumerate() {
            let factor = l_row[row + 1 + offset];
            if factor != 0.0 {
                for (dst, &val) in r_row.iter_mut().zip(lower_rhs) {
                    *dst -= factor * val;
                }
            }
        }
        for dst in r_row.iter_mut() {
            *dst *= inv_diag;
            if !dst.is_finite() {
                return Err(SurvivalError::computation(
                    "matrix exponential Padé solve overflowed to a non-finite value",
                ));
            }
        }
    }
    Ok(())
}

fn pade_flat_with_scratch(
    n: usize,
    a: &[f64],
    out: &mut [f64],
    scratch: &mut [f64],
) -> SurvivalResult<()> {
    let nn = n * n;
    if a.iter().any(|v| !v.is_finite()) {
        return Err(SurvivalError::invalid_input(
            "matrix exponential: matrix contains non-finite value",
        ));
    }

    let norm = (0..n)
        .map(|col| (0..n).map(|row| a[row * n + col].abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    if !norm.is_finite() {
        return Err(SurvivalError::invalid_input(
            "matrix exponential: matrix 1-norm overflows f64",
        ));
    }

    let (s0, rest) = scratch.split_at_mut(nn);
    let (s1, rest) = rest.split_at_mut(nn);
    let (s2, rest) = rest.split_at_mut(nn);
    let (s3, rest) = rest.split_at_mut(nn);
    let (s4, s5) = rest.split_at_mut(nn);

    if norm <= PADE_LOW_NORM[3] {
        let l = PADE_LOW_NORM
            .iter()
            .position(|&limit| norm <= limit)
            .expect("the norm is at most the last limit");
        let c = PADE_LOW[l];
        let (a2, power, next_power, u_acc, u, v) = (s0, s1, s2, s3, s4, s5);
        matmul_flat(n, a, a, a2);
        power.fill(0.0);
        u_acc.fill(0.0);
        v.fill(0.0);
        for i in 0..n {
            power[i * n + i] = 1.0;
            u_acc[i * n + i] = c[1];
            v[i * n + i] = c[0];
        }
        for k in 1..=l + 1 {
            matmul_flat(n, power, a2, next_power);
            power.copy_from_slice(next_power);
            for idx in 0..nn {
                u_acc[idx] += power[idx] * c[2 * k + 1];
                v[idx] += power[idx] * c[2 * k];
            }
        }
        matmul_flat(n, a, u_acc, u);
        for idx in 0..nn {
            a2[idx] = v[idx] - u[idx];
            out[idx] = v[idx] + u[idx];
        }
        return solve_in_place(n, a2, out);
    }

    let s = (norm / 5.4).log2();
    let squarings = if s > 0.0 { s.ceil() as i32 } else { 0 };
    let inv_scale = 2f64.powi(-squarings);
    let (b, b2, b4, b6, u, v) = (s0, s1, s2, s3, s4, s5);
    for idx in 0..nn {
        b[idx] = a[idx] * inv_scale;
    }
    let c = &PADE_13;
    matmul_flat(n, b, b, b2);
    matmul_flat(n, b2, b2, b4);
    matmul_flat(n, b2, b4, b6);

    for idx in 0..nn {
        out[idx] = b6[idx] * c[13] + b4[idx] * c[11] + b2[idx] * c[9];
    }
    matmul_flat(n, b6, out, u);
    for idx in 0..nn {
        u[idx] += b6[idx] * c[7] + b4[idx] * c[5] + b2[idx] * c[3];
    }
    for i in 0..n {
        u[i * n + i] += c[1];
    }
    matmul_flat(n, b, u, out);
    u.copy_from_slice(out);

    for idx in 0..nn {
        out[idx] = b6[idx] * c[12] + b4[idx] * c[10] + b2[idx] * c[8];
    }
    matmul_flat(n, b6, out, v);
    for idx in 0..nn {
        v[idx] += b6[idx] * c[6] + b4[idx] * c[4] + b2[idx] * c[2];
    }
    for i in 0..n {
        v[i * n + i] += c[0];
    }

    for idx in 0..nn {
        b[idx] = v[idx] - u[idx];
        out[idx] = v[idx] + u[idx];
    }
    solve_in_place(n, b, out)?;

    for _ in 0..squarings {
        matmul_flat(n, out, out, b2);
        out.copy_from_slice(b2);
    }
    Ok(())
}

pub(crate) fn pade_flat(n: usize, a: &[f64], out: &mut [f64]) -> SurvivalResult<()> {
    let nn = n * n;
    if n == 0 {
        return Ok(());
    }
    if n <= STACK_DIM {
        let mut stack = [0.0; 6 * STACK_DIM * STACK_DIM];
        pade_flat_with_scratch(n, a, out, &mut stack[..6 * nn])
    } else {
        let mut buf = vec![0.0; 6 * nn];
        pade_flat_with_scratch(n, a, out, &mut buf)
    }
}

#[cfg(test)]
fn pade(a: &Array2<f64>) -> SurvivalResult<Array2<f64>> {
    apply_flat(a, pade_flat)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn assert_close(actual: &Array2<f64>, expected: &Array2<f64>, tol: f64) {
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a - e).abs() <= tol * e.abs().max(1e-300) || (a - e).abs() < 1e-15,
                "{actual} != {expected}"
            );
        }
    }

    fn scaled(target: f64) -> Array2<f64> {
        let a0 = array![[-1.0, 0.6, 0.4], [0.5, -1.0, 0.5], [0.0, 0.0, 0.0]];
        a0 * (target / 1.6)
    }

    #[test]
    fn pade_matches_r_on_every_branch() {
        let cases: [(f64, [[f64; 3]; 2]); 8] = [
            (
                0.01,
                [
                    [0.99377531349719, 0.00372664286842713, 0.00249804363438262],
                    [0.00310553572368928, 0.993775313497191, 0.00311915077912047],
                ],
            ),
            (
                0.2,
                [
                    [0.884566062776326, 0.0662389886173338, 0.0491949486063403],
                    [0.0551991571811115, 0.884566062776326, 0.0602347800425626],
                ],
            ),
            (
                0.9,
                [
                    [0.597039839559762, 0.195358447976627, 0.207601712463611],
                    [0.162798706647189, 0.597039839559762, 0.240161453793049],
                ],
            ),
            (
                2.0,
                [
                    [0.356318718078877, 0.232063862493432, 0.411617419427692],
                    [0.19338655207786, 0.356318718078877, 0.450294729843264],
                ],
            ),
            (
                2.5,
                [
                    [0.291174441890035, 0.221392742392065, 0.487432815717899],
                    [0.184493951993388, 0.291174441890035, 0.524331606116577],
                ],
            ),
            (
                4.0,
                [
                    [0.171841059082849, 0.165377395992185, 0.662781544924966],
                    [0.137814496660154, 0.171841059082849, 0.690344444256997],
                ],
            ),
            (
                8.0,
                [
                    [0.0523207521743452, 0.0568372537513215, 0.890841994074333],
                    [0.0473643781261013, 0.0523207521743452, 0.900314869699553],
                ],
            ),
            (
                40.0,
                [
                    [
                        6.14370091237957e-06,
                        6.73008715253353e-06,
                        0.999987126211934,
                    ],
                    [
                        5.60840596044461e-06,
                        6.14370091237957e-06,
                        0.999988247893126,
                    ],
                ],
            ),
        ];
        for (target, rows) in cases {
            let expected = array![
                [rows[0][0], rows[0][1], rows[0][2]],
                [rows[1][0], rows[1][1], rows[1][2]],
                [0.0, 0.0, 1.0]
            ];
            assert_close(&pade(&scaled(target)).unwrap(), &expected, 1e-12);
        }
    }

    #[test]
    fn survexpm_closed_forms() {
        let a = array![[-0.3, 0.1, 0.2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let e = (-0.3f64).exp();
        let expected = array![
            [e, (1.0 - e) / 3.0, 2.0 * (1.0 - e) / 3.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ];
        assert_close(&survexpm(&a).unwrap(), &expected, 1e-15);
        let a = array![[-0.3, 0.0, 0.3], [0.0, -0.5, 0.5], [0.0, 0.0, 0.0]];
        let (e1, e2) = ((-0.3f64).exp(), (-0.5f64).exp());
        let expected = array![[e1, 0.0, 1.0 - e1], [0.0, e2, 1.0 - e2], [0.0, 0.0, 1.0]];
        assert_close(&survexpm(&a).unwrap(), &expected, 1e-15);
        assert_close(&survexpm(&a).unwrap(), &pade(&a).unwrap(), 1e-13);
        assert_eq!(
            survexpm(&Array2::zeros((3, 3))).unwrap(),
            Array2::<f64>::eye(3)
        );
    }

    #[test]
    fn closed_forms_keep_tiny_transition_probabilities() {
        for rate in [1e-20, 1e-100, 1e-300] {
            let departing = array![
                [-3.0 * rate, rate, 2.0 * rate],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0]
            ];
            let p = survexpm(&departing).unwrap();
            assert!((p[(0, 1)] / rate - 1.0).abs() < 1e-14);
            assert!((p[(0, 2)] / rate - 2.0).abs() < 1e-14);
            let receiving = array![
                [-rate, 0.0, rate],
                [0.0, -2.0 * rate, 2.0 * rate],
                [0.0, 0.0, 0.0]
            ];
            let p = survexpm(&receiving).unwrap();
            assert!((p[(0, 2)] / rate - 1.0).abs() < 1e-14);
            assert!((p[(1, 2)] / rate - 2.0).abs() < 1e-14);
        }
    }

    #[test]
    fn acyclic_3x3_closed_form_matches_pade_across_regimes() {
        for (q01, q02, q12) in [
            (0.2, 0.3, 0.8),
            (0.2, 0.3, 0.5),
            (0.2, 0.3, 0.5 + 1e-9),
            (0.2, 0.3, 0.5 - 1e-13),
            (1e-12, 2e-12, 1e-12),
            (30.0, 30.0, 60.0),
            (1e-4, 0.0, 25.0),
        ] {
            let a = array![[-(q01 + q02), q01, q02], [0.0, -q12, q12], [0.0, 0.0, 0.0]];
            assert_close(&survexpm(&a).unwrap(), &pade(&a).unwrap(), 1e-12);
            let perm = array![[-q12, q12, 0.0], [0.0, 0.0, 0.0], [q01, q02, -(q01 + q02)]];
            assert_close(&survexpm(&perm).unwrap(), &pade(&perm).unwrap(), 1e-12);
        }
        let r = 1e-100;
        let p = survexpm(&array![
            [-3.0 * r, r, 2.0 * r],
            [0.0, -4.0 * r, 4.0 * r],
            [0.0, 0.0, 0.0]
        ])
        .unwrap();
        assert!((p[(0, 1)] / r - 1.0).abs() < 1e-14);
        assert!((p[(1, 2)] / (4.0 * r) - 1.0).abs() < 1e-14);
        assert!((p[(0, 2)] / (2.0 * r) - 1.0).abs() < 1e-14);
    }

    #[test]
    fn pade_rejects_overflowing_norm() {
        let huge = array![[1e308, 1e308], [1e308, 1e308]];
        assert!(pade(&huge).is_err());
        assert!(survexpm(&huge).is_err());
    }

    #[test]
    fn exp_and_neg_expm1_and_phi1_match_libm() {
        for x in [
            0.0, -0.0, -1e-300, -1e-16, -1e-4, -0.499_999, -0.5, -2.0, -50.0,
        ] {
            let (e, neg_em1) = exp_and_neg_expm1(x);
            let (ref_e, ref_neg_em1) = (x.exp(), -x.exp_m1());
            assert!((e - ref_e).abs() <= 1e-15 * ref_e.abs().max(1e-300));
            assert!((neg_em1 - ref_neg_em1).abs() <= 1e-15 * ref_neg_em1.abs().max(1e-300));
        }
        for (x, y) in [
            (-1.0, -1.0),
            (-1.0, -1.0 + 1e-12),
            (0.0, 0.499),
            (0.0, 0.501),
        ] {
            let p1 = exp_phi1(x, y, x.exp(), y.exp());
            let ref_p1 = if x == y {
                x.exp()
            } else {
                x.exp() * ((y - x).exp_m1() / (y - x))
            };
            assert!((p1 - ref_p1).abs() <= 2e-15 * ref_p1.abs().max(1.0));
        }
    }
}
