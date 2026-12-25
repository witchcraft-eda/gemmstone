//! Hager–Higham `O(n²)` 1-norm reciprocal condition number (`rcond_1`) estimation.
//!
//! Implements Higham's real and complex 1-norm estimator (Algorithm 4.1, ACM TOMS 14(4),
//! 381–396) estimating `‖A⁻¹‖₁` in at most 5 `NoTrans`/`ConjTrans` solves
//! with **zero heap allocations** using `MemStack` and extended-range [`Scaled`] ratios.
#![forbid(unsafe_code)]

use crate::error::SolveError;
use crate::scaled::{Scaled, ScaledSum};
use crate::{
    Arithmetic, ConjTrans, Float, KernelReal, KernelScalar, LANE_ALIGN, Magnitude, MatrixView,
    MemStack, One, Side, StackReq, VectorViewMut, Zero,
};

const MAX_HIGHAM_ITERS: usize = 5;

/// Compute the induced matrix 1-norm `‖A‖₁ = max_j Σᵢ |A[i, j]|`.
///
/// # Errors
///
/// Returns [`SolveError::NonFinite`] if any entry of `mat` is non-finite, or
/// [`SolveError::OutOfRange`] if a column absolute sum overflows `T::Real`.
pub fn matrix_norm_1<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<T::Real, SolveError> {
    let (m, n) = mat.shape();
    if m == 0 || n == 0 {
        return Ok(T::Real::ZERO);
    }
    let mut max_col = T::Real::ZERO;
    for j in 0..n {
        let mut col_sum = T::Real::ZERO;
        for i in 0..m {
            let v = mat[(i, j)];
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
            col_sum += v.abs();
        }
        if !col_sum.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        if col_sum > max_col {
            max_col = col_sum;
        }
    }
    Ok(max_col)
}

/// Compute the induced 1-norm `‖A‖₁` of a symmetric or Hermitian matrix reading **only**
/// the specified triangle `side` (mirroring off-diagonal magnitudes `|A[i, j]|`).
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if any
/// accessed diagonal real part or off-diagonal entry is non-finite, or [`SolveError::OutOfRange`]
/// if a column absolute sum overflows `T::Real`.
pub fn matrix_hermitian_norm_1<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    side: Side,
) -> Result<T::Real, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }
    let n = mat.nrows();
    if n == 0 {
        return Ok(T::Real::ZERO);
    }
    let mut max_col = T::Real::ZERO;
    for j in 0..n {
        let mut col_sum = T::Real::ZERO;
        for i in 0..n {
            if i == j {
                let re = mat[(i, i)].real();
                if !re.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                col_sum += re.abs();
                continue;
            }
            let v = match side {
                Side::Lower => {
                    if i > j {
                        mat[(i, j)]
                    } else {
                        mat[(j, i)]
                    }
                }
                Side::Upper => {
                    if i < j {
                        mat[(i, j)]
                    } else {
                        mat[(j, i)]
                    }
                }
            };
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
            col_sum += v.abs();
        }
        if !col_sum.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        if col_sum > max_col {
            max_col = col_sum;
        }
    }
    Ok(max_col)
}

/// Scratch memory required by [`estimate_rcond_1_with`] for an `n × n` operator whose
/// single-vector solve requires `solve_vec_req`.
pub fn rcond_estimate_scratch_req<T: KernelScalar>(n: usize, solve_vec_req: StackReq) -> StackReq {
    if n == 0 {
        return StackReq::EMPTY;
    }
    let v_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
    let sign_req = StackReq::new::<i8>(n);
    let visited_req = StackReq::new::<u8>(n);
    v_req.and(sign_req).and(visited_req).and(solve_vec_req)
}

/// Estimate the 1-norm reciprocal condition number
/// `rcond₁(A) = 1 / (‖A‖₁ ‖A⁻¹‖₁)`
/// using Higham's Algorithm 4.1 (`<= 5` `NoTrans`/`ConjTrans` solves, **zero heap allocations**).
///
/// `solve_op(trans, v, stack)` must solve `A * x = v` (`ConjTrans::NoTrans`) or
/// `A^H * x = v` (`ConjTrans::ConjTrans`) in place inside `v`.
/// If `a_norm_1 == 0` or any linear solve overflows/encounters a singular pivot,
/// returns `Ok(0.0)` directly without failing.
///
/// # Errors
///
/// Returns [`SolveError::NonFinite`] if `a_norm_1` is non-finite, [`SolveError::InvalidOption`] if
/// `a_norm_1 < 0`, [`SolveError::InsufficientScratch`] if `stack` cannot satisfy
/// [`rcond_estimate_scratch_req`], [`SolveError::OutOfRange`] if `n` cannot be represented in
/// `T::Real`, or any non-singular, non-overflow [`SolveError`] (such as [`SolveError::Cancelled`])
/// returned by `solve_op`.
pub fn estimate_rcond_1_with<T, F>(
    n: usize,
    a_norm_1: T::Real,
    stack: &mut MemStack,
    mut solve_op: F,
) -> Result<T::Real, SolveError>
where
    T: KernelScalar,
    F: FnMut(ConjTrans, VectorViewMut<'_, T>, &mut MemStack) -> Result<(), SolveError>,
{
    if !a_norm_1.is_finite() {
        return Err(SolveError::NonFinite);
    }
    if a_norm_1 < T::Real::ZERO {
        return Err(SolveError::InvalidOption {
            name: "a_norm_1",
            requirement: "non-negative",
        });
    }
    if n == 0 {
        return Ok(T::Real::ONE);
    }
    if a_norm_1 == T::Real::ZERO {
        return Ok(T::Real::ZERO);
    }

    let mut scratch = crate::Scratch::Fixed(stack);
    let stack = scratch.try_as_stack(rcond_estimate_scratch_req::<T>(n, StackReq::EMPTY))?;
    let (mut v, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
    let (mut prev_signs, stack) = stack.make_with::<i8>(n, |_| 0);
    let (mut visited, stack) = stack.make_with::<u8>(n, |_| 0);

    let rhs_scale = pow2_sqrt_scale(a_norm_1);
    let rhs_scale_t = T::from_real(rhs_scale);

    // A singular or overflowing solve implies a zero reciprocal condition
    // estimate. Other failures, including cancellation, must reach the caller.
    let mut try_solve =
        |mode, values: &mut [T]| match solve_op(mode, VectorViewMut::from_slice(values), stack) {
            Ok(()) => Ok(true),
            Err(
                SolveError::Numeric(crate::NumericError::Singular { .. }) | SolveError::OutOfRange,
            ) => Ok(false),
            Err(error) => Err(error),
        };

    // Exact 1x1 case requires a single NoTrans solve.
    if n == 1 {
        v[0] = rhs_scale_t;
        if !try_solve(ConjTrans::NoTrans, &mut v)? {
            return Ok(T::Real::ZERO);
        }
        let inv_abs = v[0].abs();
        if !inv_abs.is_finite() {
            return Ok(T::Real::ZERO);
        }
        return Ok(compute_rcond_from_scaled(
            a_norm_1,
            Scaled::new(inv_abs),
            rhs_scale,
        ));
    }

    let is_real_field = T::IS_REAL;
    let n_real = T::Real::from_usize(n).ok_or(SolveError::OutOfRange)?;
    let inv_n_scaled = T::from_real(KernelScalar::div_fast(rhs_scale, n_real));

    // Iteration 1: x = (rhs_scale / n) * [1, ..., 1]^T
    v.fill(inv_n_scaled);
    if !try_solve(ConjTrans::NoTrans, &mut v)? {
        return Ok(T::Real::ZERO);
    }

    let mut best_est = vector_norm_1_scaled(&v);
    if !best_est.is_finite() {
        return Ok(T::Real::ZERO);
    }

    // Form scaled dual vector `xi = rhs_scale * phase(y)` in place inside `v` (`sign(0) = +1`).
    let _ = overwrite_with_dual_phase(&mut v, &mut prev_signs, is_real_field, false, rhs_scale);

    // ConjTrans solve #1: A^H * z = rhs_scale * xi
    if !try_solve(ConjTrans::ConjTrans, &mut v)? {
        return Ok(T::Real::ZERO);
    }

    let Some(mut j) = argmax_abs(&v) else {
        return Ok(T::Real::ZERO);
    };
    let mut no_trans_solves = 1usize;

    // Iterations 2..=MAX_HIGHAM_ITERS: unit-vector ascent on scaled vertices `rhs_scale * e_j`.
    for iter in 2..=MAX_HIGHAM_ITERS {
        visited[j] = 1;
        v.fill(T::ZERO);
        v[j] = rhs_scale_t;

        if !try_solve(ConjTrans::NoTrans, &mut v)? {
            return Ok(T::Real::ZERO);
        }
        no_trans_solves += 1;

        let col_est = vector_norm_1_scaled(&v);
        if !col_est.is_finite() {
            return Ok(T::Real::ZERO);
        }

        let prev_best = best_est;
        if scaled_gt(col_est, best_est) {
            best_est = col_est;
        }

        // Higham step-3 termination: after the first unit-vector probe (iter == 2),
        // stop if the new column did not strictly improve the 1-norm lower bound.
        if iter > 2 && !scaled_gt(col_est, prev_best) {
            break;
        }

        // Real sign-persistence test: if `sign(y)` equals the previous iteration's sign vector,
        // `A^T * xi` would yield the exact same `z`, so terminate without another ConjTrans solve.
        let signs_unchanged =
            overwrite_with_dual_phase(&mut v, &mut prev_signs, is_real_field, true, rhs_scale);
        if is_real_field && signs_unchanged {
            break;
        }

        // Reached the 5-solve budget; no further probe will be issued.
        if iter == MAX_HIGHAM_ITERS {
            break;
        }

        if !try_solve(ConjTrans::ConjTrans, &mut v)? {
            return Ok(T::Real::ZERO);
        }

        let Some(j_new) = argmax_abs(&v) else {
            return Ok(T::Real::ZERO);
        };
        let z_j_last = v[j].abs();
        let z_j_new = v[j_new].abs();

        // Higham convexity test: if ||z||_inf = |z[j_new]| <= |z^H e_j| = |z[j]|,
        // or `j_new` was already probed, `e_j` is a local maximum on the cross-polytope.
        if z_j_new <= z_j_last || visited[j_new] != 0 {
            break;
        }
        j = j_new;
    }

    // Higham alternating-sign safeguard probe whenever early termination left headroom
    // within the 5 NoTrans solve budget (defeats cancellation on pathological matrices).
    if no_trans_solves < MAX_HIGHAM_ITERS {
        let nm1 = T::Real::from_usize(n - 1).ok_or(SolveError::OutOfRange)?;
        let denom = T::Real::from_f64(1.5) * n_real; // sum_{i=0}^{n-1} (1 + i/(n-1)) = 3*n/2
        let mut alt_sign = T::Real::ONE;
        for (i, slot) in v.iter_mut().enumerate() {
            let idx_r = T::Real::from_usize(i).ok_or(SolveError::OutOfRange)?;
            let mag =
                KernelScalar::div_fast(T::Real::ONE + KernelScalar::div_fast(idx_r, nm1), denom);
            *slot = T::from_real((alt_sign * mag) * rhs_scale);
            alt_sign = -alt_sign;
        }
        if !try_solve(ConjTrans::NoTrans, &mut v)? {
            return Ok(T::Real::ZERO);
        }
        let alt_est = vector_norm_1_scaled(&v);
        if !alt_est.is_finite() {
            return Ok(T::Real::ZERO);
        }
        if scaled_gt(alt_est, best_est) {
            best_est = alt_est;
        }
    }

    Ok(compute_rcond_from_scaled(a_norm_1, best_est, rhs_scale))
}

#[inline]
fn vector_norm_1_scaled<T: KernelScalar>(v: &[T]) -> Scaled<T::Real> {
    let mut sum = ScaledSum::<T::Real>::new();
    for &x in v {
        sum.add(Scaled::new(x.abs()));
    }
    sum.total()
}

#[inline]
fn scaled_gt<R: KernelReal>(lhs: Scaled<R>, rhs: Scaled<R>) -> bool {
    if lhs.is_zero() {
        return false;
    }
    if rhs.is_zero() {
        return true;
    }
    lhs.ratio(rhs) > R::ONE
}

/// Exact power of two near `sqrt(a_norm_1)`, clamped to the safe normal exponent midpoint of `R`.
///
/// Scaling the condition-estimator probe RHS by `s ≈ sqrt(‖A‖₁)` keeps the RHS, intermediate
/// triangular solves (`L⁻¹ v`, `U⁻¹ w`, `L⁻ᴴ w`), and solution `y = s A⁻¹ x` centered well
/// inside normal IEEE-754 range even when `‖A‖₁` approaches `MAX` or `MIN_POSITIVE`, with zero
/// mantissa rounding error.
#[inline]
fn pow2_sqrt_scale<R: KernelReal>(a_norm_1: R) -> R {
    let x = a_norm_1.to_f64();
    if !x.is_finite() || x <= 0.0 {
        return R::ONE;
    }
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let exp = if biased == 0 {
        let norm_bits = (x * ((1u64 << 52) as f64)).to_bits();
        (((norm_bits >> 52) & 0x7ff) as i32) - 1023 - 52
    } else {
        biased - 1023
    };
    let half_exp = exp >> 1;
    let max_half_exp = if R::IS_F32 { 60 } else { 500 };
    let clamped = half_exp.clamp(-max_half_exp, max_half_exp);
    R::from_f64(f64::from_bits(((clamped + 1023) as u64) << 52))
}

#[inline]
fn compute_rcond_from_scaled<R: KernelReal>(
    a_norm_1: R,
    scaled_y_norm_1: Scaled<R>,
    rhs_scale: R,
) -> R {
    if scaled_y_norm_1.is_zero() || !scaled_y_norm_1.is_finite() {
        return R::ZERO;
    }
    let ainv_norm_1 = scaled_y_norm_1.quotient(Scaled::new(rhs_scale));
    let kappa = Scaled::new(a_norm_1).product(ainv_norm_1);
    if kappa.is_zero() || !kappa.is_finite() {
        return R::ZERO;
    }
    let rcond = Scaled::new(R::ONE).ratio(kappa);
    if !rcond.is_finite() {
        R::ZERO
    } else {
        rcond.max(R::ZERO).min(R::ONE)
    }
}

/// Overwrite `v[i]` with scaled dual phase `rhs_scale * (y_i / |y_i|)` (`+rhs_scale` when `y_i == 0`),
/// updating `prev_signs` and returning whether all real signs matched `prev_signs`.
#[inline]
fn overwrite_with_dual_phase<T: KernelScalar>(
    v: &mut [T],
    prev_signs: &mut [i8],
    is_real_field: bool,
    compare_prev: bool,
    rhs_scale: T::Real,
) -> bool {
    let pos_scale = T::from_real(rhs_scale);
    let neg_scale = -pos_scale;
    let mut all_same = compare_prev;
    for (slot, prev) in v.iter_mut().zip(prev_signs.iter_mut()) {
        let y = *slot;
        if is_real_field || y.imag() == T::Real::ZERO {
            let (s_val, s_code) = if y.real() >= T::Real::ZERO {
                (pos_scale, 1i8)
            } else {
                (neg_scale, -1i8)
            };
            if compare_prev && *prev != s_code {
                all_same = false;
            }
            *prev = s_code;
            *slot = s_val;
        } else {
            all_same = false;
            let a = y.abs();
            let unit = if a > T::Real::ZERO {
                let q = KernelScalar::div_fast(y, T::from_real(a));
                if q.is_finite() { q } else { T::ONE }
            } else {
                T::ONE
            };
            *slot = unit.scale(rhs_scale);
        }
    }
    all_same
}

#[inline]
fn argmax_abs<T: KernelScalar>(v: &[T]) -> Option<usize> {
    let mut best_idx = 0usize;
    let mut best_abs = T::Real::ZERO;
    for (i, &x) in v.iter().enumerate() {
        if !x.is_finite() {
            return None;
        }
        let a = x.abs();
        if a > best_abs {
            best_abs = a;
            best_idx = i;
        }
    }
    Some(best_idx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Complex;

    #[test]
    fn short_stack_is_rejected_before_invoking_solve() {
        let mut buffer = crate::MemBuffer::new(StackReq::EMPTY);
        let result = estimate_rcond_1_with::<f64, _>(
            2,
            1.0,
            MemStack::new(&mut buffer),
            |_, _, _| unreachable!(),
        );
        assert!(matches!(
            result,
            Err(SolveError::InsufficientScratch { .. })
        ));
    }

    #[test]
    fn negative_norm_returns_invalid_option_and_conj_trans_overflow_returns_zero() {
        let mut buffer =
            crate::MemBuffer::new(rcond_estimate_scratch_req::<f64>(2, StackReq::EMPTY));
        assert!(matches!(
            estimate_rcond_1_with::<f64, _>(2, -1.0, MemStack::new(&mut buffer), |_, _, _| Ok(())),
            Err(SolveError::InvalidOption {
                name: "a_norm_1",
                ..
            })
        ));
        assert_eq!(
            estimate_rcond_1_with::<f64, _>(2, f64::NAN, MemStack::new(&mut buffer), |_, _, _| Ok(
                ()
            )),
            Err(SolveError::NonFinite)
        );

        // Overflow on ConjTrans solve must return Ok(0.0), matching NoTrans overflow behavior.
        let rc = estimate_rcond_1_with::<f64, _>(
            2,
            1.0,
            MemStack::new(&mut buffer),
            |trans, mut v, _| {
                if trans == ConjTrans::ConjTrans {
                    v[0] = f64::INFINITY;
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(rc, 0.0);
    }

    #[test]
    fn matrix_hermitian_norm_1_ignores_diagonal_imaginary_part() {
        let data = [
            Complex::new(3.0_f64, 100.0),
            Complex::new(999.0, 999.0),
            Complex::new(0.0, 4.0),
            Complex::new(-2.0, -50.0),
        ];
        let mat = MatrixView::from_row_major(&data, 2, 2).unwrap();
        // Lower triangle: diag = [3, -2], (1,0) = 4i -> col 0 sum = |3| + |4i| = 7, col 1 sum = |4i| + |-2| = 6.
        let norm = matrix_hermitian_norm_1(mat, Side::Lower).unwrap();
        assert!(
            (norm - 7.0).abs() <= 1e-13,
            "expected Hermitian 1-norm ~7.0 ignoring diagonal imag, got {norm}"
        );
    }
}
