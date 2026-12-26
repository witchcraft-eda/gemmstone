//! Exact power-of-two two-sided pencil equilibration (`balance_pencil`).

use alloc::{vec, vec::Vec};
use gemmstone_core::{Float, KernelReal, KernelScalar, MatrixViewMut};

use crate::error::SolveError;

use super::GeneralizedSchur;

/// Exact power-of-two two-sided equilibration factors `(D_r, D_c)` computed by [`balance_pencil`],
/// where `D_r[i] = 2^{row_scale_exp[i]}` and `D_c[j] = 2^{col_scale_exp[j]}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PencilBalance<R: KernelReal> {
    /// Exact base-2 exponent applied to each row `i` of both `A` and `B`.
    pub row_scale_exp: Vec<i32>,
    /// Exact base-2 exponent applied to each column `j` of both `A` and `B`.
    pub col_scale_exp: Vec<i32>,
    /// Number of alternating row/column balancing sweeps executed.
    pub sweeps: usize,
    _marker: core::marker::PhantomData<R>,
}

impl<R: KernelReal> PencilBalance<R> {
    /// Exact power-of-two multiplier `2^{row_scale_exp[i]}` applied to row `i`.
    #[inline]
    pub fn row_scale(&self, i: usize) -> R {
        pow2_exact_real(self.row_scale_exp[i])
    }

    /// Exact power-of-two multiplier `2^{col_scale_exp[j]}` applied to column `j`.
    #[inline]
    pub fn col_scale(&self, j: usize) -> R {
        pow2_exact_real(self.col_scale_exp[j])
    }

    /// Returns `true` if every row and column scaling exponent is zero.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.row_scale_exp.iter().all(|&e| e == 0) && self.col_scale_exp.iter().all(|&e| e == 0)
    }
}

#[inline]
fn unbiased_exp2_f64(v: f64) -> i32 {
    debug_assert!(v > 0.0 && v.is_finite());

    let bits = v.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        let mant = bits & ((1u64 << 52) - 1);
        -1022 - (mant.leading_zeros() as i32 - 12)
    } else {
        biased - 1023
    }
}

#[inline]
fn pow2_exact_real<R: KernelReal>(exp: i32) -> R {
    let clamped = if R::IS_F32 {
        exp.clamp(-126, 127)
    } else {
        exp.clamp(-1022, 1023)
    };

    R::from_f64(f64::from_bits(((clamped + 1023) as u64) << 52))
}

/// Apply Ward-style exact power-of-two row and column geometric-mean equilibration in place:
/// `(A, B) <- (D_r A D_c, D_r B D_c)`.
///
/// Multiplies strictly by exact powers of two (`0` ULP mantissa rounding error), keeping every
/// generalized eigenvalue `λ = α / β` of `A x = λ B x` mathematically invariant while compressing
/// extreme multi-decade scaling spreads across rows and columns.
///
/// # Errors
/// Returns [`SolveError::NonSquare`] if `a` or `b` is not square,
/// [`SolveError::DimensionMismatch`] if `a` and `b` have different sizes, or
/// [`SolveError::NonFinite`] if either matrix contains a non-finite entry.
pub fn balance_pencil<T: KernelScalar>(
    mut a: MatrixViewMut<'_, T>,
    mut b: MatrixViewMut<'_, T>,
) -> Result<PencilBalance<T::Real>, SolveError> {
    GeneralizedSchur::<T>::check_pencil(a.as_view(), b.as_view())?;

    let n = a.nrows();
    for i in 0..n {
        for j in 0..n {
            if !a[(i, j)].is_finite() || !b[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    let mut row_scale_exp = vec![0i32; n];
    let mut col_scale_exp = vec![0i32; n];

    if n <= 1 {
        return Ok(PencilBalance {
            row_scale_exp,
            col_scale_exp,
            sweeps: 0,
            _marker: core::marker::PhantomData,
        });
    }

    let (safe_lim, step_lim) = if T::Real::IS_F32 {
        (100_i32, 60_i32)
    } else {
        (950_i32, 500_i32)
    };
    let mut sweeps = 0usize;

    for _ in 0..6 {
        let mut changed = false;
        sweeps += 1;

        // Row equilibration pass.
        for (i, row_exp) in row_scale_exp.iter_mut().enumerate() {
            let mut sum_exp: i64 = 0;
            let mut cnt: i64 = 0;
            let mut min_e = i32::MAX;
            let mut max_e = i32::MIN;

            for j in 0..n {
                let aa = a[(i, j)].abs().to_f64();
                if aa > 0.0 && aa.is_finite() {
                    let e = unbiased_exp2_f64(aa);
                    sum_exp += i64::from(e);
                    cnt += 1;
                    min_e = min_e.min(e);
                    max_e = max_e.max(e);
                }

                let ab = b[(i, j)].abs().to_f64();
                if ab > 0.0 && ab.is_finite() {
                    let e = unbiased_exp2_f64(ab);
                    sum_exp += i64::from(e);
                    cnt += 1;
                    min_e = min_e.min(e);
                    max_e = max_e.max(e);
                }
            }

            if cnt == 0 {
                continue;
            }

            let mean_e = ((sum_exp as f64) / (cnt as f64)).round() as i32;
            let lo = (-safe_lim - min_e).max(-step_lim);
            let hi = (safe_lim - max_e).min(step_lim);
            if lo > hi {
                continue;
            }

            let shift = (-mean_e).clamp(lo, hi);
            if shift != 0 {
                let sc = pow2_exact_real::<T::Real>(shift);
                for j in 0..n {
                    a[(i, j)] = a[(i, j)].scale(sc);
                    b[(i, j)] = b[(i, j)].scale(sc);
                }
                *row_exp = row_exp.saturating_add(shift);
                changed = true;
            }
        }

        // Column equilibration pass.
        for (j, col_exp) in col_scale_exp.iter_mut().enumerate() {
            let mut sum_exp: i64 = 0;
            let mut cnt: i64 = 0;
            let mut min_e = i32::MAX;
            let mut max_e = i32::MIN;

            for i in 0..n {
                let aa = a[(i, j)].abs().to_f64();
                if aa > 0.0 && aa.is_finite() {
                    let e = unbiased_exp2_f64(aa);
                    sum_exp += i64::from(e);
                    cnt += 1;
                    min_e = min_e.min(e);
                    max_e = max_e.max(e);
                }

                let ab = b[(i, j)].abs().to_f64();
                if ab > 0.0 && ab.is_finite() {
                    let e = unbiased_exp2_f64(ab);
                    sum_exp += i64::from(e);
                    cnt += 1;
                    min_e = min_e.min(e);
                    max_e = max_e.max(e);
                }
            }

            if cnt == 0 {
                continue;
            }

            let mean_e = ((sum_exp as f64) / (cnt as f64)).round() as i32;
            let lo = (-safe_lim - min_e).max(-step_lim);
            let hi = (safe_lim - max_e).min(step_lim);
            if lo > hi {
                continue;
            }

            let shift = (-mean_e).clamp(lo, hi);
            if shift != 0 {
                let sc = pow2_exact_real::<T::Real>(shift);
                for i in 0..n {
                    a[(i, j)] = a[(i, j)].scale(sc);
                    b[(i, j)] = b[(i, j)].scale(sc);
                }
                *col_exp = col_exp.saturating_add(shift);
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    Ok(PencilBalance {
        row_scale_exp,
        col_scale_exp,
        sweeps,
        _marker: core::marker::PhantomData,
    })
}
