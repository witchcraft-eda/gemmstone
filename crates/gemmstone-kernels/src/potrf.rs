//! Unblocked and blocked Cholesky factorization (`L Lᴴ` / `Uᴴ U`) for real SPD and complex HPD matrices.
//!
//! Explicitly requires [`Side`] (`Lower` or `Upper`) and never infers positive definiteness from storage.

use gemmstone_core::div_entry_scale;
use gemmstone_core::{ConjTrans, Diag, OpSide, Side, SolveError};

use crate::trsm::{trsm, trsm_scratch_req, trsm_validated};
use crate::{Accum, HerkTrans, herk, herk_scratch_req};
use gemmstone_core::Arithmetic;
use gemmstone_core::Magnitude;
use gemmstone_core::{
    Elementary, Executor, Float, KernelScalar, MatrixView, MatrixViewMut, MemStack, One, StackReq,
    Zero,
};

const CHOL_BLOCK: usize = 64;

/// Policy for handling imaginary parts on the diagonal of Hermitian matrices in Cholesky
/// factorization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HermitianDiagPolicy {
    /// Reject complex matrices whose diagonal entries have non-negligible imaginary parts
    /// (default).
    #[default]
    Strict,
    /// Ignore/project diagonal imaginary parts to zero before factoring, matching LAPACK
    /// `CPOTRF`/`ZPOTRF` semantics.
    ProjectReal,
}

/// Workspace for blocked Cholesky.
pub fn factor_scratch_req<T: KernelScalar>(n: usize, exec: Executor<'_>) -> StackReq {
    if n <= CHOL_BLOCK {
        return StackReq::EMPTY;
    }
    let nb = CHOL_BLOCK.min(n);
    let rem = n - nb;
    let trsm_req = trsm_scratch_req::<T>(OpSide::Right, rem, nb, exec).or(trsm_scratch_req::<T>(
        OpSide::Left,
        nb,
        rem,
        exec,
    ));
    let herk_req = herk_scratch_req::<T>(rem, nb, exec);
    trsm_req.or(herk_req)
}
/// Workspace for a Cholesky solve.
pub fn solve_scratch_req<T: KernelScalar>(n: usize, nrhs: usize, exec: Executor<'_>) -> StackReq {
    trsm_scratch_req::<T>(OpSide::Left, n, nrhs, exec)
}
/// Factor a positive definite matrix in the selected triangle in place using strict Hermitian
/// diagonal validation.
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square, non-finite, non-Hermitian on the diagonal,
/// not positive definite, or if execution is cancelled.
pub fn factor_in_place<T: KernelScalar>(
    mat: MatrixViewMut<'_, T>,
    side: Side,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    factor_in_place_with_policy(mat, side, HermitianDiagPolicy::Strict, exec, stack)
}

/// Factor a positive definite matrix in the selected triangle in place under an explicit
/// [`HermitianDiagPolicy`].
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square, non-finite, fails the requested Hermitian
/// diagonal check, is not positive definite, or if execution is cancelled.
pub fn factor_in_place_with_policy<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
    side: Side,
    diag_policy: HermitianDiagPolicy,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = mat.nrows();
    if n == 0 {
        return Ok(());
    }

    // Validate initial diagonal Hermiticity and positivity once upfront before Schur updates
    // force updated diagonal entries to exact real values.
    match diag_policy {
        HermitianDiagPolicy::Strict => {
            for i in 0..n {
                validate_spd_diag(mat[(i, i)], n, i)?;
            }
        }
        HermitianDiagPolicy::ProjectReal => {
            for i in 0..n {
                let d = mat[(i, i)];
                if !d.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let projected = T::from_real(d.real());
                validate_spd_diag(projected, n, i)?;
                mat[(i, i)] = projected;
            }
        }
    }

    if n <= CHOL_BLOCK || !stack.can_hold(factor_scratch_req::<T>(n, exec)) {
        return cholesky_unblocked(mat, side);
    }

    match side {
        Side::Lower => cholesky_blocked_lower(mat, exec, stack),
        Side::Upper => cholesky_blocked_upper(mat, exec, stack),
    }
}
/// Solve `A * X = B` directly from caller-owned Cholesky factors (e.g., after [`factor_in_place`]).
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`] if
/// `factors` is not square, [`SolveError::DimensionMismatch`] if `rhs.nrows() != factors.nrows()`,
/// [`SolveError::NonFinite`] if `rhs` or the referenced factor triangle contains a non-finite
/// entry, [`SolveError::Numeric`] (with `NumericError::Singular`) if a factor diagonal entry is
/// zero, or [`SolveError::OutOfRange`] if triangular substitution overflows or underflows.
pub fn solve_with_cholesky_in_place<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    side: Side,
    mut rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    if factors.nrows() != factors.ncols() {
        return Err(SolveError::NonSquare);
    }
    let n = factors.nrows();
    if rhs.nrows() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, rhs.ncols()),
            actual: rhs.shape(),
        });
    }
    if n == 0 || rhs.ncols() == 0 {
        return Ok(());
    }
    for j in 0..rhs.ncols() {
        for i in 0..n {
            if !rhs[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }
    match side {
        Side::Lower => {
            // L * L^H * X = B
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::NoTrans,
                factors,
                rhs.reborrow(),
                exec,
                stack,
            )?;
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                factors,
                rhs,
                exec,
                stack,
            )?;
        }
        Side::Upper => {
            // U^H * U * X = B
            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                factors,
                rhs.reborrow(),
                exec,
                stack,
            )?;
            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                ConjTrans::NoTrans,
                factors,
                rhs,
                exec,
                stack,
            )?;
        }
    }
    Ok(())
}

#[inline]
fn validate_spd_diag<T: KernelScalar>(
    diag: T,
    n: usize,
    pivot: usize,
) -> Result<T::Real, SolveError> {
    if !diag.is_finite() {
        return Err(SolveError::NonFinite);
    }
    let re = diag.real();
    if re <= T::Real::ZERO {
        return Err(SolveError::not_positive_definite(pivot));
    }
    let imag_tol = T::Real::EPSILON
        * re
        * T::Real::from_usize(n.max(1).saturating_mul(16)).unwrap_or(T::Real::ONE);
    if diag.imag().abs() > imag_tol {
        return Err(SolveError::NotHermitian);
    }
    let root = re.sqrt();
    if !root.is_finite() || root == T::Real::ZERO {
        return Err(SolveError::not_positive_definite(pivot));
    }
    Ok(root)
}

pub(crate) fn cholesky_unblocked<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
    side: Side,
) -> Result<(), SolveError> {
    let n = mat.nrows();
    match side {
        Side::Lower => {
            for k in 0..n {
                let lkk = validate_spd_diag(mat[(k, k)], n, k)?;
                mat[(k, k)] = T::from_real(lkk);
                for i in (k + 1)..n {
                    let v = mat[(i, k)];
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    mat[(i, k)] = div_entry_scale(v, lkk)?;
                }
                for i in (k + 1)..n {
                    let lik = mat[(i, k)];
                    let neg_lik = -lik;
                    for j in (k + 1)..=i {
                        let ljk_conj = mat[(j, k)].conj();
                        let updated =
                            gemmstone_core::Arithmetic::mul_add(neg_lik, ljk_conj, mat[(i, j)]);
                        if !updated.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        mat[(i, j)] = if i == j {
                            T::from_real(updated.real())
                        } else {
                            updated
                        };
                    }
                }
            }
        }
        Side::Upper => {
            for k in 0..n {
                let ukk = validate_spd_diag(mat[(k, k)], n, k)?;
                mat[(k, k)] = T::from_real(ukk);
                for j in (k + 1)..n {
                    let v = mat[(k, j)];
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    mat[(k, j)] = div_entry_scale(v, ukk)?;
                }
                for i in (k + 1)..n {
                    let uki_conj = mat[(k, i)].conj();
                    let neg_uki_conj = -uki_conj;
                    for j in i..n {
                        let ukj = mat[(k, j)];
                        let updated =
                            gemmstone_core::Arithmetic::mul_add(neg_uki_conj, ukj, mat[(i, j)]);
                        if !updated.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        mat[(i, j)] = if i == j {
                            T::from_real(updated.real())
                        } else {
                            updated
                        };
                    }
                }
            }
        }
    }
    Ok(())
}

fn cholesky_blocked_lower<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = mat.nrows();
    for k in (0..n).step_by(CHOL_BLOCK) {
        exec.check_cancelled()?;
        let kb = CHOL_BLOCK.min(n - k);

        // 1. Diagonal block L11
        {
            let diag = mat.slice_mut(k..k + kb, k..k + kb)?;
            cholesky_unblocked(diag, Side::Lower).map_err(|e| e.map_pivot(|i| k + i))?;
        }

        if k + kb < n {
            let (_, mut active) = mat.reborrow().split_at_rows(k)?;
            let (mut top_strip, mut bot_strip) = active.reborrow().split_at_rows(kb)?;
            let (_, mut top_cols) = top_strip.reborrow().split_at_columns(k)?;
            let (l11_mut, _) = top_cols.reborrow().split_at_columns(kb)?;
            let l11 = l11_mut.as_view();

            let (_, mut bot_cols) = bot_strip.reborrow().split_at_columns(k)?;
            let (mut l21, mut a22) = bot_cols.reborrow().split_at_columns(kb)?;

            // 2. Solve L21 * L11^H = A21 (L11 already validated by cholesky_unblocked; check A21 finiteness)
            trsm_validated(
                OpSide::Right,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                l11,
                l21.reborrow(),
                exec,
                stack,
            )?;

            // 3. Lower-triangular Hermitian rank-k update: A22 -= L21 * L21^H
            herk(
                Side::Lower,
                HerkTrans::NoTrans,
                l21.as_view(),
                a22.reborrow(),
                Accum::Add,
                -T::Real::ONE,
                exec,
                stack,
            )?;
        }
    }
    Ok(())
}

fn cholesky_blocked_upper<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = mat.nrows();
    for k in (0..n).step_by(CHOL_BLOCK) {
        exec.check_cancelled()?;
        let kb = CHOL_BLOCK.min(n - k);

        // 1. Diagonal block U11
        {
            let diag = mat.slice_mut(k..k + kb, k..k + kb)?;
            cholesky_unblocked(diag, Side::Upper).map_err(|e| e.map_pivot(|i| k + i))?;
        }

        if k + kb < n {
            let (_, mut active) = mat.reborrow().split_at_rows(k)?;
            let (mut top_strip, mut bot_strip) = active.reborrow().split_at_rows(kb)?;
            let (_, mut top_cols) = top_strip.reborrow().split_at_columns(k)?;
            let (u11_mut, mut u12) = top_cols.reborrow().split_at_columns(kb)?;
            let u11 = u11_mut.as_view();

            let (_, mut bot_cols) = bot_strip.reborrow().split_at_columns(k)?;
            let (_, mut a22) = bot_cols.reborrow().split_at_columns(kb)?;

            // 2. Solve U11^H * U12 = A12
            trsm_validated(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                u11,
                u12.reborrow(),
                exec,
                stack,
            )?;

            // 3. Upper-triangular Hermitian rank-k update: A22 -= U12^H * U12
            herk(
                Side::Upper,
                HerkTrans::ConjTrans,
                u12.as_view(),
                a22.reborrow(),
                Accum::Add,
                -T::Real::ONE,
                exec,
                stack,
            )?;
        }
    }
    Ok(())
}
