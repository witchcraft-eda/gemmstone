//! Unblocked and blocked Cholesky factorization (`L Lᴴ` / `Uᴴ U`) for real SPD and complex HPD matrices.
//!
//! Explicitly requires [`Side`] (`Lower` or `Upper`) and never infers positive definiteness from storage.

use gemmstone_core::div_entry_scale;
use gemmstone_core::{ConjTrans, Diag, OpSide, Side, SolveError};

use crate::trsm::{TrsmSpec, trsm, trsm_scratch_req, trsm_validated_b_checked};
use crate::{Accum, GemmDispatchOptions, HerkTrans, herk_scratch_req, herk_with_options};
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
    mat: MatrixViewMut<'_, T>,
    side: Side,
    diag_policy: HermitianDiagPolicy,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let opts = GemmDispatchOptions::for_executor(exec);
    factor_in_place_with_options(mat, side, diag_policy, exec, opts, stack)
}

/// Factor a positive definite matrix in the selected triangle in place under an explicit
/// [`HermitianDiagPolicy`] and deterministic [`GemmDispatchOptions`].
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square, non-finite, fails the requested Hermitian
/// diagonal check, is not positive definite, or if execution is cancelled.
pub fn factor_in_place_with_options<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
    side: Side,
    diag_policy: HermitianDiagPolicy,
    exec: Executor<'_>,
    opts: GemmDispatchOptions,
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

    // Validate initial diagonal Hermiticity and positivity once upfront without computing a
    // discarded square root.
    match diag_policy {
        HermitianDiagPolicy::Strict => {
            let imag_scale = T::Real::EPSILON
                * T::Real::from_usize(n.max(1).saturating_mul(16)).unwrap_or(T::Real::ONE);

            for i in 0..n {
                let d = mat[(i, i)];
                if !d.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let re = d.real();
                if re <= T::Real::ZERO {
                    return Err(SolveError::not_positive_definite(i));
                }

                if d.imag().abs() > imag_scale * re {
                    return Err(SolveError::NotHermitian);
                }
            }
        }
        HermitianDiagPolicy::ProjectReal => {
            for i in 0..n {
                let d = mat[(i, i)];
                if !d.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let re = d.real();
                if re <= T::Real::ZERO {
                    return Err(SolveError::not_positive_definite(i));
                }

                mat[(i, i)] = T::from_real(re);
            }
        }
    }

    if n <= CHOL_BLOCK || !stack.can_hold(factor_scratch_req::<T>(n, exec)) {
        return cholesky_unblocked(mat, side);
    }

    match side {
        Side::Lower => cholesky_blocked_lower(mat, exec, opts, stack),
        Side::Upper => cholesky_blocked_upper(mat, exec, opts, stack),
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

#[inline]
fn safe_inv_real<R: Float>(d: R) -> R {
    let inv = R::ONE / d;

    if !inv.is_finite() || inv == R::ZERO {
        return R::ZERO;
    }

    let min_norm = R::MIN_POSITIVE * R::from_f64(1024.0);

    if d.abs() >= min_norm && inv.abs() >= min_norm {
        inv
    } else {
        R::ZERO
    }
}

/// Column-major (`row_stride == 1`) lower Cholesky fast path using stack-buffered 4-way unrolled
/// left-looking updates for `n <= CHOL_BLOCK` (zero `Layout::slice` calls, single write-back per
/// column) and right-looking `axpy_contiguous` for larger unblocked fallbacks.
fn cholesky_unblocked_lower_col_major<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
) -> Result<(), SolveError> {
    let n = mat.nrows();
    let cs = mat.strides().1;

    if n <= CHOL_BLOCK && cs.unsigned_abs() >= n {
        let mut buf = [T::ZERO; CHOL_BLOCK];
        let base = mat.as_mut_ptr();

        for j in 0..n {
            // SAFETY: `row_stride == 1`, `|cs| >= n`, and `j < n` guarantee disjoint in-bounds
            // column slices within `mat`.
            let col_j_ro =
                unsafe { core::slice::from_raw_parts(base.offset((j as isize) * cs), n) };
            buf[j..n].copy_from_slice(&col_j_ro[j..n]);

            // 4-way unrolled left-looking update from columns `0..j` (read-only disjoint slices).
            let mut k = 0usize;
            while k + 4 <= j {
                // SAFETY: `k + 3 < j < n` and `|cs| >= n` guarantee in-bounds disjoint columns.
                let (c0, c1, c2, c3) = unsafe {
                    (
                        core::slice::from_raw_parts(base.offset((k as isize) * cs), n),
                        core::slice::from_raw_parts(base.offset(((k + 1) as isize) * cs), n),
                        core::slice::from_raw_parts(base.offset(((k + 2) as isize) * cs), n),
                        core::slice::from_raw_parts(base.offset(((k + 3) as isize) * cs), n),
                    )
                };

                let a0 = -c0[j].conj();
                let a1 = -c1[j].conj();
                let a2 = -c2[j].conj();
                let a3 = -c3[j].conj();

                let d_sub = c0[j].abs_sq() + c1[j].abs_sq() + c2[j].abs_sq() + c3[j].abs_sq();
                buf[j] = T::from_real(buf[j].real() - d_sub);

                let dst = &mut buf[j + 1..n];
                let s0 = &c0[j + 1..n];
                let s1 = &c1[j + 1..n];
                let s2 = &c2[j + 1..n];
                let s3 = &c3[j + 1..n];

                let len = dst.len();
                let mut i = 0usize;
                while i + 4 <= len {
                    let d0 = Arithmetic::mul_add(a0, s0[i], dst[i]);
                    let d1 = Arithmetic::mul_add(a0, s0[i + 1], dst[i + 1]);
                    let d2 = Arithmetic::mul_add(a0, s0[i + 2], dst[i + 2]);
                    let d3 = Arithmetic::mul_add(a0, s0[i + 3], dst[i + 3]);

                    let d0 = Arithmetic::mul_add(a1, s1[i], d0);
                    let d1 = Arithmetic::mul_add(a1, s1[i + 1], d1);
                    let d2 = Arithmetic::mul_add(a1, s1[i + 2], d2);
                    let d3 = Arithmetic::mul_add(a1, s1[i + 3], d3);

                    let d0 = Arithmetic::mul_add(a2, s2[i], d0);
                    let d1 = Arithmetic::mul_add(a2, s2[i + 1], d1);
                    let d2 = Arithmetic::mul_add(a2, s2[i + 2], d2);
                    let d3 = Arithmetic::mul_add(a2, s2[i + 3], d3);

                    dst[i] = Arithmetic::mul_add(a3, s3[i], d0);
                    dst[i + 1] = Arithmetic::mul_add(a3, s3[i + 1], d1);
                    dst[i + 2] = Arithmetic::mul_add(a3, s3[i + 2], d2);
                    dst[i + 3] = Arithmetic::mul_add(a3, s3[i + 3], d3);

                    i += 4;
                }

                while i < len {
                    let t0 = Arithmetic::mul_add(a0, s0[i], dst[i]);
                    let t1 = Arithmetic::mul_add(a1, s1[i], t0);
                    let t2 = Arithmetic::mul_add(a2, s2[i], t1);
                    dst[i] = Arithmetic::mul_add(a3, s3[i], t2);
                    i += 1;
                }

                k += 4;
            }

            while k < j {
                // SAFETY: `k < j < n` and `|cs| >= n` guarantee in-bounds column slice.
                let ck = unsafe { core::slice::from_raw_parts(base.offset((k as isize) * cs), n) };
                let l_jk = ck[j];

                if l_jk != T::ZERO {
                    buf[j] = T::from_real(buf[j].real() - l_jk.abs_sq());
                    let neg_ljk = -l_jk.conj();
                    let dst = &mut buf[j + 1..n];
                    let sk = &ck[j + 1..n];

                    for i in 0..dst.len() {
                        dst[i] = Arithmetic::mul_add(neg_ljk, sk[i], dst[i]);
                    }
                }

                k += 1;
            }

            let ljj = validate_spd_diag(buf[j], n, j)?;
            // SAFETY: exclusive borrow of column `j` (`j < n`, `|cs| >= n`); no read slices live.
            let col_j =
                unsafe { core::slice::from_raw_parts_mut(base.offset((j as isize) * cs), n) };
            col_j[j] = T::from_real(ljj);

            if j + 1 < n {
                let inv_ljj = safe_inv_real(ljj);
                let src_tail = &buf[j + 1..n];
                let dst_tail = &mut col_j[j + 1..n];

                if T::IS_REAL && inv_ljj != T::Real::ZERO {
                    let mut bad = false;

                    for (out, &v) in dst_tail.iter_mut().zip(src_tail) {
                        let scaled = v.scale(inv_ljj);
                        bad |= !v.is_finite()
                            || !scaled.is_finite()
                            || (scaled == T::ZERO && v != T::ZERO);
                        *out = scaled;
                    }

                    if bad {
                        for (out, &v) in dst_tail.iter_mut().zip(src_tail) {
                            if !v.is_finite() {
                                return Err(SolveError::NonFinite);
                            }
                            *out = div_entry_scale(v, ljj)?;
                        }
                    }
                } else {
                    for (out, &v) in dst_tail.iter_mut().zip(src_tail) {
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        *out = div_entry_scale(v, ljj)?;
                    }
                }
            }
        }

        return Ok(());
    }

    for k in 0..n {
        let lkk = validate_spd_diag(mat[(k, k)], n, k)?;
        mat[(k, k)] = T::from_real(lkk);

        if k + 1 == n {
            break;
        }

        let inv_lkk = safe_inv_real(lkk);
        let (mut left, mut right) = mat.reborrow().split_at_columns(k + 1)?;
        let mut col_k_view = left.column_mut(k)?;
        let col_k = col_k_view.as_mut_slice().expect("unit row stride");

        if inv_lkk != T::Real::ZERO {
            for v in &mut col_k[k + 1..n] {
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let scaled = v.scale(inv_lkk);
                if scaled.is_finite() && (scaled != T::ZERO || *v == T::ZERO) {
                    *v = scaled;
                } else {
                    *v = div_entry_scale(*v, lkk)?;
                }
            }
        } else {
            for v in &mut col_k[k + 1..n] {
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                *v = div_entry_scale(*v, lkk)?;
            }
        }

        let col_k_ro = left
            .as_view()
            .column(k)?
            .as_slice()
            .expect("unit row stride");

        for j_rel in 0..(n - k - 1) {
            let j = k + 1 + j_rel;
            let l_jk = col_k_ro[j];

            if l_jk == T::ZERO {
                continue;
            }

            let mut col_j_view = right.column_mut(j_rel)?;
            let col_j = col_j_view.as_mut_slice().expect("unit row stride");

            let diag_upd = col_j[j].real() - l_jk.abs_sq();
            if !diag_upd.is_finite() {
                return Err(SolveError::NonFinite);
            }
            col_j[j] = T::from_real(diag_upd);

            if j + 1 < n {
                let neg_ljk_conj = -l_jk.conj();
                let src = &col_k_ro[j + 1..n];
                let dst = &mut col_j[j + 1..n];

                if src.len() >= 16 {
                    crate::panel::axpy_contiguous(neg_ljk_conj, src, dst)?;
                } else {
                    for (out, &v) in dst.iter_mut().zip(src) {
                        *out = Arithmetic::mul_add(neg_ljk_conj, v, *out);
                    }
                }
            }
        }
    }

    Ok(())
}

pub(crate) fn cholesky_unblocked<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
    side: Side,
) -> Result<(), SolveError> {
    let n = mat.nrows();

    if side == Side::Lower && mat.layout().row_stride() == 1 {
        return cholesky_unblocked_lower_col_major(mat);
    }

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
    opts: GemmDispatchOptions,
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

            // 2. Solve L21 * L11^H = A21 (L11 already validated by cholesky_unblocked)
            trsm_validated_b_checked(
                TrsmSpec {
                    op_side: OpSide::Right,
                    side: Side::Lower,
                    diag: Diag::NonUnit,
                    trans: ConjTrans::ConjTrans,
                },
                l11,
                l21.reborrow(),
                exec,
                opts,
                stack,
            )?;

            // 3. Lower-triangular Hermitian rank-k update: A22 -= L21 * L21^H
            herk_with_options(
                Side::Lower,
                HerkTrans::NoTrans,
                l21.as_view(),
                a22.reborrow(),
                Accum::Add,
                -T::Real::ONE,
                exec,
                opts,
                stack,
            )?;
        }
    }
    Ok(())
}

fn cholesky_blocked_upper<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    opts: GemmDispatchOptions,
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
            trsm_validated_b_checked(
                TrsmSpec {
                    op_side: OpSide::Left,
                    side: Side::Upper,
                    diag: Diag::NonUnit,
                    trans: ConjTrans::ConjTrans,
                },
                u11,
                u12.reborrow(),
                exec,
                opts,
                stack,
            )?;

            // 3. Upper-triangular Hermitian rank-k update: A22 -= U12^H * U12
            herk_with_options(
                Side::Upper,
                HerkTrans::ConjTrans,
                u12.as_view(),
                a22.reborrow(),
                Accum::Add,
                -T::Real::ONE,
                exec,
                opts,
                stack,
            )?;
        }
    }
    Ok(())
}
