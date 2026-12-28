//! Triangular matrix solve (`TRSM`) on strided `MatrixView`/`MatrixViewMut`.
//!
//! Supports `OpSide::{Left, Right}`, `Side::{Lower, Upper}`, `Diag::{NonUnit, Unit}`,
//! and `ConjTrans::{NoTrans, Trans, ConjTrans}` with unit-stride specializations and
//! recursive blocking backed by `crate::gemm`.
use crate::{Accum, Conj, GemmDispatchOptions, gemm_conj_with_options, gemm_scratch_req};
use gemmstone_core::checked_div_field;
use gemmstone_core::{Arithmetic, ConjTrans, Diag, Float, Magnitude, OpSide, Side, SolveError};
use gemmstone_core::{Executor, KernelScalar, MatrixView, MatrixViewMut, MemStack, StackReq};

const TRSM_BLOCK: usize = 64;
const TRSM_RIGHT_GEMM_BLOCK: usize = 16;
const INV_STACK_CAP: usize = 64;

#[cold]
#[inline(never)]
fn checked_div_cold<T: KernelScalar>(v: T, d: T) -> Result<T, SolveError> {
    checked_div_field(v, d)
}

#[inline]
fn safe_inv_diag<T: KernelScalar>(diag: T) -> T {
    let inv = KernelScalar::div_fast(T::ONE, diag);

    if !inv.is_finite() || inv == T::ZERO {
        return T::ZERO;
    }

    let min_norm = T::Real::MIN_POSITIVE * T::Real::from_f64(1024.0);
    let diag_max = diag.real().abs().max(diag.imag().abs());
    let inv_max = inv.real().abs().max(inv.imag().abs());

    if diag_max >= min_norm && inv_max >= min_norm {
        inv
    } else {
        T::ZERO
    }
}

/// Scale a contiguous slice `col /= d` in place using branchless vectorizable multiplication
/// when `inv_d != 0`, falling back to exact `checked_div_cold` only if any entry overflows,
/// underflows from non-zero to zero, or is non-finite.
#[inline]
fn scale_slice_div_cached<T: KernelScalar>(
    col: &mut [T],
    d: T,
    inv_d: T,
) -> Result<(), SolveError> {
    if !T::IS_REAL || inv_d == T::ZERO {
        for v in col.iter_mut() {
            *v = div_with_cached_inv(*v, d, inv_d)?;
        }

        return Ok(());
    }

    // Fast path for real scalars: branchless SIMD-friendly multiply with deferred flags.
    let mut non_finite_in = false;
    let mut bad_out = false;

    for v in col.iter_mut() {
        let orig = *v;
        non_finite_in |= !orig.is_finite();
        let scaled = KernelScalar::mul_fast(orig, inv_d);
        bad_out |= !scaled.is_finite() || (scaled == T::ZERO && orig != T::ZERO);
        *v = scaled;
    }

    if !bad_out && !non_finite_in {
        return Ok(());
    }

    if non_finite_in {
        Err(SolveError::NonFinite)
    } else {
        Err(SolveError::OutOfRange)
    }
}

#[inline(always)]
fn div_with_cached_inv<T: KernelScalar>(v: T, diag: T, inv_diag: T) -> Result<T, SolveError> {
    if inv_diag != T::ZERO {
        let m = KernelScalar::mul_fast(v, inv_diag);

        if m.is_finite() && (m != T::ZERO || v == T::ZERO) {
            return Ok(m);
        }
    }

    checked_div_cold(v, diag)
}

/// Scratch memory required for [`trsm`].
pub fn trsm_scratch_req<T: KernelScalar>(
    op_side: OpSide,
    m: usize,
    n: usize,
    exec: Executor<'_>,
) -> StackReq {
    let (k, block_limit) = match op_side {
        OpSide::Left => (m, TRSM_BLOCK),
        OpSide::Right => (n, TRSM_RIGHT_GEMM_BLOCK),
    };

    if k <= block_limit || m == 0 || n == 0 {
        return StackReq::EMPTY;
    }

    let mut req = StackReq::EMPTY;
    let mut cur = k;

    while cur > block_limit {
        let half = cur / 2;
        let rest = cur - half;
        // Cover both forward `(rest, half, n)/(m, half, rest)` and backward `(half, rest, n)/(m, rest, half)`
        // splits so odd `k` never underestimates GEMM scratch.
        let (fwd, bwd) = match op_side {
            OpSide::Left => ((rest, half, n), (half, rest, n)),
            OpSide::Right => ((m, half, rest), (m, rest, half)),
        };
        let step = gemm_scratch_req::<T>(fwd.0, fwd.1, fwd.2, exec)
            .or(gemm_scratch_req::<T>(bwd.0, bwd.1, bwd.2, exec));
        req = req.or(step);
        cur = rest;
    }

    req
}

#[inline(always)]
fn apply_conj<T: KernelScalar>(x: T, trans: ConjTrans) -> T {
    match trans {
        ConjTrans::ConjTrans => x.conj(),
        ConjTrans::NoTrans | ConjTrans::Trans => x,
    }
}

fn validate_b_finite<T: KernelScalar>(b: MatrixView<'_, T>) -> Result<(), SolveError> {
    let (m, n) = b.shape();

    if b.layout().row_stride() == 1 {
        for j in 0..n {
            let col = b.column(j)?.as_slice().expect("unit row stride");

            for &v in col {
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }
    } else if b.layout().col_stride() == 1 {
        for i in 0..m {
            let row = b.row(i)?.as_slice().expect("unit col stride");

            for &v in row {
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }
    } else {
        for j in 0..n {
            for i in 0..m {
                if !b[(i, j)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }
    }

    Ok(())
}

fn validate_trsm_inputs<T: KernelScalar>(
    side: Side,
    diag: Diag,
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
) -> Result<(), SolveError> {
    let k = a.nrows();

    if diag == Diag::NonUnit {
        for i in 0..k {
            if a[(i, i)] == T::ZERO {
                return Err(SolveError::singular(i));
            }
        }
    }

    validate_b_finite(b)?;

    // Validate only the referenced triangle of `a` (preserving packed LU/Cholesky storage
    // in the opposite triangle and skipping the diagonal when `Diag::Unit`), streaming
    // in contiguous storage order whenever `a` has unit row or column stride.
    if a.layout().row_stride() == 1 {
        match side {
            Side::Lower => {
                for c in 0..k {
                    let r_start = match diag {
                        Diag::NonUnit => c,
                        Diag::Unit => c + 1,
                    };
                    let col = a.column(c)?.as_slice().expect("unit row stride");

                    for &v in &col[r_start..k] {
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                    }
                }
            }
            Side::Upper => {
                for c in 0..k {
                    let r_end = match diag {
                        Diag::NonUnit => c + 1,
                        Diag::Unit => c,
                    };
                    let col = a.column(c)?.as_slice().expect("unit row stride");

                    for &v in &col[..r_end] {
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                    }
                }
            }
        }
    } else if a.layout().col_stride() == 1 {
        match side {
            Side::Lower => {
                for r in 0..k {
                    let c_end = match diag {
                        Diag::NonUnit => r + 1,
                        Diag::Unit => r,
                    };
                    let row = a.row(r)?.as_slice().expect("unit col stride");

                    for &v in &row[..c_end] {
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                    }
                }
            }
            Side::Upper => {
                for r in 0..k {
                    let c_start = match diag {
                        Diag::NonUnit => r,
                        Diag::Unit => r + 1,
                    };
                    let row = a.row(r)?.as_slice().expect("unit col stride");

                    for &v in &row[c_start..k] {
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                    }
                }
            }
        }
    } else {
        match side {
            Side::Lower => {
                for r in 0..k {
                    let c_end = match diag {
                        Diag::NonUnit => r + 1,
                        Diag::Unit => r,
                    };

                    for c in 0..c_end {
                        if !a[(r, c)].is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                    }
                }
            }
            Side::Upper => {
                for r in 0..k {
                    let c_start = match diag {
                        Diag::NonUnit => r,
                        Diag::Unit => r + 1,
                    };

                    for c in c_start..k {
                        if !a[(r, c)].is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Solve `op(A) * X = B` (`OpSide::Left`) or `X * op(A) = B` (`OpSide::Right`) in place in `b`.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`] if `a`
/// is not square, [`SolveError::DimensionMismatch`] if `b`'s active dimension does not match
/// `a.nrows()`, [`SolveError::NonFinite`] if `b` or the referenced triangle of `a` contains a
/// non-finite entry, [`SolveError::Numeric`] (with `NumericError::Singular`) if
/// `diag == Diag::NonUnit` and a diagonal entry of `a` is zero, or [`SolveError::OutOfRange`] if
/// substitution or division overflows or loses precision.
#[allow(clippy::too_many_arguments)]
pub fn trsm<T: KernelScalar>(
    op_side: OpSide,
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    a: MatrixView<'_, T>,
    b: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let opts = GemmDispatchOptions::for_executor(exec);
    trsm_inner(
        op_side, side, diag, trans, a, b, true, true, opts, exec, stack,
    )
}

/// Like [`trsm`], with explicit [`GemmDispatchOptions`] for deterministic backend selection.
///
/// # Errors
///
/// Returns the same [`SolveError`] variants as [`trsm`].
#[allow(clippy::too_many_arguments)]
pub fn trsm_with_options<T: KernelScalar>(
    op_side: OpSide,
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    a: MatrixView<'_, T>,
    b: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    opts: GemmDispatchOptions,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    trsm_inner(
        op_side, side, diag, trans, a, b, true, true, opts, exec, stack,
    )
}

/// Pre-validated `TRSM` entry point for callers (sparse supernodal Cholesky/LDLT) that
/// already validated finiteness of `a` and `b` and non-zero diagonals of `a`, with explicit
/// [`GemmDispatchOptions`].
///
/// # Errors
///
/// Returns [`SolveError`] on cancellation, shape mismatch, or arithmetic overflow/underflow.
#[allow(clippy::too_many_arguments)]
pub fn trsm_validated_with_options<T: KernelScalar>(
    op_side: OpSide,
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    a: MatrixView<'_, T>,
    b: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    opts: GemmDispatchOptions,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    trsm_inner(
        op_side, side, diag, trans, a, b, false, false, opts, exec, stack,
    )
}

/// Pre-validated `TRSM` entry point for internal callers (`potrf`, `lu`, etc.) that already
/// checked `a`'s finiteness and non-zero diagonals (still validates `b` finiteness upfront).
#[allow(clippy::too_many_arguments)]
pub(crate) fn trsm_validated_b_checked<T: KernelScalar>(
    op_side: OpSide,
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    a: MatrixView<'_, T>,
    b: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    opts: GemmDispatchOptions,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    trsm_inner(
        op_side, side, diag, trans, a, b, false, true, opts, exec, stack,
    )
}

#[allow(clippy::too_many_arguments)]
fn trsm_inner<T: KernelScalar>(
    op_side: OpSide,
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    a: MatrixView<'_, T>,
    b: MatrixViewMut<'_, T>,
    validate_a: bool,
    validate_b: bool,
    opts: GemmDispatchOptions,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let k = a.nrows();
    let (m, n) = b.shape();

    match op_side {
        OpSide::Left if m != k => {
            return Err(SolveError::DimensionMismatch {
                expected: (k, n),
                actual: (m, n),
            });
        }
        OpSide::Right if n != k => {
            return Err(SolveError::DimensionMismatch {
                expected: (m, k),
                actual: (m, n),
            });
        }
        _ => {}
    }

    if m == 0 || n == 0 {
        return Ok(());
    }

    if validate_a {
        validate_trsm_inputs(side, diag, a, b.as_view())?;
    } else if validate_b {
        validate_b_finite(b.as_view())?;
    }

    // Single-vector triangular solves (`TRSV`) are purely Level-2; skip recursive GEMM blocking.
    let single_rhs = match op_side {
        OpSide::Left => n == 1,
        OpSide::Right => m == 1,
    };

    let block_limit = match op_side {
        OpSide::Left => TRSM_BLOCK,
        OpSide::Right if m >= 16 => TRSM_RIGHT_GEMM_BLOCK,
        OpSide::Right => TRSM_BLOCK,
    };

    if k <= block_limit || single_rhs {
        return trsm_unblocked(op_side, side, diag, trans, a, b);
    }

    let req = trsm_scratch_req::<T>(op_side, m, n, exec);

    if !stack.can_hold(req) {
        return trsm_unblocked(op_side, side, diag, trans, a, b);
    }

    let policy = gemmstone_core::KernelThresholds::DEFAULT;

    if op_side == OpSide::Left && n >= policy.multi_rhs_batch_min {
        let block_cols = policy.multi_rhs_block_cols.clamp(8, 16);
        exec.record_batch();
        let _permit = exec.try_acquire_matrix_unit();
        // Process wide RHS matrices in 32-column panels so B stays cache-resident while feeding
        // full SME2 panels and reusing a single re-entrant permit across the recursion tree.
        let panel_cols = (block_cols * 2).clamp(16, 32);

        if n > panel_cols {
            let mut rem = b;

            while rem.ncols() > panel_cols {
                let (head, tail) = rem.split_at_columns(panel_cols)?;
                trsm_blocked(
                    op_side,
                    side,
                    diag,
                    trans,
                    a,
                    head,
                    block_limit,
                    opts,
                    exec,
                    stack,
                )?;
                rem = tail;
            }

            if rem.ncols() > 0 {
                trsm_blocked(
                    op_side,
                    side,
                    diag,
                    trans,
                    a,
                    rem,
                    block_limit,
                    opts,
                    exec,
                    stack,
                )?;
            }

            return Ok(());
        }

        return trsm_blocked(
            op_side,
            side,
            diag,
            trans,
            a,
            b,
            block_limit,
            opts,
            exec,
            stack,
        );
    }

    trsm_blocked(
        op_side,
        side,
        diag,
        trans,
        a,
        b,
        block_limit,
        opts,
        exec,
        stack,
    )
}

#[allow(clippy::too_many_arguments)]
fn trsm_blocked<T: KernelScalar>(
    op_side: OpSide,
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    a: MatrixView<'_, T>,
    b: MatrixViewMut<'_, T>,
    block_limit: usize,
    opts: GemmDispatchOptions,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let k = a.nrows();

    if k <= block_limit {
        return trsm_unblocked(op_side, side, diag, trans, a, b);
    }

    let mid = k / 2;

    let (a_top, a_bot) = a.split_at_rows(mid)?;
    let (a00, a01) = a_top.split_at_columns(mid)?;
    let (a10, a11) = a_bot.split_at_columns(mid)?;

    match op_side {
        OpSide::Left => {
            let (mut b0, mut b1) = b.split_at_rows(mid)?;
            let forward = matches!(
                (side, trans),
                (Side::Lower, ConjTrans::NoTrans)
                    | (Side::Upper, ConjTrans::Trans | ConjTrans::ConjTrans)
            );

            if forward {
                // Solve A00_op * X0 = B0, update B1 -= A10_op * X0, solve A11_op * X1 = B1.
                trsm_blocked(
                    op_side,
                    side,
                    diag,
                    trans,
                    a00,
                    b0.reborrow(),
                    block_limit,
                    opts,
                    exec,
                    stack,
                )?;
                let off = match trans {
                    ConjTrans::NoTrans => a10,
                    ConjTrans::Trans | ConjTrans::ConjTrans => a01.transpose(),
                };
                gemm_sub_left(
                    off,
                    trans == ConjTrans::ConjTrans,
                    b0.as_view(),
                    b1.reborrow(),
                    opts,
                    exec,
                    stack,
                )?;
                trsm_blocked(
                    op_side,
                    side,
                    diag,
                    trans,
                    a11,
                    b1,
                    block_limit,
                    opts,
                    exec,
                    stack,
                )?;
            } else {
                // Solve A11_op * X1 = B1, update B0 -= A01_op * X1, solve A00_op * X0 = B0.
                trsm_blocked(
                    op_side,
                    side,
                    diag,
                    trans,
                    a11,
                    b1.reborrow(),
                    block_limit,
                    opts,
                    exec,
                    stack,
                )?;
                let off = match trans {
                    ConjTrans::NoTrans => a01,
                    ConjTrans::Trans | ConjTrans::ConjTrans => a10.transpose(),
                };
                gemm_sub_left(
                    off,
                    trans == ConjTrans::ConjTrans,
                    b1.as_view(),
                    b0.reborrow(),
                    opts,
                    exec,
                    stack,
                )?;
                trsm_blocked(
                    op_side,
                    side,
                    diag,
                    trans,
                    a00,
                    b0,
                    block_limit,
                    opts,
                    exec,
                    stack,
                )?;
            }
        }
        OpSide::Right => {
            let (mut b0, mut b1) = b.split_at_columns(mid)?;
            let forward = matches!(
                (side, trans),
                (Side::Upper, ConjTrans::NoTrans)
                    | (Side::Lower, ConjTrans::Trans | ConjTrans::ConjTrans)
            );

            if forward {
                // Solve X0 * A00_op = B0, update B1 -= X0 * A01_op, solve X1 * A11_op = B1.
                trsm_blocked(
                    op_side,
                    side,
                    diag,
                    trans,
                    a00,
                    b0.reborrow(),
                    block_limit,
                    opts,
                    exec,
                    stack,
                )?;
                let off = match trans {
                    ConjTrans::NoTrans => a01,
                    ConjTrans::Trans | ConjTrans::ConjTrans => a10.transpose(),
                };
                gemm_sub_right(
                    b0.as_view(),
                    off,
                    trans == ConjTrans::ConjTrans,
                    b1.reborrow(),
                    opts,
                    exec,
                    stack,
                )?;
                trsm_blocked(
                    op_side,
                    side,
                    diag,
                    trans,
                    a11,
                    b1,
                    block_limit,
                    opts,
                    exec,
                    stack,
                )?;
            } else {
                // Solve X1 * A11_op = B1, update B0 -= X1 * A10_op, solve X0 * A00_op = B0.
                trsm_blocked(
                    op_side,
                    side,
                    diag,
                    trans,
                    a11,
                    b1.reborrow(),
                    block_limit,
                    opts,
                    exec,
                    stack,
                )?;
                let off = match trans {
                    ConjTrans::NoTrans => a10,
                    ConjTrans::Trans | ConjTrans::ConjTrans => a01.transpose(),
                };
                gemm_sub_right(
                    b1.as_view(),
                    off,
                    trans == ConjTrans::ConjTrans,
                    b0.reborrow(),
                    opts,
                    exec,
                    stack,
                )?;
                trsm_blocked(
                    op_side,
                    side,
                    diag,
                    trans,
                    a00,
                    b0,
                    block_limit,
                    opts,
                    exec,
                    stack,
                )?;
            }
        }
    }

    Ok(())
}

#[inline]
fn check_finite_matrix<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<(), SolveError> {
    let (m, n) = mat.shape();

    if mat.layout().row_stride() == 1 {
        for j in 0..n {
            let col = mat.column(j)?.as_slice().expect("unit row stride");

            for &v in col {
                if !v.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
            }
        }
    } else if mat.layout().col_stride() == 1 {
        for i in 0..m {
            let row = mat.row(i)?.as_slice().expect("unit col stride");

            for &v in row {
                if !v.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
            }
        }
    } else {
        for i in 0..m {
            for j in 0..n {
                if !mat[(i, j)].is_finite() {
                    return Err(SolveError::OutOfRange);
                }
            }
        }
    }

    Ok(())
}

/// Compute `dst -= (conj if needed)(lhs) * rhs` without conjugation scratch copies.
fn gemm_sub_left<T: KernelScalar>(
    lhs: MatrixView<'_, T>,
    conj_lhs: bool,
    rhs: MatrixView<'_, T>,
    mut dst: MatrixViewMut<'_, T>,
    opts: GemmDispatchOptions,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let conj_l = if conj_lhs { Conj::Yes } else { Conj::No };
    gemm_conj_with_options(
        lhs,
        conj_l,
        rhs,
        Conj::No,
        dst.reborrow(),
        Accum::Add,
        -T::ONE,
        exec,
        opts,
        stack,
    )?;
    check_finite_matrix(dst.as_view())
}

/// Compute `dst -= lhs * (conj if needed)(rhs)` without conjugation scratch copies.
fn gemm_sub_right<T: KernelScalar>(
    lhs: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
    conj_rhs: bool,
    mut dst: MatrixViewMut<'_, T>,
    opts: GemmDispatchOptions,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let conj_r = if conj_rhs { Conj::Yes } else { Conj::No };
    gemm_conj_with_options(
        lhs,
        Conj::No,
        rhs,
        conj_r,
        dst.reborrow(),
        Accum::Add,
        -T::ONE,
        exec,
        opts,
        stack,
    )?;
    Ok(())
}

/// Fast column-major stride-1 `OpSide::Left` unblocked `TRSM` (`a.row_stride() == 1` and
/// `b.row_stride() == 1`): every column of `B` streams contiguously against columns of `A`
/// with zero inner-loop finiteness branches so LLVM auto-vectorizes AXPY / dot loops to NEON.
#[inline(always)]
unsafe fn a_elem_col_major<T: Copy>(a_ptr: *const T, a_cs: isize, r: usize, c: usize) -> T {
    // SAFETY: caller guarantees `r < n` and `c < n` within unit-row-stride `a`.
    unsafe { *a_ptr.offset((c as isize) * a_cs + (r as isize)) }
}

fn trsm_unblocked_left_col_major<T: KernelScalar>(
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    a: MatrixView<'_, T>,
    mut b: MatrixViewMut<'_, T>,
) -> Result<(), SolveError> {
    let (m, n) = b.shape();
    let a_ptr = a.as_ptr();
    let a_cs = a.strides().1;
    let b_ptr = b.as_mut_ptr();
    let b_cs = b.strides().1;
    debug_assert!(a.layout().row_stride() == 1 && b.layout().row_stride() == 1);

    // Validate diagonal once upfront for `Diag::NonUnit` and pre-cache safe reciprocals on stack
    // for `m <= INV_STACK_CAP` (or compute on the fly when `m > INV_STACK_CAP` single-RHS `TRSV`).
    let mut inv_stack = [T::ZERO; INV_STACK_CAP];
    let inv_cache: &mut [T] = if diag == Diag::NonUnit && m <= INV_STACK_CAP {
        &mut inv_stack[..m]
    } else {
        &mut []
    };

    if diag == Diag::NonUnit {
        for i in 0..m {
            // SAFETY: `row_stride == 1` and `i < m` stay within `a`'s logical bounds.
            let raw_d = unsafe { *a_ptr.offset((i as isize) * a_cs + (i as isize)) };
            let d = apply_conj(raw_d, trans);

            if !d.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if d == T::ZERO {
                return Err(SolveError::singular(i));
            }

            if let Some(slot) = inv_cache.get_mut(i) {
                *slot = safe_inv_diag(d);
            }
        }
    }

    match (side, trans) {
        (Side::Lower, ConjTrans::NoTrans) => {
            for col in 0..n {
                // SAFETY: `b` has unit row stride and `col < n` grants exclusive access to column `col`.
                let x = unsafe {
                    core::slice::from_raw_parts_mut(b_ptr.offset((col as isize) * b_cs), m)
                };

                for j in 0..m {
                    // SAFETY: `a` has unit row stride and `j < m`.
                    let a_col = unsafe {
                        core::slice::from_raw_parts(a_ptr.offset((j as isize) * a_cs), m)
                    };

                    if diag == Diag::NonUnit {
                        let inv_d = inv_cache
                            .get(j)
                            .copied()
                            .unwrap_or_else(|| safe_inv_diag(a_col[j]));
                        x[j] = div_with_cached_inv(x[j], a_col[j], inv_d)?;
                    } else if !x[j].is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    let xj = x[j];

                    if xj == T::ZERO {
                        continue;
                    }

                    let neg_xj = -xj;
                    let src = &a_col[j + 1..m];
                    let dst = &mut x[j + 1..m];

                    if src.len() >= 16 {
                        let _ = crate::panel::axpy_contiguous(neg_xj, src, dst);
                    } else {
                        for (out, &v) in dst.iter_mut().zip(src) {
                            *out = Arithmetic::mul_add(neg_xj, v, *out);
                        }
                    }
                }
            }
        }
        (Side::Upper, ConjTrans::NoTrans) => {
            for col in 0..n {
                // SAFETY: `b` has unit row stride and `col < n` grants exclusive access to column `col`.
                let x = unsafe {
                    core::slice::from_raw_parts_mut(b_ptr.offset((col as isize) * b_cs), m)
                };

                for j in (0..m).rev() {
                    // SAFETY: `a` has unit row stride and `j < m`.
                    let a_col = unsafe {
                        core::slice::from_raw_parts(a_ptr.offset((j as isize) * a_cs), m)
                    };

                    if diag == Diag::NonUnit {
                        let inv_d = inv_cache
                            .get(j)
                            .copied()
                            .unwrap_or_else(|| safe_inv_diag(a_col[j]));
                        x[j] = div_with_cached_inv(x[j], a_col[j], inv_d)?;
                    } else if !x[j].is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    let xj = x[j];

                    if xj == T::ZERO {
                        continue;
                    }

                    let neg_xj = -xj;
                    let _ = crate::panel::axpy_contiguous(neg_xj, &a_col[..j], &mut x[..j]);
                }
            }
        }
        (Side::Upper, ConjTrans::Trans | ConjTrans::ConjTrans) => {
            let conj = trans == ConjTrans::ConjTrans;

            for col in 0..n {
                // SAFETY: `b` has unit row stride and `col < n` grants exclusive access to column `col`.
                let x = unsafe {
                    core::slice::from_raw_parts_mut(b_ptr.offset((col as isize) * b_cs), m)
                };

                for j in 0..m {
                    // SAFETY: `a` has unit row stride and `j < m`.
                    let a_col = unsafe {
                        core::slice::from_raw_parts(a_ptr.offset((j as isize) * a_cs), m)
                    };
                    let mut sum = x[j];

                    if conj {
                        for (&a_ij, &xi) in a_col[..j].iter().zip(&x[..j]) {
                            sum = Arithmetic::mul_add(-a_ij.conj(), xi, sum);
                        }
                    } else {
                        for (&a_ij, &xi) in a_col[..j].iter().zip(&x[..j]) {
                            sum = Arithmetic::mul_add(-a_ij, xi, sum);
                        }
                    }

                    if diag == Diag::NonUnit {
                        let d = if conj { a_col[j].conj() } else { a_col[j] };
                        let inv_d = inv_cache
                            .get(j)
                            .copied()
                            .unwrap_or_else(|| safe_inv_diag(d));
                        x[j] = div_with_cached_inv(sum, d, inv_d)?;
                    } else {
                        if !sum.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        x[j] = sum;
                    }
                }
            }
        }
        (Side::Lower, ConjTrans::Trans | ConjTrans::ConjTrans) => {
            let conj = trans == ConjTrans::ConjTrans;

            for col in 0..n {
                // SAFETY: `b` has unit row stride and `col < n` grants exclusive access to column `col`.
                let x = unsafe {
                    core::slice::from_raw_parts_mut(b_ptr.offset((col as isize) * b_cs), m)
                };

                for j in (0..m).rev() {
                    // SAFETY: `a` has unit row stride and `j < m`.
                    let a_col = unsafe {
                        core::slice::from_raw_parts(a_ptr.offset((j as isize) * a_cs), m)
                    };
                    let mut sum = x[j];

                    if conj {
                        for (&a_ij, &xi) in a_col[j + 1..m].iter().zip(&x[j + 1..m]) {
                            sum = Arithmetic::mul_add(-a_ij.conj(), xi, sum);
                        }
                    } else {
                        for (&a_ij, &xi) in a_col[j + 1..m].iter().zip(&x[j + 1..m]) {
                            sum = Arithmetic::mul_add(-a_ij, xi, sum);
                        }
                    }

                    if diag == Diag::NonUnit {
                        let d = if conj { a_col[j].conj() } else { a_col[j] };
                        let inv_d = inv_cache
                            .get(j)
                            .copied()
                            .unwrap_or_else(|| safe_inv_diag(d));
                        x[j] = div_with_cached_inv(sum, d, inv_d)?;
                    } else {
                        if !sum.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        x[j] = sum;
                    }
                }
            }
        }
    }

    Ok(())
}

/// Fast column-major stride-1 `OpSide::Right` unblocked `TRSM` (`a.row_stride() == 1` and
/// `b.row_stride() == 1`): scales contiguous columns of `B` via pre-cached reciprocals and updates
/// columns via 4-way unrolled left-looking sweeps with zero `Layout::slice` / `Layout::split` calls.
fn trsm_unblocked_right_col_major<T: KernelScalar>(
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    a: MatrixView<'_, T>,
    mut b: MatrixViewMut<'_, T>,
) -> Result<(), SolveError> {
    let (m, n) = b.shape();
    let a_ptr = a.as_ptr();
    let a_cs = a.strides().1;
    let b_ptr = b.as_mut_ptr();
    let b_cs = b.strides().1;
    debug_assert!(a.layout().row_stride() == 1 && b.layout().row_stride() == 1);
    debug_assert!(b_cs.unsigned_abs() >= m);

    let mut inv_stack = [T::ZERO; INV_STACK_CAP];
    let inv_cache: &mut [T] = if diag == Diag::NonUnit && n <= INV_STACK_CAP {
        &mut inv_stack[..n]
    } else {
        &mut []
    };

    if diag == Diag::NonUnit {
        for j in 0..n {
            // SAFETY: `a` has unit row stride and `j < n`.
            let raw_d = unsafe { *a_ptr.offset((j as isize) * a_cs + (j as isize)) };
            let d = apply_conj(raw_d, trans);

            if !d.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if d == T::ZERO {
                return Err(SolveError::singular(j));
            }

            if let Some(slot) = inv_cache.get_mut(j) {
                *slot = safe_inv_diag(d);
            }
        }
    }

    let forward = matches!(
        (side, trans),
        (Side::Upper, ConjTrans::NoTrans) | (Side::Lower, ConjTrans::Trans | ConjTrans::ConjTrans)
    );
    let transposed = !matches!(trans, ConjTrans::NoTrans);

    if forward {
        for j in 0..n {
            // SAFETY: `|b_cs| >= m` guarantees column `j` is disjoint from columns `0..j`.
            let col_j =
                unsafe { core::slice::from_raw_parts_mut(b_ptr.offset((j as isize) * b_cs), m) };

            let mut k = 0usize;
            while k + 4 <= j {
                // SAFETY: `k + 3 < j < n` within `a` and `b`, and `|b_cs| >= m` guarantees
                // columns `k..k+4` are strictly disjoint from `col_j`.
                let (m0, m1, m2, m3, c0, c1, c2, c3) = unsafe {
                    let (r0, c0_idx, r1, c1_idx, r2, c2_idx, r3, c3_idx) = if transposed {
                        (j, k, j, k + 1, j, k + 2, j, k + 3)
                    } else {
                        (k, j, k + 1, j, k + 2, j, k + 3, j)
                    };
                    (
                        -apply_conj(a_elem_col_major(a_ptr, a_cs, r0, c0_idx), trans),
                        -apply_conj(a_elem_col_major(a_ptr, a_cs, r1, c1_idx), trans),
                        -apply_conj(a_elem_col_major(a_ptr, a_cs, r2, c2_idx), trans),
                        -apply_conj(a_elem_col_major(a_ptr, a_cs, r3, c3_idx), trans),
                        core::slice::from_raw_parts(b_ptr.offset((k as isize) * b_cs), m),
                        core::slice::from_raw_parts(b_ptr.offset(((k + 1) as isize) * b_cs), m),
                        core::slice::from_raw_parts(b_ptr.offset(((k + 2) as isize) * b_cs), m),
                        core::slice::from_raw_parts(b_ptr.offset(((k + 3) as isize) * b_cs), m),
                    )
                };

                if m0 != T::ZERO || m1 != T::ZERO || m2 != T::ZERO || m3 != T::ZERO {
                    let mut i = 0usize;
                    while i + 4 <= m {
                        let d0 = col_j[i];
                        let d1 = col_j[i + 1];
                        let d2 = col_j[i + 2];
                        let d3 = col_j[i + 3];

                        let d0 = Arithmetic::mul_add(m0, c0[i], d0);
                        let d1 = Arithmetic::mul_add(m0, c0[i + 1], d1);
                        let d2 = Arithmetic::mul_add(m0, c0[i + 2], d2);
                        let d3 = Arithmetic::mul_add(m0, c0[i + 3], d3);

                        let d0 = Arithmetic::mul_add(m1, c1[i], d0);
                        let d1 = Arithmetic::mul_add(m1, c1[i + 1], d1);
                        let d2 = Arithmetic::mul_add(m1, c1[i + 2], d2);
                        let d3 = Arithmetic::mul_add(m1, c1[i + 3], d3);

                        let d0 = Arithmetic::mul_add(m2, c2[i], d0);
                        let d1 = Arithmetic::mul_add(m2, c2[i + 1], d1);
                        let d2 = Arithmetic::mul_add(m2, c2[i + 2], d2);
                        let d3 = Arithmetic::mul_add(m2, c2[i + 3], d3);

                        col_j[i] = Arithmetic::mul_add(m3, c3[i], d0);
                        col_j[i + 1] = Arithmetic::mul_add(m3, c3[i + 1], d1);
                        col_j[i + 2] = Arithmetic::mul_add(m3, c3[i + 2], d2);
                        col_j[i + 3] = Arithmetic::mul_add(m3, c3[i + 3], d3);

                        i += 4;
                    }

                    while i < m {
                        let s0 = Arithmetic::mul_add(m0, c0[i], col_j[i]);
                        let s1 = Arithmetic::mul_add(m1, c1[i], s0);
                        let s2 = Arithmetic::mul_add(m2, c2[i], s1);
                        col_j[i] = Arithmetic::mul_add(m3, c3[i], s2);
                        i += 1;
                    }
                }

                k += 4;
            }

            while k < j {
                // SAFETY: `k < j < n` within `a` and `b`, disjoint from `col_j`.
                let mult = unsafe {
                    let raw = if transposed {
                        a_elem_col_major(a_ptr, a_cs, j, k)
                    } else {
                        a_elem_col_major(a_ptr, a_cs, k, j)
                    };
                    apply_conj(raw, trans)
                };

                if mult != T::ZERO {
                    // SAFETY: `k < j`, disjoint from `col_j`.
                    let ck = unsafe {
                        core::slice::from_raw_parts(b_ptr.offset((k as isize) * b_cs), m)
                    };
                    let neg_m = -mult;

                    if m >= 16 {
                        let _ = crate::panel::axpy_contiguous(neg_m, ck, col_j);
                    } else {
                        for (out, &v) in col_j.iter_mut().zip(ck) {
                            *out = Arithmetic::mul_add(neg_m, v, *out);
                        }
                    }
                }

                k += 1;
            }

            if diag == Diag::NonUnit {
                // SAFETY: `j < n`.
                let d = apply_conj(unsafe { a_elem_col_major(a_ptr, a_cs, j, j) }, trans);
                let inv_d = inv_cache
                    .get(j)
                    .copied()
                    .unwrap_or_else(|| safe_inv_diag(d));
                scale_slice_div_cached(col_j, d, inv_d)?;
            } else {
                for &v in col_j.iter() {
                    if !v.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                }
            }
        }
    } else {
        for j in (0..n).rev() {
            // SAFETY: `|b_cs| >= m` guarantees column `j` is disjoint from columns `j+1..n`.
            let col_j =
                unsafe { core::slice::from_raw_parts_mut(b_ptr.offset((j as isize) * b_cs), m) };

            let mut k = j + 1;
            while k + 4 <= n {
                // SAFETY: `j < k <= k + 3 < n`, disjoint from `col_j`.
                let (m0, m1, m2, m3, c0, c1, c2, c3) = unsafe {
                    let (r0, c0_idx, r1, c1_idx, r2, c2_idx, r3, c3_idx) = if transposed {
                        (j, k, j, k + 1, j, k + 2, j, k + 3)
                    } else {
                        (k, j, k + 1, j, k + 2, j, k + 3, j)
                    };
                    (
                        -apply_conj(a_elem_col_major(a_ptr, a_cs, r0, c0_idx), trans),
                        -apply_conj(a_elem_col_major(a_ptr, a_cs, r1, c1_idx), trans),
                        -apply_conj(a_elem_col_major(a_ptr, a_cs, r2, c2_idx), trans),
                        -apply_conj(a_elem_col_major(a_ptr, a_cs, r3, c3_idx), trans),
                        core::slice::from_raw_parts(b_ptr.offset((k as isize) * b_cs), m),
                        core::slice::from_raw_parts(b_ptr.offset(((k + 1) as isize) * b_cs), m),
                        core::slice::from_raw_parts(b_ptr.offset(((k + 2) as isize) * b_cs), m),
                        core::slice::from_raw_parts(b_ptr.offset(((k + 3) as isize) * b_cs), m),
                    )
                };

                if m0 != T::ZERO || m1 != T::ZERO || m2 != T::ZERO || m3 != T::ZERO {
                    let mut i = 0usize;
                    while i + 4 <= m {
                        let d0 = col_j[i];
                        let d1 = col_j[i + 1];
                        let d2 = col_j[i + 2];
                        let d3 = col_j[i + 3];

                        let d0 = Arithmetic::mul_add(m0, c0[i], d0);
                        let d1 = Arithmetic::mul_add(m0, c0[i + 1], d1);
                        let d2 = Arithmetic::mul_add(m0, c0[i + 2], d2);
                        let d3 = Arithmetic::mul_add(m0, c0[i + 3], d3);

                        let d0 = Arithmetic::mul_add(m1, c1[i], d0);
                        let d1 = Arithmetic::mul_add(m1, c1[i + 1], d1);
                        let d2 = Arithmetic::mul_add(m1, c1[i + 2], d2);
                        let d3 = Arithmetic::mul_add(m1, c1[i + 3], d3);

                        let d0 = Arithmetic::mul_add(m2, c2[i], d0);
                        let d1 = Arithmetic::mul_add(m2, c2[i + 1], d1);
                        let d2 = Arithmetic::mul_add(m2, c2[i + 2], d2);
                        let d3 = Arithmetic::mul_add(m2, c2[i + 3], d3);

                        col_j[i] = Arithmetic::mul_add(m3, c3[i], d0);
                        col_j[i + 1] = Arithmetic::mul_add(m3, c3[i + 1], d1);
                        col_j[i + 2] = Arithmetic::mul_add(m3, c3[i + 2], d2);
                        col_j[i + 3] = Arithmetic::mul_add(m3, c3[i + 3], d3);

                        i += 4;
                    }

                    while i < m {
                        let s0 = Arithmetic::mul_add(m0, c0[i], col_j[i]);
                        let s1 = Arithmetic::mul_add(m1, c1[i], s0);
                        let s2 = Arithmetic::mul_add(m2, c2[i], s1);
                        col_j[i] = Arithmetic::mul_add(m3, c3[i], s2);
                        i += 1;
                    }
                }

                k += 4;
            }

            while k < n {
                // SAFETY: `j < k < n`, disjoint from `col_j`.
                let mult = unsafe {
                    let raw = if transposed {
                        a_elem_col_major(a_ptr, a_cs, j, k)
                    } else {
                        a_elem_col_major(a_ptr, a_cs, k, j)
                    };
                    apply_conj(raw, trans)
                };

                if mult != T::ZERO {
                    // SAFETY: `j < k < n`, disjoint from `col_j`.
                    let ck = unsafe {
                        core::slice::from_raw_parts(b_ptr.offset((k as isize) * b_cs), m)
                    };
                    let neg_m = -mult;

                    if m >= 16 {
                        let _ = crate::panel::axpy_contiguous(neg_m, ck, col_j);
                    } else {
                        for (out, &v) in col_j.iter_mut().zip(ck) {
                            *out = Arithmetic::mul_add(neg_m, v, *out);
                        }
                    }
                }

                k += 1;
            }

            if diag == Diag::NonUnit {
                // SAFETY: `j < n`.
                let d = apply_conj(unsafe { a_elem_col_major(a_ptr, a_cs, j, j) }, trans);
                let inv_d = inv_cache
                    .get(j)
                    .copied()
                    .unwrap_or_else(|| safe_inv_diag(d));
                scale_slice_div_cached(col_j, d, inv_d)?;
            } else {
                for &v in col_j.iter() {
                    if !v.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                }
            }
        }
    }

    Ok(())
}

/// Unblocked `TRSM` handling all 12 combinations of `(OpSide, Side, ConjTrans)` plus `Diag`.
pub(crate) fn trsm_unblocked<T: KernelScalar>(
    op_side: OpSide,
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    a: MatrixView<'_, T>,
    mut b: MatrixViewMut<'_, T>,
) -> Result<(), SolveError> {
    let (m, n) = b.shape();

    if m == 0 || n == 0 {
        return Ok(());
    }

    if a.layout().row_stride() == 1 && b.layout().row_stride() == 1 {
        match op_side {
            OpSide::Left => return trsm_unblocked_left_col_major(side, diag, trans, a, b),
            OpSide::Right if b.strides().1.unsigned_abs() >= m => {
                return trsm_unblocked_right_col_major(side, diag, trans, a, b);
            }
            OpSide::Right => {}
        }
    }

    match op_side {
        OpSide::Left => {
            let forward = matches!(
                (side, trans),
                (Side::Lower, ConjTrans::NoTrans)
                    | (Side::Upper, ConjTrans::Trans | ConjTrans::ConjTrans)
            );
            let transposed = !matches!(trans, ConjTrans::NoTrans);

            if forward {
                for i in 0..m {
                    if diag == Diag::NonUnit {
                        let d = apply_conj(a[(i, i)], trans);

                        if !d.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        if d == T::ZERO {
                            return Err(SolveError::singular(i));
                        }

                        scale_row_div(b.reborrow(), i, d)?;
                    } else {
                        check_row_finite(b.as_view(), i)?;
                    }

                    for r in (i + 1)..m {
                        let raw = if transposed { a[(i, r)] } else { a[(r, i)] };
                        let mult = apply_conj(raw, trans);

                        if mult == T::ZERO {
                            continue;
                        }

                        row_axpy_sub_unchecked(b.reborrow(), r, i, mult)?;
                    }
                }
            } else {
                for i in (0..m).rev() {
                    if diag == Diag::NonUnit {
                        let d = apply_conj(a[(i, i)], trans);

                        if !d.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        if d == T::ZERO {
                            return Err(SolveError::singular(i));
                        }

                        scale_row_div(b.reborrow(), i, d)?;
                    } else {
                        check_row_finite(b.as_view(), i)?;
                    }

                    for r in 0..i {
                        let raw = if transposed { a[(i, r)] } else { a[(r, i)] };
                        let mult = apply_conj(raw, trans);

                        if mult == T::ZERO {
                            continue;
                        }

                        row_axpy_sub_unchecked(b.reborrow(), r, i, mult)?;
                    }
                }
            }
        }
        OpSide::Right => {
            let forward = matches!(
                (side, trans),
                (Side::Upper, ConjTrans::NoTrans)
                    | (Side::Lower, ConjTrans::Trans | ConjTrans::ConjTrans)
            );
            let transposed = !matches!(trans, ConjTrans::NoTrans);

            if forward {
                for j in 0..n {
                    if diag == Diag::NonUnit {
                        let d = apply_conj(a[(j, j)], trans);

                        if !d.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        if d == T::ZERO {
                            return Err(SolveError::singular(j));
                        }

                        scale_col_div(b.reborrow(), j, d)?;
                    } else {
                        check_col_finite(b.as_view(), j)?;
                    }

                    for c in (j + 1)..n {
                        let raw = if transposed { a[(c, j)] } else { a[(j, c)] };
                        let mult = apply_conj(raw, trans);

                        if mult == T::ZERO {
                            continue;
                        }

                        col_axpy_sub_unchecked(b.reborrow(), c, j, mult)?;
                    }
                }
            } else {
                for j in (0..n).rev() {
                    if diag == Diag::NonUnit {
                        let d = apply_conj(a[(j, j)], trans);

                        if !d.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        if d == T::ZERO {
                            return Err(SolveError::singular(j));
                        }

                        scale_col_div(b.reborrow(), j, d)?;
                    } else {
                        check_col_finite(b.as_view(), j)?;
                    }

                    for c in 0..j {
                        let raw = if transposed { a[(c, j)] } else { a[(j, c)] };
                        let mult = apply_conj(raw, trans);

                        if mult == T::ZERO {
                            continue;
                        }

                        col_axpy_sub_unchecked(b.reborrow(), c, j, mult)?;
                    }
                }
            }
        }
    }

    Ok(())
}

#[inline]
fn check_row_finite<T: KernelScalar>(b: MatrixView<'_, T>, row: usize) -> Result<(), SolveError> {
    let r = b.row(row).expect("checked row");

    if let Some(slice) = r.as_slice() {
        for &v in slice {
            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }
        }
    } else {
        for &v in r.iter() {
            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }
        }
    }

    Ok(())
}

#[inline]
fn check_col_finite<T: KernelScalar>(b: MatrixView<'_, T>, col: usize) -> Result<(), SolveError> {
    let c = b.column(col).expect("checked col");

    if let Some(slice) = c.as_slice() {
        for &v in slice {
            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }
        }
    } else {
        for &v in c.iter() {
            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }
        }
    }

    Ok(())
}

#[inline]
fn scale_row_div<T: KernelScalar>(
    mut b: MatrixViewMut<'_, T>,
    row: usize,
    d: T,
) -> Result<(), SolveError> {
    let inv_d = safe_inv_diag(d);
    let mut r = b.row_mut(row).expect("checked row");

    if let Some(slice) = r.as_mut_slice() {
        for v in slice.iter_mut() {
            *v = div_with_cached_inv(*v, d, inv_d)?;
        }
    } else {
        for v in r.iter_mut() {
            *v = div_with_cached_inv(*v, d, inv_d)?;
        }
    }

    Ok(())
}

#[inline]
fn scale_col_div<T: KernelScalar>(
    mut b: MatrixViewMut<'_, T>,
    col: usize,
    d: T,
) -> Result<(), SolveError> {
    let inv_d = safe_inv_diag(d);
    let mut c = b.column_mut(col).expect("checked col");

    if let Some(slice) = c.as_mut_slice() {
        for v in slice.iter_mut() {
            *v = div_with_cached_inv(*v, d, inv_d)?;
        }
    } else {
        for v in c.iter_mut() {
            *v = div_with_cached_inv(*v, d, inv_d)?;
        }
    }

    Ok(())
}

/// `B[dst_row, :] -= mult * B[src_row, :]` with contiguous-slice fast path.
#[inline]
fn row_axpy_sub_unchecked<T: KernelScalar>(
    b: MatrixViewMut<'_, T>,
    dst_row: usize,
    src_row: usize,
    mult: T,
) -> Result<(), SolveError> {
    let neg_mult = -mult;

    if dst_row > src_row {
        let (top, mut bot) = b.split_at_rows(dst_row).expect("valid split");
        let src = top.as_view().row(src_row).expect("src row");
        let mut dst = bot.row_mut(0).expect("dst row");
        crate::axpy(neg_mult, src, dst.reborrow())?;
    } else {
        let (mut top, bot) = b.split_at_rows(src_row).expect("valid split");
        let src = bot.as_view().row(0).expect("src row");
        let mut dst = top.row_mut(dst_row).expect("dst row");
        crate::axpy(neg_mult, src, dst.reborrow())?;
    }

    Ok(())
}

/// `B[:, dst_col] -= mult * B[:, src_col]` with contiguous-slice fast path.
#[inline]
fn col_axpy_sub_unchecked<T: KernelScalar>(
    b: MatrixViewMut<'_, T>,
    dst_col: usize,
    src_col: usize,
    mult: T,
) -> Result<(), SolveError> {
    let neg_mult = -mult;

    if dst_col > src_col {
        let (left, mut right) = b.split_at_columns(dst_col).expect("valid split");
        let src = left.as_view().column(src_col).expect("src col");
        let mut dst = right.column_mut(0).expect("dst col");
        crate::axpy(neg_mult, src, dst.reborrow())?;
    } else {
        let (mut left, right) = b.split_at_columns(src_col).expect("valid split");
        let src = right.as_view().column(0).expect("src col");
        let mut dst = left.column_mut(dst_col).expect("dst col");
        crate::axpy(neg_mult, src, dst.reborrow())?;
    }

    Ok(())
}
