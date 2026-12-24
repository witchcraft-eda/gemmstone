//! Triangular matrix solve (`TRSM`) on strided `MatrixView`/`MatrixViewMut`.
//!
//! Supports `OpSide::{Left, Right}`, `Side::{Lower, Upper}`, `Diag::{NonUnit, Unit}`,
//! and `ConjTrans::{NoTrans, Trans, ConjTrans}` with unit-stride specializations and
//! recursive blocking backed by `crate::gemm`.
use crate::{Accum, Conj, gemm_conj, gemm_scratch_req};
use gemmstone_core::checked_div_field;
use gemmstone_core::{ConjTrans, Diag, OpSide, Side, SolveError};
use gemmstone_core::{Executor, KernelScalar, MatrixView, MatrixViewMut, MemStack, StackReq};

const TRSM_BLOCK: usize = 64;

/// Scratch memory required for [`trsm`].
pub fn trsm_scratch_req<T: KernelScalar>(
    op_side: OpSide,
    m: usize,
    n: usize,
    exec: Executor<'_>,
) -> StackReq {
    let k = match op_side {
        OpSide::Left => m,
        OpSide::Right => n,
    };
    if k <= TRSM_BLOCK || m == 0 || n == 0 {
        return StackReq::EMPTY;
    }
    let mut req = StackReq::EMPTY;
    let mut cur = k;
    while cur > TRSM_BLOCK {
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

/// Solve `op(A) * X = B` (`OpSide::Left`) or `X * op(A) = B` (`OpSide::Right`) in place in `b`.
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
    if diag == Diag::NonUnit {
        for i in 0..k {
            if a[(i, i)] == T::ZERO {
                return Err(SolveError::singular(i));
            }
        }
    }
    for j in 0..n {
        for i in 0..m {
            if !b[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }
    // Validate only the referenced triangle of `a` (preserving packed LU/Cholesky storage
    // in the opposite triangle and skipping the diagonal when `Diag::Unit`).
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

    if k <= TRSM_BLOCK {
        return trsm_unblocked(op_side, side, diag, trans, a, b);
    }

    let req = trsm_scratch_req::<T>(op_side, m, n, exec);
    if !stack.can_hold(req) {
        return trsm_unblocked(op_side, side, diag, trans, a, b);
    }

    let policy = exec.kernel_thresholds();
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
                trsm_blocked(op_side, side, diag, trans, a, head, exec, stack)?;
                rem = tail;
            }
            if rem.ncols() > 0 {
                trsm_blocked(op_side, side, diag, trans, a, rem, exec, stack)?;
            }
            return Ok(());
        }
        return trsm_blocked(op_side, side, diag, trans, a, b, exec, stack);
    }

    trsm_blocked(op_side, side, diag, trans, a, b, exec, stack)
}

#[allow(clippy::too_many_arguments)]
fn trsm_blocked<T: KernelScalar>(
    op_side: OpSide,
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    a: MatrixView<'_, T>,
    b: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let k = a.nrows();
    if k <= TRSM_BLOCK {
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
                trsm_blocked(op_side, side, diag, trans, a00, b0.reborrow(), exec, stack)?;
                let off = match trans {
                    ConjTrans::NoTrans => a10,
                    ConjTrans::Trans | ConjTrans::ConjTrans => a01.transpose(),
                };
                gemm_sub_left(
                    off,
                    trans == ConjTrans::ConjTrans,
                    b0.as_view(),
                    b1.reborrow(),
                    exec,
                    stack,
                )?;
                trsm_blocked(op_side, side, diag, trans, a11, b1, exec, stack)?;
            } else {
                // Solve A11_op * X1 = B1, update B0 -= A01_op * X1, solve A00_op * X0 = B0.
                trsm_blocked(op_side, side, diag, trans, a11, b1.reborrow(), exec, stack)?;
                let off = match trans {
                    ConjTrans::NoTrans => a01,
                    ConjTrans::Trans | ConjTrans::ConjTrans => a10.transpose(),
                };
                gemm_sub_left(
                    off,
                    trans == ConjTrans::ConjTrans,
                    b1.as_view(),
                    b0.reborrow(),
                    exec,
                    stack,
                )?;
                trsm_blocked(op_side, side, diag, trans, a00, b0, exec, stack)?;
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
                trsm_blocked(op_side, side, diag, trans, a00, b0.reborrow(), exec, stack)?;
                let off = match trans {
                    ConjTrans::NoTrans => a01,
                    ConjTrans::Trans | ConjTrans::ConjTrans => a10.transpose(),
                };
                gemm_sub_right(
                    b0.as_view(),
                    off,
                    trans == ConjTrans::ConjTrans,
                    b1.reborrow(),
                    exec,
                    stack,
                )?;
                trsm_blocked(op_side, side, diag, trans, a11, b1, exec, stack)?;
            } else {
                // Solve X1 * A11_op = B1, update B0 -= X1 * A10_op, solve X0 * A00_op = B0.
                trsm_blocked(op_side, side, diag, trans, a11, b1.reborrow(), exec, stack)?;
                let off = match trans {
                    ConjTrans::NoTrans => a10,
                    ConjTrans::Trans | ConjTrans::ConjTrans => a01.transpose(),
                };
                gemm_sub_right(
                    b1.as_view(),
                    off,
                    trans == ConjTrans::ConjTrans,
                    b0.reborrow(),
                    exec,
                    stack,
                )?;
                trsm_blocked(op_side, side, diag, trans, a00, b0, exec, stack)?;
            }
        }
    }

    Ok(())
}

#[inline]
fn check_finite_matrix<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<(), SolveError> {
    let (m, n) = mat.shape();
    for i in 0..m {
        for j in 0..n {
            if !mat[(i, j)].is_finite() {
                return Err(SolveError::OutOfRange);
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
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let conj_l = if conj_lhs { Conj::Yes } else { Conj::No };
    gemm_conj(
        lhs,
        conj_l,
        rhs,
        Conj::No,
        dst.reborrow(),
        Accum::Add,
        -T::ONE,
        exec,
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
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let conj_r = if conj_rhs { Conj::Yes } else { Conj::No };
    gemm_conj(
        lhs,
        Conj::No,
        rhs,
        conj_r,
        dst.reborrow(),
        Accum::Add,
        -T::ONE,
        exec,
        stack,
    )?;
    check_finite_matrix(dst.as_view())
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
                    }
                    for r in (i + 1)..m {
                        let raw = if transposed { a[(i, r)] } else { a[(r, i)] };
                        let mult = apply_conj(raw, trans);
                        if mult == T::ZERO {
                            continue;
                        }
                        row_axpy_sub(b.reborrow(), r, i, mult)?;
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
                    }
                    for r in 0..i {
                        let raw = if transposed { a[(i, r)] } else { a[(r, i)] };
                        let mult = apply_conj(raw, trans);
                        if mult == T::ZERO {
                            continue;
                        }
                        row_axpy_sub(b.reborrow(), r, i, mult)?;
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
                    }
                    for c in (j + 1)..n {
                        let raw = if transposed { a[(c, j)] } else { a[(j, c)] };
                        let mult = apply_conj(raw, trans);
                        if mult == T::ZERO {
                            continue;
                        }
                        col_axpy_sub(b.reborrow(), c, j, mult)?;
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
                    }
                    for c in 0..j {
                        let raw = if transposed { a[(c, j)] } else { a[(j, c)] };
                        let mult = apply_conj(raw, trans);
                        if mult == T::ZERO {
                            continue;
                        }
                        col_axpy_sub(b.reborrow(), c, j, mult)?;
                    }
                }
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
    let mut r = b.row_mut(row).expect("checked row");
    if let Some(slice) = r.as_mut_slice() {
        for v in slice.iter_mut() {
            *v = checked_div_field(*v, d)?;
        }
    } else {
        for v in r.iter_mut() {
            *v = checked_div_field(*v, d)?;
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
    let mut c = b.column_mut(col).expect("checked col");
    if let Some(slice) = c.as_mut_slice() {
        for v in slice.iter_mut() {
            *v = checked_div_field(*v, d)?;
        }
    } else {
        for v in c.iter_mut() {
            *v = checked_div_field(*v, d)?;
        }
    }
    Ok(())
}

/// `B[dst_row, :] -= mult * B[src_row, :]` with contiguous-slice fast path.
#[inline]
fn row_axpy_sub<T: KernelScalar>(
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
        axpy_vecs(src, dst.reborrow(), neg_mult)?;
    } else {
        let (mut top, bot) = b.split_at_rows(src_row).expect("valid split");
        let src = bot.as_view().row(0).expect("src row");
        let mut dst = top.row_mut(dst_row).expect("dst row");
        axpy_vecs(src, dst.reborrow(), neg_mult)?;
    }
    Ok(())
}

/// `B[:, dst_col] -= mult * B[:, src_col]` with contiguous-slice fast path.
#[inline]
fn col_axpy_sub<T: KernelScalar>(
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
        axpy_vecs(src, dst.reborrow(), neg_mult)?;
    } else {
        let (mut left, right) = b.split_at_columns(src_col).expect("valid split");
        let src = right.as_view().column(0).expect("src col");
        let mut dst = left.column_mut(dst_col).expect("dst col");
        axpy_vecs(src, dst.reborrow(), neg_mult)?;
    }
    Ok(())
}

#[inline]
fn axpy_vecs<T: KernelScalar>(
    src: gemmstone_core::VectorView<'_, T>,
    mut dst: gemmstone_core::VectorViewMut<'_, T>,
    factor: T,
) -> Result<(), SolveError> {
    crate::axpy(factor, src, dst.reborrow())?;
    if dst.as_view().iter().any(|v| !v.is_finite()) {
        return Err(SolveError::OutOfRange);
    }
    Ok(())
}
