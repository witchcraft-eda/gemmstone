//! Allocation-free sparse matrix-vector (`SpMV`) and sparse-dense matrix (`SpMM`) products
//! supporting CSC & CSR, `ConjTrans::{NoTrans, Trans, ConjTrans}`, `Accum::{Replace, Add}`, and `alpha`.
use crate::compressed::{CompressedView, Major};
use crate::index::SparseIndex;
use gemmstone_core::Float;
use gemmstone_core::SolveError;
use gemmstone_core::{
    Complex, KernelReal, KernelScalar, MatrixView, MatrixViewMut, ProductAccumulator, VectorView,
    VectorViewMut,
};
use gemmstone_core::{ConjTrans, Executor, MemStack, StackReq};
use gemmstone_kernels::Accum;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

/// Minimum CSR nonzeros to engage multi-lane parallel row SpMV.
const PARALLEL_SPMV_MIN_NNZ: usize = 16_384;
/// Minimum CSR rows to engage multi-lane parallel row SpMV.
const PARALLEL_SPMV_MIN_ROWS: usize = 256;

#[inline(always)]
fn apply_conj<T: KernelScalar>(x: T, conj: bool) -> T {
    if conj { x.conj() } else { x }
}

#[inline]
fn oriented<A, I: SparseIndex>(
    a: CompressedView<'_, A, I>,
    trans: ConjTrans,
) -> CompressedView<'_, A, I> {
    match trans {
        ConjTrans::NoTrans => a,
        ConjTrans::Trans | ConjTrans::ConjTrans => a.transpose(),
    }
}

use gemmstone_core::product::{add_entry, extended_row, finish_row, needs_extended};

fn extended_spmv<A: KernelScalar, T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, A, I>,
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
    alpha: T,
    exec: Executor<'_>,
    lift: impl Fn(A) -> T,
) -> Result<(), SolveError> {
    match a.major() {
        Major::Row => {
            for r in 0..a.nrows() {
                if r % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let (cols, vals) = a.lane(r);
                let entries = cols
                    .iter()
                    .zip(vals)
                    .map(|(&c, &v)| (lift(v), x[c.to_usize()]));
                y[r] += extended_row(alpha, entries);
            }
        }
        Major::Col => {
            // Each column scatters into many rows. Keep a bounded block of
            // independent sums on the stack, preserving the original y for
            // Add and visiting all rows (including empty ones) at completion.
            const BLOCK: usize = 128;
            for start in (0..a.nrows()).step_by(BLOCK) {
                exec.check_cancelled()?;
                let count = (a.nrows() - start).min(BLOCK);
                let mut sums: [_; BLOCK] = std::array::from_fn(|_| ProductAccumulator::new());
                for c in 0..a.ncols() {
                    let (rows, vals) = a.lane(c);
                    let first = rows.partition_point(|r| r.to_usize() < start);
                    for (&r, &v) in rows[first..].iter().zip(&vals[first..]) {
                        let index = r.to_usize() - start;
                        if index >= count {
                            break;
                        }
                        add_entry(&mut sums[index], alpha, lift(v), x[c]);
                    }
                }
                for (i, sum) in sums.into_iter().take(count).enumerate() {
                    y[start + i] += finish_row(sum, alpha);
                }
            }
        }
    }
    Ok(())
}

/// Compute `y = alpha * op(A) * x` (`Accum::Replace`) or `y += alpha * op(A) * x` (`Accum::Add`).
///
/// Both storage orders ignore all operands when alpha is zero. Otherwise
/// only stored entries participate, including explicit zeros. A NaN in alpha
/// propagates to all rows. Infinite alpha multiplies the completed row dot,
/// so empty rows contribute NaN even in add mode. When scaling a factor by
/// alpha could exceed the normal range, the product uses extended-range
/// accumulation. The CSC fallback scans columns once per block of 128 rows
/// to bound stack usage. CSR can accumulate each row independently.
pub fn spmv<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    trans: ConjTrans,
    x: VectorView<'_, T>,
    y: VectorViewMut<'_, T>,
    accum: Accum,
    alpha: T,
) -> Result<(), SolveError> {
    spmv_with_executor(a, trans, x, y, accum, alpha, Executor::Seq)
}

/// Compute `y = alpha * op(A) * x` (`Accum::Replace`) or `y += alpha * op(A) * x` (`Accum::Add`)
/// using the supplied [`Executor`] for cooperative cancellation and deterministic multi-lane
/// row-major (`CSR`, or transposed `CSC`) parallel SpMV.
pub fn spmv_with_executor<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    trans: ConjTrans,
    x: VectorView<'_, T>,
    y: VectorViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let conj = trans == ConjTrans::ConjTrans;
    spmv_impl(
        oriented(a, trans),
        x,
        y,
        accum,
        alpha,
        exec,
        |v| apply_conj(v, conj),
        |v, x, y| gemmstone_core::Arithmetic::mul_add(apply_conj(v, conj), x, y),
    )
}

/// Compute `y = alpha * op(A) * x` (`Accum::Replace`) or `y += alpha * op(A) * x` (`Accum::Add`)
/// for a **real** sparse matrix `A` and **complex** vectors `x`, `y` without converting `A` to complex.
/// Uses the zero and non-finite alpha rules of [`spmv`].
pub fn spmv_real_complex<R: KernelReal + gemmstone_core::Coordinate, I: SparseIndex>(
    a: CompressedView<'_, R, I>,
    trans: ConjTrans,
    x: VectorView<'_, Complex<R>>,
    y: VectorViewMut<'_, Complex<R>>,
    accum: Accum,
    alpha: Complex<R>,
) -> Result<(), SolveError> {
    spmv_real_complex_with_executor(a, trans, x, y, accum, alpha, Executor::Seq)
}

/// Executor-aware version of [`spmv_real_complex`] supporting cooperative cancellation and
/// parallel row-major execution.
pub fn spmv_real_complex_with_executor<
    R: KernelReal + gemmstone_core::Coordinate,
    I: SparseIndex,
>(
    a: CompressedView<'_, R, I>,
    trans: ConjTrans,
    x: VectorView<'_, Complex<R>>,
    y: VectorViewMut<'_, Complex<R>>,
    accum: Accum,
    alpha: Complex<R>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    spmv_impl(
        oriented(a, trans),
        x,
        y,
        accum,
        alpha,
        exec,
        |v| Complex::from_cartesian(v, R::ZERO),
        |v, x, y| {
            Complex::from_cartesian(
                gemmstone_core::Arithmetic::mul_add(v, x.re, y.re),
                gemmstone_core::Arithmetic::mul_add(v, x.im, y.im),
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn spmv_csr_parallel_chunk<
    A: KernelScalar<Real = T::Real>,
    T: KernelScalar,
    I: SparseIndex,
    F: Fn(A, T, T) -> T + Sync,
>(
    a: CompressedView<'_, A, I>,
    x: VectorView<'_, T>,
    y_chunk: &mut [T],
    row_start: usize,
    min_chunk_rows: usize,
    alpha: T,
    unit_alpha: bool,
    mul_add: &F,
    cancelled: &AtomicBool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }
    if exec.lanes() > 1 && y_chunk.len() > min_chunk_rows {
        let mid = y_chunk.len() / 2;
        let (lo, hi) = y_chunk.split_at_mut(mid);
        exec.join(
            stack,
            |e, s| {
                spmv_csr_parallel_chunk(
                    a,
                    x,
                    lo,
                    row_start,
                    min_chunk_rows,
                    alpha,
                    unit_alpha,
                    mul_add,
                    cancelled,
                    e,
                    s,
                );
            },
            |e, s| {
                spmv_csr_parallel_chunk(
                    a,
                    x,
                    hi,
                    row_start + mid,
                    min_chunk_rows,
                    alpha,
                    unit_alpha,
                    mul_add,
                    cancelled,
                    e,
                    s,
                );
            },
        );
        return;
    }
    for (off, dst) in y_chunk.iter_mut().enumerate() {
        if off % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
            cancelled.store(true, AtomicOrdering::Relaxed);
            return;
        }
        let (cols, vals) = a.lane(row_start + off);
        let mut sum = T::ZERO;
        for (&c, &v) in cols.iter().zip(vals) {
            sum = mul_add(v, x[c.to_usize()], sum);
        }
        *dst += if unit_alpha {
            sum
        } else {
            KernelScalar::mul_fast(alpha, sum)
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn spmv_impl<A: KernelScalar<Real = T::Real>, T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, A, I>,
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    lift: impl Fn(A) -> T,
    mul_add: impl Fn(A, T, T) -> T + Sync,
) -> Result<(), SolveError> {
    let (op_rows, op_cols) = a.shape();
    if x.len() != op_cols {
        return Err(SolveError::DimensionMismatch {
            expected: (op_cols, 1),
            actual: (x.len(), 1),
        });
    }
    if y.len() != op_rows {
        return Err(SolveError::DimensionMismatch {
            expected: (op_rows, 1),
            actual: (y.len(), 1),
        });
    }

    if accum == Accum::Replace {
        y.fill(T::ZERO);
    }
    if op_rows == 0 || alpha == T::ZERO {
        return Ok(());
    }
    if alpha.real().is_nan() || alpha.imag().is_nan() || a.nnz() == 0 {
        if !alpha.is_finite() {
            let nan_term = alpha * T::ZERO;
            for r in 0..op_rows {
                if r % 128 == 0 {
                    exec.check_cancelled()?;
                }
                y[r] += nan_term;
            }
        }
        return Ok(());
    }
    if needs_extended(
        alpha,
        op_cols,
        a.values().iter().copied(),
        x.iter().copied(),
    ) {
        return extended_spmv(a, x, y, alpha, exec, lift);
    }
    let unit_alpha = alpha == T::ONE;
    match a.major() {
        Major::Row => {
            if exec.lanes() > 1
                && !exec.is_in_parallel_scope()
                && a.nnz() >= PARALLEL_SPMV_MIN_NNZ
                && op_rows >= PARALLEL_SPMV_MIN_ROWS
                && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0
                && let Some(y_slice) = y.as_mut_slice()
            {
                let min_chunk_rows = (op_rows / (exec.lanes() * 4)).clamp(64, 2048);
                let cancelled = AtomicBool::new(false);
                spmv_csr_parallel_chunk(
                    a,
                    x,
                    y_slice,
                    0,
                    min_chunk_rows,
                    alpha,
                    unit_alpha,
                    &mul_add,
                    &cancelled,
                    exec,
                    MemStack::new(&mut []),
                );
                if cancelled.load(AtomicOrdering::Relaxed) {
                    return Err(SolveError::Cancelled);
                }
                return Ok(());
            }
            for r in 0..op_rows {
                if r % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let (cols, vals) = a.lane(r);
                let mut sum = T::ZERO;
                for (&c, &v) in cols.iter().zip(vals) {
                    sum = mul_add(v, x[c.to_usize()], sum);
                }
                y[r] += if unit_alpha {
                    sum
                } else {
                    KernelScalar::mul_fast(alpha, sum)
                };
            }
        }
        Major::Col => {
            for c in 0..op_cols {
                if c % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let xc = x[c];
                let scaled_x = if unit_alpha {
                    xc
                } else {
                    KernelScalar::mul_fast(alpha, xc)
                };
                let (rows, vals) = a.lane(c);
                for (&r, &v) in rows.iter().zip(vals) {
                    let row = r.to_usize();
                    y[row] = mul_add(v, scaled_x, y[row]);
                }
            }
        }
    }
    Ok(())
}

/// Compute `Y = alpha * op(A) * X` (`Accum::Replace`) or `Y += alpha * op(A) * X` (`Accum::Add`).
/// Each right-hand side uses the scaling and non-finite policy of [`spmv`].
pub fn spmm<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    trans: ConjTrans,
    x: MatrixView<'_, T>,
    y: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
) -> Result<(), SolveError> {
    spmm_with_executor(a, trans, x, y, accum, alpha, Executor::Seq)
}

/// Compute `Y = alpha * op(A) * X` (`Accum::Replace`) or `Y += alpha * op(A) * X` (`Accum::Add`)
/// using the supplied [`Executor`].
pub fn spmm_with_executor<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    trans: ConjTrans,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let effective = oriented(a, trans);
    let (op_rows, op_cols) = effective.shape();
    let nrhs = x.ncols();
    if x.nrows() != op_cols {
        return Err(SolveError::DimensionMismatch {
            expected: (op_cols, nrhs),
            actual: x.shape(),
        });
    }
    if y.shape() != (op_rows, nrhs) {
        return Err(SolveError::DimensionMismatch {
            expected: (op_rows, nrhs),
            actual: y.shape(),
        });
    }

    if op_rows == 0 || nrhs == 0 {
        return Ok(());
    }
    if alpha == T::ZERO {
        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }
        return Ok(());
    }
    if needs_extended(
        alpha,
        op_cols,
        a.values().iter().copied(),
        x.iter().copied(),
    ) {
        for j in 0..nrhs {
            spmv_with_executor(a, trans, x.column(j)?, y.column_mut(j)?, accum, alpha, exec)?;
        }
        return Ok(());
    }
    if accum == Accum::Replace {
        y.fill(T::ZERO);
    }
    if op_cols == 0 || a.nnz() == 0 {
        return Ok(());
    }

    let y_layout = y.layout();
    let col_major_y =
        nrhs > 1 && y_layout.row_stride().unsigned_abs() < y_layout.col_stride().unsigned_abs();
    if col_major_y {
        // Column-major dense output: loop over RHS columns outside so each column stays contiguous.
        for j in 0..nrhs {
            spmv_with_executor(
                a,
                trans,
                x.column(j)?,
                y.column_mut(j)?,
                Accum::Add,
                alpha,
                exec,
            )?;
        }
        return Ok(());
    }

    let conj = trans == ConjTrans::ConjTrans;
    let unit_alpha = alpha == T::ONE;
    let unit_row_slices = y_layout.col_stride() == 1 && x.layout().col_stride() == 1;

    match effective.major() {
        Major::Row => {
            for r in 0..op_rows {
                if r % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let (cols, vals) = effective.lane(r);
                if unit_row_slices {
                    let mut y_row_view = y.row_mut(r)?;
                    let y_row = y_row_view.as_mut_slice().expect("cs == 1");
                    for (&c, &v) in cols.iter().zip(vals) {
                        let av = if unit_alpha {
                            apply_conj(v, conj)
                        } else {
                            KernelScalar::mul_fast(alpha, apply_conj(v, conj))
                        };
                        let x_row = x.row(c.to_usize())?.as_slice().expect("cs == 1");
                        for (dst, &src) in y_row.iter_mut().zip(x_row) {
                            *dst = gemmstone_core::Arithmetic::mul_add(av, src, *dst);
                        }
                    }
                } else {
                    for (&c, &v) in cols.iter().zip(vals) {
                        let av = if unit_alpha {
                            apply_conj(v, conj)
                        } else {
                            KernelScalar::mul_fast(alpha, apply_conj(v, conj))
                        };
                        let col = c.to_usize();
                        for j in 0..nrhs {
                            y[(r, j)] =
                                gemmstone_core::Arithmetic::mul_add(av, x[(col, j)], y[(r, j)]);
                        }
                    }
                }
            }
        }
        Major::Col => {
            for c in 0..op_cols {
                if c % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let (rows, vals) = effective.lane(c);
                if unit_row_slices {
                    let x_row = x.row(c)?.as_slice().expect("cs == 1");
                    for (&r, &v) in rows.iter().zip(vals) {
                        let av = if unit_alpha {
                            apply_conj(v, conj)
                        } else {
                            KernelScalar::mul_fast(alpha, apply_conj(v, conj))
                        };
                        let mut y_row_view = y.row_mut(r.to_usize())?;
                        let y_row = y_row_view.as_mut_slice().expect("cs == 1");
                        for (dst, &src) in y_row.iter_mut().zip(x_row) {
                            *dst = gemmstone_core::Arithmetic::mul_add(av, src, *dst);
                        }
                    }
                } else {
                    for (&r, &v) in rows.iter().zip(vals) {
                        let av = if unit_alpha {
                            apply_conj(v, conj)
                        } else {
                            KernelScalar::mul_fast(alpha, apply_conj(v, conj))
                        };
                        let row = r.to_usize();
                        for j in 0..nrhs {
                            y[(row, j)] =
                                gemmstone_core::Arithmetic::mul_add(av, x[(c, j)], y[(row, j)]);
                        }
                    }
                }
            }
        }
    }

    Ok(())
}
