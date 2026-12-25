//! Allocation-free sparse matrix-vector (`SpMV`) and sparse-dense matrix (`SpMM`) products
//! supporting CSC & CSR, `ConjTrans::{NoTrans, Trans, ConjTrans}`, `Accum::{Replace, Add}`, and `alpha`.
use crate::compressed::{CompressedView, Major};
use crate::index::SparseIndex;
use gemmstone_core::Float;
use gemmstone_core::SolveError;
use gemmstone_core::{
    Arithmetic, Complex, KernelReal, KernelScalar, MatrixView, MatrixViewMut, ProductAccumulator,
    VectorView, VectorViewMut,
};
use gemmstone_core::{ConjTrans, Executor, MemStack, StackReq};
use gemmstone_kernels::Accum;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

/// Minimum CSR nonzeros to engage multi-lane parallel row SpMV.
const PARALLEL_SPMV_MIN_NNZ: usize = 16_384;
/// Minimum CSR rows to engage multi-lane parallel row SpMV.
const PARALLEL_SPMV_MIN_ROWS: usize = 256;
/// Minimum total `nnz * nrhs` work to engage multi-lane parallel SpMM.
const PARALLEL_SPMM_MIN_WORK: usize = 32_768;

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

use gemmstone_core::product::{ProductBounds, add_entry, extended_row, finish_row};

#[inline]
fn sparse_needs_extended<A: KernelScalar<Real = T::Real>, T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, A, I>,
    alpha: T,
    depth: usize,
    mut x: impl Iterator<Item = T>,
) -> bool {
    if alpha == T::ONE || alpha == -T::ONE {
        return false;
    }

    if !alpha.is_finite() {
        return true;
    }

    let bounds = ProductBounds::for_dot(alpha, depth);
    !a.values_within_bounds(bounds) || x.any(|v| !bounds.contains(v))
}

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
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `x.len()` does not match the column count of
/// `op(A)` or `y.len()` does not match the row count of `op(A)`.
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
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled via `exec`, or
/// [`SolveError::DimensionMismatch`] if `x.len()` or `y.len()` does not match `op(A)`'s
/// dimensions.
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
        |v, x, y| Arithmetic::mul_add(apply_conj(v, conj), x, y),
    )
}

/// Compute `y = alpha * op(A) * x` (`Accum::Replace`) or `y += alpha * op(A) * x` (`Accum::Add`)
/// for a **real** sparse matrix `A` and **complex** vectors `x`, `y` without converting `A` to complex.
/// Uses the zero and non-finite alpha rules of [`spmv`].
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `x.len()` or `y.len()` does not match `op(A)`'s
/// dimensions.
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
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled via `exec`, or
/// [`SolveError::DimensionMismatch`] if `x.len()` or `y.len()` does not match `op(A)`'s
/// dimensions.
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
                Arithmetic::mul_add(v, x.re, y.re),
                Arithmetic::mul_add(v, x.im, y.im),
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
    x_slice: Option<&[T]>,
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
                    x_slice,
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
                    x_slice,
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

    if let Some(xs) = x_slice {
        for (off, dst) in y_chunk.iter_mut().enumerate() {
            if off % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (cols, vals) = a.lane(row_start + off);
            let mut sum = T::ZERO;

            for (&c, &v) in cols.iter().zip(vals) {
                sum = mul_add(v, xs[c.to_usize()], sum);
            }

            *dst += if unit_alpha {
                sum
            } else {
                KernelScalar::mul_fast(alpha, sum)
            };
        }
    } else {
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

    if sparse_needs_extended(a, alpha, op_cols, x.iter().copied()) {
        return extended_spmv(a, x, y, alpha, exec, lift);
    }

    let unit_alpha = alpha == T::ONE;
    let x_slice = x.as_slice();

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
                    x_slice,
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

            if let (Some(xs), Some(ys)) = (x_slice, y.as_mut_slice()) {
                for (r, dst) in ys.iter_mut().enumerate() {
                    if r % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let (cols, vals) = a.lane(r);
                    let mut sum = T::ZERO;

                    for (&c, &v) in cols.iter().zip(vals) {
                        sum = mul_add(v, xs[c.to_usize()], sum);
                    }

                    *dst += if unit_alpha {
                        sum
                    } else {
                        KernelScalar::mul_fast(alpha, sum)
                    };
                }
            } else {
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
        }
        Major::Col => {
            if let (Some(xs), Some(ys)) = (x_slice, y.as_mut_slice()) {
                for (c, &xc) in xs.iter().enumerate() {
                    if c % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let scaled_x = if unit_alpha {
                        xc
                    } else {
                        KernelScalar::mul_fast(alpha, xc)
                    };
                    let (rows, vals) = a.lane(c);

                    for (&r, &v) in rows.iter().zip(vals) {
                        let row = r.to_usize();
                        ys[row] = mul_add(v, scaled_x, ys[row]);
                    }
                }
            } else {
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
    }

    Ok(())
}

/// 4-column register-blocked CSR SpMM over contiguous column-major `X` and `Y`
/// (`x.row_stride() == 1` and `y.row_stride() == 1`). Reads each sparse row `(cols, vals)` once
/// per 4 RHS columns, cutting matrix memory traffic by 4× and exposing independent FMA chains.
#[allow(clippy::too_many_arguments)]
fn spmm_csr_col_major_chunk<T: KernelScalar, I: SparseIndex>(
    effective: CompressedView<'_, T, I>,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    conj: bool,
    alpha: T,
    unit_alpha: bool,
    cancelled: &AtomicBool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let nrhs = x.ncols();

    if exec.lanes() > 1 && nrhs >= 8 {
        let mid = ((nrhs / 2) / 4 * 4).max(4);
        let (x_lo, x_hi) = x.split_at_columns(mid).expect("valid col split");
        let (y_lo, y_hi) = y.split_at_columns(mid).expect("valid col split");
        exec.join(
            stack,
            |e, s| {
                spmm_csr_col_major_chunk(
                    effective, x_lo, y_lo, conj, alpha, unit_alpha, cancelled, e, s,
                );
            },
            |e, s| {
                spmm_csr_col_major_chunk(
                    effective, x_hi, y_hi, conj, alpha, unit_alpha, cancelled, e, s,
                );
            },
        );
        return;
    }

    let op_rows = effective.nrows();
    let mut col0 = 0usize;

    while col0 + 4 <= nrhs {
        let x0 = x.column(col0).expect("col0").as_slice().expect("rs == 1");
        let x1 = x
            .column(col0 + 1)
            .expect("col1")
            .as_slice()
            .expect("rs == 1");
        let x2 = x
            .column(col0 + 2)
            .expect("col2")
            .as_slice()
            .expect("rs == 1");
        let x3 = x
            .column(col0 + 3)
            .expect("col3")
            .as_slice()
            .expect("rs == 1");

        let (_, y_panel) = y.reborrow().split_at_columns(col0).expect("col split");
        let (mut yc0, rest1) = y_panel.split_at_columns(1).expect("c0");
        let (mut yc1, rest2) = rest1.split_at_columns(1).expect("c1");
        let (mut yc2, rest3) = rest2.split_at_columns(1).expect("c2");
        let (mut yc3, _) = rest3.split_at_columns(1).expect("c3");
        let mut y0v = yc0.column_mut(0).expect("y0");
        let mut y1v = yc1.column_mut(0).expect("y1");
        let mut y2v = yc2.column_mut(0).expect("y2");
        let mut y3v = yc3.column_mut(0).expect("y3");
        let y0 = y0v.as_mut_slice().expect("rs == 1");
        let y1 = y1v.as_mut_slice().expect("rs == 1");
        let y2 = y2v.as_mut_slice().expect("rs == 1");
        let y3 = y3v.as_mut_slice().expect("rs == 1");

        for r in 0..op_rows {
            if r % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (cols, vals) = effective.lane(r);
            let mut s0 = T::ZERO;
            let mut s1 = T::ZERO;
            let mut s2 = T::ZERO;
            let mut s3 = T::ZERO;

            for (&c, &v_raw) in cols.iter().zip(vals) {
                let v = apply_conj(v_raw, conj);
                let idx = c.to_usize();
                s0 = Arithmetic::mul_add(v, x0[idx], s0);
                s1 = Arithmetic::mul_add(v, x1[idx], s1);
                s2 = Arithmetic::mul_add(v, x2[idx], s2);
                s3 = Arithmetic::mul_add(v, x3[idx], s3);
            }

            if unit_alpha {
                y0[r] += s0;
                y1[r] += s1;
                y2[r] += s2;
                y3[r] += s3;
            } else {
                y0[r] += KernelScalar::mul_fast(alpha, s0);
                y1[r] += KernelScalar::mul_fast(alpha, s1);
                y2[r] += KernelScalar::mul_fast(alpha, s2);
                y3[r] += KernelScalar::mul_fast(alpha, s3);
            }
        }

        col0 += 4;
    }

    for j in col0..nrhs {
        let xj = x.column(j).expect("col").as_slice().expect("rs == 1");
        let mut yjv = y.column_mut(j).expect("col");
        let yj = yjv.as_mut_slice().expect("rs == 1");

        for (r, dst) in yj.iter_mut().enumerate() {
            if r % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (cols, vals) = effective.lane(r);
            let mut sum = T::ZERO;

            for (&c, &v_raw) in cols.iter().zip(vals) {
                sum = Arithmetic::mul_add(apply_conj(v_raw, conj), xj[c.to_usize()], sum);
            }

            *dst += if unit_alpha {
                sum
            } else {
                KernelScalar::mul_fast(alpha, sum)
            };
        }
    }
}

/// 4-column register-blocked CSC SpMM over contiguous column-major `X` and `Y`.
#[allow(clippy::too_many_arguments)]
fn spmm_csc_col_major_chunk<T: KernelScalar, I: SparseIndex>(
    effective: CompressedView<'_, T, I>,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    conj: bool,
    alpha: T,
    unit_alpha: bool,
    cancelled: &AtomicBool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let nrhs = x.ncols();

    if exec.lanes() > 1 && nrhs >= 8 {
        let mid = ((nrhs / 2) / 4 * 4).max(4);
        let (x_lo, x_hi) = x.split_at_columns(mid).expect("valid col split");
        let (y_lo, y_hi) = y.split_at_columns(mid).expect("valid col split");
        exec.join(
            stack,
            |e, s| {
                spmm_csc_col_major_chunk(
                    effective, x_lo, y_lo, conj, alpha, unit_alpha, cancelled, e, s,
                );
            },
            |e, s| {
                spmm_csc_col_major_chunk(
                    effective, x_hi, y_hi, conj, alpha, unit_alpha, cancelled, e, s,
                );
            },
        );
        return;
    }

    let op_cols = effective.ncols();
    let mut col0 = 0usize;

    while col0 + 4 <= nrhs {
        let x0 = x.column(col0).expect("col0").as_slice().expect("rs == 1");
        let x1 = x
            .column(col0 + 1)
            .expect("col1")
            .as_slice()
            .expect("rs == 1");
        let x2 = x
            .column(col0 + 2)
            .expect("col2")
            .as_slice()
            .expect("rs == 1");
        let x3 = x
            .column(col0 + 3)
            .expect("col3")
            .as_slice()
            .expect("rs == 1");

        let (_, y_panel) = y.reborrow().split_at_columns(col0).expect("col split");
        let (mut yc0, rest1) = y_panel.split_at_columns(1).expect("c0");
        let (mut yc1, rest2) = rest1.split_at_columns(1).expect("c1");
        let (mut yc2, rest3) = rest2.split_at_columns(1).expect("c2");
        let (mut yc3, _) = rest3.split_at_columns(1).expect("c3");
        let mut y0v = yc0.column_mut(0).expect("y0");
        let mut y1v = yc1.column_mut(0).expect("y1");
        let mut y2v = yc2.column_mut(0).expect("y2");
        let mut y3v = yc3.column_mut(0).expect("y3");
        let y0 = y0v.as_mut_slice().expect("rs == 1");
        let y1 = y1v.as_mut_slice().expect("rs == 1");
        let y2 = y2v.as_mut_slice().expect("rs == 1");
        let y3 = y3v.as_mut_slice().expect("rs == 1");

        for c in 0..op_cols {
            if c % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (s0, s1, s2, s3) = if unit_alpha {
                (x0[c], x1[c], x2[c], x3[c])
            } else {
                (
                    KernelScalar::mul_fast(alpha, x0[c]),
                    KernelScalar::mul_fast(alpha, x1[c]),
                    KernelScalar::mul_fast(alpha, x2[c]),
                    KernelScalar::mul_fast(alpha, x3[c]),
                )
            };
            let (rows, vals) = effective.lane(c);

            for (&r, &v_raw) in rows.iter().zip(vals) {
                let v = apply_conj(v_raw, conj);
                let row = r.to_usize();
                y0[row] = Arithmetic::mul_add(v, s0, y0[row]);
                y1[row] = Arithmetic::mul_add(v, s1, y1[row]);
                y2[row] = Arithmetic::mul_add(v, s2, y2[row]);
                y3[row] = Arithmetic::mul_add(v, s3, y3[row]);
            }
        }

        col0 += 4;
    }

    for j in col0..nrhs {
        let xj = x.column(j).expect("col").as_slice().expect("rs == 1");
        let mut yjv = y.column_mut(j).expect("col");
        let yj = yjv.as_mut_slice().expect("rs == 1");

        for (c, &xc) in xj.iter().enumerate() {
            if c % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let sc = if unit_alpha {
                xc
            } else {
                KernelScalar::mul_fast(alpha, xc)
            };
            let (rows, vals) = effective.lane(c);

            for (&r, &v_raw) in rows.iter().zip(vals) {
                let row = r.to_usize();
                yj[row] = Arithmetic::mul_add(apply_conj(v_raw, conj), sc, yj[row]);
            }
        }
    }
}

/// Parallel row-chunked CSR SpMM over contiguous row-major `X` and `Y` (`cs == 1`).
#[allow(clippy::too_many_arguments)]
fn spmm_csr_row_major_chunk<T: KernelScalar, I: SparseIndex>(
    effective: CompressedView<'_, T, I>,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    row_start: usize,
    min_chunk_rows: usize,
    conj: bool,
    alpha: T,
    unit_alpha: bool,
    cancelled: &AtomicBool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let rows = y.nrows();

    if exec.lanes() > 1 && rows > min_chunk_rows {
        let mid = rows / 2;
        let (y_lo, y_hi) = y.split_at_rows(mid).expect("valid row split");
        exec.join(
            stack,
            |e, s| {
                spmm_csr_row_major_chunk(
                    effective,
                    x,
                    y_lo,
                    row_start,
                    min_chunk_rows,
                    conj,
                    alpha,
                    unit_alpha,
                    cancelled,
                    e,
                    s,
                );
            },
            |e, s| {
                spmm_csr_row_major_chunk(
                    effective,
                    x,
                    y_hi,
                    row_start + mid,
                    min_chunk_rows,
                    conj,
                    alpha,
                    unit_alpha,
                    cancelled,
                    e,
                    s,
                );
            },
        );
        return;
    }

    for off in 0..rows {
        if off % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
            cancelled.store(true, AtomicOrdering::Relaxed);
            return;
        }

        let (cols, vals) = effective.lane(row_start + off);
        let mut y_row_view = y.row_mut(off).expect("valid row");
        let y_row = y_row_view.as_mut_slice().expect("cs == 1");

        for (&c, &v) in cols.iter().zip(vals) {
            let av = if unit_alpha {
                apply_conj(v, conj)
            } else {
                KernelScalar::mul_fast(alpha, apply_conj(v, conj))
            };
            let x_row = x
                .row(c.to_usize())
                .expect("valid x row")
                .as_slice()
                .expect("cs == 1");

            for (dst, &src) in y_row.iter_mut().zip(x_row) {
                *dst = Arithmetic::mul_add(av, src, *dst);
            }
        }
    }
}

/// Compute `Y = alpha * op(A) * X` (`Accum::Replace`) or `Y += alpha * op(A) * X` (`Accum::Add`).
/// Each right-hand side uses the scaling and non-finite policy of [`spmv`].
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `x.nrows()` does not match the column count of
/// `op(A)` or `y.shape()` does not match `(op(A).nrows(), x.ncols())`.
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
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled via `exec`, or
/// [`SolveError::DimensionMismatch`] if `x.nrows()` does not match the column count of `op(A)` or
/// `y.shape()` does not match `(op(A).nrows(), x.ncols())`.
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

    if sparse_needs_extended(a, alpha, op_cols, x.iter().copied()) {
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

    let conj = trans == ConjTrans::ConjTrans;
    let unit_alpha = alpha == T::ONE;
    let y_layout = y.layout();
    let x_layout = x.layout();
    let unit_col_slices = y_layout.row_stride() == 1 && x_layout.row_stride() == 1;
    let unit_row_slices = y_layout.col_stride() == 1 && x_layout.col_stride() == 1;
    let can_parallel = exec.lanes() > 1
        && !exec.is_in_parallel_scope()
        && effective.nnz().saturating_mul(nrhs) >= PARALLEL_SPMM_MIN_WORK
        && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;
    let run_exec = if can_parallel { exec } else { Executor::Seq };

    if unit_col_slices && nrhs > 1 {
        let cancelled = AtomicBool::new(false);

        match effective.major() {
            Major::Row => spmm_csr_col_major_chunk(
                effective,
                x,
                y,
                conj,
                alpha,
                unit_alpha,
                &cancelled,
                run_exec,
                MemStack::new(&mut []),
            ),
            Major::Col => spmm_csc_col_major_chunk(
                effective,
                x,
                y,
                conj,
                alpha,
                unit_alpha,
                &cancelled,
                run_exec,
                MemStack::new(&mut []),
            ),
        }

        if cancelled.load(AtomicOrdering::Relaxed) {
            return Err(SolveError::Cancelled);
        }

        return Ok(());
    }

    let col_major_y =
        nrhs > 1 && y_layout.row_stride().unsigned_abs() < y_layout.col_stride().unsigned_abs();

    if col_major_y {
        // Non-unit-stride column-major dense output: loop over RHS columns outside.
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

    match effective.major() {
        Major::Row => {
            if unit_row_slices && can_parallel && op_rows >= 64 {
                let min_chunk_rows = (op_rows / (exec.lanes() * 4)).clamp(32, 1024);
                let cancelled = AtomicBool::new(false);
                spmm_csr_row_major_chunk(
                    effective,
                    x,
                    y,
                    0,
                    min_chunk_rows,
                    conj,
                    alpha,
                    unit_alpha,
                    &cancelled,
                    run_exec,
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
                            *dst = Arithmetic::mul_add(av, src, *dst);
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
                            y[(r, j)] = Arithmetic::mul_add(av, x[(col, j)], y[(r, j)]);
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
                            *dst = Arithmetic::mul_add(av, src, *dst);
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
                            y[(row, j)] = Arithmetic::mul_add(av, x[(c, j)], y[(row, j)]);
                        }
                    }
                }
            }
        }
    }

    Ok(())
}
