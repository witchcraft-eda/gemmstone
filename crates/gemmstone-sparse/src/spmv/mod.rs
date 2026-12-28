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
use gemmstone_kernels::panel::axpy_contiguous;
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
        SpmvExecCfg { accum, alpha, exec },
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
        SpmvExecCfg { accum, alpha, exec },
        |v| Complex::from_cartesian(v, R::ZERO),
        |v, x, y| {
            Complex::from_cartesian(
                Arithmetic::mul_add(v, x.re, y.re),
                Arithmetic::mul_add(v, x.im, y.im),
            )
        },
    )
}

#[derive(Clone, Copy)]
struct SpmvExecCfg<'a, T: KernelScalar> {
    accum: Accum,
    alpha: T,
    exec: Executor<'a>,
}

struct SpmvChunkCfg<'a, T: KernelScalar, F> {
    x_slice: Option<&'a [T]>,
    min_chunk_rows: usize,
    alpha: T,
    unit_alpha: bool,
    mul_add: &'a F,
    cancelled: &'a AtomicBool,
}

impl<T: KernelScalar, F> Copy for SpmvChunkCfg<'_, T, F> {}

impl<T: KernelScalar, F> Clone for SpmvChunkCfg<'_, T, F> {
    fn clone(&self) -> Self {
        *self
    }
}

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
    cfg: SpmvChunkCfg<'_, T, F>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    if cfg.cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    if exec.lanes() > 1 && y_chunk.len() > cfg.min_chunk_rows {
        let mid = y_chunk.len() / 2;
        let (lo, hi) = y_chunk.split_at_mut(mid);
        exec.join(
            stack,
            |e, s| {
                spmv_csr_parallel_chunk(a, x, lo, row_start, cfg, e, s);
            },
            |e, s| {
                spmv_csr_parallel_chunk(a, x, hi, row_start + mid, cfg, e, s);
            },
        );
        return;
    }

    if let Some(xs) = cfg.x_slice {
        for (off, dst) in y_chunk.iter_mut().enumerate() {
            if off % 256 == 0
                && (cfg.cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled())
            {
                cfg.cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (cols, vals) = a.lane(row_start + off);
            let mut sum = T::ZERO;

            for (&c, &v) in cols.iter().zip(vals) {
                sum = (cfg.mul_add)(v, xs[c.to_usize()], sum);
            }

            *dst += if cfg.unit_alpha {
                sum
            } else {
                KernelScalar::mul_fast(cfg.alpha, sum)
            };
        }
    } else {
        for (off, dst) in y_chunk.iter_mut().enumerate() {
            if off % 256 == 0
                && (cfg.cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled())
            {
                cfg.cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (cols, vals) = a.lane(row_start + off);
            let mut sum = T::ZERO;

            for (&c, &v) in cols.iter().zip(vals) {
                sum = (cfg.mul_add)(v, x[c.to_usize()], sum);
            }

            *dst += if cfg.unit_alpha {
                sum
            } else {
                KernelScalar::mul_fast(cfg.alpha, sum)
            };
        }
    }
}

fn spmv_impl<A: KernelScalar<Real = T::Real>, T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, A, I>,
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
    cfg: SpmvExecCfg<'_, T>,
    lift: impl Fn(A) -> T,
    mul_add: impl Fn(A, T, T) -> T + Sync,
) -> Result<(), SolveError> {
    let SpmvExecCfg { accum, alpha, exec } = cfg;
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
                    y_slice,
                    0,
                    SpmvChunkCfg {
                        x_slice,
                        min_chunk_rows,
                        alpha,
                        unit_alpha,
                        mul_add: &mul_add,
                        cancelled: &cancelled,
                    },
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

mod spmm;

pub use spmm::{spmm, spmm_scaled, spmm_scaled_with_executor, spmm_with_executor};
