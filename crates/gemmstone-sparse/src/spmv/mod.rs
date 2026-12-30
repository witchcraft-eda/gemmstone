//! Allocation-free sparse matrix-vector (`SpMV`) and sparse-dense matrix (`SpMM`) products
//! supporting CSC & CSR, decoupled `(P, I)` CSR, `ConjTrans::{NoTrans, Trans, ConjTrans}`,
//! `Accum::{Replace, Add}`, and `alpha`.
//!
//! Parallel CSR `SpMV` uses exact **NNZ-balanced Merrill–Garland Merge-Path partitioning** over
//! the `(row + nz)` diagonal with zero atomics and zero heap allocations, guaranteeing load
//! balance even on heavily skewed power-law or circuit-hub graphs.
use crate::compressed::{CompressedView, Major};
use crate::decoupled::CsrView;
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

/// Minimum CSR nonzeros to engage multi-lane parallel Merge-Path SpMV.
const PARALLEL_SPMV_MIN_NNZ: usize = 16_384;
/// Minimum total `nnz * nrhs` work to engage multi-lane parallel SpMM.
const PARALLEL_SPMM_MIN_WORK: usize = 32_768;
/// Maximum Merge-Path partitions held in stack-allocated carry arrays (zero heap allocations).
const MAX_MERGE_PARTS: usize = 256;
/// Row nonzeros threshold above which Merge-Path splits a single hub row across partitions.
///
/// Rows with `<= MERGE_SPLIT_ROW_THRESHOLD` nonzeros snap partition cuts to the nearest row
/// boundary, preserving exact bit-identity with serial left-to-right summation on regular sparse
/// matrices while still splitting skewed power-law / circuit hub rows across all cores.
const MERGE_SPLIT_ROW_THRESHOLD: usize = 256;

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

/// Merrill–Garland Merge-Path diagonal intersection search for CSR row pointers `ptrs` (`len ==
/// nrows + 1`, `ptrs[nrows] == nnz`).
///
/// Given diagonal coordinate `diag ∈ 0..=(nrows + nnz)`, returns `(row, nz)` satisfying
/// `row + nz == diag`, `0 <= row <= nrows`, `0 <= nz <= nnz`, and `ptrs[row] <= nz <= ptrs[row + 1]`
/// whenever `row < nrows`. Runs in `O(log(nrows))` with zero allocations.
#[inline]
pub fn merge_path_search<P: SparseIndex>(ptrs: &[P], nrows: usize, diag: usize) -> (usize, usize) {
    let nnz = ptrs[nrows].to_usize();
    let mut lo = diag.saturating_sub(nnz);
    let mut hi = diag.min(nrows);

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let nz_end = ptrs[mid + 1].to_usize();

        if nz_end < diag - mid {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    (lo, diag - lo)
}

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

#[inline]
fn csr_decoupled_needs_extended<T: KernelScalar, P: SparseIndex, I: SparseIndex>(
    a: CsrView<'_, T, P, I>,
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
    a.values().iter().any(|&v| !bounds.contains(v)) || x.any(|v| !bounds.contains(v))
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
/// using the supplied [`Executor`] for cooperative cancellation and deterministic NNZ-balanced
/// Merge-Path parallel CSR SpMV.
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
/// for a **real** sparse matrix `A` and **complex** vectors `x`, `y` without converting `A` to
/// complex.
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
/// NNZ-balanced Merge-Path parallel CSR execution.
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

struct MergePathCfg<'a, A, T: KernelScalar, P: SparseIndex, I: SparseIndex, F> {
    ptrs: &'a [P],
    cols: &'a [I],
    vals: &'a [A],
    nrows: usize,
    x_slice: Option<&'a [T]>,
    x_view: VectorView<'a, T>,
    alpha: T,
    unit_alpha: bool,
    replace: bool,
    mul_add: &'a F,
    cancelled: &'a AtomicBool,
}

impl<A, T: KernelScalar, P: SparseIndex, I: SparseIndex, F> Copy
    for MergePathCfg<'_, A, T, P, I, F>
{
}

impl<A, T: KernelScalar, P: SparseIndex, I: SparseIndex, F> Clone
    for MergePathCfg<'_, A, T, P, I, F>
{
    fn clone(&self) -> Self {
        *self
    }
}

/// Execute NNZ-balanced Merge-Path partitions `[p_start, p_end)` recursively across `exec` lanes
/// with strictly disjoint `&mut [T]` slices and private carry slots (zero `unsafe`, zero atomics,
/// zero heap allocations).
#[allow(clippy::too_many_arguments)]
fn run_merge_path_parts<
    A: KernelScalar<Real = T::Real>,
    T: KernelScalar,
    P: SparseIndex,
    I: SparseIndex,
    F: Fn(A, T, T) -> T + Sync,
>(
    cfg: MergePathCfg<'_, A, T, P, I, F>,
    bounds: &[(usize, usize)],
    p_start: usize,
    p_end: usize,
    y_row_base: usize,
    y_sub: &mut [T],
    head_carries: &mut [(usize, T)],
    tail_carries: &mut [(usize, T)],
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    if cfg.cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let count = p_end - p_start;

    if exec.lanes() > 1 && count >= 2 {
        let left_lanes = exec.lanes() / 2;
        let mid_rel = ((count * left_lanes) / exec.lanes()).clamp(1, count - 1);
        let p_mid = p_start + mid_rel;
        let row_split = bounds[p_mid].0;
        let local_split = row_split.saturating_sub(y_row_base).min(y_sub.len());
        let (y_lo, y_hi) = y_sub.split_at_mut(local_split);
        let (hc_lo, hc_hi) = head_carries.split_at_mut(mid_rel);
        let (tc_lo, tc_hi) = tail_carries.split_at_mut(mid_rel);

        exec.join(
            stack,
            |e, s| {
                run_merge_path_parts(
                    cfg, bounds, p_start, p_mid, y_row_base, y_lo, hc_lo, tc_lo, e, s,
                );
            },
            |e, s| {
                run_merge_path_parts(
                    cfg, bounds, p_mid, p_end, row_split, y_hi, hc_hi, tc_hi, e, s,
                );
            },
        );
        return;
    }

    let cols = cfg.cols;
    let vals = cfg.vals;
    let ptrs = cfg.ptrs;
    let mul_add = cfg.mul_add;

    // 4-way unrolled dot helper for split hub-row segments (breaks FMA latency chain).
    let dot_split_segment = |cs: &[I], vs: &[A]| -> T {
        if let Some(xs) = cfg.x_slice {
            let mut s0 = T::ZERO;
            let mut s1 = T::ZERO;
            let mut s2 = T::ZERO;
            let mut s3 = T::ZERO;
            let mut idx = 0usize;
            let len = cs.len();

            while idx + 4 <= len {
                s0 = mul_add(vs[idx], xs[cs[idx].to_usize()], s0);
                s1 = mul_add(vs[idx + 1], xs[cs[idx + 1].to_usize()], s1);
                s2 = mul_add(vs[idx + 2], xs[cs[idx + 2].to_usize()], s2);
                s3 = mul_add(vs[idx + 3], xs[cs[idx + 3].to_usize()], s3);
                idx += 4;
            }

            let mut rem = (s0 + s1) + (s2 + s3);

            while idx < len {
                rem = mul_add(vs[idx], xs[cs[idx].to_usize()], rem);
                idx += 1;
            }

            rem
        } else {
            let mut sum = T::ZERO;

            for (&c, &v) in cs.iter().zip(vs) {
                sum = mul_add(v, cfg.x_view[c.to_usize()], sum);
            }

            sum
        }
    };

    for rel in 0..count {
        if cfg.cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled() {
            cfg.cancelled.store(true, AtomicOrdering::Relaxed);
            return;
        }

        let p = p_start + rel;
        let (r0, k0) = bounds[p];
        let (r1, k1) = bounds[p + 1];

        if r0 == r1 {
            if r0 < cfg.nrows && k0 < k1 {
                head_carries[rel] = (r0, dot_split_segment(&cols[k0..k1], &vals[k0..k1]));
            }

            continue;
        }

        let row0_start = ptrs[r0].to_usize();
        let row0_end = ptrs[r0 + 1].to_usize();

        let first_full = if k0 > row0_start {
            if k0 < row0_end {
                head_carries[rel] = (
                    r0,
                    dot_split_segment(&cols[k0..row0_end], &vals[k0..row0_end]),
                );
            }

            r0 + 1
        } else {
            r0
        };

        // Process all complete rows owned exclusively by this partition (`first_full..r1`).
        if let Some(xs) = cfg.x_slice {
            for r in first_full..r1 {
                if (r - first_full) % 256 == 0
                    && (cfg.cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled())
                {
                    cfg.cancelled.store(true, AtomicOrdering::Relaxed);
                    return;
                }

                let s = ptrs[r].to_usize();
                let e = ptrs[r + 1].to_usize();
                let sum = if e - s > MERGE_SPLIT_ROW_THRESHOLD {
                    dot_split_segment(&cols[s..e], &vals[s..e])
                } else {
                    let mut acc = T::ZERO;

                    for (&c, &v) in cols[s..e].iter().zip(&vals[s..e]) {
                        acc = mul_add(v, xs[c.to_usize()], acc);
                    }

                    acc
                };

                let out = if cfg.unit_alpha {
                    sum
                } else {
                    KernelScalar::mul_fast(cfg.alpha, sum)
                };

                if cfg.replace {
                    y_sub[r - y_row_base] = out;
                } else {
                    y_sub[r - y_row_base] += out;
                }
            }
        } else {
            for r in first_full..r1 {
                if (r - first_full) % 256 == 0
                    && (cfg.cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled())
                {
                    cfg.cancelled.store(true, AtomicOrdering::Relaxed);
                    return;
                }

                let s = ptrs[r].to_usize();
                let e = ptrs[r + 1].to_usize();
                let mut sum = T::ZERO;

                for (&c, &v) in cols[s..e].iter().zip(&vals[s..e]) {
                    sum = mul_add(v, cfg.x_view[c.to_usize()], sum);
                }

                let out = if cfg.unit_alpha {
                    sum
                } else {
                    KernelScalar::mul_fast(cfg.alpha, sum)
                };

                if cfg.replace {
                    y_sub[r - y_row_base] = out;
                } else {
                    y_sub[r - y_row_base] += out;
                }
            }
        }

        // Trailing partial fragment of row `r1` (`ptrs[r1]..k1`).
        if r1 < cfg.nrows {
            let row1_start = ptrs[r1].to_usize();

            if k1 > row1_start {
                tail_carries[rel] = (
                    r1,
                    dot_split_segment(&cols[row1_start..k1], &vals[row1_start..k1]),
                );
            }
        }
    }
}

/// Top-level zero-allocation NNZ-balanced Merge-Path CSR SpMV driver working over any `(P, I)`
/// CSR slices (`CompressedView` or decoupled `CsrView`).
#[allow(clippy::too_many_arguments)]
fn spmv_csr_merge_path_raw<
    A: KernelScalar<Real = T::Real>,
    T: KernelScalar,
    P: SparseIndex,
    I: SparseIndex,
    F: Fn(A, T, T) -> T + Sync,
>(
    nrows: usize,
    ptrs: &[P],
    cols: &[I],
    vals: &[A],
    x: VectorView<'_, T>,
    y_slice: &mut [T],
    alpha: T,
    unit_alpha: bool,
    replace: bool,
    exec: Executor<'_>,
    mul_add: &F,
) -> Result<(), SolveError> {
    let nnz = vals.len();
    let total_work = nrows.saturating_add(nnz);
    let num_parts = exec
        .lanes()
        .clamp(2, MAX_MERGE_PARTS)
        .min(total_work.max(1));

    let mut bounds = [(0usize, 0usize); MAX_MERGE_PARTS + 1];

    for (p, slot) in bounds.iter_mut().enumerate().take(num_parts + 1) {
        let diag = (p * total_work) / num_parts;
        let (r, k) = merge_path_search(ptrs, nrows, diag);

        *slot = if p > 0 && p < num_parts && r < nrows {
            let row_start = ptrs[r].to_usize();
            let row_end = ptrs[r + 1].to_usize();

            if k > row_start && row_end - row_start <= MERGE_SPLIT_ROW_THRESHOLD {
                if k - row_start <= row_end - k {
                    (r, row_start)
                } else {
                    (r + 1, row_end)
                }
            } else {
                (r, k)
            }
        } else {
            (r, k)
        };
    }

    // When replacing `y`, zero ONLY the `<= num_parts` partition-boundary rows before parallel
    // execution; every non-split row is overwritten directly with `=`, avoiding an `O(nrows)`
    // serial zero-fill pass over `y`.
    if replace {
        for &(r, _) in &bounds[..num_parts] {
            if r < nrows {
                y_slice[r] = T::ZERO;
            }
        }
    }

    let mut head_carries = [(usize::MAX, T::ZERO); MAX_MERGE_PARTS];
    let mut tail_carries = [(usize::MAX, T::ZERO); MAX_MERGE_PARTS];
    let cancelled = AtomicBool::new(false);

    let cfg = MergePathCfg {
        ptrs,
        cols,
        vals,
        nrows,
        x_slice: x.as_slice(),
        x_view: x,
        alpha,
        unit_alpha,
        replace,
        mul_add,
        cancelled: &cancelled,
    };

    run_merge_path_parts(
        cfg,
        &bounds[..=num_parts],
        0,
        num_parts,
        0,
        y_slice,
        &mut head_carries[..num_parts],
        &mut tail_carries[..num_parts],
        exec,
        MemStack::new(&mut []),
    );

    if cancelled.load(AtomicOrdering::Relaxed) {
        return Err(SolveError::Cancelled);
    }

    // Deterministic left-to-right carry fold: consecutive carries targeting the same split hub row
    // are summed first before scaling by `alpha` and adding into `y_slice[row]`.
    let mut cur_row = usize::MAX;
    let mut cur_sum = T::ZERO;

    for p in 0..num_parts {
        for &(row, val) in &[head_carries[p], tail_carries[p]] {
            if row == usize::MAX {
                continue;
            }

            if row == cur_row {
                cur_sum += val;
            } else {
                if cur_row != usize::MAX {
                    y_slice[cur_row] += if unit_alpha {
                        cur_sum
                    } else {
                        KernelScalar::mul_fast(alpha, cur_sum)
                    };
                }

                cur_row = row;
                cur_sum = val;
            }
        }
    }

    if cur_row != usize::MAX {
        y_slice[cur_row] += if unit_alpha {
            cur_sum
        } else {
            KernelScalar::mul_fast(alpha, cur_sum)
        };
    }

    Ok(())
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

    let replace = accum == Accum::Replace;

    if op_rows == 0 || alpha == T::ZERO {
        if replace {
            y.fill(T::ZERO);
        }

        return Ok(());
    }

    if alpha.real().is_nan() || alpha.imag().is_nan() || a.nnz() == 0 {
        if replace {
            y.fill(T::ZERO);
        }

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
        if replace {
            y.fill(T::ZERO);
        }

        return extended_spmv(a, x, y, alpha, exec, lift);
    }

    let unit_alpha = alpha == T::ONE;
    let x_slice = x.as_slice();

    match a.major() {
        Major::Row => {
            if exec.lanes() > 1
                && !exec.is_in_parallel_scope()
                && a.nnz() >= PARALLEL_SPMV_MIN_NNZ
                && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0
                && let Some(y_slice) = y.as_mut_slice()
            {
                return spmv_csr_merge_path_raw(
                    op_rows,
                    a.ptrs(),
                    a.indices(),
                    a.values(),
                    x,
                    y_slice,
                    alpha,
                    unit_alpha,
                    replace,
                    exec,
                    &mul_add,
                );
            }

            if replace {
                y.fill(T::ZERO);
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
            if replace {
                y.fill(T::ZERO);
            }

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

/// Compute `y = alpha * op(A) * x` (`Accum::Replace`) or `y += alpha * op(A) * x` (`Accum::Add`)
/// for a decoupled `(P, I)` CSR matrix [`CsrView<'_, T, P, I>`] sequentially.
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `x` or `y` dimensions mismatch `op(A)`.
pub fn spmv_csr_decoupled<T: KernelScalar, P: SparseIndex, I: SparseIndex>(
    a: CsrView<'_, T, P, I>,
    trans: ConjTrans,
    x: VectorView<'_, T>,
    y: VectorViewMut<'_, T>,
    accum: Accum,
    alpha: T,
) -> Result<(), SolveError> {
    spmv_csr_decoupled_with_executor(a, trans, x, y, accum, alpha, Executor::Seq)
}

/// Compute `y = alpha * op(A) * x` (`Accum::Replace`) or `y += alpha * op(A) * x` (`Accum::Add`)
/// for a decoupled `(P, I)` CSR matrix [`CsrView<'_, T, P, I>`] using NNZ-balanced Merge-Path
/// parallelism for [`ConjTrans::NoTrans`] and zero heap allocations.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if cancelled, or [`SolveError::DimensionMismatch`] if `x`
/// or `y` lengths do not match `op(A)`.
pub fn spmv_csr_decoupled_with_executor<T: KernelScalar, P: SparseIndex, I: SparseIndex>(
    a: CsrView<'_, T, P, I>,
    trans: ConjTrans,
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let (op_rows, op_cols) = match trans {
        ConjTrans::NoTrans => a.shape(),
        ConjTrans::Trans | ConjTrans::ConjTrans => (a.ncols(), a.nrows()),
    };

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

    let replace = accum == Accum::Replace;

    if op_rows == 0 || alpha == T::ZERO {
        if replace {
            y.fill(T::ZERO);
        }

        return Ok(());
    }

    if alpha.real().is_nan() || alpha.imag().is_nan() || a.nnz() == 0 {
        if replace {
            y.fill(T::ZERO);
        }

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

    let conj = trans == ConjTrans::ConjTrans;

    if csr_decoupled_needs_extended(a, alpha, op_cols, x.iter().copied()) {
        if replace {
            y.fill(T::ZERO);
        }

        match trans {
            ConjTrans::NoTrans => {
                for r in 0..a.nrows() {
                    if r % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let (cols, vals) = a.row(r);
                    let entries = cols.iter().zip(vals).map(|(&c, &v)| (v, x[c.to_usize()]));
                    y[r] += extended_row(alpha, entries);
                }
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                const BLOCK: usize = 128;

                for start in (0..a.ncols()).step_by(BLOCK) {
                    exec.check_cancelled()?;
                    let count = (a.ncols() - start).min(BLOCK);
                    let mut sums: [_; BLOCK] = std::array::from_fn(|_| ProductAccumulator::new());

                    for r in 0..a.nrows() {
                        let (cols, vals) = a.row(r);
                        let first = cols.partition_point(|c| c.to_usize() < start);

                        for (&c, &v) in cols[first..].iter().zip(&vals[first..]) {
                            let idx = c.to_usize() - start;

                            if idx >= count {
                                break;
                            }

                            add_entry(&mut sums[idx], alpha, apply_conj(v, conj), x[r]);
                        }
                    }

                    for (i, sum) in sums.into_iter().take(count).enumerate() {
                        y[start + i] += finish_row(sum, alpha);
                    }
                }
            }
        }

        return Ok(());
    }

    let unit_alpha = alpha == T::ONE;

    match trans {
        ConjTrans::NoTrans => {
            if exec.lanes() > 1
                && !exec.is_in_parallel_scope()
                && a.nnz() >= PARALLEL_SPMV_MIN_NNZ
                && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0
                && let Some(y_slice) = y.as_mut_slice()
            {
                return spmv_csr_merge_path_raw(
                    a.nrows(),
                    a.ptrs(),
                    a.indices(),
                    a.values(),
                    x,
                    y_slice,
                    alpha,
                    unit_alpha,
                    replace,
                    exec,
                    &|v, xv, acc| Arithmetic::mul_add(v, xv, acc),
                );
            }

            if replace {
                y.fill(T::ZERO);
            }

            if let (Some(xs), Some(ys)) = (x.as_slice(), y.as_mut_slice()) {
                for (r, dst) in ys.iter_mut().enumerate() {
                    if r % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let (cols, vals) = a.row(r);
                    let mut sum = T::ZERO;

                    for (&c, &v) in cols.iter().zip(vals) {
                        sum = Arithmetic::mul_add(v, xs[c.to_usize()], sum);
                    }

                    *dst += if unit_alpha {
                        sum
                    } else {
                        KernelScalar::mul_fast(alpha, sum)
                    };
                }
            } else {
                for r in 0..a.nrows() {
                    if r % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let (cols, vals) = a.row(r);
                    let mut sum = T::ZERO;

                    for (&c, &v) in cols.iter().zip(vals) {
                        sum = Arithmetic::mul_add(v, x[c.to_usize()], sum);
                    }

                    y[r] += if unit_alpha {
                        sum
                    } else {
                        KernelScalar::mul_fast(alpha, sum)
                    };
                }
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            if replace {
                y.fill(T::ZERO);
            }

            if let (Some(xs), Some(ys)) = (x.as_slice(), y.as_mut_slice()) {
                for (r, &xr) in xs.iter().enumerate() {
                    if r % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let scaled = if unit_alpha {
                        xr
                    } else {
                        KernelScalar::mul_fast(alpha, xr)
                    };
                    let (cols, vals) = a.row(r);

                    for (&c, &v) in cols.iter().zip(vals) {
                        let col = c.to_usize();
                        ys[col] = Arithmetic::mul_add(apply_conj(v, conj), scaled, ys[col]);
                    }
                }
            } else {
                for r in 0..a.nrows() {
                    if r % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let xr = x[r];
                    let scaled = if unit_alpha {
                        xr
                    } else {
                        KernelScalar::mul_fast(alpha, xr)
                    };
                    let (cols, vals) = a.row(r);

                    for (&c, &v) in cols.iter().zip(vals) {
                        let col = c.to_usize();
                        y[col] = Arithmetic::mul_add(apply_conj(v, conj), scaled, y[col]);
                    }
                }
            }
        }
    }

    Ok(())
}

mod spmm;

pub use spmm::{
    SpmmWorkspace, spmm, spmm_csr_decoupled_with_executor, spmm_packed_scratch_req, spmm_scaled,
    spmm_scaled_with_executor, spmm_scaled_with_workspace, spmm_with_executor, spmm_with_scratch,
    spmm_with_workspace,
};
