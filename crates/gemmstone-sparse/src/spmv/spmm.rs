//! Sparse matrix-dense matrix multiplication (`SpMM`) kernels featuring:
//! - **Row-major packed micro-panel CSR `SpMM`** ([`SpmmWorkspace`], [`spmm_with_workspace`],
//!   [`spmm_scaled_with_workspace`], [`spmm_with_scratch`]): packs `NR = 16`/`32` RHS columns
//!   into contiguous cache-line micro-panels (`1–2` cache lines per nonzero instead of `16–32`
//!   strided gathers) with NNZ-balanced parallel row partitioning and zero warm-loop allocations.
//! - Zero-allocation register-blocked `SpMM` ([`spmm`], [`spmm_with_executor`], [`spmm_scaled`],
//!   [`spmm_scaled_with_executor`]) for CSR, CSC, and decoupled `(P, I)` CSR matrices.

use super::*;
use gemmstone_core::LANE_ALIGN;
use std::marker::PhantomData;

/// Maximum micro-panel RHS width for row-major packed SpMM.
const MAX_PACK_NR: usize = 32;
/// Strip height for L1-friendly RHS column packing.
const PACK_STRIP_ROWS: usize = 64;
/// Stack-allocated micro-panel capacity for zero-alloc `spmm_with_executor`.
const STACK_PACK_CAP: usize = 2048;

/// Select cache-line-aligned packed micro-panel width: `32` for 4-byte scalars (`f32`) and `16`
/// for 8/16-byte scalars (`f64`, `Complex32`, `Complex64`), matching Apple Silicon 128B and
/// Zen 5 64B cache lines.
#[inline]
const fn pack_panel_width<T>() -> usize {
    if size_of::<T>() <= 4 { 32 } else { 16 }
}

/// Reusable preallocated packing workspace for row-major micro-panel [`spmm_with_workspace`] /
/// [`spmm_scaled_with_workspace`], guaranteeing **zero heap allocations on warm multi-RHS solves**.
#[derive(Clone, Debug)]
pub struct SpmmWorkspace<T: KernelScalar> {
    x_pack: Vec<T>,
    _marker: PhantomData<T>,
}

impl<T: KernelScalar> Default for SpmmWorkspace<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> SpmmWorkspace<T> {
    /// Create an empty reusable SpMM packing workspace.
    #[inline]
    pub const fn new() -> Self {
        Self {
            x_pack: Vec::new(),
            _marker: PhantomData,
        }
    }

    /// Preallocate packing storage for `op_cols` matrix columns and up to `nrhs` right-hand sides
    /// so all subsequent warm [`spmm_with_workspace`] calls perform zero heap allocations.
    pub fn with_capacity(op_cols: usize, nrhs: usize) -> Self {
        let w = nrhs.min(pack_panel_width::<T>());
        let len = op_cols.saturating_mul(w);
        Self {
            x_pack: vec![T::ZERO; len],
            _marker: PhantomData,
        }
    }

    /// Ensure internal packing slice holds at least `needed` elements (grows only on cold calls).
    #[inline]
    fn ensure_len(&mut self, needed: usize) -> &mut [T] {
        if self.x_pack.len() < needed {
            self.x_pack.resize(needed, T::ZERO);
        }

        &mut self.x_pack[..needed]
    }
}

/// Exact [`StackReq`] needed by [`spmm_with_scratch`] to execute row-major packed micro-panel
/// SpMM with zero heap allocations.
#[inline]
pub fn spmm_packed_scratch_req<T: KernelScalar>(op_cols: usize, nrhs: usize) -> StackReq {
    let w = nrhs.min(pack_panel_width::<T>());

    if op_cols == 0 || w == 0 {
        return StackReq::EMPTY;
    }

    StackReq::new_aligned::<T>(op_cols.saturating_mul(w), LANE_ALIGN)
}

#[derive(Clone, Copy)]
struct SpmmChunkCfg<'a, T: KernelScalar> {
    min_chunk_rows: usize,
    conj: bool,
    alpha: T,
    unit_alpha: bool,
    zero_first: bool,
    cancelled: &'a AtomicBool,
}

/// Choose an NNZ-balanced row split point in `row_start..row_start + rows` using `ptrs`.
#[inline]
fn nnz_balanced_row_split<P: SparseIndex>(ptrs: &[P], row_start: usize, rows: usize) -> usize {
    if rows <= 2 {
        return rows / 2;
    }

    let nz0 = ptrs[row_start].to_usize();
    let nz1 = ptrs[row_start + rows].to_usize();

    if nz1 <= nz0 {
        return rows / 2;
    }

    let target = nz0 + (nz1 - nz0) / 2;
    let rel = ptrs[row_start..row_start + rows].partition_point(|p| p.to_usize() < target);
    rel.clamp(1, rows - 1)
}

/// Pack `X[0..op_cols, col0..col0 + width]` into row-major contiguous `x_pack` (`op_cols × width`).
#[allow(clippy::too_many_arguments)]
fn pack_rhs_panel_rec<T: KernelScalar>(
    x: MatrixView<'_, T>,
    col0: usize,
    width: usize,
    row_start: usize,
    x_pack_sub: &mut [T],
    unit_col_slices: bool,
    cancelled: &AtomicBool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let rows = x_pack_sub.len() / width;

    if exec.lanes() > 1 && rows >= 512 && x_pack_sub.len() >= PARALLEL_SPMM_MIN_WORK {
        let mid = rows / 2;
        let (lo, hi) = x_pack_sub.split_at_mut(mid * width);
        exec.join(
            stack,
            |e, s| {
                pack_rhs_panel_rec(
                    x,
                    col0,
                    width,
                    row_start,
                    lo,
                    unit_col_slices,
                    cancelled,
                    e,
                    s,
                );
            },
            |e, s| {
                pack_rhs_panel_rec(
                    x,
                    col0,
                    width,
                    row_start + mid,
                    hi,
                    unit_col_slices,
                    cancelled,
                    e,
                    s,
                );
            },
        );
        return;
    }

    if unit_col_slices {
        // Gather pointers to the `width` contiguous column slices once, then stream in L1-sized
        // 64-row strips to avoid cache-set thrashing while writing `x_pack` sequentially.
        let mut col_slices: [&[T]; MAX_PACK_NR] = [&[]; MAX_PACK_NR];

        for (j, slot) in col_slices.iter_mut().enumerate().take(width) {
            if let Ok(col) = x.column(col0 + j)
                && let Some(s) = col.as_slice()
            {
                *slot = &s[row_start..row_start + rows];
            }
        }

        let mut r0 = 0usize;

        while r0 < rows {
            if r0.is_multiple_of(1024)
                && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled())
            {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let r1 = (r0 + PACK_STRIP_ROWS).min(rows);

            for r in r0..r1 {
                let dst = &mut x_pack_sub[r * width..(r + 1) * width];

                for j in 0..width {
                    dst[j] = col_slices[j][r];
                }
            }

            r0 = r1;
        }
    } else {
        for r in 0..rows {
            if r % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let dst = &mut x_pack_sub[r * width..(r + 1) * width];
            let gr = row_start + r;

            for (j, slot) in dst.iter_mut().enumerate() {
                *slot = x[(gr, col0 + j)];
            }
        }
    }
}

/// NNZ-balanced parallel CSR SpMM reading from a cache-line-contiguous row-major packed RHS
/// micro-panel `x_pack` (`op_cols × width`) and writing directly into `y_panel` (`rows × width`).
#[allow(clippy::too_many_arguments)]
fn spmm_csr_packed_panel_chunk<T: KernelScalar, P: SparseIndex, I: SparseIndex>(
    ptrs: &[P],
    indices: &[I],
    values: &[T],
    x_pack: &[T],
    width: usize,
    y_panel: MatrixViewMut<'_, T>,
    row_start: usize,
    unit_col_y: bool,
    cfg: SpmmChunkCfg<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    if cfg.cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let rows = y_panel.nrows();

    if exec.lanes() > 1 && rows > cfg.min_chunk_rows {
        let mid = nnz_balanced_row_split(ptrs, row_start, rows);
        let Ok((y_lo, y_hi)) = y_panel.split_at_rows(mid) else {
            return;
        };

        exec.join(
            stack,
            |e, s| {
                spmm_csr_packed_panel_chunk(
                    ptrs, indices, values, x_pack, width, y_lo, row_start, unit_col_y, cfg, e, s,
                );
            },
            |e, s| {
                spmm_csr_packed_panel_chunk(
                    ptrs,
                    indices,
                    values,
                    x_pack,
                    width,
                    y_hi,
                    row_start + mid,
                    unit_col_y,
                    cfg,
                    e,
                    s,
                );
            },
        );
        return;
    }

    // Specialized const-width micro-kernels (`width == 16` and `width == 32`) give LLVM fixed
    // loop bounds so all `16`/`32` lanes map directly into SIMD registers (NEON / AVX-512).
    match width {
        16 => spmm_csr_packed_leaf_const::<T, P, I, 16>(
            ptrs, indices, values, x_pack, y_panel, row_start, unit_col_y, cfg, exec,
        ),
        32 => spmm_csr_packed_leaf_const::<T, P, I, 32>(
            ptrs, indices, values, x_pack, y_panel, row_start, unit_col_y, cfg, exec,
        ),
        _ => spmm_csr_packed_leaf_general(
            ptrs, indices, values, x_pack, width, y_panel, row_start, cfg, exec,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn spmm_csr_packed_leaf_const<T: KernelScalar, P: SparseIndex, I: SparseIndex, const W: usize>(
    ptrs: &[P],
    indices: &[I],
    values: &[T],
    x_pack: &[T],
    mut y_panel: MatrixViewMut<'_, T>,
    row_start: usize,
    unit_col_y: bool,
    cfg: SpmmChunkCfg<'_, T>,
    exec: Executor<'_>,
) {
    let rows = y_panel.nrows();
    let SpmmChunkCfg {
        conj,
        alpha,
        unit_alpha,
        zero_first,
        cancelled,
        ..
    } = cfg;

    let _ = unit_col_y;

    for off in 0..rows {
        if off % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
            cancelled.store(true, AtomicOrdering::Relaxed);
            return;
        }

        let r = row_start + off;
        let s = ptrs[r].to_usize();
        let e = ptrs[r + 1].to_usize();
        let mut acc = [T::ZERO; W];

        for (&c_raw, &v_raw) in indices[s..e].iter().zip(&values[s..e]) {
            let v = apply_conj(v_raw, conj);
            let x_row = &x_pack[c_raw.to_usize() * W..c_raw.to_usize() * W + W];

            for j in 0..W {
                acc[j] = Arithmetic::mul_add(v, x_row[j], acc[j]);
            }
        }

        if zero_first {
            if unit_alpha {
                for (j, &val) in acc.iter().enumerate() {
                    y_panel[(off, j)] = val;
                }
            } else {
                for (j, &val) in acc.iter().enumerate() {
                    y_panel[(off, j)] = KernelScalar::mul_fast(alpha, val);
                }
            }
        } else if unit_alpha {
            for (j, &val) in acc.iter().enumerate() {
                y_panel[(off, j)] += val;
            }
        } else {
            for (j, &val) in acc.iter().enumerate() {
                y_panel[(off, j)] += KernelScalar::mul_fast(alpha, val);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spmm_csr_packed_leaf_general<T: KernelScalar, P: SparseIndex, I: SparseIndex>(
    ptrs: &[P],
    indices: &[I],
    values: &[T],
    x_pack: &[T],
    width: usize,
    mut y_panel: MatrixViewMut<'_, T>,
    row_start: usize,
    cfg: SpmmChunkCfg<'_, T>,
    exec: Executor<'_>,
) {
    let rows = y_panel.nrows();
    let SpmmChunkCfg {
        conj,
        alpha,
        unit_alpha,
        zero_first,
        cancelled,
        ..
    } = cfg;

    for off in 0..rows {
        if off % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
            cancelled.store(true, AtomicOrdering::Relaxed);
            return;
        }

        let r = row_start + off;
        let s = ptrs[r].to_usize();
        let e = ptrs[r + 1].to_usize();
        let mut acc = [T::ZERO; MAX_PACK_NR];

        for (&c_raw, &v_raw) in indices[s..e].iter().zip(&values[s..e]) {
            let v = apply_conj(v_raw, conj);
            let x_row = &x_pack[c_raw.to_usize() * width..c_raw.to_usize() * width + width];

            for j in 0..width {
                acc[j] = Arithmetic::mul_add(v, x_row[j], acc[j]);
            }
        }

        if zero_first {
            if unit_alpha {
                for (j, &val) in acc.iter().enumerate().take(width) {
                    y_panel[(off, j)] = val;
                }
            } else {
                for (j, &val) in acc.iter().enumerate().take(width) {
                    y_panel[(off, j)] = KernelScalar::mul_fast(alpha, val);
                }
            }
        } else if unit_alpha {
            for (j, &val) in acc.iter().enumerate().take(width) {
                y_panel[(off, j)] += val;
            }
        } else {
            for (j, &val) in acc.iter().enumerate().take(width) {
                y_panel[(off, j)] += KernelScalar::mul_fast(alpha, val);
            }
        }
    }
}

/// Execute packed micro-panel CSR SpMM across all RHS panels `0..nrhs` using caller-provided
/// contiguous scratch slice `x_pack_buf` (`len >= op_cols * min(nrhs, pack_panel_width)`).
#[allow(clippy::too_many_arguments)]
fn spmm_csr_packed_driver<T: KernelScalar, P: SparseIndex, I: SparseIndex>(
    op_rows: usize,
    op_cols: usize,
    ptrs: &[P],
    indices: &[I],
    values: &[T],
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    conj: bool,
    alpha: T,
    accum: Accum,
    x_pack_buf: &mut [T],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let nrhs = x.ncols();
    let panel_w = pack_panel_width::<T>();
    let unit_alpha = alpha == T::ONE;
    let zero_first = accum == Accum::Replace;
    let unit_col_x = x.layout().row_stride() == 1;
    let unit_col_y = y.layout().row_stride() == 1;
    let can_parallel = exec.lanes() > 1
        && !exec.is_in_parallel_scope()
        && values.len().saturating_mul(nrhs) >= PARALLEL_SPMM_MIN_WORK
        && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;
    let run_exec = if can_parallel { exec } else { Executor::Seq };
    let min_chunk_rows = (op_rows / (exec.lanes().max(1) * 4)).clamp(32, 2048);
    let cancelled = AtomicBool::new(false);
    let cfg = SpmmChunkCfg {
        min_chunk_rows,
        conj,
        alpha,
        unit_alpha,
        zero_first,
        cancelled: &cancelled,
    };

    let mut col0 = 0usize;

    while col0 < nrhs {
        let width = (nrhs - col0).min(panel_w);
        let x_pack = &mut x_pack_buf[..op_cols * width];

        pack_rhs_panel_rec(
            x,
            col0,
            width,
            0,
            x_pack,
            unit_col_x,
            &cancelled,
            run_exec,
            MemStack::new(&mut []),
        );

        if cancelled.load(AtomicOrdering::Relaxed) {
            return Err(SolveError::Cancelled);
        }

        let (_, y_rest) = y.reborrow().split_at_columns(col0)?;
        let (y_panel, _) = y_rest.split_at_columns(width)?;

        spmm_csr_packed_panel_chunk(
            ptrs,
            indices,
            values,
            x_pack,
            width,
            y_panel,
            0,
            unit_col_y,
            cfg,
            run_exec,
            MemStack::new(&mut []),
        );

        if cancelled.load(AtomicOrdering::Relaxed) {
            return Err(SolveError::Cancelled);
        }

        col0 += width;
    }

    Ok(())
}

/// 8/4-column register-blocked CSR SpMM over contiguous column-major `X` and `Y`
/// (`x.row_stride() == 1` and `y.row_stride() == 1`), using NNZ-balanced row splits for zero
/// heap allocations without external scratch.
fn spmm_csr_col_major_chunk<T: KernelScalar, I: SparseIndex>(
    effective: CompressedView<'_, T, I>,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    row_start: usize,
    cfg: SpmmChunkCfg<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    let SpmmChunkCfg {
        min_chunk_rows,
        conj,
        alpha,
        unit_alpha,
        zero_first,
        cancelled,
    } = cfg;

    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let rows = y.nrows();
    let nrhs = x.ncols();

    if exec.lanes() > 1 && rows > min_chunk_rows {
        let mid = nnz_balanced_row_split(effective.ptrs(), row_start, rows);
        let Ok((y_lo, y_hi)) = y.split_at_rows(mid) else {
            return;
        };
        exec.join(
            stack,
            |e, s| {
                spmm_csr_col_major_chunk(effective, x, y_lo, row_start, cfg, e, s);
            },
            |e, s| {
                spmm_csr_col_major_chunk(effective, x, y_hi, row_start + mid, cfg, e, s);
            },
        );
        return;
    }

    if exec.lanes() > 1 && nrhs >= 2 {
        let mid = if nrhs >= 16 {
            ((nrhs / 2) / 8 * 8).max(8)
        } else if nrhs >= 8 {
            ((nrhs / 2) / 4 * 4).max(4)
        } else {
            nrhs / 2
        };
        let (Ok((x_lo, x_hi)), Ok((y_lo, y_hi))) =
            (x.split_at_columns(mid), y.split_at_columns(mid))
        else {
            return;
        };
        exec.join(
            stack,
            |e, s| {
                spmm_csr_col_major_chunk(effective, x_lo, y_lo, row_start, cfg, e, s);
            },
            |e, s| {
                spmm_csr_col_major_chunk(effective, x_hi, y_hi, row_start, cfg, e, s);
            },
        );
        return;
    }

    let mut col0 = 0usize;

    while col0 + 8 <= nrhs {
        let (Ok(c0), Ok(c1), Ok(c2), Ok(c3), Ok(c4), Ok(c5), Ok(c6), Ok(c7)) = (
            x.column(col0),
            x.column(col0 + 1),
            x.column(col0 + 2),
            x.column(col0 + 3),
            x.column(col0 + 4),
            x.column(col0 + 5),
            x.column(col0 + 6),
            x.column(col0 + 7),
        ) else {
            return;
        };
        let (Some(x0), Some(x1), Some(x2), Some(x3), Some(x4), Some(x5), Some(x6), Some(x7)) = (
            c0.as_slice(),
            c1.as_slice(),
            c2.as_slice(),
            c3.as_slice(),
            c4.as_slice(),
            c5.as_slice(),
            c6.as_slice(),
            c7.as_slice(),
        ) else {
            return;
        };

        let Ok((_, y_panel)) = y.reborrow().split_at_columns(col0) else {
            return;
        };
        let Ok((mut yc0, r1)) = y_panel.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc1, r2)) = r1.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc2, r3)) = r2.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc3, r4)) = r3.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc4, r5)) = r4.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc5, r6)) = r5.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc6, r7)) = r6.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc7, _)) = r7.split_at_columns(1) else {
            return;
        };
        let (Ok(mut y0v), Ok(mut y1v), Ok(mut y2v), Ok(mut y3v)) = (
            yc0.column_mut(0),
            yc1.column_mut(0),
            yc2.column_mut(0),
            yc3.column_mut(0),
        ) else {
            return;
        };
        let (Ok(mut y4v), Ok(mut y5v), Ok(mut y6v), Ok(mut y7v)) = (
            yc4.column_mut(0),
            yc5.column_mut(0),
            yc6.column_mut(0),
            yc7.column_mut(0),
        ) else {
            return;
        };
        let (Some(y0), Some(y1), Some(y2), Some(y3), Some(y4), Some(y5), Some(y6), Some(y7)) = (
            y0v.as_mut_slice(),
            y1v.as_mut_slice(),
            y2v.as_mut_slice(),
            y3v.as_mut_slice(),
            y4v.as_mut_slice(),
            y5v.as_mut_slice(),
            y6v.as_mut_slice(),
            y7v.as_mut_slice(),
        ) else {
            return;
        };

        for off in 0..rows {
            if off % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (cols, vals) = effective.lane(row_start + off);
            let mut s0 = T::ZERO;
            let mut s1 = T::ZERO;
            let mut s2 = T::ZERO;
            let mut s3 = T::ZERO;
            let mut s4 = T::ZERO;
            let mut s5 = T::ZERO;
            let mut s6 = T::ZERO;
            let mut s7 = T::ZERO;

            for (&c, &v_raw) in cols.iter().zip(vals) {
                let v = apply_conj(v_raw, conj);
                let idx = c.to_usize();
                s0 = Arithmetic::mul_add(v, x0[idx], s0);
                s1 = Arithmetic::mul_add(v, x1[idx], s1);
                s2 = Arithmetic::mul_add(v, x2[idx], s2);
                s3 = Arithmetic::mul_add(v, x3[idx], s3);
                s4 = Arithmetic::mul_add(v, x4[idx], s4);
                s5 = Arithmetic::mul_add(v, x5[idx], s5);
                s6 = Arithmetic::mul_add(v, x6[idx], s6);
                s7 = Arithmetic::mul_add(v, x7[idx], s7);
            }

            if zero_first {
                if unit_alpha {
                    y0[off] = s0;
                    y1[off] = s1;
                    y2[off] = s2;
                    y3[off] = s3;
                    y4[off] = s4;
                    y5[off] = s5;
                    y6[off] = s6;
                    y7[off] = s7;
                } else {
                    y0[off] = KernelScalar::mul_fast(alpha, s0);
                    y1[off] = KernelScalar::mul_fast(alpha, s1);
                    y2[off] = KernelScalar::mul_fast(alpha, s2);
                    y3[off] = KernelScalar::mul_fast(alpha, s3);
                    y4[off] = KernelScalar::mul_fast(alpha, s4);
                    y5[off] = KernelScalar::mul_fast(alpha, s5);
                    y6[off] = KernelScalar::mul_fast(alpha, s6);
                    y7[off] = KernelScalar::mul_fast(alpha, s7);
                }
            } else if unit_alpha {
                y0[off] += s0;
                y1[off] += s1;
                y2[off] += s2;
                y3[off] += s3;
                y4[off] += s4;
                y5[off] += s5;
                y6[off] += s6;
                y7[off] += s7;
            } else {
                y0[off] += KernelScalar::mul_fast(alpha, s0);
                y1[off] += KernelScalar::mul_fast(alpha, s1);
                y2[off] += KernelScalar::mul_fast(alpha, s2);
                y3[off] += KernelScalar::mul_fast(alpha, s3);
                y4[off] += KernelScalar::mul_fast(alpha, s4);
                y5[off] += KernelScalar::mul_fast(alpha, s5);
                y6[off] += KernelScalar::mul_fast(alpha, s6);
                y7[off] += KernelScalar::mul_fast(alpha, s7);
            }
        }

        col0 += 8;
    }

    while col0 + 4 <= nrhs {
        let (Ok(c0), Ok(c1), Ok(c2), Ok(c3)) = (
            x.column(col0),
            x.column(col0 + 1),
            x.column(col0 + 2),
            x.column(col0 + 3),
        ) else {
            return;
        };
        let (Some(x0), Some(x1), Some(x2), Some(x3)) =
            (c0.as_slice(), c1.as_slice(), c2.as_slice(), c3.as_slice())
        else {
            return;
        };

        let Ok((_, y_panel)) = y.reborrow().split_at_columns(col0) else {
            return;
        };
        let Ok((mut yc0, rest1)) = y_panel.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc1, rest2)) = rest1.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc2, rest3)) = rest2.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc3, _)) = rest3.split_at_columns(1) else {
            return;
        };
        let (Ok(mut y0v), Ok(mut y1v), Ok(mut y2v), Ok(mut y3v)) = (
            yc0.column_mut(0),
            yc1.column_mut(0),
            yc2.column_mut(0),
            yc3.column_mut(0),
        ) else {
            return;
        };
        let (Some(y0), Some(y1), Some(y2), Some(y3)) = (
            y0v.as_mut_slice(),
            y1v.as_mut_slice(),
            y2v.as_mut_slice(),
            y3v.as_mut_slice(),
        ) else {
            return;
        };

        for off in 0..rows {
            if off % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (cols, vals) = effective.lane(row_start + off);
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

            if zero_first {
                if unit_alpha {
                    y0[off] = s0;
                    y1[off] = s1;
                    y2[off] = s2;
                    y3[off] = s3;
                } else {
                    y0[off] = KernelScalar::mul_fast(alpha, s0);
                    y1[off] = KernelScalar::mul_fast(alpha, s1);
                    y2[off] = KernelScalar::mul_fast(alpha, s2);
                    y3[off] = KernelScalar::mul_fast(alpha, s3);
                }
            } else if unit_alpha {
                y0[off] += s0;
                y1[off] += s1;
                y2[off] += s2;
                y3[off] += s3;
            } else {
                y0[off] += KernelScalar::mul_fast(alpha, s0);
                y1[off] += KernelScalar::mul_fast(alpha, s1);
                y2[off] += KernelScalar::mul_fast(alpha, s2);
                y3[off] += KernelScalar::mul_fast(alpha, s3);
            }
        }

        col0 += 4;
    }

    for j in col0..nrhs {
        let Ok(xjv) = x.column(j) else {
            return;
        };
        let Some(xj) = xjv.as_slice() else {
            return;
        };
        let Ok(mut yjv) = y.column_mut(j) else {
            return;
        };
        let Some(yj) = yjv.as_mut_slice() else {
            return;
        };

        for (off, dst) in yj.iter_mut().enumerate() {
            if off % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (cols, vals) = effective.lane(row_start + off);
            let mut sum = T::ZERO;

            for (&c, &v_raw) in cols.iter().zip(vals) {
                sum = Arithmetic::mul_add(apply_conj(v_raw, conj), xj[c.to_usize()], sum);
            }

            let val = if unit_alpha {
                sum
            } else {
                KernelScalar::mul_fast(alpha, sum)
            };

            if zero_first {
                *dst = val;
            } else {
                *dst += val;
            }
        }
    }
}

/// 8/4-column register-blocked CSC SpMM over contiguous column-major `X` and `Y`.
fn spmm_csc_col_major_chunk<T: KernelScalar, I: SparseIndex>(
    effective: CompressedView<'_, T, I>,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    cfg: SpmmChunkCfg<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    let SpmmChunkCfg {
        conj,
        alpha,
        unit_alpha,
        zero_first,
        cancelled,
        ..
    } = cfg;

    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let nrhs = x.ncols();

    if exec.lanes() > 1 && nrhs >= 2 {
        let mid = if nrhs >= 16 {
            ((nrhs / 2) / 8 * 8).max(8)
        } else if nrhs >= 8 {
            ((nrhs / 2) / 4 * 4).max(4)
        } else {
            nrhs / 2
        };
        let (Ok((x_lo, x_hi)), Ok((y_lo, y_hi))) =
            (x.split_at_columns(mid), y.split_at_columns(mid))
        else {
            return;
        };
        exec.join(
            stack,
            |e, s| {
                spmm_csc_col_major_chunk(effective, x_lo, y_lo, cfg, e, s);
            },
            |e, s| {
                spmm_csc_col_major_chunk(effective, x_hi, y_hi, cfg, e, s);
            },
        );
        return;
    }

    if zero_first {
        y.fill(T::ZERO);
    }

    let op_cols = effective.ncols();
    let mut col0 = 0usize;

    while col0 + 8 <= nrhs {
        let (Ok(c0), Ok(c1), Ok(c2), Ok(c3), Ok(c4), Ok(c5), Ok(c6), Ok(c7)) = (
            x.column(col0),
            x.column(col0 + 1),
            x.column(col0 + 2),
            x.column(col0 + 3),
            x.column(col0 + 4),
            x.column(col0 + 5),
            x.column(col0 + 6),
            x.column(col0 + 7),
        ) else {
            return;
        };
        let (Some(x0), Some(x1), Some(x2), Some(x3), Some(x4), Some(x5), Some(x6), Some(x7)) = (
            c0.as_slice(),
            c1.as_slice(),
            c2.as_slice(),
            c3.as_slice(),
            c4.as_slice(),
            c5.as_slice(),
            c6.as_slice(),
            c7.as_slice(),
        ) else {
            return;
        };

        let Ok((_, y_panel)) = y.reborrow().split_at_columns(col0) else {
            return;
        };
        let Ok((mut yc0, r1)) = y_panel.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc1, r2)) = r1.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc2, r3)) = r2.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc3, r4)) = r3.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc4, r5)) = r4.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc5, r6)) = r5.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc6, r7)) = r6.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc7, _)) = r7.split_at_columns(1) else {
            return;
        };
        let (Ok(mut y0v), Ok(mut y1v), Ok(mut y2v), Ok(mut y3v)) = (
            yc0.column_mut(0),
            yc1.column_mut(0),
            yc2.column_mut(0),
            yc3.column_mut(0),
        ) else {
            return;
        };
        let (Ok(mut y4v), Ok(mut y5v), Ok(mut y6v), Ok(mut y7v)) = (
            yc4.column_mut(0),
            yc5.column_mut(0),
            yc6.column_mut(0),
            yc7.column_mut(0),
        ) else {
            return;
        };
        let (Some(y0), Some(y1), Some(y2), Some(y3), Some(y4), Some(y5), Some(y6), Some(y7)) = (
            y0v.as_mut_slice(),
            y1v.as_mut_slice(),
            y2v.as_mut_slice(),
            y3v.as_mut_slice(),
            y4v.as_mut_slice(),
            y5v.as_mut_slice(),
            y6v.as_mut_slice(),
            y7v.as_mut_slice(),
        ) else {
            return;
        };

        for c in 0..op_cols {
            if c % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (s0, s1, s2, s3, s4, s5, s6, s7) = if unit_alpha {
                (x0[c], x1[c], x2[c], x3[c], x4[c], x5[c], x6[c], x7[c])
            } else {
                (
                    KernelScalar::mul_fast(alpha, x0[c]),
                    KernelScalar::mul_fast(alpha, x1[c]),
                    KernelScalar::mul_fast(alpha, x2[c]),
                    KernelScalar::mul_fast(alpha, x3[c]),
                    KernelScalar::mul_fast(alpha, x4[c]),
                    KernelScalar::mul_fast(alpha, x5[c]),
                    KernelScalar::mul_fast(alpha, x6[c]),
                    KernelScalar::mul_fast(alpha, x7[c]),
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
                y4[row] = Arithmetic::mul_add(v, s4, y4[row]);
                y5[row] = Arithmetic::mul_add(v, s5, y5[row]);
                y6[row] = Arithmetic::mul_add(v, s6, y6[row]);
                y7[row] = Arithmetic::mul_add(v, s7, y7[row]);
            }
        }

        col0 += 8;
    }

    while col0 + 4 <= nrhs {
        let (Ok(c0), Ok(c1), Ok(c2), Ok(c3)) = (
            x.column(col0),
            x.column(col0 + 1),
            x.column(col0 + 2),
            x.column(col0 + 3),
        ) else {
            return;
        };
        let (Some(x0), Some(x1), Some(x2), Some(x3)) =
            (c0.as_slice(), c1.as_slice(), c2.as_slice(), c3.as_slice())
        else {
            return;
        };

        let Ok((_, y_panel)) = y.reborrow().split_at_columns(col0) else {
            return;
        };
        let Ok((mut yc0, rest1)) = y_panel.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc1, rest2)) = rest1.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc2, rest3)) = rest2.split_at_columns(1) else {
            return;
        };
        let Ok((mut yc3, _)) = rest3.split_at_columns(1) else {
            return;
        };
        let (Ok(mut y0v), Ok(mut y1v), Ok(mut y2v), Ok(mut y3v)) = (
            yc0.column_mut(0),
            yc1.column_mut(0),
            yc2.column_mut(0),
            yc3.column_mut(0),
        ) else {
            return;
        };
        let (Some(y0), Some(y1), Some(y2), Some(y3)) = (
            y0v.as_mut_slice(),
            y1v.as_mut_slice(),
            y2v.as_mut_slice(),
            y3v.as_mut_slice(),
        ) else {
            return;
        };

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
        let Ok(xjv) = x.column(j) else {
            return;
        };
        let Some(xj) = xjv.as_slice() else {
            return;
        };
        let Ok(mut yjv) = y.column_mut(j) else {
            return;
        };
        let Some(yj) = yjv.as_mut_slice() else {
            return;
        };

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

/// NNZ-balanced parallel row-chunked CSR SpMM over contiguous row-major `X` and `Y` (`cs == 1`),
/// dispatching each row's contiguous update through SIMD `axpy_contiguous`.
fn spmm_csr_row_major_chunk<T: KernelScalar, I: SparseIndex>(
    effective: CompressedView<'_, T, I>,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    row_start: usize,
    cfg: SpmmChunkCfg<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    let SpmmChunkCfg {
        min_chunk_rows,
        conj,
        alpha,
        unit_alpha,
        zero_first,
        cancelled,
    } = cfg;

    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let rows = y.nrows();

    if exec.lanes() > 1 && rows > min_chunk_rows {
        let mid = nnz_balanced_row_split(effective.ptrs(), row_start, rows);
        let Ok((y_lo, y_hi)) = y.split_at_rows(mid) else {
            return;
        };
        exec.join(
            stack,
            |e, s| {
                spmm_csr_row_major_chunk(effective, x, y_lo, row_start, cfg, e, s);
            },
            |e, s| {
                spmm_csr_row_major_chunk(effective, x, y_hi, row_start + mid, cfg, e, s);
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
        let Ok(mut y_row_view) = y.row_mut(off) else {
            return;
        };
        let Some(y_row) = y_row_view.as_mut_slice() else {
            return;
        };

        if zero_first {
            y_row.fill(T::ZERO);
        }

        for (&c, &v) in cols.iter().zip(vals) {
            let av = if unit_alpha {
                apply_conj(v, conj)
            } else {
                KernelScalar::mul_fast(alpha, apply_conj(v, conj))
            };

            if let Ok(x_rv) = x.row(c.to_usize())
                && let Some(x_row) = x_rv.as_slice()
            {
                let _ = axpy_contiguous(av, x_row, y_row);
            }
        }
    }
}

/// Parallel column-block-partitioned CSC SpMM for row-major or general strided `X` and `Y`.
fn spmm_csc_general_col_chunk<T: KernelScalar, I: SparseIndex>(
    effective: CompressedView<'_, T, I>,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    unit_row_slices: bool,
    cfg: SpmmChunkCfg<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    let SpmmChunkCfg {
        conj,
        alpha,
        unit_alpha,
        zero_first,
        cancelled,
        ..
    } = cfg;

    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let nrhs = x.ncols();

    if exec.lanes() > 1 && nrhs >= 2 {
        let mid = nrhs / 2;
        let (Ok((x_lo, x_hi)), Ok((y_lo, y_hi))) =
            (x.split_at_columns(mid), y.split_at_columns(mid))
        else {
            return;
        };
        exec.join(
            stack,
            |e, s| {
                spmm_csc_general_col_chunk(effective, x_lo, y_lo, unit_row_slices, cfg, e, s);
            },
            |e, s| {
                spmm_csc_general_col_chunk(effective, x_hi, y_hi, unit_row_slices, cfg, e, s);
            },
        );
        return;
    }

    if zero_first {
        y.fill(T::ZERO);
    }

    let op_cols = effective.ncols();

    for c in 0..op_cols {
        if c % 128 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
            cancelled.store(true, AtomicOrdering::Relaxed);
            return;
        }

        let (rows, vals) = effective.lane(c);

        if unit_row_slices {
            if let Ok(x_rv) = x.row(c)
                && let Some(x_row) = x_rv.as_slice()
            {
                for (&r, &v) in rows.iter().zip(vals) {
                    let av = if unit_alpha {
                        apply_conj(v, conj)
                    } else {
                        KernelScalar::mul_fast(alpha, apply_conj(v, conj))
                    };

                    if let Ok(mut y_rv) = y.row_mut(r.to_usize())
                        && let Some(y_row) = y_rv.as_mut_slice()
                    {
                        let _ = axpy_contiguous(av, x_row, y_row);
                    }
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

/// NNZ-balanced parallel row-chunked CSR SpMM over general strided `X` and `Y`.
fn spmm_csr_strided_row_chunk<T: KernelScalar, I: SparseIndex>(
    effective: CompressedView<'_, T, I>,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    row_start: usize,
    cfg: SpmmChunkCfg<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    let SpmmChunkCfg {
        min_chunk_rows,
        conj,
        alpha,
        unit_alpha,
        cancelled,
        ..
    } = cfg;

    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let rows = y.nrows();

    if exec.lanes() > 1 && rows > min_chunk_rows {
        let mid = nnz_balanced_row_split(effective.ptrs(), row_start, rows);
        let Ok((y_lo, y_hi)) = y.split_at_rows(mid) else {
            return;
        };
        exec.join(
            stack,
            |e, s| {
                spmm_csr_strided_row_chunk(effective, x, y_lo, row_start, cfg, e, s);
            },
            |e, s| {
                spmm_csr_strided_row_chunk(effective, x, y_hi, row_start + mid, cfg, e, s);
            },
        );
        return;
    }

    let nrhs = x.ncols();

    for off in 0..rows {
        if off % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
            cancelled.store(true, AtomicOrdering::Relaxed);
            return;
        }

        let (cols, vals) = effective.lane(row_start + off);

        for (&c, &v) in cols.iter().zip(vals) {
            let av = if unit_alpha {
                apply_conj(v, conj)
            } else {
                KernelScalar::mul_fast(alpha, apply_conj(v, conj))
            };
            let col = c.to_usize();

            for j in 0..nrhs {
                y[(off, j)] = Arithmetic::mul_add(av, x[(col, j)], y[(off, j)]);
            }
        }
    }
}

/// Scale `y *= beta` in place, parallelizing across disjoint column or row partitions when large.
fn scale_matrix_in_place<T: KernelScalar>(
    mut y: MatrixViewMut<'_, T>,
    beta: T,
    cancelled: &AtomicBool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let (rows, cols) = y.shape();

    if exec.lanes() > 1 && cols >= 2 && rows.saturating_mul(cols) >= PARALLEL_SPMM_MIN_WORK {
        let mid = cols / 2;
        let Ok((y_lo, y_hi)) = y.split_at_columns(mid) else {
            return;
        };
        exec.join(
            stack,
            |e, s| scale_matrix_in_place(y_lo, beta, cancelled, e, s),
            |e, s| scale_matrix_in_place(y_hi, beta, cancelled, e, s),
        );
        return;
    }

    if exec.lanes() > 1 && rows >= 256 && rows.saturating_mul(cols) >= PARALLEL_SPMM_MIN_WORK {
        let mid = rows / 2;
        let Ok((y_lo, y_hi)) = y.split_at_rows(mid) else {
            return;
        };
        exec.join(
            stack,
            |e, s| scale_matrix_in_place(y_lo, beta, cancelled, e, s),
            |e, s| scale_matrix_in_place(y_hi, beta, cancelled, e, s),
        );
        return;
    }

    if let Some(slice) = y.as_col_major_slice_mut() {
        for (idx, dst) in slice.iter_mut().enumerate() {
            if idx.is_multiple_of(4096)
                && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled())
            {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            *dst *= beta;
        }
    } else if let Some(slice) = y.as_row_major_slice_mut() {
        for (idx, dst) in slice.iter_mut().enumerate() {
            if idx.is_multiple_of(4096)
                && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled())
            {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            *dst *= beta;
        }
    } else {
        for r in 0..rows {
            if r.is_multiple_of(128)
                && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled())
            {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            for c in 0..cols {
                y[(r, c)] *= beta;
            }
        }
    }
}

/// Compute `Y = alpha * op(A) * X` (`Accum::Replace`) or `Y += alpha * op(A) * X` (`Accum::Add`).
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

/// Compute `Y = alpha * op(A) * X + beta * Y` sequentially using [`Executor::Seq`].
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `x.nrows()` does not match the column count of
/// `op(A)` or `y.shape()` does not match `(op(A).nrows(), x.ncols())`.
pub fn spmm_scaled<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    trans: ConjTrans,
    x: MatrixView<'_, T>,
    y: MatrixViewMut<'_, T>,
    alpha: T,
    beta: T,
) -> Result<(), SolveError> {
    spmm_scaled_with_executor(a, trans, x, y, alpha, beta, Executor::Seq)
}

/// Compute `Y = alpha * op(A) * X` (`Accum::Replace`) or `Y += alpha * op(A) * X` (`Accum::Add`)
/// using the row-major packed micro-panel kernel backed by reusable [`SpmmWorkspace<T>`]
/// (**zero warm-loop heap allocations**).
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled, or
/// [`SolveError::DimensionMismatch`] if `x` or `y` dimensions do not match `op(A)`.
#[allow(clippy::too_many_arguments)]
pub fn spmm_with_workspace<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    trans: ConjTrans,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    ws: &mut SpmmWorkspace<T>,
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

    if effective.major() == Major::Row
        && nrhs >= 4
        && alpha != T::ZERO
        && a.nnz() > 0
        && op_cols > 0
        && !(x.layout().col_stride() == 1 && y.layout().col_stride() == 1)
        && !sparse_needs_extended(a, alpha, op_cols, x.iter().copied())
    {
        let width = nrhs.min(pack_panel_width::<T>());
        let pack_buf = ws.ensure_len(op_cols * width);

        return spmm_csr_packed_driver(
            op_rows,
            op_cols,
            effective.ptrs(),
            effective.indices(),
            effective.values(),
            x,
            y.reborrow(),
            trans == ConjTrans::ConjTrans,
            alpha,
            accum,
            pack_buf,
            exec,
        );
    }

    spmm_with_executor(a, trans, x, y, accum, alpha, exec)
}

/// Compute `Y = alpha * op(A) * X + beta * Y` using the row-major packed micro-panel kernel backed
/// by reusable [`SpmmWorkspace<T>`] (**zero warm-loop heap allocations**).
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if cancelled, or [`SolveError::DimensionMismatch`] if `x`
/// or `y` dimensions mismatch `op(A)`.
#[allow(clippy::too_many_arguments)]
pub fn spmm_scaled_with_workspace<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    trans: ConjTrans,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    alpha: T,
    beta: T,
    exec: Executor<'_>,
    ws: &mut SpmmWorkspace<T>,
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

    if beta == T::ZERO {
        return spmm_with_workspace(a, trans, x, y, Accum::Replace, alpha, exec, ws);
    }

    if beta == T::ONE {
        return spmm_with_workspace(a, trans, x, y, Accum::Add, alpha, exec, ws);
    }

    let can_parallel = exec.lanes() > 1
        && !exec.is_in_parallel_scope()
        && op_rows.saturating_mul(nrhs) >= PARALLEL_SPMM_MIN_WORK
        && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;
    let run_exec = if can_parallel { exec } else { Executor::Seq };
    let cancelled = AtomicBool::new(false);

    scale_matrix_in_place(
        y.reborrow(),
        beta,
        &cancelled,
        run_exec,
        MemStack::new(&mut []),
    );

    if cancelled.load(AtomicOrdering::Relaxed) {
        return Err(SolveError::Cancelled);
    }

    if alpha == T::ZERO {
        return Ok(());
    }

    spmm_with_workspace(a, trans, x, y, Accum::Add, alpha, exec, ws)
}

/// Compute `Y = alpha * op(A) * X` (`Accum::Replace`) or `Y += alpha * op(A) * X` (`Accum::Add`)
/// using caller-owned [`MemStack`] scratch sized via [`spmm_packed_scratch_req`] (**zero heap
/// allocations**).
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] on shape
/// mismatch, or [`SolveError::InsufficientScratch`] if `stack` cannot satisfy
/// [`spmm_packed_scratch_req`].
#[allow(clippy::too_many_arguments)]
pub fn spmm_with_scratch<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    trans: ConjTrans,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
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

    if effective.major() == Major::Row
        && nrhs >= 4
        && alpha != T::ZERO
        && a.nnz() > 0
        && op_cols > 0
        && !(x.layout().col_stride() == 1 && y.layout().col_stride() == 1)
        && !sparse_needs_extended(a, alpha, op_cols, x.iter().copied())
    {
        let width = nrhs.min(pack_panel_width::<T>());
        let req = spmm_packed_scratch_req::<T>(op_cols, nrhs);

        if stack.can_hold(req) {
            let (mut pack_buf, _) =
                stack.make_aligned_with::<T>(op_cols * width, LANE_ALIGN, |_| T::ZERO);

            return spmm_csr_packed_driver(
                op_rows,
                op_cols,
                effective.ptrs(),
                effective.indices(),
                effective.values(),
                x,
                y.reborrow(),
                trans == ConjTrans::ConjTrans,
                alpha,
                accum,
                &mut pack_buf,
                exec,
            );
        }
    }

    spmm_with_executor(a, trans, x, y, accum, alpha, exec)
}

/// Compute `Y = alpha * op(A) * X + beta * Y` using the supplied [`Executor`] for cooperative
/// cancellation and deterministic multi-lane parallel execution.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled via `exec`, or
/// [`SolveError::DimensionMismatch`] if `x.nrows()` does not match the column count of `op(A)` or
/// `y.shape()` does not match `(op(A).nrows(), x.ncols())`.
pub fn spmm_scaled_with_executor<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    trans: ConjTrans,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    alpha: T,
    beta: T,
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

    if beta == T::ZERO {
        return spmm_with_executor(a, trans, x, y, Accum::Replace, alpha, exec);
    }

    if beta == T::ONE {
        return spmm_with_executor(a, trans, x, y, Accum::Add, alpha, exec);
    }

    let can_parallel = exec.lanes() > 1
        && !exec.is_in_parallel_scope()
        && op_rows.saturating_mul(nrhs) >= PARALLEL_SPMM_MIN_WORK
        && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;
    let run_exec = if can_parallel { exec } else { Executor::Seq };
    let cancelled = AtomicBool::new(false);

    scale_matrix_in_place(
        y.reborrow(),
        beta,
        &cancelled,
        run_exec,
        MemStack::new(&mut []),
    );

    if cancelled.load(AtomicOrdering::Relaxed) {
        return Err(SolveError::Cancelled);
    }

    if alpha == T::ZERO {
        return Ok(());
    }

    spmm_with_executor(a, trans, x, y, Accum::Add, alpha, exec)
}

/// Compute `Y = alpha * op(A) * X` (`Accum::Replace`) or `Y += alpha * op(A) * X` (`Accum::Add`)
/// using the supplied [`Executor`] with zero heap allocations.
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

    if nrhs == 1 {
        return spmv_with_executor(a, trans, x.column(0)?, y.column_mut(0)?, accum, alpha, exec);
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

    if op_cols == 0 || a.nnz() == 0 {
        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }

        return Ok(());
    }

    let conj = trans == ConjTrans::ConjTrans;
    let unit_alpha = alpha == T::ONE;
    let zero_first = accum == Accum::Replace;
    let y_layout = y.layout();
    let x_layout = x.layout();
    let unit_col_slices = y_layout.row_stride() == 1 && x_layout.row_stride() == 1;
    let unit_row_slices = y_layout.col_stride() == 1 && x_layout.col_stride() == 1;

    // For compact column counts fitting in a stack-allocated micro-panel (zero heap allocations!),
    // engage the row-major packed kernel directly.
    let pack_w = nrhs.min(pack_panel_width::<T>());

    if effective.major() == Major::Row
        && !unit_row_slices
        && nrhs >= 4
        && op_cols.saturating_mul(pack_w) <= STACK_PACK_CAP
    {
        let mut stack_pack = [T::ZERO; STACK_PACK_CAP];

        return spmm_csr_packed_driver(
            op_rows,
            op_cols,
            effective.ptrs(),
            effective.indices(),
            effective.values(),
            x,
            y,
            conj,
            alpha,
            accum,
            &mut stack_pack[..op_cols * pack_w],
            exec,
        );
    }

    let can_parallel = exec.lanes() > 1
        && !exec.is_in_parallel_scope()
        && effective.nnz().saturating_mul(nrhs) >= PARALLEL_SPMM_MIN_WORK
        && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;
    let run_exec = if can_parallel { exec } else { Executor::Seq };

    if unit_col_slices {
        let cancelled = AtomicBool::new(false);
        let min_chunk_rows = (op_rows / (exec.lanes() * 2)).clamp(64, 2048);
        let cfg = SpmmChunkCfg {
            min_chunk_rows,
            conj,
            alpha,
            unit_alpha,
            zero_first,
            cancelled: &cancelled,
        };

        match effective.major() {
            Major::Row => {
                spmm_csr_col_major_chunk(effective, x, y, 0, cfg, run_exec, MemStack::new(&mut []));
            }
            Major::Col => {
                spmm_csc_col_major_chunk(effective, x, y, cfg, run_exec, MemStack::new(&mut []));
            }
        }

        if cancelled.load(AtomicOrdering::Relaxed) {
            return Err(SolveError::Cancelled);
        }

        return Ok(());
    }

    let col_major_y = y_layout.row_stride().unsigned_abs() < y_layout.col_stride().unsigned_abs();

    if col_major_y && !can_parallel {
        if zero_first {
            y.fill(T::ZERO);
        }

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
            if unit_row_slices && can_parallel && op_rows >= 2 {
                let min_chunk_rows = (op_rows / (exec.lanes() * 2)).clamp(64, 2048);
                let cancelled = AtomicBool::new(false);
                let cfg = SpmmChunkCfg {
                    min_chunk_rows,
                    conj,
                    alpha,
                    unit_alpha,
                    zero_first,
                    cancelled: &cancelled,
                };
                spmm_csr_row_major_chunk(effective, x, y, 0, cfg, run_exec, MemStack::new(&mut []));

                if cancelled.load(AtomicOrdering::Relaxed) {
                    return Err(SolveError::Cancelled);
                }

                return Ok(());
            }

            if zero_first {
                y.fill(T::ZERO);
            }

            if !unit_row_slices && can_parallel && op_rows >= 2 {
                let min_chunk_rows = (op_rows / (exec.lanes() * 2)).clamp(64, 2048);
                let cancelled = AtomicBool::new(false);
                let cfg = SpmmChunkCfg {
                    min_chunk_rows,
                    conj,
                    alpha,
                    unit_alpha,
                    zero_first,
                    cancelled: &cancelled,
                };
                spmm_csr_strided_row_chunk(
                    effective,
                    x,
                    y,
                    0,
                    cfg,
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

                    if let Some(y_row) = y_row_view.as_mut_slice() {
                        for (&c, &v) in cols.iter().zip(vals) {
                            let av = if unit_alpha {
                                apply_conj(v, conj)
                            } else {
                                KernelScalar::mul_fast(alpha, apply_conj(v, conj))
                            };

                            if let Some(x_row) = x.row(c.to_usize())?.as_slice() {
                                let _ = axpy_contiguous(av, x_row, y_row);
                            }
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
            let cancelled = AtomicBool::new(false);
            let cfg = SpmmChunkCfg {
                min_chunk_rows: 0,
                conj,
                alpha,
                unit_alpha,
                zero_first,
                cancelled: &cancelled,
            };
            spmm_csc_general_col_chunk(
                effective,
                x,
                y,
                unit_row_slices,
                cfg,
                run_exec,
                MemStack::new(&mut []),
            );

            if cancelled.load(AtomicOrdering::Relaxed) {
                return Err(SolveError::Cancelled);
            }
        }
    }

    Ok(())
}

/// Compute `Y = alpha * op(A) * X` (`Accum::Replace`) or `Y += alpha * op(A) * X` (`Accum::Add`)
/// for a decoupled `(P, I)` CSR matrix [`CsrView<'_, T, P, I>`].
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if cancelled, or [`SolveError::DimensionMismatch`] if `x`
/// or `y` shapes do not match `op(A)`.
pub fn spmm_csr_decoupled_with_executor<T: KernelScalar, P: SparseIndex, I: SparseIndex>(
    a: CsrView<'_, T, P, I>,
    trans: ConjTrans,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let (op_rows, op_cols) = match trans {
        ConjTrans::NoTrans => a.shape(),
        ConjTrans::Trans | ConjTrans::ConjTrans => (a.ncols(), a.nrows()),
    };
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

    if trans == ConjTrans::NoTrans
        && nrhs >= 4
        && alpha != T::ZERO
        && a.nnz() > 0
        && op_cols > 0
        && !csr_decoupled_needs_extended(a, alpha, op_cols, x.iter().copied())
    {
        let width = nrhs.min(pack_panel_width::<T>());
        let mut pack_buf = vec![T::ZERO; op_cols * width];

        return spmm_csr_packed_driver(
            op_rows,
            op_cols,
            a.ptrs(),
            a.indices(),
            a.values(),
            x,
            y,
            false,
            alpha,
            accum,
            &mut pack_buf,
            exec,
        );
    }

    for j in 0..nrhs {
        spmv_csr_decoupled_with_executor(
            a,
            trans,
            x.column(j)?,
            y.column_mut(j)?,
            accum,
            alpha,
            exec,
        )?;
    }

    Ok(())
}
