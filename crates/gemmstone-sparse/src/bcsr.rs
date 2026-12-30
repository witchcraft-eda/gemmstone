//! Block Compressed Sparse Row (`BCSR`) matrix storage ([`BcsrMat`]) with decoupled `(P, I)`
//! indexing and register-blocked unrolled micro-kernels for `2×2`, `3×3`, `4×4`, and `6×6`
//! dense blocks plus general `R×C` fallback and zero-allocation warm `SpMV`.
#![forbid(unsafe_code)]

use crate::compressed::{CompressedMat, CompressedPattern, CompressedView, Major};
use crate::decoupled::CsrView;
use crate::index::SparseIndex;
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Executor, KernelScalar, LinOp, MatrixView, MatrixViewMut,
    MemStack, SolveError, StackReq, StructureError, VectorView, VectorViewMut,
};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

/// Minimum scalar nonzeros stored in BCSR blocks before engaging multi-lane parallel SpMV.
const BCSR_PARALLEL_MIN_SCALARS: usize = 16_384;

/// Block Compressed Sparse Row (`BCSR`) matrix storing dense `block_rows × block_cols` sub-blocks
/// in contiguous row-major layout per block.
///
/// Supports decoupled major block-row pointers `P` (default `usize`; e.g. `u64`) and minor
/// block-column indices `I` (default `usize`; e.g. `u32`). Matrices whose scalar dimensions are
/// not exact multiples of `(block_rows, block_cols)` are padded with zeros in the trailing edge
/// blocks while preserving exact logical `(nrows, ncols)` dimensions.
#[derive(Clone, Debug, PartialEq)]
pub struct BcsrMat<T, P: SparseIndex = usize, I: SparseIndex = usize> {
    nrows: usize,
    ncols: usize,
    block_rows: usize,
    block_cols: usize,
    num_block_rows: usize,
    num_block_cols: usize,
    block_ptrs: Vec<P>,
    block_col_idx: Vec<I>,
    values: Vec<T>,
}

impl<T, P: SparseIndex, I: SparseIndex> BcsrMat<T, P, I> {
    /// Validate and construct a [`BcsrMat`] from raw block-CSR buffers.
    ///
    /// Each block `b` stores `block_rows * block_cols` scalars in row-major order starting at
    /// `values[b * block_rows * block_cols]`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `block_rows == 0` or `block_cols == 0`, or
    /// [`SolveError::Structure`] if block pointers, column indices, or value length are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        nrows: usize,
        ncols: usize,
        block_rows: usize,
        block_cols: usize,
        block_ptrs: Vec<P>,
        block_col_idx: Vec<I>,
        values: Vec<T>,
    ) -> Result<Self, SolveError> {
        if block_rows == 0 || block_cols == 0 {
            return Err(SolveError::InvalidOption {
                name: "block_dims",
                requirement: "block_rows >= 1 and block_cols >= 1",
            });
        }

        let num_block_rows = nrows.div_ceil(block_rows);
        let num_block_cols = ncols.div_ceil(block_cols);

        if block_ptrs.len() != num_block_rows + 1 {
            return Err(StructureError::InvalidPointerLength {
                expected: num_block_rows + 1,
                actual: block_ptrs.len(),
            }
            .into());
        }

        let nblocks = block_col_idx.len();
        let block_elems = block_rows
            .checked_mul(block_cols)
            .ok_or(SolveError::OutOfRange)?;
        let expected_vals = nblocks
            .checked_mul(block_elems)
            .ok_or(SolveError::OutOfRange)?;

        if values.len() != expected_vals {
            return Err(StructureError::PointerValueMismatch {
                ptr_nnz: expected_vals,
                values_len: values.len(),
            }
            .into());
        }

        let first = block_ptrs[0]
            .try_to_usize()
            .ok_or(StructureError::IndexOverflow)?;

        if first != 0 {
            return Err(StructureError::FirstPointerNotZero { actual: first }.into());
        }

        let mut prev_ptr = 0usize;

        for (br, &p) in block_ptrs.iter().enumerate().skip(1) {
            let cur = p.try_to_usize().ok_or(StructureError::IndexOverflow)?;

            if cur < prev_ptr {
                return Err(StructureError::NonMonotonicPointers {
                    lane: br - 1,
                    prev: prev_ptr,
                    next: cur,
                }
                .into());
            }

            if cur > nblocks {
                return Err(StructureError::PointerIndexMismatch {
                    ptr_nnz: cur,
                    indices_len: nblocks,
                }
                .into());
            }

            let mut prev_bc: Option<usize> = None;

            for &bc_raw in &block_col_idx[prev_ptr..cur] {
                let bc = bc_raw.try_to_usize().ok_or(StructureError::IndexOverflow)?;

                if bc >= num_block_cols {
                    return Err(StructureError::IndexOutOfBounds {
                        index: bc,
                        bound: num_block_cols,
                    }
                    .into());
                }

                if let Some(pbc) = prev_bc {
                    if bc == pbc {
                        return Err(StructureError::DuplicateIndex {
                            lane: br - 1,
                            index: bc,
                        }
                        .into());
                    }

                    if bc < pbc {
                        return Err(StructureError::UnsortedIndices { lane: br - 1 }.into());
                    }
                }

                prev_bc = Some(bc);
            }

            prev_ptr = cur;
        }

        if prev_ptr != nblocks {
            return Err(StructureError::PointerIndexMismatch {
                ptr_nnz: prev_ptr,
                indices_len: nblocks,
            }
            .into());
        }

        Ok(Self {
            nrows,
            ncols,
            block_rows,
            block_cols,
            num_block_rows,
            num_block_cols,
            block_ptrs,
            block_col_idx,
            values,
        })
    }

    /// Logical scalar row count.
    #[inline]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Logical scalar column count.
    #[inline]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Logical scalar dimensions `(nrows, ncols)`.
    #[inline]
    pub const fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Block height `R`.
    #[inline]
    pub const fn block_rows(&self) -> usize {
        self.block_rows
    }

    /// Block width `C`.
    #[inline]
    pub const fn block_cols(&self) -> usize {
        self.block_cols
    }

    /// Number of block rows `ceil(nrows / R)`.
    #[inline]
    pub const fn num_block_rows(&self) -> usize {
        self.num_block_rows
    }

    /// Number of block columns `ceil(ncols / C)`.
    #[inline]
    pub const fn num_block_cols(&self) -> usize {
        self.num_block_cols
    }

    /// Number of stored nonzero dense blocks.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.block_col_idx.len()
    }

    /// Total scalar entries stored across all blocks (`num_blocks * R * C`).
    #[inline]
    pub fn stored_scalars(&self) -> usize {
        self.values.len()
    }

    /// Block row pointers (`len == num_block_rows + 1`).
    #[inline]
    pub fn block_ptrs(&self) -> &[P] {
        &self.block_ptrs
    }

    /// Minor block-column indices (`len == num_blocks`).
    #[inline]
    pub fn block_col_idx(&self) -> &[I] {
        &self.block_col_idx
    }

    /// Contiguous row-major block value storage (`len == num_blocks * R * C`).
    #[inline]
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// Mutable access to contiguous row-major block value storage.
    #[inline]
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }
}

impl<T: KernelScalar, P: SparseIndex, I: SparseIndex> BcsrMat<T, P, I> {
    /// Convert any [`CompressedView<'_, T, Isrc>`] (CSR or CSC) into a [`BcsrMat<T, P, I>`] with
    /// dense block dimensions `(block_rows, block_cols)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `block_rows == 0` or `block_cols == 0`, or
    /// [`SolveError`] if CSC→CSR conversion fails or indices overflow `P` / `I`.
    pub fn from_compressed<Isrc: SparseIndex>(
        view: CompressedView<'_, T, Isrc>,
        block_rows: usize,
        block_cols: usize,
    ) -> Result<Self, SolveError> {
        let owned_csr;
        let csr = if view.major() == Major::Row {
            view
        } else {
            owned_csr = view.to_csr()?;
            owned_csr.as_view()
        };

        Self::from_row_iter(csr.nrows(), csr.ncols(), block_rows, block_cols, |r, f| {
            let (cols, vals) = csr.lane(r);

            for (&c, &v) in cols.iter().zip(vals.iter()) {
                f(c.to_usize(), v);
            }
        })
    }

    /// Convert a decoupled [`CsrView<'_, T, Psrc, Isrc>`] into a [`BcsrMat<T, P, I>`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `block_rows == 0` or `block_cols == 0`, or
    /// [`SolveError`] if indices overflow `P` / `I`.
    pub fn from_csr_decoupled<Psrc: SparseIndex, Isrc: SparseIndex>(
        view: CsrView<'_, T, Psrc, Isrc>,
        block_rows: usize,
        block_cols: usize,
    ) -> Result<Self, SolveError> {
        Self::from_row_iter(
            view.nrows(),
            view.ncols(),
            block_rows,
            block_cols,
            |r, f| {
                let (cols, vals) = view.row(r);

                for (&c, &v) in cols.iter().zip(vals.iter()) {
                    f(c.to_usize(), v);
                }
            },
        )
    }

    fn from_row_iter(
        nrows: usize,
        ncols: usize,
        block_rows: usize,
        block_cols: usize,
        visit_row: impl Fn(usize, &mut dyn FnMut(usize, T)),
    ) -> Result<Self, SolveError> {
        if block_rows == 0 || block_cols == 0 {
            return Err(SolveError::InvalidOption {
                name: "block_dims",
                requirement: "block_rows >= 1 and block_cols >= 1",
            });
        }

        let num_block_rows = nrows.div_ceil(block_rows);
        let num_block_cols = ncols.div_ceil(block_cols);
        let block_elems = block_rows
            .checked_mul(block_cols)
            .ok_or(SolveError::OutOfRange)?;

        if num_block_cols > I::MAX_USIZE {
            return Err(StructureError::IndexOverflow.into());
        }

        let mut block_ptrs: Vec<P> = Vec::with_capacity(num_block_rows + 1);
        block_ptrs.push(P::zero());

        let mut block_col_idx: Vec<I> = Vec::new();
        let mut values: Vec<T> = Vec::new();

        // Reusable marker array mapping block column -> local position within current block row.
        let mut marker = vec![usize::MAX; num_block_cols];
        let mut touched: Vec<usize> = Vec::new();

        for br in 0..num_block_rows {
            let r_start = br * block_rows;
            let r_end = (r_start + block_rows).min(nrows);
            touched.clear();

            for r in r_start..r_end {
                visit_row(r, &mut |c, _| {
                    let bc = c / block_cols;

                    if marker[bc] == usize::MAX {
                        marker[bc] = 0;
                        touched.push(bc);
                    }
                });
            }

            touched.sort_unstable();

            let row_block_base = block_col_idx.len();

            for (local_idx, &bc) in touched.iter().enumerate() {
                marker[bc] = local_idx;
                let bc_i = I::try_from_usize(bc).ok_or(StructureError::IndexOverflow)?;
                block_col_idx.push(bc_i);
            }

            let new_vals_len = values
                .len()
                .checked_add(
                    touched
                        .len()
                        .checked_mul(block_elems)
                        .ok_or(SolveError::OutOfRange)?,
                )
                .ok_or(SolveError::OutOfRange)?;
            values.resize(new_vals_len, T::ZERO);

            for r in r_start..r_end {
                let lr = r - r_start;
                visit_row(r, &mut |c, v| {
                    let bc = c / block_cols;
                    let lc = c - bc * block_cols;
                    let blk = row_block_base + marker[bc];
                    values[blk * block_elems + lr * block_cols + lc] += v;
                });
            }

            for &bc in &touched {
                marker[bc] = usize::MAX;
            }

            let ptr_p =
                P::try_from_usize(block_col_idx.len()).ok_or(StructureError::IndexOverflow)?;
            block_ptrs.push(ptr_p);
        }

        Ok(Self {
            nrows,
            ncols,
            block_rows,
            block_cols,
            num_block_rows,
            num_block_cols,
            block_ptrs,
            block_col_idx,
            values,
        })
    }

    /// Convert this [`BcsrMat`] back to a standard row-major [`CompressedMat<T, Iout>`], dropping
    /// padded zero entries outside `(nrows, ncols)` and explicit zero padding within blocks.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError`] if dimensions or `nnz` overflow `Iout`.
    pub fn to_compressed<Iout: SparseIndex>(
        &self,
    ) -> Result<CompressedMat<T, Iout>, StructureError> {
        let block_elems = self.block_rows * self.block_cols;
        let mut ptrs: Vec<Iout> = Vec::with_capacity(self.nrows + 1);
        let mut indices: Vec<Iout> = Vec::new();
        let mut vals: Vec<T> = Vec::new();
        ptrs.push(Iout::zero());

        for br in 0..self.num_block_rows {
            let b_start = self.block_ptrs[br].to_usize();
            let b_end = self.block_ptrs[br + 1].to_usize();
            let r_base = br * self.block_rows;
            let r_lim = (self.nrows - r_base).min(self.block_rows);

            for lr in 0..r_lim {
                for b in b_start..b_end {
                    let bc = self.block_col_idx[b].to_usize();
                    let c_base = bc * self.block_cols;
                    let c_lim = (self.ncols - c_base).min(self.block_cols);
                    let row_off = b * block_elems + lr * self.block_cols;

                    for lc in 0..c_lim {
                        let v = self.values[row_off + lc];

                        if v != T::ZERO {
                            let col = c_base + lc;
                            let col_i =
                                Iout::try_from_usize(col).ok_or(StructureError::IndexOverflow)?;
                            indices.push(col_i);
                            vals.push(v);
                        }
                    }
                }

                let p_i =
                    Iout::try_from_usize(indices.len()).ok_or(StructureError::IndexOverflow)?;
                ptrs.push(p_i);
            }
        }

        let pattern = CompressedPattern::new(Major::Row, self.nrows, self.ncols, ptrs, indices)?;
        CompressedMat::from_pattern_and_values(pattern, vals)
    }

    /// Execute `y = alpha * op(A) * x` (`Accum::Replace`) or `y += alpha * op(A) * x`
    /// (`Accum::Add`) sequentially with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `x` or `y` dimensions do not match `op(A)`.
    pub fn spmv(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
    ) -> Result<(), SolveError> {
        self.spmv_with_executor(trans, x, y, accum, alpha, Executor::Seq)
    }

    /// Execute `y = alpha * op(A) * x` (`Accum::Replace`) or `y += alpha * op(A) * x`
    /// (`Accum::Add`) using `exec` for NNZ-balanced block-row parallelism and cooperative
    /// cancellation with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, or [`SolveError::DimensionMismatch`] if
    /// `x` or `y` lengths do not match `op(A)`.
    pub fn spmv_with_executor(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let (op_rows, op_cols) = match trans {
            ConjTrans::NoTrans => (self.nrows, self.ncols),
            ConjTrans::Trans | ConjTrans::ConjTrans => (self.ncols, self.nrows),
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

        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }

        if op_rows == 0 || alpha == T::ZERO || self.block_col_idx.is_empty() {
            return Ok(());
        }

        match trans {
            ConjTrans::NoTrans => self.spmv_notrans(x, y, alpha, exec),
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                self.spmv_trans(x, y, alpha, trans == ConjTrans::ConjTrans, exec)
            }
        }
    }

    /// Execute multi-RHS sparse-dense product `Y = alpha * op(A) * X` (`Accum::Replace`) or
    /// `Y += alpha * op(A) * X` (`Accum::Add`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions mismatch or execution is cancelled.
    pub fn spmm_with_executor(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        mut y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let (op_rows, op_cols) = match trans {
            ConjTrans::NoTrans => (self.nrows, self.ncols),
            ConjTrans::Trans | ConjTrans::ConjTrans => (self.ncols, self.nrows),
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

        for j in 0..nrhs {
            self.spmv_with_executor(trans, x.column(j)?, y.column_mut(j)?, accum, alpha, exec)?;
        }

        Ok(())
    }

    fn spmv_notrans(
        &self,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        alpha: T,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let unit_alpha = alpha == T::ONE;

        if let (Some(xs), Some(ys)) = (x.as_slice(), y.as_mut_slice()) {
            let can_parallel = exec.lanes() > 1
                && !exec.is_in_parallel_scope()
                && self.values.len() >= BCSR_PARALLEL_MIN_SCALARS
                && self.num_block_rows >= 2
                && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;

            if can_parallel {
                let cancelled = AtomicBool::new(false);
                self.spmv_notrans_parallel_blocks(
                    0,
                    self.num_block_rows,
                    xs,
                    ys,
                    alpha,
                    unit_alpha,
                    &cancelled,
                    exec,
                    MemStack::new(&mut []),
                );

                if cancelled.load(AtomicOrdering::Relaxed) {
                    return Err(SolveError::Cancelled);
                }

                return Ok(());
            }

            self.spmv_notrans_range_contiguous(0, self.num_block_rows, xs, ys, alpha, unit_alpha);
            return Ok(());
        }

        // General strided fallback.
        let r_blk = self.block_rows;
        let c_blk = self.block_cols;
        let block_elems = r_blk * c_blk;

        for br in 0..self.num_block_rows {
            if br % 64 == 0 {
                exec.check_cancelled()?;
            }

            let b_start = self.block_ptrs[br].to_usize();
            let b_end = self.block_ptrs[br + 1].to_usize();
            let r_base = br * r_blk;
            let r_lim = (self.nrows - r_base).min(r_blk);

            for lr in 0..r_lim {
                let mut acc = T::ZERO;

                for b in b_start..b_end {
                    let c_base = self.block_col_idx[b].to_usize() * c_blk;
                    let c_lim = (self.ncols - c_base).min(c_blk);
                    let row_off = b * block_elems + lr * c_blk;

                    for lc in 0..c_lim {
                        acc = Arithmetic::mul_add(self.values[row_off + lc], x[c_base + lc], acc);
                    }
                }

                y[r_base + lr] += if unit_alpha {
                    acc
                } else {
                    KernelScalar::mul_fast(alpha, acc)
                };
            }
        }

        Ok(())
    }

    /// NNZ-balanced recursive binary split over block rows (every split divides block count
    /// roughly in half via binary search on `block_ptrs`, splitting `&mut [T]` safely at block-row
    /// boundaries with zero heap allocations).
    #[allow(clippy::too_many_arguments)]
    fn spmv_notrans_parallel_blocks(
        &self,
        br_start: usize,
        br_end: usize,
        x: &[T],
        y_sub: &mut [T],
        alpha: T,
        unit_alpha: bool,
        cancelled: &AtomicBool,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) {
        if cancelled.load(AtomicOrdering::Relaxed) {
            return;
        }

        let br_count = br_end - br_start;

        if exec.lanes() > 1 && br_count >= 2 {
            let b0 = self.block_ptrs[br_start].to_usize();
            let b1 = self.block_ptrs[br_end].to_usize();
            let total_blocks = b1 - b0;

            if total_blocks >= 64 {
                let target = b0 + total_blocks / 2;
                let rel_mid = self.block_ptrs[br_start..br_end]
                    .partition_point(|p| p.to_usize() < target)
                    .clamp(1, br_count - 1);
                let br_mid = br_start + rel_mid;
                let y_split = ((br_mid - br_start) * self.block_rows).min(y_sub.len());
                let (y_lo, y_hi) = y_sub.split_at_mut(y_split);

                exec.join(
                    stack,
                    |e, s| {
                        self.spmv_notrans_parallel_blocks(
                            br_start, br_mid, x, y_lo, alpha, unit_alpha, cancelled, e, s,
                        );
                    },
                    |e, s| {
                        self.spmv_notrans_parallel_blocks(
                            br_mid, br_end, x, y_hi, alpha, unit_alpha, cancelled, e, s,
                        );
                    },
                );
                return;
            }
        }

        if exec.is_cancelled() {
            cancelled.store(true, AtomicOrdering::Relaxed);
            return;
        }

        self.spmv_notrans_range_contiguous(br_start, br_end, x, y_sub, alpha, unit_alpha);
    }

    /// Dispatch a contiguous block-row range `[br_start, br_end)` to specialized unrolled
    /// micro-kernels (`2×2`, `3×3`, `4×4`, `6×6`) or general `R×C` fallback.
    fn spmv_notrans_range_contiguous(
        &self,
        br_start: usize,
        br_end: usize,
        x: &[T],
        y_sub: &mut [T],
        alpha: T,
        unit_alpha: bool,
    ) {
        let exact_full = self.nrows.is_multiple_of(self.block_rows)
            && self.ncols.is_multiple_of(self.block_cols);

        if exact_full {
            match (self.block_rows, self.block_cols) {
                (2, 2) => {
                    self.spmv_2x2_exact(br_start, br_end, x, y_sub, alpha, unit_alpha);
                    return;
                }
                (3, 3) => {
                    self.spmv_3x3_exact(br_start, br_end, x, y_sub, alpha, unit_alpha);
                    return;
                }
                (4, 4) => {
                    self.spmv_4x4_exact(br_start, br_end, x, y_sub, alpha, unit_alpha);
                    return;
                }
                (6, 6) => {
                    self.spmv_6x6_exact(br_start, br_end, x, y_sub, alpha, unit_alpha);
                    return;
                }
                _ => {}
            }
        }

        self.spmv_general_contiguous(br_start, br_end, x, y_sub, alpha, unit_alpha);
    }

    fn spmv_2x2_exact(
        &self,
        br_start: usize,
        br_end: usize,
        x: &[T],
        y_sub: &mut [T],
        alpha: T,
        unit_alpha: bool,
    ) {
        let vals = &self.values;

        for br in br_start..br_end {
            let b_start = self.block_ptrs[br].to_usize();
            let b_end = self.block_ptrs[br + 1].to_usize();
            let mut a0 = T::ZERO;
            let mut a1 = T::ZERO;

            for b in b_start..b_end {
                let c = self.block_col_idx[b].to_usize() * 2;
                let x0 = x[c];
                let x1 = x[c + 1];
                let v = &vals[b * 4..b * 4 + 4];
                a0 = Arithmetic::mul_add(v[0], x0, a0);
                a0 = Arithmetic::mul_add(v[1], x1, a0);
                a1 = Arithmetic::mul_add(v[2], x0, a1);
                a1 = Arithmetic::mul_add(v[3], x1, a1);
            }

            let y_off = (br - br_start) * 2;

            if unit_alpha {
                y_sub[y_off] += a0;
                y_sub[y_off + 1] += a1;
            } else {
                y_sub[y_off] += KernelScalar::mul_fast(alpha, a0);
                y_sub[y_off + 1] += KernelScalar::mul_fast(alpha, a1);
            }
        }
    }

    fn spmv_3x3_exact(
        &self,
        br_start: usize,
        br_end: usize,
        x: &[T],
        y_sub: &mut [T],
        alpha: T,
        unit_alpha: bool,
    ) {
        let vals = &self.values;

        for br in br_start..br_end {
            let b_start = self.block_ptrs[br].to_usize();
            let b_end = self.block_ptrs[br + 1].to_usize();
            let mut a0 = T::ZERO;
            let mut a1 = T::ZERO;
            let mut a2 = T::ZERO;

            for b in b_start..b_end {
                let c = self.block_col_idx[b].to_usize() * 3;
                let x0 = x[c];
                let x1 = x[c + 1];
                let x2 = x[c + 2];
                let v = &vals[b * 9..b * 9 + 9];

                a0 = Arithmetic::mul_add(v[0], x0, a0);
                a0 = Arithmetic::mul_add(v[1], x1, a0);
                a0 = Arithmetic::mul_add(v[2], x2, a0);

                a1 = Arithmetic::mul_add(v[3], x0, a1);
                a1 = Arithmetic::mul_add(v[4], x1, a1);
                a1 = Arithmetic::mul_add(v[5], x2, a1);

                a2 = Arithmetic::mul_add(v[6], x0, a2);
                a2 = Arithmetic::mul_add(v[7], x1, a2);
                a2 = Arithmetic::mul_add(v[8], x2, a2);
            }

            let y_off = (br - br_start) * 3;

            if unit_alpha {
                y_sub[y_off] += a0;
                y_sub[y_off + 1] += a1;
                y_sub[y_off + 2] += a2;
            } else {
                y_sub[y_off] += KernelScalar::mul_fast(alpha, a0);
                y_sub[y_off + 1] += KernelScalar::mul_fast(alpha, a1);
                y_sub[y_off + 2] += KernelScalar::mul_fast(alpha, a2);
            }
        }
    }

    fn spmv_4x4_exact(
        &self,
        br_start: usize,
        br_end: usize,
        x: &[T],
        y_sub: &mut [T],
        alpha: T,
        unit_alpha: bool,
    ) {
        let vals = &self.values;

        for br in br_start..br_end {
            let b_start = self.block_ptrs[br].to_usize();
            let b_end = self.block_ptrs[br + 1].to_usize();
            let mut a0 = T::ZERO;
            let mut a1 = T::ZERO;
            let mut a2 = T::ZERO;
            let mut a3 = T::ZERO;

            for b in b_start..b_end {
                let c = self.block_col_idx[b].to_usize() * 4;
                let x0 = x[c];
                let x1 = x[c + 1];
                let x2 = x[c + 2];
                let x3 = x[c + 3];
                let v = &vals[b * 16..b * 16 + 16];

                a0 = Arithmetic::mul_add(v[0], x0, a0);
                a0 = Arithmetic::mul_add(v[1], x1, a0);
                a0 = Arithmetic::mul_add(v[2], x2, a0);
                a0 = Arithmetic::mul_add(v[3], x3, a0);

                a1 = Arithmetic::mul_add(v[4], x0, a1);
                a1 = Arithmetic::mul_add(v[5], x1, a1);
                a1 = Arithmetic::mul_add(v[6], x2, a1);
                a1 = Arithmetic::mul_add(v[7], x3, a1);

                a2 = Arithmetic::mul_add(v[8], x0, a2);
                a2 = Arithmetic::mul_add(v[9], x1, a2);
                a2 = Arithmetic::mul_add(v[10], x2, a2);
                a2 = Arithmetic::mul_add(v[11], x3, a2);

                a3 = Arithmetic::mul_add(v[12], x0, a3);
                a3 = Arithmetic::mul_add(v[13], x1, a3);
                a3 = Arithmetic::mul_add(v[14], x2, a3);
                a3 = Arithmetic::mul_add(v[15], x3, a3);
            }

            let y_off = (br - br_start) * 4;

            if unit_alpha {
                y_sub[y_off] += a0;
                y_sub[y_off + 1] += a1;
                y_sub[y_off + 2] += a2;
                y_sub[y_off + 3] += a3;
            } else {
                y_sub[y_off] += KernelScalar::mul_fast(alpha, a0);
                y_sub[y_off + 1] += KernelScalar::mul_fast(alpha, a1);
                y_sub[y_off + 2] += KernelScalar::mul_fast(alpha, a2);
                y_sub[y_off + 3] += KernelScalar::mul_fast(alpha, a3);
            }
        }
    }

    fn spmv_6x6_exact(
        &self,
        br_start: usize,
        br_end: usize,
        x: &[T],
        y_sub: &mut [T],
        alpha: T,
        unit_alpha: bool,
    ) {
        let vals = &self.values;

        for br in br_start..br_end {
            let b_start = self.block_ptrs[br].to_usize();
            let b_end = self.block_ptrs[br + 1].to_usize();
            let mut a = [T::ZERO; 6];

            for b in b_start..b_end {
                let c = self.block_col_idx[b].to_usize() * 6;
                let x0 = x[c];
                let x1 = x[c + 1];
                let x2 = x[c + 2];
                let x3 = x[c + 3];
                let x4 = x[c + 4];
                let x5 = x[c + 5];
                let v = &vals[b * 36..b * 36 + 36];

                for (lr, acc) in a.iter_mut().enumerate() {
                    let row = &v[lr * 6..lr * 6 + 6];
                    let mut s = *acc;
                    s = Arithmetic::mul_add(row[0], x0, s);
                    s = Arithmetic::mul_add(row[1], x1, s);
                    s = Arithmetic::mul_add(row[2], x2, s);
                    s = Arithmetic::mul_add(row[3], x3, s);
                    s = Arithmetic::mul_add(row[4], x4, s);
                    s = Arithmetic::mul_add(row[5], x5, s);
                    *acc = s;
                }
            }

            let y_off = (br - br_start) * 6;

            for (lr, &acc) in a.iter().enumerate() {
                y_sub[y_off + lr] += if unit_alpha {
                    acc
                } else {
                    KernelScalar::mul_fast(alpha, acc)
                };
            }
        }
    }

    fn spmv_general_contiguous(
        &self,
        br_start: usize,
        br_end: usize,
        x: &[T],
        y_sub: &mut [T],
        alpha: T,
        unit_alpha: bool,
    ) {
        let r_blk = self.block_rows;
        let c_blk = self.block_cols;
        let block_elems = r_blk * c_blk;

        for br in br_start..br_end {
            let b_start = self.block_ptrs[br].to_usize();
            let b_end = self.block_ptrs[br + 1].to_usize();
            let r_base = br * r_blk;
            let r_lim = (self.nrows - r_base).min(r_blk);
            let y_base = (br - br_start) * r_blk;

            for lr in 0..r_lim {
                let mut acc = T::ZERO;

                for b in b_start..b_end {
                    let c_base = self.block_col_idx[b].to_usize() * c_blk;
                    let c_lim = (self.ncols - c_base).min(c_blk);
                    let row_off = b * block_elems + lr * c_blk;

                    for lc in 0..c_lim {
                        acc = Arithmetic::mul_add(self.values[row_off + lc], x[c_base + lc], acc);
                    }
                }

                y_sub[y_base + lr] += if unit_alpha {
                    acc
                } else {
                    KernelScalar::mul_fast(alpha, acc)
                };
            }
        }
    }

    fn spmv_trans(
        &self,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        alpha: T,
        conj: bool,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let r_blk = self.block_rows;
        let c_blk = self.block_cols;
        let block_elems = r_blk * c_blk;
        let unit_alpha = alpha == T::ONE;

        for br in 0..self.num_block_rows {
            if br % 64 == 0 {
                exec.check_cancelled()?;
            }

            let b_start = self.block_ptrs[br].to_usize();
            let b_end = self.block_ptrs[br + 1].to_usize();
            let r_base = br * r_blk;
            let r_lim = (self.nrows - r_base).min(r_blk);

            for b in b_start..b_end {
                let c_base = self.block_col_idx[b].to_usize() * c_blk;
                let c_lim = (self.ncols - c_base).min(c_blk);
                let blk_off = b * block_elems;

                for lr in 0..r_lim {
                    let x_val = if unit_alpha {
                        x[r_base + lr]
                    } else {
                        KernelScalar::mul_fast(alpha, x[r_base + lr])
                    };
                    let row_off = blk_off + lr * c_blk;

                    for lc in 0..c_lim {
                        let v = if conj {
                            self.values[row_off + lc].conj()
                        } else {
                            self.values[row_off + lc]
                        };
                        let col = c_base + lc;
                        y[col] = Arithmetic::mul_add(v, x_val, y[col]);
                    }
                }
            }
        }

        Ok(())
    }
}

impl<T: KernelScalar, P: SparseIndex, I: SparseIndex> LinOp<T> for BcsrMat<T, P, I> {
    #[inline]
    fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline]
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.spmv_with_executor(ConjTrans::NoTrans, x, y, accum, alpha, exec)
    }

    #[inline]
    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.spmv_with_executor(trans, x, y, accum, alpha, exec)
    }

    #[inline]
    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.spmm_with_executor(trans, x, y, accum, alpha, exec)
    }
}
