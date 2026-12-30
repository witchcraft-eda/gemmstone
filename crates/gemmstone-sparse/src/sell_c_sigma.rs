//! Sliced ELLPACK with sorting window (`SELL-C-σ`, [`SellCSigmaMat`]) for SIMD-vectorized CPU
//! (NEON / AVX-512) and coalesced GPU (`simdgroup-32` / RDNA 4 `wave32`) sparse matrix-vector
//! multiplication with zero warm-loop heap allocations.
#![forbid(unsafe_code)]

use crate::compressed::{CompressedView, Major};
use crate::decoupled::CsrView;
use crate::index::SparseIndex;
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Executor, KernelScalar, LinOp, MatrixView, MatrixViewMut,
    MemStack, SolveError, StackReq, StructureError, VectorView, VectorViewMut,
};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

/// Supported SIMD / GPU warp slice heights `C`.
pub const VALID_SELL_SLICE_HEIGHTS: [usize; 4] = [4, 8, 16, 32];

/// Minimum stored padded entries before engaging multi-lane parallel `SELL-C-σ` SpMV.
const SELL_PARALLEL_MIN_ENTRIES: usize = 16_384;

/// Sliced ELLPACK (`SELL-C-σ`) sparse matrix storing slices of `C ∈ {4, 8, 16, 32}` rows sorted
/// by row degree within windows of `σ` rows, with column-interleaved contiguous lane layout
/// `entry(slice, k, lane) = slice_ptrs[slice] + k * C + lane`.
///
/// Tracks `perm` (`perm[sorted_row] = orig_row`) and `inv_perm` (`inv_perm[orig_row] = sorted_row`)
/// so callers can execute either original-order [`Self::spmv`] (scattering `y[perm[r]]`) or
/// zero-scatter permuted [`Self::spmv_permuted`] (streaming contiguous `y_perm[r]`).
#[derive(Clone, Debug, PartialEq)]
pub struct SellCSigmaMat<T, I: SparseIndex = usize> {
    nrows: usize,
    ncols: usize,
    slice_height: usize,
    sigma: usize,
    num_slices: usize,
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
    slice_ptrs: Vec<usize>,
    slice_widths: Vec<usize>,
    col_idx: Vec<I>,
    values: Vec<T>,
    original_nnz: usize,
}

impl<T, I: SparseIndex> SellCSigmaMat<T, I> {
    /// Logical matrix row count.
    #[inline]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Logical matrix column count.
    #[inline]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Logical matrix dimensions `(nrows, ncols)`.
    #[inline]
    pub const fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Slice height `C ∈ {4, 8, 16, 32}`.
    #[inline]
    pub const fn slice_height(&self) -> usize {
        self.slice_height
    }

    /// Sorting window `σ`.
    #[inline]
    pub const fn sigma(&self) -> usize {
        self.sigma
    }

    /// Number of slices `ceil(nrows / C)`.
    #[inline]
    pub const fn num_slices(&self) -> usize {
        self.num_slices
    }

    /// Number of original structural nonzeros before slice padding.
    #[inline]
    pub const fn original_nnz(&self) -> usize {
        self.original_nnz
    }

    /// Total stored padded entries across all slices (`slice_ptrs[num_slices]`).
    #[inline]
    pub fn padded_entries(&self) -> usize {
        self.values.len()
    }

    /// Padding fill ratio `padded_entries / max(original_nnz, 1)` (`>= 1.0`).
    #[inline]
    pub fn fill_ratio(&self) -> f64 {
        (self.values.len() as f64) / (self.original_nnz.max(1) as f64)
    }

    /// Row permutation `perm[sorted_row] = orig_row` (`len == nrows`).
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Inverse row permutation `inv_perm[orig_row] = sorted_row` (`len == nrows`).
    #[inline]
    pub fn inv_perm(&self) -> &[usize] {
        &self.inv_perm
    }

    /// Element offsets into `col_idx` and `values` for each slice (`len == num_slices + 1`).
    #[inline]
    pub fn slice_ptrs(&self) -> &[usize] {
        &self.slice_ptrs
    }

    /// Maximum row nonzero count per slice (`len == num_slices`).
    #[inline]
    pub fn slice_widths(&self) -> &[usize] {
        &self.slice_widths
    }

    /// Column-interleaved minor column indices (`len == padded_entries`).
    #[inline]
    pub fn col_idx(&self) -> &[I] {
        &self.col_idx
    }

    /// Column-interleaved matrix values (`len == padded_entries`).
    #[inline]
    pub fn values(&self) -> &[T] {
        &self.values
    }
}

impl<T: KernelScalar, I: SparseIndex> SellCSigmaMat<T, I> {
    /// Convert any [`CompressedView<'_, T, Isrc>`] (CSR or CSC) into [`SellCSigmaMat<T, I>`]
    /// with slice height `slice_height ∈ {4, 8, 16, 32}` and degree-sorting window `sigma >= 1`.
    ///
    /// Pass `sigma == 1` to keep the original row order (`perm[r] == r`, pure `SELL-C`), a
    /// moderate window such as `sigma == 256` to preserve cache locality while eliminating padding,
    /// or `sigma >= nrows` for global descending row-degree sorting.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `slice_height` is not in `{4, 8, 16, 32}` or
    /// `sigma == 0`, or [`SolveError`] if CSC→CSR conversion fails or indices overflow `I`.
    pub fn from_compressed<Isrc: SparseIndex>(
        view: CompressedView<'_, T, Isrc>,
        slice_height: usize,
        sigma: usize,
    ) -> Result<Self, SolveError> {
        let owned_csr;
        let csr = if view.major() == Major::Row {
            view
        } else {
            owned_csr = view.to_csr()?;
            owned_csr.as_view()
        };

        Self::from_csr_lanes(
            csr.nrows(),
            csr.ncols(),
            csr.nnz(),
            slice_height,
            sigma,
            |r| csr.lane(r).0.len(),
            |r, dst_cols, dst_vals| {
                let (cols, vals) = csr.lane(r);

                for (k, (&c, &v)) in cols.iter().zip(vals.iter()).enumerate() {
                    dst_cols(k, c.to_usize())?;
                    dst_vals(k, v);
                }

                Ok(())
            },
        )
    }

    /// Convert a decoupled [`CsrView<'_, T, Psrc, Isrc>`] into [`SellCSigmaMat<T, I>`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `slice_height` is not in `{4, 8, 16, 32}` or
    /// `sigma == 0`, or [`SolveError`] if column indices overflow `I`.
    pub fn from_csr_decoupled<Psrc: SparseIndex, Isrc: SparseIndex>(
        view: CsrView<'_, T, Psrc, Isrc>,
        slice_height: usize,
        sigma: usize,
    ) -> Result<Self, SolveError> {
        Self::from_csr_lanes(
            view.nrows(),
            view.ncols(),
            view.nnz(),
            slice_height,
            sigma,
            |r| view.row(r).0.len(),
            |r, dst_cols, dst_vals| {
                let (cols, vals) = view.row(r);

                for (k, (&c, &v)) in cols.iter().zip(vals.iter()).enumerate() {
                    dst_cols(k, c.to_usize())?;
                    dst_vals(k, v);
                }

                Ok(())
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_csr_lanes<FLen, FFill>(
        nrows: usize,
        ncols: usize,
        original_nnz: usize,
        slice_height: usize,
        sigma: usize,
        row_len: FLen,
        fill_row: FFill,
    ) -> Result<Self, SolveError>
    where
        FLen: Fn(usize) -> usize,
        FFill: Fn(
            usize,
            &mut dyn FnMut(usize, usize) -> Result<(), SolveError>,
            &mut dyn FnMut(usize, T),
        ) -> Result<(), SolveError>,
    {
        if !VALID_SELL_SLICE_HEIGHTS.contains(&slice_height) {
            return Err(SolveError::InvalidOption {
                name: "slice_height",
                requirement: "one of {4, 8, 16, 32}",
            });
        }

        if sigma == 0 {
            return Err(SolveError::InvalidOption {
                name: "sigma",
                requirement: "at least 1",
            });
        }

        if ncols > I::MAX_USIZE {
            return Err(StructureError::IndexOverflow.into());
        }

        let mut perm: Vec<usize> = (0..nrows).collect();

        if sigma > 1 && nrows > 1 {
            // Sort within windows of `sigma` (rounded up to a multiple of `slice_height` when
            // smaller than `nrows` so slice boundaries stay aligned with sorting scopes).
            let window = if sigma >= nrows {
                nrows
            } else {
                sigma.next_multiple_of(slice_height).min(nrows)
            };

            let row_lens: Vec<usize> = (0..nrows).map(&row_len).collect();

            for chunk in perm.chunks_mut(window) {
                // Descending degree order so long rows cluster tightly together.
                chunk.sort_by(|&a, &b| row_lens[b].cmp(&row_lens[a]).then_with(|| a.cmp(&b)));
            }
        }

        let mut inv_perm = vec![0usize; nrows];

        for (sorted_r, &orig_r) in perm.iter().enumerate() {
            inv_perm[orig_r] = sorted_r;
        }

        let num_slices = nrows.div_ceil(slice_height);
        let mut slice_widths = Vec::with_capacity(num_slices);
        let mut slice_ptrs = Vec::with_capacity(num_slices + 1);
        slice_ptrs.push(0usize);

        let mut total_entries = 0usize;

        for s in 0..num_slices {
            let r_start = s * slice_height;
            let r_end = (r_start + slice_height).min(nrows);
            let mut max_w = 0usize;

            for &orig_r in &perm[r_start..r_end] {
                let len = row_len(orig_r);

                if len > max_w {
                    max_w = len;
                }
            }

            slice_widths.push(max_w);
            let slice_elems = max_w
                .checked_mul(slice_height)
                .ok_or(SolveError::OutOfRange)?;
            total_entries = total_entries
                .checked_add(slice_elems)
                .ok_or(SolveError::OutOfRange)?;
            slice_ptrs.push(total_entries);
        }

        let mut col_idx = vec![I::zero(); total_entries];
        let mut values = vec![T::ZERO; total_entries];

        for (s, &base) in slice_ptrs.iter().enumerate().take(num_slices) {
            let r_start = s * slice_height;
            let r_end = (r_start + slice_height).min(nrows);

            for (lane, &orig_r) in perm[r_start..r_end].iter().enumerate() {
                let mut set_col = |k: usize, c: usize| -> Result<(), SolveError> {
                    let ci = I::try_from_usize(c).ok_or(StructureError::IndexOverflow)?;
                    col_idx[base + k * slice_height + lane] = ci;
                    Ok(())
                };
                let mut set_val = |k: usize, v: T| {
                    values[base + k * slice_height + lane] = v;
                };
                fill_row(orig_r, &mut set_col, &mut set_val)?;
            }
        }

        Ok(Self {
            nrows,
            ncols,
            slice_height,
            sigma,
            num_slices,
            perm,
            inv_perm,
            slice_ptrs,
            slice_widths,
            col_idx,
            values,
            original_nnz,
        })
    }

    /// Execute `y = alpha * op(A) * x` (`Accum::Replace`) or `y += alpha * op(A) * x`
    /// (`Accum::Add`) in original row order with **zero heap allocations**.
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
    /// (`Accum::Add`) in original row order using `exec` with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, or [`SolveError::DimensionMismatch`] if
    /// `x` or `y` dimensions do not match `op(A)`.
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

        if op_rows == 0 || alpha == T::ZERO || self.values.is_empty() {
            return Ok(());
        }

        match trans {
            ConjTrans::NoTrans => {
                // When sigma == 1 (identity permutation), `perm[r] == r`, so `spmv_permuted`
                // writes contiguously into `y` and supports full parallel NNZ-balanced execution!
                if self.sigma == 1 {
                    return self.spmv_permuted_with_executor(x, y, Accum::Add, alpha, exec);
                }

                self.spmv_notrans_orig_order(x, y, alpha, exec)
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                self.spmv_trans(x, y, alpha, trans == ConjTrans::ConjTrans, exec)
            }
        }
    }

    /// Execute `y_perm = alpha * (P A) * x` (`Accum::Replace`) or `y_perm += alpha * (P A) * x`
    /// (`Accum::Add`) writing directly into sorted-row order (`y_perm[sorted_r] = (A x)[perm[sorted_r]]`)
    /// with full NNZ-balanced multi-lane parallelism and **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `x.len() != ncols` or `y_perm.len() != nrows`.
    pub fn spmv_permuted(
        &self,
        x: VectorView<'_, T>,
        y_perm: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
    ) -> Result<(), SolveError> {
        self.spmv_permuted_with_executor(x, y_perm, accum, alpha, Executor::Seq)
    }

    /// Executor-aware counterpart of [`Self::spmv_permuted`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, or [`SolveError::DimensionMismatch`] if
    /// `x.len() != ncols` or `y_perm.len() != nrows`.
    pub fn spmv_permuted_with_executor(
        &self,
        x: VectorView<'_, T>,
        mut y_perm: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if x.len() != self.ncols {
            return Err(SolveError::DimensionMismatch {
                expected: (self.ncols, 1),
                actual: (x.len(), 1),
            });
        }

        if y_perm.len() != self.nrows {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows, 1),
                actual: (y_perm.len(), 1),
            });
        }

        if accum == Accum::Replace {
            y_perm.fill(T::ZERO);
        }

        if self.nrows == 0 || alpha == T::ZERO || self.values.is_empty() {
            return Ok(());
        }

        let unit_alpha = alpha == T::ONE;

        if let (Some(xs), Some(ys)) = (x.as_slice(), y_perm.as_mut_slice()) {
            let can_parallel = exec.lanes() > 1
                && !exec.is_in_parallel_scope()
                && self.values.len() >= SELL_PARALLEL_MIN_ENTRIES
                && self.num_slices >= 2
                && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;

            if can_parallel {
                let cancelled = AtomicBool::new(false);
                self.spmv_permuted_parallel_slices(
                    0,
                    self.num_slices,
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

            self.spmv_permuted_slice_range(0, self.num_slices, xs, ys, alpha, unit_alpha);
            return Ok(());
        }

        // General strided fallback.
        for s in 0..self.num_slices {
            if s % 32 == 0 {
                exec.check_cancelled()?;
            }

            let base = self.slice_ptrs[s];
            let width = self.slice_widths[s];
            let r_start = s * self.slice_height;
            let active = (self.nrows - r_start).min(self.slice_height);

            for lane in 0..active {
                let mut acc = T::ZERO;

                for k in 0..width {
                    let pos = base + k * self.slice_height + lane;
                    acc =
                        Arithmetic::mul_add(self.values[pos], x[self.col_idx[pos].to_usize()], acc);
                }

                y_perm[r_start + lane] += if unit_alpha {
                    acc
                } else {
                    KernelScalar::mul_fast(alpha, acc)
                };
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn spmv_permuted_parallel_slices(
        &self,
        s_start: usize,
        s_end: usize,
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

        let s_count = s_end - s_start;

        if exec.lanes() > 1 && s_count >= 2 {
            let e0 = self.slice_ptrs[s_start];
            let e1 = self.slice_ptrs[s_end];
            let total_entries = e1 - e0;

            if total_entries >= 1024 {
                let target = e0 + total_entries / 2;
                let rel_mid = self.slice_ptrs[s_start..s_end]
                    .partition_point(|&p| p < target)
                    .clamp(1, s_count - 1);
                let s_mid = s_start + rel_mid;
                let y_split = ((s_mid - s_start) * self.slice_height).min(y_sub.len());
                let (y_lo, y_hi) = y_sub.split_at_mut(y_split);

                exec.join(
                    stack,
                    |e, s| {
                        self.spmv_permuted_parallel_slices(
                            s_start, s_mid, x, y_lo, alpha, unit_alpha, cancelled, e, s,
                        );
                    },
                    |e, s| {
                        self.spmv_permuted_parallel_slices(
                            s_mid, s_end, x, y_hi, alpha, unit_alpha, cancelled, e, s,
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

        self.spmv_permuted_slice_range(s_start, s_end, x, y_sub, alpha, unit_alpha);
    }

    fn spmv_permuted_slice_range(
        &self,
        s_start: usize,
        s_end: usize,
        x: &[T],
        y_sub: &mut [T],
        alpha: T,
        unit_alpha: bool,
    ) {
        match self.slice_height {
            4 => self.spmv_permuted_const::<4>(s_start, s_end, x, y_sub, alpha, unit_alpha),
            8 => self.spmv_permuted_const::<8>(s_start, s_end, x, y_sub, alpha, unit_alpha),
            16 => self.spmv_permuted_const::<16>(s_start, s_end, x, y_sub, alpha, unit_alpha),
            32 => self.spmv_permuted_const::<32>(s_start, s_end, x, y_sub, alpha, unit_alpha),
            _ => {}
        }
    }

    fn spmv_permuted_const<const C: usize>(
        &self,
        s_start: usize,
        s_end: usize,
        x: &[T],
        y_sub: &mut [T],
        alpha: T,
        unit_alpha: bool,
    ) {
        for s in s_start..s_end {
            let base = self.slice_ptrs[s];
            let width = self.slice_widths[s];
            let mut acc = [T::ZERO; C];

            for k in 0..width {
                let off = base + k * C;
                let cols = &self.col_idx[off..off + C];
                let vals = &self.values[off..off + C];

                for lane in 0..C {
                    acc[lane] =
                        Arithmetic::mul_add(vals[lane], x[cols[lane].to_usize()], acc[lane]);
                }
            }

            let y_off = (s - s_start) * C;
            let active = (y_sub.len() - y_off).min(C);

            if unit_alpha {
                for lane in 0..active {
                    y_sub[y_off + lane] += acc[lane];
                }
            } else {
                for lane in 0..active {
                    y_sub[y_off + lane] += KernelScalar::mul_fast(alpha, acc[lane]);
                }
            }
        }
    }

    fn spmv_notrans_orig_order(
        &self,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        alpha: T,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let unit_alpha = alpha == T::ONE;

        if let (Some(xs), Some(ys)) = (x.as_slice(), y.as_mut_slice()) {
            // When `sigma < nrows`, rows stay strictly inside disjoint windows of `window` rows!
            // That lets us parallelize window-by-window with zero heap allocations!
            let window = if self.sigma >= self.nrows {
                self.nrows
            } else {
                self.sigma
                    .next_multiple_of(self.slice_height)
                    .min(self.nrows)
            };

            let can_parallel = exec.lanes() > 1
                && !exec.is_in_parallel_scope()
                && self.values.len() >= SELL_PARALLEL_MIN_ENTRIES
                && window < self.nrows
                && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;

            if can_parallel {
                let num_windows = self.nrows.div_ceil(window);
                let cancelled = AtomicBool::new(false);
                self.spmv_orig_parallel_windows(
                    0,
                    num_windows,
                    window,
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

            match self.slice_height {
                4 => self.spmv_orig_const::<4>(0, self.num_slices, 0, xs, ys, alpha, unit_alpha),
                8 => self.spmv_orig_const::<8>(0, self.num_slices, 0, xs, ys, alpha, unit_alpha),
                16 => self.spmv_orig_const::<16>(0, self.num_slices, 0, xs, ys, alpha, unit_alpha),
                32 => self.spmv_orig_const::<32>(0, self.num_slices, 0, xs, ys, alpha, unit_alpha),
                _ => {}
            }

            return Ok(());
        }

        // General strided fallback.
        for s in 0..self.num_slices {
            if s % 32 == 0 {
                exec.check_cancelled()?;
            }

            let base = self.slice_ptrs[s];
            let width = self.slice_widths[s];
            let r_start = s * self.slice_height;
            let active = (self.nrows - r_start).min(self.slice_height);

            for lane in 0..active {
                let mut acc = T::ZERO;

                for k in 0..width {
                    let pos = base + k * self.slice_height + lane;
                    acc =
                        Arithmetic::mul_add(self.values[pos], x[self.col_idx[pos].to_usize()], acc);
                }

                let orig_r = self.perm[r_start + lane];
                y[orig_r] += if unit_alpha {
                    acc
                } else {
                    KernelScalar::mul_fast(alpha, acc)
                };
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn spmv_orig_parallel_windows(
        &self,
        w_start: usize,
        w_end: usize,
        window: usize,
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

        let w_count = w_end - w_start;
        let slices_per_win = window / self.slice_height;

        if exec.lanes() > 1 && w_count >= 2 {
            let s0 = w_start * slices_per_win;
            let s1 = (w_end * slices_per_win).min(self.num_slices);
            let e0 = self.slice_ptrs[s0];
            let e1 = self.slice_ptrs[s1];

            if e1 - e0 >= 1024 {
                let target = e0 + (e1 - e0) / 2;
                let mut best_w = w_start + w_count / 2;

                for w in (w_start + 1)..w_end {
                    let sw = (w * slices_per_win).min(self.num_slices);

                    if self.slice_ptrs[sw] >= target {
                        best_w = w;
                        break;
                    }
                }

                let w_mid = best_w.clamp(w_start + 1, w_end - 1);
                let y_split = ((w_mid - w_start) * window).min(y_sub.len());
                let (y_lo, y_hi) = y_sub.split_at_mut(y_split);

                exec.join(
                    stack,
                    |e, s| {
                        self.spmv_orig_parallel_windows(
                            w_start, w_mid, window, x, y_lo, alpha, unit_alpha, cancelled, e, s,
                        );
                    },
                    |e, s| {
                        self.spmv_orig_parallel_windows(
                            w_mid, w_end, window, x, y_hi, alpha, unit_alpha, cancelled, e, s,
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

        let s_start = w_start * slices_per_win;
        let s_end = (w_end * slices_per_win).min(self.num_slices);
        let row_offset = w_start * window;

        match self.slice_height {
            4 => self.spmv_orig_const::<4>(s_start, s_end, row_offset, x, y_sub, alpha, unit_alpha),
            8 => self.spmv_orig_const::<8>(s_start, s_end, row_offset, x, y_sub, alpha, unit_alpha),
            16 => {
                self.spmv_orig_const::<16>(s_start, s_end, row_offset, x, y_sub, alpha, unit_alpha);
            }
            32 => {
                self.spmv_orig_const::<32>(s_start, s_end, row_offset, x, y_sub, alpha, unit_alpha);
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spmv_orig_const<const C: usize>(
        &self,
        s_start: usize,
        s_end: usize,
        row_offset: usize,
        x: &[T],
        y_sub: &mut [T],
        alpha: T,
        unit_alpha: bool,
    ) {
        for s in s_start..s_end {
            let base = self.slice_ptrs[s];
            let width = self.slice_widths[s];
            let mut acc = [T::ZERO; C];

            for k in 0..width {
                let off = base + k * C;
                let cols = &self.col_idx[off..off + C];
                let vals = &self.values[off..off + C];

                for lane in 0..C {
                    acc[lane] =
                        Arithmetic::mul_add(vals[lane], x[cols[lane].to_usize()], acc[lane]);
                }
            }

            let r_start = s * C;
            let active = (self.nrows - r_start).min(C);

            if unit_alpha {
                for lane in 0..active {
                    let orig_r = self.perm[r_start + lane] - row_offset;
                    y_sub[orig_r] += acc[lane];
                }
            } else {
                for lane in 0..active {
                    let orig_r = self.perm[r_start + lane] - row_offset;
                    y_sub[orig_r] += KernelScalar::mul_fast(alpha, acc[lane]);
                }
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
        let unit_alpha = alpha == T::ONE;

        for s in 0..self.num_slices {
            if s % 32 == 0 {
                exec.check_cancelled()?;
            }

            let base = self.slice_ptrs[s];
            let width = self.slice_widths[s];
            let r_start = s * self.slice_height;
            let active = (self.nrows - r_start).min(self.slice_height);

            for lane in 0..active {
                let orig_r = self.perm[r_start + lane];
                let x_val = if unit_alpha {
                    x[orig_r]
                } else {
                    KernelScalar::mul_fast(alpha, x[orig_r])
                };

                for k in 0..width {
                    let pos = base + k * self.slice_height + lane;
                    let v = self.values[pos];

                    if v == T::ZERO {
                        continue;
                    }

                    let coeff = if conj { v.conj() } else { v };
                    let col = self.col_idx[pos].to_usize();
                    y[col] = Arithmetic::mul_add(coeff, x_val, y[col]);
                }
            }
        }

        Ok(())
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
}

impl<T: KernelScalar, I: SparseIndex> LinOp<T> for SellCSigmaMat<T, I> {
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
