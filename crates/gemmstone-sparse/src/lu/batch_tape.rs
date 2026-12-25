//! Branchless pre-recorded sparse LU refactorization and solve tape (`BatchRefactorTape`)
//! for lockstep Structure-of-Arrays (`SoA`) batched solves on CPU SIMD and GPU backends.
//!
//! A [`BatchRefactorTape`] compiles once from a nominal sparse matrix (`CompressedView`),
//! completed [`SparseLu`] factorization, or dense [`MatrixView`], capturing:
//! - Fill-reducing & pivot-locked permutations `(row_perm, col_perm)` such that `P A Q = L U`,
//! - Compacted structural + fill-in slot layout (`0..num_slots`), and
//! - Flat `#[repr(C)]` elimination (`TapeDivOp`, `TapeFmaOp`) and triangular solve (`TapeTriOp`)
//!   bytecode streams that run with zero dynamic pivoting branches and zero per-batch allocations.
use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::compressed::{CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::{LuOptions, NumericLuOptions, SparseLu, SymbolicLu};
use gemmstone_core::{Executor, MatrixView, MemBuffer, SolveError, StackReq, StructureError};

/// Default minimum pivot magnitude below which a taped lane is flagged for full-pivoting fallback.
pub const DEFAULT_TAPE_MIN_PIVOT: f64 = 1e-18;

/// Wide SIMD tile width (`16` `f64` lanes = `128` bytes = one Apple Silicon cache line)
/// used for cache-blocked SoA loops.
const SOA_TILE_WIDE: usize = 16;

/// Secondary SIMD tile width (`8` `f64` lanes = `64` bytes) for medium tails.
const SOA_TILE: usize = 8;

/// Maximum pivot-row U entries cached contiguously on stack per step `k` when `r_cnt >= 2`.
const U_ROW_CACHE_CAP: usize = 64;

/// Branchless taped LU column-scaling op: `slots[dst_slot] /= slots[piv_slot]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TapeDivOp {
    /// Destination `L` multiplier slot `(r, k)` with `r > k`.
    pub dst_slot: u32,
    /// Diagonal pivot slot `(k, k)`.
    pub piv_slot: u32,
}

/// Branchless taped LU trailing-update FMA op:
/// `slots[dst_slot] -= slots[l_slot] * slots[u_slot]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TapeFmaOp {
    /// Destination active-submatrix slot `(r, c)` with `r > k, c > k`.
    pub dst_slot: u32,
    /// Lower-triangular multiplier slot `(r, k)`.
    pub l_slot: u32,
    /// Upper-triangular pivot-row slot `(k, c)`.
    pub u_slot: u32,
}

/// Branchless taped triangular-solve FMA op:
/// `rhs[dst_row] -= slots[slot] * rhs[src_row]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TapeTriOp {
    /// Destination pivoted row index.
    pub dst_row: u32,
    /// Source pivoted row index.
    pub src_row: u32,
    /// Factor slot index (`L[dst_row, src_row]` or `U[dst_row, src_row]`).
    pub slot: u32,
}

/// Pre-compiled branchless sparse LU elimination and triangular-solve tape (`P A Q = L U`)
/// designed for lockstep batched refactorization in SoA layout (`slots[slot * stride + lane]`).
///
/// The compiled bytecode records are plain `#[repr(C)]` `u32` structs so downstream GPU
/// backends (such as `gemmstone-metal`) can upload them directly without re-encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchRefactorTape {
    n: usize,
    num_slots: usize,
    /// `row_perm[piv_r] = orig_r`.
    row_perm: Vec<u32>,
    /// `orig_to_piv_row[orig_r] = piv_r`.
    orig_to_piv_row: Vec<u32>,
    /// `col_perm[piv_c] = orig_c`.
    col_perm: Vec<u32>,
    /// `orig_to_piv_col[orig_c] = piv_c`.
    orig_to_piv_col: Vec<u32>,
    /// CSR row pointers (`len == n + 1`) into `slot_col_idx` (slot id == CSR offset).
    slot_row_ptr: Vec<u32>,
    /// Strictly ascending pivoted column index for each slot `0..num_slots`.
    slot_col_idx: Vec<u32>,
    /// Diagonal slot `(k, k)` for each pivot step `k = 0..n`.
    diag_slots: Vec<u32>,
    /// Step-indexed slices into `div_ops` (`len == n + 1`).
    div_ptr: Vec<u32>,
    div_ops: Vec<TapeDivOp>,
    /// Step-indexed slices into `fma_ops` (`len == n + 1`).
    fma_ptr: Vec<u32>,
    fma_ops: Vec<TapeFmaOp>,
    /// Forward substitution row pointers (`len == n + 1`, row `r` uses `fwd_ops[fwd_ptr[r]..fwd_ptr[r+1]]`).
    fwd_ptr: Vec<u32>,
    /// Forward substitution ops (`L y = b_piv`, unit diagonal).
    fwd_ops: Vec<TapeTriOp>,
    /// Back substitution step pointers (`len == n + 1`, step `s` solves row `k = n - 1 - s`).
    back_ptr: Vec<u32>,
    back_ops: Vec<TapeTriOp>,
}

impl BatchRefactorTape {
    /// Compile a branchless tape from a nominal sparse matrix using [`LuOptions::default()`]
    /// (BTF + AMD ordering + threshold partial pivoting).
    ///
    /// Preserves every structural nonzero in `mat`'s sparsity pattern (including explicit `0.0`
    /// entries) so dynamically varying entries across batch lanes always have valid slots.
    pub fn compile_from_sparse<I: SparseIndex>(
        mat: CompressedView<'_, f64, I>,
    ) -> Result<Self, SolveError> {
        Self::compile_from_sparse_with_options(mat, LuOptions::default())
    }

    /// Compile a branchless tape from a nominal sparse matrix with explicit [`LuOptions`].
    pub fn compile_from_sparse_with_options<I: SparseIndex>(
        mat: CompressedView<'_, f64, I>,
        options: LuOptions,
    ) -> Result<Self, SolveError> {
        options.numeric.validate()?;
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        let mut scratch = MemBuffer::new(StackReq::EMPTY);
        let sym = SymbolicLu::analyze_matrix(mat, options.symbolic, Executor::Seq, &mut scratch)?;
        let lu = SparseLu::factor(mat, &sym, options.numeric, Executor::Seq, &mut scratch)?;
        Self::compile_from_lu(&lu)
    }

    /// Compile a branchless tape inheriting the exact BTF/AMD ordering, numerical pivot row
    /// permutation, and structural sparsity pattern of an already-factored [`SparseLu`].
    pub fn compile_from_lu<I: SparseIndex>(lu: &SparseLu<f64, I>) -> Result<Self, SolveError> {
        let sym = lu.symbolic();
        let n = sym.nrows();
        let row_perm_usize = lu.global_row_perm()?;
        let row_perm = to_u32_perm(&row_perm_usize)?;
        let col_perm: Vec<u32> = sym
            .col_perm()
            .iter()
            .map(|c| u32::try_from(c.to_usize()).map_err(|_| StructureError::IndexOverflow))
            .collect::<Result<_, _>>()?;
        let orig_to_piv_row = invert_perm(&row_perm)?;
        let orig_to_piv_col = invert_perm(&col_perm)?;

        let pattern = sym.pattern();
        let mut init_rows: Vec<Vec<u32>> = vec![Vec::new(); n];
        match pattern.major() {
            Major::Col => {
                for (orig_c, &piv_c) in orig_to_piv_col.iter().enumerate() {
                    for &r_i in pattern.lane_indices(orig_c) {
                        let piv_r = orig_to_piv_row[r_i.to_usize()] as usize;
                        init_rows[piv_r].push(piv_c);
                    }
                }
            }
            Major::Row => {
                for (orig_r, &piv_r_u32) in orig_to_piv_row.iter().enumerate() {
                    let piv_r = piv_r_u32 as usize;
                    for &c_i in pattern.lane_indices(orig_r) {
                        let piv_c = orig_to_piv_col[c_i.to_usize()];
                        init_rows[piv_r].push(piv_c);
                    }
                }
            }
        }

        Self::build_from_pivoted_structure(
            n,
            row_perm,
            orig_to_piv_row,
            col_perm,
            orig_to_piv_col,
            init_rows,
        )
    }

    /// Compile a branchless tape from a dense nominal square matrix using partial pivoting
    /// (`P A = L U`, identity column permutation).
    ///
    /// Structural slots are generated from all nonzero entries of `mat` (plus the diagonal) and
    /// their exact symbolic LU fill-in.
    pub fn compile_from_dense(mat: MatrixView<'_, f64>) -> Result<Self, SolveError> {
        let (nrows, ncols) = mat.shape();
        if nrows != ncols {
            return Err(SolveError::NonSquare);
        }
        let n = nrows;
        if n > u32::MAX as usize {
            return Err(StructureError::IndexOverflow.into());
        }
        if n == 0 {
            return Self::build_from_pivoted_structure(
                0,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
        }

        let mut a = vec![0.0_f64; n * n];
        for r in 0..n {
            for c in 0..n {
                let v = mat[(r, c)];
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                a[r * n + c] = v;
            }
        }

        let mut row_perm: Vec<u32> = (0..n as u32).collect();
        for k in 0..n {
            let mut best_r = k;
            let mut best_v = a[k * n + k].abs();
            for r in (k + 1)..n {
                let v = a[r * n + k].abs();
                if v > best_v {
                    best_v = v;
                    best_r = r;
                }
            }
            if best_v == 0.0 || !best_v.is_finite() {
                return Err(SolveError::singular(k));
            }
            if best_r != k {
                row_perm.swap(k, best_r);
                for c in 0..n {
                    a.swap(k * n + c, best_r * n + c);
                }
            }
            let piv = a[k * n + k];
            for r in (k + 1)..n {
                let factor = a[r * n + k] / piv;
                if !factor.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                if factor != 0.0 {
                    a[r * n + k] = factor;
                    for c in (k + 1)..n {
                        a[r * n + c] -= factor * a[k * n + c];
                    }
                }
            }
        }

        let orig_to_piv_row = invert_perm(&row_perm)?;
        let col_perm: Vec<u32> = (0..n as u32).collect();
        let orig_to_piv_col = col_perm.clone();

        let mut init_rows: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (piv_r, row_cols) in init_rows.iter_mut().enumerate() {
            let orig_r = row_perm[piv_r] as usize;
            for c in 0..n {
                if mat[(orig_r, c)] != 0.0 {
                    row_cols.push(c as u32);
                }
            }
        }

        Self::build_from_pivoted_structure(
            n,
            row_perm,
            orig_to_piv_row,
            col_perm,
            orig_to_piv_col,
            init_rows,
        )
    }

    /// Build exact sparse symbolic fill-in and branchless elimination/solve bytecode from the
    /// pivoted initial structural row adjacency lists.
    fn build_from_pivoted_structure(
        n: usize,
        row_perm: Vec<u32>,
        orig_to_piv_row: Vec<u32>,
        col_perm: Vec<u32>,
        orig_to_piv_col: Vec<u32>,
        mut init_rows: Vec<Vec<u32>>,
    ) -> Result<Self, SolveError> {
        if n > u32::MAX as usize {
            return Err(StructureError::IndexOverflow.into());
        }
        // 1. Exact sparse row-by-row (Doolittle) symbolic fill-in propagation.
        let mut slot_row_ptr = Vec::with_capacity(n + 1);
        let mut slot_col_idx: Vec<u32> = Vec::new();
        let mut diag_slots = vec![0u32; n];
        let mut u_ranges: Vec<(usize, usize)> = Vec::with_capacity(n);
        let mut mark = vec![0usize; n];
        let mut lower_queue: BinaryHeap<Reverse<u32>> = BinaryHeap::new();
        let mut row_cols: Vec<u32> = Vec::new();

        slot_row_ptr.push(0u32);
        for r in 0..n {
            let stamp = r + 1;
            row_cols.clear();
            lower_queue.clear();

            // Always include the diagonal slot `(r, r)`.
            mark[r] = stamp;
            row_cols.push(r as u32);

            for &c in &init_rows[r] {
                let cu = c as usize;
                if mark[cu] != stamp {
                    mark[cu] = stamp;
                    row_cols.push(c);
                    if cu < r {
                        lower_queue.push(Reverse(c));
                    }
                }
            }
            // Free initial row memory eagerly as we sweep forward.
            init_rows[r] = Vec::new();

            while let Some(Reverse(k)) = lower_queue.pop() {
                let (u_start, u_end) = u_ranges[k as usize];
                for &c in &slot_col_idx[u_start..u_end] {
                    let cu = c as usize;
                    if mark[cu] != stamp {
                        mark[cu] = stamp;
                        row_cols.push(c);
                        if cu < r {
                            lower_queue.push(Reverse(c));
                        }
                    }
                }
            }

            row_cols.sort_unstable();
            let row_start = slot_col_idx.len();
            let mut diag_pos = row_start;
            for &c in &row_cols {
                if c as usize == r {
                    diag_pos = slot_col_idx.len();
                }
                slot_col_idx.push(c);
            }
            let row_end = slot_col_idx.len();
            diag_slots[r] = u32::try_from(diag_pos).map_err(|_| StructureError::IndexOverflow)?;
            u_ranges.push((diag_pos + 1, row_end));
            slot_row_ptr.push(u32::try_from(row_end).map_err(|_| StructureError::IndexOverflow)?);
        }
        let num_slots = slot_col_idx.len();

        // 2. Collect strict-lower `(row, l_slot)` lists per pivot column `k` and row-grouped `fwd_ops`.
        let mut col_l_rows: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
        let mut fwd_ptr = Vec::with_capacity(n + 1);
        let mut fwd_ops = Vec::new();
        fwd_ptr.push(0u32);
        if n > 0 {
            fwd_ptr.push(0u32);
        }

        for r in 1..n {
            let s = slot_row_ptr[r] as usize;
            let d = diag_slots[r] as usize;

            for (offset, &c) in slot_col_idx[s..d].iter().enumerate() {
                let l_slot = (s + offset) as u32;
                col_l_rows[c as usize].push((r as u32, l_slot));
                fwd_ops.push(TapeTriOp {
                    dst_row: r as u32,
                    src_row: c,
                    slot: l_slot,
                });
            }

            fwd_ptr.push(u32::try_from(fwd_ops.len()).map_err(|_| StructureError::IndexOverflow)?);
        }

        // 3. Emit step-indexed `div_ops` and `fma_ops` using linear two-pointer merges.
        let mut div_ptr = Vec::with_capacity(n + 1);
        let mut div_ops = Vec::new();
        let mut fma_ptr = Vec::with_capacity(n + 1);
        let mut fma_ops = Vec::new();
        div_ptr.push(0u32);
        fma_ptr.push(0u32);

        for k in 0..n {
            let piv_slot = diag_slots[k];
            let (u_start, u_end) = u_ranges[k];
            for &(r, l_slot) in &col_l_rows[k] {
                div_ops.push(TapeDivOp {
                    dst_slot: l_slot,
                    piv_slot,
                });
                let r_end = slot_row_ptr[r as usize + 1] as usize;
                let mut dst_pos = l_slot as usize + 1;
                for u_pos in u_start..u_end {
                    let c = slot_col_idx[u_pos];
                    while dst_pos < r_end && slot_col_idx[dst_pos] < c {
                        dst_pos += 1;
                    }
                    debug_assert!(dst_pos < r_end && slot_col_idx[dst_pos] == c);
                    fma_ops.push(TapeFmaOp {
                        dst_slot: dst_pos as u32,
                        l_slot,
                        u_slot: u_pos as u32,
                    });
                }
            }
            div_ptr.push(u32::try_from(div_ops.len()).map_err(|_| StructureError::IndexOverflow)?);
            fma_ptr.push(u32::try_from(fma_ops.len()).map_err(|_| StructureError::IndexOverflow)?);
        }

        // 4. Emit back-substitution ops (`U z = y`, bottom-to-top).
        let mut back_ptr = Vec::with_capacity(n + 1);
        let mut back_ops = Vec::new();
        back_ptr.push(0u32);
        for k in (0..n).rev() {
            let (u_start, u_end) = u_ranges[k];
            for (offset, &src_row) in slot_col_idx[u_start..u_end].iter().enumerate() {
                back_ops.push(TapeTriOp {
                    dst_row: k as u32,
                    src_row,
                    slot: (u_start + offset) as u32,
                });
            }
            back_ptr
                .push(u32::try_from(back_ops.len()).map_err(|_| StructureError::IndexOverflow)?);
        }

        Ok(Self {
            n,
            num_slots,
            row_perm,
            orig_to_piv_row,
            col_perm,
            orig_to_piv_col,
            slot_row_ptr,
            slot_col_idx,
            diag_slots,
            div_ptr,
            div_ops,
            fma_ptr,
            fma_ops,
            fwd_ptr,
            fwd_ops,
            back_ptr,
            back_ops,
        })
    }

    /// Matrix order `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Total number of compacted `L + U` slots per batch lane.
    #[inline]
    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    /// `row_perm[piv_r]` is the original row placed at pivoted row `piv_r`.
    #[inline]
    pub fn row_perm(&self) -> &[u32] {
        &self.row_perm
    }

    /// `orig_to_piv_row[orig_r]` is the pivoted row assigned to original row `orig_r`.
    #[inline]
    pub fn orig_to_piv_row(&self) -> &[u32] {
        &self.orig_to_piv_row
    }

    /// `col_perm[piv_c]` is the original column placed at pivoted column `piv_c`.
    #[inline]
    pub fn col_perm(&self) -> &[u32] {
        &self.col_perm
    }

    /// `orig_to_piv_col[orig_c]` is the pivoted column assigned to original column `orig_c`.
    #[inline]
    pub fn orig_to_piv_col(&self) -> &[u32] {
        &self.orig_to_piv_col
    }

    /// Diagonal pivot slot index `(k, k)` for each step `k = 0..n`.
    #[inline]
    pub fn diag_slots(&self) -> &[u32] {
        &self.diag_slots
    }

    /// Step pointers into [`Self::div_ops`] (`len == n + 1`).
    #[inline]
    pub fn div_ptr(&self) -> &[u32] {
        &self.div_ptr
    }

    /// Column-scaling ops for LU factorization.
    #[inline]
    pub fn div_ops(&self) -> &[TapeDivOp] {
        &self.div_ops
    }

    /// Step pointers into [`Self::fma_ops`] (`len == n + 1`).
    #[inline]
    pub fn fma_ptr(&self) -> &[u32] {
        &self.fma_ptr
    }

    /// Trailing-update FMA ops for LU factorization.
    #[inline]
    pub fn fma_ops(&self) -> &[TapeFmaOp] {
        &self.fma_ops
    }

    /// Forward substitution ops (`L y = b_piv`, unit diagonal).
    #[inline]
    pub fn fwd_ops(&self) -> &[TapeTriOp] {
        &self.fwd_ops
    }

    /// Step pointers into [`Self::back_ops`] (`len == n + 1`, step `s` solves row `n - 1 - s`).
    #[inline]
    pub fn back_ptr(&self) -> &[u32] {
        &self.back_ptr
    }

    /// Back substitution ops (`U z = y`, grouped bottom-to-top by step).
    #[inline]
    pub fn back_ops(&self) -> &[TapeTriOp] {
        &self.back_ops
    }

    /// Look up the compact slot index for pivoted coordinate `(piv_row, piv_col)`.
    #[inline]
    pub fn slot_for_piv(&self, piv_row: usize, piv_col: usize) -> Option<u32> {
        if piv_row >= self.n || piv_col >= self.n {
            return None;
        }
        let s = self.slot_row_ptr[piv_row] as usize;
        let e = self.slot_row_ptr[piv_row + 1] as usize;
        let target = piv_col as u32;
        let pos = self.slot_col_idx[s..e].binary_search(&target).ok()?;
        Some((s + pos) as u32)
    }

    /// Look up the compact slot index for original (unpermuted) matrix coordinate
    /// `(orig_row, orig_col)`.
    #[inline]
    pub fn slot_for_orig(&self, orig_row: usize, orig_col: usize) -> Option<u32> {
        if orig_row >= self.n || orig_col >= self.n {
            return None;
        }
        let piv_r = self.orig_to_piv_row[orig_row] as usize;
        let piv_c = self.orig_to_piv_col[orig_col] as usize;
        self.slot_for_piv(piv_r, piv_c)
    }

    /// Pre-resolve every compressed entry offset of `pattern` to its tape slot index.
    ///
    /// Fails with [`StructureError::PatternMismatch`] if `pattern` has mismatched dimensions or
    /// contains an entry absent from the tape.
    pub fn map_pattern_slots<I: SparseIndex>(
        &self,
        pattern: &CompressedPattern<I>,
    ) -> Result<Vec<u32>, SolveError> {
        if pattern.nrows() != self.n || pattern.ncols() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, self.n),
                actual: pattern.shape(),
            });
        }
        let mut mapped = Vec::with_capacity(pattern.nnz());
        match pattern.major() {
            Major::Col => {
                for c in 0..self.n {
                    for &r_i in pattern.lane_indices(c) {
                        let slot = self
                            .slot_for_orig(r_i.to_usize(), c)
                            .ok_or(StructureError::PatternMismatch)?;
                        mapped.push(slot);
                    }
                }
            }
            Major::Row => {
                for r in 0..self.n {
                    for &c_i in pattern.lane_indices(r) {
                        let slot = self
                            .slot_for_orig(r, c_i.to_usize())
                            .ok_or(StructureError::PatternMismatch)?;
                        mapped.push(slot);
                    }
                }
            }
        }
        Ok(mapped)
    }

    /// Zero all tape slots for `lane` and scatter `mat_values` using a `pattern_slots` map from
    /// [`Self::map_pattern_slots`] into SoA buffer `slots` (`slots[slot * stride + lane]`).
    pub fn scatter_compressed_lane(
        &self,
        pattern_slots: &[u32],
        mat_values: &[f64],
        slots: &mut [f64],
        lane: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        if pattern_slots.len() != mat_values.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (pattern_slots.len(), 1),
                actual: (mat_values.len(), 1),
            });
        }
        if lane >= stride {
            return Err(SolveError::DimensionMismatch {
                expected: (stride, 1),
                actual: (lane + 1, 1),
            });
        }
        let need_slots = self
            .num_slots
            .checked_mul(stride)
            .ok_or(SolveError::OutOfRange)?;
        if slots.len() < need_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (need_slots, 1),
                actual: (slots.len(), 1),
            });
        }
        for s in 0..self.num_slots {
            slots[s * stride + lane] = 0.0;
        }
        for (&slot, &val) in pattern_slots.iter().zip(mat_values.iter()) {
            let su = slot as usize;
            if su >= self.num_slots {
                return Err(StructureError::PatternMismatch.into());
            }
            slots[su * stride + lane] = val;
        }
        Ok(())
    }

    /// Scatter an entire batch of compressed value slices sharing `pattern_slots` into SoA
    /// `slots` (`slots[slot * stride + lane]`), zeroing fill-in slots automatically.
    pub fn scatter_compressed_batch(
        &self,
        pattern_slots: &[u32],
        batch_values: &[&[f64]],
        slots: &mut [f64],
        stride: usize,
    ) -> Result<(), SolveError> {
        let batch_size = batch_values.len();
        if stride < batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (stride, 1),
            });
        }
        for (lane, vals) in batch_values.iter().enumerate() {
            self.scatter_compressed_lane(pattern_slots, vals, slots, lane, stride)?;
        }
        Ok(())
    }

    /// Permute original-order RHS vectors `rhs_orig[orig_r * stride + lane]` into pivoted order
    /// `rhs_piv[piv_r * stride + lane]`.
    pub fn permute_rhs_soa(
        &self,
        rhs_orig: &[f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        validate_vec_soa(self.n, batch_size, stride, rhs_orig.len(), rhs_piv.len())?;
        for (piv_r, &orig_r) in self.row_perm.iter().enumerate() {
            let src = orig_r as usize * stride;
            let dst = piv_r * stride;
            rhs_piv[dst..dst + batch_size].copy_from_slice(&rhs_orig[src..src + batch_size]);
        }
        Ok(())
    }

    /// Unpermute pivoted-order solutions `sol_piv[piv_c * stride + lane]` back into original
    /// unknown order `sol_orig[orig_c * stride + lane]`.
    pub fn unpermute_sol_soa(
        &self,
        sol_piv: &[f64],
        sol_orig: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        validate_vec_soa(self.n, batch_size, stride, sol_piv.len(), sol_orig.len())?;
        for (piv_c, &orig_c) in self.col_perm.iter().enumerate() {
            let src = piv_c * stride;
            let dst = orig_c as usize * stride;
            sol_orig[dst..dst + batch_size].copy_from_slice(&sol_piv[src..src + batch_size]);
        }
        Ok(())
    }

    /// Factor a single lane's compacted `slots` in place.
    ///
    /// Returns `Ok(false)` if any pivot drops below `min_pivot` or becomes non-finite.
    #[inline]
    pub fn factor_single(&self, slots: &mut [f64], min_pivot: f64) -> Result<bool, SolveError> {
        validate_min_pivot(min_pivot)?;
        if slots.len() < self.num_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (self.num_slots, 1),
                actual: (slots.len(), 1),
            });
        }
        Ok(self.factor_single_unchecked(slots, min_pivot))
    }

    /// Solve `L U z = rhs_piv` in place for a single lane given factored `slots` and pivoted RHS.
    ///
    /// Returns `Ok(false)` if any diagonal pivot is below `min_pivot` or a solution entry is
    /// non-finite.
    #[inline]
    pub fn solve_pivoted_single(
        &self,
        slots: &[f64],
        rhs_piv: &mut [f64],
        min_pivot: f64,
    ) -> Result<bool, SolveError> {
        validate_min_pivot(min_pivot)?;
        if slots.len() < self.num_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (self.num_slots, 1),
                actual: (slots.len(), 1),
            });
        }
        if rhs_piv.len() < self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (rhs_piv.len(), 1),
            });
        }
        Ok(self.solve_pivoted_single_unchecked(slots, rhs_piv, min_pivot))
    }

    /// Factor a single lane's `slots` and solve `L U z = rhs_piv` in place.
    #[inline]
    pub fn factor_and_solve_pivoted_single(
        &self,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        min_pivot: f64,
    ) -> Result<bool, SolveError> {
        if !self.factor_single(slots, min_pivot)? {
            return Ok(false);
        }
        self.solve_pivoted_single(slots, rhs_piv, min_pivot)
    }

    /// Solve `A x = rhs_orig` in original coordinates for a single lane using factored `slots`,
    /// writing the unpermuted solution to `sol_orig` with zero heap allocations for `n <= 256`
    /// (or any `n` via [`Self::solve_single_with_scratch`]).
    pub fn solve_single(
        &self,
        slots: &[f64],
        rhs_orig: &[f64],
        sol_orig: &mut [f64],
        min_pivot: f64,
    ) -> Result<bool, SolveError> {
        if self.n <= 256 {
            let mut work = [0.0_f64; 256];
            self.solve_single_with_work(slots, rhs_orig, sol_orig, &mut work[..self.n], min_pivot)
        } else {
            let mut work = vec![0.0_f64; self.n];
            self.solve_single_with_work(slots, rhs_orig, sol_orig, &mut work, min_pivot)
        }
    }

    /// Zero-allocation version of [`Self::solve_single`] using a caller-supplied `work` buffer
    /// of length `>= self.nrows()`.
    pub fn solve_single_with_work(
        &self,
        slots: &[f64],
        rhs_orig: &[f64],
        sol_orig: &mut [f64],
        work: &mut [f64],
        min_pivot: f64,
    ) -> Result<bool, SolveError> {
        validate_min_pivot(min_pivot)?;

        if slots.len() < self.num_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (self.num_slots, 1),
                actual: (slots.len(), 1),
            });
        }

        if rhs_orig.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (rhs_orig.len(), 1),
            });
        }

        if sol_orig.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (sol_orig.len(), 1),
            });
        }

        if work.len() < self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (work.len(), 1),
            });
        }

        for (piv_r, &orig_r) in self.row_perm.iter().enumerate() {
            work[piv_r] = rhs_orig[orig_r as usize];
        }

        if !self.solve_pivoted_single_unchecked(slots, &mut work[..self.n], min_pivot) {
            return Ok(false);
        }

        for (piv_c, &orig_c) in self.col_perm.iter().enumerate() {
            sol_orig[orig_c as usize] = work[piv_c];
        }

        Ok(true)
    }

    /// Factor `batch_size` matrices in place in SoA layout (`slots[slot * stride + lane]`),
    /// processing 8 lanes per L1-resident SIMD tile.
    ///
    /// Writes per-lane pivot stability into `ok_lanes[0..batch_size]` and returns the count of
    /// stable lanes. Unstable lanes (`ok_lanes[t] == false`) should fall back to full pivoting.
    pub fn factor_soa(
        &self,
        slots: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<usize, SolveError> {
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots.len(),
            ok_lanes.len(),
        )?;
        if batch_size == 0 {
            return Ok(0);
        }
        if self.n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(batch_size);
        }

        let mut ok_count = 0usize;
        let mut base = 0usize;

        while base + SOA_TILE_WIDE <= batch_size {
            let chunk_ok = self.factor_tile::<SOA_TILE_WIDE>(slots, stride, base, min_pivot);

            for j in 0..SOA_TILE_WIDE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE_WIDE;
        }

        while base + SOA_TILE <= batch_size {
            let chunk_ok = self.factor_tile::<SOA_TILE>(slots, stride, base, min_pivot);

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.factor_lane_strided(slots, stride, base, min_pivot);
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    /// Solve `L U z = rhs_piv` in place for `batch_size` lanes in SoA layout
    /// (`slots[slot * stride + lane]`, `rhs_piv[piv_row * stride + lane]`), processing cache-line
    /// wide SIMD tiles (`16` / `8` lanes).
    ///
    /// Writes per-lane solve validity into `ok_lanes[0..batch_size]` and returns the count of
    /// valid lanes.
    pub fn solve_pivoted_soa(
        &self,
        slots: &[f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<usize, SolveError> {
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots.len(),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_piv.len())?;

        if batch_size == 0 {
            return Ok(0);
        }

        if self.n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(batch_size);
        }

        let mut ok_count = 0usize;
        let mut base = 0usize;

        while base + SOA_TILE_WIDE <= batch_size {
            let mut chunk_ok = [true; SOA_TILE_WIDE];
            self.solve_tile::<SOA_TILE_WIDE>(
                slots,
                rhs_piv,
                stride,
                base,
                min_pivot,
                &mut chunk_ok,
            );

            for j in 0..SOA_TILE_WIDE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE_WIDE;
        }

        while base + SOA_TILE <= batch_size {
            let mut chunk_ok = [true; SOA_TILE];
            self.solve_tile::<SOA_TILE>(slots, rhs_piv, stride, base, min_pivot, &mut chunk_ok);

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.solve_lane_strided(slots, rhs_piv, stride, base, min_pivot);
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    /// Fused cache-blocked SoA factorization + pivoted triangular solve over `batch_size` lanes.
    ///
    /// Each cache-line wide SIMD tile (`16` / `8` lanes) stays L1-resident across factorization,
    /// forward substitution, and back substitution. Writes per-lane validity into
    /// `ok_lanes[0..batch_size]` and returns the number of stable lanes.
    pub fn factor_and_solve_pivoted_soa(
        &self,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<usize, SolveError> {
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots.len(),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_piv.len())?;

        if batch_size == 0 {
            return Ok(0);
        }

        if self.n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(batch_size);
        }

        let mut ok_count = 0usize;
        let mut base = 0usize;

        while base + SOA_TILE_WIDE <= batch_size {
            let mut chunk_ok = self.factor_tile::<SOA_TILE_WIDE>(slots, stride, base, min_pivot);

            if chunk_ok.iter().any(|&v| v) {
                self.solve_tile::<SOA_TILE_WIDE>(
                    slots,
                    rhs_piv,
                    stride,
                    base,
                    min_pivot,
                    &mut chunk_ok,
                );
            }

            for j in 0..SOA_TILE_WIDE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE_WIDE;
        }

        while base + SOA_TILE <= batch_size {
            let mut chunk_ok = self.factor_tile::<SOA_TILE>(slots, stride, base, min_pivot);

            if chunk_ok.iter().any(|&v| v) {
                self.solve_tile::<SOA_TILE>(slots, rhs_piv, stride, base, min_pivot, &mut chunk_ok);
            }

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.factor_lane_strided(slots, stride, base, min_pivot)
                && self.solve_lane_strided(slots, rhs_piv, stride, base, min_pivot);
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    #[inline]
    fn factor_single_unchecked(&self, slots: &mut [f64], min_pivot: f64) -> bool {
        for k in 0..self.n {
            let piv = slots[self.diag_slots[k] as usize];

            if !pivot_ok(piv, min_pivot) {
                return false;
            }

            let inv_piv = 1.0 / piv;

            if !inv_piv.is_finite() {
                return false;
            }

            let ds = self.div_ptr[k] as usize;
            let de = self.div_ptr[k + 1] as usize;
            let fs = self.fma_ptr[k] as usize;
            let fe = self.fma_ptr[k + 1] as usize;
            let u_start = self.diag_slots[k] as usize + 1;
            let u_end = self.slot_row_ptr[k + 1] as usize;
            let u_len = u_end - u_start;

            debug_assert_eq!((de - ds) * u_len, fe - fs);

            let mut fma_pos = fs;

            for op in &self.div_ops[ds..de] {
                let l_slot = op.dst_slot as usize;
                let lv = slots[l_slot] * inv_piv;
                slots[l_slot] = lv;
                let neg_lv = -lv;

                for fma in &self.fma_ops[fma_pos..fma_pos + u_len] {
                    let uv = slots[fma.u_slot as usize];
                    let dst = &mut slots[fma.dst_slot as usize];
                    *dst = neg_lv.mul_add(uv, *dst);
                }

                fma_pos += u_len;
            }
        }

        true
    }

    #[inline]
    fn solve_pivoted_single_unchecked(
        &self,
        slots: &[f64],
        rhs: &mut [f64],
        min_pivot: f64,
    ) -> bool {
        for r in 1..self.n {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let mut sum = rhs[r];

            for op in &self.fwd_ops[fs..fe] {
                sum = (-slots[op.slot as usize]).mul_add(rhs[op.src_row as usize], sum);
            }

            rhs[r] = sum;
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let mut sum = rhs[k];

            for op in &self.back_ops[bs..be] {
                sum = (-slots[op.slot as usize]).mul_add(rhs[op.src_row as usize], sum);
            }

            let diag = slots[self.diag_slots[k] as usize];

            if !pivot_ok(diag, min_pivot) {
                return false;
            }

            let xk = sum / diag;

            if !xk.is_finite() {
                return false;
            }

            rhs[k] = xk;
        }

        true
    }

    #[inline]
    fn factor_tile<const TILE: usize>(
        &self,
        slots: &mut [f64],
        stride: usize,
        base: usize,
        min_pivot: f64,
    ) -> [bool; TILE] {
        let mut ok = [true; TILE];
        let mut u_cache = [[0.0_f64; TILE]; U_ROW_CACHE_CAP];

        for k in 0..self.n {
            let piv_off = self.diag_slots[k] as usize * stride + base;
            let mut inv_piv = [0.0_f64; TILE];
            let mut any_ok = false;
            let piv_slice: &[f64; TILE] = slots[piv_off..piv_off + TILE]
                .try_into()
                .expect("checked tile");

            for j in 0..TILE {
                if ok[j] {
                    let p = piv_slice[j];
                    let inv = 1.0 / p;

                    if pivot_ok(p, min_pivot) && inv.is_finite() {
                        inv_piv[j] = inv;
                        any_ok = true;
                    } else {
                        ok[j] = false;
                    }
                }
            }

            if !any_ok {
                return ok;
            }

            let ds = self.div_ptr[k] as usize;
            let de = self.div_ptr[k + 1] as usize;
            let r_cnt = de - ds;

            if r_cnt == 0 {
                continue;
            }

            let fs = self.fma_ptr[k] as usize;
            let u_start = self.diag_slots[k] as usize + 1;
            let u_end = self.slot_row_ptr[k + 1] as usize;
            let u_len = u_end - u_start;

            let use_u_cache = r_cnt >= 2 && u_len > 0 && u_len <= U_ROW_CACHE_CAP;

            if use_u_cache {
                for (t, u_slot) in (u_start..u_end).enumerate() {
                    let u_off = u_slot * stride + base;
                    u_cache[t].copy_from_slice(&slots[u_off..u_off + TILE]);
                }
            }

            let mut fma_pos = fs;

            for op in &self.div_ops[ds..de] {
                let l_off = op.dst_slot as usize * stride + base;
                let mut neg_lv = [0.0_f64; TILE];

                {
                    let l_dst: &mut [f64; TILE] = (&mut slots[l_off..l_off + TILE])
                        .try_into()
                        .expect("checked tile");

                    for j in 0..TILE {
                        let lv = l_dst[j] * inv_piv[j];
                        l_dst[j] = lv;
                        neg_lv[j] = -lv;
                    }
                }

                if use_u_cache {
                    for (t, fma) in self.fma_ops[fma_pos..fma_pos + u_len].iter().enumerate() {
                        let d_off = fma.dst_slot as usize * stride + base;
                        let uv = &u_cache[t];
                        let dst: &mut [f64; TILE] = (&mut slots[d_off..d_off + TILE])
                            .try_into()
                            .expect("checked tile");

                        for j in 0..TILE {
                            dst[j] = neg_lv[j].mul_add(uv[j], dst[j]);
                        }
                    }
                } else {
                    for fma in &self.fma_ops[fma_pos..fma_pos + u_len] {
                        let u_off = fma.u_slot as usize * stride + base;
                        let d_off = fma.dst_slot as usize * stride + base;
                        let uv: [f64; TILE] =
                            slots[u_off..u_off + TILE].try_into().expect("checked tile");
                        let dst: &mut [f64; TILE] = (&mut slots[d_off..d_off + TILE])
                            .try_into()
                            .expect("checked tile");

                        for j in 0..TILE {
                            dst[j] = neg_lv[j].mul_add(uv[j], dst[j]);
                        }
                    }
                }

                fma_pos += u_len;
            }
        }

        ok
    }

    #[inline]
    fn solve_tile<const TILE: usize>(
        &self,
        slots: &[f64],
        rhs: &mut [f64],
        stride: usize,
        base: usize,
        min_pivot: f64,
        ok: &mut [bool; TILE],
    ) {
        for r in 1..self.n {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_off = r * stride + base;
            let mut sum: [f64; TILE] = rhs[r_off..r_off + TILE].try_into().expect("checked tile");

            for op in &self.fwd_ops[fs..fe] {
                let s_off = op.slot as usize * stride + base;
                let src_off = op.src_row as usize * stride + base;
                let lv: &[f64; TILE] = slots[s_off..s_off + TILE].try_into().expect("checked tile");
                let sv: &[f64; TILE] = rhs[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    sum[j] = (-lv[j]).mul_add(sv[j], sum[j]);
                }
            }

            rhs[r_off..r_off + TILE].copy_from_slice(&sum);
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let k_off = k * stride + base;
            let mut sum: [f64; TILE] = rhs[k_off..k_off + TILE].try_into().expect("checked tile");

            for op in &self.back_ops[bs..be] {
                let s_off = op.slot as usize * stride + base;
                let src_off = op.src_row as usize * stride + base;
                let uv: &[f64; TILE] = slots[s_off..s_off + TILE].try_into().expect("checked tile");
                let xv: &[f64; TILE] = rhs[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    sum[j] = (-uv[j]).mul_add(xv[j], sum[j]);
                }
            }

            let d_off = self.diag_slots[k] as usize * stride + base;
            let diag: &[f64; TILE] = slots[d_off..d_off + TILE].try_into().expect("checked tile");
            let dst: &mut [f64; TILE] = (&mut rhs[k_off..k_off + TILE])
                .try_into()
                .expect("checked tile");

            for j in 0..TILE {
                if ok[j] {
                    let d = diag[j];
                    let xk = sum[j] / d;

                    if pivot_ok(d, min_pivot) && xk.is_finite() {
                        dst[j] = xk;
                    } else {
                        ok[j] = false;
                        dst[j] = 0.0;
                    }
                }
            }
        }
    }

    #[inline]
    fn factor_lane_strided(
        &self,
        slots: &mut [f64],
        stride: usize,
        lane: usize,
        min_pivot: f64,
    ) -> bool {
        for k in 0..self.n {
            let piv = slots[self.diag_slots[k] as usize * stride + lane];
            if !pivot_ok(piv, min_pivot) {
                return false;
            }
            let inv_piv = 1.0 / piv;
            if !inv_piv.is_finite() {
                return false;
            }
            let ds = self.div_ptr[k] as usize;
            let de = self.div_ptr[k + 1] as usize;
            for op in &self.div_ops[ds..de] {
                slots[op.dst_slot as usize * stride + lane] *= inv_piv;
            }
            let fs = self.fma_ptr[k] as usize;
            let fe = self.fma_ptr[k + 1] as usize;
            for op in &self.fma_ops[fs..fe] {
                let lv = slots[op.l_slot as usize * stride + lane];
                let uv = slots[op.u_slot as usize * stride + lane];
                let dst = &mut slots[op.dst_slot as usize * stride + lane];
                *dst = (-lv).mul_add(uv, *dst);
            }
        }
        true
    }

    #[inline]
    fn solve_lane_strided(
        &self,
        slots: &[f64],
        rhs: &mut [f64],
        stride: usize,
        lane: usize,
        min_pivot: f64,
    ) -> bool {
        for op in &self.fwd_ops {
            let lv = slots[op.slot as usize * stride + lane];
            let src = rhs[op.src_row as usize * stride + lane];
            let dst = &mut rhs[op.dst_row as usize * stride + lane];
            *dst = (-lv).mul_add(src, *dst);
        }
        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let mut sum = rhs[k * stride + lane];
            for op in &self.back_ops[bs..be] {
                let uv = slots[op.slot as usize * stride + lane];
                let xv = rhs[op.src_row as usize * stride + lane];
                sum = (-uv).mul_add(xv, sum);
            }
            let diag = slots[self.diag_slots[k] as usize * stride + lane];
            if !pivot_ok(diag, min_pivot) {
                return false;
            }
            let xk = sum / diag;
            if !xk.is_finite() {
                return false;
            }
            rhs[k * stride + lane] = xk;
        }
        true
    }
}

#[inline]
fn pivot_ok(piv: f64, min_pivot: f64) -> bool {
    piv.is_finite() && piv != 0.0 && piv.abs() >= min_pivot
}

#[inline]
fn validate_min_pivot(min_pivot: f64) -> Result<(), SolveError> {
    if !min_pivot.is_finite() || min_pivot < 0.0 {
        return Err(SolveError::InvalidOption {
            name: "min_pivot",
            requirement: "finite and nonnegative",
        });
    }
    Ok(())
}

fn validate_slots_soa(
    num_slots: usize,
    batch_size: usize,
    stride: usize,
    slots_len: usize,
    ok_len: usize,
) -> Result<(), SolveError> {
    if stride < batch_size {
        return Err(SolveError::DimensionMismatch {
            expected: (batch_size, 1),
            actual: (stride, 1),
        });
    }
    if ok_len < batch_size {
        return Err(SolveError::DimensionMismatch {
            expected: (batch_size, 1),
            actual: (ok_len, 1),
        });
    }
    let need = num_slots
        .checked_mul(stride)
        .ok_or(SolveError::OutOfRange)?;
    if slots_len < need {
        return Err(SolveError::DimensionMismatch {
            expected: (need, 1),
            actual: (slots_len, 1),
        });
    }
    Ok(())
}

fn validate_single_vec_soa(
    n: usize,
    batch_size: usize,
    stride: usize,
    vec_len: usize,
) -> Result<(), SolveError> {
    if stride < batch_size {
        return Err(SolveError::DimensionMismatch {
            expected: (batch_size, 1),
            actual: (stride, 1),
        });
    }
    let need = n.checked_mul(stride).ok_or(SolveError::OutOfRange)?;
    if vec_len < need {
        return Err(SolveError::DimensionMismatch {
            expected: (need, 1),
            actual: (vec_len, 1),
        });
    }
    Ok(())
}

fn validate_vec_soa(
    n: usize,
    batch_size: usize,
    stride: usize,
    src_len: usize,
    dst_len: usize,
) -> Result<(), SolveError> {
    validate_single_vec_soa(n, batch_size, stride, src_len)?;
    validate_single_vec_soa(n, batch_size, stride, dst_len)
}

fn to_u32_perm(perm: &[usize]) -> Result<Vec<u32>, SolveError> {
    perm.iter()
        .map(|&v| u32::try_from(v).map_err(|_| StructureError::IndexOverflow.into()))
        .collect()
}

fn invert_perm(perm: &[u32]) -> Result<Vec<u32>, SolveError> {
    let n = perm.len();
    let mut inv = vec![u32::MAX; n];
    for (k, &orig) in perm.iter().enumerate() {
        let ou = orig as usize;
        if ou >= n || inv[ou] != u32::MAX {
            return Err(SolveError::InvalidFactorization);
        }
        inv[ou] = k as u32;
    }
    Ok(inv)
}

// Keep unused-import-free helper when NumericLuOptions is imported in tests or future hooks.
const _: fn() -> NumericLuOptions = NumericLuOptions::default;
