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
use gemmstone_core::{
    Complex, ConjTrans, Executor, KernelScalar, LANE_ALIGN, MatrixView, MemBuffer, MemStack,
    Scratch, SolveError, StackReq, StructureError,
};

/// Default minimum pivot magnitude below which a taped lane is flagged for full-pivoting fallback.
pub const DEFAULT_TAPE_MIN_PIVOT: f64 = 1e-18;

/// Contiguous lane width per L1-resident cache-line SoA slab (`16` `f64` lanes = `128` bytes).
pub const SOA_SLAB_WIDTH: usize = SOA_TILE_WIDE;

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
    /// Accepts any [`KernelScalar`] (`f32`, `f64`, `Complex<f32>`, `Complex<f64>`) and preserves
    /// every structural nonzero in `mat`'s sparsity pattern (including explicit zeros) so
    /// dynamically varying entries across batch lanes always have valid slots.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if any
    /// entry is NaN or infinite, [`SolveError`] if nominal LU factorization fails (e.g. singular
    /// pivot or overflow), or [`SolveError`] wrapping [`StructureError::IndexOverflow`] if
    /// dimensions or tape operation counts exceed `u32::MAX`.
    pub fn compile_from_sparse<T: KernelScalar, I: SparseIndex>(
        mat: CompressedView<'_, T, I>,
    ) -> Result<Self, SolveError> {
        Self::compile_from_sparse_with_options(mat, LuOptions::default())
    }

    /// Compile a branchless tape from a nominal sparse matrix with explicit [`LuOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.numeric` is invalid,
    /// [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if any entry
    /// is NaN or infinite, [`SolveError`] if nominal LU factorization fails, or [`SolveError`]
    /// wrapping [`StructureError::IndexOverflow`] if dimensions or tape counts exceed `u32::MAX`.
    pub fn compile_from_sparse_with_options<T: KernelScalar, I: SparseIndex>(
        mat: CompressedView<'_, T, I>,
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
    /// permutation, and structural sparsity pattern of an already-factored [`SparseLu`] of any
    /// scalar type (`f32`, `f64`, `Complex<f32>`, `Complex<f64>`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if `lu` is invalid, or [`SolveError`]
    /// wrapping [`StructureError::IndexOverflow`] if matrix dimensions, slot count, or tape
    /// operation counts exceed `u32::MAX`.
    pub fn compile_from_lu<T: KernelScalar, I: SparseIndex>(
        lu: &SparseLu<T, I>,
    ) -> Result<Self, SolveError> {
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
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if any
    /// entry is NaN or infinite, [`SolveError::singular`] if a zero or non-finite pivot occurs,
    /// [`SolveError::OutOfRange`] if an elimination multiplier overflows, or [`SolveError`]
    /// wrapping [`StructureError::IndexOverflow`] if dimensions or op counts exceed `u32::MAX`.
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

    /// CSR row pointers (`len == n + 1`) into the compact pivoted slot layout.
    #[inline]
    pub fn slot_row_ptr(&self) -> &[u32] {
        &self.slot_row_ptr
    }

    /// Strictly ascending pivoted column indices (`len == num_slots`) for each compact slot.
    #[inline]
    pub fn slot_col_idx(&self) -> &[u32] {
        &self.slot_col_idx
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
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `pattern` does not match `self.nrows()`, or
    /// [`SolveError`] wrapping [`StructureError::PatternMismatch`] if `pattern` contains an entry
    /// absent from the tape.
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
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `pattern_slots.len() != mat_values.len()`,
    /// `lane >= stride`, or `slots.len() < self.num_slots() * stride`; [`SolveError::OutOfRange`]
    /// on size multiplication overflow; or [`SolveError`] wrapping
    /// [`StructureError::PatternMismatch`] if a slot index exceeds `self.num_slots()`.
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
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_values.len()`, any lane's
    /// value slice length differs from `pattern_slots.len()`, or `slots` is too short;
    /// [`SolveError::OutOfRange`] on size overflow; or [`SolveError`] wrapping
    /// [`StructureError::PatternMismatch`] if any slot index is out of range.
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
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or either slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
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
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or either slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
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

    /// Permute original-order RHS vectors into pivoted order for `op(A) x = b`:
    /// `P b` for [`ConjTrans::NoTrans`] and `Qᵀ b` for [`ConjTrans::Trans`] /
    /// [`ConjTrans::ConjTrans`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or either slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
    pub fn permute_rhs_soa_trans(
        &self,
        mode: ConjTrans,
        rhs_orig: &[f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        match mode {
            ConjTrans::NoTrans => self.permute_rhs_soa(rhs_orig, rhs_piv, batch_size, stride),
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                validate_vec_soa(self.n, batch_size, stride, rhs_orig.len(), rhs_piv.len())?;

                for (piv_c, &orig_c) in self.col_perm.iter().enumerate() {
                    let src = orig_c as usize * stride;
                    let dst = piv_c * stride;
                    rhs_piv[dst..dst + batch_size]
                        .copy_from_slice(&rhs_orig[src..src + batch_size]);
                }

                Ok(())
            }
        }
    }

    /// Unpermute pivoted-order solutions back into original unknown order for `op(A) x = b`:
    /// `Q w` for [`ConjTrans::NoTrans`] and `Pᵀ y` for [`ConjTrans::Trans`] /
    /// [`ConjTrans::ConjTrans`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or either slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
    pub fn unpermute_sol_soa_trans(
        &self,
        mode: ConjTrans,
        sol_piv: &[f64],
        sol_orig: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        match mode {
            ConjTrans::NoTrans => self.unpermute_sol_soa(sol_piv, sol_orig, batch_size, stride),
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                validate_vec_soa(self.n, batch_size, stride, sol_piv.len(), sol_orig.len())?;

                for (piv_r, &orig_r) in self.row_perm.iter().enumerate() {
                    let src = piv_r * stride;
                    let dst = orig_r as usize * stride;
                    sol_orig[dst..dst + batch_size]
                        .copy_from_slice(&sol_piv[src..src + batch_size]);
                }

                Ok(())
            }
        }
    }

    /// Zero all tape slots for `lane` and scatter complex `mat_values` into planar-SoA buffers
    /// `(slots_re, slots_im)` (`slots_re[slot * stride + lane]`, `slots_im[slot * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `pattern_slots.len() != mat_values.len()`,
    /// `lane >= stride`, or `slots_re`/`slots_im` is shorter than `self.num_slots() * stride`;
    /// [`SolveError::OutOfRange`] on size overflow; or [`SolveError`] wrapping
    /// [`StructureError::PatternMismatch`] if a slot index is out of range.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_compressed_lane_complex(
        &self,
        pattern_slots: &[u32],
        mat_values: &[Complex<f64>],
        slots_re: &mut [f64],
        slots_im: &mut [f64],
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

        if slots_re.len() < need_slots || slots_im.len() < need_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (need_slots, 1),
                actual: (slots_re.len().min(slots_im.len()), 1),
            });
        }

        for s in 0..self.num_slots {
            let idx = s * stride + lane;
            slots_re[idx] = 0.0;
            slots_im[idx] = 0.0;
        }

        for (&slot, &val) in pattern_slots.iter().zip(mat_values.iter()) {
            let su = slot as usize;

            if su >= self.num_slots {
                return Err(StructureError::PatternMismatch.into());
            }

            let idx = su * stride + lane;
            slots_re[idx] = val.re;
            slots_im[idx] = val.im;
        }

        Ok(())
    }

    /// Scatter a batch of complex compressed value slices into planar-SoA buffers `(slots_re, slots_im)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_values.len()`, any lane slice
    /// length differs from `pattern_slots.len()`, or `slots_re`/`slots_im` is too short;
    /// [`SolveError::OutOfRange`] on size overflow; or [`SolveError`] wrapping
    /// [`StructureError::PatternMismatch`] if a slot index is out of range.
    pub fn scatter_compressed_batch_complex(
        &self,
        pattern_slots: &[u32],
        batch_values: &[&[Complex<f64>]],
        slots_re: &mut [f64],
        slots_im: &mut [f64],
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
            self.scatter_compressed_lane_complex(
                pattern_slots,
                vals,
                slots_re,
                slots_im,
                lane,
                stride,
            )?;
        }

        Ok(())
    }

    /// Permute planar-SoA complex RHS vectors `(rhs_orig_re, rhs_orig_im)` into pivoted order.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or any planar slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn permute_rhs_soa_complex(
        &self,
        rhs_orig_re: &[f64],
        rhs_orig_im: &[f64],
        rhs_piv_re: &mut [f64],
        rhs_piv_im: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        self.permute_rhs_soa(rhs_orig_re, rhs_piv_re, batch_size, stride)?;
        self.permute_rhs_soa(rhs_orig_im, rhs_piv_im, batch_size, stride)
    }

    /// Unpermute planar-SoA complex solutions `(sol_piv_re, sol_piv_im)` back into original order.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or any planar slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn unpermute_sol_soa_complex(
        &self,
        sol_piv_re: &[f64],
        sol_piv_im: &[f64],
        sol_orig_re: &mut [f64],
        sol_orig_im: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        self.unpermute_sol_soa(sol_piv_re, sol_orig_re, batch_size, stride)?;
        self.unpermute_sol_soa(sol_piv_im, sol_orig_im, batch_size, stride)
    }

    /// Permute planar-SoA complex RHS vectors into pivoted order for `op(A) x = b`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or any planar slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn permute_rhs_soa_complex_trans(
        &self,
        mode: ConjTrans,
        rhs_orig_re: &[f64],
        rhs_orig_im: &[f64],
        rhs_piv_re: &mut [f64],
        rhs_piv_im: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        self.permute_rhs_soa_trans(mode, rhs_orig_re, rhs_piv_re, batch_size, stride)?;
        self.permute_rhs_soa_trans(mode, rhs_orig_im, rhs_piv_im, batch_size, stride)
    }

    /// Unpermute planar-SoA complex solutions back into original unknown order for `op(A) x = b`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or any planar slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn unpermute_sol_soa_complex_trans(
        &self,
        mode: ConjTrans,
        sol_piv_re: &[f64],
        sol_piv_im: &[f64],
        sol_orig_re: &mut [f64],
        sol_orig_im: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        self.unpermute_sol_soa_trans(mode, sol_piv_re, sol_orig_re, batch_size, stride)?;
        self.unpermute_sol_soa_trans(mode, sol_piv_im, sol_orig_im, batch_size, stride)
    }

    /// Factor a single lane's compacted `slots` in place.
    ///
    /// Returns `Ok(false)` if any pivot drops below `min_pivot` or becomes non-finite.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if `slots.len() < self.num_slots()`.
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
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if `slots.len() < self.num_slots()` or
    /// `rhs_piv.len() < self.nrows()`.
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
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if `slots.len() < self.num_slots()` or
    /// `rhs_piv.len() < self.nrows()`.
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
    /// (or any `n` via [`Self::solve_single_with_work`]).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if `slots.len() < self.num_slots()`,
    /// `rhs_orig.len() != self.nrows()`, or `sol_orig.len() != self.nrows()`.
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
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if `slots.len() < self.num_slots()`,
    /// `rhs_orig.len() != self.nrows()`, `sol_orig.len() != self.nrows()`, or
    /// `work.len() < self.nrows()`.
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

    /// Solve `op(L U) z = rhs_piv` in place for a single lane with **zero heap allocations**.
    ///
    /// For [`ConjTrans::NoTrans`], solves `L U z = rhs_piv`. For [`ConjTrans::Trans`] and
    /// [`ConjTrans::ConjTrans`], solves `Uᵀ Lᵀ y = rhs_piv` reusing the existing `L`/`U` tape.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if `slots.len() < self.num_slots()` or
    /// `rhs_piv.len() < self.nrows()`.
    #[inline]
    pub fn solve_pivoted_single_trans(
        &self,
        mode: ConjTrans,
        slots: &[f64],
        rhs_piv: &mut [f64],
        min_pivot: f64,
    ) -> Result<bool, SolveError> {
        match mode {
            ConjTrans::NoTrans => self.solve_pivoted_single(slots, rhs_piv, min_pivot),
            ConjTrans::Trans | ConjTrans::ConjTrans => {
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

                Ok(self.solve_pivoted_single_trans_unchecked(slots, rhs_piv, min_pivot))
            }
        }
    }

    /// Solve `op(A) x = rhs_orig` in original coordinates for a single lane reusing factored
    /// `slots`, with zero heap allocations for `n <= 256` (or any `n` via
    /// [`Self::solve_single_trans_with_work`]).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if `slots.len() < self.num_slots()`,
    /// `rhs_orig.len() != self.nrows()`, or `sol_orig.len() != self.nrows()`.
    pub fn solve_single_trans(
        &self,
        mode: ConjTrans,
        slots: &[f64],
        rhs_orig: &[f64],
        sol_orig: &mut [f64],
        min_pivot: f64,
    ) -> Result<bool, SolveError> {
        if self.n <= 256 {
            let mut work = [0.0_f64; 256];
            self.solve_single_trans_with_work(
                mode,
                slots,
                rhs_orig,
                sol_orig,
                &mut work[..self.n],
                min_pivot,
            )
        } else {
            let mut work = vec![0.0_f64; self.n];
            self.solve_single_trans_with_work(mode, slots, rhs_orig, sol_orig, &mut work, min_pivot)
        }
    }

    /// Zero-allocation single-lane solve of `op(A) x = rhs_orig` using caller-supplied `work`
    /// of length `>= self.nrows()`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if any slice length is incompatible.
    pub fn solve_single_trans_with_work(
        &self,
        mode: ConjTrans,
        slots: &[f64],
        rhs_orig: &[f64],
        sol_orig: &mut [f64],
        work: &mut [f64],
        min_pivot: f64,
    ) -> Result<bool, SolveError> {
        match mode {
            ConjTrans::NoTrans => {
                self.solve_single_with_work(slots, rhs_orig, sol_orig, work, min_pivot)
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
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

                for (piv_c, &orig_c) in self.col_perm.iter().enumerate() {
                    work[piv_c] = rhs_orig[orig_c as usize];
                }

                if !self.solve_pivoted_single_trans_unchecked(slots, &mut work[..self.n], min_pivot)
                {
                    return Ok(false);
                }

                for (piv_r, &orig_r) in self.row_perm.iter().enumerate() {
                    sol_orig[orig_r as usize] = work[piv_r];
                }

                Ok(true)
            }
        }
    }

    /// Factor `batch_size` matrices in place in SoA layout (`slots[slot * stride + lane]`),
    /// processing 8 lanes per L1-resident SIMD tile.
    ///
    /// Writes per-lane pivot stability into `ok_lanes[0..batch_size]` and returns the count of
    /// stable lanes. Unstable lanes (`ok_lanes[t] == false`) should fall back to full pivoting.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`,
    /// `slots.len() < self.num_slots() * stride`, or `ok_lanes.len() < batch_size`, or
    /// [`SolveError::OutOfRange`] on size overflow.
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
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`, `slots`, `rhs_piv`, or
    /// `ok_lanes` is too short, or [`SolveError::OutOfRange`] on size overflow.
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

    /// Solve `op(L U) z = rhs_piv` in place for `batch_size` real lanes in SoA layout
    /// (`slots[slot * stride + lane]`, `rhs_piv[piv_idx * stride + lane]`) with **zero heap
    /// allocations**, reusing the existing taped `L` and `U` factors.
    ///
    /// - [`ConjTrans::NoTrans`]: solves `L U z = rhs_piv` (where `rhs_piv = P b`, `x = Q z`).
    /// - [`ConjTrans::Trans`] / [`ConjTrans::ConjTrans`]: solves `Uᵀ Lᵀ y = rhs_piv` (where
    ///   `rhs_piv = Qᵀ b`, `x = Pᵀ y`).
    ///
    /// Pair with [`Self::permute_rhs_soa_trans`] and [`Self::unpermute_sol_soa_trans`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`, `slots`, `rhs_piv`, or
    /// `ok_lanes` is too short, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pivoted_soa_trans(
        &self,
        mode: ConjTrans,
        slots: &[f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<usize, SolveError> {
        if mode == ConjTrans::NoTrans {
            return self.solve_pivoted_soa(slots, rhs_piv, batch_size, stride, min_pivot, ok_lanes);
        }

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
            self.solve_tile_trans::<SOA_TILE_WIDE>(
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
            self.solve_tile_trans::<SOA_TILE>(
                slots,
                rhs_piv,
                stride,
                base,
                min_pivot,
                &mut chunk_ok,
            );

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.solve_lane_strided_trans(slots, rhs_piv, stride, base, min_pivot);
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
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`, `slots`, `rhs_piv`, or
    /// `ok_lanes` is too short, or [`SolveError::OutOfRange`] on size overflow.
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

    /// Required number of `f64` elements for a zero-copy L1-slabbed `slots` buffer covering
    /// `batch_size` lanes (`ceil(batch_size / SOA_SLAB_WIDTH) * num_slots * SOA_SLAB_WIDTH`).
    #[inline]
    pub fn slab_slots_len(&self, batch_size: usize) -> usize {
        batch_size.div_ceil(SOA_SLAB_WIDTH) * self.num_slots * SOA_SLAB_WIDTH
    }

    /// Required number of `f64` elements for a zero-copy L1-slabbed `rhs` buffer covering
    /// `batch_size` lanes (`ceil(batch_size / SOA_SLAB_WIDTH) * nrows * SOA_SLAB_WIDTH`).
    #[inline]
    pub fn slab_rhs_len(&self, batch_size: usize) -> usize {
        batch_size.div_ceil(SOA_SLAB_WIDTH) * self.n * SOA_SLAB_WIDTH
    }

    /// Zero and scatter one lane of `mat_values` into a zero-copy L1-slabbed `slots` buffer
    /// (`slab_idx * num_slots * SOA_SLAB_WIDTH + slot * SOA_SLAB_WIDTH + local_lane`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `pattern_slots.len() != mat_values.len()`,
    /// `lane >= batch_size`, or `slabs.len() < self.slab_slots_len(batch_size)`, or
    /// [`SolveError`] wrapping [`StructureError::PatternMismatch`] if a slot index is out of
    /// range.
    pub fn scatter_compressed_slab_lane(
        &self,
        pattern_slots: &[u32],
        mat_values: &[f64],
        slabs: &mut [f64],
        lane: usize,
        batch_size: usize,
    ) -> Result<(), SolveError> {
        if pattern_slots.len() != mat_values.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (pattern_slots.len(), 1),
                actual: (mat_values.len(), 1),
            });
        }

        if lane >= batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (lane + 1, 1),
            });
        }

        let need = self.slab_slots_len(batch_size);

        if slabs.len() < need {
            return Err(SolveError::DimensionMismatch {
                expected: (need, 1),
                actual: (slabs.len(), 1),
            });
        }

        let slab_idx = lane / SOA_SLAB_WIDTH;
        let local_lane = lane % SOA_SLAB_WIDTH;
        let slab_base = slab_idx * self.num_slots * SOA_SLAB_WIDTH;

        for s in 0..self.num_slots {
            slabs[slab_base + s * SOA_SLAB_WIDTH + local_lane] = 0.0;
        }

        for (&slot, &val) in pattern_slots.iter().zip(mat_values.iter()) {
            let su = slot as usize;

            if su >= self.num_slots {
                return Err(StructureError::PatternMismatch.into());
            }

            slabs[slab_base + su * SOA_SLAB_WIDTH + local_lane] = val;
        }

        Ok(())
    }

    /// Zero and scatter one complex lane into zero-copy L1-slabbed planar buffers
    /// `(slabs_re, slabs_im)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `pattern_slots.len() != mat_values.len()`,
    /// `lane >= batch_size`, or `slabs_re`/`slabs_im` is shorter than
    /// `self.slab_slots_len(batch_size)`, or [`SolveError`] wrapping
    /// [`StructureError::PatternMismatch`] if a slot index is out of range.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_compressed_slab_lane_complex(
        &self,
        pattern_slots: &[u32],
        mat_values: &[Complex<f64>],
        slabs_re: &mut [f64],
        slabs_im: &mut [f64],
        lane: usize,
        batch_size: usize,
    ) -> Result<(), SolveError> {
        if pattern_slots.len() != mat_values.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (pattern_slots.len(), 1),
                actual: (mat_values.len(), 1),
            });
        }

        if lane >= batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (lane + 1, 1),
            });
        }

        let need = self.slab_slots_len(batch_size);

        if slabs_re.len() < need || slabs_im.len() < need {
            return Err(SolveError::DimensionMismatch {
                expected: (need, 1),
                actual: (slabs_re.len().min(slabs_im.len()), 1),
            });
        }

        let slab_idx = lane / SOA_SLAB_WIDTH;
        let local_lane = lane % SOA_SLAB_WIDTH;
        let slab_base = slab_idx * self.num_slots * SOA_SLAB_WIDTH;

        for s in 0..self.num_slots {
            let idx = slab_base + s * SOA_SLAB_WIDTH + local_lane;
            slabs_re[idx] = 0.0;
            slabs_im[idx] = 0.0;
        }

        for (&slot, &val) in pattern_slots.iter().zip(mat_values.iter()) {
            let su = slot as usize;

            if su >= self.num_slots {
                return Err(StructureError::PatternMismatch.into());
            }

            let idx = slab_base + su * SOA_SLAB_WIDTH + local_lane;
            slabs_re[idx] = val.re;
            slabs_im[idx] = val.im;
        }

        Ok(())
    }

    /// Scratch required for [`Self::factor_soa_with_executor`].
    pub fn factor_soa_scratch_req(&self, batch_size: usize, exec: Executor<'_>) -> StackReq {
        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return StackReq::EMPTY;
        }

        StackReq::new_aligned::<f64>(self.slab_slots_len(batch_size), LANE_ALIGN)
    }

    /// Scratch required for [`Self::solve_pivoted_soa_with_executor`].
    pub fn solve_soa_scratch_req(&self, batch_size: usize, exec: Executor<'_>) -> StackReq {
        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return StackReq::EMPTY;
        }

        StackReq::new_aligned::<f64>(self.slab_rhs_len(batch_size), LANE_ALIGN)
    }

    /// Scratch required for [`Self::factor_and_solve_pivoted_soa_with_executor`].
    pub fn factor_and_solve_soa_scratch_req(
        &self,
        batch_size: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return StackReq::EMPTY;
        }

        StackReq::new_aligned::<f64>(self.slab_slots_len(batch_size), LANE_ALIGN).and(
            StackReq::new_aligned::<f64>(self.slab_rhs_len(batch_size), LANE_ALIGN),
        )
    }

    /// Scratch required for [`Self::factor_soa_complex_with_executor`].
    pub fn factor_soa_complex_scratch_req(
        &self,
        batch_size: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        let one = self.factor_soa_scratch_req(batch_size, exec);
        one.and(one)
    }

    /// Scratch required for [`Self::solve_pivoted_soa_complex_with_executor`].
    pub fn solve_soa_complex_scratch_req(&self, batch_size: usize, exec: Executor<'_>) -> StackReq {
        let one = self.solve_soa_scratch_req(batch_size, exec);
        one.and(one)
    }

    /// Scratch required for [`Self::factor_and_solve_pivoted_soa_complex_with_executor`].
    pub fn factor_and_solve_soa_complex_scratch_req(
        &self,
        batch_size: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        let one = self.factor_and_solve_soa_scratch_req(batch_size, exec);
        one.and(one)
    }

    /// Parallel `Executor::join` flat-SoA factorization producing bit-identical results to
    /// [`Self::factor_soa`] with zero heap allocations when `scratch` is pre-sized via
    /// [`Self::factor_soa_scratch_req`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, [`SolveError::DimensionMismatch`] if `stride`,
    /// `slots`, or `ok_lanes` is too small, [`SolveError::OutOfRange`] on size overflow, or
    /// [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::factor_soa_scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn factor_soa_with_executor<'s>(
        &self,
        slots: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots.len(),
            ok_lanes.len(),
        )?;

        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return self.factor_soa(slots, batch_size, stride, min_pivot, ok_lanes);
        }

        let mut scratch = scratch.into();
        let req = self.factor_soa_scratch_req(batch_size, exec);
        let stack = scratch.try_as_stack(req)?;
        let (mut slab_buf, sub_stack) =
            stack.make_aligned_with::<f64>(self.slab_slots_len(batch_size), LANE_ALIGN, |_| 0.0);

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        let ok_count = self.par_gather_and_factor_real(
            slots,
            stride,
            batch_size,
            min_pivot,
            0,
            num_slabs,
            &mut slab_buf,
            &mut ok_lanes[..batch_size],
            exec,
            sub_stack,
        );

        par_scatter_slabs_to_soa(
            &slab_buf,
            slots,
            self.num_slots,
            0,
            self.num_slots,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );

        Ok(ok_count)
    }

    /// Parallel `Executor::join` flat-SoA pivoted triangular solve producing bit-identical results
    /// to [`Self::solve_pivoted_soa`] with zero heap allocations when `scratch` is pre-sized via
    /// [`Self::solve_soa_scratch_req`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, [`SolveError::DimensionMismatch`] if `stride`,
    /// `slots`, `rhs_piv`, or `ok_lanes` is too small, [`SolveError::OutOfRange`] on size
    /// overflow, or [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::solve_soa_scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pivoted_soa_with_executor<'s>(
        &self,
        slots: &[f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots.len(),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_piv.len())?;

        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return self.solve_pivoted_soa(slots, rhs_piv, batch_size, stride, min_pivot, ok_lanes);
        }

        let mut scratch = scratch.into();
        let req = self.solve_soa_scratch_req(batch_size, exec);
        let stack = scratch.try_as_stack(req)?;
        let (mut rhs_slabs, sub_stack) =
            stack.make_aligned_with::<f64>(self.slab_rhs_len(batch_size), LANE_ALIGN, |_| 0.0);

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        let ok_count = self.par_gather_and_solve_real(
            slots,
            rhs_piv,
            stride,
            batch_size,
            min_pivot,
            0,
            num_slabs,
            &mut rhs_slabs,
            &mut ok_lanes[..batch_size],
            exec,
            sub_stack,
        );

        par_scatter_slabs_to_soa(
            &rhs_slabs, rhs_piv, self.n, 0, self.n, batch_size, stride, num_slabs, exec, sub_stack,
        );

        Ok(ok_count)
    }

    /// Parallel `Executor::join` fused flat-SoA factorization + pivoted triangular solve
    /// producing bit-identical results to [`Self::factor_and_solve_pivoted_soa`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, [`SolveError::DimensionMismatch`] if `stride`,
    /// `slots`, `rhs_piv`, or `ok_lanes` is too small, [`SolveError::OutOfRange`] on size
    /// overflow, or [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::factor_and_solve_soa_scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pivoted_soa_with_executor<'s>(
        &self,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots.len(),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_piv.len())?;

        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return self.factor_and_solve_pivoted_soa(
                slots, rhs_piv, batch_size, stride, min_pivot, ok_lanes,
            );
        }

        let mut scratch = scratch.into();
        let req = self.factor_and_solve_soa_scratch_req(batch_size, exec);
        let stack = scratch.try_as_stack(req)?;
        let (mut slab_buf, stack) =
            stack.make_aligned_with::<f64>(self.slab_slots_len(batch_size), LANE_ALIGN, |_| 0.0);
        let (mut rhs_slabs, sub_stack) =
            stack.make_aligned_with::<f64>(self.slab_rhs_len(batch_size), LANE_ALIGN, |_| 0.0);

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        let ok_count = self.par_gather_factor_and_solve_real(
            slots,
            rhs_piv,
            stride,
            batch_size,
            min_pivot,
            0,
            num_slabs,
            &mut slab_buf,
            &mut rhs_slabs,
            &mut ok_lanes[..batch_size],
            exec,
            sub_stack,
        );

        par_scatter_slabs_to_soa(
            &slab_buf,
            slots,
            self.num_slots,
            0,
            self.num_slots,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &rhs_slabs, rhs_piv, self.n, 0, self.n, batch_size, stride, num_slabs, exec, sub_stack,
        );

        Ok(ok_count)
    }

    /// Zero-copy, zero-scratch parallel factorization on contiguous `SOA_SLAB_WIDTH`-wide
    /// L1-resident slabs (`slab_idx * num_slots * 16 + slot * 16 + local_lane`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, or [`SolveError::DimensionMismatch`] if
    /// `ok_lanes.len() < batch_size` or `slabs_slots.len() < self.slab_slots_len(batch_size)`.
    pub fn factor_slabs_with_executor(
        &self,
        slabs_slots: &mut [f64],
        batch_size: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
        exec: Executor<'_>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        validate_min_pivot(min_pivot)?;

        if ok_lanes.len() < batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (ok_lanes.len(), 1),
            });
        }

        let need_slots = self.slab_slots_len(batch_size);

        if slabs_slots.len() < need_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (need_slots, 1),
                actual: (slabs_slots.len(), 1),
            });
        }

        if batch_size == 0 {
            return Ok(0);
        }

        if self.n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(batch_size);
        }

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        Ok(self.par_factor_slabs_in_place_real(
            &mut slabs_slots[..need_slots],
            &mut ok_lanes[..batch_size],
            0,
            num_slabs,
            batch_size,
            min_pivot,
            exec,
            MemStack::new(&mut []),
        ))
    }

    /// Zero-copy, zero-scratch parallel fused factorization + pivoted solve on contiguous
    /// `SOA_SLAB_WIDTH`-wide L1-resident slabs.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, or [`SolveError::DimensionMismatch`] if `ok_lanes`,
    /// `slabs_slots`, or `slabs_rhs` is shorter than required for `batch_size`.
    pub fn factor_and_solve_slabs_with_executor(
        &self,
        slabs_slots: &mut [f64],
        slabs_rhs: &mut [f64],
        batch_size: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
        exec: Executor<'_>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        validate_min_pivot(min_pivot)?;

        if ok_lanes.len() < batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (ok_lanes.len(), 1),
            });
        }

        let need_slots = self.slab_slots_len(batch_size);
        let need_rhs = self.slab_rhs_len(batch_size);

        if slabs_slots.len() < need_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (need_slots, 1),
                actual: (slabs_slots.len(), 1),
            });
        }

        if slabs_rhs.len() < need_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (need_rhs, 1),
                actual: (slabs_rhs.len(), 1),
            });
        }

        if batch_size == 0 {
            return Ok(0);
        }

        if self.n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(batch_size);
        }

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        Ok(self.par_factor_and_solve_slabs_in_place_real(
            &mut slabs_slots[..need_slots],
            &mut slabs_rhs[..need_rhs],
            &mut ok_lanes[..batch_size],
            0,
            num_slabs,
            batch_size,
            min_pivot,
            exec,
            MemStack::new(&mut []),
        ))
    }

    /// Factor `batch_size` complex matrices in place in planar-SoA layout
    /// (`slots_re[slot * stride + lane]`, `slots_im[slot * stride + lane]`) using 16/8-wide
    /// cache-line SIMD tiles.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`, `slots_re`/`slots_im` is too
    /// short, or `ok_lanes.len() < batch_size`, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_soa_complex(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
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
            slots_re.len().min(slots_im.len()),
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
            let chunk_ok = self.factor_tile_complex::<SOA_TILE_WIDE>(
                slots_re,
                slots_im,
                stride,
                base,
                SOA_TILE_WIDE,
                min_pivot,
            );

            for j in 0..SOA_TILE_WIDE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE_WIDE;
        }

        while base + SOA_TILE <= batch_size {
            let chunk_ok = self.factor_tile_complex::<SOA_TILE>(
                slots_re, slots_im, stride, base, SOA_TILE, min_pivot,
            );

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.factor_lane_strided_complex(slots_re, slots_im, stride, base, min_pivot);
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    /// Solve `L U z = rhs_piv` in place for `batch_size` complex lanes in planar-SoA layout.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size` or any slot, RHS, or status
    /// slice is too short, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pivoted_soa_complex(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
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
            slots_re.len().min(slots_im.len()),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_re.len().min(rhs_im.len()))?;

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
            self.solve_tile_complex::<SOA_TILE_WIDE>(
                slots_re,
                slots_im,
                rhs_re,
                rhs_im,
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
            self.solve_tile_complex::<SOA_TILE>(
                slots_re,
                slots_im,
                rhs_re,
                rhs_im,
                stride,
                base,
                min_pivot,
                &mut chunk_ok,
            );

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.solve_lane_strided_complex(
                slots_re, slots_im, rhs_re, rhs_im, stride, base, min_pivot,
            );
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    /// Solve `op(L U) z = rhs_piv` in place for `batch_size` complex lanes in planar-SoA layout
    /// with **zero heap allocations**, reusing the existing taped `L` and `U` factors.
    ///
    /// - [`ConjTrans::NoTrans`]: solves `L U z = rhs_piv` (`rhs_piv = P b`, `x = Q z`).
    /// - [`ConjTrans::Trans`]: solves `Uᵀ Lᵀ y = rhs_piv` (`rhs_piv = Qᵀ b`, `x = Pᵀ y`).
    /// - [`ConjTrans::ConjTrans`]: solves `Uᴴ Lᴴ y = rhs_piv` (`rhs_piv = Qᵀ b`, `x = Pᵀ y`).
    ///
    /// Pair with [`Self::permute_rhs_soa_complex_trans`] and
    /// [`Self::unpermute_sol_soa_complex_trans`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size` or any slot, RHS, or status
    /// slice is too short, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pivoted_soa_complex_trans(
        &self,
        mode: ConjTrans,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<usize, SolveError> {
        match mode {
            ConjTrans::NoTrans => self.solve_pivoted_soa_complex(
                slots_re, slots_im, rhs_re, rhs_im, batch_size, stride, min_pivot, ok_lanes,
            ),
            ConjTrans::Trans => self.solve_pivoted_soa_complex_trans_impl::<false>(
                slots_re, slots_im, rhs_re, rhs_im, batch_size, stride, min_pivot, ok_lanes,
            ),
            ConjTrans::ConjTrans => self.solve_pivoted_soa_complex_trans_impl::<true>(
                slots_re, slots_im, rhs_re, rhs_im, batch_size, stride, min_pivot, ok_lanes,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_pivoted_soa_complex_trans_impl<const CONJ: bool>(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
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
            slots_re.len().min(slots_im.len()),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_re.len().min(rhs_im.len()))?;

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
            self.solve_tile_complex_trans::<SOA_TILE_WIDE, CONJ>(
                slots_re,
                slots_im,
                rhs_re,
                rhs_im,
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
            self.solve_tile_complex_trans::<SOA_TILE, CONJ>(
                slots_re,
                slots_im,
                rhs_re,
                rhs_im,
                stride,
                base,
                min_pivot,
                &mut chunk_ok,
            );

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.solve_lane_strided_complex_trans::<CONJ>(
                slots_re, slots_im, rhs_re, rhs_im, stride, base, min_pivot,
            );
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    /// Fused planar-SoA complex factorization + pivoted triangular solve over `batch_size` lanes.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size` or any slot, RHS, or status
    /// slice is too short, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pivoted_soa_complex(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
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
            slots_re.len().min(slots_im.len()),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_re.len().min(rhs_im.len()))?;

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
            let mut chunk_ok = self.factor_tile_complex::<SOA_TILE_WIDE>(
                slots_re,
                slots_im,
                stride,
                base,
                SOA_TILE_WIDE,
                min_pivot,
            );

            if chunk_ok.iter().any(|&v| v) {
                self.solve_tile_complex::<SOA_TILE_WIDE>(
                    slots_re,
                    slots_im,
                    rhs_re,
                    rhs_im,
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
            let mut chunk_ok = self.factor_tile_complex::<SOA_TILE>(
                slots_re, slots_im, stride, base, SOA_TILE, min_pivot,
            );

            if chunk_ok.iter().any(|&v| v) {
                self.solve_tile_complex::<SOA_TILE>(
                    slots_re,
                    slots_im,
                    rhs_re,
                    rhs_im,
                    stride,
                    base,
                    min_pivot,
                    &mut chunk_ok,
                );
            }

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.factor_lane_strided_complex(slots_re, slots_im, stride, base, min_pivot)
                && self.solve_lane_strided_complex(
                    slots_re, slots_im, rhs_re, rhs_im, stride, base, min_pivot,
                );
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    /// Parallel `Executor::join` planar-SoA complex factorization producing bit-identical results
    /// to [`Self::factor_soa_complex`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, [`SolveError::DimensionMismatch`] if `stride`,
    /// `slots_re`/`slots_im`, or `ok_lanes` is too small, [`SolveError::OutOfRange`] on size
    /// overflow, or [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::factor_soa_complex_scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn factor_soa_complex_with_executor<'s>(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots_re.len().min(slots_im.len()),
            ok_lanes.len(),
        )?;

        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return self
                .factor_soa_complex(slots_re, slots_im, batch_size, stride, min_pivot, ok_lanes);
        }

        let mut scratch = scratch.into();
        let req = self.factor_soa_complex_scratch_req(batch_size, exec);
        let stack = scratch.try_as_stack(req)?;
        let len = self.slab_slots_len(batch_size);
        let (mut slab_re, stack) = stack.make_aligned_with::<f64>(len, LANE_ALIGN, |_| 0.0);
        let (mut slab_im, sub_stack) = stack.make_aligned_with::<f64>(len, LANE_ALIGN, |_| 0.0);

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        let ok_count = self.par_gather_and_factor_complex(
            slots_re,
            slots_im,
            stride,
            batch_size,
            min_pivot,
            0,
            num_slabs,
            &mut slab_re,
            &mut slab_im,
            &mut ok_lanes[..batch_size],
            exec,
            sub_stack,
        );

        par_scatter_slabs_to_soa(
            &slab_re,
            slots_re,
            self.num_slots,
            0,
            self.num_slots,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &slab_im,
            slots_im,
            self.num_slots,
            0,
            self.num_slots,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );

        Ok(ok_count)
    }

    /// Parallel `Executor::join` planar-SoA complex pivoted solve producing bit-identical results
    /// to [`Self::solve_pivoted_soa_complex`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, [`SolveError::DimensionMismatch`] if `stride` or
    /// any slot, RHS, or status slice is too small, [`SolveError::OutOfRange`] on size overflow,
    /// or [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::solve_soa_complex_scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pivoted_soa_complex_with_executor<'s>(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots_re.len().min(slots_im.len()),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_re.len().min(rhs_im.len()))?;

        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return self.solve_pivoted_soa_complex(
                slots_re, slots_im, rhs_re, rhs_im, batch_size, stride, min_pivot, ok_lanes,
            );
        }

        let mut scratch = scratch.into();
        let req = self.solve_soa_complex_scratch_req(batch_size, exec);
        let stack = scratch.try_as_stack(req)?;
        let len = self.slab_rhs_len(batch_size);
        let (mut rhs_slabs_re, stack) = stack.make_aligned_with::<f64>(len, LANE_ALIGN, |_| 0.0);
        let (mut rhs_slabs_im, sub_stack) =
            stack.make_aligned_with::<f64>(len, LANE_ALIGN, |_| 0.0);

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        let ok_count = self.par_gather_and_solve_complex(
            slots_re,
            slots_im,
            rhs_re,
            rhs_im,
            stride,
            batch_size,
            min_pivot,
            0,
            num_slabs,
            &mut rhs_slabs_re,
            &mut rhs_slabs_im,
            &mut ok_lanes[..batch_size],
            exec,
            sub_stack,
        );

        par_scatter_slabs_to_soa(
            &rhs_slabs_re,
            rhs_re,
            self.n,
            0,
            self.n,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &rhs_slabs_im,
            rhs_im,
            self.n,
            0,
            self.n,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );

        Ok(ok_count)
    }

    /// Parallel `Executor::join` fused planar-SoA complex factorization + pivoted solve producing
    /// bit-identical results to [`Self::factor_and_solve_pivoted_soa_complex`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, [`SolveError::DimensionMismatch`] if `stride` or
    /// any slot, RHS, or status slice is too small, [`SolveError::OutOfRange`] on size overflow,
    /// or [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::factor_and_solve_soa_complex_scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pivoted_soa_complex_with_executor<'s>(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots_re.len().min(slots_im.len()),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_re.len().min(rhs_im.len()))?;

        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return self.factor_and_solve_pivoted_soa_complex(
                slots_re, slots_im, rhs_re, rhs_im, batch_size, stride, min_pivot, ok_lanes,
            );
        }

        let mut scratch = scratch.into();
        let req = self.factor_and_solve_soa_complex_scratch_req(batch_size, exec);
        let stack = scratch.try_as_stack(req)?;
        let s_len = self.slab_slots_len(batch_size);
        let r_len = self.slab_rhs_len(batch_size);
        let (mut slab_re, stack) = stack.make_aligned_with::<f64>(s_len, LANE_ALIGN, |_| 0.0);
        let (mut slab_im, stack) = stack.make_aligned_with::<f64>(s_len, LANE_ALIGN, |_| 0.0);
        let (mut rhs_slabs_re, stack) = stack.make_aligned_with::<f64>(r_len, LANE_ALIGN, |_| 0.0);
        let (mut rhs_slabs_im, sub_stack) =
            stack.make_aligned_with::<f64>(r_len, LANE_ALIGN, |_| 0.0);

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        let ok_count = self.par_gather_factor_and_solve_complex(
            slots_re,
            slots_im,
            rhs_re,
            rhs_im,
            stride,
            batch_size,
            min_pivot,
            0,
            num_slabs,
            &mut slab_re,
            &mut slab_im,
            &mut rhs_slabs_re,
            &mut rhs_slabs_im,
            &mut ok_lanes[..batch_size],
            exec,
            sub_stack,
        );

        par_scatter_slabs_to_soa(
            &slab_re,
            slots_re,
            self.num_slots,
            0,
            self.num_slots,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &slab_im,
            slots_im,
            self.num_slots,
            0,
            self.num_slots,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &rhs_slabs_re,
            rhs_re,
            self.n,
            0,
            self.n,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &rhs_slabs_im,
            rhs_im,
            self.n,
            0,
            self.n,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );

        Ok(ok_count)
    }

    /// Zero-copy, zero-scratch parallel fused complex factorization + pivoted solve on contiguous
    /// `SOA_SLAB_WIDTH`-wide planar L1-resident slabs.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, or [`SolveError::DimensionMismatch`] if `ok_lanes`
    /// or any planar slab slice is shorter than required for `batch_size`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_slabs_complex_with_executor(
        &self,
        slabs_slots_re: &mut [f64],
        slabs_slots_im: &mut [f64],
        slabs_rhs_re: &mut [f64],
        slabs_rhs_im: &mut [f64],
        batch_size: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
        exec: Executor<'_>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        validate_min_pivot(min_pivot)?;

        if ok_lanes.len() < batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (ok_lanes.len(), 1),
            });
        }

        let need_slots = self.slab_slots_len(batch_size);
        let need_rhs = self.slab_rhs_len(batch_size);

        if slabs_slots_re.len() < need_slots || slabs_slots_im.len() < need_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (need_slots, 1),
                actual: (slabs_slots_re.len().min(slabs_slots_im.len()), 1),
            });
        }

        if slabs_rhs_re.len() < need_rhs || slabs_rhs_im.len() < need_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (need_rhs, 1),
                actual: (slabs_rhs_re.len().min(slabs_rhs_im.len()), 1),
            });
        }

        if batch_size == 0 {
            return Ok(0);
        }

        if self.n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(batch_size);
        }

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        Ok(self.par_factor_and_solve_slabs_in_place_complex(
            &mut slabs_slots_re[..need_slots],
            &mut slabs_slots_im[..need_slots],
            &mut slabs_rhs_re[..need_rhs],
            &mut slabs_rhs_im[..need_rhs],
            &mut ok_lanes[..batch_size],
            0,
            num_slabs,
            batch_size,
            min_pivot,
            exec,
            MemStack::new(&mut []),
        ))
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
    fn solve_pivoted_single_trans_unchecked(
        &self,
        slots: &[f64],
        rhs: &mut [f64],
        min_pivot: f64,
    ) -> bool {
        // 1. Forward solve `Uᵀ z = w` (`k = 0..n`, scatter-updating `c > k` via `back_ops`).
        for k in 0..self.n {
            let diag = slots[self.diag_slots[k] as usize];

            if !pivot_ok(diag, min_pivot) {
                return false;
            }

            let zk = rhs[k] / diag;

            if !zk.is_finite() {
                return false;
            }

            rhs[k] = zk;
            let step = self.n - 1 - k;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;

            for op in &self.back_ops[bs..be] {
                let c = op.src_row as usize;
                rhs[c] = (-slots[op.slot as usize]).mul_add(zk, rhs[c]);
            }
        }

        // 2. Unit upper-triangular backward solve `Lᵀ y = z` (`r = n - 1` down to `1`).
        for r in (1..self.n).rev() {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let yr = rhs[r];

            for op in &self.fwd_ops[fs..fe] {
                let c = op.src_row as usize;
                rhs[c] = (-slots[op.slot as usize]).mul_add(yr, rhs[c]);
            }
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
        self.factor_tile_masked::<TILE>(slots, stride, base, TILE, min_pivot)
    }

    #[inline]
    fn factor_tile_masked<const TILE: usize>(
        &self,
        slots: &mut [f64],
        stride: usize,
        base: usize,
        active_lanes: usize,
        min_pivot: f64,
    ) -> [bool; TILE] {
        let mut ok = [false; TILE];

        for slot in ok.iter_mut().take(active_lanes.min(TILE)) {
            *slot = true;
        }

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

    #[inline]
    fn solve_tile_trans<const TILE: usize>(
        &self,
        slots: &[f64],
        rhs: &mut [f64],
        stride: usize,
        base: usize,
        min_pivot: f64,
        ok: &mut [bool; TILE],
    ) {
        // 1. Forward solve `Uᵀ z = w` across `TILE` contiguous lanes.
        for k in 0..self.n {
            let k_off = k * stride + base;
            let d_off = self.diag_slots[k] as usize * stride + base;
            let diag: &[f64; TILE] = slots[d_off..d_off + TILE].try_into().expect("checked tile");
            let mut zk = [0.0_f64; TILE];

            {
                let dst: &mut [f64; TILE] = (&mut rhs[k_off..k_off + TILE])
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    if ok[j] {
                        let d = diag[j];
                        let val = dst[j] / d;

                        if pivot_ok(d, min_pivot) && val.is_finite() {
                            dst[j] = val;
                            zk[j] = val;
                        } else {
                            ok[j] = false;
                            dst[j] = 0.0;
                            zk[j] = 0.0;
                        }
                    } else {
                        dst[j] = 0.0;
                    }
                }
            }

            let step = self.n - 1 - k;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;

            for op in &self.back_ops[bs..be] {
                let s_off = op.slot as usize * stride + base;
                let c_off = op.src_row as usize * stride + base;
                let uv: &[f64; TILE] = slots[s_off..s_off + TILE].try_into().expect("checked tile");
                let dst: &mut [f64; TILE] = (&mut rhs[c_off..c_off + TILE])
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    dst[j] = (-uv[j]).mul_add(zk[j], dst[j]);
                }
            }
        }

        // 2. Backward solve `Lᵀ y = z` across `TILE` contiguous lanes.
        for r in (1..self.n).rev() {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_off = r * stride + base;
            let yr: [f64; TILE] = rhs[r_off..r_off + TILE].try_into().expect("checked tile");

            for op in &self.fwd_ops[fs..fe] {
                let s_off = op.slot as usize * stride + base;
                let c_off = op.src_row as usize * stride + base;
                let lv: &[f64; TILE] = slots[s_off..s_off + TILE].try_into().expect("checked tile");
                let dst: &mut [f64; TILE] = (&mut rhs[c_off..c_off + TILE])
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    dst[j] = (-lv[j]).mul_add(yr[j], dst[j]);
                }
            }
        }
    }

    #[inline]
    fn solve_lane_strided_trans(
        &self,
        slots: &[f64],
        rhs: &mut [f64],
        stride: usize,
        lane: usize,
        min_pivot: f64,
    ) -> bool {
        for k in 0..self.n {
            let diag = slots[self.diag_slots[k] as usize * stride + lane];

            if !pivot_ok(diag, min_pivot) {
                return false;
            }

            let k_idx = k * stride + lane;
            let zk = rhs[k_idx] / diag;

            if !zk.is_finite() {
                return false;
            }

            rhs[k_idx] = zk;
            let step = self.n - 1 - k;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;

            for op in &self.back_ops[bs..be] {
                let uv = slots[op.slot as usize * stride + lane];
                let dst = &mut rhs[op.src_row as usize * stride + lane];
                *dst = (-uv).mul_add(zk, *dst);
            }
        }

        for r in (1..self.n).rev() {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let yr = rhs[r * stride + lane];

            for op in &self.fwd_ops[fs..fe] {
                let lv = slots[op.slot as usize * stride + lane];
                let dst = &mut rhs[op.src_row as usize * stride + lane];
                *dst = (-lv).mul_add(yr, *dst);
            }
        }

        true
    }

    #[inline]
    fn factor_tile_complex<const TILE: usize>(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        stride: usize,
        base: usize,
        active_lanes: usize,
        min_pivot: f64,
    ) -> [bool; TILE] {
        let mut ok = [false; TILE];

        for slot in ok.iter_mut().take(active_lanes.min(TILE)) {
            *slot = true;
        }

        let mut u_cache_re = [[0.0_f64; TILE]; U_ROW_CACHE_CAP];
        let mut u_cache_im = [[0.0_f64; TILE]; U_ROW_CACHE_CAP];

        for k in 0..self.n {
            let piv_off = self.diag_slots[k] as usize * stride + base;
            let mut inv_re = [0.0_f64; TILE];
            let mut inv_im = [0.0_f64; TILE];
            let mut any_ok = false;
            let piv_re: &[f64; TILE] = slots_re[piv_off..piv_off + TILE]
                .try_into()
                .expect("checked tile");
            let piv_im: &[f64; TILE] = slots_im[piv_off..piv_off + TILE]
                .try_into()
                .expect("checked tile");

            for j in 0..TILE {
                if ok[j] {
                    if let Some((ir, ii)) = complex_pivot_inv(piv_re[j], piv_im[j], min_pivot) {
                        inv_re[j] = ir;
                        inv_im[j] = ii;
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
                    u_cache_re[t].copy_from_slice(&slots_re[u_off..u_off + TILE]);
                    u_cache_im[t].copy_from_slice(&slots_im[u_off..u_off + TILE]);
                }
            }

            let mut fma_pos = fs;

            for op in &self.div_ops[ds..de] {
                let l_off = op.dst_slot as usize * stride + base;
                let mut neg_l_re = [0.0_f64; TILE];
                let mut neg_l_im = [0.0_f64; TILE];

                {
                    let l_re: &mut [f64; TILE] = (&mut slots_re[l_off..l_off + TILE])
                        .try_into()
                        .expect("checked tile");
                    let l_im: &mut [f64; TILE] = (&mut slots_im[l_off..l_off + TILE])
                        .try_into()
                        .expect("checked tile");

                    for j in 0..TILE {
                        let vr = l_re[j];
                        let vi = l_im[j];
                        let qr = vr * inv_re[j] - vi * inv_im[j];
                        let qi = vr * inv_im[j] + vi * inv_re[j];
                        l_re[j] = qr;
                        l_im[j] = qi;
                        neg_l_re[j] = -qr;
                        neg_l_im[j] = -qi;
                    }
                }

                if use_u_cache {
                    for (t, fma) in self.fma_ops[fma_pos..fma_pos + u_len].iter().enumerate() {
                        let d_off = fma.dst_slot as usize * stride + base;
                        let ur = &u_cache_re[t];
                        let ui = &u_cache_im[t];
                        let dr: &mut [f64; TILE] = (&mut slots_re[d_off..d_off + TILE])
                            .try_into()
                            .expect("checked tile");
                        let di: &mut [f64; TILE] = (&mut slots_im[d_off..d_off + TILE])
                            .try_into()
                            .expect("checked tile");

                        for j in 0..TILE {
                            let tr = neg_l_re[j].mul_add(ur[j], dr[j]);
                            dr[j] = (-neg_l_im[j]).mul_add(ui[j], tr);
                            let ti = neg_l_re[j].mul_add(ui[j], di[j]);
                            di[j] = neg_l_im[j].mul_add(ur[j], ti);
                        }
                    }
                } else {
                    for fma in &self.fma_ops[fma_pos..fma_pos + u_len] {
                        let u_off = fma.u_slot as usize * stride + base;
                        let d_off = fma.dst_slot as usize * stride + base;
                        let ur: [f64; TILE] = slots_re[u_off..u_off + TILE]
                            .try_into()
                            .expect("checked tile");
                        let ui: [f64; TILE] = slots_im[u_off..u_off + TILE]
                            .try_into()
                            .expect("checked tile");
                        let dr: &mut [f64; TILE] = (&mut slots_re[d_off..d_off + TILE])
                            .try_into()
                            .expect("checked tile");
                        let di: &mut [f64; TILE] = (&mut slots_im[d_off..d_off + TILE])
                            .try_into()
                            .expect("checked tile");

                        for j in 0..TILE {
                            let tr = neg_l_re[j].mul_add(ur[j], dr[j]);
                            dr[j] = (-neg_l_im[j]).mul_add(ui[j], tr);
                            let ti = neg_l_re[j].mul_add(ui[j], di[j]);
                            di[j] = neg_l_im[j].mul_add(ur[j], ti);
                        }
                    }
                }

                fma_pos += u_len;
            }
        }

        ok
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn solve_tile_complex<const TILE: usize>(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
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
            let mut sum_re: [f64; TILE] = rhs_re[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");
            let mut sum_im: [f64; TILE] = rhs_im[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.fwd_ops[fs..fe] {
                let s_off = op.slot as usize * stride + base;
                let src_off = op.src_row as usize * stride + base;
                let lr: &[f64; TILE] = slots_re[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let li: &[f64; TILE] = slots_im[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let sr: &[f64; TILE] = rhs_re[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let si: &[f64; TILE] = rhs_im[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    let tr = (-lr[j]).mul_add(sr[j], sum_re[j]);
                    sum_re[j] = li[j].mul_add(si[j], tr);
                    let ti = (-lr[j]).mul_add(si[j], sum_im[j]);
                    sum_im[j] = (-li[j]).mul_add(sr[j], ti);
                }
            }

            rhs_re[r_off..r_off + TILE].copy_from_slice(&sum_re);
            rhs_im[r_off..r_off + TILE].copy_from_slice(&sum_im);
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let k_off = k * stride + base;
            let mut sum_re: [f64; TILE] = rhs_re[k_off..k_off + TILE]
                .try_into()
                .expect("checked tile");
            let mut sum_im: [f64; TILE] = rhs_im[k_off..k_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.back_ops[bs..be] {
                let s_off = op.slot as usize * stride + base;
                let src_off = op.src_row as usize * stride + base;
                let ur: &[f64; TILE] = slots_re[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let ui: &[f64; TILE] = slots_im[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let xr: &[f64; TILE] = rhs_re[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let xi: &[f64; TILE] = rhs_im[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    let tr = (-ur[j]).mul_add(xr[j], sum_re[j]);
                    sum_re[j] = ui[j].mul_add(xi[j], tr);
                    let ti = (-ur[j]).mul_add(xi[j], sum_im[j]);
                    sum_im[j] = (-ui[j]).mul_add(xr[j], ti);
                }
            }

            let d_off = self.diag_slots[k] as usize * stride + base;
            let diag_re: &[f64; TILE] = slots_re[d_off..d_off + TILE]
                .try_into()
                .expect("checked tile");
            let diag_im: &[f64; TILE] = slots_im[d_off..d_off + TILE]
                .try_into()
                .expect("checked tile");
            let dst_re: &mut [f64; TILE] = (&mut rhs_re[k_off..k_off + TILE])
                .try_into()
                .expect("checked tile");
            let dst_im: &mut [f64; TILE] = (&mut rhs_im[k_off..k_off + TILE])
                .try_into()
                .expect("checked tile");

            for j in 0..TILE {
                if ok[j] {
                    if let Some((xr, xi)) =
                        complex_div_checked(sum_re[j], sum_im[j], diag_re[j], diag_im[j], min_pivot)
                    {
                        dst_re[j] = xr;
                        dst_im[j] = xi;
                    } else {
                        ok[j] = false;
                        dst_re[j] = 0.0;
                        dst_im[j] = 0.0;
                    }
                }
            }
        }
    }

    #[inline]
    fn factor_lane_strided_complex(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        stride: usize,
        lane: usize,
        min_pivot: f64,
    ) -> bool {
        for k in 0..self.n {
            let piv_idx = self.diag_slots[k] as usize * stride + lane;
            let Some((ir, ii)) = complex_pivot_inv(slots_re[piv_idx], slots_im[piv_idx], min_pivot)
            else {
                return false;
            };

            let ds = self.div_ptr[k] as usize;
            let de = self.div_ptr[k + 1] as usize;
            let fs = self.fma_ptr[k] as usize;
            let u_start = self.diag_slots[k] as usize + 1;
            let u_end = self.slot_row_ptr[k + 1] as usize;
            let u_len = u_end - u_start;
            let mut fma_pos = fs;

            for op in &self.div_ops[ds..de] {
                let l_idx = op.dst_slot as usize * stride + lane;
                let vr = slots_re[l_idx];
                let vi = slots_im[l_idx];
                let qr = vr * ir - vi * ii;
                let qi = vr * ii + vi * ir;
                slots_re[l_idx] = qr;
                slots_im[l_idx] = qi;
                let nlr = -qr;
                let nli = -qi;

                for fma in &self.fma_ops[fma_pos..fma_pos + u_len] {
                    let u_idx = fma.u_slot as usize * stride + lane;
                    let d_idx = fma.dst_slot as usize * stride + lane;
                    let ur = slots_re[u_idx];
                    let ui = slots_im[u_idx];
                    let tr = nlr.mul_add(ur, slots_re[d_idx]);
                    slots_re[d_idx] = (-nli).mul_add(ui, tr);
                    let ti = nlr.mul_add(ui, slots_im[d_idx]);
                    slots_im[d_idx] = nli.mul_add(ur, ti);
                }

                fma_pos += u_len;
            }
        }

        true
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn solve_lane_strided_complex(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        stride: usize,
        lane: usize,
        min_pivot: f64,
    ) -> bool {
        for r in 1..self.n {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_idx = r * stride + lane;
            let mut sum_re = rhs_re[r_idx];
            let mut sum_im = rhs_im[r_idx];

            for op in &self.fwd_ops[fs..fe] {
                let s_idx = op.slot as usize * stride + lane;
                let src_idx = op.src_row as usize * stride + lane;
                let lr = slots_re[s_idx];
                let li = slots_im[s_idx];
                let sr = rhs_re[src_idx];
                let si = rhs_im[src_idx];
                let tr = (-lr).mul_add(sr, sum_re);
                sum_re = li.mul_add(si, tr);
                let ti = (-lr).mul_add(si, sum_im);
                sum_im = (-li).mul_add(sr, ti);
            }

            rhs_re[r_idx] = sum_re;
            rhs_im[r_idx] = sum_im;
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let k_idx = k * stride + lane;
            let mut sum_re = rhs_re[k_idx];
            let mut sum_im = rhs_im[k_idx];

            for op in &self.back_ops[bs..be] {
                let s_idx = op.slot as usize * stride + lane;
                let src_idx = op.src_row as usize * stride + lane;
                let ur = slots_re[s_idx];
                let ui = slots_im[s_idx];
                let xr = rhs_re[src_idx];
                let xi = rhs_im[src_idx];
                let tr = (-ur).mul_add(xr, sum_re);
                sum_re = ui.mul_add(xi, tr);
                let ti = (-ur).mul_add(xi, sum_im);
                sum_im = (-ui).mul_add(xr, ti);
            }

            let d_idx = self.diag_slots[k] as usize * stride + lane;
            let Some((xr, xi)) =
                complex_div_checked(sum_re, sum_im, slots_re[d_idx], slots_im[d_idx], min_pivot)
            else {
                return false;
            };

            rhs_re[k_idx] = xr;
            rhs_im[k_idx] = xi;
        }

        true
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn solve_tile_complex_trans<const TILE: usize, const CONJ: bool>(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        stride: usize,
        base: usize,
        min_pivot: f64,
        ok: &mut [bool; TILE],
    ) {
        // 1. Forward solve `op(U) z = w` (`op = Trans` or `ConjTrans`).
        for k in 0..self.n {
            let k_off = k * stride + base;
            let d_off = self.diag_slots[k] as usize * stride + base;
            let diag_re: &[f64; TILE] = slots_re[d_off..d_off + TILE]
                .try_into()
                .expect("checked tile");
            let diag_im: &[f64; TILE] = slots_im[d_off..d_off + TILE]
                .try_into()
                .expect("checked tile");
            let mut z_re = [0.0_f64; TILE];
            let mut z_im = [0.0_f64; TILE];

            {
                let dst_re: &mut [f64; TILE] = (&mut rhs_re[k_off..k_off + TILE])
                    .try_into()
                    .expect("checked tile");
                let dst_im: &mut [f64; TILE] = (&mut rhs_im[k_off..k_off + TILE])
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    if ok[j] {
                        let di = if CONJ { -diag_im[j] } else { diag_im[j] };

                        if let Some((xr, xi)) =
                            complex_div_checked(dst_re[j], dst_im[j], diag_re[j], di, min_pivot)
                        {
                            dst_re[j] = xr;
                            dst_im[j] = xi;
                            z_re[j] = xr;
                            z_im[j] = xi;
                        } else {
                            ok[j] = false;
                            dst_re[j] = 0.0;
                            dst_im[j] = 0.0;
                        }
                    } else {
                        dst_re[j] = 0.0;
                        dst_im[j] = 0.0;
                    }
                }
            }

            let step = self.n - 1 - k;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;

            for op in &self.back_ops[bs..be] {
                let s_off = op.slot as usize * stride + base;
                let c_off = op.src_row as usize * stride + base;
                let ur: &[f64; TILE] = slots_re[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let ui: &[f64; TILE] = slots_im[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let dst_re: &mut [f64; TILE] = (&mut rhs_re[c_off..c_off + TILE])
                    .try_into()
                    .expect("checked tile");
                let dst_im: &mut [f64; TILE] = (&mut rhs_im[c_off..c_off + TILE])
                    .try_into()
                    .expect("checked tile");

                if CONJ {
                    for j in 0..TILE {
                        let tr = (-ur[j]).mul_add(z_re[j], dst_re[j]);
                        dst_re[j] = (-ui[j]).mul_add(z_im[j], tr);
                        let ti = (-ur[j]).mul_add(z_im[j], dst_im[j]);
                        dst_im[j] = ui[j].mul_add(z_re[j], ti);
                    }
                } else {
                    for j in 0..TILE {
                        let tr = (-ur[j]).mul_add(z_re[j], dst_re[j]);
                        dst_re[j] = ui[j].mul_add(z_im[j], tr);
                        let ti = (-ur[j]).mul_add(z_im[j], dst_im[j]);
                        dst_im[j] = (-ui[j]).mul_add(z_re[j], ti);
                    }
                }
            }
        }

        // 2. Unit upper-triangular backward solve `op(L) y = z`.
        for r in (1..self.n).rev() {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_off = r * stride + base;
            let y_re: [f64; TILE] = rhs_re[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");
            let y_im: [f64; TILE] = rhs_im[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.fwd_ops[fs..fe] {
                let s_off = op.slot as usize * stride + base;
                let c_off = op.src_row as usize * stride + base;
                let lr: &[f64; TILE] = slots_re[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let li: &[f64; TILE] = slots_im[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let dst_re: &mut [f64; TILE] = (&mut rhs_re[c_off..c_off + TILE])
                    .try_into()
                    .expect("checked tile");
                let dst_im: &mut [f64; TILE] = (&mut rhs_im[c_off..c_off + TILE])
                    .try_into()
                    .expect("checked tile");

                if CONJ {
                    for j in 0..TILE {
                        let tr = (-lr[j]).mul_add(y_re[j], dst_re[j]);
                        dst_re[j] = (-li[j]).mul_add(y_im[j], tr);
                        let ti = (-lr[j]).mul_add(y_im[j], dst_im[j]);
                        dst_im[j] = li[j].mul_add(y_re[j], ti);
                    }
                } else {
                    for j in 0..TILE {
                        let tr = (-lr[j]).mul_add(y_re[j], dst_re[j]);
                        dst_re[j] = li[j].mul_add(y_im[j], tr);
                        let ti = (-lr[j]).mul_add(y_im[j], dst_im[j]);
                        dst_im[j] = (-li[j]).mul_add(y_re[j], ti);
                    }
                }
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn solve_lane_strided_complex_trans<const CONJ: bool>(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        stride: usize,
        lane: usize,
        min_pivot: f64,
    ) -> bool {
        for k in 0..self.n {
            let k_idx = k * stride + lane;
            let d_idx = self.diag_slots[k] as usize * stride + lane;
            let di = if CONJ {
                -slots_im[d_idx]
            } else {
                slots_im[d_idx]
            };

            let Some((zr, zi)) =
                complex_div_checked(rhs_re[k_idx], rhs_im[k_idx], slots_re[d_idx], di, min_pivot)
            else {
                return false;
            };

            rhs_re[k_idx] = zr;
            rhs_im[k_idx] = zi;
            let step = self.n - 1 - k;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;

            for op in &self.back_ops[bs..be] {
                let s_idx = op.slot as usize * stride + lane;
                let c_idx = op.src_row as usize * stride + lane;
                let ur = slots_re[s_idx];
                let ui = slots_im[s_idx];

                if CONJ {
                    let tr = (-ur).mul_add(zr, rhs_re[c_idx]);
                    rhs_re[c_idx] = (-ui).mul_add(zi, tr);
                    let ti = (-ur).mul_add(zi, rhs_im[c_idx]);
                    rhs_im[c_idx] = ui.mul_add(zr, ti);
                } else {
                    let tr = (-ur).mul_add(zr, rhs_re[c_idx]);
                    rhs_re[c_idx] = ui.mul_add(zi, tr);
                    let ti = (-ur).mul_add(zi, rhs_im[c_idx]);
                    rhs_im[c_idx] = (-ui).mul_add(zr, ti);
                }
            }
        }

        for r in (1..self.n).rev() {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_idx = r * stride + lane;
            let yr = rhs_re[r_idx];
            let yi = rhs_im[r_idx];

            for op in &self.fwd_ops[fs..fe] {
                let s_idx = op.slot as usize * stride + lane;
                let c_idx = op.src_row as usize * stride + lane;
                let lr = slots_re[s_idx];
                let li = slots_im[s_idx];

                if CONJ {
                    let tr = (-lr).mul_add(yr, rhs_re[c_idx]);
                    rhs_re[c_idx] = (-li).mul_add(yi, tr);
                    let ti = (-lr).mul_add(yi, rhs_im[c_idx]);
                    rhs_im[c_idx] = li.mul_add(yr, ti);
                } else {
                    let tr = (-lr).mul_add(yr, rhs_re[c_idx]);
                    rhs_re[c_idx] = li.mul_add(yi, tr);
                    let ti = (-lr).mul_add(yi, rhs_im[c_idx]);
                    rhs_im[c_idx] = (-li).mul_add(yr, ti);
                }
            }
        }

        true
    }

    #[allow(clippy::too_many_arguments)]
    fn par_gather_and_factor_real(
        &self,
        slots_src: &[f64],
        stride: usize,
        batch_size: usize,
        min_pivot: f64,
        slab_start: usize,
        slab_count: usize,
        slabs_out: &mut [f64],
        ok_out: &mut [bool],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let slab_elems = self.num_slots * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || slab_count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..slab_count {
                let s = slab_start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let slab = &mut slabs_out[local_s * slab_elems..(local_s + 1) * slab_elems];

                gather_soa_to_slab(slots_src, slab, self.num_slots, stride, base, active);

                let chunk_ok = self.factor_tile_masked::<SOA_SLAB_WIDTH>(
                    slab,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    min_pivot,
                );
                let ok_off = local_s * SOA_SLAB_WIDTH;

                for j in 0..active {
                    ok_out[ok_off + j] = chunk_ok[j];
                    ok_count += usize::from(chunk_ok[j]);
                }
            }

            return ok_count;
        }

        let left_slabs = slab_count / 2;
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (slabs_l, slabs_r) = slabs_out.split_at_mut(left_slabs * slab_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| {
                self.par_gather_and_factor_real(
                    slots_src, stride, batch_size, min_pivot, slab_start, left_slabs, slabs_l,
                    ok_l, le, ls,
                )
            },
            |re, rs| {
                self.par_gather_and_factor_real(
                    slots_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start + left_slabs,
                    slab_count - left_slabs,
                    slabs_r,
                    ok_r,
                    re,
                    rs,
                )
            },
        );
        c_l + c_r
    }

    #[allow(clippy::too_many_arguments)]
    fn par_gather_and_solve_real(
        &self,
        slots_src: &[f64],
        rhs_src: &[f64],
        stride: usize,
        batch_size: usize,
        min_pivot: f64,
        slab_start: usize,
        slab_count: usize,
        rhs_slabs_out: &mut [f64],
        ok_out: &mut [bool],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let rhs_elems = self.n * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || slab_count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..slab_count {
                let s = slab_start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let rhs_slab = &mut rhs_slabs_out[local_s * rhs_elems..(local_s + 1) * rhs_elems];

                gather_soa_to_slab(rhs_src, rhs_slab, self.n, stride, base, active);

                let ok_off = local_s * SOA_SLAB_WIDTH;

                if active == SOA_SLAB_WIDTH {
                    let mut chunk_ok = [true; SOA_SLAB_WIDTH];
                    self.solve_tile_from_soa::<SOA_SLAB_WIDTH>(
                        slots_src,
                        rhs_slab,
                        stride,
                        base,
                        min_pivot,
                        &mut chunk_ok,
                    );

                    for j in 0..SOA_SLAB_WIDTH {
                        ok_out[ok_off + j] = chunk_ok[j];
                        ok_count += usize::from(chunk_ok[j]);
                    }
                } else {
                    for j in 0..active {
                        let ok = self.solve_lane_from_soa_into_slab(
                            slots_src,
                            rhs_slab,
                            stride,
                            base + j,
                            j,
                            min_pivot,
                        );
                        ok_out[ok_off + j] = ok;
                        ok_count += usize::from(ok);
                    }
                }
            }

            return ok_count;
        }

        let left_slabs = slab_count / 2;
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (rhs_l, rhs_r) = rhs_slabs_out.split_at_mut(left_slabs * rhs_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| {
                self.par_gather_and_solve_real(
                    slots_src, rhs_src, stride, batch_size, min_pivot, slab_start, left_slabs,
                    rhs_l, ok_l, le, ls,
                )
            },
            |re, rs| {
                self.par_gather_and_solve_real(
                    slots_src,
                    rhs_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start + left_slabs,
                    slab_count - left_slabs,
                    rhs_r,
                    ok_r,
                    re,
                    rs,
                )
            },
        );
        c_l + c_r
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_tile_from_soa<const TILE: usize>(
        &self,
        slots: &[f64],
        rhs_slab: &mut [f64],
        slots_stride: usize,
        slots_base: usize,
        min_pivot: f64,
        ok: &mut [bool; TILE],
    ) {
        for r in 1..self.n {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_off = r * TILE;
            let mut sum: [f64; TILE] = rhs_slab[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.fwd_ops[fs..fe] {
                let s_off = op.slot as usize * slots_stride + slots_base;
                let src_off = op.src_row as usize * TILE;
                let lv: &[f64; TILE] = slots[s_off..s_off + TILE].try_into().expect("checked tile");
                let sv: &[f64; TILE] = rhs_slab[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    sum[j] = (-lv[j]).mul_add(sv[j], sum[j]);
                }
            }

            rhs_slab[r_off..r_off + TILE].copy_from_slice(&sum);
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let k_off = k * TILE;
            let mut sum: [f64; TILE] = rhs_slab[k_off..k_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.back_ops[bs..be] {
                let s_off = op.slot as usize * slots_stride + slots_base;
                let src_off = op.src_row as usize * TILE;
                let uv: &[f64; TILE] = slots[s_off..s_off + TILE].try_into().expect("checked tile");
                let xv: &[f64; TILE] = rhs_slab[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    sum[j] = (-uv[j]).mul_add(xv[j], sum[j]);
                }
            }

            let d_off = self.diag_slots[k] as usize * slots_stride + slots_base;
            let diag: &[f64; TILE] = slots[d_off..d_off + TILE].try_into().expect("checked tile");
            let dst: &mut [f64; TILE] = (&mut rhs_slab[k_off..k_off + TILE])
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
    fn solve_lane_from_soa_into_slab(
        &self,
        slots: &[f64],
        rhs_slab: &mut [f64],
        slots_stride: usize,
        slot_lane: usize,
        local_lane: usize,
        min_pivot: f64,
    ) -> bool {
        for op in &self.fwd_ops {
            let lv = slots[op.slot as usize * slots_stride + slot_lane];
            let src = rhs_slab[op.src_row as usize * SOA_SLAB_WIDTH + local_lane];
            let dst = &mut rhs_slab[op.dst_row as usize * SOA_SLAB_WIDTH + local_lane];
            *dst = (-lv).mul_add(src, *dst);
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let mut sum = rhs_slab[k * SOA_SLAB_WIDTH + local_lane];

            for op in &self.back_ops[bs..be] {
                let uv = slots[op.slot as usize * slots_stride + slot_lane];
                let xv = rhs_slab[op.src_row as usize * SOA_SLAB_WIDTH + local_lane];
                sum = (-uv).mul_add(xv, sum);
            }

            let diag = slots[self.diag_slots[k] as usize * slots_stride + slot_lane];

            if !pivot_ok(diag, min_pivot) {
                return false;
            }

            let xk = sum / diag;

            if !xk.is_finite() {
                return false;
            }

            rhs_slab[k * SOA_SLAB_WIDTH + local_lane] = xk;
        }

        true
    }

    #[allow(clippy::too_many_arguments)]
    fn par_gather_factor_and_solve_real(
        &self,
        slots_src: &[f64],
        rhs_src: &[f64],
        stride: usize,
        batch_size: usize,
        min_pivot: f64,
        slab_start: usize,
        slab_count: usize,
        slabs_out: &mut [f64],
        rhs_slabs_out: &mut [f64],
        ok_out: &mut [bool],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let slab_elems = self.num_slots * SOA_SLAB_WIDTH;
        let rhs_elems = self.n * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || slab_count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..slab_count {
                let s = slab_start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let slab = &mut slabs_out[local_s * slab_elems..(local_s + 1) * slab_elems];
                let rhs_slab = &mut rhs_slabs_out[local_s * rhs_elems..(local_s + 1) * rhs_elems];

                gather_soa_to_slab(slots_src, slab, self.num_slots, stride, base, active);
                gather_soa_to_slab(rhs_src, rhs_slab, self.n, stride, base, active);

                let mut chunk_ok = self.factor_tile_masked::<SOA_SLAB_WIDTH>(
                    slab,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    min_pivot,
                );

                if chunk_ok.iter().any(|&v| v) {
                    self.solve_tile::<SOA_SLAB_WIDTH>(
                        slab,
                        rhs_slab,
                        SOA_SLAB_WIDTH,
                        0,
                        min_pivot,
                        &mut chunk_ok,
                    );
                }

                let ok_off = local_s * SOA_SLAB_WIDTH;

                for j in 0..active {
                    ok_out[ok_off + j] = chunk_ok[j];
                    ok_count += usize::from(chunk_ok[j]);
                }
            }

            return ok_count;
        }

        let left_slabs = slab_count / 2;
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (slabs_l, slabs_r) = slabs_out.split_at_mut(left_slabs * slab_elems);
        let (rhs_l, rhs_r) = rhs_slabs_out.split_at_mut(left_slabs * rhs_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| {
                self.par_gather_factor_and_solve_real(
                    slots_src, rhs_src, stride, batch_size, min_pivot, slab_start, left_slabs,
                    slabs_l, rhs_l, ok_l, le, ls,
                )
            },
            |re, rs| {
                self.par_gather_factor_and_solve_real(
                    slots_src,
                    rhs_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start + left_slabs,
                    slab_count - left_slabs,
                    slabs_r,
                    rhs_r,
                    ok_r,
                    re,
                    rs,
                )
            },
        );
        c_l + c_r
    }

    #[allow(clippy::too_many_arguments)]
    fn par_factor_slabs_in_place_real(
        &self,
        slabs: &mut [f64],
        ok_out: &mut [bool],
        slab_start: usize,
        slab_count: usize,
        batch_size: usize,
        min_pivot: f64,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let slab_elems = self.num_slots * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || slab_count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..slab_count {
                let s = slab_start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let slab = &mut slabs[local_s * slab_elems..(local_s + 1) * slab_elems];
                let chunk_ok = self.factor_tile_masked::<SOA_SLAB_WIDTH>(
                    slab,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    min_pivot,
                );
                let ok_off = local_s * SOA_SLAB_WIDTH;

                for j in 0..active {
                    ok_out[ok_off + j] = chunk_ok[j];
                    ok_count += usize::from(chunk_ok[j]);
                }
            }

            return ok_count;
        }

        let left_slabs = slab_count / 2;
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (slabs_l, slabs_r) = slabs.split_at_mut(left_slabs * slab_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| {
                self.par_factor_slabs_in_place_real(
                    slabs_l, ok_l, slab_start, left_slabs, batch_size, min_pivot, le, ls,
                )
            },
            |re, rs| {
                self.par_factor_slabs_in_place_real(
                    slabs_r,
                    ok_r,
                    slab_start + left_slabs,
                    slab_count - left_slabs,
                    batch_size,
                    min_pivot,
                    re,
                    rs,
                )
            },
        );
        c_l + c_r
    }

    #[allow(clippy::too_many_arguments)]
    fn par_factor_and_solve_slabs_in_place_real(
        &self,
        slabs: &mut [f64],
        rhs_slabs: &mut [f64],
        ok_out: &mut [bool],
        slab_start: usize,
        slab_count: usize,
        batch_size: usize,
        min_pivot: f64,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let slab_elems = self.num_slots * SOA_SLAB_WIDTH;
        let rhs_elems = self.n * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || slab_count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..slab_count {
                let s = slab_start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let slab = &mut slabs[local_s * slab_elems..(local_s + 1) * slab_elems];
                let rhs_slab = &mut rhs_slabs[local_s * rhs_elems..(local_s + 1) * rhs_elems];
                let mut chunk_ok = self.factor_tile_masked::<SOA_SLAB_WIDTH>(
                    slab,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    min_pivot,
                );

                if chunk_ok.iter().any(|&v| v) {
                    self.solve_tile::<SOA_SLAB_WIDTH>(
                        slab,
                        rhs_slab,
                        SOA_SLAB_WIDTH,
                        0,
                        min_pivot,
                        &mut chunk_ok,
                    );
                }

                let ok_off = local_s * SOA_SLAB_WIDTH;

                for j in 0..active {
                    ok_out[ok_off + j] = chunk_ok[j];
                    ok_count += usize::from(chunk_ok[j]);
                }
            }

            return ok_count;
        }

        let left_slabs = slab_count / 2;
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (slabs_l, slabs_r) = slabs.split_at_mut(left_slabs * slab_elems);
        let (rhs_l, rhs_r) = rhs_slabs.split_at_mut(left_slabs * rhs_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| {
                self.par_factor_and_solve_slabs_in_place_real(
                    slabs_l, rhs_l, ok_l, slab_start, left_slabs, batch_size, min_pivot, le, ls,
                )
            },
            |re, rs| {
                self.par_factor_and_solve_slabs_in_place_real(
                    slabs_r,
                    rhs_r,
                    ok_r,
                    slab_start + left_slabs,
                    slab_count - left_slabs,
                    batch_size,
                    min_pivot,
                    re,
                    rs,
                )
            },
        );
        c_l + c_r
    }

    #[allow(clippy::too_many_arguments)]
    fn par_gather_and_factor_complex(
        &self,
        slots_re_src: &[f64],
        slots_im_src: &[f64],
        stride: usize,
        batch_size: usize,
        min_pivot: f64,
        slab_start: usize,
        slab_count: usize,
        slabs_re_out: &mut [f64],
        slabs_im_out: &mut [f64],
        ok_out: &mut [bool],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let slab_elems = self.num_slots * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || slab_count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..slab_count {
                let s = slab_start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let s_re = &mut slabs_re_out[local_s * slab_elems..(local_s + 1) * slab_elems];
                let s_im = &mut slabs_im_out[local_s * slab_elems..(local_s + 1) * slab_elems];

                gather_soa_to_slab(slots_re_src, s_re, self.num_slots, stride, base, active);
                gather_soa_to_slab(slots_im_src, s_im, self.num_slots, stride, base, active);

                let chunk_ok = self.factor_tile_complex::<SOA_SLAB_WIDTH>(
                    s_re,
                    s_im,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    min_pivot,
                );
                let ok_off = local_s * SOA_SLAB_WIDTH;

                for j in 0..active {
                    ok_out[ok_off + j] = chunk_ok[j];
                    ok_count += usize::from(chunk_ok[j]);
                }
            }

            return ok_count;
        }

        let left_slabs = slab_count / 2;
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (re_l, re_r) = slabs_re_out.split_at_mut(left_slabs * slab_elems);
        let (im_l, im_r) = slabs_im_out.split_at_mut(left_slabs * slab_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| {
                self.par_gather_and_factor_complex(
                    slots_re_src,
                    slots_im_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start,
                    left_slabs,
                    re_l,
                    im_l,
                    ok_l,
                    le,
                    ls,
                )
            },
            |re, rs| {
                self.par_gather_and_factor_complex(
                    slots_re_src,
                    slots_im_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start + left_slabs,
                    slab_count - left_slabs,
                    re_r,
                    im_r,
                    ok_r,
                    re,
                    rs,
                )
            },
        );
        c_l + c_r
    }

    #[allow(clippy::too_many_arguments)]
    fn par_gather_and_solve_complex(
        &self,
        slots_re_src: &[f64],
        slots_im_src: &[f64],
        rhs_re_src: &[f64],
        rhs_im_src: &[f64],
        stride: usize,
        batch_size: usize,
        min_pivot: f64,
        slab_start: usize,
        slab_count: usize,
        rhs_slabs_re: &mut [f64],
        rhs_slabs_im: &mut [f64],
        ok_out: &mut [bool],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let rhs_elems = self.n * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || slab_count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..slab_count {
                let s = slab_start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let r_re = &mut rhs_slabs_re[local_s * rhs_elems..(local_s + 1) * rhs_elems];
                let r_im = &mut rhs_slabs_im[local_s * rhs_elems..(local_s + 1) * rhs_elems];

                gather_soa_to_slab(rhs_re_src, r_re, self.n, stride, base, active);
                gather_soa_to_slab(rhs_im_src, r_im, self.n, stride, base, active);

                let ok_off = local_s * SOA_SLAB_WIDTH;

                if active == SOA_SLAB_WIDTH {
                    let mut chunk_ok = [true; SOA_SLAB_WIDTH];
                    self.solve_tile_complex_from_soa::<SOA_SLAB_WIDTH>(
                        slots_re_src,
                        slots_im_src,
                        r_re,
                        r_im,
                        stride,
                        base,
                        min_pivot,
                        &mut chunk_ok,
                    );

                    for j in 0..SOA_SLAB_WIDTH {
                        ok_out[ok_off + j] = chunk_ok[j];
                        ok_count += usize::from(chunk_ok[j]);
                    }
                } else {
                    for j in 0..active {
                        let ok = self.solve_lane_complex_from_soa_into_slab(
                            slots_re_src,
                            slots_im_src,
                            r_re,
                            r_im,
                            stride,
                            base + j,
                            j,
                            min_pivot,
                        );
                        ok_out[ok_off + j] = ok;
                        ok_count += usize::from(ok);
                    }
                }
            }

            return ok_count;
        }

        let left_slabs = slab_count / 2;
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (re_l, re_r) = rhs_slabs_re.split_at_mut(left_slabs * rhs_elems);
        let (im_l, im_r) = rhs_slabs_im.split_at_mut(left_slabs * rhs_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| {
                self.par_gather_and_solve_complex(
                    slots_re_src,
                    slots_im_src,
                    rhs_re_src,
                    rhs_im_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start,
                    left_slabs,
                    re_l,
                    im_l,
                    ok_l,
                    le,
                    ls,
                )
            },
            |re, rs| {
                self.par_gather_and_solve_complex(
                    slots_re_src,
                    slots_im_src,
                    rhs_re_src,
                    rhs_im_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start + left_slabs,
                    slab_count - left_slabs,
                    re_r,
                    im_r,
                    ok_r,
                    re,
                    rs,
                )
            },
        );
        c_l + c_r
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_tile_complex_from_soa<const TILE: usize>(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        slots_stride: usize,
        slots_base: usize,
        min_pivot: f64,
        ok: &mut [bool; TILE],
    ) {
        for r in 1..self.n {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_off = r * TILE;
            let mut sum_re: [f64; TILE] = rhs_re[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");
            let mut sum_im: [f64; TILE] = rhs_im[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.fwd_ops[fs..fe] {
                let s_off = op.slot as usize * slots_stride + slots_base;
                let src_off = op.src_row as usize * TILE;
                let lr: &[f64; TILE] = slots_re[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let li: &[f64; TILE] = slots_im[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let sr: &[f64; TILE] = rhs_re[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let si: &[f64; TILE] = rhs_im[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    let tr = (-lr[j]).mul_add(sr[j], sum_re[j]);
                    sum_re[j] = li[j].mul_add(si[j], tr);
                    let ti = (-lr[j]).mul_add(si[j], sum_im[j]);
                    sum_im[j] = (-li[j]).mul_add(sr[j], ti);
                }
            }

            rhs_re[r_off..r_off + TILE].copy_from_slice(&sum_re);
            rhs_im[r_off..r_off + TILE].copy_from_slice(&sum_im);
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let k_off = k * TILE;
            let mut sum_re: [f64; TILE] = rhs_re[k_off..k_off + TILE]
                .try_into()
                .expect("checked tile");
            let mut sum_im: [f64; TILE] = rhs_im[k_off..k_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.back_ops[bs..be] {
                let s_off = op.slot as usize * slots_stride + slots_base;
                let src_off = op.src_row as usize * TILE;
                let ur: &[f64; TILE] = slots_re[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let ui: &[f64; TILE] = slots_im[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let xr: &[f64; TILE] = rhs_re[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let xi: &[f64; TILE] = rhs_im[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    let tr = (-ur[j]).mul_add(xr[j], sum_re[j]);
                    sum_re[j] = ui[j].mul_add(xi[j], tr);
                    let ti = (-ur[j]).mul_add(xi[j], sum_im[j]);
                    sum_im[j] = (-ui[j]).mul_add(xr[j], ti);
                }
            }

            let d_off = self.diag_slots[k] as usize * slots_stride + slots_base;
            let diag_re: &[f64; TILE] = slots_re[d_off..d_off + TILE]
                .try_into()
                .expect("checked tile");
            let diag_im: &[f64; TILE] = slots_im[d_off..d_off + TILE]
                .try_into()
                .expect("checked tile");
            let dst_re: &mut [f64; TILE] = (&mut rhs_re[k_off..k_off + TILE])
                .try_into()
                .expect("checked tile");
            let dst_im: &mut [f64; TILE] = (&mut rhs_im[k_off..k_off + TILE])
                .try_into()
                .expect("checked tile");

            for j in 0..TILE {
                if ok[j] {
                    if let Some((xr, xi)) =
                        complex_div_checked(sum_re[j], sum_im[j], diag_re[j], diag_im[j], min_pivot)
                    {
                        dst_re[j] = xr;
                        dst_im[j] = xi;
                    } else {
                        ok[j] = false;
                        dst_re[j] = 0.0;
                        dst_im[j] = 0.0;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_lane_complex_from_soa_into_slab(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        slots_stride: usize,
        slot_lane: usize,
        local_lane: usize,
        min_pivot: f64,
    ) -> bool {
        for r in 1..self.n {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_idx = r * SOA_SLAB_WIDTH + local_lane;
            let mut sum_re = rhs_re[r_idx];
            let mut sum_im = rhs_im[r_idx];

            for op in &self.fwd_ops[fs..fe] {
                let s_idx = op.slot as usize * slots_stride + slot_lane;
                let src_idx = op.src_row as usize * SOA_SLAB_WIDTH + local_lane;
                let lr = slots_re[s_idx];
                let li = slots_im[s_idx];
                let sr = rhs_re[src_idx];
                let si = rhs_im[src_idx];
                let tr = (-lr).mul_add(sr, sum_re);
                sum_re = li.mul_add(si, tr);
                let ti = (-lr).mul_add(si, sum_im);
                sum_im = (-li).mul_add(sr, ti);
            }

            rhs_re[r_idx] = sum_re;
            rhs_im[r_idx] = sum_im;
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let k_idx = k * SOA_SLAB_WIDTH + local_lane;
            let mut sum_re = rhs_re[k_idx];
            let mut sum_im = rhs_im[k_idx];

            for op in &self.back_ops[bs..be] {
                let s_idx = op.slot as usize * slots_stride + slot_lane;
                let src_idx = op.src_row as usize * SOA_SLAB_WIDTH + local_lane;
                let ur = slots_re[s_idx];
                let ui = slots_im[s_idx];
                let xr = rhs_re[src_idx];
                let xi = rhs_im[src_idx];
                let tr = (-ur).mul_add(xr, sum_re);
                sum_re = ui.mul_add(xi, tr);
                let ti = (-ur).mul_add(xi, sum_im);
                sum_im = (-ui).mul_add(xr, ti);
            }

            let d_idx = self.diag_slots[k] as usize * slots_stride + slot_lane;
            let Some((xr, xi)) =
                complex_div_checked(sum_re, sum_im, slots_re[d_idx], slots_im[d_idx], min_pivot)
            else {
                return false;
            };

            rhs_re[k_idx] = xr;
            rhs_im[k_idx] = xi;
        }

        true
    }

    #[allow(clippy::too_many_arguments)]
    fn par_gather_factor_and_solve_complex(
        &self,
        slots_re_src: &[f64],
        slots_im_src: &[f64],
        rhs_re_src: &[f64],
        rhs_im_src: &[f64],
        stride: usize,
        batch_size: usize,
        min_pivot: f64,
        slab_start: usize,
        slab_count: usize,
        slabs_re_out: &mut [f64],
        slabs_im_out: &mut [f64],
        rhs_slabs_re_out: &mut [f64],
        rhs_slabs_im_out: &mut [f64],
        ok_out: &mut [bool],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let slab_elems = self.num_slots * SOA_SLAB_WIDTH;
        let rhs_elems = self.n * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || slab_count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..slab_count {
                let s = slab_start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let s_re = &mut slabs_re_out[local_s * slab_elems..(local_s + 1) * slab_elems];
                let s_im = &mut slabs_im_out[local_s * slab_elems..(local_s + 1) * slab_elems];
                let r_re = &mut rhs_slabs_re_out[local_s * rhs_elems..(local_s + 1) * rhs_elems];
                let r_im = &mut rhs_slabs_im_out[local_s * rhs_elems..(local_s + 1) * rhs_elems];

                gather_soa_to_slab(slots_re_src, s_re, self.num_slots, stride, base, active);
                gather_soa_to_slab(slots_im_src, s_im, self.num_slots, stride, base, active);
                gather_soa_to_slab(rhs_re_src, r_re, self.n, stride, base, active);
                gather_soa_to_slab(rhs_im_src, r_im, self.n, stride, base, active);

                let mut chunk_ok = self.factor_tile_complex::<SOA_SLAB_WIDTH>(
                    s_re,
                    s_im,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    min_pivot,
                );

                if chunk_ok.iter().any(|&v| v) {
                    self.solve_tile_complex::<SOA_SLAB_WIDTH>(
                        s_re,
                        s_im,
                        r_re,
                        r_im,
                        SOA_SLAB_WIDTH,
                        0,
                        min_pivot,
                        &mut chunk_ok,
                    );
                }

                let ok_off = local_s * SOA_SLAB_WIDTH;

                for j in 0..active {
                    ok_out[ok_off + j] = chunk_ok[j];
                    ok_count += usize::from(chunk_ok[j]);
                }
            }

            return ok_count;
        }

        let left_slabs = slab_count / 2;
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (sre_l, sre_r) = slabs_re_out.split_at_mut(left_slabs * slab_elems);
        let (sim_l, sim_r) = slabs_im_out.split_at_mut(left_slabs * slab_elems);
        let (rre_l, rre_r) = rhs_slabs_re_out.split_at_mut(left_slabs * rhs_elems);
        let (rim_l, rim_r) = rhs_slabs_im_out.split_at_mut(left_slabs * rhs_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| {
                self.par_gather_factor_and_solve_complex(
                    slots_re_src,
                    slots_im_src,
                    rhs_re_src,
                    rhs_im_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start,
                    left_slabs,
                    sre_l,
                    sim_l,
                    rre_l,
                    rim_l,
                    ok_l,
                    le,
                    ls,
                )
            },
            |re, rs| {
                self.par_gather_factor_and_solve_complex(
                    slots_re_src,
                    slots_im_src,
                    rhs_re_src,
                    rhs_im_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start + left_slabs,
                    slab_count - left_slabs,
                    sre_r,
                    sim_r,
                    rre_r,
                    rim_r,
                    ok_r,
                    re,
                    rs,
                )
            },
        );
        c_l + c_r
    }

    #[allow(clippy::too_many_arguments)]
    fn par_factor_and_solve_slabs_in_place_complex(
        &self,
        slabs_re: &mut [f64],
        slabs_im: &mut [f64],
        rhs_slabs_re: &mut [f64],
        rhs_slabs_im: &mut [f64],
        ok_out: &mut [bool],
        slab_start: usize,
        slab_count: usize,
        batch_size: usize,
        min_pivot: f64,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let slab_elems = self.num_slots * SOA_SLAB_WIDTH;
        let rhs_elems = self.n * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || slab_count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..slab_count {
                let s = slab_start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let s_re = &mut slabs_re[local_s * slab_elems..(local_s + 1) * slab_elems];
                let s_im = &mut slabs_im[local_s * slab_elems..(local_s + 1) * slab_elems];
                let r_re = &mut rhs_slabs_re[local_s * rhs_elems..(local_s + 1) * rhs_elems];
                let r_im = &mut rhs_slabs_im[local_s * rhs_elems..(local_s + 1) * rhs_elems];
                let mut chunk_ok = self.factor_tile_complex::<SOA_SLAB_WIDTH>(
                    s_re,
                    s_im,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    min_pivot,
                );

                if chunk_ok.iter().any(|&v| v) {
                    self.solve_tile_complex::<SOA_SLAB_WIDTH>(
                        s_re,
                        s_im,
                        r_re,
                        r_im,
                        SOA_SLAB_WIDTH,
                        0,
                        min_pivot,
                        &mut chunk_ok,
                    );
                }

                let ok_off = local_s * SOA_SLAB_WIDTH;

                for j in 0..active {
                    ok_out[ok_off + j] = chunk_ok[j];
                    ok_count += usize::from(chunk_ok[j]);
                }
            }

            return ok_count;
        }

        let left_slabs = slab_count / 2;
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (sre_l, sre_r) = slabs_re.split_at_mut(left_slabs * slab_elems);
        let (sim_l, sim_r) = slabs_im.split_at_mut(left_slabs * slab_elems);
        let (rre_l, rre_r) = rhs_slabs_re.split_at_mut(left_slabs * rhs_elems);
        let (rim_l, rim_r) = rhs_slabs_im.split_at_mut(left_slabs * rhs_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| {
                self.par_factor_and_solve_slabs_in_place_complex(
                    sre_l, sim_l, rre_l, rim_l, ok_l, slab_start, left_slabs, batch_size,
                    min_pivot, le, ls,
                )
            },
            |re, rs| {
                self.par_factor_and_solve_slabs_in_place_complex(
                    sre_r,
                    sim_r,
                    rre_r,
                    rim_r,
                    ok_r,
                    slab_start + left_slabs,
                    slab_count - left_slabs,
                    batch_size,
                    min_pivot,
                    re,
                    rs,
                )
            },
        );
        c_l + c_r
    }
}

#[inline]
fn gather_soa_to_slab(
    src: &[f64],
    slab: &mut [f64],
    num_rows: usize,
    stride: usize,
    base: usize,
    active: usize,
) {
    if active == SOA_SLAB_WIDTH {
        for r in 0..num_rows {
            let s_off = r * stride + base;
            let d_off = r * SOA_SLAB_WIDTH;
            slab[d_off..d_off + SOA_SLAB_WIDTH]
                .copy_from_slice(&src[s_off..s_off + SOA_SLAB_WIDTH]);
        }
    } else {
        for r in 0..num_rows {
            let s_off = r * stride + base;
            let d_off = r * SOA_SLAB_WIDTH;
            slab[d_off..d_off + active].copy_from_slice(&src[s_off..s_off + active]);
            slab[d_off + active..d_off + SOA_SLAB_WIDTH].fill(0.0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn par_scatter_slabs_to_soa(
    slabs: &[f64],
    dst_rows: &mut [f64],
    total_rows: usize,
    row_start: usize,
    row_count: usize,
    batch_size: usize,
    stride: usize,
    num_slabs: usize,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    if exec.lanes() <= 1 || row_count <= 32 {
        let slab_elems = total_rows * SOA_SLAB_WIDTH;

        for local_r in 0..row_count {
            let r = row_start + local_r;
            let dst_row = &mut dst_rows[local_r * stride..(local_r + 1) * stride];

            for s in 0..num_slabs {
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let src_off = s * slab_elems + r * SOA_SLAB_WIDTH;
                dst_row[base..base + active].copy_from_slice(&slabs[src_off..src_off + active]);
            }
        }

        return;
    }

    let mid = row_count / 2;
    let (lo, hi) = dst_rows.split_at_mut(mid * stride);
    exec.join(
        stack,
        |le, ls| {
            par_scatter_slabs_to_soa(
                slabs, lo, total_rows, row_start, mid, batch_size, stride, num_slabs, le, ls,
            );
        },
        |re, rs| {
            par_scatter_slabs_to_soa(
                slabs,
                hi,
                total_rows,
                row_start + mid,
                row_count - mid,
                batch_size,
                stride,
                num_slabs,
                re,
                rs,
            );
        },
    );
}

#[inline]
fn complex_pivot_inv(pr: f64, pi: f64, min_pivot: f64) -> Option<(f64, f64)> {
    if !pr.is_finite() || !pi.is_finite() {
        return None;
    }

    let denom = pr * pr + pi * pi;
    let min_sq = min_pivot * min_pivot;

    if denom.is_finite()
        && denom >= 1e-290
        && (min_pivot == 0.0 || (min_sq.is_finite() && min_sq >= 1e-290))
    {
        if denom < min_sq {
            return None;
        }

        let inv_d = 1.0 / denom;
        let ir = pr * inv_d;
        let ii = -pi * inv_d;

        if ir.is_finite() && ii.is_finite() {
            return Some((ir, ii));
        }
    }

    let mag = pr.hypot(pi);

    if !mag.is_finite() || mag == 0.0 || mag < min_pivot {
        return None;
    }

    let (ir, ii) = if pr.abs() >= pi.abs() {
        let r = pi / pr;
        let d = pr + pi * r;
        (1.0 / d, -r / d)
    } else {
        let r = pr / pi;
        let d = pi + pr * r;
        (r / d, -1.0 / d)
    };

    if ir.is_finite() && ii.is_finite() {
        Some((ir, ii))
    } else {
        None
    }
}

#[inline]
fn complex_div_checked(sr: f64, si: f64, dr: f64, di: f64, min_pivot: f64) -> Option<(f64, f64)> {
    if !sr.is_finite() || !si.is_finite() {
        return None;
    }

    if let Some((ir, ii)) = complex_pivot_inv(dr, di, min_pivot) {
        let xr = sr * ir - si * ii;
        let xi = sr * ii + si * ir;

        if xr.is_finite()
            && xi.is_finite()
            && ((xr != 0.0 || xi != 0.0) || (sr == 0.0 && si == 0.0))
        {
            return Some((xr, xi));
        }
    }

    let mag = dr.hypot(di);

    if !mag.is_finite() || mag == 0.0 || mag < min_pivot {
        return None;
    }

    let (xr, xi) = if dr.abs() >= di.abs() {
        let r = di / dr;
        let d = dr + di * r;
        ((sr + si * r) / d, (si - sr * r) / d)
    } else {
        let r = dr / di;
        let d = di + dr * r;
        ((sr * r + si) / d, (si * r - sr) / d)
    };

    if xr.is_finite() && xi.is_finite() {
        Some((xr, xi))
    } else {
        None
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
