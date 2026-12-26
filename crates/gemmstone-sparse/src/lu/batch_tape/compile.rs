//! Compilation of [`BatchRefactorTape`] from sparse matrices, completed [`SparseLu`]
//! factorizations, and dense matrices via exact symbolic Doolittle fill-in.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::compressed::{CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::{LuOptions, SparseLu, SymbolicLu};
use gemmstone_core::{
    Executor, KernelScalar, MatrixView, MemBuffer, SolveError, StackReq, StructureError,
};

use super::helpers::{invert_perm, to_u32_perm};
use super::{BatchRefactorTape, TapeDivOp, TapeFmaOp, TapeTriOp};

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
}
