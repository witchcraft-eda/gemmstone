//! Unsymmetric incomplete LU preconditioners for real and complex Krylov solvers
//! (`Gmres`, `Fgmres`, `BiCgStab`):
//! - [`Ilu0Preconditioner`]: zero-fill `ILU(0)` with pattern-locked zero-allocation
//!   [`Ilu0Workspace::factor`] for Newton-Krylov and frequency-sweep inner loops.
//! - [`IlutPreconditioner`]: Saad's dual-threshold `ILUT(p, tau)` ([`IlutOptions`]) with
//!   row-norm drop tolerance, per-row fill cap, and phase-preserving diagonal shift.
use crate::compressed::{CompressedView, Major};
use crate::index::SparseIndex;
use crate::op::Preconditioner;
use gemmstone_core::Arithmetic;
use gemmstone_core::SolveError;
use gemmstone_core::{
    Elementary, Executor, Float, KernelScalar, LANE_ALIGN, MemStack, One, StackReq, VectorView,
    VectorViewMut, Zero,
};

const NONE: usize = usize::MAX;
const MISSING_SRC: u32 = u32::MAX;

/// Configuration parameters for Saad's dual-threshold [`IlutPreconditioner`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IlutOptions {
    /// Relative drop threshold `τ ≥ 0`: off-diagonal multipliers/entries with
    /// `|v| ≤ τ ‖A[i, :]‖₂` are discarded.
    pub drop_tol: f64,
    /// Maximum number of off-diagonal entries retained in each row of strict lower `L`
    /// and strict upper `U` (`p`).
    pub max_fill_per_row: usize,
    /// Relative diagonal perturbation `α ≥ 0` shifting near-zero or missing pivots
    /// away from zero along their complex phase by `α max(‖A[i, :]‖₂, 1)`.
    pub diag_shift: f64,
}

impl Default for IlutOptions {
    fn default() -> Self {
        Self {
            drop_tol: 1e-4,
            max_fill_per_row: 20,
            diag_shift: 0.0,
        }
    }
}

/// Zero-fill incomplete LU (`ILU(0)`) preconditioner with pattern-locked zero-allocation
/// [`Ilu0Workspace::factor`] and allocation-free [`Preconditioner::apply`].
#[derive(Clone, Debug)]
pub struct Ilu0Preconditioner<T: KernelScalar, I: SparseIndex = usize> {
    n: usize,
    input_major: Major,
    input_nnz: usize,
    pattern_hash: u128,
    diag_shift: T::Real,
    row_ptrs: Vec<usize>,
    diag_ptrs: Vec<usize>,
    col_indices: Vec<I>,
    /// Pre-resolved index into `mat.values()` for every internal CSR slot (`u32::MAX` if synthetic diagonal).
    src_offsets: Vec<u32>,
    lu_values: Vec<T>,
    inv_diag: Vec<T>,
}

impl<T: KernelScalar, I: SparseIndex> Ilu0Preconditioner<T, I> {
    /// Scratch memory required for [`Ilu0Workspace::factor`].
    pub fn refactor_scratch_req(n: usize) -> StackReq {
        if n == 0 {
            StackReq::EMPTY
        } else {
            StackReq::new::<usize>(n)
        }
    }

    /// Build an `ILU(0)` preconditioner from a square `CSC` or `CSR` sparse matrix.
    pub fn factor(mat: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        Self::factor_with_diag_shift(mat, T::Real::ZERO)
    }

    /// Build an `ILU(0)` preconditioner with an optional non-negative diagonal shift
    /// `diag_shift` stabilizing zero-diagonal saddle-point or MNA branch rows.
    pub fn factor_with_diag_shift(
        mat: CompressedView<'_, T, I>,
        diag_shift: T::Real,
    ) -> Result<Self, SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        if !diag_shift.is_finite() || diag_shift < T::Real::ZERO {
            return Err(SolveError::InvalidOption {
                name: "diag_shift",
                requirement: "finite and nonnegative",
            });
        }
        let n = mat.nrows();
        let input_major = mat.major();
        let input_nnz = mat.nnz();
        let pattern_hash = mat.pattern_hash();

        if input_nnz >= MISSING_SRC as usize {
            return Err(SolveError::OutOfRange);
        }

        if n == 0 {
            return Ok(Self {
                n: 0,
                input_major,
                input_nnz,
                pattern_hash,
                diag_shift,
                row_ptrs: vec![0],
                diag_ptrs: Vec::new(),
                col_indices: Vec::new(),
                src_offsets: Vec::new(),
                lu_values: Vec::new(),
                inv_diag: Vec::new(),
            });
        }

        // Assemble internal CSR pattern (always including a `(i, i)` diagonal slot per row)
        // along with a direct `src_offsets` gather map from `mat.values()`.
        let mut rows: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
        match input_major {
            Major::Row => {
                let ptrs = mat.ptrs();
                let idxs = mat.indices();
                for (r, row_vec) in rows.iter_mut().enumerate() {
                    let s = ptrs[r].to_usize();
                    let e = ptrs[r + 1].to_usize();
                    row_vec.reserve((e - s) + 1);
                    let mut saw_diag = false;
                    for (offset, &idx) in idxs[s..e].iter().enumerate() {
                        let pos = s + offset;
                        let c = idx.to_usize();
                        if !saw_diag && c > r {
                            row_vec.push((r, MISSING_SRC));
                            saw_diag = true;
                        }
                        if c == r {
                            saw_diag = true;
                        }
                        row_vec.push((c, pos as u32));
                    }
                    if !saw_diag {
                        row_vec.push((r, MISSING_SRC));
                    }
                }
            }
            Major::Col => {
                let ptrs = mat.ptrs();
                let idxs = mat.indices();
                for c in 0..n {
                    let s = ptrs[c].to_usize();
                    let e = ptrs[c + 1].to_usize();
                    for (offset, &idx) in idxs[s..e].iter().enumerate() {
                        let pos = s + offset;
                        let r = idx.to_usize();
                        rows[r].push((c, pos as u32));
                    }
                }
                for (r, row_vec) in rows.iter_mut().enumerate() {
                    row_vec.sort_unstable_by_key(|&(c, _)| c);
                    if row_vec.binary_search_by_key(&r, |&(c, _)| c).is_err() {
                        row_vec.push((r, MISSING_SRC));
                        row_vec.sort_unstable_by_key(|&(c, _)| c);
                    }
                }
            }
        }

        let total_slots: usize = rows.iter().map(Vec::len).sum();
        let mut row_ptrs = Vec::with_capacity(n + 1);
        let mut diag_ptrs = Vec::with_capacity(n);
        let mut col_indices = Vec::with_capacity(total_slots);
        let mut src_offsets = Vec::with_capacity(total_slots);
        row_ptrs.push(0);

        for (r, row_vec) in rows.into_iter().enumerate() {
            let mut diag_pos = NONE;
            for (c, src) in row_vec {
                if c == r {
                    diag_pos = col_indices.len();
                }
                let ci = I::try_from_usize(c).ok_or(SolveError::OutOfRange)?;
                col_indices.push(ci);
                src_offsets.push(src);
            }
            debug_assert_ne!(diag_pos, NONE);
            diag_ptrs.push(diag_pos);
            row_ptrs.push(col_indices.len());
        }

        let mut pre = Self {
            n,
            input_major,
            input_nnz,
            pattern_hash,
            diag_shift,
            row_ptrs,
            diag_ptrs,
            col_indices,
            src_offsets,
            lu_values: vec![T::ZERO; total_slots],
            inv_diag: vec![T::ZERO; n],
        };
        let mut buf = gemmstone_core::MemBuffer::new(Self::refactor_scratch_req(n));
        pre.refactor(mat, MemStack::new(&mut buf))?;
        Ok(pre)
    }

    /// Recompute numeric `ILU(0)` factors in place for a matrix with the exact same sparsity
    /// pattern, performing **zero heap allocations**.
    fn refactor(
        &mut self,
        mat: CompressedView<'_, T, I>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        if mat.nrows() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, self.n),
                actual: mat.shape(),
            });
        }
        if mat.major() != self.input_major
            || mat.nnz() != self.input_nnz
            || mat.pattern_hash() != self.pattern_hash
        {
            return Err(SolveError::SymbolicMismatch);
        }
        if self.n == 0 {
            return Ok(());
        }

        let vals = mat.values();
        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        // Gather input values into pattern-locked CSR slots.
        for (dst, &src) in self.lu_values.iter_mut().zip(&self.src_offsets) {
            *dst = if src == MISSING_SRC {
                T::ZERO
            } else {
                vals[src as usize]
            };
        }

        let n = self.n;
        let (mut iw, _) = stack.make_with::<usize>(n, |_| NONE);

        for i in 0..n {
            let r_start = self.row_ptrs[i];
            let r_diag = self.diag_ptrs[i];
            let r_end = self.row_ptrs[i + 1];

            let mut r_scale = T::Real::ZERO;
            for pos in r_start..r_end {
                iw[self.col_indices[pos].to_usize()] = pos;
                if self.diag_shift > T::Real::ZERO {
                    let a = self.lu_values[pos].abs();
                    if a > r_scale {
                        r_scale = a;
                    }
                }
            }
            let row_sq_sqrt = if self.diag_shift > T::Real::ZERO && r_scale > T::Real::ZERO {
                let st = T::from_real(r_scale);
                let mut sq = T::Real::ZERO;
                for &value in &self.lu_values[r_start..r_end] {
                    let s = KernelScalar::div_fast(value, st);
                    sq += s.abs_sq();
                }
                sq.sqrt()
            } else {
                T::Real::ZERO
            };

            // IKJ elimination across strict lower columns `k < i` in row `i`.
            for p in r_start..r_diag {
                let k = self.col_indices[p].to_usize();
                let l_ik = KernelScalar::mul_fast(self.lu_values[p], self.inv_diag[k]);
                if !l_ik.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                self.lu_values[p] = l_ik;
                if l_ik != T::ZERO {
                    let neg_lik = -l_ik;
                    for q in (self.diag_ptrs[k] + 1)..self.row_ptrs[k + 1] {
                        let j = self.col_indices[q].to_usize();
                        let dst = iw[j];
                        if dst != NONE {
                            let updated = gemmstone_core::Arithmetic::mul_add(
                                neg_lik,
                                self.lu_values[q],
                                self.lu_values[dst],
                            );
                            if !updated.is_finite() {
                                return Err(SolveError::NonFinite);
                            }
                            self.lu_values[dst] = updated;
                        }
                    }
                }
            }

            for pos in r_start..r_end {
                iw[self.col_indices[pos].to_usize()] = NONE;
            }

            let mut u_ii = self.lu_values[r_diag];
            if self.diag_shift > T::Real::ZERO {
                let shift = if r_scale == T::Real::ZERO {
                    self.diag_shift
                } else {
                    let row_norm = r_scale * row_sq_sqrt;
                    if row_norm.is_finite() {
                        self.diag_shift * row_norm
                    } else {
                        (self.diag_shift * r_scale) * row_sq_sqrt
                    }
                };
                if !shift.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                u_ii = shift_pivot_away_from_zero(u_ii, shift);
                self.lu_values[r_diag] = u_ii;
            }

            if !u_ii.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if u_ii == T::ZERO {
                return Err(SolveError::singular(i));
            }
            let inv = KernelScalar::div_fast(T::ONE, u_ii);
            if !inv.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            self.inv_diag[i] = inv;
        }

        Ok(())
    }

    /// Number of stored nonzeros across `L` and `U` (including the `n` diagonal pivots).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.lu_values.len()
    }
}

impl<T: KernelScalar, I: SparseIndex> Preconditioner<T> for Ilu0Preconditioner<T, I> {
    #[inline]
    fn dim(&self) -> usize {
        self.n
    }

    #[inline]
    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        exec.check_cancelled()?;
        let n = self.n;
        if r.len() != n {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }
        if z.len() != n {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }
        if n == 0 {
            return Ok(());
        }

        // 1. Forward solve: L * y = r (unit lower triangular, written directly into `z`).
        for i in 0..n {
            if i % 128 == 0 {
                exec.check_cancelled()?;
            }
            let mut sum = r[i];
            for p in self.row_ptrs[i]..self.diag_ptrs[i] {
                let c = self.col_indices[p].to_usize();
                sum = gemmstone_core::Arithmetic::mul_add(-self.lu_values[p], z[c], sum);
            }
            z[i] = sum;
        }

        // 2. Backward solve: U * z = y (upper triangular with pre-inverted diagonal).
        for i in (0..n).rev() {
            if i % 128 == 0 {
                exec.check_cancelled()?;
            }
            let mut sum = z[i];
            for p in (self.diag_ptrs[i] + 1)..self.row_ptrs[i + 1] {
                let c = self.col_indices[p].to_usize();
                sum = gemmstone_core::Arithmetic::mul_add(-self.lu_values[p], z[c], sum);
            }
            z[i] = KernelScalar::mul_fast(sum, self.inv_diag[i]);
        }

        Ok(())
    }
}

/// Saad's dual-threshold incomplete LU (`ILUT(p, tau)`) preconditioner for unsymmetric
/// real and complex sparse systems, supporting zero-allocation warm [`IlutWorkspace::factor`]
/// updates and allocation-free [`Preconditioner::apply`].
#[derive(Clone, Debug)]
pub struct IlutPreconditioner<T: KernelScalar, I: SparseIndex = usize> {
    n: usize,
    l_row_ptrs: Vec<usize>,
    l_col_indices: Vec<I>,
    l_values: Vec<T>,
    u_row_ptrs: Vec<usize>,
    u_col_indices: Vec<I>,
    u_values: Vec<T>,
    inv_diag: Vec<T>,
    csc_ptrs: Vec<usize>,
    csc_cols: Vec<I>,
    csc_vals: Vec<T>,
}

impl<T: KernelScalar, I: SparseIndex> IlutPreconditioner<T, I> {
    /// Construct an empty `IlutPreconditioner` container ready for [`IlutWorkspace::factor`].
    fn empty() -> Self {
        Self {
            n: 0,
            l_row_ptrs: Vec::new(),
            l_col_indices: Vec::new(),
            l_values: Vec::new(),
            u_row_ptrs: Vec::new(),
            u_col_indices: Vec::new(),
            u_values: Vec::new(),
            inv_diag: Vec::new(),
            csc_ptrs: Vec::new(),
            csc_cols: Vec::new(),
            csc_vals: Vec::new(),
        }
    }

    /// Transient `MemStack` scratch required by [`IlutWorkspace::factor`] for an
    /// `n × n` matrix.
    pub fn factor_scratch_req(n: usize) -> StackReq {
        if n == 0 {
            StackReq::EMPTY
        } else {
            StackReq::new_aligned::<T>(n, LANE_ALIGN)
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<(usize, T)>(n))
        }
    }

    /// Factorize a square `CSC` or `CSR` sparse matrix using Saad's dual-threshold `ILUT(p, tau)`.
    pub fn factor(mat: CompressedView<'_, T, I>, options: IlutOptions) -> Result<Self, SolveError> {
        let mut pre = Self::empty();
        let mut buf = gemmstone_core::MemBuffer::new(StackReq::EMPTY);
        pre.factor_into(mat, options, (&mut buf).into())?;
        Ok(pre)
    }

    /// Factorize `mat` into `self`, reusing `self`'s internal `L`/`U` buffer capacities and
    /// drawing all temporary row accumulators, heaps, and candidate slices from `scratch` so
    /// warm Newton iterations perform **zero heap allocations** once `L`/`U` capacities settle.
    fn factor_into(
        &mut self,
        mat: CompressedView<'_, T, I>,
        options: IlutOptions,
        mut scratch: gemmstone_core::Scratch<'_>,
    ) -> Result<(), SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        if !options.drop_tol.is_finite() || options.drop_tol < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "drop_tol",
                requirement: "finite and nonnegative",
            });
        }
        if !options.diag_shift.is_finite() || options.diag_shift < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "diag_shift",
                requirement: "finite and nonnegative",
            });
        }
        let n = mat.nrows();
        if n == 0 {
            self.n = 0;
            self.l_row_ptrs.clear();
            self.l_row_ptrs.push(0);
            self.l_col_indices.clear();
            self.l_values.clear();
            self.u_row_ptrs.clear();
            self.u_row_ptrs.push(0);
            self.u_col_indices.clear();
            self.u_values.clear();
            self.inv_diag.clear();
            return Ok(());
        }

        let vals = mat.values();
        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let stack = scratch.try_as_stack(Self::factor_scratch_req(n))?;

        let (mut w, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut w_marker, stack) = stack.make_with::<usize>(n, |_| NONE);
        let (mut counts_or_cur, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut lower_heap, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut upper_cols, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut cand, _) = stack.make_with::<(usize, T)>(n, |_| (0, T::ZERO));

        if mat.major() == Major::Col {
            counts_or_cur.fill(0);
            for c in 0..n {
                let (rows, _) = mat.lane(c);
                for &r in rows {
                    counts_or_cur[r.to_usize()] += 1;
                }
            }
            self.csc_ptrs.resize(n + 1, 0);
            self.csc_ptrs[0] = 0;
            for r in 0..n {
                self.csc_ptrs[r + 1] = self.csc_ptrs[r] + counts_or_cur[r];
            }
            let nnz = self.csc_ptrs[n];
            self.csc_cols.resize(nnz, I::zero());
            self.csc_vals.resize(nnz, T::ZERO);
            counts_or_cur.copy_from_slice(&self.csc_ptrs[..n]);
            for c in 0..n {
                let ci = I::try_from_usize(c).ok_or(SolveError::OutOfRange)?;
                let (rows, cvals) = mat.lane(c);
                for (&r, &v) in rows.iter().zip(cvals) {
                    let ru = r.to_usize();
                    let dst = counts_or_cur[ru];
                    self.csc_cols[dst] = ci;
                    self.csc_vals[dst] = v;
                    counts_or_cur[ru] = dst + 1;
                }
            }
        }

        let drop_tol = T::Real::from_f64(options.drop_tol);
        let diag_shift = T::Real::from_f64(options.diag_shift);
        let p_cap = options.max_fill_per_row;

        self.l_row_ptrs.clear();
        if self.l_row_ptrs.capacity() < n + 1 {
            self.l_row_ptrs.reserve(n + 1 - self.l_row_ptrs.len());
        }
        self.l_row_ptrs.push(0);
        self.l_col_indices.clear();
        self.l_values.clear();

        self.u_row_ptrs.clear();
        if self.u_row_ptrs.capacity() < n + 1 {
            self.u_row_ptrs.reserve(n + 1 - self.u_row_ptrs.len());
        }
        self.u_row_ptrs.push(0);
        self.u_col_indices.clear();
        self.u_values.clear();

        self.inv_diag.resize(n, T::ZERO);

        let is_row_major = mat.major() == Major::Row;

        for i in 0..n {
            let mut heap_len = 0usize;
            let mut upper_len = 0usize;
            let mut l_cand_len = 0usize;
            let mut w_diag = T::ZERO;

            let (r_cols, r_vals): (&[I], &[T]) = if is_row_major {
                mat.lane(i)
            } else {
                let s = self.csc_ptrs[i];
                let e = self.csc_ptrs[i + 1];
                (&self.csc_cols[s..e], &self.csc_vals[s..e])
            };

            let mut r_scale = T::Real::ZERO;
            for &v in r_vals {
                let a = v.abs();
                if a > r_scale {
                    r_scale = a;
                }
            }
            let (row_norm, sq_sqrt) = if r_scale == T::Real::ZERO {
                (T::Real::ZERO, T::Real::ZERO)
            } else {
                let st = T::from_real(r_scale);
                let mut sq = T::Real::ZERO;
                for &v in r_vals {
                    let s = KernelScalar::div_fast(v, st);
                    sq += s.abs_sq();
                }
                let root = sq.sqrt();
                (r_scale * root, root)
            };
            let tau_i = if drop_tol == T::Real::ZERO {
                T::Real::ZERO
            } else if row_norm.is_finite() {
                let t = drop_tol * row_norm;
                if t.is_finite() { t } else { T::Real::INFINITY }
            } else {
                let t = (drop_tol * r_scale) * sq_sqrt;
                if t.is_finite() { t } else { T::Real::INFINITY }
            };

            for (&c_i, &v) in r_cols.iter().zip(r_vals) {
                if v == T::ZERO {
                    continue;
                }
                let c = c_i.to_usize();
                if c < i {
                    w[c] = v;
                    w_marker[c] = i;
                    min_heap_push(&mut lower_heap, &mut heap_len, c);
                } else if c == i {
                    w_diag = v;
                } else {
                    w[c] = v;
                    w_marker[c] = i;
                    upper_cols[upper_len] = c;
                    upper_len += 1;
                }
            }

            let clear_row_workspace = |w: &mut [T],
                                       w_marker: &mut [usize],
                                       lower_heap: &[usize],
                                       heap_len: usize,
                                       upper_cols: &[usize],
                                       upper_len: usize| {
                for &c in &lower_heap[..heap_len] {
                    w[c] = T::ZERO;
                    w_marker[c] = NONE;
                }
                for &c in &upper_cols[..upper_len] {
                    w[c] = T::ZERO;
                    w_marker[c] = NONE;
                }
            };

            while let Some(k) = min_heap_pop(&mut lower_heap, &mut heap_len) {
                let wk = w[k];
                w[k] = T::ZERO;
                w_marker[k] = NONE;
                if wk == T::ZERO {
                    continue;
                }
                let mult = KernelScalar::mul_fast(wk, self.inv_diag[k]);
                if !mult.is_finite() {
                    clear_row_workspace(
                        &mut w,
                        &mut w_marker,
                        &lower_heap,
                        heap_len,
                        &upper_cols,
                        upper_len,
                    );
                    return Err(SolveError::OutOfRange);
                }
                if mult.abs() <= tau_i {
                    continue;
                }
                if p_cap > 0 {
                    cand[l_cand_len] = (k, mult);
                    l_cand_len += 1;
                }

                let neg_mult = -mult;
                for upos in self.u_row_ptrs[k]..self.u_row_ptrs[k + 1] {
                    let j = self.u_col_indices[upos].to_usize();
                    let u_kj = self.u_values[upos];
                    if j == i {
                        w_diag = gemmstone_core::Arithmetic::mul_add(neg_mult, u_kj, w_diag);
                        if !w_diag.is_finite() {
                            clear_row_workspace(
                                &mut w,
                                &mut w_marker,
                                &lower_heap,
                                heap_len,
                                &upper_cols,
                                upper_len,
                            );
                            return Err(SolveError::NonFinite);
                        }
                    } else if j < i {
                        if w_marker[j] != i {
                            let prod = KernelScalar::mul_fast(neg_mult, u_kj);
                            if !prod.is_finite() {
                                clear_row_workspace(
                                    &mut w,
                                    &mut w_marker,
                                    &lower_heap,
                                    heap_len,
                                    &upper_cols,
                                    upper_len,
                                );
                                return Err(SolveError::NonFinite);
                            }
                            w[j] = prod;
                            w_marker[j] = i;
                            min_heap_push(&mut lower_heap, &mut heap_len, j);
                        } else {
                            let updated = gemmstone_core::Arithmetic::mul_add(neg_mult, u_kj, w[j]);
                            if !updated.is_finite() {
                                clear_row_workspace(
                                    &mut w,
                                    &mut w_marker,
                                    &lower_heap,
                                    heap_len,
                                    &upper_cols,
                                    upper_len,
                                );
                                return Err(SolveError::NonFinite);
                            }
                            w[j] = updated;
                        }
                    } else if w_marker[j] != i {
                        let prod = KernelScalar::mul_fast(neg_mult, u_kj);
                        if !prod.is_finite() {
                            clear_row_workspace(
                                &mut w,
                                &mut w_marker,
                                &lower_heap,
                                heap_len,
                                &upper_cols,
                                upper_len,
                            );
                            return Err(SolveError::NonFinite);
                        }
                        w[j] = prod;
                        w_marker[j] = i;
                        upper_cols[upper_len] = j;
                        upper_len += 1;
                    } else {
                        let updated = gemmstone_core::Arithmetic::mul_add(neg_mult, u_kj, w[j]);
                        if !updated.is_finite() {
                            clear_row_workspace(
                                &mut w,
                                &mut w_marker,
                                &lower_heap,
                                heap_len,
                                &upper_cols,
                                upper_len,
                            );
                            return Err(SolveError::NonFinite);
                        }
                        w[j] = updated;
                    }
                }
            }

            let l_kept = truncate_and_sort_slice(&mut cand[..l_cand_len], p_cap);
            for &(c, val) in l_kept {
                let ci = I::try_from_usize(c).ok_or(SolveError::OutOfRange)?;
                self.l_col_indices.push(ci);
                self.l_values.push(val);
            }
            self.l_row_ptrs.push(self.l_col_indices.len());

            let mut u_cand_len = 0usize;
            for &j in &upper_cols[..upper_len] {
                let wj = w[j];
                w[j] = T::ZERO;
                w_marker[j] = NONE;
                if p_cap > 0 && wj.abs() > tau_i {
                    cand[u_cand_len] = (j, wj);
                    u_cand_len += 1;
                }
            }
            let u_kept = truncate_and_sort_slice(&mut cand[..u_cand_len], p_cap);
            for &(c, val) in u_kept {
                let ci = I::try_from_usize(c).ok_or(SolveError::OutOfRange)?;
                self.u_col_indices.push(ci);
                self.u_values.push(val);
            }
            self.u_row_ptrs.push(self.u_col_indices.len());

            if diag_shift > T::Real::ZERO {
                let scale = if row_norm > T::Real::ZERO && row_norm.is_finite() {
                    row_norm
                } else {
                    T::Real::ONE
                };
                w_diag = shift_pivot_away_from_zero(w_diag, diag_shift * scale);
            }
            if !w_diag.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if w_diag == T::ZERO {
                return Err(SolveError::singular(i));
            }
            let inv = KernelScalar::div_fast(T::ONE, w_diag);
            if !inv.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            self.inv_diag[i] = inv;
        }

        self.n = n;
        Ok(())
    }

    /// Release excess capacity across `L`/`U` factor buffers and temporary CSC transpose scratch.
    pub fn shrink_to_fit(&mut self) {
        self.l_row_ptrs.shrink_to_fit();
        self.l_col_indices.shrink_to_fit();
        self.l_values.shrink_to_fit();
        self.u_row_ptrs.shrink_to_fit();
        self.u_col_indices.shrink_to_fit();
        self.u_values.shrink_to_fit();
        self.inv_diag.shrink_to_fit();
        self.csc_ptrs = Vec::new();
        self.csc_cols = Vec::new();
        self.csc_vals = Vec::new();
    }

    /// Number of strict lower-triangular nonzeros retained in `L`.
    #[inline]
    pub fn l_nnz(&self) -> usize {
        self.l_values.len()
    }

    /// Number of strict upper-triangular nonzeros retained in `U`.
    #[inline]
    pub fn u_nnz(&self) -> usize {
        self.u_values.len()
    }

    /// Total nonzeros stored across `L`, `U`, and the `n` diagonal pivots.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.l_values.len() + self.u_values.len() + self.n
    }
}

impl<T: KernelScalar, I: SparseIndex> Preconditioner<T> for IlutPreconditioner<T, I> {
    #[inline]
    fn dim(&self) -> usize {
        self.n
    }

    #[inline]
    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        exec.check_cancelled()?;
        let n = self.n;
        if r.len() != n {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }
        if z.len() != n {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }
        if n == 0 {
            return Ok(());
        }

        // 1. Unit-lower forward solve `L * y = r` in place inside `z`.
        for i in 0..n {
            if i % 128 == 0 {
                exec.check_cancelled()?;
            }
            let mut sum = r[i];
            for p in self.l_row_ptrs[i]..self.l_row_ptrs[i + 1] {
                let c = self.l_col_indices[p].to_usize();
                sum = gemmstone_core::Arithmetic::mul_add(-self.l_values[p], z[c], sum);
            }
            z[i] = sum;
        }

        // 2. Upper backward solve `U * z = y` in place inside `z`.
        for i in (0..n).rev() {
            if i % 128 == 0 {
                exec.check_cancelled()?;
            }
            let mut sum = z[i];
            for p in self.u_row_ptrs[i]..self.u_row_ptrs[i + 1] {
                let c = self.u_col_indices[p].to_usize();
                sum = gemmstone_core::Arithmetic::mul_add(-self.u_values[p], z[c], sum);
            }
            z[i] = KernelScalar::mul_fast(sum, self.inv_diag[i]);
        }

        Ok(())
    }
}

#[inline]
fn shift_pivot_away_from_zero<T: KernelScalar>(piv: T, shift: T::Real) -> T {
    if shift <= T::Real::ZERO {
        return piv;
    }
    let a = piv.abs();
    if a == T::Real::ZERO {
        return T::from_real(shift);
    }
    if piv.imag() == T::Real::ZERO {
        if piv.real() >= T::Real::ZERO {
            piv + T::from_real(shift)
        } else {
            piv - T::from_real(shift)
        }
    } else {
        let phase = KernelScalar::div_fast(piv, T::from_real(a));
        if phase.is_finite() {
            piv + phase.scale(shift)
        } else {
            piv + T::from_real(shift)
        }
    }
}

#[inline]
fn min_heap_push(heap: &mut [usize], len: &mut usize, val: usize) {
    let mut idx = *len;
    heap[idx] = val;
    *len = idx + 1;
    while idx > 0 {
        let parent = (idx - 1) / 2;
        if heap[idx] < heap[parent] {
            heap.swap(idx, parent);
            idx = parent;
        } else {
            break;
        }
    }
}

#[inline]
fn min_heap_pop(heap: &mut [usize], len: &mut usize) -> Option<usize> {
    if *len == 0 {
        return None;
    }
    let min_val = heap[0];
    *len -= 1;
    if *len > 0 {
        heap[0] = heap[*len];
        let n = *len;
        let mut idx = 0;
        loop {
            let left = 2 * idx + 1;
            if left >= n {
                break;
            }
            let right = left + 1;
            let smallest = if right < n && heap[right] < heap[left] {
                right
            } else {
                left
            };
            if heap[smallest] < heap[idx] {
                heap.swap(idx, smallest);
                idx = smallest;
            } else {
                break;
            }
        }
    }
    Some(min_val)
}

#[inline]
fn truncate_and_sort_slice<T: KernelScalar>(
    cand: &mut [(usize, T)],
    max_keep: usize,
) -> &[(usize, T)] {
    if max_keep == 0 || cand.is_empty() {
        return &[];
    }
    let keep = cand.len().min(max_keep);
    if cand.len() > keep {
        cand.select_nth_unstable_by(keep - 1, |a, b| {
            b.1.abs()
                .partial_cmp(&a.1.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    let kept = &mut cand[..keep];
    kept.sort_unstable_by_key(|&(col, _)| col);
    kept
}

/// Pattern-locked ILU(0) buffers. Updates borrow the completed preconditioner.
pub struct Ilu0Workspace<T: KernelScalar, I: SparseIndex = usize>(Ilu0Preconditioner<T, I>);

impl<T: KernelScalar, I: SparseIndex> Ilu0Preconditioner<T, I> {
    /// Transfer the buffers and diagonal shift into reusable storage.
    pub fn into_workspace(self) -> Ilu0Workspace<T, I> {
        Ilu0Workspace(self)
    }
}

impl<T: KernelScalar, I: SparseIndex> Ilu0Workspace<T, I> {
    /// Update the values without changing the pattern.
    pub fn factor<'s>(
        &mut self,
        mat: CompressedView<'_, T, I>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<&Ilu0Preconditioner<T, I>, SolveError> {
        let mut scratch = scratch.into();
        let stack =
            scratch.try_as_stack(Ilu0Preconditioner::<T, I>::refactor_scratch_req(self.0.n))?;
        self.0.refactor(mat, stack)?;
        Ok(&self.0)
    }
}

/// Reusable ILUT storage. Capacity grows as required by the retained fill.
pub struct IlutWorkspace<T: KernelScalar, I: SparseIndex = usize>(IlutPreconditioner<T, I>);
impl<T: KernelScalar, I: SparseIndex> Default for IlutWorkspace<T, I> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T: KernelScalar, I: SparseIndex> IlutWorkspace<T, I> {
    /// Construct without allocating.
    pub fn new() -> Self {
        Self(IlutPreconditioner::empty())
    }
    /// Compute the incomplete factors, borrowing the result on success.
    pub fn factor<'s>(
        &mut self,
        mat: CompressedView<'_, T, I>,
        options: IlutOptions,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<&IlutPreconditioner<T, I>, SolveError> {
        self.0.factor_into(mat, options, scratch.into())?;
        Ok(&self.0)
    }
    /// Release excess capacity.
    pub fn shrink_to_fit(&mut self) {
        self.0.shrink_to_fit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Coo;
    use gemmstone_core::{MemBuffer, Preconditioner};

    #[test]
    fn ilut_zero_drop_tol_retains_u_off_diagonals_when_row_norm_overflows() {
        // Row 0 has two entries of `0.8 * f64::MAX`, so its L2 norm overflows to +inf.
        // With `drop_tol == 0.0`, `0.0 * inf = NaN` previously dropped the U off-diagonal.
        let s = 0.8 * f64::MAX;
        let mut coo = Coo::<f64>::new(2, 2);
        coo.push(0, 0, s);
        coo.push(0, 1, s);
        coo.push(1, 1, 2.0);
        let mat = coo.compile_csr().unwrap().0;

        let opts = IlutOptions {
            drop_tol: 0.0,
            max_fill_per_row: 4,
            diag_shift: 0.0,
        };
        let ilut = IlutPreconditioner::factor(mat.as_view(), opts).unwrap();
        assert_eq!(
            ilut.u_values.len(),
            1,
            "U off-diagonal must be retained when drop_tol == 0.0 despite infinite row norm"
        );

        // Verify applying M^{-1} to [s, 2.0] solves [[s, s], [0, 2]] x = [s, 2] -> x = [0, 1].
        let rhs = [s, 2.0];
        let mut out = [0.0; 2];
        let mut buf = MemBuffer::new(ilut.apply_scratch_req(Executor::Seq));
        ilut.apply(
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut out),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert!(
            out[0].abs() < 1e-12 && (out[1] - 1.0).abs() < 1e-12,
            "got {out:?}"
        );
    }
}
