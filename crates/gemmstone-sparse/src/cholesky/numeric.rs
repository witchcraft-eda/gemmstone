//! Stages 2–4 (`factor`, zero-allocation `refactor`, and single/multi-RHS `solve_in_place`)
//! for [`SparseCholesky`] (`P A Pᵀ = L Lᴴ`) and [`SparseLdlt`] (`P A Pᵀ = L D Lᴴ`).
use crate::cholesky::symbolic::{NONE, PermutedUpperEntry, SymbolicCholesky, ereach_row};
use crate::compressed::CompressedView;
use crate::index::SparseIndex;
use gemmstone_core::Arithmetic;
use gemmstone_core::Magnitude;
use gemmstone_core::{ConjTrans, SolveError};
use gemmstone_core::{
    Elementary, Executor, Float, KernelScalar, LANE_ALIGN, MatrixViewMut, MemStack, One, StackReq,
    VectorViewMut, Zero,
};
use std::sync::Arc;

#[inline]
fn gather_entry_value<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    entry: &PermutedUpperEntry<I>,
) -> T {
    let raw = vals[entry.src_offset];
    let v0 = if entry.conj { raw.conj() } else { raw };
    if entry.mirror_offset != NONE {
        // Direct unconjugated (`conj == false`) is always sorted ahead of mirror (`conj == true`),
        // so `v0` is `A[perm[row], perm[col]]` and `vals[mirror_offset].conj()` is its Hermitian mirror.
        let m_conj = vals[entry.mirror_offset].conj();
        if v0 == m_conj {
            v0
        } else {
            let half = T::Real::from_f64(0.5);
            v0.scale(half) + m_conj.scale(half)
        }
    } else {
        v0
    }
}

#[derive(Clone, Debug)]
struct FactorState {
    plan: Arc<()>,
    valid: bool,
}

impl FactorState {
    fn check_plan<I: SparseIndex>(&self, symbolic: &SymbolicCholesky<I>) -> Result<(), SolveError> {
        if !Arc::ptr_eq(&self.plan, &symbolic.plan) {
            return Err(SolveError::SymbolicMismatch);
        }
        Ok(())
    }

    fn check<I: SparseIndex>(&self, symbolic: &SymbolicCholesky<I>) -> Result<(), SolveError> {
        self.check_plan(symbolic)?;
        if !self.valid {
            return Err(SolveError::InvalidFactorization);
        }
        Ok(())
    }
}

/// Direct sparse symmetric/Hermitian positive-definite Cholesky factorization
/// `P A Pᵀ = L Lᴴ` with strictly positive real diagonal `l_diag` and strict lower
/// CSC factor `l_values` matching [`SymbolicCholesky`].
#[derive(Clone, Debug)]
pub struct SparseCholesky<T: KernelScalar, I: SparseIndex = usize> {
    state: FactorState,
    n: usize,
    l_diag: Vec<T::Real>,
    l_values: Vec<T>,
    _marker: std::marker::PhantomData<I>,
}

/// Direct sparse symmetric/Hermitian `P A Pᵀ = L D Lᴴ` factorization with unit
/// lower-triangular `L` and real `1 × 1` diagonal `D` supporting SPD/HPD,
/// symmetric/Hermitian quasi-definite, and KKT / MNA saddle-point systems without heap
/// allocation during `refactor` or `solve_in_place`.
///
/// ## `1 × 1` Pivot-Free Requirements
/// `SparseLdlt` uses static symmetric ordering without dynamic `2 × 2` Bunch–Kaufman
/// pivoting: every eliminated step `k` requires a nonzero real scalar pivot `D[k] ≠ 0`.
/// Zero-diagonal saddle-point constraint rows (such as ideal MNA voltage-source or inductor
/// branches) must receive nonzero Schur-complement fill-in from previously eliminated primal
/// blocks; use [`SymbolicCholesky::analyze_matrix`] or [`SymbolicCholesky::analyze_with_dual_mask`]
/// when constraint rows pre-allocate a numerical `0.0` diagonal stamp slot. General symmetric
/// indefinite matrices requiring `2 × 2` pivots (e.g. `[[0, 1], [1, 0]]` with no nonzero
/// primal diagonal) return [`SolveError::singular`] and should be factored with [`crate::SparseLu`].
#[derive(Clone, Debug)]
pub struct SparseLdlt<T: KernelScalar, I: SparseIndex = usize> {
    state: FactorState,
    n: usize,
    d: Vec<T::Real>,
    l_values: Vec<T>,
    _marker: std::marker::PhantomData<I>,
}

impl<T: KernelScalar, I: SparseIndex> SparseCholesky<T, I> {
    /// Stage 2: Factorize `mat` into an owned [`SparseCholesky<T, I>`], returning
    /// [`SolveError::not_positive_definite`] if `mat` is not symmetric/Hermitian positive definite.
    pub fn factor(
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicCholesky<I>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        let mut chol = Self {
            state: FactorState {
                plan: Arc::clone(&symbolic.plan),
                valid: true,
            },
            n: symbolic.nrows(),
            l_diag: vec![T::Real::ZERO; symbolic.nrows()],
            l_values: vec![T::ZERO; symbolic.l_nnz()],
            _marker: std::marker::PhantomData,
        };
        chol.refactor(mat, symbolic, exec, stack)?;
        Ok(chol)
    }

    /// Stage 3: Recompute numeric `L * L^H` factors in place for a matrix sharing `symbolic`'s
    /// sparsity pattern with **zero heap allocations**.
    pub fn refactor(
        &mut self,
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicCholesky<I>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        self.state.check_plan(symbolic)?;
        validate_input(mat, symbolic)?;
        let n = self.n;
        if n == 0 {
            return Ok(());
        }

        let vals = mat.values();
        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let (mut y, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut local_a_scale, stack) =
            stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut flag, stack) = stack.make_with::<usize>(n, |_| NONE);
        let (mut reach_tmp, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut s_stack, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut col_cursor, _) = stack.make_with::<usize>(n, |j| symbolic.l_col_ptrs[j]);

        let is_complex = std::mem::size_of::<T>() != std::mem::size_of::<T::Real>();
        if is_complex {
            for k in 0..n {
                if k % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let b_slice =
                    &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];
                for entry in b_slice {
                    let row = entry.row.to_usize();
                    let v = gather_entry_value(vals, entry);
                    if row == k {
                        let re_abs = v.real().abs();
                        if re_abs > local_a_scale[k] {
                            local_a_scale[k] = re_abs;
                        }
                    } else {
                        let mag = v.abs();
                        if mag > local_a_scale[k] {
                            local_a_scale[k] = mag;
                        }
                        if mag > local_a_scale[row] {
                            local_a_scale[row] = mag;
                        }
                    }
                }
            }
        }

        let imag_scale = T::Real::from_usize(n.max(1).saturating_mul(16)).unwrap_or(T::Real::ONE);
        let eps_imag_scale = T::Real::EPSILON * imag_scale;

        self.state.valid = false;
        for k in 0..n {
            if k % 128 == 0 {
                exec.check_cancelled()?;
            }
            let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];
            let mut b_kk = T::ZERO;
            let mut saw_diag = false;
            for entry in b_slice {
                let row = entry.row.to_usize();
                let v = gather_entry_value(vals, entry);
                if row == k {
                    b_kk = v;
                    saw_diag = true;
                } else {
                    y[row] = v;
                }
            }
            if !saw_diag {
                return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
            }
            let b_re = b_kk.real();
            if b_re <= T::Real::ZERO {
                return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
            }
            if b_kk.imag() != T::Real::ZERO {
                let local_scale = local_a_scale[k].max(b_re);
                let imag_tol = eps_imag_scale * local_scale;
                if b_kk.imag().abs() > imag_tol {
                    return Err(SolveError::NotHermitian);
                }
            }

            let top = ereach_row(
                k,
                b_slice,
                symbolic.etree_raw(),
                &mut flag,
                &mut reach_tmp,
                &mut s_stack,
            );

            let mut d_k = b_re;
            for &j in &s_stack[top..n] {
                let yj = y[j];
                y[j] = T::ZERO;

                // Solve L_c[0..k, 0..k] * z = B[0..k, k]: `l_kj_conj = yj / l_diag[j]`,
                // so `l_kj = conj(yj) / l_diag[j]`, and update rows `(j, k)` of `y` using `-l_ij * l_kj_conj`!
                let dj = self.l_diag[j];
                let l_kj_conj = KernelScalar::div_fast(yj, T::from_real(dj));
                if !l_kj_conj.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                let neg_lkj_conj = -l_kj_conj;
                let col_end = col_cursor[j];
                for pos in symbolic.l_col_ptrs[j]..col_end {
                    let i = symbolic.l_row_indices[pos].to_usize();
                    y[i] =
                        gemmstone_core::Arithmetic::mul_add(self.l_values[pos], neg_lkj_conj, y[i]);
                }

                let l_kj = l_kj_conj.conj();
                self.l_values[col_end] = l_kj;
                col_cursor[j] = col_end + 1;

                d_k -= l_kj.abs_sq();
                if !d_k.is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }

            if d_k <= T::Real::ZERO {
                return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
            }
            let l_kk = d_k.sqrt();
            if !l_kk.is_finite() || l_kk == T::Real::ZERO {
                return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
            }
            self.l_diag[k] = l_kk;
        }

        debug_assert_eq!(&*col_cursor, &symbolic.l_col_ptrs[1..]);
        self.state.valid = true;
        Ok(())
    }

    /// False after a failed destructive update until a successful refactor.
    /// While invalid, factor slices are empty and solves return InvalidFactorization.
    pub fn is_valid(&self) -> bool {
        self.state.valid
    }

    /// Positive real diagonal entries of the Cholesky factor `L`.
    #[inline]
    pub fn l_diag(&self) -> &[T::Real] {
        if self.is_valid() { &self.l_diag } else { &[] }
    }

    /// Strict lower-triangular CSC nonzero values of `L`.
    #[inline]
    pub fn l_values(&self) -> &[T] {
        if self.is_valid() { &self.l_values } else { &[] }
    }

    /// Stage 4: Solve `A * X = B` in place across single or multiple right-hand side columns
    /// with **zero heap allocations**.
    pub fn solve_in_place(
        &self,
        symbolic: &SymbolicCholesky<I>,
        mut rhs: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.n;
        exec.check_cancelled()?;
        self.state.check(symbolic)?;
        let (m, nrhs) = rhs.shape();
        if m != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: (m, nrhs),
            });
        }
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        for j in 0..nrhs {
            for i in 0..n {
                if !rhs[(i, j)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        let perm = symbolic.perm();
        let l_ptrs = symbolic.l_col_ptrs();
        let l_rows = symbolic.l_row_indices();

        let blk = nrhs.min(16);
        if blk > 1 && stack.can_hold(StackReq::new_aligned::<T>(n * blk, LANE_ALIGN)) {
            let (mut work, _) = stack.make_aligned_with::<T>(n * blk, LANE_ALIGN, |_| T::ZERO);
            for col0 in (0..nrhs).step_by(blk) {
                exec.check_cancelled()?;
                let bcols = blk.min(nrhs - col0);
                for (k, &orig) in perm.iter().enumerate() {
                    let dst = &mut work[k * bcols..(k + 1) * bcols];
                    for c in 0..bcols {
                        dst[c] = rhs[(orig, col0 + c)];
                    }
                }
                // Forward solve: L * Z = P * B
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let dj_t = T::from_real(self.l_diag[j]);
                    let (head, tail) = work.split_at_mut((j + 1) * bcols);
                    let row_j = &mut head[j * bcols..(j + 1) * bcols];
                    for v in row_j.iter_mut() {
                        *v = gemmstone_core::checked_div_field(*v, dj_t)?;
                    }
                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        let neg_lij = -self.l_values[pos];
                        let off = (i - (j + 1)) * bcols;
                        let row_i = &mut tail[off..off + bcols];
                        for (dst, &zj) in row_i.iter_mut().zip(row_j.iter()) {
                            *dst = gemmstone_core::Arithmetic::mul_add(neg_lij, zj, *dst);
                        }
                    }
                }
                // Backward solve: L^H * U = Z
                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let dj_t = T::from_real(self.l_diag[j]);
                    let (head, tail) = work.split_at_mut((j + 1) * bcols);
                    let row_j = &mut head[j * bcols..(j + 1) * bcols];
                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        let neg_lij_conj = -self.l_values[pos].conj();
                        let off = (i - (j + 1)) * bcols;
                        let row_i = &tail[off..off + bcols];
                        for (dst, &ui) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = gemmstone_core::Arithmetic::mul_add(neg_lij_conj, ui, *dst);
                        }
                    }
                    for v in row_j.iter_mut() {
                        *v = gemmstone_core::checked_div_field(*v, dj_t)?;
                    }
                }
                for (k, &orig) in perm.iter().enumerate() {
                    let src = &work[k * bcols..(k + 1) * bcols];
                    for c in 0..bcols {
                        rhs[(orig, col0 + c)] = src[c];
                    }
                }
            }
            return Ok(());
        }

        let (mut work, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        for col in 0..nrhs {
            exec.check_cancelled()?;
            for (k, &orig) in perm.iter().enumerate() {
                work[k] = rhs[(orig, col)];
            }
            for j in 0..n {
                if j % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let zj = gemmstone_core::checked_div_field(work[j], T::from_real(self.l_diag[j]))?;
                work[j] = zj;
                if zj != T::ZERO {
                    let neg_zj = -zj;
                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        work[i] = gemmstone_core::Arithmetic::mul_add(
                            self.l_values[pos],
                            neg_zj,
                            work[i],
                        );
                    }
                }
            }
            for j in (0..n).rev() {
                if j % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let mut sum = work[j];
                for pos in l_ptrs[j]..l_ptrs[j + 1] {
                    let i = l_rows[pos].to_usize();
                    sum = gemmstone_core::Arithmetic::mul_add(
                        -self.l_values[pos].conj(),
                        work[i],
                        sum,
                    );
                }
                let uj = gemmstone_core::checked_div_field(sum, T::from_real(self.l_diag[j]))?;
                work[j] = uj;
            }
            for (k, &orig) in perm.iter().enumerate() {
                rhs[(orig, col)] = work[k];
            }
        }
        Ok(())
    }

    /// Single-vector solve `A * x = b` in place with **zero heap allocations**.
    #[inline]
    pub fn solve_vec_in_place(
        &self,
        symbolic: &SymbolicCholesky<I>,
        rhs: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.solve_in_place(symbolic, rhs.into_matrix(), exec, stack)
    }

    /// Solve `op(A) * X = B` in place across single or multiple right-hand side columns
    /// with **zero heap allocations**.
    ///
    /// Because `A = Aᴴ` is Hermitian, `ConjTrans::NoTrans` and `ConjTrans::ConjTrans`
    /// solve `A X = B` directly, while `ConjTrans::Trans` solves
    /// `Aᵀ X = conj(A) X = B ⇔ A conj(X) = conj(B)` via in-place conjugation.
    pub fn solve_with_trans_in_place(
        &self,
        symbolic: &SymbolicCholesky<I>,
        mut rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        match trans {
            ConjTrans::NoTrans | ConjTrans::ConjTrans => {
                self.solve_in_place(symbolic, rhs, exec, stack)
            }
            ConjTrans::Trans => {
                let n = self.n;
                exec.check_cancelled()?;
                self.state.check(symbolic)?;
                let (m, nrhs) = rhs.shape();
                if m != n {
                    return Err(SolveError::DimensionMismatch {
                        expected: (n, nrhs),
                        actual: (m, nrhs),
                    });
                }
                if n == 0 || nrhs == 0 {
                    return Ok(());
                }
                for j in 0..nrhs {
                    for i in 0..n {
                        if !rhs[(i, j)].is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                    }
                }
                for j in 0..nrhs {
                    for i in 0..n {
                        rhs[(i, j)] = rhs[(i, j)].conj();
                    }
                }
                let res = self.solve_in_place(symbolic, rhs.reborrow(), exec, stack);
                for j in 0..nrhs {
                    for i in 0..n {
                        rhs[(i, j)] = rhs[(i, j)].conj();
                    }
                }
                res
            }
        }
    }

    /// Estimate the 1-norm reciprocal condition number `rcond₁(A) ∈ [0, 1]`
    /// using Higham's Algorithm 4.1 (`<= 5` solves, **zero heap allocations**).
    pub fn estimate_rcond_1(
        &self,
        symbolic: &SymbolicCholesky<I>,
        a_norm_1: T::Real,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<T::Real, SolveError> {
        exec.check_cancelled()?;
        self.state.check(symbolic)?;
        gemmstone_core::rcond::estimate_rcond_1_with(
            self.n,
            a_norm_1,
            stack,
            |_trans, v, sub_stack| self.solve_vec_in_place(symbolic, v, exec, sub_stack),
        )
    }
}

impl<T: KernelScalar, I: SparseIndex> SparseLdlt<T, I> {
    /// Stage 2: Factorize `mat` into an owned [`SparseLdlt<T, I>`] (`P A Pᵀ = L D Lᴴ`),
    /// supporting both SPD/HPD and indefinite symmetric/Hermitian quasi-definite systems.
    pub fn factor(
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicCholesky<I>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        let mut ldlt = Self {
            state: FactorState {
                plan: Arc::clone(&symbolic.plan),
                valid: true,
            },
            n: symbolic.nrows(),
            d: vec![T::Real::ZERO; symbolic.nrows()],
            l_values: vec![T::ZERO; symbolic.l_nnz()],
            _marker: std::marker::PhantomData,
        };
        ldlt.refactor(mat, symbolic, exec, stack)?;
        Ok(ldlt)
    }

    /// Stage 3: Recompute numeric `L * D * L^H` factors in place for a matrix sharing
    /// `symbolic`'s sparsity pattern with **zero heap allocations**.
    pub fn refactor(
        &mut self,
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicCholesky<I>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        self.state.check_plan(symbolic)?;
        validate_input(mat, symbolic)?;
        let n = self.n;
        if n == 0 {
            return Ok(());
        }

        let vals = mat.values();
        let mut max_diag_abs = T::Real::ZERO;
        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
            let a = v.abs();
            if a > max_diag_abs {
                max_diag_abs = a;
            }
        }
        if max_diag_abs == T::Real::ZERO {
            return Err(SolveError::singular(symbolic.perm()[0]));
        }

        let (mut y, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut local_a_scale, stack) =
            stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut flag, stack) = stack.make_with::<usize>(n, |_| NONE);
        let (mut reach_tmp, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut s_stack, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut col_cursor, _) = stack.make_with::<usize>(n, |j| symbolic.l_col_ptrs[j]);

        let is_complex = std::mem::size_of::<T>() != std::mem::size_of::<T::Real>();
        if is_complex {
            for k in 0..n {
                if k % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let b_slice =
                    &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];
                for entry in b_slice {
                    let row = entry.row.to_usize();
                    let v = gather_entry_value(vals, entry);
                    if row == k {
                        let re_abs = v.real().abs();
                        if re_abs > local_a_scale[k] {
                            local_a_scale[k] = re_abs;
                        }
                    } else {
                        let mag = v.abs();
                        if mag > local_a_scale[k] {
                            local_a_scale[k] = mag;
                        }
                        if mag > local_a_scale[row] {
                            local_a_scale[row] = mag;
                        }
                    }
                }
            }
        }

        let imag_scale = T::Real::from_usize(n.max(1).saturating_mul(16)).unwrap_or(T::Real::ONE);
        let eps_imag_scale = T::Real::EPSILON * imag_scale;

        self.state.valid = false;
        for k in 0..n {
            if k % 128 == 0 {
                exec.check_cancelled()?;
            }
            let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];
            let mut b_kk = T::ZERO;
            for entry in b_slice {
                let row = entry.row.to_usize();
                let v = gather_entry_value(vals, entry);
                if row == k {
                    b_kk = v;
                } else {
                    y[row] = v;
                }
            }

            let top = ereach_row(
                k,
                b_slice,
                symbolic.etree_raw(),
                &mut flag,
                &mut reach_tmp,
                &mut s_stack,
            );

            let mut d_k = b_kk.real();
            let mut schur_scale = T::Real::ZERO;
            for &j in &s_stack[top..n] {
                // Solve unit-lower L[0..k, 0..k] * w = B[0..k, k] where w_j = D_j * conj(L_{k, j}).
                let wj = y[j];
                y[j] = T::ZERO;

                let neg_wj = -wj;
                let col_end = col_cursor[j];
                for pos in symbolic.l_col_ptrs[j]..col_end {
                    let i = symbolic.l_row_indices[pos].to_usize();
                    y[i] = gemmstone_core::Arithmetic::mul_add(self.l_values[pos], neg_wj, y[i]);
                }

                let dj = self.d[j];
                let l_kj = KernelScalar::div_fast(wj.conj(), T::from_real(dj));
                if !l_kj.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                self.l_values[col_end] = l_kj;
                col_cursor[j] = col_end + 1;

                // D_k -= L_{k, j} * D_j * conj(L_{k, j}) = Re(L_{k, j} * w_j).
                let upd_re = KernelScalar::mul_fast(l_kj, wj).real();
                let upd_abs = upd_re.abs();
                if upd_abs > schur_scale {
                    schur_scale = upd_abs;
                }
                d_k -= upd_re;
                if !d_k.is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }

            if b_kk.imag() != T::Real::ZERO {
                let local_scale = local_a_scale[k]
                    .max(schur_scale)
                    .max(d_k.abs())
                    .max(b_kk.real().abs());
                let imag_tol = eps_imag_scale * local_scale;
                if b_kk.imag().abs() > imag_tol {
                    return Err(SolveError::NotHermitian);
                }
            }

            if d_k == T::Real::ZERO {
                return Err(SolveError::singular(symbolic.perm()[k]));
            }
            self.d[k] = d_k;
        }

        debug_assert_eq!(&*col_cursor, &symbolic.l_col_ptrs[1..]);
        self.state.valid = true;
        Ok(())
    }

    /// False after a failed destructive update until a successful refactor.
    /// While invalid, factor slices are empty and solves return InvalidFactorization.
    pub fn is_valid(&self) -> bool {
        self.state.valid
    }

    /// Real diagonal pivots `D` of `P A Pᵀ = L D Lᴴ`.
    #[inline]
    pub fn d(&self) -> &[T::Real] {
        if self.is_valid() { &self.d } else { &[] }
    }

    /// Strict lower-triangular CSC nonzero values of unit-diagonal `L`.
    #[inline]
    pub fn l_values(&self) -> &[T] {
        if self.is_valid() { &self.l_values } else { &[] }
    }

    /// Matrix inertia `(num_positive, num_negative, num_zero)` from Sylvester's law of inertia.
    /// Counts are all zero when no valid pivots are available.
    pub fn inertia(&self) -> (usize, usize, usize) {
        let mut pos = 0usize;
        let mut neg = 0usize;
        let mut zero = 0usize;
        for &di in self.d() {
            if di > T::Real::ZERO {
                pos += 1;
            } else if di < T::Real::ZERO {
                neg += 1;
            } else {
                zero += 1;
            }
        }
        (pos, neg, zero)
    }

    /// Return `true` if all diagonal pivots `D_k > 0`.
    #[inline]
    pub fn is_positive_definite(&self) -> bool {
        self.is_valid() && self.d.iter().all(|&di| di > T::Real::ZERO)
    }

    /// Stage 4: Solve `A * X = B` in place across single or multiple right-hand side columns
    /// with **zero heap allocations**.
    pub fn solve_in_place(
        &self,
        symbolic: &SymbolicCholesky<I>,
        mut rhs: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.n;
        exec.check_cancelled()?;
        self.state.check(symbolic)?;
        let (m, nrhs) = rhs.shape();
        if m != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: (m, nrhs),
            });
        }
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        for j in 0..nrhs {
            for i in 0..n {
                if !rhs[(i, j)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        let perm = symbolic.perm();
        let l_ptrs = symbolic.l_col_ptrs();
        let l_rows = symbolic.l_row_indices();

        let blk = nrhs.min(16);
        if blk > 1 && stack.can_hold(StackReq::new_aligned::<T>(n * blk, LANE_ALIGN)) {
            let (mut work, _) = stack.make_aligned_with::<T>(n * blk, LANE_ALIGN, |_| T::ZERO);
            for col0 in (0..nrhs).step_by(blk) {
                exec.check_cancelled()?;
                let bcols = blk.min(nrhs - col0);
                for (k, &orig) in perm.iter().enumerate() {
                    let dst = &mut work[k * bcols..(k + 1) * bcols];
                    for c in 0..bcols {
                        dst[c] = rhs[(orig, col0 + c)];
                    }
                }
                // 1. Unit-lower forward solve: L * Z = P * B
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let (head, tail) = work.split_at_mut((j + 1) * bcols);
                    let row_j = &head[j * bcols..(j + 1) * bcols];
                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        let neg_lij = -self.l_values[pos];
                        let off = (i - (j + 1)) * bcols;
                        let row_i = &mut tail[off..off + bcols];
                        for (dst, &zj) in row_i.iter_mut().zip(row_j.iter()) {
                            *dst = gemmstone_core::Arithmetic::mul_add(neg_lij, zj, *dst);
                        }
                    }
                }
                // 2. Diagonal solve: D * Y = Z
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let dj_t = T::from_real(self.d[j]);
                    for v in &mut work[j * bcols..(j + 1) * bcols] {
                        *v = gemmstone_core::checked_div_field(*v, dj_t)?;
                    }
                }
                // 3. Unit-upper backward solve: L^H * U = Y
                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let (head, tail) = work.split_at_mut((j + 1) * bcols);
                    let row_j = &mut head[j * bcols..(j + 1) * bcols];
                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        let neg_lij_conj = -self.l_values[pos].conj();
                        let off = (i - (j + 1)) * bcols;
                        let row_i = &tail[off..off + bcols];
                        for (dst, &ui) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = gemmstone_core::Arithmetic::mul_add(neg_lij_conj, ui, *dst);
                            if !dst.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }
                        }
                    }
                }
                for (k, &orig) in perm.iter().enumerate() {
                    let src = &work[k * bcols..(k + 1) * bcols];
                    for c in 0..bcols {
                        rhs[(orig, col0 + c)] = src[c];
                    }
                }
            }
            return Ok(());
        }

        let (mut work, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        for col in 0..nrhs {
            exec.check_cancelled()?;
            for (k, &orig) in perm.iter().enumerate() {
                work[k] = rhs[(orig, col)];
            }
            for j in 0..n {
                if j % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let zj = work[j];
                if zj != T::ZERO {
                    let neg_zj = -zj;
                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        work[i] = gemmstone_core::Arithmetic::mul_add(
                            self.l_values[pos],
                            neg_zj,
                            work[i],
                        );
                    }
                }
            }
            for j in 0..n {
                if j % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let yj = gemmstone_core::checked_div_field(work[j], T::from_real(self.d[j]))?;
                work[j] = yj;
            }
            for j in (0..n).rev() {
                if j % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let mut sum = work[j];
                for pos in l_ptrs[j]..l_ptrs[j + 1] {
                    let i = l_rows[pos].to_usize();
                    sum = gemmstone_core::Arithmetic::mul_add(
                        -self.l_values[pos].conj(),
                        work[i],
                        sum,
                    );
                }
                if !sum.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                work[j] = sum;
            }
            for (k, &orig) in perm.iter().enumerate() {
                rhs[(orig, col)] = work[k];
            }
        }
        Ok(())
    }

    /// Single-vector solve `A * x = b` in place with **zero heap allocations**.
    #[inline]
    pub fn solve_vec_in_place(
        &self,
        symbolic: &SymbolicCholesky<I>,
        rhs: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.solve_in_place(symbolic, rhs.into_matrix(), exec, stack)
    }

    /// Solve `op(A) * X = B` in place across single or multiple right-hand side columns
    /// with **zero heap allocations**.
    ///
    /// Because `A = Aᴴ` is Hermitian, `ConjTrans::NoTrans` and `ConjTrans::ConjTrans`
    /// solve `A X = B` directly, while `ConjTrans::Trans` solves
    /// `Aᵀ X = conj(A) X = B ⇔ A conj(X) = conj(B)` via in-place conjugation.
    pub fn solve_with_trans_in_place(
        &self,
        symbolic: &SymbolicCholesky<I>,
        mut rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        match trans {
            ConjTrans::NoTrans | ConjTrans::ConjTrans => {
                self.solve_in_place(symbolic, rhs, exec, stack)
            }
            ConjTrans::Trans => {
                let n = self.n;
                exec.check_cancelled()?;
                self.state.check(symbolic)?;
                let (m, nrhs) = rhs.shape();
                if m != n {
                    return Err(SolveError::DimensionMismatch {
                        expected: (n, nrhs),
                        actual: (m, nrhs),
                    });
                }
                if n == 0 || nrhs == 0 {
                    return Ok(());
                }
                for j in 0..nrhs {
                    for i in 0..n {
                        if !rhs[(i, j)].is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                    }
                }
                for j in 0..nrhs {
                    for i in 0..n {
                        rhs[(i, j)] = rhs[(i, j)].conj();
                    }
                }
                let res = self.solve_in_place(symbolic, rhs.reborrow(), exec, stack);
                for j in 0..nrhs {
                    for i in 0..n {
                        rhs[(i, j)] = rhs[(i, j)].conj();
                    }
                }
                res
            }
        }
    }

    /// Estimate the 1-norm reciprocal condition number `rcond₁(A) ∈ [0, 1]`
    /// using Higham's Algorithm 4.1 (`<= 5` solves, **zero heap allocations**).
    pub fn estimate_rcond_1(
        &self,
        symbolic: &SymbolicCholesky<I>,
        a_norm_1: T::Real,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<T::Real, SolveError> {
        exec.check_cancelled()?;
        self.state.check(symbolic)?;
        gemmstone_core::rcond::estimate_rcond_1_with(
            self.n,
            a_norm_1,
            stack,
            |_trans, v, sub_stack| self.solve_vec_in_place(symbolic, v, exec, sub_stack),
        )
    }
}

fn validate_input<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    symbolic: &SymbolicCholesky<I>,
) -> Result<(), SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }
    if mat.nrows() != symbolic.nrows() {
        return Err(SolveError::DimensionMismatch {
            expected: (symbolic.nrows(), symbolic.nrows()),
            actual: mat.shape(),
        });
    }
    if mat.major() != symbolic.major()
        || mat.nnz() != symbolic.nnz()
        || mat.pattern_hash() != symbolic.pattern_hash()
    {
        return Err(SolveError::SymbolicMismatch);
    }
    // A single stored triangle is sufficient. When both entries exist, check
    // Hermitian mirror agreement (allowing small floating-point stamping rounding
    // up to `64 * EPSILON * (|a| + |b|)`) before touching the previous factors.
    let values = mat.values();
    let tol_scale = T::Real::EPSILON * T::Real::from_f64(64.0);
    let quarter = T::Real::from_f64(0.25);
    let overflow_guard = T::Real::MAX * quarter;
    for &(upper, lower) in symbolic.mirrors.iter() {
        let a = values[upper];
        let b = values[lower].conj();
        if !a.is_finite() || !b.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if a != b {
            let a_abs = a.abs();
            let b_abs = b.abs();
            let exceeds = if a_abs > overflow_guard || b_abs > overflow_guard {
                let diff_q = (a.scale(quarter) - b.scale(quarter)).abs();
                let mag_q = a_abs * quarter + b_abs * quarter;
                !diff_q.is_finite() || diff_q > tol_scale * mag_q
            } else {
                let diff = (a - b).abs();
                let mag = a_abs + b_abs;
                !diff.is_finite() || diff > tol_scale * mag
            };
            if exceeds {
                return Err(SolveError::NotHermitian);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Coo;
    use gemmstone_core::MemBuffer;

    #[test]
    fn cholesky_and_ldlt_reject_silent_solution_underflow_with_out_of_range() {
        // A = diag(1e200, 1.0), b = [1e-200, 1.0] -> true x[0] = 1e-400 underflows to 0.0.
        let mut coo = Coo::<f64>::new(2, 2);
        coo.push(0, 0, 1e200);
        coo.push(1, 1, 1.0);
        let mat = coo.compile_csc().unwrap().0;
        let sym = SymbolicCholesky::from_matrix(mat.as_view()).unwrap();

        let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
        let chol = SparseCholesky::<f64>::factor(
            mat.as_view(),
            &sym,
            Executor::Seq,
            MemStack::new(&mut fbuf),
        )
        .unwrap();

        let mut sbuf = MemBuffer::new(sym.solve_scratch_req::<f64>(1, Executor::Seq));
        let mut rhs1 = [1e-200_f64, 1.0];
        assert_eq!(
            chol.solve_vec_in_place(
                &sym,
                VectorViewMut::from_slice(&mut rhs1),
                Executor::Seq,
                MemStack::new(&mut sbuf),
            ),
            Err(SolveError::OutOfRange)
        );

        let ldlt =
            SparseLdlt::<f64>::factor(mat.as_view(), &sym, Executor::Seq, MemStack::new(&mut fbuf))
                .unwrap();
        let mut rhs2 = [1e-200_f64, 1.0];
        assert_eq!(
            ldlt.solve_vec_in_place(
                &sym,
                VectorViewMut::from_slice(&mut rhs2),
                Executor::Seq,
                MemStack::new(&mut sbuf),
            ),
            Err(SolveError::OutOfRange)
        );
    }
}
