//! Stages 2–4 (`factor`, zero-allocation `refactor`, and single/multi-RHS `solve_in_place`)
//! for [`SparseCholesky`] (`P A Pᵀ = L Lᴴ`) and [`SparseLdlt`] (`P A Pᵀ = L D Lᴴ`).
use crate::cholesky::symbolic::{
    EtreeTask, NONE, PermutedUpperEntry, SymbolicCholesky, ereach_row, ereach_row_shifted,
};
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

/// Dynamic sparse symmetric/Hermitian Bunch–Kaufman `P A Pᵀ = L D Lᴴ` factor with
/// `1 × 1` and `2 × 2` Hermitian diagonal blocks, used automatically by [`SparseLdlt`]
/// whenever a zero or numerically unstable `1 × 1` pivot is encountered.
#[derive(Clone, Debug)]
struct DynamicBkFactor<T: KernelScalar> {
    perm: Vec<usize>,
    l_col_ptrs: Vec<usize>,
    l_row_indices: Vec<usize>,
    l_values: Vec<T>,
    d: Vec<T::Real>,
    d_off: Vec<T>,
    pivot_size: Vec<u8>,
    num_2x2: usize,
}

/// Direct sparse symmetric/Hermitian `P A Pᵀ = L D Lᴴ` factorization with unit
/// lower-triangular `L` and block-diagonal `D` (`1 × 1` real and `2 × 2` Hermitian blocks).
///
/// ## Static Fast Path vs. Dynamic `2 × 2` Bunch–Kaufman Pivoting
/// - On SPD/HPD, quasi-definite, and saddle-point systems whose static elimination produces
///   well-conditioned `1 × 1` pivots, `SparseLdlt` runs on the static [`SymbolicCholesky`]
///   CSC structure with **zero heap allocations** in `refactor` and `solve_in_place`.
/// - When a zero or numerically unstable `1 × 1` pivot is encountered (such as general
///   indefinite systems, `[[0, 1], [1, 0]]`, or KKT saddle-point systems with singular/zero
///   primal blocks), `SparseLdlt` automatically falls back to sparse threshold Bunch–Kaufman
///   pivoting with `1 × 1` and `2 × 2` Hermitian diagonal blocks, exact inertia reporting,
///   and zero-allocation `solve_in_place`.
#[derive(Clone, Debug)]
pub struct SparseLdlt<T: KernelScalar, I: SparseIndex = usize> {
    state: FactorState,
    n: usize,
    d: Vec<T::Real>,
    l_values: Vec<T>,
    bk: Option<DynamicBkFactor<T>>,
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

        let is_complex = !T::IS_REAL;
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

        if exec.lanes() > 1 && symbolic.etree_plan.has_parallelism() {
            factor_chol_node(
                0,
                0,
                vals,
                symbolic,
                &local_a_scale,
                eps_imag_scale,
                &mut self.l_diag,
                &mut self.l_values,
                &mut y,
                &mut flag,
                &mut reach_tmp,
                &mut s_stack,
                &mut col_cursor,
                exec,
            )?;
        } else {
            factor_chol_range(
                0,
                n,
                0,
                vals,
                symbolic,
                &local_a_scale,
                eps_imag_scale,
                &mut self.l_diag,
                &mut self.l_values,
                &mut y,
                &mut flag,
                &mut reach_tmp,
                &mut s_stack,
                &mut col_cursor,
                exec,
            )?;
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

        // Parallelize multi-RHS column batches across lanes when scratch permits.
        if nrhs >= 2
            && exec.lanes() > 1
            && stack.can_hold(StackReq::new_aligned::<T>(n.saturating_mul(2), LANE_ALIGN))
        {
            let mid = nrhs / 2;
            if let Ok((left_rhs, right_rhs)) = rhs.reborrow().split_at_columns(mid) {
                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| self.solve_in_place(symbolic, left_rhs, el, sl),
                    |er, sr| self.solve_in_place(symbolic, right_rhs, er, sr),
                );
                res_l?;
                res_r?;
                return Ok(());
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
            bk: None,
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

        let is_complex = !T::IS_REAL;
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
        let tiny_pivot_tol = T::Real::EPSILON * T::Real::from_f64(1e4);

        self.state.valid = false;
        self.bk = None;
        let mut needs_bk = false;

        'static_path: for k in 0..n {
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
                    needs_bk = true;
                    break 'static_path;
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
                    needs_bk = true;
                    break 'static_path;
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

            let has_lower_coupling = symbolic.l_col_ptrs[k + 1] > symbolic.l_col_ptrs[k];
            let unstable_1x1 = d_k == T::Real::ZERO
                || (has_lower_coupling
                    && d_k.abs() <= tiny_pivot_tol * schur_scale.max(max_diag_abs));
            if unstable_1x1 {
                needs_bk = true;
                break 'static_path;
            }
            self.d[k] = d_k;
        }

        if needs_bk {
            let bk = factor_sparse_bunch_kaufman(vals, symbolic, eps_imag_scale, exec)?;
            self.bk = Some(bk);
            self.state.valid = true;
            return Ok(());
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

    /// Returns `true` if the current factorization used `2 × 2` Bunch–Kaufman pivots.
    #[inline]
    pub fn has_2x2_pivots(&self) -> bool {
        self.is_valid() && self.bk.as_ref().is_some_and(|bk| bk.num_2x2 > 0)
    }

    /// Number of `2 × 2` Hermitian diagonal pivot blocks in the current factorization.
    #[inline]
    pub fn num_2x2_pivots(&self) -> usize {
        if !self.is_valid() {
            return 0;
        }
        self.bk.as_ref().map_or(0, |bk| bk.num_2x2)
    }

    /// Real diagonal pivots `D` of `P A Pᵀ = L D Lᴴ`.
    #[inline]
    pub fn d(&self) -> &[T::Real] {
        if !self.is_valid() {
            return &[];
        }
        match &self.bk {
            Some(bk) => &bk.d,
            None => &self.d,
        }
    }

    /// Strict lower-triangular CSC nonzero values of unit-diagonal `L`.
    #[inline]
    pub fn l_values(&self) -> &[T] {
        if !self.is_valid() {
            return &[];
        }
        match &self.bk {
            Some(bk) => &bk.l_values,
            None => &self.l_values,
        }
    }

    /// Matrix inertia `(num_positive, num_negative, num_zero)` from Sylvester's law of inertia,
    /// accounting for both `1 × 1` and `2 × 2` Hermitian diagonal blocks.
    /// Counts are all zero when no valid pivots are available.
    pub fn inertia(&self) -> (usize, usize, usize) {
        if !self.is_valid() {
            return (0, 0, 0);
        }

        let mut pos = 0usize;
        let mut neg = 0usize;
        let mut zero = 0usize;

        if let Some(bk) = &self.bk {
            let mut k = 0usize;
            while k < self.n {
                if bk.pivot_size[k] == 2 {
                    let d0 = bk.d[k];
                    let d1 = bk.d[k + 1];
                    let e = bk.d_off[k];
                    let scale = d0.abs().max(d1.abs()).max(e.abs());
                    if scale == T::Real::ZERO {
                        zero += 2;
                    } else {
                        let inv = KernelScalar::div_fast(T::Real::ONE, scale);
                        let a = d0 * inv;
                        let b = d1 * inv;
                        let es = e.scale(inv);
                        let det = a * b - es.abs_sq();
                        let tr = a + b;
                        if det < T::Real::ZERO {
                            pos += 1;
                            neg += 1;
                        } else if det > T::Real::ZERO {
                            if tr > T::Real::ZERO {
                                pos += 2;
                            } else {
                                neg += 2;
                            }
                        } else {
                            zero += 1;
                            if tr > T::Real::ZERO {
                                pos += 1;
                            } else if tr < T::Real::ZERO {
                                neg += 1;
                            } else {
                                zero += 1;
                            }
                        }
                    }
                    k += 2;
                } else {
                    let di = bk.d[k];
                    if di > T::Real::ZERO {
                        pos += 1;
                    } else if di < T::Real::ZERO {
                        neg += 1;
                    } else {
                        zero += 1;
                    }
                    k += 1;
                }
            }
            return (pos, neg, zero);
        }

        for &di in &self.d {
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

    /// Return `true` if all eigenvalues of `D` are strictly positive.
    #[inline]
    pub fn is_positive_definite(&self) -> bool {
        self.is_valid() && self.inertia() == (self.n, 0, 0)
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

        if let Some(bk) = &self.bk {
            return solve_bk_in_place(bk, n, rhs, exec, stack);
        }

        // Parallelize multi-RHS column batches across lanes when scratch permits.
        if nrhs >= 2
            && exec.lanes() > 1
            && stack.can_hold(StackReq::new_aligned::<T>(n.saturating_mul(2), LANE_ALIGN))
        {
            let mid = nrhs / 2;
            if let Ok((left_rhs, right_rhs)) = rhs.reborrow().split_at_columns(mid) {
                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| self.solve_in_place(symbolic, left_rhs, el, sl),
                    |er, sr| self.solve_in_place(symbolic, right_rhs, er, sr),
                );
                res_l?;
                res_r?;
                return Ok(());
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

/// Solve a `2 × 2` Hermitian block `[[d0, conj(e)], [e, d1]] [y0, y1]^T = [z0, z1]^T`
/// with scaling to avoid intermediate overflow.
#[inline]
fn solve_2x2_hermitian_block<T: KernelScalar>(
    d0: T::Real,
    d1: T::Real,
    e: T,
    z0: T,
    z1: T,
) -> Result<(T, T), SolveError> {
    let scale = d0.abs().max(d1.abs()).max(e.abs());
    if scale == T::Real::ZERO {
        return Err(SolveError::singular(0));
    }

    let inv_s = KernelScalar::div_fast(T::Real::ONE, scale);
    let a = d0 * inv_s;
    let b = d1 * inv_s;
    let es = e.scale(inv_s);
    let det = a * b - es.abs_sq();
    if det == T::Real::ZERO || !det.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    let num0 = Arithmetic::mul_add(-es.conj(), z1, z0.scale(b));
    let num1 = Arithmetic::mul_add(-es, z0, z1.scale(a));
    let det_t = T::from_real(det);
    let scale_t = T::from_real(scale);

    let y0 = gemmstone_core::checked_div_field(
        gemmstone_core::checked_div_field(num0, det_t)?,
        scale_t,
    )?;
    let y1 = gemmstone_core::checked_div_field(
        gemmstone_core::checked_div_field(num1, det_t)?,
        scale_t,
    )?;

    Ok((y0, y1))
}

fn solve_bk_in_place<T: KernelScalar>(
    bk: &DynamicBkFactor<T>,
    n: usize,
    mut rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let nrhs = rhs.ncols();
    let (mut work, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

    for col in 0..nrhs {
        exec.check_cancelled()?;
        for (k, &orig) in bk.perm.iter().enumerate() {
            work[k] = rhs[(orig, col)];
        }

        // 1. Forward solve: unit-lower L * Z = P * b.
        for j in 0..n {
            if j % 128 == 0 {
                exec.check_cancelled()?;
            }
            let zj = work[j];
            if zj != T::ZERO {
                let neg_zj = -zj;
                for pos in bk.l_col_ptrs[j]..bk.l_col_ptrs[j + 1] {
                    let i = bk.l_row_indices[pos];
                    work[i] = Arithmetic::mul_add(bk.l_values[pos], neg_zj, work[i]);
                }
            }
        }

        // 2. Block-diagonal solve: D * Y = Z (1x1 and 2x2 Hermitian blocks).
        let mut j = 0usize;
        while j < n {
            if j.is_multiple_of(128) {
                exec.check_cancelled()?;
            }
            if bk.pivot_size[j] == 2 {
                let (y0, y1) = solve_2x2_hermitian_block(
                    bk.d[j],
                    bk.d[j + 1],
                    bk.d_off[j],
                    work[j],
                    work[j + 1],
                )?;
                work[j] = y0;
                work[j + 1] = y1;
                j += 2;
            } else {
                work[j] = gemmstone_core::checked_div_field(work[j], T::from_real(bk.d[j]))?;
                j += 1;
            }
        }

        // 3. Backward solve: unit-upper L^H * U = Y.
        for j in (0..n).rev() {
            if j % 128 == 0 {
                exec.check_cancelled()?;
            }
            let mut sum = work[j];
            for pos in bk.l_col_ptrs[j]..bk.l_col_ptrs[j + 1] {
                let i = bk.l_row_indices[pos];
                sum = Arithmetic::mul_add(-bk.l_values[pos].conj(), work[i], sum);
            }
            if !sum.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            work[j] = sum;
        }

        for (k, &orig) in bk.perm.iter().enumerate() {
            rhs[(orig, col)] = work[k];
        }
    }

    Ok(())
}

/// Sparse symmetric/Hermitian threshold Bunch–Kaufman factorization `P A Pᵀ = L D Lᴴ`
/// starting from `symbolic`'s fill-reducing ordering.
fn factor_sparse_bunch_kaufman<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    eps_imag_scale: T::Real,
    exec: Executor<'_>,
) -> Result<DynamicBkFactor<T>, SolveError> {
    let n = symbolic.nrows();
    let sym_perm = symbolic.perm();

    let mut diag = vec![T::Real::ZERO; n];
    let mut diag_imag = vec![T::Real::ZERO; n];
    let mut local_scale = vec![T::Real::ZERO; n];
    let mut adj: Vec<Vec<(usize, T)>> = vec![Vec::new(); n];

    // Scatter upper-triangle entries of B = P_sym A P_sym^T into full symmetric active adjacency.
    for col in 0..n {
        if col % 128 == 0 {
            exec.check_cancelled()?;
        }
        let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]];
        for entry in b_slice {
            let row = entry.row.to_usize();
            let v = gather_entry_value(vals, entry);
            if row == col {
                diag[col] = v.real();
                diag_imag[col] = v.imag();
                local_scale[col] = local_scale[col].max(v.real().abs());
            } else {
                // B[row, col] = v (row < col) => A[col, row] = conj(v), A[row, col] = v.
                let mag = v.abs();
                local_scale[row] = local_scale[row].max(mag);
                local_scale[col] = local_scale[col].max(mag);
                if v != T::ZERO {
                    adj[row].push((col, v.conj()));
                    adj[col].push((row, v));
                }
            }
        }
    }

    for k in 0..n {
        if diag_imag[k] != T::Real::ZERO {
            let imag_tol = eps_imag_scale * local_scale[k].max(diag[k].abs());
            if diag_imag[k].abs() > imag_tol {
                return Err(SolveError::NotHermitian);
            }
        }
    }

    // Logical elimination order over initial AMD vertex IDs `0..n`.
    let mut order: Vec<usize> = (0..n).collect();
    let mut inv_order: Vec<usize> = (0..n).collect();
    let mut eliminated = vec![false; n];
    let mut mark = vec![NONE; n];

    let mut raw_l: Vec<Vec<(usize, T)>> = vec![Vec::new(); n];
    let mut d = vec![T::Real::ZERO; n];
    let mut d_off = vec![T::ZERO; n];
    let mut pivot_size = vec![1u8; n];
    let mut num_2x2 = 0usize;

    // Sparse threshold parameter u ∈ (0, 1): preserves fill-reducing ordering when diagonals
    // are reasonable while guaranteeing |det| > (1 - u^2) * omega_1^2 for every 2x2 pivot.
    let u_thresh = T::Real::from_f64(0.01);
    let mut k = 0usize;

    while k < n {
        if k.is_multiple_of(64) {
            exec.check_cancelled()?;
        }

        let u = order[k];
        adj[u].retain(|&(v, val)| !eliminated[v] && val != T::ZERO);

        let mut omega1 = T::Real::ZERO;
        let mut r_vert = NONE;
        for &(v, val) in &adj[u] {
            let a = val.abs();
            if a > omega1 {
                omega1 = a;
                r_vert = v;
            }
        }

        let d_u = diag[u];
        if d_u == T::Real::ZERO && omega1 == T::Real::ZERO {
            return Err(SolveError::singular(sym_perm[u]));
        }

        let mut use_2x2 = false;
        let mut piv_u = u;
        let mut piv_w = NONE;

        if omega1 > T::Real::ZERO && d_u.abs() < u_thresh * omega1 {
            adj[r_vert].retain(|&(v, val)| !eliminated[v] && val != T::ZERO);
            let mut omega_r = T::Real::ZERO;
            for &(_, val) in &adj[r_vert] {
                let a = val.abs();
                if a > omega_r {
                    omega_r = a;
                }
            }

            let d_r = diag[r_vert];
            if d_u.abs() * omega_r >= u_thresh * omega1 * omega1 {
                // Accept 1x1 pivot at `u`.
            } else if d_r.abs() >= u_thresh * omega_r {
                // Swap step `k` with vertex `r_vert` and accept 1x1 pivot at `r_vert`.
                let pos_r = inv_order[r_vert];
                order.swap(k, pos_r);
                inv_order[order[k]] = k;
                inv_order[order[pos_r]] = pos_r;
                piv_u = r_vert;
            } else {
                // Accept 2x2 pivot `(u, r_vert)` at steps `(k, k + 1)`.
                let pos_r = inv_order[r_vert];
                order.swap(k + 1, pos_r);
                inv_order[order[k + 1]] = k + 1;
                inv_order[order[pos_r]] = pos_r;
                piv_u = u;
                piv_w = r_vert;
                use_2x2 = true;
            }
        }

        if !use_2x2 {
            // 1x1 elimination of `piv_u`.
            eliminated[piv_u] = true;
            let du = diag[piv_u];
            if du == T::Real::ZERO || !du.is_finite() {
                return Err(SolveError::singular(sym_perm[piv_u]));
            }
            d[k] = du;
            pivot_size[k] = 1;

            let col_entries = std::mem::take(&mut adj[piv_u]);
            let mut front: Vec<(usize, T, T)> = Vec::with_capacity(col_entries.len());
            let du_t = T::from_real(du);

            for (v, a_vu) in col_entries {
                if eliminated[v] || a_vu == T::ZERO {
                    continue;
                }
                let l_vu = KernelScalar::div_fast(a_vu, du_t);
                if !l_vu.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                raw_l[k].push((v, l_vu));
                front.push((v, a_vu, l_vu));
            }

            // Rank-1 Hermitian Schur update: A[vi, vj] -= l_vi * conj(a_vj).
            for &(vi, a_vi, l_vi) in &front {
                diag[vi] -= KernelScalar::mul_fast(l_vi, a_vi.conj()).real();
                if !diag[vi].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
            for (j_idx, &(vj, a_vj, _)) in front.iter().enumerate() {
                let adj_vj = &mut adj[vj];
                adj_vj.retain(|&(v, _)| !eliminated[v]);
                for (slot, &(v, _)) in adj_vj.iter().enumerate() {
                    mark[v] = slot;
                }

                let neg_a_vj_conj = -a_vj.conj();
                for (i_idx, &(vi, _, l_vi)) in front.iter().enumerate() {
                    if i_idx == j_idx {
                        continue;
                    }
                    let delta = KernelScalar::mul_fast(l_vi, neg_a_vj_conj);
                    let slot = mark[vi];
                    if slot != NONE {
                        adj_vj[slot].1 += delta;
                    } else if delta != T::ZERO {
                        mark[vi] = adj_vj.len();
                        adj_vj.push((vi, delta));
                    }
                }

                for &(v, _) in adj_vj.iter() {
                    mark[v] = NONE;
                }
            }

            k += 1;
        } else {
            // 2x2 Hermitian elimination of `(piv_u, piv_w)` at steps `(k, k + 1)`.
            eliminated[piv_u] = true;
            eliminated[piv_w] = true;

            let d0 = diag[piv_u];
            let d1 = diag[piv_w];
            let mut e_wu = T::ZERO;
            let col_u = std::mem::take(&mut adj[piv_u]);
            let col_w = std::mem::take(&mut adj[piv_w]);

            for &(v, val) in &col_u {
                if v == piv_w {
                    e_wu = val;
                    break;
                }
            }

            let scale = d0.abs().max(d1.abs()).max(e_wu.abs());
            if scale == T::Real::ZERO {
                return Err(SolveError::singular(sym_perm[piv_u]));
            }
            let inv_s = KernelScalar::div_fast(T::Real::ONE, scale);
            let a_s = d0 * inv_s;
            let b_s = d1 * inv_s;
            let e_s = e_wu.scale(inv_s);
            let det_s = a_s * b_s - e_s.abs_sq();
            if det_s == T::Real::ZERO || !det_s.is_finite() {
                return Err(SolveError::singular(sym_perm[piv_u]));
            }

            d[k] = d0;
            d[k + 1] = d1;
            d_off[k] = e_wu;
            pivot_size[k] = 2;
            pivot_size[k + 1] = 0;
            num_2x2 += 1;

            // Collect union of active neighbors of `piv_u` and `piv_w` with (a_v_u, a_v_w).
            let mut union_front: Vec<(usize, T, T, T, T)> =
                Vec::with_capacity(col_u.len() + col_w.len());
            for (v, val) in col_u {
                if eliminated[v] || val == T::ZERO {
                    continue;
                }
                mark[v] = union_front.len();
                union_front.push((v, val, T::ZERO, T::ZERO, T::ZERO));
            }
            for (v, val) in col_w {
                if eliminated[v] || val == T::ZERO {
                    continue;
                }
                let slot = mark[v];
                if slot != NONE {
                    union_front[slot].2 = val;
                } else {
                    mark[v] = union_front.len();
                    union_front.push((v, T::ZERO, val, T::ZERO, T::ZERO));
                }
            }
            for &(v, _, _, _, _) in &union_front {
                mark[v] = NONE;
            }

            // Compute [L_{v, k}, L_{v, k+1}] = [a_vu, a_vw] * D^{-1}:
            // L_{v, k}   = (b_s * a_vu - e_s * a_vw) / (scale * det_s)
            // L_{v, k+1} = (-conj(e_s) * a_vu + a_s * a_vw) / (scale * det_s)
            let det_t = T::from_real(det_s);
            let scale_t = T::from_real(scale);
            for &mut (v, a_vu, a_vw, ref mut l0, ref mut l1) in &mut union_front {
                let num0 = Arithmetic::mul_add(-e_s, a_vw, a_vu.scale(b_s));
                let num1 = Arithmetic::mul_add(-e_s.conj(), a_vu, a_vw.scale(a_s));
                *l0 = KernelScalar::div_fast(KernelScalar::div_fast(num0, det_t), scale_t);
                *l1 = KernelScalar::div_fast(KernelScalar::div_fast(num1, det_t), scale_t);
                if !l0.is_finite() || !l1.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                if *l0 != T::ZERO {
                    raw_l[k].push((v, *l0));
                }
                if *l1 != T::ZERO {
                    raw_l[k + 1].push((v, *l1));
                }
            }

            // Rank-2 Hermitian Schur update: A[vi, vj] -= a_vi_u * conj(l_vj_0) + a_vi_w * conj(l_vj_1).
            for &(vi, a_vi_u, a_vi_w, l_vi_0, l_vi_1) in &union_front {
                let upd = KernelScalar::mul_fast(a_vi_u, l_vi_0.conj()).real()
                    + KernelScalar::mul_fast(a_vi_w, l_vi_1.conj()).real();
                diag[vi] -= upd;
                if !diag[vi].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
            for (j_idx, &(vj, _, _, l_vj_0, l_vj_1)) in union_front.iter().enumerate() {
                let adj_vj = &mut adj[vj];
                adj_vj.retain(|&(v, _)| !eliminated[v]);
                for (slot, &(v, _)) in adj_vj.iter().enumerate() {
                    mark[v] = slot;
                }

                let neg_l0_c = -l_vj_0.conj();
                let neg_l1_c = -l_vj_1.conj();
                for (i_idx, &(vi, a_vi_u, a_vi_w, _, _)) in union_front.iter().enumerate() {
                    if i_idx == j_idx {
                        continue;
                    }
                    let delta = Arithmetic::mul_add(
                        a_vi_u,
                        neg_l0_c,
                        KernelScalar::mul_fast(a_vi_w, neg_l1_c),
                    );
                    let slot = mark[vi];
                    if slot != NONE {
                        adj_vj[slot].1 += delta;
                    } else if delta != T::ZERO {
                        mark[vi] = adj_vj.len();
                        adj_vj.push((vi, delta));
                    }
                }

                for &(v, _) in adj_vj.iter() {
                    mark[v] = NONE;
                }
            }

            k += 2;
        }
    }

    // Assemble final permuted CSC factor L in finalized elimination coordinates.
    let mut total_perm = Vec::with_capacity(n);
    for &v in &order {
        total_perm.push(sym_perm[v]);
    }

    let mut l_col_ptrs = Vec::with_capacity(n + 1);
    let mut l_row_indices = Vec::new();
    let mut l_values = Vec::new();
    l_col_ptrs.push(0usize);

    for col_entries in &mut raw_l {
        for (v, _) in col_entries.iter_mut() {
            *v = inv_order[*v];
        }
        col_entries.sort_unstable_by_key(|&(row, _)| row);
        for &(row, val) in col_entries.iter() {
            l_row_indices.push(row);
            l_values.push(val);
        }
        l_col_ptrs.push(l_values.len());
    }

    Ok(DynamicBkFactor {
        perm: total_perm,
        l_col_ptrs,
        l_row_indices,
        l_values,
        d,
        d_off,
        pivot_size,
        num_2x2,
    })
}

/// Factor a closed contiguous column range `[col_start..col_end)` of `SparseCholesky` inside
/// slices shifted by `base_col` (`base_col <= col_start`), preserving exact sequential reduction
/// order with zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn factor_chol_range<T: KernelScalar, I: SparseIndex>(
    col_start: usize,
    col_end: usize,
    base_col: usize,
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    local_a_scale: &[T::Real],
    eps_imag_scale: T::Real,
    l_diag: &mut [T::Real],
    l_values: &mut [T],
    y: &mut [T],
    flag: &mut [usize],
    reach_tmp: &mut [usize],
    s_stack: &mut [usize],
    col_cursor: &mut [usize],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let val_base = symbolic.l_col_ptrs[base_col];
    let slice_len = flag.len();

    for k in col_start..col_end {
        if k.is_multiple_of(128) {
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
                y[row - base_col] = v;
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

        let top = ereach_row_shifted(
            k,
            base_col,
            b_slice,
            symbolic.etree_raw(),
            flag,
            reach_tmp,
            s_stack,
        );

        let mut d_k = b_re;
        for &j in &s_stack[top..slice_len] {
            let j_loc = j - base_col;
            let yj = y[j_loc];
            y[j_loc] = T::ZERO;

            let dj = l_diag[j_loc];
            let l_kj_conj = KernelScalar::div_fast(yj, T::from_real(dj));
            if !l_kj_conj.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            let neg_lkj_conj = -l_kj_conj;
            let col_end_pos = col_cursor[j_loc];
            for pos in symbolic.l_col_ptrs[j]..col_end_pos {
                let i = symbolic.l_row_indices[pos].to_usize();
                y[i - base_col] =
                    Arithmetic::mul_add(l_values[pos - val_base], neg_lkj_conj, y[i - base_col]);
            }

            let l_kj = l_kj_conj.conj();
            l_values[col_end_pos - val_base] = l_kj;
            col_cursor[j_loc] = col_end_pos + 1;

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
        l_diag[k - base_col] = l_kk;
    }

    Ok(())
}

/// Recursively execute an elimination-tree fork-join plan over disjoint slices of `l_diag`,
/// `l_values`, and scratch buffers using `Executor::join` under `#![forbid(unsafe_code)]`.
#[allow(clippy::too_many_arguments)]
fn factor_chol_node<T: KernelScalar, I: SparseIndex>(
    node_idx: usize,
    base_col: usize,
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    local_a_scale: &[T::Real],
    eps_imag_scale: T::Real,
    l_diag: &mut [T::Real],
    l_values: &mut [T],
    y: &mut [T],
    flag: &mut [usize],
    reach_tmp: &mut [usize],
    s_stack: &mut [usize],
    col_cursor: &mut [usize],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    match symbolic.etree_plan.nodes[node_idx] {
        EtreeTask::Seq { start, end } => factor_chol_range(
            start,
            end,
            base_col,
            vals,
            symbolic,
            local_a_scale,
            eps_imag_scale,
            l_diag,
            l_values,
            y,
            flag,
            reach_tmp,
            s_stack,
            col_cursor,
            exec,
        ),
        EtreeTask::Fork {
            left,
            right,
            start,
            mid,
            sep,
            end,
        } => {
            if exec.lanes() <= 1 {
                return factor_chol_range(
                    start,
                    end,
                    base_col,
                    vals,
                    symbolic,
                    local_a_scale,
                    eps_imag_scale,
                    l_diag,
                    l_values,
                    y,
                    flag,
                    reach_tmp,
                    s_stack,
                    col_cursor,
                    exec,
                );
            }

            debug_assert_eq!(start, base_col);
            let left_len = mid - start;
            let right_len = sep - mid;
            let val_base = symbolic.l_col_ptrs[start];
            let l_val_mid = symbolic.l_col_ptrs[mid] - val_base;
            let l_val_sep = symbolic.l_col_ptrs[sep] - val_base;

            {
                let (l_diag_l, rem) = l_diag.split_at_mut(left_len);
                let (l_diag_r, _) = rem.split_at_mut(right_len);

                let (l_val_l, rem) = l_values.split_at_mut(l_val_mid);
                let (l_val_r, _) = rem.split_at_mut(l_val_sep - l_val_mid);

                let (y_l, rem) = y.split_at_mut(left_len);
                let (y_r, _) = rem.split_at_mut(right_len);

                let (flag_l, rem) = flag.split_at_mut(left_len);
                let (flag_r, _) = rem.split_at_mut(right_len);

                let (reach_l, rem) = reach_tmp.split_at_mut(left_len);
                let (reach_r, _) = rem.split_at_mut(right_len);

                let (s_stack_l, rem) = s_stack.split_at_mut(left_len);
                let (s_stack_r, _) = rem.split_at_mut(right_len);

                let (cur_l, rem) = col_cursor.split_at_mut(left_len);
                let (cur_r, _) = rem.split_at_mut(right_len);

                let (res_l, res_r) = exec.join(
                    MemStack::new(&mut []),
                    |el, _| {
                        factor_chol_node(
                            left,
                            start,
                            vals,
                            symbolic,
                            local_a_scale,
                            eps_imag_scale,
                            l_diag_l,
                            l_val_l,
                            y_l,
                            flag_l,
                            reach_l,
                            s_stack_l,
                            cur_l,
                            el,
                        )
                    },
                    |er, _| {
                        factor_chol_node(
                            right,
                            mid,
                            vals,
                            symbolic,
                            local_a_scale,
                            eps_imag_scale,
                            l_diag_r,
                            l_val_r,
                            y_r,
                            flag_r,
                            reach_r,
                            s_stack_r,
                            cur_r,
                            er,
                        )
                    },
                );
                res_l?;
                res_r?;
            }

            if sep < end {
                factor_chol_range(
                    sep,
                    end,
                    base_col,
                    vals,
                    symbolic,
                    local_a_scale,
                    eps_imag_scale,
                    l_diag,
                    l_values,
                    y,
                    flag,
                    reach_tmp,
                    s_stack,
                    col_cursor,
                    exec,
                )?;
            }

            Ok(())
        }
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
