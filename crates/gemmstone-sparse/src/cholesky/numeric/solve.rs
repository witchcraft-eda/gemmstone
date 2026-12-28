//! Stage 4: Simplicial, supernodal, and Bunch–Kaufman triangular solves and condition
//! estimation.

use super::{DynamicBkFactor, SparseCholesky, SparseLdlt, deterministic_gemm_options};
use crate::cholesky::symbolic::{SUPERNODAL_SOLVE_RHS_BLK, SupernodalSymbolic, SymbolicCholesky};
use crate::index::SparseIndex;
use gemmstone_core::{
    Accum, Arithmetic, Conj, ConjTrans, Diag, Executor, Float, KernelScalar, LANE_ALIGN, Magnitude,
    MatrixView, MatrixViewMut, MemStack, One, OpSide, Side, SolveError, StackReq, VectorViewMut,
    Zero,
};
use gemmstone_kernels::{
    gemm_conj_with_options,
    panel::{axpy_contiguous, gemv},
    trsm_validated_with_options,
};

impl<T: KernelScalar, I: SparseIndex> SparseCholesky<T, I> {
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

        if let Some(sn) = symbolic.supernodal_data() {
            return solve_supernodal_in_place(
                symbolic,
                sn,
                &self.snode_vals,
                Some(&self.snode_inv_diag),
                None,
                rhs,
                exec,
                stack,
            );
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
                if T::IS_REAL {
                    return self.solve_in_place(symbolic, rhs, exec, stack);
                }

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

        if let Some(sn) = symbolic.supernodal_data() {
            return solve_supernodal_in_place(
                symbolic,
                sn,
                &self.snode_vals,
                None,
                Some(&self.d),
                rhs,
                exec,
                stack,
            );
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
                if T::IS_REAL {
                    return self.solve_in_place(symbolic, rhs, exec, stack);
                }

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

pub(super) fn solve_bk_in_place<T: KernelScalar>(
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

/// Branchless IEEE-754 sticky non-finite probe (`v - v` yields `0` for any finite `v` and
/// `NaN` for `±inf` or `NaN`).
#[inline(always)]
#[allow(clippy::eq_op)]
fn sticky_nan<T: KernelScalar>(v: T) -> T {
    v - v
}

#[inline]
fn solve_diag_div<T: KernelScalar>(num: T, denom: T) -> Result<T, SolveError> {
    if num == T::ZERO {
        if denom == T::ZERO {
            return Err(SolveError::singular(0));
        }

        return Ok(T::ZERO);
    }

    let q = KernelScalar::div_fast(num, denom);

    if q.is_finite() && q != T::ZERO {
        Ok(q)
    } else {
        gemmstone_core::checked_div_field(num, denom)
    }
}

#[inline(always)]
fn solve_diag_with_inv<T: KernelScalar>(
    num: T,
    denom: T,
    inv_diag: Option<T::Real>,
) -> Result<T, SolveError> {
    if let Some(inv_d) = inv_diag
        && inv_d != T::Real::ZERO
    {
        let q = num.scale(inv_d);

        if q.is_finite() && (q != T::ZERO || num == T::ZERO) {
            return Ok(q);
        }
    }

    solve_diag_div(num, denom)
}

/// Shared BLAS-2/3 supernodal forward/diagonal/backward solve for both `SparseCholesky`
/// (`d_opt = None`, non-unit `L`) and static `SparseLdlt` (`d_opt = Some(d)`, unit `L`).
///
/// Uses deterministic fixed-width `SUPERNODAL_SOLVE_RHS_BLK` column tiles so parallel multi-RHS
/// solves match `Executor::Seq` bit-for-bit with zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn solve_supernodal_in_place<T: KernelScalar, I: SparseIndex>(
    symbolic: &SymbolicCholesky<I>,
    sn: &SupernodalSymbolic,
    snode_vals: &[T],
    snode_inv_diag: Option<&[T::Real]>,
    d_opt: Option<&[T::Real]>,
    mut rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = symbolic.nrows();
    let nrhs = rhs.ncols();

    if exec.lanes() > 1 && nrhs > SUPERNODAL_SOLVE_RHS_BLK {
        let per_lane = SymbolicCholesky::<I>::supernodal_solve_tile_scratch_req::<T>(
            n,
            sn,
            SUPERNODAL_SOLVE_RHS_BLK,
        );
        if stack.can_hold(exec.fission_scratch_req(per_lane)) {
            let ntiles = nrhs.div_ceil(SUPERNODAL_SOLVE_RHS_BLK);
            let mid_col = (ntiles / 2) * SUPERNODAL_SOLVE_RHS_BLK;
            let (left_rhs, right_rhs) = rhs.reborrow().split_at_columns(mid_col)?;
            let (res_l, res_r) = exec.join(
                stack,
                |el, sl| {
                    solve_supernodal_in_place(
                        symbolic,
                        sn,
                        snode_vals,
                        snode_inv_diag,
                        d_opt,
                        left_rhs,
                        el,
                        sl,
                    )
                },
                |er, sr| {
                    solve_supernodal_in_place(
                        symbolic,
                        sn,
                        snode_vals,
                        snode_inv_diag,
                        d_opt,
                        right_rhs,
                        er,
                        sr,
                    )
                },
            );
            res_l?;
            return res_r;
        }
    }

    let blk = nrhs.min(SUPERNODAL_SOLVE_RHS_BLK);
    let (mut work, stack) = stack.make_aligned_with::<T>(n * blk, LANE_ALIGN, |_| T::ZERO);
    let (mut tmp, kernel_stack) =
        stack.make_aligned_with::<T>(sn.max_offdiag_rows * blk, LANE_ALIGN, |_| T::ZERO);

    let perm = symbolic.perm();
    let num_snodes = sn.num_supernodes();
    let diag_mode = if d_opt.is_some() {
        Diag::Unit
    } else {
        Diag::NonUnit
    };
    let gemm_opts = deterministic_gemm_options(exec, false);

    for col0 in (0..nrhs).step_by(blk) {
        exec.check_cancelled()?;
        let bcols = blk.min(nrhs - col0);
        let work_slice = &mut work[..n * bcols];

        let unit_row_stride = rhs.layout().row_stride() == 1;

        for c in 0..bcols {
            let dst_col = &mut work_slice[c * n..(c + 1) * n];

            if unit_row_stride {
                let col_view = rhs.as_view().column(col0 + c)?;
                let col_slice = col_view.as_slice().expect("unit row stride");

                for (dst, &orig) in dst_col.iter_mut().zip(perm.iter()) {
                    *dst = col_slice[orig];
                }
            } else {
                for (k, &orig) in perm.iter().enumerate() {
                    dst_col[k] = rhs[(orig, col0 + c)];
                }
            }
        }

        // 1. Forward solve: L * Z = P * B.
        if bcols == 1 {
            let mut nan_check = T::ZERO;

            for s in 0..num_snodes {
                if s.is_multiple_of(64) {
                    exec.check_cancelled()?;
                }

                let c0 = sn.col_ptrs[s];
                let c1 = sn.col_ptrs[s + 1];
                let w = c1 - c0;
                let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
                let m = s_rows.len();
                let h = m - w;
                let panel_s = &snode_vals[sn.val_ptrs[s]..sn.val_ptrs[s + 1]];
                let use_gemv = h >= 8 && w >= 4;

                let tmp_h = &mut tmp[..h];
                if h > 0 && !use_gemv && w > 1 {
                    tmp_h.fill(T::ZERO);
                }

                let x_s = &mut work_slice[c0..c1];
                let mut any_nz = false;

                for c in 0..w {
                    let col = &panel_s[c * m..(c + 1) * m];

                    if diag_mode == Diag::NonUnit {
                        let inv_d = snode_inv_diag.map(|arr| arr[c0 + c]);
                        x_s[c] = solve_diag_with_inv(x_s[c], col[c], inv_d)?;
                    } else if !x_s[c].is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    let xc = x_s[c];
                    if xc == T::ZERO {
                        continue;
                    }
                    any_nz = true;

                    let neg_xc = -xc;
                    let l11_tail = &col[c + 1..w];
                    let x_tail = &mut x_s[c + 1..w];

                    if l11_tail.len() >= 16 {
                        axpy_contiguous(neg_xc, l11_tail, x_tail)?;
                    } else {
                        for (dst, &lv) in x_tail.iter_mut().zip(l11_tail) {
                            *dst = Arithmetic::mul_add(neg_xc, lv, *dst);
                        }
                    }

                    if h > 0 && !use_gemv && w > 1 {
                        let l21_col = &col[w..m];

                        if h >= 16 {
                            axpy_contiguous(xc, l21_col, tmp_h)?;
                        } else {
                            for (dst, &lv) in tmp_h.iter_mut().zip(l21_col) {
                                *dst = Arithmetic::mul_add(xc, lv, *dst);
                            }
                        }
                    }
                }

                if h > 0 && any_nz {
                    if w == 1 {
                        let neg_x0 = -work_slice[c0];
                        for (&global_r, &lv) in s_rows[w..m].iter().zip(&panel_s[w..m]) {
                            let updated = Arithmetic::mul_add(neg_x0, lv, work_slice[global_r]);
                            nan_check += sticky_nan(updated);
                            work_slice[global_r] = updated;
                        }
                    } else {
                        if use_gemv {
                            let panel_view = MatrixView::from_col_major(panel_s, m, w)?;
                            let (_, l21) = panel_view.split_at_rows(w)?;
                            gemv(
                                l21,
                                ConjTrans::NoTrans,
                                gemmstone_core::VectorView::from_slice(&work_slice[c0..c1]),
                                VectorViewMut::from_slice(tmp_h),
                                Accum::Replace,
                                T::ONE,
                            )?;
                        }

                        for (&global_r, &tv) in s_rows[w..m].iter().zip(tmp_h.iter()) {
                            let updated = work_slice[global_r] - tv;
                            nan_check += sticky_nan(updated);
                            work_slice[global_r] = updated;
                        }
                    }
                }
            }

            if !nan_check.is_finite() {
                return Err(SolveError::OutOfRange);
            }
        } else {
            for s in 0..num_snodes {
                if s.is_multiple_of(64) {
                    exec.check_cancelled()?;
                }

                let c0 = sn.col_ptrs[s];
                let c1 = sn.col_ptrs[s + 1];
                let w = c1 - c0;
                let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
                let m = s_rows.len();
                let h = m - w;
                let panel_s = &snode_vals[sn.val_ptrs[s]..sn.val_ptrs[s + 1]];
                let panel_view = MatrixView::from_col_major(panel_s, m, w)?;
                let (l11, l21) = panel_view.split_at_rows(w)?;

                {
                    let mut x_s = MatrixViewMut::from_col_major(work_slice, n, bcols)?
                        .into_slice(c0..c1, 0..bcols)?;
                    trsm_validated_with_options(
                        OpSide::Left,
                        Side::Lower,
                        diag_mode,
                        ConjTrans::NoTrans,
                        l11,
                        x_s.reborrow(),
                        Executor::Seq,
                        gemm_opts,
                        kernel_stack,
                    )?;

                    if h > 0 {
                        let tmp_view =
                            MatrixViewMut::from_col_major(&mut tmp[..h * bcols], h, bcols)?;
                        gemm_conj_with_options(
                            l21,
                            Conj::No,
                            x_s.as_view(),
                            Conj::No,
                            tmp_view,
                            Accum::Replace,
                            T::ONE,
                            Executor::Seq,
                            gemm_opts,
                            kernel_stack,
                        )?;
                    }
                }

                if h > 0 {
                    for c in 0..bcols {
                        let dst_col = &mut work_slice[c * n..(c + 1) * n];
                        let src_col = &tmp[c * h..(c + 1) * h];
                        for (i, &global_r) in s_rows[w..m].iter().enumerate() {
                            let updated = dst_col[global_r] - src_col[i];
                            if !updated.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }
                            dst_col[global_r] = updated;
                        }
                    }
                }
            }
        }

        // 2. Diagonal solve: D * Y = Z (SparseLdlt only).
        if let Some(d) = d_opt {
            for c in 0..bcols {
                let col_slice = &mut work_slice[c * n..(c + 1) * n];
                for (j, &dj) in d.iter().enumerate() {
                    col_slice[j] = solve_diag_div(col_slice[j], T::from_real(dj))?;
                }
            }
        }

        // 3. Backward solve: L^H * U = Z (or Y).
        if bcols == 1 {
            let mut non_finite = false;

            for s in (0..num_snodes).rev() {
                if s.is_multiple_of(64) {
                    exec.check_cancelled()?;
                }

                let c0 = sn.col_ptrs[s];
                let c1 = sn.col_ptrs[s + 1];
                let w = c1 - c0;
                let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
                let m = s_rows.len();
                let h = m - w;
                let panel_s = &snode_vals[sn.val_ptrs[s]..sn.val_ptrs[s + 1]];

                let use_gemv = h >= 8 && w >= 4;

                if h > 0 && w == 1 {
                    let mut sum = work_slice[c0];

                    if T::IS_REAL {
                        for (&lv, &global_r) in panel_s[w..m].iter().zip(s_rows[w..m].iter()) {
                            sum = Arithmetic::mul_add(-lv, work_slice[global_r], sum);
                        }
                    } else {
                        for (&lv, &global_r) in panel_s[w..m].iter().zip(s_rows[w..m].iter()) {
                            sum = Arithmetic::mul_add(-lv.conj(), work_slice[global_r], sum);
                        }
                    }

                    if diag_mode == Diag::NonUnit {
                        let d = if T::IS_REAL {
                            panel_s[0]
                        } else {
                            panel_s[0].conj()
                        };
                        let inv_d = snode_inv_diag.map(|arr| arr[c0]);
                        work_slice[c0] = solve_diag_with_inv(sum, d, inv_d)?;
                    } else {
                        non_finite |= !sum.is_finite();
                        work_slice[c0] = sum;
                    }

                    continue;
                }

                if h > 0 {
                    let tmp_h = &mut tmp[..h];
                    for (dst, &global_r) in tmp_h.iter_mut().zip(s_rows[w..m].iter()) {
                        *dst = work_slice[global_r];
                    }

                    if use_gemv {
                        let panel_view = MatrixView::from_col_major(panel_s, m, w)?;
                        let (_, l21) = panel_view.split_at_rows(w)?;
                        gemv(
                            l21,
                            ConjTrans::ConjTrans,
                            gemmstone_core::VectorView::from_slice(tmp_h),
                            VectorViewMut::from_slice(&mut work_slice[c0..c1]),
                            Accum::Add,
                            -T::ONE,
                        )?;
                    }
                }

                let x_s = &mut work_slice[c0..c1];
                let tmp_h = &tmp[..h];

                for c in (0..w).rev() {
                    let col = &panel_s[c * m..(c + 1) * m];
                    let mut sum = x_s[c];

                    if h > 0 && !use_gemv {
                        let l21_col = &col[w..m];

                        if T::IS_REAL {
                            for (&lv, &tv) in l21_col.iter().zip(tmp_h.iter()) {
                                sum = Arithmetic::mul_add(-lv, tv, sum);
                            }
                        } else {
                            for (&lv, &tv) in l21_col.iter().zip(tmp_h.iter()) {
                                sum = Arithmetic::mul_add(-lv.conj(), tv, sum);
                            }
                        }
                    }

                    let l11_tail = &col[c + 1..w];
                    let x_tail = &x_s[c + 1..w];

                    if T::IS_REAL {
                        for (&lv, &xv) in l11_tail.iter().zip(x_tail.iter()) {
                            sum = Arithmetic::mul_add(-lv, xv, sum);
                        }
                    } else {
                        for (&lv, &xv) in l11_tail.iter().zip(x_tail.iter()) {
                            sum = Arithmetic::mul_add(-lv.conj(), xv, sum);
                        }
                    }

                    if diag_mode == Diag::NonUnit {
                        let d = if T::IS_REAL { col[c] } else { col[c].conj() };
                        let inv_d = snode_inv_diag.map(|arr| arr[c0 + c]);
                        x_s[c] = solve_diag_with_inv(sum, d, inv_d)?;
                    } else {
                        non_finite |= !sum.is_finite();
                        x_s[c] = sum;
                    }
                }
            }

            if non_finite {
                return Err(SolveError::OutOfRange);
            }
        } else {
            for s in (0..num_snodes).rev() {
                if s.is_multiple_of(64) {
                    exec.check_cancelled()?;
                }

                let c0 = sn.col_ptrs[s];
                let c1 = sn.col_ptrs[s + 1];
                let w = c1 - c0;
                let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
                let m = s_rows.len();
                let h = m - w;
                let panel_s = &snode_vals[sn.val_ptrs[s]..sn.val_ptrs[s + 1]];
                let panel_view = MatrixView::from_col_major(panel_s, m, w)?;
                let (l11, l21) = panel_view.split_at_rows(w)?;

                if h > 0 {
                    for c in 0..bcols {
                        let src_col = &work_slice[c * n..(c + 1) * n];
                        let dst_col = &mut tmp[c * h..(c + 1) * h];
                        for (i, &global_r) in s_rows[w..m].iter().enumerate() {
                            dst_col[i] = src_col[global_r];
                        }
                    }
                }

                let mut x_s = MatrixViewMut::from_col_major(work_slice, n, bcols)?
                    .into_slice(c0..c1, 0..bcols)?;

                if h > 0 {
                    let tmp_view = MatrixView::from_col_major(&tmp[..h * bcols], h, bcols)?;
                    gemm_conj_with_options(
                        l21.transpose(),
                        Conj::Yes,
                        tmp_view,
                        Conj::No,
                        x_s.reborrow(),
                        Accum::Add,
                        -T::ONE,
                        Executor::Seq,
                        gemm_opts,
                        kernel_stack,
                    )?;

                    for c in 0..bcols {
                        for r in 0..w {
                            if !x_s[(r, c)].is_finite() {
                                return Err(SolveError::OutOfRange);
                            }
                        }
                    }
                }

                trsm_validated_with_options(
                    OpSide::Left,
                    Side::Lower,
                    diag_mode,
                    ConjTrans::ConjTrans,
                    l11,
                    x_s,
                    Executor::Seq,
                    gemm_opts,
                    kernel_stack,
                )?;
            }
        }

        for c in 0..bcols {
            let src_col = &work_slice[c * n..(c + 1) * n];

            if unit_row_stride {
                let mut col_view = rhs.column_mut(col0 + c)?;
                let col_slice = col_view.as_mut_slice().expect("unit row stride");

                for (&orig, &v) in perm.iter().zip(src_col.iter()) {
                    col_slice[orig] = v;
                }
            } else {
                for (k, &orig) in perm.iter().enumerate() {
                    rhs[(orig, col0 + c)] = src_col[k];
                }
            }
        }
    }

    Ok(())
}
