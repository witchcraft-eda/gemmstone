//! Stage 4: Single-RHS, batched multi-RHS, and `NoTrans` / `Trans` / `ConjTrans` BTF triangular solves.

use crate::index::SparseIndex;
use crate::lu::SymbolicLu;
use crate::lu::symbolic::BlockSymbolic;
use gemmstone_core::equilibrate::checked_div_field;
use gemmstone_core::{Arithmetic, Complex, ConjTrans, KernelReal, SolveError};
use gemmstone_core::{
    Executor, KernelScalar, LANE_ALIGN, MatrixViewMut, MemStack, StackReq, VectorViewMut,
};

use super::{BlockFactor, BlockNumeric, NumericLu};

impl<T: KernelScalar, I: SparseIndex> BlockFactor<T, I> {
    /// Solve `op(B) * x = rhs` in place on slice `rhs[0..size]` using scratch `local[0..size]`.
    pub(super) fn solve_slice(
        &self,
        rhs: &mut [T],
        local: &mut [T],
        trans: ConjTrans,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let n = self.size;
        match trans {
            ConjTrans::NoTrans => {
                for (i, &orig_r) in self.row_perm.iter().enumerate() {
                    local[i] = rhs[orig_r];
                }
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let yj = local[j];
                    if yj == T::ZERO {
                        continue;
                    }
                    let neg_yj = -yj;
                    for p in self.l_ptrs[j]..self.l_ptrs[j + 1] {
                        let i = self.l_indices[p].to_usize();
                        local[i] =
                            gemmstone_core::Arithmetic::mul_add(self.l_values[p], neg_yj, local[i]);
                    }
                }
                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let zj = checked_div_field(local[j], self.u_diag[j])?;
                    local[j] = zj;
                    if zj == T::ZERO {
                        continue;
                    }
                    let neg_zj = -zj;
                    for p in self.u_ptrs[j]..self.u_ptrs[j + 1] {
                        let i = self.u_indices[p].to_usize();
                        local[i] =
                            gemmstone_core::Arithmetic::mul_add(self.u_values[p], neg_zj, local[i]);
                    }
                }
                rhs[..n].copy_from_slice(&local[..n]);
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                let conj = trans == ConjTrans::ConjTrans;
                local[..n].copy_from_slice(&rhs[..n]);
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let mut sum = local[j];
                    for p in self.u_ptrs[j]..self.u_ptrs[j + 1] {
                        let i = self.u_indices[p].to_usize();
                        let u_ij = if conj {
                            self.u_values[p].conj()
                        } else {
                            self.u_values[p]
                        };
                        sum = gemmstone_core::Arithmetic::mul_add(-u_ij, local[i], sum);
                    }
                    let d = if conj {
                        self.u_diag[j].conj()
                    } else {
                        self.u_diag[j]
                    };
                    local[j] = checked_div_field(sum, d)?;
                }
                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let mut sum = local[j];
                    for p in self.l_ptrs[j]..self.l_ptrs[j + 1] {
                        let i = self.l_indices[p].to_usize();
                        let l_ij = if conj {
                            self.l_values[p].conj()
                        } else {
                            self.l_values[p]
                        };
                        sum = gemmstone_core::Arithmetic::mul_add(-l_ij, local[i], sum);
                    }
                    if !sum.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    local[j] = sum;
                }
                for (i, &orig_r) in self.row_perm.iter().enumerate() {
                    rhs[orig_r] = local[i];
                }
            }
        }
        Ok(())
    }

    /// Batched multi-RHS block solve `op(B) * X = RHS` across `bcols` contiguous RHS columns
    /// (`rhs` and `local` are row-major `size * bcols`).
    pub(super) fn solve_mat_block(
        &self,
        rhs: &mut [T],
        bcols: usize,
        local: &mut [T],
        trans: ConjTrans,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let n = self.size;
        let total = n * bcols;
        match trans {
            ConjTrans::NoTrans => {
                for (i, &orig_r) in self.row_perm.iter().enumerate() {
                    local[i * bcols..(i + 1) * bcols]
                        .copy_from_slice(&rhs[orig_r * bcols..(orig_r + 1) * bcols]);
                }
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let (head, tail) = local.split_at_mut((j + 1) * bcols);
                    let row_j = &head[j * bcols..(j + 1) * bcols];
                    for p in self.l_ptrs[j]..self.l_ptrs[j + 1] {
                        let i = self.l_indices[p].to_usize();
                        let l_val = self.l_values[p];
                        let dst_off = (i - (j + 1)) * bcols;
                        let row_i = &mut tail[dst_off..dst_off + bcols];
                        for (dst, &yj) in row_i.iter_mut().zip(row_j.iter()) {
                            *dst = gemmstone_core::Arithmetic::mul_add(l_val, -yj, *dst);
                        }
                    }
                }
                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let d = self.u_diag[j];
                    let (head, tail) = local.split_at_mut(j * bcols);
                    let row_j = &mut tail[..bcols];
                    for v in row_j.iter_mut() {
                        *v = checked_div_field(*v, d)?;
                    }
                    for p in self.u_ptrs[j]..self.u_ptrs[j + 1] {
                        let i = self.u_indices[p].to_usize();
                        let u_val = self.u_values[p];
                        let row_i = &mut head[i * bcols..(i + 1) * bcols];
                        for (dst, &zj) in row_i.iter_mut().zip(row_j.iter()) {
                            *dst = gemmstone_core::Arithmetic::mul_add(u_val, -zj, *dst);
                        }
                    }
                }
                rhs[..total].copy_from_slice(&local[..total]);
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                let conj = trans == ConjTrans::ConjTrans;
                local[..total].copy_from_slice(&rhs[..total]);
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let (head, tail) = local.split_at_mut(j * bcols);
                    let row_j = &mut tail[..bcols];
                    for p in self.u_ptrs[j]..self.u_ptrs[j + 1] {
                        let i = self.u_indices[p].to_usize();
                        let u_ij = if conj {
                            self.u_values[p].conj()
                        } else {
                            self.u_values[p]
                        };
                        let neg_u = -u_ij;
                        let row_i = &head[i * bcols..(i + 1) * bcols];
                        for (dst, &src) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = gemmstone_core::Arithmetic::mul_add(neg_u, src, *dst);
                        }
                    }
                    let d = if conj {
                        self.u_diag[j].conj()
                    } else {
                        self.u_diag[j]
                    };
                    for v in row_j.iter_mut() {
                        *v = checked_div_field(*v, d)?;
                    }
                }
                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let (head, tail) = local.split_at_mut((j + 1) * bcols);
                    let row_j = &mut head[j * bcols..(j + 1) * bcols];
                    for p in self.l_ptrs[j]..self.l_ptrs[j + 1] {
                        let i = self.l_indices[p].to_usize();
                        let l_ij = if conj {
                            self.l_values[p].conj()
                        } else {
                            self.l_values[p]
                        };
                        let neg_l = -l_ij;
                        let src_off = (i - (j + 1)) * bcols;
                        let row_i = &tail[src_off..src_off + bcols];
                        for (dst, &src) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = gemmstone_core::Arithmetic::mul_add(neg_l, src, *dst);
                        }
                    }
                    for &v in row_j.iter() {
                        if !v.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                    }
                }
                for (i, &orig_r) in self.row_perm.iter().enumerate() {
                    rhs[orig_r * bcols..(orig_r + 1) * bcols]
                        .copy_from_slice(&local[i * bcols..(i + 1) * bcols]);
                }
            }
        }
        Ok(())
    }
}

impl<T: KernelScalar, I: SparseIndex> NumericLu<T, I> {
    /// Stage 4: Solve `op(A) * X = B` in place across single or multiple RHS columns
    /// with **zero heap allocations**.
    pub fn solve_in_place(
        &self,
        symbolic: &SymbolicLu<I>,
        mut rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.n;
        self.check_factors(symbolic)?;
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

        let blk = SymbolicLu::<I>::rhs_block_width(nrhs, exec);
        if blk > 1 {
            let max_bs = symbolic.max_block_size();
            let batch_req = StackReq::new_aligned::<T>(n * blk, LANE_ALIGN).and(if max_bs > 1 {
                StackReq::new_aligned::<T>(max_bs * blk, LANE_ALIGN)
            } else {
                StackReq::EMPTY
            });
            if stack.can_hold(batch_req) {
                exec.record_batch();
                return self.solve_in_place_batched(symbolic, rhs, trans, blk, exec, stack);
            }
        }

        let (mut work, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let max_bs = symbolic.max_block_size();
        let mut local_holder;
        let local_buf: &mut [T] = if max_bs > 1 {
            local_holder = stack
                .make_aligned_with::<T>(max_bs, LANE_ALIGN, |_| T::ZERO)
                .0;
            &mut local_holder
        } else {
            &mut []
        };

        let row_perm = symbolic.row_perm();
        let col_perm = symbolic.col_perm();

        for col in 0..nrhs {
            for i in 0..n {
                if !rhs[(i, col)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }

            match trans {
                ConjTrans::NoTrans => {
                    for (k, &orig_r) in row_perm.iter().enumerate() {
                        work[k] = rhs[(orig_r, col)];
                    }

                    for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks).rev() {
                        exec.check_cancelled()?;
                        let (start, end) = match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton(d),
                            ) => {
                                work[*offset] = checked_div_field(work[*offset], *d)?;
                                (*offset, *offset + 1)
                            }
                            (
                                BlockSymbolic::Block { offset, size, .. },
                                BlockNumeric::Factor(bf),
                            ) => {
                                bf.solve_slice(
                                    &mut work[*offset..*offset + *size],
                                    &mut local_buf[..*size],
                                    ConjTrans::NoTrans,
                                    exec,
                                )?;
                                (*offset, *offset + *size)
                            }
                            _ => return Err(SolveError::NonSquare),
                        };

                        for k in start..end {
                            let xk = work[k];
                            if xk == T::ZERO {
                                continue;
                            }
                            let neg_xk = -xk;
                            for p in symbolic.off_ptrs[k]..symbolic.off_ptrs[k + 1] {
                                let r = symbolic.off_rows[p].to_usize();
                                work[r] = gemmstone_core::Arithmetic::mul_add(
                                    self.off_values[p],
                                    neg_xk,
                                    work[r],
                                );
                            }
                        }
                    }

                    for (k, &orig_c) in col_perm.iter().enumerate() {
                        rhs[(orig_c.to_usize(), col)] = work[k];
                    }
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let conj = trans == ConjTrans::ConjTrans;
                    for (k, &orig_c) in col_perm.iter().enumerate() {
                        work[k] = rhs[(orig_c.to_usize(), col)];
                    }

                    for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks) {
                        exec.check_cancelled()?;
                        let (start, end) = match sb {
                            BlockSymbolic::Singleton { offset, .. } => (*offset, *offset + 1),
                            BlockSymbolic::Block { offset, size, .. } => (*offset, *offset + *size),
                        };

                        for k in start..end {
                            let mut sum = work[k];
                            for p in symbolic.off_ptrs[k]..symbolic.off_ptrs[k + 1] {
                                let r = symbolic.off_rows[p].to_usize();
                                let v = if conj {
                                    self.off_values[p].conj()
                                } else {
                                    self.off_values[p]
                                };
                                sum = gemmstone_core::Arithmetic::mul_add(-v, work[r], sum);
                            }
                            work[k] = sum;
                        }

                        match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton(d),
                            ) => {
                                let d_op = if conj { d.conj() } else { *d };
                                work[*offset] = checked_div_field(work[*offset], d_op)?;
                            }
                            (
                                BlockSymbolic::Block { offset, size, .. },
                                BlockNumeric::Factor(bf),
                            ) => {
                                bf.solve_slice(
                                    &mut work[*offset..*offset + *size],
                                    &mut local_buf[..*size],
                                    trans,
                                    exec,
                                )?;
                            }
                            _ => return Err(SolveError::NonSquare),
                        }
                    }

                    for (k, &orig_r) in row_perm.iter().enumerate() {
                        rhs[(orig_r, col)] = work[k];
                    }
                }
            }
        }

        Ok(())
    }

    fn solve_in_place_batched(
        &self,
        symbolic: &SymbolicLu<I>,
        mut rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
        blk: usize,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.n;
        let nrhs = rhs.ncols();
        let max_bs = symbolic.max_block_size();
        let (mut work, stack) = stack.make_aligned_with::<T>(n * blk, LANE_ALIGN, |_| T::ZERO);
        let mut local_holder;
        let local_buf: &mut [T] = if max_bs > 1 {
            local_holder = stack
                .make_aligned_with::<T>(max_bs * blk, LANE_ALIGN, |_| T::ZERO)
                .0;
            &mut local_holder
        } else {
            &mut []
        };

        let row_perm = symbolic.row_perm();
        let col_perm = symbolic.col_perm();

        for col0 in (0..nrhs).step_by(blk) {
            let bcols = blk.min(nrhs - col0);
            for i in 0..n {
                for c in 0..bcols {
                    if !rhs[(i, col0 + c)].is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                }
            }

            match trans {
                ConjTrans::NoTrans => {
                    for (k, &orig_r) in row_perm.iter().enumerate() {
                        let dst = &mut work[k * bcols..(k + 1) * bcols];
                        for c in 0..bcols {
                            dst[c] = rhs[(orig_r, col0 + c)];
                        }
                    }

                    for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks).rev() {
                        exec.check_cancelled()?;
                        let (start, end) = match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton(d),
                            ) => {
                                let row = &mut work[*offset * bcols..(*offset + 1) * bcols];
                                for v in row.iter_mut() {
                                    *v = checked_div_field(*v, *d)?;
                                }
                                (*offset, *offset + 1)
                            }
                            (
                                BlockSymbolic::Block { offset, size, .. },
                                BlockNumeric::Factor(bf),
                            ) => {
                                bf.solve_mat_block(
                                    &mut work[*offset * bcols..(*offset + *size) * bcols],
                                    bcols,
                                    &mut local_buf[..*size * bcols],
                                    ConjTrans::NoTrans,
                                    exec,
                                )?;
                                (*offset, *offset + *size)
                            }
                            _ => return Err(SolveError::NonSquare),
                        };

                        for k in start..end {
                            let (head, tail) = work.split_at_mut(k * bcols);
                            let row_k = &tail[..bcols];
                            for p in symbolic.off_ptrs[k]..symbolic.off_ptrs[k + 1] {
                                let r = symbolic.off_rows[p].to_usize();
                                let off_v = self.off_values[p];
                                let row_r = &mut head[r * bcols..(r + 1) * bcols];
                                for (dst, &xk) in row_r.iter_mut().zip(row_k.iter()) {
                                    *dst = gemmstone_core::Arithmetic::mul_add(off_v, -xk, *dst);
                                }
                            }
                        }
                    }

                    for (k, &orig_c) in col_perm.iter().enumerate() {
                        let src = &work[k * bcols..(k + 1) * bcols];
                        let oc = orig_c.to_usize();
                        for c in 0..bcols {
                            rhs[(oc, col0 + c)] = src[c];
                        }
                    }
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let conj = trans == ConjTrans::ConjTrans;
                    for (k, &orig_c) in col_perm.iter().enumerate() {
                        let dst = &mut work[k * bcols..(k + 1) * bcols];
                        let oc = orig_c.to_usize();
                        for c in 0..bcols {
                            dst[c] = rhs[(oc, col0 + c)];
                        }
                    }

                    for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks) {
                        exec.check_cancelled()?;
                        let (start, end) = match sb {
                            BlockSymbolic::Singleton { offset, .. } => (*offset, *offset + 1),
                            BlockSymbolic::Block { offset, size, .. } => (*offset, *offset + *size),
                        };

                        for k in start..end {
                            let (head, tail) = work.split_at_mut(k * bcols);
                            let row_k = &mut tail[..bcols];
                            for p in symbolic.off_ptrs[k]..symbolic.off_ptrs[k + 1] {
                                let r = symbolic.off_rows[p].to_usize();
                                let v = if conj {
                                    self.off_values[p].conj()
                                } else {
                                    self.off_values[p]
                                };
                                let neg_v = -v;
                                let row_r = &head[r * bcols..(r + 1) * bcols];
                                for (dst, &xr) in row_k.iter_mut().zip(row_r.iter()) {
                                    *dst = gemmstone_core::Arithmetic::mul_add(neg_v, xr, *dst);
                                }
                            }
                        }

                        match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton(d),
                            ) => {
                                let d_op = if conj { d.conj() } else { *d };
                                let row = &mut work[*offset * bcols..(*offset + 1) * bcols];
                                for v in row.iter_mut() {
                                    *v = checked_div_field(*v, d_op)?;
                                }
                            }
                            (
                                BlockSymbolic::Block { offset, size, .. },
                                BlockNumeric::Factor(bf),
                            ) => {
                                bf.solve_mat_block(
                                    &mut work[*offset * bcols..(*offset + *size) * bcols],
                                    bcols,
                                    &mut local_buf[..*size * bcols],
                                    trans,
                                    exec,
                                )?;
                            }
                            _ => return Err(SolveError::NonSquare),
                        }
                    }

                    for (k, &orig_r) in row_perm.iter().enumerate() {
                        let src = &work[k * bcols..(k + 1) * bcols];
                        for c in 0..bcols {
                            rhs[(orig_r, col0 + c)] = src[c];
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Convenience single-vector solve `op(A) * x = b` in place with **zero heap allocations**.
    #[inline]
    pub fn solve_vec_in_place(
        &self,
        symbolic: &SymbolicLu<I>,
        rhs: VectorViewMut<'_, T>,
        trans: ConjTrans,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.solve_in_place(symbolic, rhs.into_matrix(), trans, exec, stack)
    }
}

#[inline]
fn real_fma_complex<R: KernelReal>(a: R, b: Complex<R>, c: Complex<R>) -> Complex<R> {
    Complex::new(
        Arithmetic::mul_add(a, b.re, c.re),
        Arithmetic::mul_add(a, b.im, c.im),
    )
}

#[inline]
fn checked_div_complex_by_real<R: KernelReal>(
    num: Complex<R>,
    den: R,
) -> Result<Complex<R>, SolveError> {
    Ok(Complex::new(
        checked_div_field(num.re, den)?,
        checked_div_field(num.im, den)?,
    ))
}

impl<R: KernelReal, I: SparseIndex> BlockFactor<R, I> {
    fn solve_complex_slice(
        &self,
        rhs: &mut [Complex<R>],
        local: &mut [Complex<R>],
        trans: ConjTrans,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let n = self.size;
        let zero = Complex::<R>::ZERO;
        match trans {
            ConjTrans::NoTrans => {
                for (i, &orig_r) in self.row_perm.iter().enumerate() {
                    local[i] = rhs[orig_r];
                }
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let yj = local[j];
                    if yj == zero {
                        continue;
                    }
                    let neg_yj = -yj;
                    for p in self.l_ptrs[j]..self.l_ptrs[j + 1] {
                        let i = self.l_indices[p].to_usize();
                        local[i] = real_fma_complex(self.l_values[p], neg_yj, local[i]);
                    }
                }
                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let zj = checked_div_complex_by_real(local[j], self.u_diag[j])?;
                    local[j] = zj;
                    if zj == zero {
                        continue;
                    }
                    let neg_zj = -zj;
                    for p in self.u_ptrs[j]..self.u_ptrs[j + 1] {
                        let i = self.u_indices[p].to_usize();
                        local[i] = real_fma_complex(self.u_values[p], neg_zj, local[i]);
                    }
                }
                rhs[..n].copy_from_slice(&local[..n]);
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                local[..n].copy_from_slice(&rhs[..n]);
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let mut sum = local[j];
                    for p in self.u_ptrs[j]..self.u_ptrs[j + 1] {
                        let i = self.u_indices[p].to_usize();
                        sum = real_fma_complex(-self.u_values[p], local[i], sum);
                    }
                    local[j] = checked_div_complex_by_real(sum, self.u_diag[j])?;
                }
                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let mut sum = local[j];
                    for p in self.l_ptrs[j]..self.l_ptrs[j + 1] {
                        let i = self.l_indices[p].to_usize();
                        sum = real_fma_complex(-self.l_values[p], local[i], sum);
                    }
                    if !sum.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    local[j] = sum;
                }
                for (i, &orig_r) in self.row_perm.iter().enumerate() {
                    rhs[orig_r] = local[i];
                }
            }
        }
        Ok(())
    }

    fn solve_complex_mat_block(
        &self,
        rhs: &mut [Complex<R>],
        bcols: usize,
        local: &mut [Complex<R>],
        trans: ConjTrans,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let n = self.size;
        let total = n * bcols;
        match trans {
            ConjTrans::NoTrans => {
                for (i, &orig_r) in self.row_perm.iter().enumerate() {
                    local[i * bcols..(i + 1) * bcols]
                        .copy_from_slice(&rhs[orig_r * bcols..(orig_r + 1) * bcols]);
                }
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let (head, tail) = local.split_at_mut((j + 1) * bcols);
                    let row_j = &head[j * bcols..(j + 1) * bcols];
                    for p in self.l_ptrs[j]..self.l_ptrs[j + 1] {
                        let i = self.l_indices[p].to_usize();
                        let neg_l = -self.l_values[p];
                        let dst_off = (i - (j + 1)) * bcols;
                        let row_i = &mut tail[dst_off..dst_off + bcols];
                        for (dst, &yj) in row_i.iter_mut().zip(row_j.iter()) {
                            *dst = real_fma_complex(neg_l, yj, *dst);
                        }
                    }
                }
                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let d = self.u_diag[j];
                    let (head, tail) = local.split_at_mut(j * bcols);
                    let row_j = &mut tail[..bcols];
                    for v in row_j.iter_mut() {
                        *v = checked_div_complex_by_real(*v, d)?;
                    }
                    for p in self.u_ptrs[j]..self.u_ptrs[j + 1] {
                        let i = self.u_indices[p].to_usize();
                        let neg_u = -self.u_values[p];
                        let row_i = &mut head[i * bcols..(i + 1) * bcols];
                        for (dst, &zj) in row_i.iter_mut().zip(row_j.iter()) {
                            *dst = real_fma_complex(neg_u, zj, *dst);
                        }
                    }
                }
                rhs[..total].copy_from_slice(&local[..total]);
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                local[..total].copy_from_slice(&rhs[..total]);
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let (head, tail) = local.split_at_mut(j * bcols);
                    let row_j = &mut tail[..bcols];
                    for p in self.u_ptrs[j]..self.u_ptrs[j + 1] {
                        let i = self.u_indices[p].to_usize();
                        let neg_u = -self.u_values[p];
                        let row_i = &head[i * bcols..(i + 1) * bcols];
                        for (dst, &src) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = real_fma_complex(neg_u, src, *dst);
                        }
                    }
                    let d = self.u_diag[j];
                    for v in row_j.iter_mut() {
                        *v = checked_div_complex_by_real(*v, d)?;
                    }
                }
                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let (head, tail) = local.split_at_mut((j + 1) * bcols);
                    let row_j = &mut head[j * bcols..(j + 1) * bcols];
                    for p in self.l_ptrs[j]..self.l_ptrs[j + 1] {
                        let i = self.l_indices[p].to_usize();
                        let neg_l = -self.l_values[p];
                        let src_off = (i - (j + 1)) * bcols;
                        let row_i = &tail[src_off..src_off + bcols];
                        for (dst, &src) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = real_fma_complex(neg_l, src, *dst);
                        }
                    }
                    for &v in row_j.iter() {
                        if !v.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                    }
                }
                for (i, &orig_r) in self.row_perm.iter().enumerate() {
                    rhs[orig_r * bcols..(orig_r + 1) * bcols]
                        .copy_from_slice(&local[i * bcols..(i + 1) * bcols]);
                }
            }
        }
        Ok(())
    }
}

impl<R: KernelReal, I: SparseIndex> NumericLu<R, I>
where
    Complex<R>: KernelScalar<Real = R>,
{
    /// Solve `op(A) * Z = B` in place for complex right-hand sides `B` using real LU factors
    /// in a single pass over `L` and `U` with **zero heap allocations**.
    pub fn solve_complex_in_place(
        &self,
        symbolic: &SymbolicLu<I>,
        mut rhs: MatrixViewMut<'_, Complex<R>>,
        trans: ConjTrans,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.n;
        self.check_factors(symbolic)?;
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

        let blk = SymbolicLu::<I>::rhs_block_width(nrhs, exec);
        if blk > 1 {
            let max_bs = symbolic.max_block_size();
            let batch_req =
                StackReq::new_aligned::<Complex<R>>(n * blk, LANE_ALIGN).and(if max_bs > 1 {
                    StackReq::new_aligned::<Complex<R>>(max_bs * blk, LANE_ALIGN)
                } else {
                    StackReq::EMPTY
                });
            if stack.can_hold(batch_req) {
                exec.record_batch();
                return self.solve_complex_in_place_batched(symbolic, rhs, trans, blk, exec, stack);
            }
        }

        let zero = Complex::<R>::ZERO;
        let (mut work, stack) = stack.make_aligned_with::<Complex<R>>(n, LANE_ALIGN, |_| zero);
        let max_bs = symbolic.max_block_size();
        let mut local_holder;
        let local_buf: &mut [Complex<R>] = if max_bs > 1 {
            local_holder = stack
                .make_aligned_with::<Complex<R>>(max_bs, LANE_ALIGN, |_| zero)
                .0;
            &mut local_holder
        } else {
            &mut []
        };

        let row_perm = symbolic.row_perm();
        let col_perm = symbolic.col_perm();

        for col in 0..nrhs {
            for i in 0..n {
                if !rhs[(i, col)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }

            match trans {
                ConjTrans::NoTrans => {
                    for (k, &orig_r) in row_perm.iter().enumerate() {
                        work[k] = rhs[(orig_r, col)];
                    }

                    for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks).rev() {
                        exec.check_cancelled()?;
                        let (start, end) = match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton(d),
                            ) => {
                                work[*offset] = checked_div_complex_by_real(work[*offset], *d)?;
                                (*offset, *offset + 1)
                            }
                            (
                                BlockSymbolic::Block { offset, size, .. },
                                BlockNumeric::Factor(bf),
                            ) => {
                                bf.solve_complex_slice(
                                    &mut work[*offset..*offset + *size],
                                    &mut local_buf[..*size],
                                    ConjTrans::NoTrans,
                                    exec,
                                )?;
                                (*offset, *offset + *size)
                            }
                            _ => return Err(SolveError::NonSquare),
                        };

                        for k in start..end {
                            let xk = work[k];
                            if xk == zero {
                                continue;
                            }
                            let neg_xk = -xk;
                            for p in symbolic.off_ptrs[k]..symbolic.off_ptrs[k + 1] {
                                let r = symbolic.off_rows[p].to_usize();
                                work[r] = real_fma_complex(self.off_values[p], neg_xk, work[r]);
                            }
                        }
                    }

                    for (k, &orig_c) in col_perm.iter().enumerate() {
                        rhs[(orig_c.to_usize(), col)] = work[k];
                    }
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    for (k, &orig_c) in col_perm.iter().enumerate() {
                        work[k] = rhs[(orig_c.to_usize(), col)];
                    }

                    for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks) {
                        exec.check_cancelled()?;
                        let (start, end) = match sb {
                            BlockSymbolic::Singleton { offset, .. } => (*offset, *offset + 1),
                            BlockSymbolic::Block { offset, size, .. } => (*offset, *offset + *size),
                        };

                        for k in start..end {
                            let mut sum = work[k];
                            for p in symbolic.off_ptrs[k]..symbolic.off_ptrs[k + 1] {
                                let r = symbolic.off_rows[p].to_usize();
                                sum = real_fma_complex(-self.off_values[p], work[r], sum);
                            }
                            work[k] = sum;
                        }

                        match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton(d),
                            ) => {
                                work[*offset] = checked_div_complex_by_real(work[*offset], *d)?;
                            }
                            (
                                BlockSymbolic::Block { offset, size, .. },
                                BlockNumeric::Factor(bf),
                            ) => {
                                bf.solve_complex_slice(
                                    &mut work[*offset..*offset + *size],
                                    &mut local_buf[..*size],
                                    trans,
                                    exec,
                                )?;
                            }
                            _ => return Err(SolveError::NonSquare),
                        }
                    }

                    for (k, &orig_r) in row_perm.iter().enumerate() {
                        rhs[(orig_r, col)] = work[k];
                    }
                }
            }
        }

        Ok(())
    }

    fn solve_complex_in_place_batched(
        &self,
        symbolic: &SymbolicLu<I>,
        mut rhs: MatrixViewMut<'_, Complex<R>>,
        trans: ConjTrans,
        blk: usize,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.n;
        let nrhs = rhs.ncols();
        let max_bs = symbolic.max_block_size();
        let zero = Complex::<R>::ZERO;
        let (mut work, stack) =
            stack.make_aligned_with::<Complex<R>>(n * blk, LANE_ALIGN, |_| zero);
        let mut local_holder;
        let local_buf: &mut [Complex<R>] = if max_bs > 1 {
            local_holder = stack
                .make_aligned_with::<Complex<R>>(max_bs * blk, LANE_ALIGN, |_| zero)
                .0;
            &mut local_holder
        } else {
            &mut []
        };

        let row_perm = symbolic.row_perm();
        let col_perm = symbolic.col_perm();

        for col0 in (0..nrhs).step_by(blk) {
            let bcols = blk.min(nrhs - col0);
            for i in 0..n {
                for c in 0..bcols {
                    if !rhs[(i, col0 + c)].is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                }
            }

            match trans {
                ConjTrans::NoTrans => {
                    for (k, &orig_r) in row_perm.iter().enumerate() {
                        let dst = &mut work[k * bcols..(k + 1) * bcols];
                        for c in 0..bcols {
                            dst[c] = rhs[(orig_r, col0 + c)];
                        }
                    }

                    for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks).rev() {
                        exec.check_cancelled()?;
                        let (start, end) = match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton(d),
                            ) => {
                                let row = &mut work[*offset * bcols..(*offset + 1) * bcols];
                                for v in row.iter_mut() {
                                    *v = checked_div_complex_by_real(*v, *d)?;
                                }
                                (*offset, *offset + 1)
                            }
                            (
                                BlockSymbolic::Block { offset, size, .. },
                                BlockNumeric::Factor(bf),
                            ) => {
                                bf.solve_complex_mat_block(
                                    &mut work[*offset * bcols..(*offset + *size) * bcols],
                                    bcols,
                                    &mut local_buf[..*size * bcols],
                                    ConjTrans::NoTrans,
                                    exec,
                                )?;
                                (*offset, *offset + *size)
                            }
                            _ => return Err(SolveError::NonSquare),
                        };

                        for k in start..end {
                            let (head, tail) = work.split_at_mut(k * bcols);
                            let row_k = &tail[..bcols];
                            for p in symbolic.off_ptrs[k]..symbolic.off_ptrs[k + 1] {
                                let r = symbolic.off_rows[p].to_usize();
                                let neg_off = -self.off_values[p];
                                let row_r = &mut head[r * bcols..(r + 1) * bcols];
                                for (dst, &xk) in row_r.iter_mut().zip(row_k.iter()) {
                                    *dst = real_fma_complex(neg_off, xk, *dst);
                                }
                            }
                        }
                    }

                    for (k, &orig_c) in col_perm.iter().enumerate() {
                        let src = &work[k * bcols..(k + 1) * bcols];
                        let oc = orig_c.to_usize();
                        for c in 0..bcols {
                            rhs[(oc, col0 + c)] = src[c];
                        }
                    }
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    for (k, &orig_c) in col_perm.iter().enumerate() {
                        let dst = &mut work[k * bcols..(k + 1) * bcols];
                        let oc = orig_c.to_usize();
                        for c in 0..bcols {
                            dst[c] = rhs[(oc, col0 + c)];
                        }
                    }

                    for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks) {
                        exec.check_cancelled()?;
                        let (start, end) = match sb {
                            BlockSymbolic::Singleton { offset, .. } => (*offset, *offset + 1),
                            BlockSymbolic::Block { offset, size, .. } => (*offset, *offset + *size),
                        };

                        for k in start..end {
                            let (head, tail) = work.split_at_mut(k * bcols);
                            let row_k = &mut tail[..bcols];
                            for p in symbolic.off_ptrs[k]..symbolic.off_ptrs[k + 1] {
                                let r = symbolic.off_rows[p].to_usize();
                                let neg_v = -self.off_values[p];
                                let row_r = &head[r * bcols..(r + 1) * bcols];
                                for (dst, &xr) in row_k.iter_mut().zip(row_r.iter()) {
                                    *dst = real_fma_complex(neg_v, xr, *dst);
                                }
                            }
                        }

                        match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton(d),
                            ) => {
                                let row = &mut work[*offset * bcols..(*offset + 1) * bcols];
                                for v in row.iter_mut() {
                                    *v = checked_div_complex_by_real(*v, *d)?;
                                }
                            }
                            (
                                BlockSymbolic::Block { offset, size, .. },
                                BlockNumeric::Factor(bf),
                            ) => {
                                bf.solve_complex_mat_block(
                                    &mut work[*offset * bcols..(*offset + *size) * bcols],
                                    bcols,
                                    &mut local_buf[..*size * bcols],
                                    trans,
                                    exec,
                                )?;
                            }
                            _ => return Err(SolveError::NonSquare),
                        }
                    }

                    for (k, &orig_r) in row_perm.iter().enumerate() {
                        let src = &work[k * bcols..(k + 1) * bcols];
                        for c in 0..bcols {
                            rhs[(orig_r, col0 + c)] = src[c];
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
