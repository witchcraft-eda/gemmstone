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

#[cold]
#[inline(never)]
fn checked_div_cold<T: KernelScalar>(v: T, diag: T) -> Result<T, SolveError> {
    checked_div_field(v, diag)
}

#[inline(always)]
fn div_diag_cached<T: KernelScalar>(v: T, diag: T, inv_diag: T) -> Result<T, SolveError> {
    if inv_diag != T::ZERO {
        let m = KernelScalar::mul_fast(v, inv_diag);

        if m.is_finite() && (m != T::ZERO || v == T::ZERO) {
            return Ok(m);
        }
    }

    checked_div_cold(v, diag)
}

#[inline]
fn div_row_cached<T: KernelScalar>(row: &mut [T], diag: T, inv_diag: T) -> Result<(), SolveError> {
    if inv_diag != T::ZERO {
        for v in row.iter_mut() {
            let orig = *v;
            let m = KernelScalar::mul_fast(orig, inv_diag);

            if m.is_finite() && (m != T::ZERO || orig == T::ZERO) {
                *v = m;
            } else {
                *v = checked_div_cold(orig, diag)?;
            }
        }

        return Ok(());
    }

    for v in row.iter_mut() {
        *v = checked_div_cold(*v, diag)?;
    }

    Ok(())
}

impl<T: KernelScalar, I: SparseIndex> BlockFactor<T, I> {
    /// Solve `L * U * x = local` (or `op(L * U) * x = local`) directly in place on `local[0..size]`
    /// after the caller has already applied `row_perm` (for `NoTrans`) or before unpermuting
    /// `row_perm` (for `Trans`/`ConjTrans`).
    fn solve_in_local(
        &self,
        local: &mut [T],
        trans: ConjTrans,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let n = self.size;
        let l_ptrs = &self.l_ptrs;
        let l_indices = &self.l_indices;
        let l_values = &self.l_values;
        let u_ptrs = &self.u_ptrs;
        let u_indices = &self.u_indices;
        let u_values = &self.u_values;
        let u_diag = &self.u_diag;
        let u_inv_diag = &self.u_inv_diag;

        match trans {
            ConjTrans::NoTrans => {
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let yj = local[j];

                    if yj == T::ZERO {
                        continue;
                    }

                    let neg_yj = -yj;
                    let ls = l_ptrs[j];
                    let le = l_ptrs[j + 1];

                    let (idx_chunks, idx_rem) = l_indices[ls..le].as_chunks::<4>();
                    let (val_chunks, val_rem) = l_values[ls..le].as_chunks::<4>();

                    for (&[i0, i1, i2, i3], &[l0, l1, l2, l3]) in
                        idx_chunks.iter().zip(val_chunks.iter())
                    {
                        let r0 = i0.to_usize();
                        let r1 = i1.to_usize();
                        let r2 = i2.to_usize();
                        let r3 = i3.to_usize();

                        local[r0] = Arithmetic::mul_add(l0, neg_yj, local[r0]);
                        local[r1] = Arithmetic::mul_add(l1, neg_yj, local[r1]);
                        local[r2] = Arithmetic::mul_add(l2, neg_yj, local[r2]);
                        local[r3] = Arithmetic::mul_add(l3, neg_yj, local[r3]);
                    }

                    for (&idx, &lv) in idx_rem.iter().zip(val_rem.iter()) {
                        let i = idx.to_usize();
                        local[i] = Arithmetic::mul_add(lv, neg_yj, local[i]);
                    }
                }

                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let zj = div_diag_cached(local[j], u_diag[j], u_inv_diag[j])?;
                    local[j] = zj;

                    if zj == T::ZERO {
                        continue;
                    }

                    let neg_zj = -zj;
                    let us = u_ptrs[j];
                    let ue = u_ptrs[j + 1];

                    let (idx_chunks, idx_rem) = u_indices[us..ue].as_chunks::<4>();
                    let (val_chunks, val_rem) = u_values[us..ue].as_chunks::<4>();

                    for (&[i0, i1, i2, i3], &[u0, u1, u2, u3]) in
                        idx_chunks.iter().zip(val_chunks.iter())
                    {
                        let r0 = i0.to_usize();
                        let r1 = i1.to_usize();
                        let r2 = i2.to_usize();
                        let r3 = i3.to_usize();

                        local[r0] = Arithmetic::mul_add(u0, neg_zj, local[r0]);
                        local[r1] = Arithmetic::mul_add(u1, neg_zj, local[r1]);
                        local[r2] = Arithmetic::mul_add(u2, neg_zj, local[r2]);
                        local[r3] = Arithmetic::mul_add(u3, neg_zj, local[r3]);
                    }

                    for (&idx, &uv) in idx_rem.iter().zip(val_rem.iter()) {
                        let i = idx.to_usize();
                        local[i] = Arithmetic::mul_add(uv, neg_zj, local[i]);
                    }
                }
            }
            ConjTrans::Trans => {
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let mut sum = local[j];
                    let us = u_ptrs[j];
                    let ue = u_ptrs[j + 1];

                    for (&idx, &uv) in u_indices[us..ue].iter().zip(&u_values[us..ue]) {
                        sum = Arithmetic::mul_add(-uv, local[idx.to_usize()], sum);
                    }

                    local[j] = div_diag_cached(sum, u_diag[j], u_inv_diag[j])?;
                }

                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let mut sum = local[j];
                    let ls = l_ptrs[j];
                    let le = l_ptrs[j + 1];

                    for (&idx, &lv) in l_indices[ls..le].iter().zip(&l_values[ls..le]) {
                        sum = Arithmetic::mul_add(-lv, local[idx.to_usize()], sum);
                    }

                    if !sum.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    local[j] = sum;
                }
            }
            ConjTrans::ConjTrans => {
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let mut sum = local[j];
                    let us = u_ptrs[j];
                    let ue = u_ptrs[j + 1];

                    for (&idx, &uv) in u_indices[us..ue].iter().zip(&u_values[us..ue]) {
                        sum = Arithmetic::mul_add(-uv.conj(), local[idx.to_usize()], sum);
                    }

                    local[j] = div_diag_cached(sum, u_diag[j].conj(), u_inv_diag[j].conj())?;
                }

                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let mut sum = local[j];
                    let ls = l_ptrs[j];
                    let le = l_ptrs[j + 1];

                    for (&idx, &lv) in l_indices[ls..le].iter().zip(&l_values[ls..le]) {
                        sum = Arithmetic::mul_add(-lv.conj(), local[idx.to_usize()], sum);
                    }

                    if !sum.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    local[j] = sum;
                }
            }
        }

        Ok(())
    }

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
                for (dst, &orig_r) in local[..n].iter_mut().zip(self.row_perm.iter()) {
                    *dst = rhs[orig_r];
                }

                self.solve_in_local(local, ConjTrans::NoTrans, exec)?;
                rhs[..n].copy_from_slice(&local[..n]);
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                local[..n].copy_from_slice(&rhs[..n]);
                self.solve_in_local(local, trans, exec)?;

                for (&orig_r, &val) in self.row_perm.iter().zip(local[..n].iter()) {
                    rhs[orig_r] = val;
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
        let l_ptrs = &self.l_ptrs;
        let l_indices = &self.l_indices;
        let l_values = &self.l_values;
        let u_ptrs = &self.u_ptrs;
        let u_indices = &self.u_indices;
        let u_values = &self.u_values;
        let u_diag = &self.u_diag;
        let u_inv_diag = &self.u_inv_diag;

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
                    let ls = l_ptrs[j];
                    let le = l_ptrs[j + 1];

                    for (&idx, &lv) in l_indices[ls..le].iter().zip(&l_values[ls..le]) {
                        let neg_l = -lv;
                        let dst_off = (idx.to_usize() - (j + 1)) * bcols;
                        let row_i = &mut tail[dst_off..dst_off + bcols];

                        for (dst, &yj) in row_i.iter_mut().zip(row_j.iter()) {
                            *dst = Arithmetic::mul_add(neg_l, yj, *dst);
                        }
                    }
                }

                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let (head, tail) = local.split_at_mut(j * bcols);
                    let row_j = &mut tail[..bcols];
                    div_row_cached(row_j, u_diag[j], u_inv_diag[j])?;

                    let us = u_ptrs[j];
                    let ue = u_ptrs[j + 1];

                    for (&idx, &uv) in u_indices[us..ue].iter().zip(&u_values[us..ue]) {
                        let neg_u = -uv;
                        let i = idx.to_usize();
                        let row_i = &mut head[i * bcols..(i + 1) * bcols];

                        for (dst, &zj) in row_i.iter_mut().zip(row_j.iter()) {
                            *dst = Arithmetic::mul_add(neg_u, zj, *dst);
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
                    let us = u_ptrs[j];
                    let ue = u_ptrs[j + 1];

                    for (&idx, &uv) in u_indices[us..ue].iter().zip(&u_values[us..ue]) {
                        let neg_u = if conj { -uv.conj() } else { -uv };
                        let i = idx.to_usize();
                        let row_i = &head[i * bcols..(i + 1) * bcols];

                        for (dst, &src) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = Arithmetic::mul_add(neg_u, src, *dst);
                        }
                    }

                    let (d, inv_d) = if conj {
                        (u_diag[j].conj(), u_inv_diag[j].conj())
                    } else {
                        (u_diag[j], u_inv_diag[j])
                    };
                    div_row_cached(row_j, d, inv_d)?;
                }

                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let (head, tail) = local.split_at_mut((j + 1) * bcols);
                    let row_j = &mut head[j * bcols..(j + 1) * bcols];
                    let ls = l_ptrs[j];
                    let le = l_ptrs[j + 1];

                    for (&idx, &lv) in l_indices[ls..le].iter().zip(&l_values[ls..le]) {
                        let neg_l = if conj { -lv.conj() } else { -lv };
                        let src_off = (idx.to_usize() - (j + 1)) * bcols;
                        let row_i = &tail[src_off..src_off + bcols];

                        for (dst, &src) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = Arithmetic::mul_add(neg_l, src, *dst);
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

            if exec.lanes() > 1
                && nrhs >= blk * 2
                && stack.can_hold(exec.fission_scratch_req(batch_req))
            {
                exec.record_batch();
                return self
                    .solve_in_place_batched_parallel(symbolic, rhs, trans, blk, exec, stack);
            }

            if stack.can_hold(batch_req) {
                exec.record_batch();
                return self.solve_in_place_batched(symbolic, rhs, trans, blk, exec, stack);
            }
        }

        let row_perm = symbolic.row_perm();
        let col_perm = symbolic.col_perm();

        // Fast path for single-block circuits: skip `work <-> local` double copies completely.
        if symbolic.blocks.len() == 1
            && let (
                BlockSymbolic::Block {
                    offset: 0, size, ..
                },
                BlockNumeric::Factor(bf),
            ) = (&symbolic.blocks[0], &self.blocks[0])
            && *size == n
        {
            let (mut local, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
            let unit_col_stride = rhs.layout().row_stride() == 1;

            for col in 0..nrhs {
                match trans {
                    ConjTrans::NoTrans => {
                        if unit_col_stride {
                            let mut col_view = rhs.column_mut(col)?;
                            let col_slice = col_view.as_mut_slice().expect("unit row stride");

                            for (dst, &local_r) in local.iter_mut().zip(bf.row_perm.iter()) {
                                let v = col_slice[row_perm[local_r]];

                                if !v.is_finite() {
                                    return Err(SolveError::NonFinite);
                                }

                                *dst = v;
                            }

                            bf.solve_in_local(&mut local, ConjTrans::NoTrans, exec)?;

                            for (&orig_c, &val) in col_perm.iter().zip(local.iter()) {
                                col_slice[orig_c.to_usize()] = val;
                            }
                        } else {
                            for (dst, &local_r) in local.iter_mut().zip(bf.row_perm.iter()) {
                                let v = rhs[(row_perm[local_r], col)];

                                if !v.is_finite() {
                                    return Err(SolveError::NonFinite);
                                }

                                *dst = v;
                            }

                            bf.solve_in_local(&mut local, ConjTrans::NoTrans, exec)?;

                            for (&orig_c, &val) in col_perm.iter().zip(local.iter()) {
                                rhs[(orig_c.to_usize(), col)] = val;
                            }
                        }
                    }
                    ConjTrans::Trans | ConjTrans::ConjTrans => {
                        if unit_col_stride {
                            let mut col_view = rhs.column_mut(col)?;
                            let col_slice = col_view.as_mut_slice().expect("unit row stride");

                            for (dst, &orig_c) in local.iter_mut().zip(col_perm.iter()) {
                                let v = col_slice[orig_c.to_usize()];

                                if !v.is_finite() {
                                    return Err(SolveError::NonFinite);
                                }

                                *dst = v;
                            }

                            bf.solve_in_local(&mut local, trans, exec)?;

                            for (&local_r, &val) in bf.row_perm.iter().zip(local.iter()) {
                                col_slice[row_perm[local_r]] = val;
                            }
                        } else {
                            for (dst, &orig_c) in local.iter_mut().zip(col_perm.iter()) {
                                let v = rhs[(orig_c.to_usize(), col)];

                                if !v.is_finite() {
                                    return Err(SolveError::NonFinite);
                                }

                                *dst = v;
                            }

                            bf.solve_in_local(&mut local, trans, exec)?;

                            for (&local_r, &val) in bf.row_perm.iter().zip(local.iter()) {
                                rhs[(row_perm[local_r], col)] = val;
                            }
                        }
                    }
                }
            }

            return Ok(());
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

        let unit_col_stride = rhs.layout().row_stride() == 1;
        let off_ptrs = &symbolic.off_ptrs;
        let off_rows = &symbolic.off_rows;
        let off_values = &self.off_values;

        for col in 0..nrhs {
            match trans {
                ConjTrans::NoTrans => {
                    if unit_col_stride {
                        let col_view = rhs.as_view().column(col)?;
                        let col_slice = col_view.as_slice().expect("unit row stride");

                        for (dst, &orig_r) in work.iter_mut().zip(row_perm.iter()) {
                            let v = col_slice[orig_r];

                            if !v.is_finite() {
                                return Err(SolveError::NonFinite);
                            }

                            *dst = v;
                        }
                    } else {
                        for (dst, &orig_r) in work.iter_mut().zip(row_perm.iter()) {
                            let v = rhs[(orig_r, col)];

                            if !v.is_finite() {
                                return Err(SolveError::NonFinite);
                            }

                            *dst = v;
                        }
                    }

                    for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks).rev() {
                        exec.check_cancelled()?;
                        let (start, end) = match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton { diag, inv_diag },
                            ) => {
                                work[*offset] = div_diag_cached(work[*offset], *diag, *inv_diag)?;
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
                            let os = off_ptrs[k];
                            let oe = off_ptrs[k + 1];

                            for (&row_idx, &ov) in off_rows[os..oe].iter().zip(&off_values[os..oe])
                            {
                                let r = row_idx.to_usize();
                                work[r] = Arithmetic::mul_add(ov, neg_xk, work[r]);
                            }
                        }
                    }

                    if unit_col_stride {
                        let mut col_view = rhs.column_mut(col)?;
                        let col_slice = col_view.as_mut_slice().expect("unit row stride");

                        for (&orig_c, &val) in col_perm.iter().zip(work.iter()) {
                            col_slice[orig_c.to_usize()] = val;
                        }
                    } else {
                        for (&orig_c, &val) in col_perm.iter().zip(work.iter()) {
                            rhs[(orig_c.to_usize(), col)] = val;
                        }
                    }
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let conj = trans == ConjTrans::ConjTrans;

                    if unit_col_stride {
                        let col_view = rhs.as_view().column(col)?;
                        let col_slice = col_view.as_slice().expect("unit row stride");

                        for (dst, &orig_c) in work.iter_mut().zip(col_perm.iter()) {
                            let v = col_slice[orig_c.to_usize()];

                            if !v.is_finite() {
                                return Err(SolveError::NonFinite);
                            }

                            *dst = v;
                        }
                    } else {
                        for (dst, &orig_c) in work.iter_mut().zip(col_perm.iter()) {
                            let v = rhs[(orig_c.to_usize(), col)];

                            if !v.is_finite() {
                                return Err(SolveError::NonFinite);
                            }

                            *dst = v;
                        }
                    }

                    for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks) {
                        exec.check_cancelled()?;
                        let (start, end) = match sb {
                            BlockSymbolic::Singleton { offset, .. } => (*offset, *offset + 1),
                            BlockSymbolic::Block { offset, size, .. } => (*offset, *offset + *size),
                        };

                        for k in start..end {
                            let mut sum = work[k];
                            let os = off_ptrs[k];
                            let oe = off_ptrs[k + 1];

                            if conj {
                                for (&row_idx, &ov) in
                                    off_rows[os..oe].iter().zip(&off_values[os..oe])
                                {
                                    sum = Arithmetic::mul_add(
                                        -ov.conj(),
                                        work[row_idx.to_usize()],
                                        sum,
                                    );
                                }
                            } else {
                                for (&row_idx, &ov) in
                                    off_rows[os..oe].iter().zip(&off_values[os..oe])
                                {
                                    sum = Arithmetic::mul_add(-ov, work[row_idx.to_usize()], sum);
                                }
                            }

                            work[k] = sum;
                        }

                        match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton { diag, inv_diag },
                            ) => {
                                let (d_op, inv_op) = if conj {
                                    (diag.conj(), inv_diag.conj())
                                } else {
                                    (*diag, *inv_diag)
                                };
                                work[*offset] = div_diag_cached(work[*offset], d_op, inv_op)?;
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

                    if unit_col_stride {
                        let mut col_view = rhs.column_mut(col)?;
                        let col_slice = col_view.as_mut_slice().expect("unit row stride");

                        for (&orig_r, &val) in row_perm.iter().zip(work.iter()) {
                            col_slice[orig_r] = val;
                        }
                    } else {
                        for (&orig_r, &val) in row_perm.iter().zip(work.iter()) {
                            rhs[(orig_r, col)] = val;
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn solve_in_place_batched_parallel(
        &self,
        symbolic: &SymbolicLu<I>,
        rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
        blk: usize,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let nrhs = rhs.ncols();

        if exec.lanes() <= 1 || nrhs < blk * 2 {
            return self.solve_in_place_batched(symbolic, rhs, trans, blk, exec, stack);
        }

        let num_blocks = nrhs.div_ceil(blk);
        let mid_cols = (num_blocks / 2) * blk;
        let (left, right) = rhs.split_at_columns(mid_cols)?;
        let (rl, rr) = exec.join(
            stack,
            |le, ls| self.solve_in_place_batched_parallel(symbolic, left, trans, blk, le, ls),
            |re, rs| self.solve_in_place_batched_parallel(symbolic, right, trans, blk, re, rs),
        );
        rl?;
        rr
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
        let off_ptrs = &symbolic.off_ptrs;
        let off_rows = &symbolic.off_rows;
        let off_values = &self.off_values;

        for col0 in (0..nrhs).step_by(blk) {
            let bcols = blk.min(nrhs - col0);

            match trans {
                ConjTrans::NoTrans => {
                    for (k, &orig_r) in row_perm.iter().enumerate() {
                        let dst = &mut work[k * bcols..(k + 1) * bcols];

                        for c in 0..bcols {
                            let v = rhs[(orig_r, col0 + c)];

                            if !v.is_finite() {
                                return Err(SolveError::NonFinite);
                            }

                            dst[c] = v;
                        }
                    }

                    for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks).rev() {
                        exec.check_cancelled()?;
                        let (start, end) = match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton { diag, inv_diag },
                            ) => {
                                let row = &mut work[*offset * bcols..(*offset + 1) * bcols];
                                div_row_cached(row, *diag, *inv_diag)?;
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
                            let os = off_ptrs[k];
                            let oe = off_ptrs[k + 1];

                            for (&row_idx, &ov) in off_rows[os..oe].iter().zip(&off_values[os..oe])
                            {
                                let neg_off = -ov;
                                let r = row_idx.to_usize();
                                let row_r = &mut head[r * bcols..(r + 1) * bcols];

                                for (dst, &xk) in row_r.iter_mut().zip(row_k.iter()) {
                                    *dst = Arithmetic::mul_add(neg_off, xk, *dst);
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
                            let v = rhs[(oc, col0 + c)];

                            if !v.is_finite() {
                                return Err(SolveError::NonFinite);
                            }

                            dst[c] = v;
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
                            let os = off_ptrs[k];
                            let oe = off_ptrs[k + 1];

                            for (&row_idx, &ov) in off_rows[os..oe].iter().zip(&off_values[os..oe])
                            {
                                let neg_v = if conj { -ov.conj() } else { -ov };
                                let r = row_idx.to_usize();
                                let row_r = &head[r * bcols..(r + 1) * bcols];

                                for (dst, &xr) in row_k.iter_mut().zip(row_r.iter()) {
                                    *dst = Arithmetic::mul_add(neg_v, xr, *dst);
                                }
                            }
                        }

                        match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton { diag, inv_diag },
                            ) => {
                                let (d_op, inv_op) = if conj {
                                    (diag.conj(), inv_diag.conj())
                                } else {
                                    (*diag, *inv_diag)
                                };
                                let row = &mut work[*offset * bcols..(*offset + 1) * bcols];
                                div_row_cached(row, d_op, inv_op)?;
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

#[cold]
#[inline(never)]
fn checked_div_complex_by_real<R: KernelReal>(
    num: Complex<R>,
    den: R,
) -> Result<Complex<R>, SolveError> {
    Ok(Complex::new(
        checked_div_field(num.re, den)?,
        checked_div_field(num.im, den)?,
    ))
}

#[inline(always)]
fn div_complex_by_real_cached<R: KernelReal>(
    num: Complex<R>,
    den: R,
    inv_den: R,
) -> Result<Complex<R>, SolveError> {
    if inv_den != R::ZERO {
        let re = KernelScalar::mul_fast(num.re, inv_den);
        let im = KernelScalar::mul_fast(num.im, inv_den);

        if re.is_finite()
            && im.is_finite()
            && (re != R::ZERO || num.re == R::ZERO)
            && (im != R::ZERO || num.im == R::ZERO)
        {
            return Ok(Complex::new(re, im));
        }
    }

    checked_div_complex_by_real(num, den)
}

#[inline]
fn div_complex_row_by_real_cached<R: KernelReal>(
    row: &mut [Complex<R>],
    den: R,
    inv_den: R,
) -> Result<(), SolveError> {
    for v in row.iter_mut() {
        *v = div_complex_by_real_cached(*v, den, inv_den)?;
    }

    Ok(())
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
        let l_ptrs = &self.l_ptrs;
        let l_indices = &self.l_indices;
        let l_values = &self.l_values;
        let u_ptrs = &self.u_ptrs;
        let u_indices = &self.u_indices;
        let u_values = &self.u_values;
        let u_diag = &self.u_diag;
        let u_inv_diag = &self.u_inv_diag;

        match trans {
            ConjTrans::NoTrans => {
                for (dst, &orig_r) in local[..n].iter_mut().zip(self.row_perm.iter()) {
                    *dst = rhs[orig_r];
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
                    let ls = l_ptrs[j];
                    let le = l_ptrs[j + 1];

                    for (&idx, &lv) in l_indices[ls..le].iter().zip(&l_values[ls..le]) {
                        let i = idx.to_usize();
                        local[i] = real_fma_complex(lv, neg_yj, local[i]);
                    }
                }

                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let zj = div_complex_by_real_cached(local[j], u_diag[j], u_inv_diag[j])?;
                    local[j] = zj;

                    if zj == zero {
                        continue;
                    }

                    let neg_zj = -zj;
                    let us = u_ptrs[j];
                    let ue = u_ptrs[j + 1];

                    for (&idx, &uv) in u_indices[us..ue].iter().zip(&u_values[us..ue]) {
                        let i = idx.to_usize();
                        local[i] = real_fma_complex(uv, neg_zj, local[i]);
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
                    let us = u_ptrs[j];
                    let ue = u_ptrs[j + 1];

                    for (&idx, &uv) in u_indices[us..ue].iter().zip(&u_values[us..ue]) {
                        sum = real_fma_complex(-uv, local[idx.to_usize()], sum);
                    }

                    local[j] = div_complex_by_real_cached(sum, u_diag[j], u_inv_diag[j])?;
                }

                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let mut sum = local[j];
                    let ls = l_ptrs[j];
                    let le = l_ptrs[j + 1];

                    for (&idx, &lv) in l_indices[ls..le].iter().zip(&l_values[ls..le]) {
                        sum = real_fma_complex(-lv, local[idx.to_usize()], sum);
                    }

                    if !sum.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    local[j] = sum;
                }

                for (&orig_r, &val) in self.row_perm.iter().zip(local[..n].iter()) {
                    rhs[orig_r] = val;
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
        let l_ptrs = &self.l_ptrs;
        let l_indices = &self.l_indices;
        let l_values = &self.l_values;
        let u_ptrs = &self.u_ptrs;
        let u_indices = &self.u_indices;
        let u_values = &self.u_values;
        let u_diag = &self.u_diag;
        let u_inv_diag = &self.u_inv_diag;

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
                    let ls = l_ptrs[j];
                    let le = l_ptrs[j + 1];

                    for (&idx, &lv) in l_indices[ls..le].iter().zip(&l_values[ls..le]) {
                        let neg_l = -lv;
                        let dst_off = (idx.to_usize() - (j + 1)) * bcols;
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

                    let (head, tail) = local.split_at_mut(j * bcols);
                    let row_j = &mut tail[..bcols];
                    div_complex_row_by_real_cached(row_j, u_diag[j], u_inv_diag[j])?;

                    let us = u_ptrs[j];
                    let ue = u_ptrs[j + 1];

                    for (&idx, &uv) in u_indices[us..ue].iter().zip(&u_values[us..ue]) {
                        let neg_u = -uv;
                        let i = idx.to_usize();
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
                    let us = u_ptrs[j];
                    let ue = u_ptrs[j + 1];

                    for (&idx, &uv) in u_indices[us..ue].iter().zip(&u_values[us..ue]) {
                        let neg_u = -uv;
                        let i = idx.to_usize();
                        let row_i = &head[i * bcols..(i + 1) * bcols];

                        for (dst, &src) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = real_fma_complex(neg_u, src, *dst);
                        }
                    }

                    div_complex_row_by_real_cached(row_j, u_diag[j], u_inv_diag[j])?;
                }

                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let (head, tail) = local.split_at_mut((j + 1) * bcols);
                    let row_j = &mut head[j * bcols..(j + 1) * bcols];
                    let ls = l_ptrs[j];
                    let le = l_ptrs[j + 1];

                    for (&idx, &lv) in l_indices[ls..le].iter().zip(&l_values[ls..le]) {
                        let neg_l = -lv;
                        let src_off = (idx.to_usize() - (j + 1)) * bcols;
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

            if exec.lanes() > 1
                && nrhs >= blk * 2
                && stack.can_hold(exec.fission_scratch_req(batch_req))
            {
                exec.record_batch();
                return self.solve_complex_in_place_batched_parallel(
                    symbolic, rhs, trans, blk, exec, stack,
                );
            }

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
        let off_ptrs = &symbolic.off_ptrs;
        let off_rows = &symbolic.off_rows;
        let off_values = &self.off_values;
        let unit_col_stride = rhs.layout().row_stride() == 1;

        for col in 0..nrhs {
            match trans {
                ConjTrans::NoTrans => {
                    if unit_col_stride {
                        let col_view = rhs.as_view().column(col)?;
                        let col_slice = col_view.as_slice().expect("unit row stride");

                        for (dst, &orig_r) in work.iter_mut().zip(row_perm.iter()) {
                            let v = col_slice[orig_r];

                            if !v.is_finite() {
                                return Err(SolveError::NonFinite);
                            }

                            *dst = v;
                        }
                    } else {
                        for (dst, &orig_r) in work.iter_mut().zip(row_perm.iter()) {
                            let v = rhs[(orig_r, col)];

                            if !v.is_finite() {
                                return Err(SolveError::NonFinite);
                            }

                            *dst = v;
                        }
                    }

                    for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks).rev() {
                        exec.check_cancelled()?;
                        let (start, end) = match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton { diag, inv_diag },
                            ) => {
                                work[*offset] =
                                    div_complex_by_real_cached(work[*offset], *diag, *inv_diag)?;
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
                            let os = off_ptrs[k];
                            let oe = off_ptrs[k + 1];

                            for (&row_idx, &ov) in off_rows[os..oe].iter().zip(&off_values[os..oe])
                            {
                                let r = row_idx.to_usize();
                                work[r] = real_fma_complex(ov, neg_xk, work[r]);
                            }
                        }
                    }

                    if unit_col_stride {
                        let mut col_view = rhs.column_mut(col)?;
                        let col_slice = col_view.as_mut_slice().expect("unit row stride");

                        for (&orig_c, &val) in col_perm.iter().zip(work.iter()) {
                            col_slice[orig_c.to_usize()] = val;
                        }
                    } else {
                        for (&orig_c, &val) in col_perm.iter().zip(work.iter()) {
                            rhs[(orig_c.to_usize(), col)] = val;
                        }
                    }
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    if unit_col_stride {
                        let col_view = rhs.as_view().column(col)?;
                        let col_slice = col_view.as_slice().expect("unit row stride");

                        for (dst, &orig_c) in work.iter_mut().zip(col_perm.iter()) {
                            let v = col_slice[orig_c.to_usize()];

                            if !v.is_finite() {
                                return Err(SolveError::NonFinite);
                            }

                            *dst = v;
                        }
                    } else {
                        for (dst, &orig_c) in work.iter_mut().zip(col_perm.iter()) {
                            let v = rhs[(orig_c.to_usize(), col)];

                            if !v.is_finite() {
                                return Err(SolveError::NonFinite);
                            }

                            *dst = v;
                        }
                    }

                    for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks) {
                        exec.check_cancelled()?;
                        let (start, end) = match sb {
                            BlockSymbolic::Singleton { offset, .. } => (*offset, *offset + 1),
                            BlockSymbolic::Block { offset, size, .. } => (*offset, *offset + *size),
                        };

                        for k in start..end {
                            let mut sum = work[k];
                            let os = off_ptrs[k];
                            let oe = off_ptrs[k + 1];

                            for (&row_idx, &ov) in off_rows[os..oe].iter().zip(&off_values[os..oe])
                            {
                                sum = real_fma_complex(-ov, work[row_idx.to_usize()], sum);
                            }

                            work[k] = sum;
                        }

                        match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton { diag, inv_diag },
                            ) => {
                                work[*offset] =
                                    div_complex_by_real_cached(work[*offset], *diag, *inv_diag)?;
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

                    if unit_col_stride {
                        let mut col_view = rhs.column_mut(col)?;
                        let col_slice = col_view.as_mut_slice().expect("unit row stride");

                        for (&orig_r, &val) in row_perm.iter().zip(work.iter()) {
                            col_slice[orig_r] = val;
                        }
                    } else {
                        for (&orig_r, &val) in row_perm.iter().zip(work.iter()) {
                            rhs[(orig_r, col)] = val;
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn solve_complex_in_place_batched_parallel(
        &self,
        symbolic: &SymbolicLu<I>,
        rhs: MatrixViewMut<'_, Complex<R>>,
        trans: ConjTrans,
        blk: usize,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let nrhs = rhs.ncols();

        if exec.lanes() <= 1 || nrhs < blk * 2 {
            return self.solve_complex_in_place_batched(symbolic, rhs, trans, blk, exec, stack);
        }

        let num_blocks = nrhs.div_ceil(blk);
        let mid_cols = (num_blocks / 2) * blk;
        let (left, right) = rhs.split_at_columns(mid_cols)?;
        let (rl, rr) = exec.join(
            stack,
            |le, ls| {
                self.solve_complex_in_place_batched_parallel(symbolic, left, trans, blk, le, ls)
            },
            |re, rs| {
                self.solve_complex_in_place_batched_parallel(symbolic, right, trans, blk, re, rs)
            },
        );
        rl?;
        rr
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
        let off_ptrs = &symbolic.off_ptrs;
        let off_rows = &symbolic.off_rows;
        let off_values = &self.off_values;

        for col0 in (0..nrhs).step_by(blk) {
            let bcols = blk.min(nrhs - col0);

            match trans {
                ConjTrans::NoTrans => {
                    for (k, &orig_r) in row_perm.iter().enumerate() {
                        let dst = &mut work[k * bcols..(k + 1) * bcols];

                        for c in 0..bcols {
                            let v = rhs[(orig_r, col0 + c)];

                            if !v.is_finite() {
                                return Err(SolveError::NonFinite);
                            }

                            dst[c] = v;
                        }
                    }

                    for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks).rev() {
                        exec.check_cancelled()?;
                        let (start, end) = match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton { diag, inv_diag },
                            ) => {
                                let row = &mut work[*offset * bcols..(*offset + 1) * bcols];
                                div_complex_row_by_real_cached(row, *diag, *inv_diag)?;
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
                            let os = off_ptrs[k];
                            let oe = off_ptrs[k + 1];

                            for (&row_idx, &ov) in off_rows[os..oe].iter().zip(&off_values[os..oe])
                            {
                                let neg_off = -ov;
                                let r = row_idx.to_usize();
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
                            let v = rhs[(oc, col0 + c)];

                            if !v.is_finite() {
                                return Err(SolveError::NonFinite);
                            }

                            dst[c] = v;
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
                            let os = off_ptrs[k];
                            let oe = off_ptrs[k + 1];

                            for (&row_idx, &ov) in off_rows[os..oe].iter().zip(&off_values[os..oe])
                            {
                                let neg_v = -ov;
                                let r = row_idx.to_usize();
                                let row_r = &head[r * bcols..(r + 1) * bcols];

                                for (dst, &xr) in row_k.iter_mut().zip(row_r.iter()) {
                                    *dst = real_fma_complex(neg_v, xr, *dst);
                                }
                            }
                        }

                        match (sb, nb) {
                            (
                                BlockSymbolic::Singleton { offset, .. },
                                BlockNumeric::Singleton { diag, inv_diag },
                            ) => {
                                let row = &mut work[*offset * bcols..(*offset + 1) * bcols];
                                div_complex_row_by_real_cached(row, *diag, *inv_diag)?;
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
