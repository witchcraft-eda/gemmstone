//! Zero-allocation Cluster Mode + trapezoid-sliced `(R_k | T_k)` parallel solve kernels for
//! [`super::HybridParallelTrsv`].
#![forbid(unsafe_code)]

use super::{HybridParallelTrsv, NONE};
use crate::compressed::CompressedView;
use crate::index::SparseIndex;
use gemmstone_core::{
    Arithmetic, ConjTrans, Diag, Executor, KernelScalar, LANE_ALIGN, MemStack, Side, SolveError,
    VectorView, VectorViewMut, checked_div_field,
};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

impl HybridParallelTrsv {
    pub(super) fn solve_in_place_impl<T: KernelScalar, I: SparseIndex>(
        &self,
        a: CompressedView<'_, T, I>,
        diag: Diag,
        mut rhs: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        self.validate_matrix(a)?;

        if rhs.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (rhs.len(), 1),
            });
        }

        if self.n == 0 {
            return Ok(());
        }

        for v in rhs.as_view().iter() {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let vals = a.values();
        let conj = matches!(self.trans, ConjTrans::ConjTrans);

        if let Some(rhs_slice) = rhs.as_mut_slice() {
            match self.eff_side {
                Side::Lower => {
                    self.solve_sparse_top_left(vals, diag, conj, rhs_slice, exec, stack)?;
                    self.solve_dense_corner_lower(vals, diag, conj, rhs_slice, exec)?;
                }
                Side::Upper => {
                    self.solve_dense_corner_upper(vals, diag, conj, rhs_slice, exec)?;
                    self.apply_upper_coupling_u01(vals, conj, rhs_slice, exec)?;
                    self.solve_sparse_top_left(vals, diag, conj, rhs_slice, exec, stack)?;
                }
            }

            return Ok(());
        }

        // Strided `VectorViewMut` fallback (zero-alloc sequential solve reusing pre-indexed deps).
        match self.eff_side {
            Side::Lower => {
                for r in 0..self.n {
                    let v = self.solve_single_row_view(r, vals, diag, conj, rhs.as_view())?;
                    rhs[r] = v;
                }
            }
            Side::Upper => {
                for r in (0..self.n).rev() {
                    let v = self.solve_single_row_view(r, vals, diag, conj, rhs.as_view())?;
                    rhs[r] = v;
                }
            }
        }

        Ok(())
    }

    fn validate_matrix<T: KernelScalar, I: SparseIndex>(
        &self,
        a: CompressedView<'_, T, I>,
    ) -> Result<(), SolveError> {
        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        if a.nrows() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, self.n),
                actual: a.shape(),
            });
        }

        if a.major() != self.major || a.nnz() != self.nnz || a.pattern_hash() != self.pattern_hash {
            return Err(SolveError::SymbolicMismatch);
        }

        Ok(())
    }

    fn solve_sparse_top_left<T: KernelScalar>(
        &self,
        vals: &[T],
        diag: Diag,
        conj: bool,
        rhs: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let num_levels = self.sparse_level_ptrs.len().saturating_sub(1);

        if num_levels == 0 {
            return Ok(());
        }

        let need = self.scratch_req::<T>();

        if !stack.can_hold(need) {
            return Err(SolveError::InsufficientScratch {
                required_bytes: need.size_bytes(),
                available_bytes: stack.len_bytes(),
            });
        }

        let (mut level_out, _) =
            stack.make_aligned_with::<T>(self.max_cluster_width, LANE_ALIGN, |_| T::ZERO);
        let lanes = exec.lanes();

        for lvl in 0..num_levels {
            exec.check_cancelled()?;

            let start = self.sparse_level_ptrs[lvl];
            let end = self.sparse_level_ptrs[lvl + 1];
            let nodes = &self.sparse_level_nodes[start..end];
            let work = self.sparse_level_work[lvl];

            // Wide levels run in parallel Cluster Mode; narrow tail levels execute sequentially
            // directly in place (zero pipelining or synchronization overhead).
            if lanes > 1 && nodes.len() >= self.cluster_min_width && work >= self.cluster_min_work {
                let out_slice = &mut level_out[..nodes.len()];
                let min_chunk = (nodes.len() / (lanes * 4)).max(8);
                let failed = AtomicBool::new(false);
                let rhs_ro: &[T] = &*rhs;

                eval_cluster_nodes(
                    self, nodes, out_slice, vals, diag, conj, rhs_ro, min_chunk, &failed, exec,
                )?;

                for (&r, &val) in nodes.iter().zip(out_slice.iter()) {
                    rhs[r] = val;
                }
            } else {
                for &r in nodes {
                    let val = self.solve_sparse_row_slice(r, vals, diag, conj, rhs)?;
                    rhs[r] = val;
                }
            }
        }

        Ok(())
    }

    fn solve_dense_corner_lower<T: KernelScalar>(
        &self,
        vals: &[T],
        diag: Diag,
        conj: bool,
        rhs: &mut [T],
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        for slice in &self.slices {
            exec.check_cancelled()?;

            let s_k = slice.row_start;
            let e_k = slice.row_end;

            if s_k >= e_k {
                continue;
            }

            // 1. Parallel SpMV on rectangular `R_k` (`c < s_k`) updating `rhs[s_k..e_k]` in place.
            if slice.rect_nnz > 0 {
                let (x_prev, rhs_cur) = rhs.split_at_mut(s_k);
                let rhs_slice = &mut rhs_cur[..(e_k - s_k)];
                let failed = AtomicBool::new(false);
                let min_rows = ((e_k - s_k) / (exec.lanes() * 4)).max(4);

                spmv_rect_lower_chunk(
                    self, s_k, e_k, rhs_slice, x_prev, vals, conj, min_rows, &failed, exec,
                )?;
            }

            // 2. Sequential triangular solve on diagonal triangle `T_k` (`s_k <= c < r`).
            for r in s_k..e_k {
                let split = self.row_dep_split[r];
                let end = self.row_dep_ptrs[r + 1];
                let mut sum = rhs[r];

                for (&c, &off) in self.row_dep_cols[split..end]
                    .iter()
                    .zip(&self.row_dep_val_offsets[split..end])
                {
                    let v_raw = vals[off];

                    if !v_raw.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    let v = apply_conj(v_raw, conj);
                    sum = Arithmetic::mul_add(-v, rhs[c], sum);
                }

                rhs[r] = finalize_diag(r, sum, vals, &self.row_diag_offset, diag, conj)?;
            }
        }

        Ok(())
    }

    fn solve_dense_corner_upper<T: KernelScalar>(
        &self,
        vals: &[T],
        diag: Diag,
        conj: bool,
        rhs: &mut [T],
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        for slice in self.slices.iter().rev() {
            exec.check_cancelled()?;

            let s_k = slice.row_start;
            let e_k = slice.row_end;

            if s_k >= e_k {
                continue;
            }

            // 1. Parallel SpMV on rectangular `R_k` (`c >= e_k`) updating `rhs[s_k..e_k]` in place.
            if slice.rect_nnz > 0 && e_k < self.n {
                let (head, x_after) = rhs.split_at_mut(e_k);
                let rhs_slice = &mut head[s_k..e_k];
                let failed = AtomicBool::new(false);
                let min_rows = ((e_k - s_k) / (exec.lanes() * 4)).max(4);

                spmv_rect_upper_chunk(
                    self, s_k, e_k, e_k, rhs_slice, x_after, vals, conj, min_rows, &failed, exec,
                )?;
            }

            // 2. Sequential backward triangular solve on `T_k` (`r < c < e_k`).
            for r in (s_k..e_k).rev() {
                let start = self.row_dep_ptrs[r];
                let split = self.row_dep_split[r];
                let mut sum = rhs[r];

                for (&c, &off) in self.row_dep_cols[start..split]
                    .iter()
                    .zip(&self.row_dep_val_offsets[start..split])
                {
                    let v_raw = vals[off];

                    if !v_raw.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    let v = apply_conj(v_raw, conj);
                    sum = Arithmetic::mul_add(-v, rhs[c], sum);
                }

                rhs[r] = finalize_diag(r, sum, vals, &self.row_diag_offset, diag, conj)?;
            }
        }

        Ok(())
    }

    fn apply_upper_coupling_u01<T: KernelScalar>(
        &self,
        vals: &[T],
        conj: bool,
        rhs: &mut [T],
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let p0 = self.split_index;

        if p0 == 0 || p0 >= self.n {
            return Ok(());
        }

        let (rhs_top, x_bot) = rhs.split_at_mut(p0);
        let failed = AtomicBool::new(false);
        let min_rows = (p0 / (exec.lanes() * 4)).max(8);

        spmv_rect_upper_chunk(
            self, 0, p0, p0, rhs_top, x_bot, vals, conj, min_rows, &failed, exec,
        )
    }

    #[inline]
    fn solve_sparse_row_slice<T: KernelScalar>(
        &self,
        r: usize,
        vals: &[T],
        diag: Diag,
        conj: bool,
        rhs: &[T],
    ) -> Result<T, SolveError> {
        let start = self.row_dep_ptrs[r];
        let end = match self.eff_side {
            Side::Lower => self.row_dep_ptrs[r + 1],
            Side::Upper => self.row_dep_split[r],
        };

        let mut sum = rhs[r];

        for (&c, &off) in self.row_dep_cols[start..end]
            .iter()
            .zip(&self.row_dep_val_offsets[start..end])
        {
            let v_raw = vals[off];

            if !v_raw.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let v = apply_conj(v_raw, conj);
            sum = Arithmetic::mul_add(-v, rhs[c], sum);
        }

        finalize_diag(r, sum, vals, &self.row_diag_offset, diag, conj)
    }

    #[inline]
    fn solve_single_row_view<T: KernelScalar>(
        &self,
        r: usize,
        vals: &[T],
        diag: Diag,
        conj: bool,
        rhs: VectorView<'_, T>,
    ) -> Result<T, SolveError> {
        let start = self.row_dep_ptrs[r];
        let end = self.row_dep_ptrs[r + 1];
        let mut sum = rhs[r];

        for (&c, &off) in self.row_dep_cols[start..end]
            .iter()
            .zip(&self.row_dep_val_offsets[start..end])
        {
            let v_raw = vals[off];

            if !v_raw.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let v = apply_conj(v_raw, conj);
            sum = Arithmetic::mul_add(-v, rhs[c], sum);
        }

        finalize_diag(r, sum, vals, &self.row_diag_offset, diag, conj)
    }
}

#[inline(always)]
fn apply_conj<T: KernelScalar>(x: T, conj: bool) -> T {
    if conj { x.conj() } else { x }
}

#[inline]
fn finalize_diag<T: KernelScalar>(
    r: usize,
    sum: T,
    vals: &[T],
    row_diag_offset: &[usize],
    diag: Diag,
    conj: bool,
) -> Result<T, SolveError> {
    match diag {
        Diag::Unit => {
            if !sum.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            Ok(sum)
        }
        Diag::NonUnit => {
            let off = row_diag_offset[r];

            if off == NONE {
                return Err(SolveError::singular(r));
            }

            let d_raw = vals[off];

            if !d_raw.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let d = apply_conj(d_raw, conj);

            if d == T::ZERO {
                return Err(SolveError::singular(r));
            }

            checked_div_field(sum, d)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_cluster_nodes<T: KernelScalar>(
    sched: &HybridParallelTrsv,
    nodes: &[usize],
    out: &mut [T],
    vals: &[T],
    diag: Diag,
    conj: bool,
    rhs_ro: &[T],
    min_chunk: usize,
    failed: &AtomicBool,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    if failed.load(AtomicOrdering::Relaxed) {
        return Ok(());
    }

    if exec.lanes() > 1 && nodes.len() > min_chunk {
        let mid = nodes.len() / 2;
        let (n_lo, n_hi) = nodes.split_at(mid);
        let (o_lo, o_hi) = out.split_at_mut(mid);
        let mut empty = [];
        let (r_lo, r_hi) = exec.join(
            MemStack::new(&mut empty),
            |e, _| {
                eval_cluster_nodes(
                    sched, n_lo, o_lo, vals, diag, conj, rhs_ro, min_chunk, failed, e,
                )
            },
            |e, _| {
                eval_cluster_nodes(
                    sched, n_hi, o_hi, vals, diag, conj, rhs_ro, min_chunk, failed, e,
                )
            },
        );
        r_lo?;
        r_hi?;
        return Ok(());
    }

    for (idx, (&r, dst)) in nodes.iter().zip(out.iter_mut()).enumerate() {
        if idx.is_multiple_of(64) {
            if failed.load(AtomicOrdering::Relaxed) {
                return Ok(());
            }

            if exec.is_cancelled() {
                failed.store(true, AtomicOrdering::Relaxed);
                return Err(SolveError::Cancelled);
            }
        }

        match sched.solve_sparse_row_slice(r, vals, diag, conj, rhs_ro) {
            Ok(v) => *dst = v,
            Err(err) => {
                failed.store(true, AtomicOrdering::Relaxed);
                return Err(err);
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn spmv_rect_lower_chunk<T: KernelScalar>(
    sched: &HybridParallelTrsv,
    row_start: usize,
    row_end: usize,
    rhs_chunk: &mut [T],
    x_prev: &[T],
    vals: &[T],
    conj: bool,
    min_rows: usize,
    failed: &AtomicBool,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    if failed.load(AtomicOrdering::Relaxed) {
        return Ok(());
    }

    let len = row_end - row_start;

    if exec.lanes() > 1 && len > min_rows {
        let mid = len / 2;
        let (r_lo, r_hi) = rhs_chunk.split_at_mut(mid);
        let mut empty = [];
        let (res_l, res_r) = exec.join(
            MemStack::new(&mut empty),
            |e, _| {
                spmv_rect_lower_chunk(
                    sched,
                    row_start,
                    row_start + mid,
                    r_lo,
                    x_prev,
                    vals,
                    conj,
                    min_rows,
                    failed,
                    e,
                )
            },
            |e, _| {
                spmv_rect_lower_chunk(
                    sched,
                    row_start + mid,
                    row_end,
                    r_hi,
                    x_prev,
                    vals,
                    conj,
                    min_rows,
                    failed,
                    e,
                )
            },
        );
        res_l?;
        res_r?;
        return Ok(());
    }

    for (local, slot) in rhs_chunk.iter_mut().enumerate() {
        let r = row_start + local;

        if local.is_multiple_of(32) && failed.load(AtomicOrdering::Relaxed) {
            return Ok(());
        }

        let start = sched.row_dep_ptrs[r];
        let split = sched.row_dep_split[r];
        let mut sum = *slot;

        for (&c, &off) in sched.row_dep_cols[start..split]
            .iter()
            .zip(&sched.row_dep_val_offsets[start..split])
        {
            let v_raw = vals[off];

            if !v_raw.is_finite() {
                failed.store(true, AtomicOrdering::Relaxed);
                return Err(SolveError::NonFinite);
            }

            let v = apply_conj(v_raw, conj);
            sum = Arithmetic::mul_add(-v, x_prev[c], sum);
        }

        *slot = sum;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn spmv_rect_upper_chunk<T: KernelScalar>(
    sched: &HybridParallelTrsv,
    row_start: usize,
    row_end: usize,
    x_base_col: usize,
    rhs_chunk: &mut [T],
    x_after: &[T],
    vals: &[T],
    conj: bool,
    min_rows: usize,
    failed: &AtomicBool,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    if failed.load(AtomicOrdering::Relaxed) {
        return Ok(());
    }

    let len = row_end - row_start;

    if exec.lanes() > 1 && len > min_rows {
        let mid = len / 2;
        let (r_lo, r_hi) = rhs_chunk.split_at_mut(mid);
        let mut empty = [];
        let (res_l, res_r) = exec.join(
            MemStack::new(&mut empty),
            |e, _| {
                spmv_rect_upper_chunk(
                    sched,
                    row_start,
                    row_start + mid,
                    x_base_col,
                    r_lo,
                    x_after,
                    vals,
                    conj,
                    min_rows,
                    failed,
                    e,
                )
            },
            |e, _| {
                spmv_rect_upper_chunk(
                    sched,
                    row_start + mid,
                    row_end,
                    x_base_col,
                    r_hi,
                    x_after,
                    vals,
                    conj,
                    min_rows,
                    failed,
                    e,
                )
            },
        );
        res_l?;
        res_r?;
        return Ok(());
    }

    for (local, slot) in rhs_chunk.iter_mut().enumerate() {
        let r = row_start + local;

        if local.is_multiple_of(32) && failed.load(AtomicOrdering::Relaxed) {
            return Ok(());
        }

        let split = sched.row_dep_split[r];
        let end = sched.row_dep_ptrs[r + 1];
        let mut sum = *slot;

        for (&c, &off) in sched.row_dep_cols[split..end]
            .iter()
            .zip(&sched.row_dep_val_offsets[split..end])
        {
            let v_raw = vals[off];

            if !v_raw.is_finite() {
                failed.store(true, AtomicOrdering::Relaxed);
                return Err(SolveError::NonFinite);
            }

            let v = apply_conj(v_raw, conj);
            sum = Arithmetic::mul_add(-v, x_after[c - x_base_col], sum);
        }

        *slot = sum;
    }

    Ok(())
}
