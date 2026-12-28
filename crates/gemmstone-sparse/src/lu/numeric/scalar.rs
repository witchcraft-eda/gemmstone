//! Gilbert–Peierls left-looking scalar sparse LU factorization and fixed-pivot scalar tape refactorization.

use crate::index::SparseIndex;
use crate::lu::NumericLuOptions;
use crate::lu::symbolic::LuEtreeParallelPlan;
use gemmstone_core::Arithmetic;
use gemmstone_core::SolveError;
use gemmstone_core::{Executor, Float, KernelScalar, LANE_ALIGN, MemStack, One, StackReq, Zero};

use super::{
    BlockFactor, UNPIVOTED, div_with_inv, fast_mag, fast_mag_in_range, fast_tol,
    safe_inv_diag_from, sort_sparse_lane,
};

/// Branchless IEEE-754 sticky non-finite probe (`v - v` yields `0` for any finite `v` and
/// `NaN` for `±inf` or `NaN`).
#[inline(always)]
#[allow(clippy::eq_op)]
fn sticky_nan<T: KernelScalar>(v: T) -> T {
    v - v
}

impl<T: KernelScalar, I: SparseIndex> BlockFactor<T, I> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn factor_block_scalar(
        &mut self,
        col_ptrs: &[usize],
        local_rows: &[I],
        src_indices: &[usize],
        source_id: u64,
        mat_values: &[T],
        options: NumericLuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.size;
        self.l_indices.clear();
        self.l_values.clear();
        self.u_indices.clear();
        self.u_values.clear();
        self.l_ptrs.fill(0);
        self.u_ptrs.fill(0);
        self.u_diag.fill(T::ZERO);
        self.u_inv_diag.fill(T::ZERO);
        if self.inv_row_perm.len() != n {
            self.inv_row_perm.resize(n, UNPIVOTED);
        }
        self.inv_row_perm.fill(UNPIVOTED);
        self.snode_plan.enabled = false;
        self.snode_plan.snodes.clear();
        self.snode_plan.panels.clear();

        if n == 0 {
            return Ok(());
        }

        let (mut x, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut mark, stack) = stack.make_with::<usize>(n, |_| UNPIVOTED);
        // `dfs_stack` (Step 1) and `unpivoted_rows` (Steps 2-5) have disjoint lifetimes;
        // sharing one slice frees a slot for Eisenstat-Liu symmetric pruning (`l_prune_end`)
        // without changing `scalar_factor_scratch_req`.
        let (mut scratch_list, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut dfs_ptr, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut reach, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut l_prune_end, stack) = stack.make_with::<usize>(n, |_| UNPIVOTED);
        // `row_mark[r] == UNPIVOTED` permanently marks pivoted rows, so `row_mark[r] < k + 1`
        // tests both "unpivoted" and "not yet seen at step k" with a single array lookup.
        let (mut row_mark, _) = stack.make_with::<usize>(n, |_| 0);

        let piv_tol = T::Real::from_f64(options.pivot_tolerance);
        let min_piv = T::Real::from_f64(options.min_pivot_abs);

        for k in 0..n {
            if k % 64 == 0 {
                exec.check_cancelled()?;
            }

            let tag = k + 1;
            let c_start = col_ptrs[k];
            let c_end = col_ptrs[k + 1];

            // 1. Gather local column k into `x` and run iterative DFS reachability across
            //    symmetrically pruned `L[:, 0..k]`.
            let mut top = n;
            {
                let dfs_stack = &mut *scratch_list;

                for pos in c_start..c_end {
                    let v = mat_values[src_indices[pos]];

                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    let orig_r = local_rows[pos].to_usize();
                    x[orig_r] = v;
                    let j_root = self.inv_row_perm[orig_r];

                    if j_root != UNPIVOTED && mark[j_root] != k {
                        mark[j_root] = k;
                        dfs_stack[0] = j_root;
                        dfs_ptr[0] = self.l_ptrs[j_root];
                        let mut sp = 1usize;

                        while sp > 0 {
                            let u = dfs_stack[sp - 1];
                            let mut p = dfs_ptr[sp - 1];
                            let u_end = l_prune_end[u].min(self.l_ptrs[u + 1]);
                            let mut pushed = false;

                            while p < u_end {
                                let r_child = self.l_indices[p].to_usize();
                                p += 1;
                                let j_child = self.inv_row_perm[r_child];

                                if j_child != UNPIVOTED && mark[j_child] != k {
                                    dfs_ptr[sp - 1] = p;
                                    mark[j_child] = k;
                                    dfs_stack[sp] = j_child;
                                    dfs_ptr[sp] = self.l_ptrs[j_child];
                                    sp += 1;
                                    pushed = true;
                                    break;
                                }
                            }

                            if !pushed {
                                sp -= 1;
                                top -= 1;
                                reach[top] = u;
                            }
                        }
                    }
                }
            }

            let unpivoted_rows = &mut *scratch_list;

            // 2. Record unpivoted rows present in original column k (values already in `x`).
            let mut unpiv_count = 0usize;

            for &r_i in &local_rows[c_start..c_end] {
                let orig_r = r_i.to_usize();

                if row_mark[orig_r] < tag {
                    row_mark[orig_r] = tag;
                    unpivoted_rows[unpiv_count] = orig_r;
                    unpiv_count += 1;
                }
            }

            // 3. Sparse triangular solve in topological order `reach[top..n]`.
            //    For pruned columns, `[ls..l_prune_end[j])` contains exclusively already-pivoted
            //    rows (`row_mark == UNPIVOTED`), so those updates run branchless without reading
            //    `row_mark`. Non-finite values stay non-finite in IEEE-754 and are caught when
            //    consumed from `reach[top..n]` or in Step 4's pivot magnitude scan.
            let u_col_start = self.u_indices.len();
            let reach_len = n - top;
            self.u_indices.reserve(reach_len);
            self.u_values.reserve(reach_len);

            for &j in &reach[top..n] {
                let piv_orig_r = self.row_perm[j];
                let xj = x[piv_orig_r];

                if !xj.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                x[piv_orig_r] = T::ZERO;

                let j_idx = I::try_from_usize(j).ok_or(SolveError::OutOfRange)?;
                self.u_indices.push(j_idx);
                self.u_values.push(xj);

                let neg_xj = -xj;
                let ls = self.l_ptrs[j];
                let le = self.l_ptrs[j + 1];
                let split = if l_prune_end[j] != UNPIVOTED {
                    l_prune_end[j]
                } else {
                    ls
                };

                // Pruned prefix: strictly pivoted rows, zero `row_mark` lookups, 4x unrolled.
                let (p_idx_chunks, p_idx_rem) = self.l_indices[ls..split].as_chunks::<4>();
                let (p_val_chunks, p_val_rem) = self.l_values[ls..split].as_chunks::<4>();

                for (&[i0, i1, i2, i3], &[l0, l1, l2, l3]) in
                    p_idx_chunks.iter().zip(p_val_chunks.iter())
                {
                    let r0 = i0.to_usize();
                    let r1 = i1.to_usize();
                    let r2 = i2.to_usize();
                    let r3 = i3.to_usize();

                    x[r0] = Arithmetic::mul_add(l0, neg_xj, x[r0]);
                    x[r1] = Arithmetic::mul_add(l1, neg_xj, x[r1]);
                    x[r2] = Arithmetic::mul_add(l2, neg_xj, x[r2]);
                    x[r3] = Arithmetic::mul_add(l3, neg_xj, x[r3]);
                }

                for (&idx, &lv) in p_idx_rem.iter().zip(p_val_rem.iter()) {
                    let r_child = idx.to_usize();
                    x[r_child] = Arithmetic::mul_add(lv, neg_xj, x[r_child]);
                }

                // Remaining suffix: may contain unpivoted rows; 4x-unroll FMAs ahead of marks.
                let (t_idx_chunks, t_idx_rem) = self.l_indices[split..le].as_chunks::<4>();
                let (t_val_chunks, t_val_rem) = self.l_values[split..le].as_chunks::<4>();

                for (&[i0, i1, i2, i3], &[l0, l1, l2, l3]) in
                    t_idx_chunks.iter().zip(t_val_chunks.iter())
                {
                    let r0 = i0.to_usize();
                    let r1 = i1.to_usize();
                    let r2 = i2.to_usize();
                    let r3 = i3.to_usize();

                    x[r0] = Arithmetic::mul_add(l0, neg_xj, x[r0]);
                    x[r1] = Arithmetic::mul_add(l1, neg_xj, x[r1]);
                    x[r2] = Arithmetic::mul_add(l2, neg_xj, x[r2]);
                    x[r3] = Arithmetic::mul_add(l3, neg_xj, x[r3]);

                    if row_mark[r0] < tag {
                        row_mark[r0] = tag;
                        unpivoted_rows[unpiv_count] = r0;
                        unpiv_count += 1;
                    }
                    if row_mark[r1] < tag {
                        row_mark[r1] = tag;
                        unpivoted_rows[unpiv_count] = r1;
                        unpiv_count += 1;
                    }
                    if row_mark[r2] < tag {
                        row_mark[r2] = tag;
                        unpivoted_rows[unpiv_count] = r2;
                        unpiv_count += 1;
                    }
                    if row_mark[r3] < tag {
                        row_mark[r3] = tag;
                        unpivoted_rows[unpiv_count] = r3;
                        unpiv_count += 1;
                    }
                }

                for (&idx, &lv) in t_idx_rem.iter().zip(t_val_rem.iter()) {
                    let r_child = idx.to_usize();
                    x[r_child] = Arithmetic::mul_add(lv, neg_xj, x[r_child]);

                    if row_mark[r_child] < tag {
                        row_mark[r_child] = tag;
                        unpivoted_rows[unpiv_count] = r_child;
                        unpiv_count += 1;
                    }
                }
            }

            self.u_ptrs[k + 1] = self.u_indices.len();

            sort_sparse_lane(
                &mut self.u_indices[u_col_start..self.u_ptrs[k + 1]],
                &mut self.u_values[u_col_start..self.u_ptrs[k + 1]],
            );

            // 4. Threshold partial pivoting with local diagonal preference (`k`).
            let mut max_abs = T::Real::ZERO;
            let mut best_row = UNPIVOTED;

            for &r in &unpivoted_rows[..unpiv_count] {
                let a = x[r].abs();

                if !a.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                if a > max_abs {
                    max_abs = a;
                    best_row = r;
                }
            }

            if best_row == UNPIVOTED || max_abs == T::Real::ZERO || max_abs < min_piv {
                return Err(SolveError::singular(k));
            }

            let piv_row = if row_mark[k] == tag
                && x[k].abs() >= piv_tol * max_abs
                && x[k].abs() >= min_piv
                && x[k].abs() > T::Real::ZERO
            {
                k
            } else {
                best_row
            };

            let diag = x[piv_row];
            x[piv_row] = T::ZERO;

            if !diag.is_finite() || diag == T::ZERO {
                return Err(SolveError::singular(k));
            }

            self.row_perm[k] = piv_row;
            self.inv_row_perm[piv_row] = k;
            row_mark[piv_row] = UNPIVOTED;
            self.u_diag[k] = diag;

            // Eisenstat–Liu symmetric pruning: for each unpruned column `j` in `reach(k)` whose
            // `L[:, j]` contains `piv_row`, partition `L[:, j]` so pivoted rows (including
            // `piv_row`) precede `l_prune_end[j]`; every remaining unpivoted row is guaranteed
            // to be covered by `L[:, k]`.
            let piv_row_idx = I::try_from_usize(piv_row).ok_or(SolveError::OutOfRange)?;

            for &j in &reach[top..n] {
                if l_prune_end[j] != UNPIVOTED {
                    continue;
                }

                let ls = self.l_ptrs[j];
                let le = self.l_ptrs[j + 1];

                if self.l_indices[ls..le].contains(&piv_row_idx) {
                    let mut write = ls;

                    for p in ls..le {
                        let r = self.l_indices[p].to_usize();

                        if self.inv_row_perm[r] != UNPIVOTED {
                            self.l_indices.swap(write, p);
                            self.l_values.swap(write, p);
                            write += 1;
                        }
                    }

                    l_prune_end[j] = write;
                }
            }

            // 5. Store strictly-lower L[:, k] (local unpivoted indices) and clear `x`.
            let inv_diag = KernelScalar::div_fast(T::ONE, diag);
            let safe_inv = safe_inv_diag_from(diag, inv_diag);
            self.u_inv_diag[k] = safe_inv;
            self.l_indices.reserve(unpiv_count);
            self.l_values.reserve(unpiv_count);

            if safe_inv != T::ZERO {
                for &r in &unpivoted_rows[..unpiv_count] {
                    if r == piv_row {
                        continue;
                    }

                    let xr = x[r];
                    x[r] = T::ZERO;
                    let val = KernelScalar::mul_fast(xr, safe_inv);

                    if !val.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    let r_idx = I::try_from_usize(r).ok_or(SolveError::OutOfRange)?;
                    self.l_indices.push(r_idx);
                    self.l_values.push(val);
                }
            } else {
                let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;

                for &r in &unpivoted_rows[..unpiv_count] {
                    if r == piv_row {
                        continue;
                    }

                    let xr = x[r];
                    x[r] = T::ZERO;
                    let val = div_with_inv(xr, diag, inv_diag, use_mul);

                    if !val.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    let r_idx = I::try_from_usize(r).ok_or(SolveError::OutOfRange)?;
                    self.l_indices.push(r_idx);
                    self.l_values.push(val);
                }
            }

            self.l_ptrs[k + 1] = self.l_indices.len();
        }

        // 6. Remap L indices to pivoted block-local coordinates (`inv_row_perm`).
        for idx in &mut self.l_indices {
            let piv_r = self.inv_row_perm[idx.to_usize()];
            debug_assert!(piv_r < n);
            *idx = I::try_from_usize(piv_r).ok_or(SolveError::OutOfRange)?;
        }

        self.compile_refactor_tape(local_rows, src_indices, source_id);
        Ok(())
    }

    /// Fast pattern-reusing refactorization of this block using either the pre-resolved supernodal
    /// `SME2` panel plan or the pre-resolved branchless scalar [`super::tape::RefactorTape`] (zero
    /// DFS, zero heap allocations on `Reused`). Returns `Ok(true)` if repivoted.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn refactor_block(
        &mut self,
        col_ptrs: &[usize],
        local_rows: &[I],
        src_indices: &[usize],
        source_id: u64,
        supernodes: &[(usize, usize)],
        etree_plan: &LuEtreeParallelPlan,
        mat_values: &[T],
        options: NumericLuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<bool, SolveError> {
        let n = self.size;
        if n == 0 {
            return Ok(false);
        }
        if self.inv_row_perm.len() != n {
            self.inv_row_perm.resize(n, UNPIVOTED);
            self.inv_row_perm.fill(UNPIVOTED);
            for (k, &orig_r) in self.row_perm.iter().enumerate() {
                if orig_r < n {
                    self.inv_row_perm[orig_r] = k;
                }
            }
        }
        if self.tape.valid && self.tape.source_id != source_id {
            self.compile_refactor_tape(local_rows, src_indices, source_id);
        }

        let piv_tol = T::Real::from_f64(options.pivot_tolerance);
        let refac_tol = T::Real::from_f64(options.refactor_pivot_tolerance);
        let min_piv = T::Real::from_f64(options.min_pivot_abs);

        // Fast Path 0: Zero-allocation parallel elimination-tree fixed-pivot refactorization.
        if exec.lanes() > 1
            && self.etree_pivots_isolated
            && etree_plan.has_parallelism()
            && self.tape.valid
        {
            let needs_repivot = self.refactor_block_etree_parallel(
                col_ptrs, etree_plan, mat_values, piv_tol, refac_tol, min_piv, exec, stack,
            )?;

            if needs_repivot {
                self.factor_block(
                    col_ptrs,
                    local_rows,
                    src_indices,
                    source_id,
                    supernodes,
                    etree_plan,
                    mat_values,
                    options,
                    exec,
                    stack,
                )?;
                return Ok(true);
            }

            return Ok(false);
        }

        // Fast Path A: Supernodal `SME2` frontal refactor (zero DFS, zero heap allocs).
        if self.snode_plan.enabled && self.tape.valid {
            let max_pw = self.snode_plan.max_pw;
            let max_sw = self.snode_plan.max_sw;
            let max_h = self.snode_plan.max_h_sub;
            let snode_req = StackReq::new_aligned::<T>(n * max_pw, LANE_ALIGN)
                .and(StackReq::new_aligned::<T>(max_sw * max_pw, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(max_h * max_pw, LANE_ALIGN))
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<usize>(n));
            if stack.can_hold(snode_req) {
                let needs_repivot = self.refactor_supernodal_inner(
                    col_ptrs, mat_values, piv_tol, refac_tol, min_piv, exec, stack,
                )?;
                if needs_repivot {
                    self.factor_block(
                        col_ptrs,
                        local_rows,
                        src_indices,
                        source_id,
                        supernodes,
                        etree_plan,
                        mat_values,
                        options,
                        exec,
                        stack,
                    )?;
                    return Ok(true);
                }
                return Ok(false);
            }
        }

        // Fast Path B: Pre-resolved branchless scalar RefactorTape with power-of-two
        // bounds-check-free workspaces (stack-resident for `n <= 1024`, `MemStack`-backed
        // for `1024 < n <= 16384`).
        let needs_repivot = if self.tape.valid {
            if n <= 128 {
                let mut x = [T::ZERO; 128];
                self.refactor_tape_masked::<128>(
                    col_ptrs, mat_values, piv_tol, refac_tol, min_piv, exec, &mut x,
                )?
            } else if n <= 256 {
                let mut x = [T::ZERO; 256];
                self.refactor_tape_masked::<256>(
                    col_ptrs, mat_values, piv_tol, refac_tol, min_piv, exec, &mut x,
                )?
            } else if n <= 1024 {
                let mut x = [T::ZERO; 1024];
                self.refactor_tape_masked::<1024>(
                    col_ptrs, mat_values, piv_tol, refac_tol, min_piv, exec, &mut x,
                )?
            } else if n <= 2048 && stack.can_hold(StackReq::new_aligned::<T>(2048, LANE_ALIGN)) {
                let (mut x_buf, _) = stack.make_aligned_with::<T>(2048, LANE_ALIGN, |_| T::ZERO);
                let x_arr: &mut [T; 2048] = (&mut *x_buf).try_into().expect("2048 len");
                self.refactor_tape_masked::<2048>(
                    col_ptrs, mat_values, piv_tol, refac_tol, min_piv, exec, x_arr,
                )?
            } else if n <= 4096 && stack.can_hold(StackReq::new_aligned::<T>(4096, LANE_ALIGN)) {
                let (mut x_buf, _) = stack.make_aligned_with::<T>(4096, LANE_ALIGN, |_| T::ZERO);
                let x_arr: &mut [T; 4096] = (&mut *x_buf).try_into().expect("4096 len");
                self.refactor_tape_masked::<4096>(
                    col_ptrs, mat_values, piv_tol, refac_tol, min_piv, exec, x_arr,
                )?
            } else if n <= 8192 && stack.can_hold(StackReq::new_aligned::<T>(8192, LANE_ALIGN)) {
                let (mut x_buf, _) = stack.make_aligned_with::<T>(8192, LANE_ALIGN, |_| T::ZERO);
                let x_arr: &mut [T; 8192] = (&mut *x_buf).try_into().expect("8192 len");
                self.refactor_tape_masked::<8192>(
                    col_ptrs, mat_values, piv_tol, refac_tol, min_piv, exec, x_arr,
                )?
            } else if n <= 16384 && stack.can_hold(StackReq::new_aligned::<T>(16384, LANE_ALIGN)) {
                let (mut x_buf, _) = stack.make_aligned_with::<T>(16384, LANE_ALIGN, |_| T::ZERO);
                let x_arr: &mut [T; 16384] = (&mut *x_buf).try_into().expect("16384 len");
                self.refactor_tape_masked::<16384>(
                    col_ptrs, mat_values, piv_tol, refac_tol, min_piv, exec, x_arr,
                )?
            } else {
                self.refactor_tape_scalar_inner(
                    col_ptrs, mat_values, piv_tol, refac_tol, min_piv, exec, stack,
                )?
            }
        } else {
            self.refactor_untaped_scalar(
                col_ptrs,
                local_rows,
                src_indices,
                mat_values,
                piv_tol,
                refac_tol,
                min_piv,
                exec,
                stack,
            )?
        };

        if needs_repivot {
            self.factor_block(
                col_ptrs,
                local_rows,
                src_indices,
                source_id,
                supernodes,
                etree_plan,
                mat_values,
                options,
                exec,
                stack,
            )?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn refactor_untaped_scalar(
        &mut self,
        col_ptrs: &[usize],
        local_rows: &[I],
        src_indices: &[usize],
        mat_values: &[T],
        piv_tol: T::Real,
        refac_tol: T::Real,
        min_piv: T::Real,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<bool, SolveError> {
        let n = self.size;
        let (mut x, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let mut repivot = false;

        'col_loop: for k in 0..n {
            if k % 64 == 0 {
                exec.check_cancelled()?;
            }
            let mut col_max = T::Real::ZERO;
            for pos in col_ptrs[k]..col_ptrs[k + 1] {
                let v = mat_values[src_indices[pos]];
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                let a = v.abs();
                if a > col_max {
                    col_max = a;
                }
                let piv_r = self.inv_row_perm[local_rows[pos].to_usize()];
                if piv_r >= n {
                    repivot = true;
                    break 'col_loop;
                }
                x[piv_r] = v;
            }

            for u_pos in self.u_ptrs[k]..self.u_ptrs[k + 1] {
                let j = self.u_indices[u_pos].to_usize();
                let xj = x[j];
                x[j] = T::ZERO;
                if !xj.is_finite() {
                    repivot = true;
                    break 'col_loop;
                }
                self.u_values[u_pos] = xj;
                if xj == T::ZERO {
                    continue;
                }
                let neg_xj = -xj;
                for l_pos in self.l_ptrs[j]..self.l_ptrs[j + 1] {
                    let i = self.l_indices[l_pos].to_usize();
                    x[i] = gemmstone_core::Arithmetic::mul_add(self.l_values[l_pos], neg_xj, x[i]);
                }
            }

            let diag = x[k];
            x[k] = T::ZERO;
            let diag_abs = diag.abs();

            let l_start = self.l_ptrs[k];
            let l_end = self.l_ptrs[k + 1];
            let mut max_below = T::Real::ZERO;
            for &l_idx in &self.l_indices[l_start..l_end] {
                let a = x[l_idx.to_usize()].abs();
                if !a.is_finite() {
                    repivot = true;
                    break 'col_loop;
                }
                if a > max_below {
                    max_below = a;
                }
            }

            if !diag.is_finite()
                || diag == T::ZERO
                || diag_abs < min_piv
                || diag_abs < refac_tol * col_max
                || (max_below > T::Real::ZERO && diag_abs < piv_tol * max_below)
            {
                repivot = true;
                break 'col_loop;
            }

            self.u_diag[k] = diag;
            let inv_diag = KernelScalar::div_fast(T::ONE, diag);
            self.u_inv_diag[k] = safe_inv_diag_from(diag, inv_diag);
            let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;
            for l_pos in l_start..l_end {
                let i = self.l_indices[l_pos].to_usize();
                let val = div_with_inv(x[i], diag, inv_diag, use_mul);
                x[i] = T::ZERO;
                if !val.is_finite() {
                    repivot = true;
                    break 'col_loop;
                }
                self.l_values[l_pos] = val;
            }
        }
        Ok(repivot)
    }

    /// Pre-resolved branchless scalar tape refactor (`0` DFS, `0` `inv_row_perm` lookups,
    /// `0` per-FMA finite checks, single-pass `L` scaling, and `abs_sq` fast magnitude checks).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn refactor_tape_scalar_inner(
        &mut self,
        col_ptrs: &[usize],
        mat_values: &[T],
        piv_tol: T::Real,
        refac_tol: T::Real,
        min_piv: T::Real,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<bool, SolveError> {
        let n = self.size;
        let (mut x, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let scatter_pairs = &self.tape.scatter_pairs;
        let u_indices = &self.u_indices;
        let l_indices = &self.l_indices;
        let l_ptrs = &self.l_ptrs;
        let u_ptrs = &self.u_ptrs;
        let l_values = &mut self.l_values;
        let u_values = &mut self.u_values;
        let u_diag = &mut self.u_diag;
        let u_inv_diag = &mut self.u_inv_diag;

        let piv_tol_m = fast_tol::<T>(piv_tol);
        let refac_tol_m = fast_tol::<T>(refac_tol);
        let min_piv_m = fast_tol::<T>(min_piv);

        for k in 0..n {
            if k % 64 == 0 {
                exec.check_cancelled()?;
            }

            let c_start = col_ptrs[k];
            let c_end = col_ptrs[k + 1];
            let mut col_max_m = T::Real::ZERO;

            for &(src, piv_r) in &scatter_pairs[c_start..c_end] {
                let v = mat_values[src as usize];

                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let a = fast_mag(v);

                if a > col_max_m {
                    col_max_m = a;
                }

                x[piv_r as usize] = v;
            }

            let mut nonfinite = false;
            let us = u_ptrs[k];
            let ue = u_ptrs[k + 1];

            for (&u_idx, u_slot) in u_indices[us..ue].iter().zip(&mut u_values[us..ue]) {
                let j = u_idx.to_usize();
                let xj = x[j];
                x[j] = T::ZERO;

                if !xj.is_finite() {
                    nonfinite = true;
                }

                *u_slot = xj;

                if xj == T::ZERO {
                    continue;
                }

                let neg_xj = -xj;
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

                    x[r0] = Arithmetic::mul_add(l0, neg_xj, x[r0]);
                    x[r1] = Arithmetic::mul_add(l1, neg_xj, x[r1]);
                    x[r2] = Arithmetic::mul_add(l2, neg_xj, x[r2]);
                    x[r3] = Arithmetic::mul_add(l3, neg_xj, x[r3]);
                }

                for (&l_idx, &lv) in idx_rem.iter().zip(val_rem.iter()) {
                    let i = l_idx.to_usize();
                    x[i] = Arithmetic::mul_add(lv, neg_xj, x[i]);
                }
            }

            let diag = x[k];
            x[k] = T::ZERO;

            if nonfinite || !diag.is_finite() || diag == T::ZERO {
                return Ok(true);
            }

            let diag_m = fast_mag(diag);
            let col_fast_ok = fast_mag_in_range::<T>(diag_m, col_max_m, T::Real::ZERO, min_piv);

            if col_fast_ok {
                if diag_m < min_piv_m || diag_m < refac_tol_m * col_max_m {
                    return Ok(true);
                }
            } else {
                let diag_abs = diag.abs();
                let mut col_max = T::Real::ZERO;

                for &(src, _) in &scatter_pairs[c_start..c_end] {
                    let a = mat_values[src as usize].abs();

                    if a > col_max {
                        col_max = a;
                    }
                }

                if diag_abs < min_piv || diag_abs < refac_tol * col_max {
                    return Ok(true);
                }
            }

            u_diag[k] = diag;
            let inv_diag = KernelScalar::div_fast(T::ONE, diag);
            let safe_inv = safe_inv_diag_from(diag, inv_diag);
            u_inv_diag[k] = safe_inv;

            // Single fused pass over L[:, k]: track max below-diagonal magnitude, scale by
            // `safe_inv`, write `l_values`, and clear `x[i]`.
            let l_start = l_ptrs[k];
            let l_end = l_ptrs[k + 1];
            let mut max_below_m = T::Real::ZERO;
            let mut need_exact_below = !T::IS_REAL && !col_fast_ok;
            let mut l_nonfinite = false;

            if safe_inv != T::ZERO {
                for (&r_idx, l_slot) in l_indices[l_start..l_end]
                    .iter()
                    .zip(&mut l_values[l_start..l_end])
                {
                    let i = r_idx.to_usize();
                    let xi = x[i];
                    x[i] = T::ZERO;

                    let a = fast_mag(xi);

                    if !a.is_finite() {
                        need_exact_below = true;
                    } else if a > max_below_m {
                        max_below_m = a;
                    }

                    let val = KernelScalar::mul_fast(xi, safe_inv);
                    l_nonfinite |= !xi.is_finite() || !val.is_finite();
                    *l_slot = val;
                }
            } else {
                let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;

                for (&r_idx, l_slot) in l_indices[l_start..l_end]
                    .iter()
                    .zip(&mut l_values[l_start..l_end])
                {
                    let i = r_idx.to_usize();
                    let xi = x[i];
                    x[i] = T::ZERO;

                    let a = fast_mag(xi);

                    if !a.is_finite() {
                        need_exact_below = true;
                    } else if a > max_below_m {
                        max_below_m = a;
                    }

                    let val = div_with_inv(xi, diag, inv_diag, use_mul);
                    l_nonfinite |= !xi.is_finite() || !val.is_finite();
                    *l_slot = val;
                }
            }

            if l_nonfinite {
                return Ok(true);
            }

            if need_exact_below || !fast_mag_in_range::<T>(diag_m, col_max_m, max_below_m, min_piv)
            {
                // Extreme-range complex column: check `|l_ik| = |x_i / diag| > 1 / piv_tol`
                // directly from the already-computed `l_values` (since `|x_i| / |diag| == |l_ik|`).
                let mut max_l_ratio = T::Real::ZERO;

                for &lv in &l_values[l_start..l_end] {
                    let a = lv.abs();

                    if !a.is_finite() {
                        return Ok(true);
                    }

                    if a > max_l_ratio {
                        max_l_ratio = a;
                    }
                }

                if max_l_ratio > T::Real::ZERO && T::Real::ONE < piv_tol * max_l_ratio {
                    return Ok(true);
                }
            } else if max_below_m > T::Real::ZERO && diag_m < piv_tol_m * max_below_m {
                return Ok(true);
            }
        }

        Ok(false)
    }

    /// Power-of-two masked scalar RefactorTape for `n <= CAP` (`CAP = 128..16384`):
    /// eliminates every per-FMA `x[i]` bounds check under `#![forbid(unsafe_code)]`,
    /// 4x-unrolls the inner `L` scatter loop, and folds finiteness checks via sticky IEEE NaN
    /// propagation (`v - v`) out of inner scatter, `U`, and real `L` scaling loops.
    #[allow(clippy::too_many_arguments)]
    fn refactor_tape_masked<const CAP: usize>(
        &mut self,
        col_ptrs: &[usize],
        mat_values: &[T],
        piv_tol: T::Real,
        refac_tol: T::Real,
        min_piv: T::Real,
        exec: Executor<'_>,
        x: &mut [T; CAP],
    ) -> Result<bool, SolveError> {
        const { assert!(CAP.is_power_of_two()) };
        let mask = CAP - 1;
        let n = self.size;
        debug_assert!(n <= CAP);

        let scatter_pairs = &self.tape.scatter_pairs;
        let u_indices = &self.u_indices;
        let l_indices = &self.l_indices;
        let l_ptrs = &self.l_ptrs;
        let u_ptrs = &self.u_ptrs;
        let l_values = &mut self.l_values;
        let u_values = &mut self.u_values;
        let u_diag = &mut self.u_diag;
        let u_inv_diag = &mut self.u_inv_diag;

        let piv_tol_m = fast_tol::<T>(piv_tol);
        let refac_tol_m = fast_tol::<T>(refac_tol);
        let min_piv_m = fast_tol::<T>(min_piv);

        for k in 0..n {
            if k % 64 == 0 {
                exec.check_cancelled()?;
            }

            let c_start = col_ptrs[k];
            let c_end = col_ptrs[k + 1];
            let mut col_max_m = T::Real::ZERO;
            let mut scatter_nan = T::ZERO;

            for &(src, piv_r) in &scatter_pairs[c_start..c_end] {
                let v = mat_values[src as usize];
                scatter_nan += sticky_nan(v);

                let a = fast_mag(v);

                if a > col_max_m {
                    col_max_m = a;
                }

                x[(piv_r as usize) & mask] = v;
            }

            if !scatter_nan.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let mut u_nan = T::ZERO;
            let us = u_ptrs[k];
            let ue = u_ptrs[k + 1];

            for (&u_idx, u_slot) in u_indices[us..ue].iter().zip(&mut u_values[us..ue]) {
                let j = u_idx.to_usize() & mask;
                let xj = x[j];
                x[j] = T::ZERO;
                u_nan += sticky_nan(xj);
                *u_slot = xj;

                if xj == T::ZERO {
                    continue;
                }

                let neg_xj = -xj;
                let ls = l_ptrs[j];
                let le = l_ptrs[j + 1];

                let (idx_chunks, idx_rem) = l_indices[ls..le].as_chunks::<4>();
                let (val_chunks, val_rem) = l_values[ls..le].as_chunks::<4>();

                for (&[i0, i1, i2, i3], &[l0, l1, l2, l3]) in
                    idx_chunks.iter().zip(val_chunks.iter())
                {
                    let r0 = i0.to_usize() & mask;
                    let r1 = i1.to_usize() & mask;
                    let r2 = i2.to_usize() & mask;
                    let r3 = i3.to_usize() & mask;

                    x[r0] = Arithmetic::mul_add(l0, neg_xj, x[r0]);
                    x[r1] = Arithmetic::mul_add(l1, neg_xj, x[r1]);
                    x[r2] = Arithmetic::mul_add(l2, neg_xj, x[r2]);
                    x[r3] = Arithmetic::mul_add(l3, neg_xj, x[r3]);
                }

                for (&l_idx, &lv) in idx_rem.iter().zip(val_rem.iter()) {
                    let i = l_idx.to_usize() & mask;
                    x[i] = Arithmetic::mul_add(lv, neg_xj, x[i]);
                }
            }

            let diag = x[k & mask];
            x[k & mask] = T::ZERO;

            if !u_nan.is_finite() || !diag.is_finite() || diag == T::ZERO {
                return Ok(true);
            }

            let diag_m = fast_mag(diag);
            let col_fast_ok = fast_mag_in_range::<T>(diag_m, col_max_m, T::Real::ZERO, min_piv);

            if col_fast_ok {
                if diag_m < min_piv_m || diag_m < refac_tol_m * col_max_m {
                    return Ok(true);
                }
            } else {
                let diag_abs = diag.abs();
                let mut col_max = T::Real::ZERO;

                for &(src, _) in &scatter_pairs[c_start..c_end] {
                    let a = mat_values[src as usize].abs();

                    if a > col_max {
                        col_max = a;
                    }
                }

                if diag_abs < min_piv || diag_abs < refac_tol * col_max {
                    return Ok(true);
                }
            }

            u_diag[k] = diag;
            let inv_diag = KernelScalar::div_fast(T::ONE, diag);
            let safe_inv = safe_inv_diag_from(diag, inv_diag);
            u_inv_diag[k] = safe_inv;

            let l_start = l_ptrs[k];
            let l_end = l_ptrs[k + 1];
            let mut max_below_m = T::Real::ZERO;
            let mut need_exact_below = !T::IS_REAL && !col_fast_ok;
            let mut l_nonfinite = false;

            if safe_inv != T::ZERO {
                if T::IS_REAL {
                    let mut l_nan = T::ZERO;

                    for (&r_idx, l_slot) in l_indices[l_start..l_end]
                        .iter()
                        .zip(&mut l_values[l_start..l_end])
                    {
                        let i = r_idx.to_usize() & mask;
                        let xi = x[i];
                        x[i] = T::ZERO;

                        let a = fast_mag(xi);

                        if a > max_below_m {
                            max_below_m = a;
                        }

                        let val = KernelScalar::mul_fast(xi, safe_inv);
                        l_nan += sticky_nan(xi) + sticky_nan(val);
                        *l_slot = val;
                    }

                    l_nonfinite = !l_nan.is_finite();
                } else {
                    for (&r_idx, l_slot) in l_indices[l_start..l_end]
                        .iter()
                        .zip(&mut l_values[l_start..l_end])
                    {
                        let i = r_idx.to_usize() & mask;
                        let xi = x[i];
                        x[i] = T::ZERO;

                        let a = fast_mag(xi);

                        if !a.is_finite() {
                            need_exact_below = true;
                        } else if a > max_below_m {
                            max_below_m = a;
                        }

                        let val = KernelScalar::mul_fast(xi, safe_inv);
                        l_nonfinite |= !xi.is_finite() || !val.is_finite();
                        *l_slot = val;
                    }
                }
            } else {
                let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;

                for (&r_idx, l_slot) in l_indices[l_start..l_end]
                    .iter()
                    .zip(&mut l_values[l_start..l_end])
                {
                    let i = r_idx.to_usize() & mask;
                    let xi = x[i];
                    x[i] = T::ZERO;

                    let a = fast_mag(xi);

                    if !a.is_finite() {
                        need_exact_below = true;
                    } else if a > max_below_m {
                        max_below_m = a;
                    }

                    let val = div_with_inv(xi, diag, inv_diag, use_mul);
                    l_nonfinite |= !xi.is_finite() || !val.is_finite();
                    *l_slot = val;
                }
            }

            if l_nonfinite {
                return Ok(true);
            }

            if need_exact_below || !fast_mag_in_range::<T>(diag_m, col_max_m, max_below_m, min_piv)
            {
                let mut max_l_ratio = T::Real::ZERO;

                for &lv in &l_values[l_start..l_end] {
                    let a = lv.abs();

                    if !a.is_finite() {
                        return Ok(true);
                    }

                    if a > max_l_ratio {
                        max_l_ratio = a;
                    }
                }

                if max_l_ratio > T::Real::ZERO && T::Real::ONE < piv_tol * max_l_ratio {
                    return Ok(true);
                }
            } else if max_below_m > T::Real::ZERO && diag_m < piv_tol_m * max_below_m {
                return Ok(true);
            }
        }

        Ok(false)
    }
}
