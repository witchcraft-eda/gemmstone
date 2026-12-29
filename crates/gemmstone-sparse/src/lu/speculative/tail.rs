//! ETree/EGraph forward-closure tail restart with full partial pivoting for
//! [`super::SpeculativeEGraphLu`] (arXiv:2411.14082v1).
#![forbid(unsafe_code)]

use super::SpeculativeLuOptions;
use super::egraph::{EGraphBlock, NONE, RawBlockFactors, STATE_DONE};
use crate::index::SparseIndex;
use crate::lu::numeric::{div_with_inv, safe_inv_diag_from, sort_sparse_lane};
use gemmstone_core::{Arithmetic, Executor, Float, KernelScalar, SolveError, Zero};
use std::sync::atomic::{AtomicU8, Ordering};

impl<T: KernelScalar, I: SparseIndex> EGraphBlock<T, I> {
    /// Collect all unfinished EGraph nodes plus all of their ETree/EGraph forward-closure
    /// descendants, retain all completed independent prefix columns `C` verbatim, and finish
    /// the remaining tail `R` via full partial-pivoting Gilbert–Peierls factorization.
    ///
    /// Rebuilds the EGraph only when pivoting or structural fill actually changed.
    pub(super) fn finish_etree_tail_restart(
        &mut self,
        mat_values: &[T],
        options: SpeculativeLuOptions,
        col_state: &[AtomicU8],
        exec: Executor<'_>,
    ) -> Result<(usize, usize, bool), SolveError> {
        let n = self.size;
        let mut in_tail = vec![false; n];
        let mut queue = Vec::with_capacity(n);

        // 1. Seed `in_tail` with every unfinished or bad-pivot EGraph node.
        for (slot, state) in col_state.iter().enumerate().take(n) {
            if state.load(Ordering::Acquire) != STATE_DONE {
                let k = self.col_of_slot[slot];

                if !in_tail[k] {
                    in_tail[k] = true;
                    queue.push(k);
                }
            }
        }

        // 2. Forward closure over BOTH EGraph (`U` edges `j -> k`) AND ETree (`j -> etree[j]`).
        let mut head = 0usize;

        while head < queue.len() {
            let u = queue[head];
            head += 1;

            let p = self.etree[u];

            if p != NONE && !in_tail[p] {
                in_tail[p] = true;
                queue.push(p);
            }

            for &v in &self.u_row_cols[self.u_row_ptrs[u]..self.u_row_ptrs[u + 1]] {
                if !in_tail[v] {
                    in_tail[v] = true;
                    queue.push(v);
                }
            }
        }

        // 3. Partition columns into kept prefix `C` and re-factored tail `R`.
        let mut kept_list = Vec::with_capacity(n);
        let mut tail_list = Vec::with_capacity(queue.len());

        for (k, &is_tail) in in_tail.iter().enumerate() {
            if is_tail {
                tail_list.push(k);
            } else {
                kept_list.push(k);
            }
        }

        let kept_len = kept_list.len();
        let tail_len = tail_list.len();
        let mut new_pos_of_old = vec![NONE; n];
        let mut new_col_perm = Vec::with_capacity(n);

        for (new_k, &old_k) in kept_list.iter().enumerate() {
            new_pos_of_old[old_k] = new_k;
            new_col_perm.push(self.col_perm[old_k]);
        }

        for (idx, &old_k) in tail_list.iter().enumerate() {
            let new_k = kept_len + idx;
            new_pos_of_old[old_k] = new_k;
            new_col_perm.push(self.col_perm[old_k]);
        }

        let mut new_row_perm = vec![0usize; n];
        let mut new_inv_row_perm = vec![NONE; n];
        let mut new_u_diag = vec![T::ZERO; n];
        let mut new_u_inv_diag = vec![T::ZERO; n];

        let mut l_ptrs = Vec::with_capacity(n + 1);
        let mut l_indices_unpiv: Vec<usize> = Vec::with_capacity(self.slot_l_indices.len());
        let mut l_values: Vec<T> = Vec::with_capacity(self.slot_l_values.len());
        l_ptrs.push(0usize);

        let mut u_ptrs = Vec::with_capacity(n + 1);
        let mut u_indices: Vec<I> = Vec::with_capacity(self.slot_u_indices.len());
        let mut u_values: Vec<T> = Vec::with_capacity(self.slot_u_values.len());
        u_ptrs.push(0usize);

        // 4. Transfer already-completed kept prefix columns `C` verbatim (converting `L` rows
        //    temporarily back to local unpivoted coordinates so `R` can pivot freely among all
        //    remaining unpivoted rows!).
        for (new_k, &old_k) in kept_list.iter().enumerate() {
            let slot = self.slot_of_col[old_k];
            let orig_piv_r = self.row_perm[old_k];
            new_row_perm[new_k] = orig_piv_r;
            new_inv_row_perm[orig_piv_r] = new_k;
            new_u_diag[new_k] = self.slot_u_diag[slot];
            new_u_inv_diag[new_k] = self.slot_u_inv_diag[slot];

            let ls = self.slot_l_ptrs[slot];
            let le = self.slot_l_ptrs[slot + 1];

            for pos in ls..le {
                let old_piv_r = self.slot_l_indices[pos].to_usize();
                let local_r = self.row_perm[old_piv_r];
                l_indices_unpiv.push(local_r);
                l_values.push(self.slot_l_values[pos]);
            }

            l_ptrs.push(l_indices_unpiv.len());

            let us = self.slot_u_ptrs[slot];
            let ue = self.slot_u_ptrs[slot + 1];
            let u_start = u_indices.len();

            for pos in us..ue {
                let old_j = self.slot_u_indices[pos].to_usize();
                let new_j = new_pos_of_old[old_j];
                debug_assert!(new_j < new_k);
                let new_j_i = I::try_from_usize(new_j).ok_or(SolveError::OutOfRange)?;
                u_indices.push(new_j_i);
                u_values.push(self.slot_u_values[pos]);
            }

            let u_end = u_indices.len();
            sort_sparse_lane(
                &mut u_indices[u_start..u_end],
                &mut u_values[u_start..u_end],
            );
            u_ptrs.push(u_end);
        }

        // 5. Factor the remaining tail columns `kept_len..n` using Gilbert–Peierls with full
        //    threshold partial pivoting over all remaining unpivoted rows.
        let piv_tol = T::Real::from_f64(options.pivot_tolerance);
        let min_piv = T::Real::from_f64(options.min_pivot_abs);

        let mut x = vec![T::ZERO; n];
        let mut mark = vec![NONE; n];
        let mut dfs_stack = vec![0usize; n];
        let mut dfs_ptr = vec![0usize; n];
        let mut reach = vec![0usize; n];
        let mut unpiv_rows = vec![0usize; n];
        let mut row_mark = vec![0usize; n];

        for (local_r, &owner) in new_inv_row_perm.iter().enumerate() {
            if owner != NONE {
                row_mark[local_r] = NONE;
            }
        }

        let mut pivoting_occurred = self.col_perm != new_col_perm;

        for new_k in kept_len..n {
            if (new_k - kept_len).is_multiple_of(64) {
                exec.check_cancelled()?;
            }

            let orig_c = new_col_perm[new_k];
            let cs = self.orig_col_ptrs[orig_c];
            let ce = self.orig_col_ptrs[orig_c + 1];
            let tag = new_k + 1;

            // Iterative DFS reach across all already-factored columns `0..new_k`.
            let mut top = n;

            for pos in cs..ce {
                let v = mat_values[self.orig_src_indices[pos]];

                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let local_r = self.orig_local_rows[pos].to_usize();
                x[local_r] = v;
                let j_root = new_inv_row_perm[local_r];

                if j_root != NONE && mark[j_root] != new_k {
                    mark[j_root] = new_k;
                    dfs_stack[0] = j_root;
                    dfs_ptr[0] = l_ptrs[j_root];
                    let mut sp = 1usize;

                    while sp > 0 {
                        let u = dfs_stack[sp - 1];
                        let mut p = dfs_ptr[sp - 1];
                        let u_end = l_ptrs[u + 1];
                        let mut pushed = false;

                        while p < u_end {
                            let r_child = l_indices_unpiv[p];
                            p += 1;
                            let j_child = new_inv_row_perm[r_child];

                            if j_child != NONE && mark[j_child] != new_k {
                                dfs_ptr[sp - 1] = p;
                                mark[j_child] = new_k;
                                dfs_stack[sp] = j_child;
                                dfs_ptr[sp] = l_ptrs[j_child];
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

            let mut unpiv_cnt = 0usize;

            for &r_i in &self.orig_local_rows[cs..ce] {
                let local_r = r_i.to_usize();

                if row_mark[local_r] < tag {
                    row_mark[local_r] = tag;
                    unpiv_rows[unpiv_cnt] = local_r;
                    unpiv_cnt += 1;
                }
            }

            let u_start = u_indices.len();

            for &j in &reach[top..n] {
                let piv_r = new_row_perm[j];
                let xj = x[piv_r];

                if !xj.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                x[piv_r] = T::ZERO;
                let j_i = I::try_from_usize(j).ok_or(SolveError::OutOfRange)?;
                u_indices.push(j_i);
                u_values.push(xj);

                let neg_xj = -xj;

                for (&r_child, &lv) in l_indices_unpiv[l_ptrs[j]..l_ptrs[j + 1]]
                    .iter()
                    .zip(&l_values[l_ptrs[j]..l_ptrs[j + 1]])
                {
                    x[r_child] = Arithmetic::mul_add(lv, neg_xj, x[r_child]);

                    if row_mark[r_child] < tag {
                        row_mark[r_child] = tag;
                        unpiv_rows[unpiv_cnt] = r_child;
                        unpiv_cnt += 1;
                    }
                }
            }

            let u_end = u_indices.len();
            sort_sparse_lane(
                &mut u_indices[u_start..u_end],
                &mut u_values[u_start..u_end],
            );
            u_ptrs.push(u_end);

            // Threshold partial pivoting across all unpivoted candidate rows.
            let mut max_abs = T::Real::ZERO;
            let mut best_row = NONE;

            for &r in &unpiv_rows[..unpiv_cnt] {
                let a = x[r].abs();

                if !a.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                if a > max_abs {
                    max_abs = a;
                    best_row = r;
                }
            }

            if best_row == NONE || max_abs == T::Real::ZERO || max_abs < min_piv {
                return Err(SolveError::singular(self.offset + new_k));
            }

            let old_k = tail_list[new_k - kept_len];
            let guessed_r = self.row_perm[old_k];
            let piv_row = if new_inv_row_perm[guessed_r] == NONE
                && row_mark[guessed_r] == tag
                && x[guessed_r].abs() >= piv_tol * max_abs
                && x[guessed_r].abs() >= min_piv
                && x[guessed_r].abs() > T::Real::ZERO
            {
                guessed_r
            } else {
                best_row
            };

            if piv_row != guessed_r {
                pivoting_occurred = true;
            }

            let diag = x[piv_row];
            x[piv_row] = T::ZERO;

            if !diag.is_finite() || diag == T::ZERO {
                return Err(SolveError::singular(self.offset + new_k));
            }

            new_row_perm[new_k] = piv_row;
            new_inv_row_perm[piv_row] = new_k;
            row_mark[piv_row] = NONE;
            new_u_diag[new_k] = diag;

            let inv_diag = KernelScalar::div_fast(T::ONE, diag);
            let safe_inv = safe_inv_diag_from(diag, inv_diag);
            let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;
            new_u_inv_diag[new_k] = safe_inv;

            for &r in &unpiv_rows[..unpiv_cnt] {
                if r == piv_row {
                    continue;
                }

                let xr = x[r];
                x[r] = T::ZERO;
                let val = if safe_inv != T::ZERO {
                    KernelScalar::mul_fast(xr, safe_inv)
                } else {
                    div_with_inv(xr, diag, inv_diag, use_mul)
                };

                if !val.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                l_indices_unpiv.push(r);
                l_values.push(val);
            }

            l_ptrs.push(l_indices_unpiv.len());
        }

        // 6. Remap `L` row indices back to final pivoted coordinates `new_inv_row_perm`.
        let mut l_indices = Vec::with_capacity(l_indices_unpiv.len());

        for &local_r in &l_indices_unpiv {
            let piv_r = new_inv_row_perm[local_r];
            debug_assert!(piv_r < n);
            l_indices.push(I::try_from_usize(piv_r).ok_or(SolveError::OutOfRange)?);
        }

        // 7. Update EGraph only when pivoting actually occurred (otherwise preserve the existing
        //    EGraph slot layout and write refreshed values directly into its slots).
        let pattern_unchanged = !pivoting_occurred
            && l_indices.len() == self.slot_l_indices.len()
            && u_indices.len() == self.slot_u_indices.len();

        if pattern_unchanged {
            let mut exact_match = true;

            for k in 0..n {
                let slot = self.slot_of_col[k];
                let s_l = &self.slot_l_indices[self.slot_l_ptrs[slot]..self.slot_l_ptrs[slot + 1]];
                let n_l = &l_indices[l_ptrs[k]..l_ptrs[k + 1]];
                let s_u = &self.slot_u_indices[self.slot_u_ptrs[slot]..self.slot_u_ptrs[slot + 1]];
                let n_u = &u_indices[u_ptrs[k]..u_ptrs[k + 1]];

                if s_l != n_l || s_u != n_u {
                    exact_match = false;
                    break;
                }
            }

            if exact_match {
                for k in 0..n {
                    let slot = self.slot_of_col[k];
                    self.slot_l_values[self.slot_l_ptrs[slot]..self.slot_l_ptrs[slot + 1]]
                        .copy_from_slice(&l_values[l_ptrs[k]..l_ptrs[k + 1]]);
                    self.slot_u_values[self.slot_u_ptrs[slot]..self.slot_u_ptrs[slot + 1]]
                        .copy_from_slice(&u_values[u_ptrs[k]..u_ptrs[k + 1]]);
                    self.slot_u_diag[slot] = new_u_diag[k];
                    self.slot_u_inv_diag[slot] = new_u_inv_diag[k];
                }

                return Ok((kept_len, tail_len, false));
            }
        }

        let raw = RawBlockFactors {
            col_perm: new_col_perm,
            row_perm: new_row_perm,
            inv_row_perm: new_inv_row_perm,
            l_ptrs,
            l_indices,
            l_values,
            u_ptrs,
            u_indices,
            u_values,
            u_diag: new_u_diag,
            u_inv_diag: new_u_inv_diag,
        };
        self.rebuild_from_raw(raw, options.cluster_min_width);
        Ok((kept_len, tail_len, true))
    }
}
