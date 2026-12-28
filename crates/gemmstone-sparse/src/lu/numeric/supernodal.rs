//! Frontal `SME2` supernodal left-looking panel sparse LU factorization and zero-DFS supernodal refactorization.

use crate::index::SparseIndex;
use crate::lu::NumericLuOptions;
use crate::lu::symbolic::MAX_SUPERNODE_PANEL;
use gemmstone_core::Arithmetic;
use gemmstone_core::SolveError;
use gemmstone_core::{Executor, Float, KernelScalar, LANE_ALIGN, MemStack, One, Zero};

use super::tape::{RefactorUpdateStep, SupernodePanel, TileDims, gemm_l21_u_tile};
use super::{
    BlockFactor, BlockInput, RefactorTols, UNPIVOTED, div_with_inv, fast_mag, fast_mag_in_range,
    fast_tol, safe_inv_diag_from, sort_sparse_lane,
};

/// Solve unit-lower triangular `L_11 * U_tile = U_tile` in place (`sw × active_pw`).
#[inline]
pub(super) fn solve_unit_lower_tile<T: KernelScalar>(
    l_dense: &[T],
    sw: usize,
    u_tile: &mut [T],
    active_pw: usize,
) {
    let use_simd = if cfg!(target_arch = "x86_64") {
        active_pw >= 4
    } else {
        active_pw >= 8
    };

    for c in 0..sw {
        let (head, tail) = u_tile.split_at_mut((c + 1) * active_pw);
        let row_c = &head[c * active_pw..(c + 1) * active_pw];

        for r in (c + 1)..sw {
            let lrc = l_dense[r * sw + c];
            if lrc == T::ZERO {
                continue;
            }
            let neg_l = -lrc;
            let row_r = &mut tail[(r - c - 1) * active_pw..(r - c) * active_pw];

            if use_simd {
                let _ = gemmstone_kernels::panel::axpy_contiguous(neg_l, row_c, row_r);
            } else {
                for a_idx in 0..active_pw {
                    row_r[a_idx] =
                        gemmstone_core::Arithmetic::mul_add(neg_l, row_c[a_idx], row_r[a_idx]);
                }
            }
        }
    }
}

/// Architecture-tuned frontal BLAS-3 GEMM cutoff: `x86_64` AVX-512F has zero mode-switch overhead,
/// benefiting from GEMM at smaller frontal panels than `aarch64` SME2 (`smstart`/`smstop`).
#[inline(always)]
fn use_frontal_gemm(h_sub: usize, sw: usize, active_pw: usize) -> bool {
    if cfg!(target_arch = "x86_64") {
        h_sub >= 8 && ((sw >= 8 && active_pw >= 4) || (sw >= 4 && active_pw >= 8))
    } else {
        h_sub >= 16 && ((sw >= 16 && active_pw >= 4) || (sw >= 8 && active_pw >= 6))
    }
}

impl<T: KernelScalar, I: SparseIndex> BlockFactor<T, I> {
    /// Supernodal left-looking panel factorization using `SME2` `gemmstone_kernels::gemm` for frontal
    /// trailing updates, followed by pre-resolved branchless & supernodal refactor tape compilation.
    pub(super) fn factor_block_supernodal(
        &mut self,
        input: BlockInput<'_, T, I>,
        options: NumericLuOptions,
        pw_cap: usize,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let BlockInput {
            col_ptrs,
            local_rows,
            src_indices,
            source_id,
            supernodes: symbolic_supernodes,
            mat_values,
            ..
        } = input;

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

        let (mut p_work, stack) = stack.make_aligned_with::<T>(n * pw_cap, LANE_ALIGN, |_| T::ZERO);
        let (mut u_tile, stack) =
            stack.make_aligned_with::<T>(pw_cap * pw_cap, LANE_ALIGN, |_| T::ZERO);
        let (mut t_tile, stack) = stack.make_aligned_with::<T>(n * pw_cap, LANE_ALIGN, |_| T::ZERO);
        let (mut col_mark, stack) = stack.make_with::<usize>(n, |_| UNPIVOTED);
        let (mut dfs_stack, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut dfs_ptr, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut reach, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut touched_rows, stack) = stack.make_with::<usize>(n, |_| 0);
        // Bit pc tracks structural reach in panel column pc, even when the value
        // is zero or an update cancels. Reuse needs every such L/U position.
        const { assert!(MAX_SUPERNODE_PANEL <= u64::BITS as usize) };
        let (mut row_mask, gemm_stack) = stack.make_with::<u64>(n, |_| 0);

        let piv_tol = T::Real::from_f64(options.pivot_tolerance);
        let min_piv = T::Real::from_f64(options.min_pivot_abs);

        let mut panels: Vec<(usize, usize)> = Vec::with_capacity(symbolic_supernodes.len());
        for &(s0, s1) in symbolic_supernodes {
            let mut c0 = s0;
            while c0 < s1 {
                let c1 = (c0 + pw_cap).min(s1);
                panels.push((c0, c1));
                c0 = c1;
            }
        }

        let mut snodes: Vec<SupernodePanel<T>> = Vec::new();
        let mut col_to_snode = vec![UNPIVOTED; n];
        let mut snode_mark: Vec<usize> = Vec::new();
        let mut panel_u: Vec<Vec<(usize, T)>> = (0..pw_cap).map(|_| Vec::new()).collect();
        let mut pack_row_mark = vec![UNPIVOTED; n];
        let mut pack_rows: Vec<u32> = Vec::new();
        let mut pack_tag = 0usize;

        for (panel_id, &(k0, k1)) in panels.iter().enumerate() {
            exec.check_cancelled()?;
            let pw = k1 - k0;
            for pu in panel_u.iter_mut().take(pw) {
                pu.clear();
            }

            // 1. Shared iterative DFS reach over all `pw` columns of panel `[k0..k1)`.
            let mut reach_len = 0usize;
            let mut touched_len = 0usize;
            for pc in 0..pw {
                let k = k0 + pc;
                for pos in col_ptrs[k]..col_ptrs[k + 1] {
                    let v = mat_values[src_indices[pos]];
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    let orig_r = local_rows[pos].to_usize();
                    p_work[orig_r * pw + pc] = v;
                    if row_mask[orig_r] == 0 {
                        touched_rows[touched_len] = orig_r;
                        touched_len += 1;
                    }
                    row_mask[orig_r] |= 1 << pc;
                    let j_root = self.inv_row_perm[orig_r];
                    if j_root != UNPIVOTED && col_mark[j_root] != panel_id {
                        col_mark[j_root] = panel_id;
                        dfs_stack[0] = j_root;
                        dfs_ptr[0] = 0;
                        let mut sp = 1usize;
                        while sp > 0 {
                            let u = dfs_stack[sp - 1];
                            let p_off = dfs_ptr[sp - 1];
                            let sid_u = col_to_snode[u];
                            if sid_u != UNPIVOTED {
                                let s_u = &snodes[sid_u];
                                let sw_u = s_u.width;
                                let h_sub_u = s_u.rows.len() - sw_u;
                                if p_off == 0 {
                                    for c_in_s in s_u.col_start..s_u.col_start + sw_u {
                                        col_mark[c_in_s] = panel_id;
                                    }
                                }
                                if p_off < h_sub_u {
                                    dfs_ptr[sp - 1] = p_off + 1;
                                    let r_child = s_u.rows[sw_u + p_off] as usize;
                                    let j_child = self.inv_row_perm[r_child];
                                    if j_child != UNPIVOTED && col_mark[j_child] != panel_id {
                                        col_mark[j_child] = panel_id;
                                        dfs_stack[sp] = j_child;
                                        dfs_ptr[sp] = 0;
                                        sp += 1;
                                    }
                                } else {
                                    sp -= 1;
                                    reach[reach_len] = s_u.col_start;
                                    reach_len += 1;
                                }
                            } else {
                                let abs_p = self.l_ptrs[u] + p_off;
                                if abs_p < self.l_ptrs[u + 1] {
                                    dfs_ptr[sp - 1] = p_off + 1;
                                    let r_child = self.l_indices[abs_p].to_usize();
                                    let j_child = self.inv_row_perm[r_child];
                                    if j_child != UNPIVOTED && col_mark[j_child] != panel_id {
                                        col_mark[j_child] = panel_id;
                                        dfs_stack[sp] = j_child;
                                        dfs_ptr[sp] = 0;
                                        sp += 1;
                                    }
                                } else {
                                    sp -= 1;
                                    reach[reach_len] = u;
                                    reach_len += 1;
                                }
                            }
                        }
                    }
                }
            }

            // 2. Ascending column order is a guaranteed valid topological order of `L`.
            reach[..reach_len].sort_unstable();

            // 3. Apply upstream supernode (`SME2` GEMM) and standalone column updates to `p_work`.
            for &j in &reach[..reach_len] {
                let sid = col_to_snode[j];
                if sid != UNPIVOTED {
                    if snode_mark[sid] == panel_id {
                        continue;
                    }
                    snode_mark[sid] = panel_id;
                    let snode = &snodes[sid];
                    let sw = snode.width;
                    let s0 = snode.col_start;
                    let h_sub = snode.rows.len() - sw;

                    let mut active_mask = 0u64;
                    for c in s0..s0 + sw {
                        let mask = row_mask[self.row_perm[c]];
                        if mask == 0 {
                            continue;
                        }
                        active_mask |= mask;
                        for &row in &self.l_indices[self.l_ptrs[c]..self.l_ptrs[c + 1]] {
                            let r = row.to_usize();
                            if row_mask[r] == 0 {
                                touched_rows[touched_len] = r;
                                touched_len += 1;
                            }
                            row_mask[r] |= mask;
                        }
                    }
                    let mut active_pw = 0usize;
                    let mut active_cols = [0usize; MAX_SUPERNODE_PANEL];
                    for pc in 0..pw {
                        if active_mask & (1 << pc) != 0 {
                            active_cols[active_pw] = pc;
                            active_pw += 1;
                        }
                    }
                    if active_pw == 0 {
                        continue;
                    }

                    for r in 0..sw {
                        let orig_r = snode.rows[r] as usize;
                        let src = &mut p_work[orig_r * pw..(orig_r + 1) * pw];
                        let dst = &mut u_tile[r * active_pw..(r + 1) * active_pw];
                        for a_idx in 0..active_pw {
                            let pc = active_cols[a_idx];
                            dst[a_idx] = src[pc];
                            src[pc] = T::ZERO;
                        }
                    }

                    solve_unit_lower_tile(&snode.l_dense, sw, &mut u_tile, active_pw);

                    for r in 0..sw {
                        let u_col_j = s0 + r;
                        let row_r = &u_tile[r * active_pw..(r + 1) * active_pw];
                        for (a_idx, &v) in row_r.iter().enumerate() {
                            let pc = active_cols[a_idx];
                            if row_mask[self.row_perm[u_col_j]] & (1 << pc) != 0 {
                                if !v.is_finite() {
                                    return Err(SolveError::NonFinite);
                                }
                                panel_u[pc].push((u_col_j, v));
                            }
                        }
                    }

                    if h_sub > 0 {
                        let l21 = &snode.l_dense[sw * sw..];
                        let use_gemm = use_frontal_gemm(h_sub, sw, active_pw);
                        if use_gemm
                            && gemm_l21_u_tile(
                                l21,
                                &u_tile[..sw * active_pw],
                                &mut t_tile[..h_sub * active_pw],
                                TileDims {
                                    h_sub,
                                    sw,
                                    pw: active_pw,
                                },
                                exec,
                                gemm_stack,
                            )
                        {
                            for r in 0..h_sub {
                                let orig_r = snode.rows[sw + r] as usize;
                                let dst = &mut p_work[orig_r * pw..(orig_r + 1) * pw];
                                let t_row = &t_tile[r * active_pw..(r + 1) * active_pw];
                                if active_pw == pw {
                                    if pw >= 8 {
                                        let _ = gemmstone_kernels::panel::axpy_contiguous(
                                            -T::ONE,
                                            t_row,
                                            dst,
                                        );
                                    } else {
                                        for pc in 0..pw {
                                            dst[pc] -= t_row[pc];
                                        }
                                    }
                                } else {
                                    for a_idx in 0..active_pw {
                                        let pc = active_cols[a_idx];
                                        dst[pc] -= t_row[a_idx];
                                    }
                                }
                            }
                        } else {
                            let use_axpy = active_pw == pw
                                && if cfg!(target_arch = "x86_64") {
                                    pw >= 4
                                } else {
                                    pw >= 8
                                };
                            for r in 0..h_sub {
                                let orig_r = snode.rows[sw + r] as usize;
                                let l_row = &l21[r * sw..(r + 1) * sw];
                                let dst = &mut p_work[orig_r * pw..(orig_r + 1) * pw];
                                for c in 0..sw {
                                    let lrc = l_row[c];
                                    if lrc == T::ZERO {
                                        continue;
                                    }
                                    let neg_l = -lrc;
                                    let u_row = &u_tile[c * active_pw..(c + 1) * active_pw];
                                    if use_axpy {
                                        let _ = gemmstone_kernels::panel::axpy_contiguous(
                                            neg_l, u_row, dst,
                                        );
                                    } else {
                                        for a_idx in 0..active_pw {
                                            let pc = active_cols[a_idx];
                                            dst[pc] = gemmstone_core::Arithmetic::mul_add(
                                                neg_l,
                                                u_row[a_idx],
                                                dst[pc],
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    let piv_orig_r = self.row_perm[j];
                    let p_row = &mut p_work[piv_orig_r * pw..(piv_orig_r + 1) * pw];
                    let mut active_cnt = 0usize;
                    let mut active_cols = [0usize; MAX_SUPERNODE_PANEL];
                    let mut active_vals = [T::ZERO; MAX_SUPERNODE_PANEL];
                    for pc in 0..pw {
                        let xj = p_row[pc];
                        if row_mask[piv_orig_r] & (1 << pc) != 0 {
                            if !xj.is_finite() {
                                return Err(SolveError::NonFinite);
                            }
                            p_row[pc] = T::ZERO;
                            panel_u[pc].push((j, xj));
                            active_cols[active_cnt] = pc;
                            active_vals[active_cnt] = -xj;
                            active_cnt += 1;
                        }
                    }
                    if active_cnt == 0 {
                        continue;
                    }
                    for p in self.l_ptrs[j]..self.l_ptrs[j + 1] {
                        let r_child = self.l_indices[p].to_usize();
                        if row_mask[r_child] == 0 {
                            touched_rows[touched_len] = r_child;
                            touched_len += 1;
                        }
                        row_mask[r_child] |= row_mask[piv_orig_r];
                        let lv = self.l_values[p];
                        let dst = &mut p_work[r_child * pw..(r_child + 1) * pw];
                        for a_idx in 0..active_cnt {
                            let pc = active_cols[a_idx];
                            dst[pc] = gemmstone_core::Arithmetic::mul_add(
                                lv,
                                active_vals[a_idx],
                                dst[pc],
                            );
                        }
                    }
                }
            }

            // 4. Intra-panel factorization (`pc = 0..pw`) with exact threshold partial pivoting.
            for pc in 0..pw {
                let k = k0 + pc;
                let u_col_start = self.u_indices.len();
                for &(j, v) in &panel_u[pc] {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    self.u_indices
                        .push(I::try_from_usize(j).ok_or(SolveError::OutOfRange)?);
                    self.u_values.push(v);
                }

                for prev_pc in 0..pc {
                    let j = k0 + prev_pc;
                    let piv_orig_r = self.row_perm[j];
                    let xj = p_work[piv_orig_r * pw + pc];
                    if row_mask[piv_orig_r] & (1 << pc) == 0 {
                        continue;
                    }
                    if !xj.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    p_work[piv_orig_r * pw + pc] = T::ZERO;
                    self.u_indices
                        .push(I::try_from_usize(j).ok_or(SolveError::OutOfRange)?);
                    self.u_values.push(xj);
                    let neg_xj = -xj;
                    for p in self.l_ptrs[j]..self.l_ptrs[j + 1] {
                        let r_child = self.l_indices[p].to_usize();
                        if row_mask[r_child] == 0 {
                            touched_rows[touched_len] = r_child;
                            touched_len += 1;
                        }
                        row_mask[r_child] |= 1 << pc;
                        let updated = gemmstone_core::Arithmetic::mul_add(
                            self.l_values[p],
                            neg_xj,
                            p_work[r_child * pw + pc],
                        );
                        if !updated.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        p_work[r_child * pw + pc] = updated;
                    }
                }
                self.u_ptrs[k + 1] = self.u_indices.len();
                sort_sparse_lane(
                    &mut self.u_indices[u_col_start..self.u_ptrs[k + 1]],
                    &mut self.u_values[u_col_start..self.u_ptrs[k + 1]],
                );

                let mut max_abs = T::Real::ZERO;
                let mut best_row = UNPIVOTED;
                for &r in &touched_rows[..touched_len] {
                    if self.inv_row_perm[r] != UNPIVOTED {
                        continue;
                    }
                    let a = p_work[r * pw + pc].abs();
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
                let diag_k_abs =
                    if self.inv_row_perm[k] == UNPIVOTED && row_mask[k] & (1 << pc) != 0 {
                        p_work[k * pw + pc].abs()
                    } else {
                        T::Real::ZERO
                    };
                let piv_row = if diag_k_abs >= piv_tol * max_abs
                    && diag_k_abs >= min_piv
                    && diag_k_abs > T::Real::ZERO
                {
                    k
                } else {
                    best_row
                };

                let diag = p_work[piv_row * pw + pc];
                p_work[piv_row * pw + pc] = T::ZERO;
                if !diag.is_finite() || diag == T::ZERO {
                    return Err(SolveError::singular(k));
                }
                self.row_perm[k] = piv_row;
                self.inv_row_perm[piv_row] = k;
                self.u_diag[k] = diag;

                let inv_diag = KernelScalar::div_fast(T::ONE, diag);
                self.u_inv_diag[k] = safe_inv_diag_from(diag, inv_diag);
                let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;
                for &r in &touched_rows[..touched_len] {
                    if self.inv_row_perm[r] != UNPIVOTED || row_mask[r] & (1 << pc) == 0 {
                        continue;
                    }
                    let v = p_work[r * pw + pc];
                    p_work[r * pw + pc] = T::ZERO;
                    let val = div_with_inv(v, diag, inv_diag, use_mul);
                    if !val.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    self.l_indices
                        .push(I::try_from_usize(r).ok_or(SolveError::OutOfRange)?);
                    self.l_values.push(val);
                }
                self.l_ptrs[k + 1] = self.l_indices.len();
            }

            for &r in &touched_rows[..touched_len] {
                row_mask[r] = 0;
                p_work[r * pw..(r + 1) * pw].fill(T::ZERO);
            }

            // 5. Pack completed panel `[k0..k1)` into a `SupernodePanel` if `pw >= 4` and dense enough.
            if pw >= 4 {
                pack_tag += 1;
                pack_rows.clear();
                for &pr in &self.row_perm[k0..k1] {
                    pack_row_mark[pr] = pack_tag;
                    pack_rows.push(pr as u32);
                }
                let mut total_l_nnz = 0usize;
                for k in k0..k1 {
                    for &index in &self.l_indices[self.l_ptrs[k]..self.l_ptrs[k + 1]] {
                        total_l_nnz += 1;
                        let r = index.to_usize();
                        if pack_row_mark[r] != pack_tag {
                            pack_row_mark[r] = pack_tag;
                            pack_rows.push(r as u32);
                        }
                    }
                }
                let h_tot = pack_rows.len();
                let h_sub = h_tot - pw;
                let max_entries = pw * h_sub + (pw * (pw - 1)) / 2;
                if h_sub >= 8 && max_entries > 0 && total_l_nnz * 100 >= max_entries * 20 {
                    let mut l_dense = vec![T::ZERO; h_tot * pw];
                    for pc in 0..pw {
                        l_dense[pc * pw + pc] = T::ONE;
                    }
                    for (r_loc, &orig_r) in pack_rows.iter().enumerate() {
                        dfs_ptr[orig_r as usize] = r_loc;
                    }
                    for pc in 0..pw {
                        let k = k0 + pc;
                        for p in self.l_ptrs[k]..self.l_ptrs[k + 1] {
                            let r_loc = dfs_ptr[self.l_indices[p].to_usize()];
                            l_dense[r_loc * pw + pc] = self.l_values[p];
                        }
                    }
                    let sid = snodes.len();
                    col_to_snode[k0..k1].fill(sid);
                    snodes.push(SupernodePanel {
                        col_start: k0,
                        width: pw,
                        rows: pack_rows.clone(),
                        l_dense,
                    });
                    snode_mark.push(UNPIVOTED);
                }
            }
        }

        // 6. Remap `l_indices` and every `snode.rows` entry to pivoted block-local coordinates.
        for idx in &mut self.l_indices {
            let piv_r = self.inv_row_perm[idx.to_usize()];
            debug_assert!(piv_r < n);
            *idx = I::try_from_usize(piv_r).ok_or(SolveError::OutOfRange)?;
        }
        for s in &mut snodes {
            for r in &mut s.rows {
                let piv_r = self.inv_row_perm[*r as usize];
                debug_assert!(piv_r < n);
                *r = piv_r as u32;
            }
        }

        self.compile_refactor_tape(local_rows, src_indices, source_id);
        self.compile_supernodal_refactor_plan(snodes, &col_to_snode);
        Ok(())
    }

    /// Supernodal `SME2` panel refactor executing pre-recorded upstream supernode updates (`ZERO` DFS)
    /// directly on `MemStack`, updating both packed `l_dense` tiles and CSC `l_values`/`u_values`.
    pub(super) fn refactor_supernodal_inner(
        &mut self,
        col_ptrs: &[usize],
        mat_values: &[T],
        tols: RefactorTols<T::Real>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<bool, SolveError> {
        let RefactorTols {
            piv_tol,
            refac_tol,
            min_piv,
        } = tols;

        let n = self.size;
        let max_pw = self.snode_plan.max_pw;
        let max_sw = self.snode_plan.max_sw;
        let max_h = self.snode_plan.max_h_sub;
        let (mut p_work, stack) = stack.make_aligned_with::<T>(n * max_pw, LANE_ALIGN, |_| T::ZERO);
        let (mut u_tile, stack) =
            stack.make_aligned_with::<T>(max_sw * max_pw, LANE_ALIGN, |_| T::ZERO);
        let (mut t_tile, stack) =
            stack.make_aligned_with::<T>(max_h * max_pw, LANE_ALIGN, |_| T::ZERO);
        let (mut touched_rows, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut row_mark, gemm_stack) = stack.make_with::<usize>(n, |_| UNPIVOTED);

        let scatter_pairs = &self.tape.scatter_pairs;
        let l_indices = &self.l_indices;
        let u_indices = &self.u_indices;
        let l_ptrs = &self.l_ptrs;
        let u_ptrs = &self.u_ptrs;
        let l_values = &mut self.l_values;
        let u_values = &mut self.u_values;
        let u_diag = &mut self.u_diag;
        let u_inv_diag = &mut self.u_inv_diag;
        let panels = &self.snode_plan.panels;
        let snodes = &mut self.snode_plan.snodes;

        let mut col_max_buf = [T::Real::ZERO; MAX_SUPERNODE_PANEL];
        let piv_tol_m = fast_tol::<T>(piv_tol);
        let refac_tol_m = fast_tol::<T>(refac_tol);
        let min_piv_m = fast_tol::<T>(min_piv);

        for (panel_id, panel) in panels.iter().enumerate() {
            exec.check_cancelled()?;
            let k0 = panel.col_start;
            let pw = panel.width;

            // L1-resident width-1 leaf/twig column path.
            if pw == 1 && panel.target_snode.is_none() {
                let k = k0;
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

                    p_work[piv_r as usize] = v;
                }

                let mut nonfinite = false;
                let us = u_ptrs[k];
                let ue = u_ptrs[k + 1];

                for (&u_idx, u_slot) in u_indices[us..ue].iter().zip(&mut u_values[us..ue]) {
                    let j = u_idx.to_usize();
                    let xj = p_work[j];
                    p_work[j] = T::ZERO;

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

                    for (&l_idx, &lv) in l_indices[ls..le].iter().zip(&l_values[ls..le]) {
                        let i = l_idx.to_usize();
                        p_work[i] = gemmstone_core::Arithmetic::mul_add(lv, neg_xj, p_work[i]);
                    }
                }

                let diag = p_work[k];
                p_work[k] = T::ZERO;

                if nonfinite || !diag.is_finite() || diag == T::ZERO {
                    p_work[..n].fill(T::ZERO);
                    return Ok(true);
                }

                let diag_m = fast_mag(diag);
                let col_fast_ok = fast_mag_in_range::<T>(diag_m, col_max_m, T::Real::ZERO, min_piv);

                if col_fast_ok {
                    if diag_m < min_piv_m || diag_m < refac_tol_m * col_max_m {
                        p_work[..n].fill(T::ZERO);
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
                        p_work[..n].fill(T::ZERO);
                        return Ok(true);
                    }
                }

                u_diag[k] = diag;
                let inv_diag = KernelScalar::div_fast(T::ONE, diag);
                u_inv_diag[k] = safe_inv_diag_from(diag, inv_diag);
                let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;

                let l_start = l_ptrs[k];
                let l_end = l_ptrs[k + 1];
                let mut max_below_m = T::Real::ZERO;
                let mut need_exact_below = !T::IS_REAL && !col_fast_ok;

                for (&r_idx, l_slot) in l_indices[l_start..l_end]
                    .iter()
                    .zip(&mut l_values[l_start..l_end])
                {
                    let i = r_idx.to_usize();
                    let xi = p_work[i];
                    p_work[i] = T::ZERO;

                    if !xi.is_finite() {
                        p_work[..n].fill(T::ZERO);
                        return Ok(true);
                    }

                    let a = fast_mag(xi);

                    if !a.is_finite() {
                        need_exact_below = true;
                    } else if a > max_below_m {
                        max_below_m = a;
                    }

                    let val = div_with_inv(xi, diag, inv_diag, use_mul);

                    if !val.is_finite() {
                        p_work[..n].fill(T::ZERO);
                        return Ok(true);
                    }

                    *l_slot = val;
                }

                if need_exact_below
                    || !fast_mag_in_range::<T>(diag_m, col_max_m, max_below_m, min_piv)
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

                continue;
            }

            let mut touched_len = 0usize;
            let mut panel_nonfinite = false;

            // 1. Scatter A[:, k0..k0+pw] directly into pivoted rows of `p_work`.
            for pc in 0..pw {
                let k = k0 + pc;
                let mut cmax = T::Real::ZERO;
                for &(src, piv_u32) in &scatter_pairs[col_ptrs[k]..col_ptrs[k + 1]] {
                    let v = mat_values[src as usize];
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    let a = v.abs();
                    if a > cmax {
                        cmax = a;
                    }
                    let piv_r = piv_u32 as usize;
                    p_work[piv_r * pw + pc] = v;
                    if row_mark[piv_r] != panel_id {
                        row_mark[piv_r] = panel_id;
                        touched_rows[touched_len] = piv_r;
                        touched_len += 1;
                    }
                }
                col_max_buf[pc] = cmax;
            }

            // 2. Execute pre-recorded upstream supernode (SME2) and column updates (ZERO DFS!).
            for step in &panel.upstream {
                match step {
                    RefactorUpdateStep::Supernode {
                        snode_id,
                        active_cols,
                        u_slots,
                    } => {
                        let snode = &snodes[*snode_id];
                        let sw = snode.width;
                        let h_sub = snode.rows.len() - sw;
                        let active_pw = active_cols.len();
                        if active_pw == 0 {
                            continue;
                        }
                        let mut any_nz = false;
                        if active_pw == pw {
                            for r in 0..sw {
                                let piv_r = snode.rows[r] as usize;
                                let src = &mut p_work[piv_r * pw..(piv_r + 1) * pw];
                                let dst = &mut u_tile[r * pw..(r + 1) * pw];
                                for pc in 0..pw {
                                    let v = src[pc];
                                    dst[pc] = v;
                                    src[pc] = T::ZERO;
                                    if v != T::ZERO {
                                        any_nz = true;
                                    }
                                }
                            }
                        } else {
                            for r in 0..sw {
                                let piv_r = snode.rows[r] as usize;
                                let src = &mut p_work[piv_r * pw..(piv_r + 1) * pw];
                                let dst = &mut u_tile[r * active_pw..(r + 1) * active_pw];
                                for (a_idx, &pc_u16) in active_cols.iter().enumerate() {
                                    let pc = pc_u16 as usize;
                                    let v = src[pc];
                                    dst[a_idx] = v;
                                    src[pc] = T::ZERO;
                                    if v != T::ZERO {
                                        any_nz = true;
                                    }
                                }
                            }
                        }
                        if !any_nz {
                            for &(_, _, u_pos) in u_slots {
                                u_values[u_pos as usize] = T::ZERO;
                            }
                            continue;
                        }
                        solve_unit_lower_tile(&snode.l_dense, sw, &mut u_tile, active_pw);
                        for &(r_in_s, a_idx, u_pos) in u_slots {
                            let v = u_tile[(r_in_s as usize) * active_pw + (a_idx as usize)];
                            if !v.is_finite() {
                                panel_nonfinite = true;
                            }
                            u_values[u_pos as usize] = v;
                        }
                        if h_sub > 0 {
                            let l21 = &snode.l_dense[sw * sw..];
                            let use_gemm = use_frontal_gemm(h_sub, sw, active_pw);
                            if use_gemm
                                && gemm_l21_u_tile(
                                    l21,
                                    &u_tile[..sw * active_pw],
                                    &mut t_tile[..h_sub * active_pw],
                                    TileDims {
                                        h_sub,
                                        sw,
                                        pw: active_pw,
                                    },
                                    exec,
                                    gemm_stack,
                                )
                            {
                                for r in 0..h_sub {
                                    let piv_r = snode.rows[sw + r] as usize;
                                    if row_mark[piv_r] != panel_id {
                                        row_mark[piv_r] = panel_id;
                                        touched_rows[touched_len] = piv_r;
                                        touched_len += 1;
                                    }
                                    let dst = &mut p_work[piv_r * pw..(piv_r + 1) * pw];
                                    let t_row = &t_tile[r * active_pw..(r + 1) * active_pw];
                                    if active_pw == pw {
                                        if pw >= 8 {
                                            let _ = gemmstone_kernels::panel::axpy_contiguous(
                                                -T::ONE,
                                                t_row,
                                                dst,
                                            );
                                        } else {
                                            for pc in 0..pw {
                                                dst[pc] -= t_row[pc];
                                            }
                                        }
                                    } else {
                                        for (a_idx, &pc_u16) in active_cols.iter().enumerate() {
                                            let pc = pc_u16 as usize;
                                            dst[pc] -= t_row[a_idx];
                                        }
                                    }
                                }
                            } else {
                                let use_axpy = active_pw == pw
                                    && if cfg!(target_arch = "x86_64") {
                                        pw >= 4
                                    } else {
                                        pw >= 8
                                    };
                                for r in 0..h_sub {
                                    let piv_r = snode.rows[sw + r] as usize;
                                    if row_mark[piv_r] != panel_id {
                                        row_mark[piv_r] = panel_id;
                                        touched_rows[touched_len] = piv_r;
                                        touched_len += 1;
                                    }
                                    let l_row = &l21[r * sw..(r + 1) * sw];
                                    let dst = &mut p_work[piv_r * pw..(piv_r + 1) * pw];
                                    for c in 0..sw {
                                        let lrc = l_row[c];
                                        if lrc == T::ZERO {
                                            continue;
                                        }
                                        let neg_l = -lrc;
                                        let u_row = &u_tile[c * active_pw..(c + 1) * active_pw];
                                        if use_axpy {
                                            let _ = gemmstone_kernels::panel::axpy_contiguous(
                                                neg_l, u_row, dst,
                                            );
                                        } else if active_pw == pw {
                                            for pc in 0..pw {
                                                dst[pc] = gemmstone_core::Arithmetic::mul_add(
                                                    neg_l, u_row[pc], dst[pc],
                                                );
                                            }
                                        } else {
                                            for (a_idx, &pc_u16) in active_cols.iter().enumerate() {
                                                let pc = pc_u16 as usize;
                                                dst[pc] = gemmstone_core::Arithmetic::mul_add(
                                                    neg_l,
                                                    u_row[a_idx],
                                                    dst[pc],
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    RefactorUpdateStep::Column { col, u_slots } => {
                        let j = *col as usize;
                        let mut active_cnt = 0usize;
                        let mut active_cols = [0usize; MAX_SUPERNODE_PANEL];
                        let mut active_vals = [T::ZERO; MAX_SUPERNODE_PANEL];
                        let p_row = &mut p_work[j * pw..(j + 1) * pw];
                        for &(pc_u16, u_pos) in u_slots {
                            let pc = pc_u16 as usize;
                            let xj = p_row[pc];
                            p_row[pc] = T::ZERO;
                            if !xj.is_finite() {
                                panel_nonfinite = true;
                            }
                            u_values[u_pos as usize] = xj;
                            if xj != T::ZERO {
                                active_cols[active_cnt] = pc;
                                active_vals[active_cnt] = -xj;
                                active_cnt += 1;
                            }
                        }
                        if active_cnt == 0 {
                            continue;
                        }
                        for l_pos in l_ptrs[j]..l_ptrs[j + 1] {
                            let i = l_indices[l_pos].to_usize();
                            if row_mark[i] != panel_id {
                                row_mark[i] = panel_id;
                                touched_rows[touched_len] = i;
                                touched_len += 1;
                            }
                            let lv = l_values[l_pos];
                            let dst = &mut p_work[i * pw..(i + 1) * pw];
                            for a_idx in 0..active_cnt {
                                let pc = active_cols[a_idx];
                                dst[pc] = gemmstone_core::Arithmetic::mul_add(
                                    lv,
                                    active_vals[a_idx],
                                    dst[pc],
                                );
                            }
                        }
                    }
                }
            }

            // 3. Intra-panel factorization with pivot stability checks & in-place `l_dense` refresh.
            if let Some(sid) = panel.target_snode {
                let s = &mut snodes[sid];
                s.l_dense.fill(T::ZERO);
                for pc in 0..pw {
                    s.l_dense[pc * pw + pc] = T::ONE;
                }
            }
            let mut intra_idx = 0usize;
            for pc in 0..pw {
                let k = k0 + pc;
                let diag = p_work[k * pw + pc];
                p_work[k * pw + pc] = T::ZERO;
                let diag_abs = diag.abs();
                let l_start = l_ptrs[k];
                let l_end = l_ptrs[k + 1];
                let mut max_below = T::Real::ZERO;
                let mut nonfinite = panel_nonfinite || !diag.is_finite();
                for &r_idx in &l_indices[l_start..l_end] {
                    let a = p_work[r_idx.to_usize() * pw + pc].abs();
                    if !a.is_finite() {
                        nonfinite = true;
                    } else if a > max_below {
                        max_below = a;
                    }
                }
                if nonfinite
                    || diag == T::ZERO
                    || diag_abs < min_piv
                    || diag_abs < refac_tol * col_max_buf[pc]
                    || (max_below > T::Real::ZERO && diag_abs < piv_tol * max_below)
                {
                    for &r in &touched_rows[..touched_len] {
                        p_work[r * pw..(r + 1) * pw].fill(T::ZERO);
                    }
                    return Ok(true);
                }
                u_diag[k] = diag;
                let inv_diag = KernelScalar::div_fast(T::ONE, diag);
                u_inv_diag[k] = safe_inv_diag_from(diag, inv_diag);
                let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;
                let target_snode = panel.target_snode;
                let l_base = panel.l_base_pos;
                for l_pos in l_start..l_end {
                    let i = l_indices[l_pos].to_usize();
                    let xi = p_work[i * pw + pc];
                    p_work[i * pw + pc] = T::ZERO;
                    let val = div_with_inv(xi, diag, inv_diag, use_mul);
                    if !val.is_finite() {
                        for &r in &touched_rows[..touched_len] {
                            p_work[r * pw..(r + 1) * pw].fill(T::ZERO);
                        }
                        return Ok(true);
                    }
                    l_values[l_pos] = val;
                    if let Some(sid) = target_snode {
                        let off = panel.l_dense_offsets[l_pos - l_base] as usize;
                        snodes[sid].l_dense[off] = val;
                    }
                }

                // Right-looking intra-panel update onto columns `(pc + 1)..pw`.
                if pc + 1 < pw {
                    let mut active_cnt = 0usize;
                    let mut active_cols = [0usize; MAX_SUPERNODE_PANEL];
                    let mut active_vals = [T::ZERO; MAX_SUPERNODE_PANEL];
                    let row_k = &mut p_work[k * pw..(k + 1) * pw];
                    for (next_pc, entry) in row_k.iter_mut().enumerate().skip(pc + 1) {
                        let xj = *entry;
                        if !xj.is_finite() {
                            panel_nonfinite = true;
                        }
                        if xj != T::ZERO {
                            *entry = T::ZERO;
                            active_cols[active_cnt] = next_pc;
                            active_vals[active_cnt] = -xj;
                            active_cnt += 1;
                        }
                    }
                    while intra_idx < panel.intra_u_slots.len()
                        && panel.intra_u_slots[intra_idx].0 as usize == pc
                    {
                        let (_, dst_pc, u_pos) = panel.intra_u_slots[intra_idx];
                        let mut val = T::ZERO;
                        for a_idx in 0..active_cnt {
                            if active_cols[a_idx] == dst_pc as usize {
                                val = -active_vals[a_idx];
                                break;
                            }
                        }
                        u_values[u_pos as usize] = val;
                        intra_idx += 1;
                    }
                    if active_cnt > 0 {
                        for l_pos in l_start..l_end {
                            let i = l_indices[l_pos].to_usize();
                            if row_mark[i] != panel_id {
                                row_mark[i] = panel_id;
                                touched_rows[touched_len] = i;
                                touched_len += 1;
                            }
                            let lv = l_values[l_pos];
                            let dst = &mut p_work[i * pw..(i + 1) * pw];
                            for a_idx in 0..active_cnt {
                                let dst_pc = active_cols[a_idx];
                                dst[dst_pc] = gemmstone_core::Arithmetic::mul_add(
                                    lv,
                                    active_vals[a_idx],
                                    dst[dst_pc],
                                );
                            }
                        }
                    }
                }
            }

            for &r in &touched_rows[..touched_len] {
                p_work[r * pw..(r + 1) * pw].fill(T::ZERO);
            }
        }
        Ok(false)
    }
}
