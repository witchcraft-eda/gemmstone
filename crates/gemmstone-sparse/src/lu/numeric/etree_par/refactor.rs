//! Parallel etree-scheduled numeric refactorization (scalar and supernodal) for [`BlockFactor`].

use super::*;

/// Split offsets for partitioning parent factor slices into left/right etree subtrees.
#[derive(Clone, Copy)]
struct RefactorSplit {
    l_mid: usize,
    l_sep: usize,
    u_mid: usize,
    u_sep: usize,
    left_len: usize,
    right_len: usize,
}

/// Mutable per-subtree `L`/`U` value and diagonal slices for parallel etree refactor.
struct RefactorSlices<'a, T> {
    l_values: &'a mut [T],
    u_values: &'a mut [T],
    u_diag: &'a mut [T],
    u_inv_diag: &'a mut [T],
}

impl<T> RefactorSlices<'_, T> {
    fn split_children(
        &mut self,
        split: RefactorSplit,
    ) -> (RefactorSlices<'_, T>, RefactorSlices<'_, T>) {
        let (lv_l, rem) = self.l_values.split_at_mut(split.l_mid);
        let (lv_r, _) = rem.split_at_mut(split.l_sep - split.l_mid);

        let (uv_l, rem) = self.u_values.split_at_mut(split.u_mid);
        let (uv_r, _) = rem.split_at_mut(split.u_sep - split.u_mid);

        let (ud_l, rem) = self.u_diag.split_at_mut(split.left_len);
        let (ud_r, _) = rem.split_at_mut(split.right_len);

        let (uid_l, rem) = self.u_inv_diag.split_at_mut(split.left_len);
        let (uid_r, _) = rem.split_at_mut(split.right_len);

        (
            RefactorSlices {
                l_values: lv_l,
                u_values: uv_l,
                u_diag: ud_l,
                u_inv_diag: uid_l,
            },
            RefactorSlices {
                l_values: lv_r,
                u_values: uv_r,
                u_diag: ud_r,
                u_inv_diag: uid_r,
            },
        )
    }
}

/// Panel index span and base offsets for a supernodal etree refactor task.
#[derive(Clone, Copy)]
struct SnodeRefactorSpan {
    base_col: usize,
    snode_base: usize,
    p_begin: usize,
    p_end: usize,
}

/// Mutable per-subtree supernode panels and `L`/`U` factor slices for parallel supernodal refactor.
struct SnodeRefactorSlices<'a, T: KernelScalar> {
    snodes: &'a mut [SupernodePanel<T>],
    factors: RefactorSlices<'a, T>,
}

/// Read-only context for zero-allocation parallel elimination-tree fixed-pivot `refactor`.
struct LuRefactorCtx<'a, T: KernelScalar, I: SparseIndex> {
    n: usize,
    col_ptrs: &'a [usize],
    scatter_pairs: &'a [(u32, u32)],
    l_ptrs: &'a [usize],
    l_indices: &'a [I],
    u_ptrs: &'a [usize],
    u_indices: &'a [I],
    etree_plan: &'a LuEtreeParallelPlan,
    mat_values: &'a [T],
    piv_tol: T::Real,
    refac_tol: T::Real,
    min_piv: T::Real,
}

fn refactor_etree_range<T: KernelScalar, I: SparseIndex>(
    ctx: &LuRefactorCtx<'_, T, I>,
    base_col: usize,
    col_begin: usize,
    col_end: usize,
    slices: RefactorSlices<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    let RefactorSlices {
        l_values,
        u_values,
        u_diag,
        u_inv_diag,
    } = slices;

    let n = ctx.n;
    let l_base = ctx.l_ptrs[base_col];
    let u_base = ctx.u_ptrs[base_col];
    let (mut x, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

    let piv_tol_m = fast_tol::<T>(ctx.piv_tol);
    let refac_tol_m = fast_tol::<T>(ctx.refac_tol);
    let min_piv_m = fast_tol::<T>(ctx.min_piv);

    for k in col_begin..col_end {
        if (k - col_begin).is_multiple_of(64) {
            exec.check_cancelled()?;
        }

        let c_start = ctx.col_ptrs[k];
        let c_end = ctx.col_ptrs[k + 1];
        let mut col_max_m = T::Real::ZERO;

        for &(src, piv_r) in &ctx.scatter_pairs[c_start..c_end] {
            let v = ctx.mat_values[src as usize];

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
        let us = ctx.u_ptrs[k];
        let ue = ctx.u_ptrs[k + 1];

        for (&u_idx, u_slot) in ctx.u_indices[us..ue]
            .iter()
            .zip(&mut u_values[(us - u_base)..(ue - u_base)])
        {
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
            let ls = ctx.l_ptrs[j];
            let le = ctx.l_ptrs[j + 1];

            for (&l_idx, &lv) in ctx.l_indices[ls..le]
                .iter()
                .zip(&l_values[(ls - l_base)..(le - l_base)])
            {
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
        let col_fast_ok = fast_mag_in_range::<T>(diag_m, col_max_m, T::Real::ZERO, ctx.min_piv);

        if col_fast_ok {
            if diag_m < min_piv_m || diag_m < refac_tol_m * col_max_m {
                return Ok(true);
            }
        } else {
            let diag_abs = diag.abs();
            let mut col_max = T::Real::ZERO;

            for &(src, _) in &ctx.scatter_pairs[c_start..c_end] {
                let a = ctx.mat_values[src as usize].abs();

                if a > col_max {
                    col_max = a;
                }
            }

            if diag_abs < ctx.min_piv || diag_abs < ctx.refac_tol * col_max {
                return Ok(true);
            }
        }

        u_diag[k - base_col] = diag;
        let inv_diag = KernelScalar::div_fast(T::ONE, diag);
        let safe_inv = safe_inv_diag_from(diag, inv_diag);
        u_inv_diag[k - base_col] = safe_inv;

        let l_start = ctx.l_ptrs[k];
        let l_end = ctx.l_ptrs[k + 1];
        let mut max_below_m = T::Real::ZERO;
        let mut need_exact_below = !T::IS_REAL && !col_fast_ok;
        let mut l_nonfinite = false;

        if safe_inv != T::ZERO {
            for (&r_idx, l_slot) in ctx.l_indices[l_start..l_end]
                .iter()
                .zip(&mut l_values[(l_start - l_base)..(l_end - l_base)])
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

            for (&r_idx, l_slot) in ctx.l_indices[l_start..l_end]
                .iter()
                .zip(&mut l_values[(l_start - l_base)..(l_end - l_base)])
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

        if need_exact_below || !fast_mag_in_range::<T>(diag_m, col_max_m, max_below_m, ctx.min_piv)
        {
            let mut max_l_ratio = T::Real::ZERO;

            for &lv in &l_values[(l_start - l_base)..(l_end - l_base)] {
                let a = lv.abs();

                if !a.is_finite() {
                    return Ok(true);
                }

                if a > max_l_ratio {
                    max_l_ratio = a;
                }
            }

            if max_l_ratio > T::Real::ZERO && T::Real::ONE < ctx.piv_tol * max_l_ratio {
                return Ok(true);
            }
        } else if max_below_m > T::Real::ZERO && diag_m < piv_tol_m * max_below_m {
            return Ok(true);
        }
    }

    Ok(false)
}

fn refactor_etree_node<T: KernelScalar, I: SparseIndex>(
    node_idx: usize,
    base_col: usize,
    ctx: &LuRefactorCtx<'_, T, I>,
    mut slices: RefactorSlices<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    match ctx.etree_plan.nodes[node_idx] {
        LuEtreeTask::Seq { start, end } => {
            refactor_etree_range(ctx, base_col, start, end, slices, exec, stack)
        }
        LuEtreeTask::Fork {
            left,
            right,
            start,
            mid,
            sep,
            end,
        } => {
            if exec.lanes() <= 1 {
                return refactor_etree_range(ctx, base_col, start, end, slices, exec, stack);
            }

            debug_assert_eq!(start, base_col);
            let left_len = mid - start;
            let right_len = sep - mid;
            let l_base = ctx.l_ptrs[start];
            let l_mid = ctx.l_ptrs[mid] - l_base;
            let l_sep = ctx.l_ptrs[sep] - l_base;
            let u_base = ctx.u_ptrs[start];
            let u_mid = ctx.u_ptrs[mid] - u_base;
            let u_sep = ctx.u_ptrs[sep] - u_base;

            let repivot_children = {
                let (slices_l, slices_r) = slices.split_children(RefactorSplit {
                    l_mid,
                    l_sep,
                    u_mid,
                    u_sep,
                    left_len,
                    right_len,
                });

                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| refactor_etree_node(left, start, ctx, slices_l, el, sl),
                    |er, sr| refactor_etree_node(right, mid, ctx, slices_r, er, sr),
                );

                res_l? | res_r?
            };

            if repivot_children {
                return Ok(true);
            }

            if sep < end {
                return refactor_etree_range(ctx, base_col, sep, end, slices, exec, stack);
            }

            Ok(false)
        }
    }
}

impl<T: KernelScalar, I: SparseIndex> BlockFactor<T, I> {
    /// Attempt lock-free task-DAG elimination-tree parallel factorization for a large diagonal
    /// block when `exec.lanes() > 1` and `etree_plan.has_parallelism()`.
    ///
    /// Returns `Ok(true)` if parallel factorization completed with exact threshold partial
    /// pivoting stability, or `Ok(false)` to request seamless sequential unrestricted pivoting.
    pub(in crate::lu::numeric) fn try_factor_block_etree_parallel(
        &mut self,
        input: BlockInput<'_, T, I>,
        options: NumericLuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<bool, SolveError> {
        let BlockInput {
            col_ptrs,
            local_rows,
            src_indices,
            source_id,
            supernodes,
            etree_plan,
            mat_values,
        } = input;

        let n = self.size;

        if exec.lanes() <= 1 || !etree_plan.has_parallelism() || n == 0 {
            return Ok(false);
        }

        if self.inv_row_perm.len() != n {
            self.inv_row_perm.resize(n, UNPIVOTED);
        }

        self.inv_row_perm.fill(UNPIVOTED);
        self.row_perm.fill(0);
        self.u_diag.fill(T::ZERO);
        self.u_inv_diag.fill(T::ZERO);
        self.etree_pivots_isolated = false;
        self.snode_plan.enabled = false;
        self.snode_plan.snodes.clear();
        self.snode_plan.panels.clear();

        let ctx = LuEtreeCtx {
            n,
            col_ptrs,
            local_rows,
            src_indices,
            supernodes,
            etree_plan,
            mat_values,
            piv_tol: T::Real::from_f64(options.pivot_tolerance),
            min_piv: T::Real::from_f64(options.min_pivot_abs),
        };

        let outcome = factor_etree_node(
            0,
            &ctx,
            FactorSlices {
                row_perm: &mut self.row_perm,
                inv_row_perm: &mut self.inv_row_perm,
                u_diag: &mut self.u_diag,
                u_inv_diag: &mut self.u_inv_diag,
            },
            exec,
            stack,
        )?;

        let SubtreeOutcome::Factored(mut root) = outcome else {
            return Ok(false);
        };

        debug_assert_eq!(root.col_start, 0);
        debug_assert_eq!(root.col_end, n);
        debug_assert_eq!(root.l_ptrs.len(), n + 1);
        debug_assert_eq!(root.u_ptrs.len(), n + 1);

        // Remap `l_indices` and packed `SupernodePanel::rows` to pivoted coordinates.
        for idx in &mut root.l_indices {
            let piv_r = self.inv_row_perm[idx.to_usize()];
            debug_assert!(piv_r < n);
            *idx = I::try_from_usize(piv_r).ok_or(SolveError::OutOfRange)?;
        }

        for s in &mut root.snodes {
            for r in &mut s.rows {
                let piv_r = self.inv_row_perm[*r as usize];
                debug_assert!(piv_r < n);
                *r = piv_r as u32;
            }
        }

        self.l_ptrs = root.l_ptrs;
        self.l_indices = root.l_indices;
        self.l_values = root.l_values;
        self.u_ptrs = root.u_ptrs;
        self.u_indices = root.u_indices;
        self.u_values = root.u_values;

        self.compile_refactor_tape(local_rows, src_indices, source_id);
        self.compile_supernodal_refactor_plan(root.snodes, &root.col_to_snode);
        self.etree_pivots_isolated = true;
        Ok(true)
    }
}

/// Read-only context for zero-allocation parallel supernodal `SME2` elimination-tree refactor.
struct LuSnodeRefactorCtx<'a, T: KernelScalar, I: SparseIndex> {
    n: usize,
    col_ptrs: &'a [usize],
    scatter_pairs: &'a [(u32, u32)],
    l_ptrs: &'a [usize],
    l_indices: &'a [I],
    u_ptrs: &'a [usize],
    u_indices: &'a [I],
    panels: &'a [RefactorPanelPlan],
    max_pw: usize,
    max_sw: usize,
    max_h_sub: usize,
    etree_plan: &'a LuEtreeParallelPlan,
    mat_values: &'a [T],
    piv_tol: T::Real,
    refac_tol: T::Real,
    min_piv: T::Real,
}

fn refactor_snode_etree_range<T: KernelScalar, I: SparseIndex>(
    ctx: &LuSnodeRefactorCtx<'_, T, I>,
    span: SnodeRefactorSpan,
    out: SnodeRefactorSlices<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    let SnodeRefactorSpan {
        base_col,
        snode_base,
        p_begin,
        p_end,
    } = span;

    if p_begin >= p_end {
        return Ok(false);
    }

    let SnodeRefactorSlices {
        snodes,
        factors:
            RefactorSlices {
                l_values,
                u_values,
                u_diag,
                u_inv_diag,
            },
    } = out;

    let n = ctx.n;
    let l_base = ctx.l_ptrs[base_col];
    let u_base = ctx.u_ptrs[base_col];
    let max_pw = ctx.max_pw;
    let max_sw = ctx.max_sw;
    let max_h = ctx.max_h_sub;

    let (mut p_work, stack) = stack.make_aligned_with::<T>(n * max_pw, LANE_ALIGN, |_| T::ZERO);
    let (mut u_tile, stack) =
        stack.make_aligned_with::<T>(max_sw * max_pw, LANE_ALIGN, |_| T::ZERO);
    let (mut t_tile, stack) = stack.make_aligned_with::<T>(max_h * max_pw, LANE_ALIGN, |_| T::ZERO);
    let (mut touched_rows, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut row_mark, gemm_stack) = stack.make_with::<usize>(n, |_| UNPIVOTED);

    let mut col_max_buf = [T::Real::ZERO; MAX_SUPERNODE_PANEL];
    let piv_tol_m = fast_tol::<T>(ctx.piv_tol);
    let refac_tol_m = fast_tol::<T>(ctx.refac_tol);
    let min_piv_m = fast_tol::<T>(ctx.min_piv);

    for (local_pid, panel) in ctx.panels[p_begin..p_end].iter().enumerate() {
        exec.check_cancelled()?;
        let panel_id = local_pid;
        let k0 = panel.col_start;
        let pw = panel.width;

        // Width-1 standalone leaf/twig column fast path.
        if pw == 1 && panel.target_snode.is_none() {
            let k = k0;
            let c_start = ctx.col_ptrs[k];
            let c_end = ctx.col_ptrs[k + 1];
            let mut col_max_m = T::Real::ZERO;

            for &(src, piv_r) in &ctx.scatter_pairs[c_start..c_end] {
                let v = ctx.mat_values[src as usize];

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
            let us = ctx.u_ptrs[k];
            let ue = ctx.u_ptrs[k + 1];

            for (&u_idx, u_slot) in ctx.u_indices[us..ue]
                .iter()
                .zip(&mut u_values[(us - u_base)..(ue - u_base)])
            {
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
                let ls = ctx.l_ptrs[j];
                let le = ctx.l_ptrs[j + 1];

                for (&l_idx, &lv) in ctx.l_indices[ls..le]
                    .iter()
                    .zip(&l_values[(ls - l_base)..(le - l_base)])
                {
                    let i = l_idx.to_usize();
                    p_work[i] = Arithmetic::mul_add(lv, neg_xj, p_work[i]);
                }
            }

            let diag = p_work[k];
            p_work[k] = T::ZERO;

            if nonfinite || !diag.is_finite() || diag == T::ZERO {
                p_work[..n].fill(T::ZERO);
                return Ok(true);
            }

            let diag_m = fast_mag(diag);
            let col_fast_ok = fast_mag_in_range::<T>(diag_m, col_max_m, T::Real::ZERO, ctx.min_piv);

            if col_fast_ok {
                if diag_m < min_piv_m || diag_m < refac_tol_m * col_max_m {
                    p_work[..n].fill(T::ZERO);
                    return Ok(true);
                }
            } else {
                let diag_abs = diag.abs();
                let mut col_max = T::Real::ZERO;

                for &(src, _) in &ctx.scatter_pairs[c_start..c_end] {
                    let a = ctx.mat_values[src as usize].abs();

                    if a > col_max {
                        col_max = a;
                    }
                }

                if diag_abs < ctx.min_piv || diag_abs < ctx.refac_tol * col_max {
                    p_work[..n].fill(T::ZERO);
                    return Ok(true);
                }
            }

            u_diag[k - base_col] = diag;
            let inv_diag = KernelScalar::div_fast(T::ONE, diag);
            u_inv_diag[k - base_col] = safe_inv_diag_from(diag, inv_diag);
            let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;

            let l_start = ctx.l_ptrs[k];
            let l_end = ctx.l_ptrs[k + 1];
            let mut max_below_m = T::Real::ZERO;
            let mut need_exact_below = !T::IS_REAL && !col_fast_ok;

            for (&r_idx, l_slot) in ctx.l_indices[l_start..l_end]
                .iter()
                .zip(&mut l_values[(l_start - l_base)..(l_end - l_base)])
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
                || !fast_mag_in_range::<T>(diag_m, col_max_m, max_below_m, ctx.min_piv)
            {
                let mut max_l_ratio = T::Real::ZERO;

                for &lv in &l_values[(l_start - l_base)..(l_end - l_base)] {
                    let a = lv.abs();

                    if !a.is_finite() {
                        return Ok(true);
                    }

                    if a > max_l_ratio {
                        max_l_ratio = a;
                    }
                }

                if max_l_ratio > T::Real::ZERO && T::Real::ONE < ctx.piv_tol * max_l_ratio {
                    return Ok(true);
                }
            } else if max_below_m > T::Real::ZERO && diag_m < piv_tol_m * max_below_m {
                return Ok(true);
            }

            continue;
        }

        let mut touched_len = 0usize;
        let mut panel_nonfinite = false;

        for pc in 0..pw {
            let k = k0 + pc;
            let mut cmax = T::Real::ZERO;

            for &(src, piv_u32) in &ctx.scatter_pairs[ctx.col_ptrs[k]..ctx.col_ptrs[k + 1]] {
                let v = ctx.mat_values[src as usize];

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

        for step in &panel.upstream {
            match step {
                RefactorUpdateStep::Supernode {
                    snode_id,
                    active_cols,
                    u_slots,
                } => {
                    let snode = &snodes[*snode_id - snode_base];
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
                            u_values[(u_pos as usize) - u_base] = T::ZERO;
                        }

                        continue;
                    }

                    solve_unit_lower_tile(&snode.l_dense, sw, &mut u_tile, active_pw);

                    for &(r_in_s, a_idx, u_pos) in u_slots {
                        let v = u_tile[(r_in_s as usize) * active_pw + (a_idx as usize)];

                        if !v.is_finite() {
                            panel_nonfinite = true;
                        }

                        u_values[(u_pos as usize) - u_base] = v;
                    }

                    if h_sub > 0 {
                        let l21 = &snode.l_dense[sw * sw..];
                        let use_gemm = h_sub >= 16
                            && ((sw >= 16 && active_pw >= 4) || (sw >= 8 && active_pw >= 6));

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
                                    for pc in 0..pw {
                                        dst[pc] -= t_row[pc];
                                    }
                                } else {
                                    for (a_idx, &pc_u16) in active_cols.iter().enumerate() {
                                        let pc = pc_u16 as usize;
                                        dst[pc] -= t_row[a_idx];
                                    }
                                }
                            }
                        } else {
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

                                    if active_pw == pw {
                                        for pc in 0..pw {
                                            dst[pc] =
                                                Arithmetic::mul_add(neg_l, u_row[pc], dst[pc]);
                                        }
                                    } else {
                                        for (a_idx, &pc_u16) in active_cols.iter().enumerate() {
                                            let pc = pc_u16 as usize;
                                            dst[pc] =
                                                Arithmetic::mul_add(neg_l, u_row[a_idx], dst[pc]);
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

                        u_values[(u_pos as usize) - u_base] = xj;

                        if xj != T::ZERO {
                            active_cols[active_cnt] = pc;
                            active_vals[active_cnt] = -xj;
                            active_cnt += 1;
                        }
                    }

                    if active_cnt == 0 {
                        continue;
                    }

                    for l_pos in ctx.l_ptrs[j]..ctx.l_ptrs[j + 1] {
                        let i = ctx.l_indices[l_pos].to_usize();

                        if row_mark[i] != panel_id {
                            row_mark[i] = panel_id;
                            touched_rows[touched_len] = i;
                            touched_len += 1;
                        }

                        let lv = l_values[l_pos - l_base];
                        let dst = &mut p_work[i * pw..(i + 1) * pw];

                        for a_idx in 0..active_cnt {
                            let pc = active_cols[a_idx];
                            dst[pc] = Arithmetic::mul_add(lv, active_vals[a_idx], dst[pc]);
                        }
                    }
                }
            }
        }

        if let Some(sid) = panel.target_snode {
            let s = &mut snodes[sid - snode_base];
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
            let l_start = ctx.l_ptrs[k];
            let l_end = ctx.l_ptrs[k + 1];
            let mut max_below = T::Real::ZERO;
            let mut nonfinite = panel_nonfinite || !diag.is_finite();

            for &r_idx in &ctx.l_indices[l_start..l_end] {
                let a = p_work[r_idx.to_usize() * pw + pc].abs();

                if !a.is_finite() {
                    nonfinite = true;
                } else if a > max_below {
                    max_below = a;
                }
            }

            if nonfinite
                || diag == T::ZERO
                || diag_abs < ctx.min_piv
                || diag_abs < ctx.refac_tol * col_max_buf[pc]
                || (max_below > T::Real::ZERO && diag_abs < ctx.piv_tol * max_below)
            {
                for &r in &touched_rows[..touched_len] {
                    p_work[r * pw..(r + 1) * pw].fill(T::ZERO);
                }

                return Ok(true);
            }

            u_diag[k - base_col] = diag;
            let inv_diag = KernelScalar::div_fast(T::ONE, diag);
            u_inv_diag[k - base_col] = safe_inv_diag_from(diag, inv_diag);
            let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;
            let target_snode = panel.target_snode;
            let panel_l_base = panel.l_base_pos;

            for l_pos in l_start..l_end {
                let i = ctx.l_indices[l_pos].to_usize();
                let xi = p_work[i * pw + pc];
                p_work[i * pw + pc] = T::ZERO;
                let val = div_with_inv(xi, diag, inv_diag, use_mul);

                if !val.is_finite() {
                    for &r in &touched_rows[..touched_len] {
                        p_work[r * pw..(r + 1) * pw].fill(T::ZERO);
                    }

                    return Ok(true);
                }

                l_values[l_pos - l_base] = val;

                if let Some(sid) = target_snode {
                    let off = panel.l_dense_offsets[l_pos - panel_l_base] as usize;
                    snodes[sid - snode_base].l_dense[off] = val;
                }
            }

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

                    u_values[(u_pos as usize) - u_base] = val;
                    intra_idx += 1;
                }

                if active_cnt > 0 {
                    for l_pos in l_start..l_end {
                        let i = ctx.l_indices[l_pos].to_usize();

                        if row_mark[i] != panel_id {
                            row_mark[i] = panel_id;
                            touched_rows[touched_len] = i;
                            touched_len += 1;
                        }

                        let lv = l_values[l_pos - l_base];
                        let dst = &mut p_work[i * pw..(i + 1) * pw];

                        for a_idx in 0..active_cnt {
                            let dst_pc = active_cols[a_idx];
                            dst[dst_pc] = Arithmetic::mul_add(lv, active_vals[a_idx], dst[dst_pc]);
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

fn refactor_snode_etree_node<T: KernelScalar, I: SparseIndex>(
    node_idx: usize,
    base_col: usize,
    snode_base: usize,
    ctx: &LuSnodeRefactorCtx<'_, T, I>,
    mut out: SnodeRefactorSlices<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    let p_at = |col: usize| ctx.panels.partition_point(|p| p.col_start < col);

    match ctx.etree_plan.nodes[node_idx] {
        LuEtreeTask::Seq { start, end } => refactor_snode_etree_range(
            ctx,
            SnodeRefactorSpan {
                base_col,
                snode_base,
                p_begin: p_at(start),
                p_end: p_at(end),
            },
            out,
            exec,
            stack,
        ),
        LuEtreeTask::Fork {
            left,
            right,
            start,
            mid,
            sep,
            end,
        } => {
            if exec.lanes() <= 1 {
                return refactor_snode_etree_range(
                    ctx,
                    SnodeRefactorSpan {
                        base_col,
                        snode_base,
                        p_begin: p_at(start),
                        p_end: p_at(end),
                    },
                    out,
                    exec,
                    stack,
                );
            }

            debug_assert_eq!(start, base_col);
            let s_mid_rel = out.snodes.partition_point(|s| s.col_start < mid);
            let s_sep_rel = out.snodes.partition_point(|s| s.col_start < sep);

            let left_len = mid - start;
            let right_len = sep - mid;
            let l_base = ctx.l_ptrs[start];
            let l_mid = ctx.l_ptrs[mid] - l_base;
            let l_sep = ctx.l_ptrs[sep] - l_base;
            let u_base = ctx.u_ptrs[start];
            let u_mid = ctx.u_ptrs[mid] - u_base;
            let u_sep = ctx.u_ptrs[sep] - u_base;

            let repivot_children = {
                let (sn_l, rem) = out.snodes.split_at_mut(s_mid_rel);
                let (sn_r, _) = rem.split_at_mut(s_sep_rel - s_mid_rel);

                let (fac_l, fac_r) = out.factors.split_children(RefactorSplit {
                    l_mid,
                    l_sep,
                    u_mid,
                    u_sep,
                    left_len,
                    right_len,
                });

                let out_l = SnodeRefactorSlices {
                    snodes: sn_l,
                    factors: fac_l,
                };
                let out_r = SnodeRefactorSlices {
                    snodes: sn_r,
                    factors: fac_r,
                };

                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| refactor_snode_etree_node(left, start, snode_base, ctx, out_l, el, sl),
                    |er, sr| {
                        refactor_snode_etree_node(
                            right,
                            mid,
                            snode_base + s_mid_rel,
                            ctx,
                            out_r,
                            er,
                            sr,
                        )
                    },
                );

                res_l? | res_r?
            };

            if repivot_children {
                return Ok(true);
            }

            if sep < end {
                return refactor_snode_etree_range(
                    ctx,
                    SnodeRefactorSpan {
                        base_col,
                        snode_base,
                        p_begin: p_at(sep),
                        p_end: p_at(end),
                    },
                    out,
                    exec,
                    stack,
                );
            }

            Ok(false)
        }
    }
}

impl<T: KernelScalar, I: SparseIndex> BlockFactor<T, I> {
    /// Zero-allocation parallel fixed-pivot elimination-tree refactorization for blocks whose
    /// pivots remain isolated within their elimination-tree subtrees.
    ///
    /// Returns `Ok(true)` if any column failed stability checks and requires full repivoting.
    pub(in crate::lu::numeric) fn refactor_block_etree_parallel(
        &mut self,
        input: BlockInput<'_, T, I>,
        tols: RefactorTols<T::Real>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<bool, SolveError> {
        let BlockInput {
            col_ptrs,
            etree_plan,
            mat_values,
            ..
        } = input;
        let RefactorTols {
            piv_tol,
            refac_tol,
            min_piv,
        } = tols;

        let n = self.size;

        // Fast supernodal SME2 parallel etree refactor when supernode panels are active and
        // fissioned scratch holds the panel working buffers.
        if self.snode_plan.enabled {
            let max_pw = self.snode_plan.max_pw;
            let max_sw = self.snode_plan.max_sw;
            let max_h = self.snode_plan.max_h_sub;
            let per_lane = StackReq::new_aligned::<T>(n * max_pw, LANE_ALIGN)
                .and(StackReq::new_aligned::<T>(max_sw * max_pw, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(max_h * max_pw, LANE_ALIGN))
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<usize>(n));

            if stack.can_hold(exec.fission_scratch_req(per_lane)) {
                let ctx = LuSnodeRefactorCtx {
                    n,
                    col_ptrs,
                    scatter_pairs: &self.tape.scatter_pairs,
                    l_ptrs: &self.l_ptrs,
                    l_indices: &self.l_indices,
                    u_ptrs: &self.u_ptrs,
                    u_indices: &self.u_indices,
                    panels: &self.snode_plan.panels,
                    max_pw,
                    max_sw,
                    max_h_sub: max_h,
                    etree_plan,
                    mat_values,
                    piv_tol,
                    refac_tol,
                    min_piv,
                };

                return refactor_snode_etree_node(
                    0,
                    0,
                    0,
                    &ctx,
                    SnodeRefactorSlices {
                        snodes: &mut self.snode_plan.snodes,
                        factors: RefactorSlices {
                            l_values: &mut self.l_values,
                            u_values: &mut self.u_values,
                            u_diag: &mut self.u_diag,
                            u_inv_diag: &mut self.u_inv_diag,
                        },
                    },
                    exec,
                    stack,
                );
            }
        }

        // Invalidate dense supernode panels when falling back to scalar parallel etree refactor.
        self.snode_plan.enabled = false;

        let ctx = LuRefactorCtx {
            n,
            col_ptrs,
            scatter_pairs: &self.tape.scatter_pairs,
            l_ptrs: &self.l_ptrs,
            l_indices: &self.l_indices,
            u_ptrs: &self.u_ptrs,
            u_indices: &self.u_indices,
            etree_plan,
            mat_values,
            piv_tol,
            refac_tol,
            min_piv,
        };

        refactor_etree_node(
            0,
            0,
            &ctx,
            RefactorSlices {
                l_values: &mut self.l_values,
                u_values: &mut self.u_values,
                u_diag: &mut self.u_diag,
                u_inv_diag: &mut self.u_inv_diag,
            },
            exec,
            stack,
        )
    }
}
