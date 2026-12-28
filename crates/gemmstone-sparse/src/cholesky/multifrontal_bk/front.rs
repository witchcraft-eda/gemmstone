//! Frontal matrix assembly, blocked Bunch-Kaufman pivoting, and parallel Schur updates.

use super::*;

/// Read-only supernode tree and input matrix context shared across elimination-tree subtrees.
#[derive(Clone, Copy)]
pub(super) struct SubtreeCtx<'a, T: KernelScalar> {
    pub(super) tree: &'a SnodeTree,
    pub(super) lower_a: &'a PermLowerCsc<T>,
    pub(super) orig_perm: &'a [usize],
}

/// Frontal matrix dimensions and root status passed to blocked Bunch–Kaufman factorization.
#[derive(Clone, Copy)]
pub(super) struct FrontShape {
    pub(super) m_f: usize,
    pub(super) k_fs: usize,
    pub(super) is_root: bool,
}

/// Read-only panel descriptors shared across parallel lower-triangle Schur strips.
#[derive(Clone, Copy)]
pub(super) struct SchurStripCtx<'a, T: KernelScalar> {
    pub(super) rem: usize,
    pub(super) p_w: usize,
    pub(super) l21_full: MatrixView<'a, T>,
    pub(super) w21_full: MatrixView<'a, T>,
    pub(super) strip_opts: GemmDispatchOptions,
}

/// Read-only source `L` buffers and elimination-order inverse map for parallel column sorting.
#[derive(Clone, Copy)]
pub(super) struct RemapSource<'a, T: KernelScalar> {
    pub(super) l_col_ptrs: &'a [usize],
    pub(super) src_rows: &'a [usize],
    pub(super) src_vals: &'a [T],
    pub(super) inv_order: &'a [usize],
}

/// Recursively factor a slice of sibling supernodes (or roots), splitting work-balanced halves
/// across `Executor::join` while preserving deterministic left-to-right merge order.
pub(super) fn factor_children_slice<T: KernelScalar>(
    kids: &[usize],
    ctx: SubtreeCtx<'_, T>,
    exec: Executor<'_>,
    depth: usize,
    scratch: &mut FrontScratch<T>,
    out_fac: &mut SubtreeFactor<T>,
) -> Result<Vec<Option<ChildContribution<T>>>, SolveError> {
    if kids.is_empty() {
        return Ok(Vec::new());
    }

    if kids.len() == 1 {
        let cc = factor_snode_subtree(kids[0], ctx, exec, depth, scratch, out_fac)?;
        return Ok(vec![cc]);
    }

    let tree = ctx.tree;

    if exec.lanes() > 1 && depth < MAX_PAR_DEPTH {
        let total_work: usize = kids
            .iter()
            .fold(0usize, |acc, &c| acc.saturating_add(tree.subtree_work[c]));

        if total_work >= 2 * MIN_PAR_SUBTREE_WORK {
            let mut running = 0usize;
            let mut best_mid = 0usize;
            let mut best_imbalance = usize::MAX;

            for (i, &c) in kids.iter().enumerate().take(kids.len() - 1) {
                running = running.saturating_add(tree.subtree_work[c]);
                let right = total_work.saturating_sub(running);

                if running >= MIN_PAR_SUBTREE_WORK && right >= MIN_PAR_SUBTREE_WORK {
                    let imb = running.abs_diff(right);
                    if imb < best_imbalance {
                        best_imbalance = imb;
                        best_mid = i + 1;
                    }
                }
            }

            if best_mid > 0 {
                let (left_kids, right_kids) = kids.split_at(best_mid);
                let mut right_fac = SubtreeFactor::new();
                let mut right_scratch = FrontScratch::new();

                let (res_l, res_r) = exec.join(
                    MemStack::new(&mut []),
                    |el, _| factor_children_slice(left_kids, ctx, el, depth + 1, scratch, out_fac),
                    |er, _| {
                        factor_children_slice(
                            right_kids,
                            ctx,
                            er,
                            depth + 1,
                            &mut right_scratch,
                            &mut right_fac,
                        )
                    },
                );

                let mut contribs_l = res_l?;
                let contribs_r = res_r?;
                out_fac.append(right_fac);
                contribs_l.extend(contribs_r);

                return Ok(contribs_l);
            }
        }
    }

    let mut contribs = Vec::with_capacity(kids.len());
    for &c in kids {
        let cc = factor_snode_subtree(c, ctx, exec, depth, scratch, out_fac)?;
        contribs.push(cc);
    }

    Ok(contribs)
}

/// Bottom-up multifrontal factorization of the subtree rooted at supernode `s`.
pub(super) fn factor_snode_subtree<T: KernelScalar>(
    s: usize,
    ctx: SubtreeCtx<'_, T>,
    exec: Executor<'_>,
    depth: usize,
    scratch: &mut FrontScratch<T>,
    out_fac: &mut SubtreeFactor<T>,
) -> Result<Option<ChildContribution<T>>, SolveError> {
    exec.check_cancelled()?;

    let SubtreeCtx {
        tree,
        lower_a,
        orig_perm,
    } = ctx;

    let kids = &tree.children[tree.child_ptrs[s]..tree.child_ptrs[s + 1]];
    let child_contribs = factor_children_slice(kids, ctx, exec, depth, scratch, out_fac)?;

    let col_start = tree.col_ptrs[s];
    let col_end = tree.col_ptrs[s + 1];
    let w_orig = col_end - col_start;
    let ext_rows = &tree.ext_rows[tree.ext_ptrs[s]..tree.ext_ptrs[s + 1]];
    let k_ext = ext_rows.len();
    let is_root = tree.parent[s] == NONE;

    // 1. Assemble frontal index list: `fully_summed = [child delayed] ++ [col_start..col_end)`,
    //    followed by strictly ascending `ext_rows`.
    let total_delayed: usize = child_contribs
        .iter()
        .flatten()
        .map(|cc| cc.delayed_cols.len())
        .sum();
    let k_fs = total_delayed + w_orig;
    let m_f = k_fs + k_ext;

    scratch.front_rows.clear();
    scratch.front_rows.reserve(m_f);

    for cc in child_contribs.iter().flatten() {
        scratch.front_rows.extend_from_slice(&cc.delayed_cols);
    }
    scratch.front_rows.extend(col_start..col_end);
    scratch.front_rows.extend_from_slice(ext_rows);

    let front_len = m_f * m_f;
    if scratch.front.len() < front_len {
        scratch.front.resize(front_len, T::ZERO);
    }

    // Zero only the lower triangle of `front` (upper triangle is never read).
    for j in 0..m_f {
        scratch.front[j * m_f + j..(j + 1) * m_f].fill(T::ZERO);
    }

    // 2. Scatter original lower-triangle entries of `P A Pᵀ` owned by `col_start..col_end`.
    for local_c in 0..w_orig {
        let global_c = col_start + local_c;
        let fc = total_delayed + local_c;
        let col_dst = &mut scratch.front[fc * m_f..(fc + 1) * m_f];

        let mut ext_pos = 0usize;
        for pos in lower_a.col_ptrs[global_c]..lower_a.col_ptrs[global_c + 1] {
            let r = lower_a.row_indices[pos];
            let v = lower_a.values[pos];

            if r < col_end {
                let fr = total_delayed + (r - col_start);
                col_dst[fr] += v;
            } else {
                while ext_rows[ext_pos] < r {
                    ext_pos += 1;
                }
                debug_assert_eq!(ext_rows[ext_pos], r);
                col_dst[k_fs + ext_pos] += v;
                ext_pos += 1;
            }
        }
    }

    // 3. Extend-add every child's contribution block into the lower triangle of `front`,
    //    dropping each child immediately to minimize peak memory footprint.
    let mut delayed_offset = 0usize;
    for cc in child_contribs.into_iter().flatten() {
        let d_c = cc.delayed_cols.len();
        let u_c = cc.contrib_rows.len();
        let m_c = d_c + u_c;

        scratch.map_buf.clear();
        scratch.map_buf.reserve(m_c);

        for i in 0..d_c {
            scratch.map_buf.push(delayed_offset + i);
        }
        delayed_offset += d_c;

        // `cc.contrib_rows` is strictly sorted ascending and guaranteed to be a subset of
        // `[col_start..col_end) ++ ext_rows`.
        let mut ext_pos = 0usize;
        for &r in &cc.contrib_rows {
            if r < col_end {
                debug_assert!(r >= col_start);
                scratch.map_buf.push(total_delayed + (r - col_start));
            } else {
                while ext_rows[ext_pos] < r {
                    ext_pos += 1;
                }
                debug_assert_eq!(ext_rows[ext_pos], r);
                scratch.map_buf.push(k_fs + ext_pos);
                ext_pos += 1;
            }
        }

        // Because `map_buf` is strictly increasing, the child's packed lower triangle maps 1-to-1
        // into `front`'s lower triangle with zero transpose/conjugate flipping.
        let map = &scratch.map_buf[..m_c];
        let c_vals = &cc.contrib_vals;
        let mut src_off = 0usize;

        for j in 0..m_c {
            let dst_j = map[j];
            let col_len = m_c - j;
            let src_col = &c_vals[src_off..src_off + col_len];
            src_off += col_len;

            let dst_col = &mut scratch.front[dst_j * m_f..(dst_j + 1) * m_f];

            dst_col[dst_j] = T::from_real(dst_col[dst_j].real() + src_col[0].real());

            for k in 1..col_len {
                dst_col[map[j + k]] += src_col[k];
            }
        }
    }

    // 4. Factor fully summed columns `0..k_fs` via blocked threshold Bunch–Kaufman + BLAS-3
    //    Schur updates (and guaranteed Rook fallback on root supernodes if any columns remain).
    let allow_intra_par = depth == 0 && exec.lanes() > 1;
    let elim_count = factor_front_blocked_bk(
        FrontShape { m_f, k_fs, is_root },
        orig_perm,
        exec,
        allow_intra_par,
        scratch,
        out_fac,
    )?;

    // 5. Extract trailing contribution block `(elim_count..m_f) × (elim_count..m_f)` if this
    //    supernode has a parent and remaining uneliminated / external rows.
    if is_root {
        debug_assert_eq!(elim_count, m_f);
        return Ok(None);
    }

    let m_rem = m_f - elim_count;
    if m_rem == 0 {
        return Ok(None);
    }

    let delayed_cols = scratch.front_rows[elim_count..k_fs].to_vec();
    let contrib_rows = scratch.front_rows[k_fs..m_f].to_vec();
    let packed_len = m_rem * (m_rem + 1) / 2;
    let mut contrib_vals = Vec::with_capacity(packed_len);

    for j in 0..m_rem {
        let src_start = (elim_count + j) * m_f + elim_count + j;
        contrib_vals.extend_from_slice(&scratch.front[src_start..src_start + (m_rem - j)]);
    }

    Ok(Some(ChildContribution {
        delayed_cols,
        contrib_rows,
        contrib_vals,
    }))
}

/// Symmetrically swap indices `p < q` (`p_start <= j <= p < q < m_f`) across:
/// - `front_rows`,
/// - already-eliminated columns `p_start..j` of `front` and `0..(j - p_start)` of `w_panel`,
/// - the lower-triangular Hermitian active block `front[j..m_f, j..m_f]`.
#[inline]
pub(super) fn swap_active_front<T: KernelScalar>(
    p: usize,
    q: usize,
    p_start: usize,
    j: usize,
    m_f: usize,
    scratch: &mut FrontScratch<T>,
) {
    debug_assert!(p_start <= j && j <= p && p < q && q < m_f);

    let front = &mut scratch.front[..];
    let w_panel = &mut scratch.w_panel[..];
    let front_rows = &mut scratch.front_rows[..];

    front_rows.swap(p, q);

    // Permute rows `p` and `q` in all columns before `p` (both completed panel columns `p_start..j`
    // and uneliminated active columns `j..p`).
    for c in p_start..p {
        front.swap(c * m_f + p, c * m_f + q);
    }

    let p_w = j - p_start;
    for pc in 0..p_w {
        w_panel.swap(pc * m_f + p, pc * m_f + q);
    }

    // Diagonal swap.
    front.swap(p * m_f + p, q * m_f + q);

    // Off-diagonal `(q, p)` becomes `conj(old (q, p))`.
    if !T::IS_REAL {
        front[p * m_f + q] = front[p * m_f + q].conj();
    }

    // Indices strictly between `p` and `q`: `(k, p) <-> conj(q, k)`.
    if T::IS_REAL {
        for k in (p + 1)..q {
            front.swap(p * m_f + k, k * m_f + q);
        }
    } else {
        for k in (p + 1)..q {
            let a_kp = front[p * m_f + k];
            let a_qk = front[k * m_f + q];
            front[p * m_f + k] = a_qk.conj();
            front[k * m_f + q] = a_kp.conj();
        }
    }

    // Rows strictly below `q`: swap contiguous tails `(q+1..m_f)` between columns `p` and `q`.
    if q + 1 < m_f {
        let (left, right) = front.split_at_mut(q * m_f);
        let col_p = &mut left[p * m_f + q + 1..(p + 1) * m_f];
        let col_q = &mut right[q + 1..m_f];
        col_p.swap_with_slice(col_q);
    }
}

/// Compute up-to-date column `col` (`j <= col < m_f`) across active rows `j..m_f` by gathering
/// from lower-triangular Hermitian `front` and subtracting the current panel's left-looking
/// updates `L[j..m_f, p_start..j] * W[col, p_start..j]^H`.
pub(super) fn compute_updated_col<T: KernelScalar>(
    col: usize,
    j: usize,
    p_start: usize,
    m_f: usize,
    front: &[T],
    w_panel: &[T],
    out: &mut [T],
) -> Result<(), SolveError> {
    // 1. Gather Hermitian column `col` for rows `j..m_f` from lower-triangular `front`.
    if T::IS_REAL {
        for i in j..col {
            out[i] = front[i * m_f + col];
        }
    } else {
        for i in j..col {
            out[i] = front[i * m_f + col].conj();
        }
    }

    out[col] = T::from_real(front[col * m_f + col].real());

    if col + 1 < m_f {
        out[col + 1..m_f].copy_from_slice(&front[col * m_f + col + 1..(col + 1) * m_f]);
    }

    // 2. Subtract left-looking panel updates `L[j..m_f, p_start..j] * W[col, 0..p_w]^H`.
    let p_w = j - p_start;
    let len = m_f - j;

    if p_w > 0 && len > 0 {
        if p_w >= 4 && len >= 16 {
            let mut w_conj = [T::ZERO; PANEL_NB];
            for (pc, slot) in w_conj[..p_w].iter_mut().enumerate() {
                *slot = w_panel[pc * m_f + col].conj();
            }

            let l_panel = MatrixView::from_col_major(&front[p_start * m_f..j * m_f], m_f, p_w)?
                .slice(j..m_f, 0..p_w)?;

            gemv(
                l_panel,
                ConjTrans::NoTrans,
                VectorView::from_slice(&w_conj[..p_w]),
                VectorViewMut::from_slice(&mut out[j..m_f]),
                Accum::Add,
                -T::ONE,
            )?;
        } else {
            for pc in 0..p_w {
                let neg_w_conj = -w_panel[pc * m_f + col].conj();
                if neg_w_conj != T::ZERO {
                    let c = p_start + pc;
                    let l_col = &front[c * m_f + j..(c + 1) * m_f];
                    axpy_contiguous(neg_w_conj, l_col, &mut out[j..m_f])?;
                }
            }
        }
    }

    // Project diagonal to exact real and check finiteness.
    out[col] = T::from_real(out[col].real());

    for &v in &out[j..m_f] {
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    Ok(())
}

/// Emit finalized `L` columns and pivot metadata for the completed panel `[p_start..p_end)`
/// into `out_fac` and apply the blocked BLAS-3 Schur complement update
/// `F_22 -= L_21 * W_21^H` to the lower triangle of `front[p_end..m_f, p_end..m_f]`.
pub(super) fn flush_panel_and_update_schur<T: KernelScalar>(
    p_start: usize,
    p_end: usize,
    m_f: usize,
    exec: Executor<'_>,
    allow_intra_par: bool,
    scratch: &mut FrontScratch<T>,
    out_fac: &mut SubtreeFactor<T>,
) -> Result<(), SolveError> {
    let p_w = p_end - p_start;
    if p_w == 0 {
        return Ok(());
    }

    // 1. Emit completed `L` columns for every pivot accepted in `[p_start..p_end)`.
    for &piv in &scratch.panel_pivs {
        match piv {
            PanelPivot::One { local_col, d0 } => {
                out_fac.piv_cols.push(scratch.front_rows[local_col]);
                out_fac.d.push(d0);
                out_fac.d_off.push(T::ZERO);
                out_fac.pivot_size.push(1);

                let start_row = local_col + 1;
                let tail_len = m_f - start_row;
                out_fac.col_lens.push(tail_len);

                if tail_len > 0 {
                    out_fac
                        .l_rows
                        .extend_from_slice(&scratch.front_rows[start_row..m_f]);
                    out_fac.l_vals.extend_from_slice(
                        &scratch.front[local_col * m_f + start_row..(local_col + 1) * m_f],
                    );
                }
            }
            PanelPivot::Two {
                local_col,
                d0,
                d1,
                e,
            } => {
                out_fac.piv_cols.push(scratch.front_rows[local_col]);
                out_fac.piv_cols.push(scratch.front_rows[local_col + 1]);
                out_fac.d.push(d0);
                out_fac.d.push(d1);
                out_fac.d_off.push(e);
                out_fac.d_off.push(T::ZERO);
                out_fac.pivot_size.push(2);
                out_fac.pivot_size.push(0);
                out_fac.num_2x2 += 1;

                let start_row = local_col + 2;
                let tail_len = m_f - start_row;
                out_fac.col_lens.push(tail_len);
                out_fac.col_lens.push(tail_len);

                if tail_len > 0 {
                    out_fac
                        .l_rows
                        .extend_from_slice(&scratch.front_rows[start_row..m_f]);
                    out_fac.l_vals.extend_from_slice(
                        &scratch.front[local_col * m_f + start_row..(local_col + 1) * m_f],
                    );

                    out_fac
                        .l_rows
                        .extend_from_slice(&scratch.front_rows[start_row..m_f]);
                    out_fac.l_vals.extend_from_slice(
                        &scratch.front[(local_col + 1) * m_f + start_row..(local_col + 2) * m_f],
                    );
                }
            }
        }
    }
    scratch.panel_pivs.clear();

    // 2. Apply BLAS-3 trailing Schur complement update `F_22 -= L_21 * W_21^H`.
    let rem = m_f - p_end;
    if rem == 0 {
        return Ok(());
    }

    // Inline lower-triangle rank-k update for tiny fronts where GEMM dispatch overhead dominates.
    if rem <= 12 || (p_w == 1 && rem <= 24) {
        let (left_front, right_front) = scratch.front.split_at_mut(p_end * m_f);

        for c_rel in 0..rem {
            let r_global = p_end + c_rel;
            let dst_col = &mut right_front[c_rel * m_f..(c_rel + 1) * m_f];

            for pc in 0..p_w {
                let neg_w_conj = -scratch.w_panel[pc * m_f + r_global].conj();
                if neg_w_conj == T::ZERO {
                    continue;
                }

                let l_col = &left_front[(p_start + pc) * m_f..(p_start + pc + 1) * m_f];
                dst_col[r_global] = T::from_real(
                    dst_col[r_global].real()
                        + KernelScalar::mul_fast(l_col[r_global], neg_w_conj).real(),
                );

                if r_global + 1 < m_f {
                    axpy_contiguous(
                        neg_w_conj,
                        &l_col[r_global + 1..m_f],
                        &mut dst_col[r_global + 1..m_f],
                    )?;
                }
            }

            if !dst_col[r_global].real().is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        return Ok(());
    }

    let gemm_exec = if allow_intra_par { exec } else { Executor::Seq };
    let backend = match gemm_exec.kernel_preference() {
        KernelPreference::Scalar => GemmBackendPolicy::ForceScalar,
        KernelPreference::Vector => GemmBackendPolicy::ForceVector,
        KernelPreference::MatrixUnit => GemmBackendPolicy::ForceSme2,
        KernelPreference::Auto => GemmBackendPolicy::Auto,
    };
    let gemm_opts = GemmDispatchOptions {
        backend,
        min_parallel_flops: None,
        max_parallel_lanes: if allow_intra_par { None } else { Some(1) },
    };

    let (left_front, right_front) = scratch.front.split_at_mut(p_end * m_f);
    let l21_full = MatrixView::from_col_major(&left_front[p_start * m_f..p_end * m_f], m_f, p_w)?
        .slice(p_end..m_f, 0..p_w)?;
    let w21_full = MatrixView::from_col_major(&scratch.w_panel[..p_w * m_f], m_f, p_w)?
        .slice(p_end..m_f, 0..p_w)?;
    let mut f22_full = MatrixViewMut::from_col_major(&mut right_front[..rem * m_f], m_f, rem)?
        .into_slice(p_end..m_f, 0..rem)?;

    if rem <= SCHUR_STRIP_THRESHOLD {
        let req = gemm_scratch_req::<T>(rem, p_w, rem, gemm_exec);
        if !MemStack::new(&mut scratch.gemm_buf).can_hold(req) {
            scratch.gemm_buf = MemBuffer::new(req);
        }

        gemm_conj_with_options(
            l21_full,
            Conj::No,
            w21_full.transpose(),
            Conj::Yes,
            f22_full,
            Accum::Add,
            -T::ONE,
            gemm_exec,
            gemm_opts,
            MemStack::new(&mut scratch.gemm_buf),
        )?;
    } else if allow_intra_par && rem >= 2 * SCHUR_STRIP_WIDTH {
        // Partition disjoint vertical lower-triangle strips across `exec.join` balanced by
        // strip FLOP weight so all threads update large root/separator fronts concurrently.
        let strip_opts = GemmDispatchOptions {
            backend,
            min_parallel_flops: None,
            max_parallel_lanes: Some(1),
        };

        schur_update_strips_par(
            0,
            rem,
            SchurStripCtx {
                rem,
                p_w,
                l21_full,
                w21_full,
                strip_opts,
            },
            f22_full,
            exec,
            &mut scratch.gemm_buf,
        )?;
    } else {
        // Blocked lower-triangle strips of width `SCHUR_STRIP_WIDTH` halve FLOPs while feeding
        // large contiguous panels to Apple SME2 / AVX-512 / NEON GEMM kernels.
        let req = gemm_scratch_req::<T>(rem, p_w, SCHUR_STRIP_WIDTH, gemm_exec);
        if !MemStack::new(&mut scratch.gemm_buf).can_hold(req) {
            scratch.gemm_buf = MemBuffer::new(req);
        }

        for col0 in (0..rem).step_by(SCHUR_STRIP_WIDTH) {
            let cw = SCHUR_STRIP_WIDTH.min(rem - col0);
            let l_strip = l21_full.slice(col0..rem, 0..p_w)?;
            let w_strip = w21_full.slice(col0..col0 + cw, 0..p_w)?;
            let f_strip = f22_full.reborrow().into_slice(col0..rem, col0..col0 + cw)?;

            gemm_conj_with_options(
                l_strip,
                Conj::No,
                w_strip.transpose(),
                Conj::Yes,
                f_strip,
                Accum::Add,
                -T::ONE,
                gemm_exec,
                gemm_opts,
                MemStack::new(&mut scratch.gemm_buf),
            )?;
        }
    }

    // Symmetrize diagonal entries of `F_22` to pure real and check finiteness.
    for r in p_end..m_f {
        let d_re = scratch.front[r * m_f + r].real();
        if !d_re.is_finite() {
            return Err(SolveError::NonFinite);
        }
        scratch.front[r * m_f + r] = T::from_real(d_re);
    }

    Ok(())
}

/// Apply an accepted `1 × 1` pivot at local column `j` inside panel starting at `p_start`.
#[inline]
pub(super) fn accept_panel_1x1<T: KernelScalar>(
    j: usize,
    p_start: usize,
    m_f: usize,
    orig_perm: &[usize],
    scratch: &mut FrontScratch<T>,
) -> Result<(), SolveError> {
    let FrontScratch {
        front,
        w_panel,
        col_j,
        front_rows,
        panel_pivs,
        ..
    } = scratch;

    let d0 = col_j[j].real();
    if d0 == T::Real::ZERO || !d0.is_finite() {
        return Err(SolveError::singular(orig_perm[front_rows[j]]));
    }

    let pc = j - p_start;
    let d0_t = T::from_real(d0);

    front[j * m_f + j] = T::ONE;
    w_panel[pc * m_f + j] = d0_t;

    for i in (j + 1)..m_f {
        let a_ij = col_j[i];
        let l_ij = KernelScalar::div_fast(a_ij, d0_t);
        if !l_ij.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        w_panel[pc * m_f + i] = a_ij;
        front[j * m_f + i] = l_ij;
    }

    panel_pivs.push(PanelPivot::One { local_col: j, d0 });

    Ok(())
}

/// Apply an accepted `2 × 2` Hermitian pivot at `(j, j + 1)` inside panel starting at `p_start`,
/// where `scratch.col_j` holds updated column `j` and `scratch.col_r` holds updated column `j + 1`.
#[inline]
pub(super) fn accept_panel_2x2<T: KernelScalar>(
    j: usize,
    p_start: usize,
    m_f: usize,
    orig_perm: &[usize],
    scratch: &mut FrontScratch<T>,
) -> Result<(), SolveError> {
    let FrontScratch {
        front,
        w_panel,
        col_j,
        col_r: col_j1,
        front_rows,
        panel_pivs,
        ..
    } = scratch;

    let d0 = col_j[j].real();
    let d1 = col_j1[j + 1].real();
    let e = col_j[j + 1];

    let scale = d0.abs().max(d1.abs()).max(e.abs());
    if scale == T::Real::ZERO || !scale.is_finite() {
        return Err(SolveError::singular(orig_perm[front_rows[j]]));
    }

    let inv_s = KernelScalar::div_fast(T::Real::ONE, scale);
    let a_s = d0 * inv_s;
    let b_s = d1 * inv_s;
    let e_s = e.scale(inv_s);
    let det_s = a_s * b_s - e_s.abs_sq();
    if det_s == T::Real::ZERO || !det_s.is_finite() {
        return Err(SolveError::singular(orig_perm[front_rows[j]]));
    }

    let pc = j - p_start;
    let det_t = T::from_real(det_s);
    let scale_t = T::from_real(scale);

    front[j * m_f + j] = T::ONE;
    front[j * m_f + j + 1] = T::ZERO;
    front[(j + 1) * m_f + j + 1] = T::ONE;

    w_panel[pc * m_f + j] = T::from_real(d0);
    w_panel[pc * m_f + j + 1] = e;
    w_panel[(pc + 1) * m_f + j] = e.conj();
    w_panel[(pc + 1) * m_f + j + 1] = T::from_real(d1);

    for i in (j + 2)..m_f {
        let a0 = col_j[i];
        let a1 = col_j1[i];

        let num0 = Arithmetic::mul_add(-e_s, a1, a0.scale(b_s));
        let num1 = Arithmetic::mul_add(-e_s.conj(), a0, a1.scale(a_s));
        let l0 = KernelScalar::div_fast(KernelScalar::div_fast(num0, det_t), scale_t);
        let l1 = KernelScalar::div_fast(KernelScalar::div_fast(num1, det_t), scale_t);

        if !l0.is_finite() || !l1.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        w_panel[pc * m_f + i] = a0;
        w_panel[(pc + 1) * m_f + i] = a1;
        front[j * m_f + i] = l0;
        front[(j + 1) * m_f + i] = l1;
    }

    panel_pivs.push(PanelPivot::Two {
        local_col: j,
        d0,
        d1,
        e,
    });

    Ok(())
}

/// Blocked dense threshold Bunch–Kaufman factorization of the fully summed block `0..k_fs`
/// inside an `m_f × m_f` frontal matrix, returning the number of eliminated columns `elim_count`.
pub(super) fn factor_front_blocked_bk<T: KernelScalar>(
    shape: FrontShape,
    orig_perm: &[usize],
    exec: Executor<'_>,
    allow_intra_par: bool,
    scratch: &mut FrontScratch<T>,
    out_fac: &mut SubtreeFactor<T>,
) -> Result<usize, SolveError> {
    let FrontShape { m_f, k_fs, is_root } = shape;

    if k_fs == 0 {
        return Ok(0);
    }

    let w_len = m_f * PANEL_NB;
    if scratch.w_panel.len() < w_len {
        scratch.w_panel.resize(w_len, T::ZERO);
    }
    if scratch.col_j.len() < m_f {
        scratch.col_j.resize(m_f, T::ZERO);
    }
    if scratch.col_r.len() < m_f {
        scratch.col_r.resize(m_f, T::ZERO);
    }

    let u_thresh = T::Real::from_f64(0.1);
    let det_cancel_guard = T::Real::from_f64(0.1);
    let partner_rel_min = T::Real::from_f64(0.25);

    let mut elim_count = 0usize;

    // Multi-pass threshold elimination: deferred columns remain in `[k_active..k_fs)`, receive
    // fresh BLAS-3 Schur updates from all eliminated columns in the pass, and are re-tested once
    // more whenever the pass made progress (eliminating newly filled-in KKT dual diagonals inside
    // the same front instead of delaying them upward).
    loop {
        let before = elim_count;
        let mut k_active = k_fs;

        while elim_count < k_active {
            let p_start = elim_count;
            let mut j = p_start;
            scratch.panel_pivs.clear();

            while j < k_active && (j - p_start) < PANEL_NB {
                compute_updated_col(
                    j,
                    j,
                    p_start,
                    m_f,
                    &scratch.front,
                    &scratch.w_panel,
                    &mut scratch.col_j,
                )?;

                let d_j = scratch.col_j[j].real();
                let mut col_max_all = T::Real::ZERO;
                let mut omega_fs_max = T::Real::ZERO;
                let mut r_fs_max = NONE;

                for (i, &val) in scratch.col_j[..m_f].iter().enumerate().skip(j + 1) {
                    let a = val.abs();
                    if a > col_max_all {
                        col_max_all = a;
                    }
                    if i < k_active && a > omega_fs_max {
                        omega_fs_max = a;
                        r_fs_max = i;
                    }
                }

                // Fully summed column identically zero across all active rows => exact singularity.
                if d_j == T::Real::ZERO && col_max_all == T::Real::ZERO {
                    return Err(SolveError::singular(orig_perm[scratch.front_rows[j]]));
                }

                // 1. Accept `1 × 1` threshold pivot at `j`.
                if col_max_all == T::Real::ZERO || d_j.abs() >= u_thresh * col_max_all {
                    accept_panel_1x1(j, p_start, m_f, orig_perm, scratch)?;
                    j += 1;
                    continue;
                }

                // 2. Search strong candidate partner `r ∈ (j+1)..k_active` for a Duff–Reid `2 × 2`
                //    Hermitian pivot `(j, r)`. Never split a `2 × 2` pivot across panel boundaries.
                if r_fs_max != NONE && omega_fs_max > T::Real::ZERO {
                    if (j - p_start) + 2 > PANEL_NB {
                        break;
                    }

                    // Fast path: test `r_fs_max` directly first (succeeds immediately on >95% of
                    // KKT saddle pivots without allocating or sorting any candidate list).
                    let mut chosen_r = NONE;
                    let check_2x2 = |r: usize,
                                     col_j: &[T],
                                     col_r: &mut [T],
                                     front: &[T],
                                     w_panel: &[T]|
                     -> Result<bool, SolveError> {
                        compute_updated_col(r, j, p_start, m_f, front, w_panel, col_r)?;

                        let d_r = col_r[r].real();
                        let e_abs = col_j[r].abs();

                        let mut omega_j_ext = T::Real::ZERO;
                        let mut omega_r_ext = T::Real::ZERO;
                        for i in (j + 1)..m_f {
                            if i == r {
                                continue;
                            }
                            let aj = col_j[i].abs();
                            if aj > omega_j_ext {
                                omega_j_ext = aj;
                            }
                            let ar = col_r[i].abs();
                            if ar > omega_r_ext {
                                omega_r_ext = ar;
                            }
                        }

                        Ok(is_stable_2x2_duff_reid(
                            d_j,
                            d_r,
                            e_abs,
                            omega_j_ext,
                            omega_r_ext,
                            u_thresh,
                            det_cancel_guard,
                        ))
                    };

                    if check_2x2(
                        r_fs_max,
                        &scratch.col_j,
                        &mut scratch.col_r,
                        &scratch.front,
                        &scratch.w_panel,
                    )? {
                        chosen_r = r_fs_max;
                    } else {
                        // Scan up to 3 additional strong candidates in descending coupling order.
                        scratch.cand_buf.clear();
                        let min_cand = omega_fs_max * partner_rel_min;

                        for r in (j + 1)..k_active {
                            if r == r_fs_max {
                                continue;
                            }
                            let mag = scratch.col_j[r].abs();
                            if mag >= min_cand {
                                scratch.cand_buf.push((mag, r));
                            }
                        }

                        if scratch.cand_buf.len() > 1 {
                            scratch.cand_buf.sort_unstable_by(|a, b| {
                                b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                            });
                        }

                        let max_extra = scratch.cand_buf.len().min(3);
                        for cand_idx in 0..max_extra {
                            let (_, r) = scratch.cand_buf[cand_idx];
                            if check_2x2(
                                r,
                                &scratch.col_j,
                                &mut scratch.col_r,
                                &scratch.front,
                                &scratch.w_panel,
                            )? {
                                chosen_r = r;
                                break;
                            }
                        }
                    }

                    if chosen_r != NONE {
                        if chosen_r != j + 1 {
                            swap_active_front(j + 1, chosen_r, p_start, j, m_f, scratch);
                            scratch.col_j.swap(j + 1, chosen_r);
                            scratch.col_r.swap(j + 1, chosen_r);
                        }

                        accept_panel_2x2(j, p_start, m_f, orig_perm, scratch)?;
                        j += 2;
                        continue;
                    }
                }

                // 3. Column `j` cannot be eliminated right now: defer it to `k_active - 1` so
                //    remaining columns in this front can still eliminate in BLAS-3 panels.
                k_active -= 1;
                if j < k_active {
                    swap_active_front(j, k_active, p_start, j, m_f, scratch);
                }
            }

            if j > p_start {
                flush_panel_and_update_schur(
                    p_start,
                    j,
                    m_f,
                    exec,
                    allow_intra_par,
                    scratch,
                    out_fac,
                )?;
                elim_count = j;
            }
        }

        if elim_count == k_fs || elim_count == before {
            break;
        }
    }

    // 4. Root supernode fallback: if any columns remain at a root (`k_ext == 0`), finish them
    //    with guaranteed dense Hermitian Rook Bunch–Kaufman (`alpha = (1 + sqrt(17)) / 8`)
    //    inside the same blocked BLAS-3 panel framework.
    if is_root && elim_count < k_fs {
        debug_assert_eq!(m_f, k_fs);
        elim_count = factor_root_rook_bk(
            elim_count,
            m_f,
            orig_perm,
            exec,
            allow_intra_par,
            scratch,
            out_fac,
        )?;
    }

    Ok(elim_count)
}

/// Guaranteed dense Hermitian Rook Bunch–Kaufman (`alpha = (1 + sqrt(17)) / 8`) on the trailing
/// submatrix `[elim_start..m_f, elim_start..m_f]` of a root supernode, batched in BLAS-3 panels.
pub(super) fn factor_root_rook_bk<T: KernelScalar>(
    mut elim_count: usize,
    m_f: usize,
    orig_perm: &[usize],
    exec: Executor<'_>,
    allow_intra_par: bool,
    scratch: &mut FrontScratch<T>,
    out_fac: &mut SubtreeFactor<T>,
) -> Result<usize, SolveError> {
    let alpha_rook = T::Real::from_f64(0.640_388_203_202_207_6);
    let tie_tol = T::Real::ONE - T::Real::from_f64(1e-6);

    while elim_count < m_f {
        let p_start = elim_count;
        let mut j = p_start;
        scratch.panel_pivs.clear();

        while j < m_f && (j - p_start) < PANEL_NB {
            compute_updated_col(
                j,
                j,
                p_start,
                m_f,
                &scratch.front,
                &scratch.w_panel,
                &mut scratch.col_j,
            )?;

            let d_j = scratch.col_j[j].real();
            let mut omega_cur = T::Real::ZERO;
            let mut r_best = NONE;

            for (i, &val) in scratch.col_j[..m_f].iter().enumerate().skip(j + 1) {
                let a = val.abs();
                if a > omega_cur {
                    omega_cur = a;
                    r_best = i;
                }
            }

            if d_j == T::Real::ZERO && omega_cur == T::Real::ZERO {
                return Err(SolveError::singular(orig_perm[scratch.front_rows[j]]));
            }

            if omega_cur == T::Real::ZERO || d_j.abs() >= alpha_rook * omega_cur {
                accept_panel_1x1(j, p_start, m_f, orig_perm, scratch)?;
                j += 1;
                continue;
            }

            // Never split a potential `2 × 2` Rook pivot across panel boundaries.
            if (j - p_start) + 2 > PANEL_NB {
                break;
            }

            // Bounded Ashcraft–Grimes–Lewis Rook search starting from `cur = j`.
            let mut cur = j;
            let mut piv_1x1 = NONE;
            let mut piv_2x2 = (NONE, NONE);
            let max_steps = (m_f - j).saturating_add(1);

            for _ in 0..max_steps {
                compute_updated_col(
                    r_best,
                    j,
                    p_start,
                    m_f,
                    &scratch.front,
                    &scratch.w_panel,
                    &mut scratch.col_r,
                )?;

                let d_r = scratch.col_r[r_best].real();
                let mut omega_r = T::Real::ZERO;
                let mut s_best = NONE;

                for (i, &val) in scratch.col_r[..m_f].iter().enumerate().skip(j) {
                    if i == r_best {
                        continue;
                    }
                    let a = val.abs();
                    if a > omega_r {
                        omega_r = a;
                        s_best = i;
                    }
                }

                if d_r.abs() >= alpha_rook * omega_r {
                    piv_1x1 = r_best;
                    break;
                }

                if omega_cur >= tie_tol * omega_r || s_best == NONE {
                    piv_2x2 = (cur, r_best);
                    break;
                }

                cur = r_best;
                omega_cur = omega_r;
                r_best = s_best;
                std::mem::swap(&mut scratch.col_j, &mut scratch.col_r);
            }

            if piv_1x1 != NONE {
                if piv_1x1 != j {
                    swap_active_front(j, piv_1x1, p_start, j, m_f, scratch);
                    scratch.col_r.swap(j, piv_1x1);
                }

                std::mem::swap(&mut scratch.col_j, &mut scratch.col_r);
                accept_panel_1x1(j, p_start, m_f, orig_perm, scratch)?;
                j += 1;
            } else {
                let (p0, mut p1) = piv_2x2;
                debug_assert!(p0 != NONE && p1 != NONE && p0 != p1);

                if p0 != j {
                    swap_active_front(j, p0, p_start, j, m_f, scratch);
                    if p1 == j {
                        p1 = p0;
                    }
                }

                if p1 != j + 1 {
                    swap_active_front(j + 1, p1, p_start, j, m_f, scratch);
                }

                // Recompute the two swapped columns cleanly so conjugation is exact after any
                // double-swap sequence.
                compute_updated_col(
                    j,
                    j,
                    p_start,
                    m_f,
                    &scratch.front,
                    &scratch.w_panel,
                    &mut scratch.col_j,
                )?;
                compute_updated_col(
                    j + 1,
                    j,
                    p_start,
                    m_f,
                    &scratch.front,
                    &scratch.w_panel,
                    &mut scratch.col_r,
                )?;

                accept_panel_2x2(j, p_start, m_f, orig_perm, scratch)?;
                j += 2;
            }
        }

        flush_panel_and_update_schur(p_start, j, m_f, exec, allow_intra_par, scratch, out_fac)?;
        elim_count = j;
    }

    Ok(elim_count)
}

/// Parallel divide-and-conquer execution of lower-triangle vertical Schur strips `[c_start..c_end)`
/// across disjoint column slices of `f22_slice` (`rem × (c_end - c_start)`).
pub(super) fn schur_update_strips_par<T: KernelScalar>(
    c_start: usize,
    c_end: usize,
    ctx: SchurStripCtx<'_, T>,
    mut f22_slice: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    gemm_buf: &mut MemBuffer,
) -> Result<(), SolveError> {
    let SchurStripCtx {
        rem,
        p_w,
        l21_full,
        w21_full,
        strip_opts,
    } = ctx;

    let width = c_end - c_start;

    if exec.lanes() > 1 && width > SCHUR_STRIP_WIDTH {
        // Choose a strip boundary `c_mid` splitting trapezoidal strip FLOP area roughly in half.
        let n_strips = width.div_ceil(SCHUR_STRIP_WIDTH);
        let mut total_area = 0usize;
        for s in 0..n_strips {
            let col0 = c_start + s * SCHUR_STRIP_WIDTH;
            let cw = SCHUR_STRIP_WIDTH.min(c_end - col0);
            total_area += (rem - col0) * cw;
        }

        let mut acc = 0usize;
        let mut best_rel = SCHUR_STRIP_WIDTH;
        let mut best_diff = usize::MAX;

        for s in 0..(n_strips - 1) {
            let col0 = c_start + s * SCHUR_STRIP_WIDTH;
            let cw = SCHUR_STRIP_WIDTH.min(c_end - col0);
            acc += (rem - col0) * cw;
            let right = total_area.saturating_sub(acc);
            let diff = acc.abs_diff(right);
            if diff < best_diff {
                best_diff = diff;
                best_rel = (s + 1) * SCHUR_STRIP_WIDTH;
            }
        }

        let c_mid = c_start + best_rel;
        let (f_left, f_right) = f22_slice.split_at_columns(best_rel)?;
        let mut right_buf = MemBuffer::new(StackReq::EMPTY);

        let (res_l, res_r) = exec.join(
            MemStack::new(&mut []),
            |el, _| schur_update_strips_par(c_start, c_mid, ctx, f_left, el, gemm_buf),
            |er, _| schur_update_strips_par(c_mid, c_end, ctx, f_right, er, &mut right_buf),
        );
        res_l?;
        return res_r;
    }

    let max_rh = rem - c_start;
    let req = gemm_scratch_req::<T>(max_rh, p_w, SCHUR_STRIP_WIDTH.min(width), Executor::Seq);
    if !MemStack::new(gemm_buf).can_hold(req) {
        *gemm_buf = MemBuffer::new(req);
    }

    for rel0 in (0..width).step_by(SCHUR_STRIP_WIDTH) {
        let col0 = c_start + rel0;
        let cw = SCHUR_STRIP_WIDTH.min(width - rel0);
        let l_strip = l21_full.slice(col0..rem, 0..p_w)?;
        let w_strip = w21_full.slice(col0..col0 + cw, 0..p_w)?;
        let f_strip = f22_slice
            .reborrow()
            .into_slice(col0..rem, rel0..rel0 + cw)?;

        gemm_conj_with_options(
            l_strip,
            Conj::No,
            w_strip.transpose(),
            Conj::Yes,
            f_strip,
            Accum::Add,
            -T::ONE,
            exec,
            strip_opts,
            MemStack::new(gemm_buf),
        )?;
    }

    Ok(())
}

/// Remap emitted tree-coordinate `L` row indices into finalized BK elimination coordinates and
/// sort each column ascending, parallelizing across disjoint column slices when large.
pub(super) fn remap_and_sort_l_columns<T: KernelScalar>(
    col_start: usize,
    col_end: usize,
    src: RemapSource<'_, T>,
    dst_rows: &mut [usize],
    dst_vals: &mut [T],
    exec: Executor<'_>,
) {
    let RemapSource {
        l_col_ptrs,
        src_rows,
        src_vals,
        inv_order,
    } = src;

    let base_nnz = l_col_ptrs[col_start];
    let total_nnz = l_col_ptrs[col_end] - base_nnz;

    if exec.lanes() > 1 && col_end - col_start >= 64 && total_nnz >= 2 * MIN_PAR_SORT_NNZ {
        let target = base_nnz + total_nnz / 2;
        let mid = match l_col_ptrs[col_start..col_end].binary_search(&target) {
            Ok(rel) => col_start + rel,
            Err(rel) => col_start + rel,
        }
        .clamp(col_start + 1, col_end - 1);

        let split_nnz = l_col_ptrs[mid] - base_nnz;
        let (rows_l, rows_r) = dst_rows.split_at_mut(split_nnz);
        let (vals_l, vals_r) = dst_vals.split_at_mut(split_nnz);

        let _ = exec.join(
            MemStack::new(&mut []),
            |el, _| remap_and_sort_l_columns(col_start, mid, src, rows_l, vals_l, el),
            |er, _| remap_and_sort_l_columns(mid, col_end, src, rows_r, vals_r, er),
        );
        return;
    }

    let mut sort_buf: Vec<(usize, T)> = Vec::new();

    for j in col_start..col_end {
        let g_start = l_col_ptrs[j];
        let g_end = l_col_ptrs[j + 1];
        let len = g_end - g_start;

        if len == 0 {
            continue;
        }

        sort_buf.clear();
        for pos in g_start..g_end {
            let bk_r = inv_order[src_rows[pos]];
            debug_assert!(bk_r > j);
            sort_buf.push((bk_r, src_vals[pos]));
        }

        sort_buf.sort_unstable_by_key(|&(row, _)| row);

        let loc_start = g_start - base_nnz;
        for (offset, &(row, val)) in sort_buf.iter().enumerate() {
            dst_rows[loc_start + offset] = row;
            dst_vals[loc_start + offset] = val;
        }
    }
}
