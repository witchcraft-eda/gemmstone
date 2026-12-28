//! Dynamic sparse threshold Bunch–Kaufman `1 × 1` / `2 × 2` pivoting and Schur-complement
//! factorization.

use super::bk_refactor::{DynamicBkFactor, LowerBkEntry};
use super::gather_entry_value;
use crate::cholesky::multifrontal_bk::{factor_multifrontal_bk_into, should_use_multifrontal_bk};
use crate::cholesky::symbolic::{NONE, SymbolicCholesky};
use crate::index::SparseIndex;
use crate::lu::Ordering;
use crate::lu::ordering::amd_order_raw;
use gemmstone_core::{Arithmetic, Executor, Float, KernelScalar, Magnitude, One, SolveError, Zero};

/// Compact an active symmetric adjacency list in place, removing eliminated vertices while
/// preserving structural fill positions so fixed-pattern `refactor` stays structurally closed
/// even across exact numerical cancellations.
#[inline]
fn compact_adj_active<T: KernelScalar>(adj_u: &mut Vec<(usize, T)>, eliminated: &[bool]) {
    let mut write = 0usize;
    for read in 0..adj_u.len() {
        let entry = adj_u[read];
        if !eliminated[entry.0] {
            adj_u[write] = entry;
            write += 1;
        }
    }
    adj_u.truncate(write);
}

/// Exact Duff–Reid (1983) / HSL MA27 `2 × 2` Hermitian threshold stability test guaranteeing
/// `|L_{i, k}| <= 1 / u_thresh` and `|L_{i, k+1}| <= 1 / u_thresh` without determinant
/// cancellation or intermediate overflow.
#[inline]
pub(in crate::cholesky) fn is_stable_2x2_duff_reid<R: Float>(
    d_u: R,
    d_r: R,
    e_abs: R,
    omega_u_ext: R,
    omega_r_ext: R,
    u_thresh: R,
    det_cancel_guard: R,
) -> bool {
    let scale = d_u.abs().max(d_r.abs()).max(e_abs);
    if scale == R::ZERO || !scale.is_finite() {
        return false;
    }

    let inv_s = R::ONE / scale;
    if !inv_s.is_finite() {
        return false;
    }

    let a_s = d_u * inv_s;
    let b_s = d_r * inv_s;
    let e_s = e_abs * inv_s;
    let ab_mag = a_s.abs() * b_s.abs();
    let e2 = e_s * e_s;
    let det_s = (a_s * b_s - e2).abs();
    if !det_s.is_finite() || det_s <= det_cancel_guard * ab_mag.max(e2) {
        return false;
    }

    let rhs = det_s * scale;
    let row0 = b_s.abs() * omega_u_ext + e_s * omega_r_ext;
    let row1 = e_s * omega_u_ext + a_s.abs() * omega_r_ext;
    let bound = row0.max(row1);

    bound.is_finite() && u_thresh * bound <= rhs
}

#[derive(Clone, Copy)]
enum RookPivot {
    One(usize),
    Two(usize, usize),
}

/// Ashcraft–Grimes–Lewis (1998) sparse Rook pivot search fallback.
///
/// Guaranteed to terminate on any finite active graph with either a `1 × 1` pivot (`|L| <= 1.56`)
/// or a mutual-maximum `2 × 2` pivot (`|L| <= 2.78`), or report exact singularity.
fn find_rook_pivot<T: KernelScalar>(
    seed: usize,
    diag: &[T::Real],
    adj: &mut [Vec<(usize, T)>],
    eliminated: &[bool],
    alpha_rook: T::Real,
    sym_perm: &[usize],
) -> Result<RookPivot, SolveError> {
    let mut cur = seed;
    compact_adj_active(&mut adj[cur], eliminated);

    let mut omega_cur = T::Real::ZERO;
    let mut r_best = NONE;
    for &(v, val) in &adj[cur] {
        let a = val.abs();
        if a > omega_cur {
            omega_cur = a;
            r_best = v;
        }
    }

    if diag[cur] == T::Real::ZERO && omega_cur == T::Real::ZERO {
        return Err(SolveError::singular(sym_perm[cur]));
    }
    if omega_cur == T::Real::ZERO || diag[cur].abs() >= alpha_rook * omega_cur {
        return Ok(RookPivot::One(cur));
    }

    let tie_tol = T::Real::ONE - T::Real::from_f64(1e-6);
    let max_steps = diag.len().saturating_add(1);

    for _ in 0..max_steps {
        compact_adj_active(&mut adj[r_best], eliminated);
        let mut omega_r = T::Real::ZERO;
        let mut s_best = NONE;
        for &(v, val) in &adj[r_best] {
            let a = val.abs();
            if a > omega_r {
                omega_r = a;
                s_best = v;
            }
        }

        if diag[r_best].abs() >= alpha_rook * omega_r {
            return Ok(RookPivot::One(r_best));
        }

        if omega_cur >= tie_tol * omega_r || s_best == NONE {
            return Ok(RookPivot::Two(cur, r_best));
        }

        cur = r_best;
        omega_cur = omega_r;
        r_best = s_best;
    }

    Ok(RookPivot::Two(cur, r_best))
}

/// Sparse symmetric/Hermitian threshold Bunch–Kaufman factorization `P A Pᵀ = L D Lᴴ`
/// returning a fresh [`DynamicBkFactor`].
pub(super) fn factor_sparse_bunch_kaufman<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    eps_imag_scale: T::Real,
    exec: Executor<'_>,
) -> Result<DynamicBkFactor<T>, SolveError> {
    let mut bk = DynamicBkFactor::empty(symbolic.nrows());
    factor_sparse_bunch_kaufman_into(vals, symbolic, eps_imag_scale, exec, &mut bk)?;
    Ok(bk)
}

#[allow(clippy::too_many_arguments)]
fn bk_apply_1x1<T: KernelScalar>(
    piv_u: usize,
    k: usize,
    sym_perm: &[usize],
    diag: &mut [T::Real],
    adj: &mut [Vec<(usize, T)>],
    eliminated: &mut [bool],
    mark: &mut [usize],
    final_order: &mut Vec<usize>,
    inv_order: &mut [usize],
    front: &mut Vec<(usize, T, T)>,
    bk: &mut DynamicBkFactor<T>,
) -> Result<(), SolveError> {
    eliminated[piv_u] = true;
    final_order.push(piv_u);
    inv_order[piv_u] = k;

    let du = diag[piv_u];
    if du == T::Real::ZERO || !du.is_finite() {
        return Err(SolveError::singular(sym_perm[piv_u]));
    }

    bk.d[k] = du;
    bk.d_off[k] = T::ZERO;
    bk.pivot_size[k] = 1;

    let col_entries = std::mem::take(&mut adj[piv_u]);
    front.clear();
    let du_t = T::from_real(du);

    for (v, a_vu) in col_entries {
        if eliminated[v] {
            continue;
        }
        let l_vu = KernelScalar::div_fast(a_vu, du_t);
        if !l_vu.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        bk.l_row_indices.push(v);
        bk.l_values.push(l_vu);
        front.push((v, a_vu, l_vu));
    }
    bk.l_col_ptrs.push(bk.l_values.len());

    // Rank-1 Hermitian Schur update: A[vi, vj] -= l_vi * conj(a_vj).
    for &(vi, a_vi, l_vi) in front.iter() {
        diag[vi] -= KernelScalar::mul_fast(l_vi, a_vi.conj()).real();
        if !diag[vi].is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    for (j_idx, &(vj, a_vj, _)) in front.iter().enumerate() {
        let adj_vj = &mut adj[vj];
        let mut write = 0usize;
        for read in 0..adj_vj.len() {
            let entry = adj_vj[read];
            if !eliminated[entry.0] {
                adj_vj[write] = entry;
                mark[entry.0] = write;
                write += 1;
            }
        }
        adj_vj.truncate(write);

        let neg_a_vj_conj = -a_vj.conj();
        for (i_idx, &(vi, _, l_vi)) in front.iter().enumerate() {
            if i_idx == j_idx {
                continue;
            }
            let delta = KernelScalar::mul_fast(l_vi, neg_a_vj_conj);
            let slot = mark[vi];
            if slot != NONE {
                adj_vj[slot].1 += delta;
            } else {
                mark[vi] = adj_vj.len();
                adj_vj.push((vi, delta));
            }
        }

        for &(v, _) in adj_vj.iter() {
            mark[v] = NONE;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bk_apply_2x2<T: KernelScalar>(
    piv_u: usize,
    piv_w: usize,
    k: usize,
    sym_perm: &[usize],
    diag: &mut [T::Real],
    adj: &mut [Vec<(usize, T)>],
    eliminated: &mut [bool],
    mark: &mut [usize],
    final_order: &mut Vec<usize>,
    inv_order: &mut [usize],
    union_front: &mut Vec<(usize, bool, T, T, T, T)>,
    bk: &mut DynamicBkFactor<T>,
) -> Result<(), SolveError> {
    eliminated[piv_u] = true;
    eliminated[piv_w] = true;
    final_order.push(piv_u);
    final_order.push(piv_w);
    inv_order[piv_u] = k;
    inv_order[piv_w] = k + 1;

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

    bk.d[k] = d0;
    bk.d[k + 1] = d1;
    bk.d_off[k] = e_wu;
    bk.d_off[k + 1] = T::ZERO;
    bk.pivot_size[k] = 2;
    bk.pivot_size[k + 1] = 0;
    bk.num_2x2 += 1;

    // Collect union of active neighbors of `piv_u` and `piv_w` with `(in_u, a_vu, a_vw)`.
    union_front.clear();
    for (v, val) in col_u {
        if eliminated[v] {
            continue;
        }
        mark[v] = union_front.len();
        union_front.push((v, true, val, T::ZERO, T::ZERO, T::ZERO));
    }
    for (v, val) in col_w {
        if eliminated[v] {
            continue;
        }
        let slot = mark[v];
        if slot != NONE {
            union_front[slot].3 = val;
        } else {
            mark[v] = union_front.len();
            union_front.push((v, false, T::ZERO, val, T::ZERO, T::ZERO));
        }
    }
    for &(v, _, _, _, _, _) in union_front.iter() {
        mark[v] = NONE;
    }

    // Compute `[L_{v, k}, L_{v, k+1}] = [a_vu, a_vw] * D^{-1}` and store the shared union
    // row structure across both columns of the `2 × 2` block so fixed-pattern `refactor`
    // stays closed across interior-point diagonal updates.
    let det_t = T::from_real(det_s);
    let scale_t = T::from_real(scale);
    for &mut (_, _, a_vu, a_vw, ref mut l0, ref mut l1) in union_front.iter_mut() {
        let num0 = Arithmetic::mul_add(-e_s, a_vw, a_vu.scale(b_s));
        let num1 = Arithmetic::mul_add(-e_s.conj(), a_vu, a_vw.scale(a_s));
        *l0 = KernelScalar::div_fast(KernelScalar::div_fast(num0, det_t), scale_t);
        *l1 = KernelScalar::div_fast(KernelScalar::div_fast(num1, det_t), scale_t);
        if !l0.is_finite() || !l1.is_finite() {
            return Err(SolveError::OutOfRange);
        }
    }

    for &(v, _, _, _, l0, _) in union_front.iter() {
        bk.l_row_indices.push(v);
        bk.l_values.push(l0);
    }
    bk.l_col_ptrs.push(bk.l_values.len());

    for &(v, _, _, _, _, l1) in union_front.iter() {
        bk.l_row_indices.push(v);
        bk.l_values.push(l1);
    }
    bk.l_col_ptrs.push(bk.l_values.len());

    // Rank-2 Hermitian Schur update: A[vi, vj] -= a_vi_u * conj(l_vj_0) + a_vi_w * conj(l_vj_1).
    for &(vi, _, a_vi_u, a_vi_w, l_vi_0, l_vi_1) in union_front.iter() {
        let upd = KernelScalar::mul_fast(a_vi_u, l_vi_0.conj()).real()
            + KernelScalar::mul_fast(a_vi_w, l_vi_1.conj()).real();
        diag[vi] -= upd;
        if !diag[vi].is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    let has_d0 = d0 != T::Real::ZERO;
    for (j_idx, &(vj, vj_in_u, _, _, l_vj_0, l_vj_1)) in union_front.iter().enumerate() {
        let adj_vj = &mut adj[vj];
        let mut write = 0usize;
        for read in 0..adj_vj.len() {
            let entry = adj_vj[read];
            if !eliminated[entry.0] {
                adj_vj[write] = entry;
                mark[entry.0] = write;
                write += 1;
            }
        }
        adj_vj.truncate(write);

        let neg_l0_c = -l_vj_0.conj();
        let neg_l1_c = -l_vj_1.conj();
        for (i_idx, &(vi, vi_in_u, a_vi_u, a_vi_w, _, _)) in union_front.iter().enumerate() {
            if i_idx == j_idx {
                continue;
            }
            // Preserve exact structural fill: only `(vi, vj)` strictly outside `adj[piv_u]`
            // when `d0 == 0` are structurally zero for all numerical values.
            if !has_d0 && !vi_in_u && !vj_in_u {
                continue;
            }
            let delta =
                Arithmetic::mul_add(a_vi_u, neg_l0_c, KernelScalar::mul_fast(a_vi_w, neg_l1_c));
            let slot = mark[vi];
            if slot != NONE {
                adj_vj[slot].1 += delta;
            } else {
                mark[vi] = adj_vj.len();
                adj_vj.push((vi, delta));
            }
        }

        for &(v, _) in adj_vj.iter() {
            mark[v] = NONE;
        }
    }

    Ok(())
}

/// Sparse symmetric/Hermitian threshold Bunch–Kaufman factorization `P A Pᵀ = L D Lᴴ`
/// dispatching automatically to the BLAS-3 multifrontal supernodal engine on large supernodal
/// elimination trees and preserving the lightweight simplicial adjacency-list path on tiny
/// (`n < 64`) or tree-like graphs, writing into `bk` to reuse buffers.
pub(super) fn factor_sparse_bunch_kaufman_into<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    eps_imag_scale: T::Real,
    exec: Executor<'_>,
    bk: &mut DynamicBkFactor<T>,
) -> Result<(), SolveError> {
    if should_use_multifrontal_bk(symbolic) {
        return factor_multifrontal_bk_into(vals, symbolic, eps_imag_scale, exec, bk);
    }

    factor_simplicial_bunch_kaufman_into(vals, symbolic, eps_imag_scale, exec, bk)
}

/// Lightweight simplicial sparse symmetric/Hermitian threshold Bunch–Kaufman factorization
/// `P A Pᵀ = L D Lᴴ` with Duff–Reid local fill-minimizing `2 × 2` pairing, AMD-preserving
/// delayed queue, and exact Ashcraft–Grimes–Lewis Rook fallback.
pub(super) fn factor_simplicial_bunch_kaufman_into<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    eps_imag_scale: T::Real,
    exec: Executor<'_>,
    bk: &mut DynamicBkFactor<T>,
) -> Result<(), SolveError> {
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

    // If `symbolic` used partitioned primal-before-dual AMD on a large saddle-point system,
    // compute joint AMD over the full symmetric graph so zero-diagonal constraints pair locally
    // with adjacent primal variables rather than forming a dense trailing Schur complement.
    let initial_order: Vec<usize> = if symbolic.is_partitioned()
        && n >= 64
        && symbolic.dual_count() >= 16
        && symbolic.ordering() == Ordering::Amd
    {
        let mut g_ptrs = Vec::with_capacity(n + 1);
        let mut g_rows = Vec::new();
        g_ptrs.push(0usize);
        for adj_u in &adj {
            for &(v, _) in adj_u {
                g_rows.push(v);
            }
            g_ptrs.push(g_rows.len());
        }
        amd_order_raw(n, &g_ptrs, &g_rows)
    } else {
        (0..n).collect()
    };

    let mut initial_pos = vec![0usize; n];
    for (pos, &u) in initial_order.iter().enumerate() {
        initial_pos[u] = pos;
    }

    let mut final_order: Vec<usize> = Vec::with_capacity(n);
    let mut inv_order = vec![NONE; n];
    let mut eliminated = vec![false; n];
    let mut mark = vec![NONE; n];

    bk.l_col_ptrs.clear();
    bk.l_col_ptrs.reserve(n + 1);
    bk.l_col_ptrs.push(0usize);
    bk.l_row_indices.clear();
    bk.l_values.clear();
    bk.d.resize(n, T::Real::ZERO);
    bk.d.fill(T::Real::ZERO);
    bk.d_off.resize(n, T::ZERO);
    bk.d_off.fill(T::ZERO);
    bk.pivot_size.resize(n, 1u8);
    bk.pivot_size.fill(1u8);
    bk.num_2x2 = 0;

    let mut pass_queue = initial_order;
    let mut next_queue: Vec<usize> = Vec::with_capacity(n);
    let mut cand_buf: Vec<(usize, usize, usize, T)> = Vec::new();
    let mut front_1x1: Vec<(usize, T, T)> = Vec::new();
    let mut front_2x2: Vec<(usize, bool, T, T, T, T)> = Vec::new();

    // Threshold parameters:
    // - `u_thresh = 0.01` keeps fill-reducing AMD order while bounding `|L| <= 100`.
    // - `alpha_rook = (1 + sqrt(17)) / 8` guarantees Rook fallback terminates with `|L| <= 2.78`.
    let u_thresh = T::Real::from_f64(0.01);
    let partner_rel_min = T::Real::from_f64(0.1);
    let det_cancel_guard = T::Real::from_f64(0.1);
    let alpha_rook = T::Real::from_f64(0.640_388_203_202_207_6);

    let mut k = 0usize;
    while k < n {
        next_queue.clear();
        let k_start_of_pass = k;

        for &u in &pass_queue {
            if eliminated[u] {
                continue;
            }
            if k.is_multiple_of(64) {
                exec.check_cancelled()?;
            }

            compact_adj_active(&mut adj[u], &eliminated);

            let mut omega1 = T::Real::ZERO;
            let mut r_max = NONE;
            let mut e_max = T::ZERO;
            for &(v, val) in &adj[u] {
                let a = val.abs();
                if a > omega1 {
                    omega1 = a;
                    r_max = v;
                    e_max = val;
                }
            }

            let d_u = diag[u];
            if d_u == T::Real::ZERO && omega1 == T::Real::ZERO {
                return Err(SolveError::singular(sym_perm[u]));
            }

            // 1. Accept 1x1 threshold pivot `u` when well-conditioned.
            if omega1 == T::Real::ZERO || d_u.abs() >= u_thresh * omega1 {
                bk_apply_1x1(
                    u,
                    k,
                    sym_perm,
                    &mut diag,
                    &mut adj,
                    &mut eliminated,
                    &mut mark,
                    &mut final_order,
                    &mut inv_order,
                    &mut front_1x1,
                    bk,
                )?;
                k += 1;
                continue;
            }

            // 2. Search strong local neighbors of `u` for a fill-minimizing Duff–Reid `2 × 2`
            //    pivot `(u, r)` that guarantees `|L| <= 1 / u_thresh`.
            let partner_min = omega1 * partner_rel_min;
            cand_buf.clear();
            for &(r, e_ru) in &adj[u] {
                if e_ru.abs() >= partner_min {
                    cand_buf.push((adj[r].len(), initial_pos[r], r, e_ru));
                }
            }
            cand_buf.sort_unstable_by_key(|&(deg, pos, _, _)| (deg, pos));

            let max_checks = cand_buf.len().min(12);
            let mut checked_r_max = false;
            let mut best_2x2: Option<(usize, usize, usize)> = None;

            for &(_, init_p, r, e_ru) in &cand_buf[..max_checks] {
                if r == r_max {
                    checked_r_max = true;
                }
                compact_adj_active(&mut adj[r], &eliminated);

                let mut omega_u_ext = T::Real::ZERO;
                for &(v, val) in &adj[u] {
                    if v != r {
                        let a = val.abs();
                        if a > omega_u_ext {
                            omega_u_ext = a;
                        }
                    }
                }
                let mut omega_r_ext = T::Real::ZERO;
                for &(v, val) in &adj[r] {
                    if v != u {
                        let a = val.abs();
                        if a > omega_r_ext {
                            omega_r_ext = a;
                        }
                    }
                }

                if is_stable_2x2_duff_reid(
                    d_u,
                    diag[r],
                    e_ru.abs(),
                    omega_u_ext,
                    omega_r_ext,
                    u_thresh,
                    det_cancel_guard,
                ) {
                    let key = (adj[r].len(), init_p, r);
                    if best_2x2.is_none_or(|b| (key.0, key.1) < (b.0, b.1)) {
                        best_2x2 = Some(key);
                    }
                }
            }

            if !checked_r_max && r_max != NONE {
                compact_adj_active(&mut adj[r_max], &eliminated);
                let mut omega_u_ext = T::Real::ZERO;
                for &(v, val) in &adj[u] {
                    if v != r_max {
                        let a = val.abs();
                        if a > omega_u_ext {
                            omega_u_ext = a;
                        }
                    }
                }
                let mut omega_r_ext = T::Real::ZERO;
                for &(v, val) in &adj[r_max] {
                    if v != u {
                        let a = val.abs();
                        if a > omega_r_ext {
                            omega_r_ext = a;
                        }
                    }
                }

                if is_stable_2x2_duff_reid(
                    d_u,
                    diag[r_max],
                    e_max.abs(),
                    omega_u_ext,
                    omega_r_ext,
                    u_thresh,
                    det_cancel_guard,
                ) {
                    let key = (adj[r_max].len(), initial_pos[r_max], r_max);
                    if best_2x2.is_none_or(|b| (key.0, key.1) < (b.0, b.1)) {
                        best_2x2 = Some(key);
                    }
                }
            }

            if let Some((_, _, piv_w)) = best_2x2 {
                bk_apply_2x2(
                    u,
                    piv_w,
                    k,
                    sym_perm,
                    &mut diag,
                    &mut adj,
                    &mut eliminated,
                    &mut mark,
                    &mut final_order,
                    &mut inv_order,
                    &mut front_2x2,
                    bk,
                )?;
                k += 2;
                continue;
            }

            // 3. Delay `u` so neighboring primal variables can eliminate in their AMD order.
            next_queue.push(u);
        }

        if k == n {
            break;
        }

        if k > k_start_of_pass {
            std::mem::swap(&mut pass_queue, &mut next_queue);
            continue;
        }

        // 4. Stalled pass: invoke guaranteed Ashcraft–Grimes–Lewis Rook search from the
        //    lowest-degree active vertex.
        let mut seed = NONE;
        let mut seed_deg = usize::MAX;
        for &v in &next_queue {
            if !eliminated[v] {
                compact_adj_active(&mut adj[v], &eliminated);
                if adj[v].len() < seed_deg {
                    seed_deg = adj[v].len();
                    seed = v;
                }
            }
        }
        debug_assert_ne!(seed, NONE);

        match find_rook_pivot(seed, &diag, &mut adj, &eliminated, alpha_rook, sym_perm)? {
            RookPivot::One(piv_u) => {
                bk_apply_1x1(
                    piv_u,
                    k,
                    sym_perm,
                    &mut diag,
                    &mut adj,
                    &mut eliminated,
                    &mut mark,
                    &mut final_order,
                    &mut inv_order,
                    &mut front_1x1,
                    bk,
                )?;
                k += 1;
            }
            RookPivot::Two(piv_u, piv_w) => {
                bk_apply_2x2(
                    piv_u,
                    piv_w,
                    k,
                    sym_perm,
                    &mut diag,
                    &mut adj,
                    &mut eliminated,
                    &mut mark,
                    &mut final_order,
                    &mut inv_order,
                    &mut front_2x2,
                    bk,
                )?;
                k += 2;
            }
        }

        std::mem::swap(&mut pass_queue, &mut next_queue);
    }

    // Finalize total permutation `perm[k] = sym_perm[final_order[k]]`.
    bk.perm.clear();
    bk.perm.reserve(n);
    for &v in &final_order {
        bk.perm.push(sym_perm[v]);
    }

    // Remap L row indices into finalized BK coordinates and sort each column in place.
    let mut sort_buf: Vec<(usize, T)> = Vec::new();
    for j in 0..n {
        let start = bk.l_col_ptrs[j];
        let end = bk.l_col_ptrs[j + 1];
        if start == end {
            continue;
        }
        sort_buf.clear();
        for pos in start..end {
            sort_buf.push((inv_order[bk.l_row_indices[pos]], bk.l_values[pos]));
        }
        sort_buf.sort_unstable_by_key(|&(row, _)| row);
        for (offset, &(row, val)) in sort_buf.iter().enumerate() {
            bk.l_row_indices[start + offset] = row;
            bk.l_values[start + offset] = val;
        }
    }

    // Build pre-resolved lower-triangle input gather table in BK coordinates so subsequent
    // `refactor` calls run left-looking `L D Lᴴ` with zero heap allocations.
    let mut lower_counts = vec![0usize; n];
    for col in 0..n {
        let bk_c = inv_order[col];
        for entry in &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]] {
            let bk_r = inv_order[entry.row.to_usize()];
            let dst_col = bk_r.min(bk_c);
            lower_counts[dst_col] += 1;
        }
    }

    bk.a_lower_ptrs.clear();
    bk.a_lower_ptrs.reserve(n + 1);
    bk.a_lower_ptrs.push(0usize);
    let mut total_lower = 0usize;
    for &cnt in &lower_counts {
        total_lower += cnt;
        bk.a_lower_ptrs.push(total_lower);
    }

    bk.a_lower_entries.resize(
        total_lower,
        LowerBkEntry {
            row: 0,
            src_offset: 0,
            mirror_offset: NONE,
            conj: false,
            transpose_conj: false,
            is_diag: false,
        },
    );
    let mut lower_cur = bk.a_lower_ptrs[..n].to_vec();

    for col in 0..n {
        let bk_c = inv_order[col];
        for entry in &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]] {
            let bk_r = inv_order[entry.row.to_usize()];
            let (dst_row, dst_col, transpose_conj, is_diag) = if bk_r == bk_c {
                (bk_r, bk_c, false, true)
            } else if bk_r > bk_c {
                (bk_r, bk_c, false, false)
            } else {
                (bk_c, bk_r, true, false)
            };

            let dst = lower_cur[dst_col];
            bk.a_lower_entries[dst] = LowerBkEntry {
                row: dst_row,
                src_offset: entry.src_offset,
                mirror_offset: entry.mirror_offset,
                conj: entry.conj,
                transpose_conj,
                is_diag,
            };
            lower_cur[dst_col] = dst + 1;
        }
    }
    debug_assert_eq!(lower_cur, bk.a_lower_ptrs[1..]);

    bk.scratch.reset_for_pivot_sizes(n, &bk.pivot_size);

    Ok(())
}
