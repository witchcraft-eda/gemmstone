//! Dynamic sparse Bunch–Kaufman `1 × 1` / `2 × 2` complex-symmetric pivot engine and solve.

use crate::index::SparseIndex;
use gemmstone_core::{
    Arithmetic, Complex, Executor, KernelReal, KernelScalar, LANE_ALIGN, Magnitude, MatrixViewMut,
    MemStack, SolveError, checked_div_field,
};

use super::{ComplexSymmetricOptions, NONE, SymbolicComplexSymmetric, gather_sym_value};

/// Dynamic sparse Bunch–Kaufman `P A Pᵀ = L D Lᵀ` complex-symmetric factor with `1 × 1` and
/// `2 × 2` complex-symmetric diagonal blocks.
#[derive(Clone, Debug)]
pub(super) struct DynamicBkComplexSymFactor<R: KernelReal> {
    pub(super) perm: Vec<usize>,
    pub(super) l_col_ptrs: Vec<usize>,
    pub(super) l_row_indices: Vec<usize>,
    pub(super) l_values: Vec<Complex<R>>,
    pub(super) d: Vec<Complex<R>>,
    pub(super) d_off: Vec<Complex<R>>,
    pub(super) pivot_size: Vec<u8>,
    pub(super) num_2x2: usize,
}

/// Evaluate the scaled complex-symmetric `2 × 2` determinant guard
/// `|d0 * d1 - e²| > tau * max(|d0|, |d1|, |e|)²` (unconjugated!) and optional `min_piv` floor.
///
/// Returns `Some((scale, scaled_det_abs))` when well-conditioned, or `None` when the pair suffers
/// complex-symmetric cancellation (such as `d0 = 1, d1 = -1, e = i`) or falls below `min_piv`.
#[inline]
fn check_complex_sym_2x2_det<R: KernelReal>(
    d0: Complex<R>,
    d1: Complex<R>,
    e: Complex<R>,
    tau: R,
    min_piv: R,
) -> Option<(R, R)> {
    let scale = d0.abs().max(d1.abs()).max(e.abs());

    if scale == R::ZERO || !scale.is_finite() {
        return None;
    }

    let inv_s = KernelScalar::div_fast(R::ONE, scale);
    let a_s = d0.scale(inv_s);
    let b_s = d1.scale(inv_s);
    let e_s = e.scale(inv_s);
    let det_s = KernelScalar::mul_fast(a_s, b_s) - KernelScalar::mul_fast(e_s, e_s);
    let det_abs = det_s.abs();

    if !det_abs.is_finite() || det_abs <= tau {
        return None;
    }

    if min_piv > R::ZERO && scale * det_abs <= min_piv {
        return None;
    }

    Some((scale, det_abs))
}

/// Solve a `2 × 2` complex-symmetric block `[[d0, e], [e, d1]] [y0, y1]ᵀ = [z0, z1]ᵀ`
/// (unconjugated!) with overflow-safe scaling.
#[inline]
fn solve_2x2_complex_sym_block<R: KernelReal>(
    d0: Complex<R>,
    d1: Complex<R>,
    e: Complex<R>,
    z0: Complex<R>,
    z1: Complex<R>,
) -> Result<(Complex<R>, Complex<R>), SolveError> {
    let scale = d0.abs().max(d1.abs()).max(e.abs());

    if scale == R::ZERO {
        return Err(SolveError::singular(0));
    }

    let inv_s = KernelScalar::div_fast(R::ONE, scale);
    let a_s = d0.scale(inv_s);
    let b_s = d1.scale(inv_s);
    let e_s = e.scale(inv_s);
    let det_s = KernelScalar::mul_fast(a_s, b_s) - KernelScalar::mul_fast(e_s, e_s);

    if det_s == Complex::<R>::ZERO || !det_s.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    let num0 = Arithmetic::mul_add(-e_s, z1, KernelScalar::mul_fast(b_s, z0));
    let num1 = Arithmetic::mul_add(-e_s, z0, KernelScalar::mul_fast(a_s, z1));
    let scale_c = Complex::new(scale, R::ZERO);

    let y0 = checked_div_field(checked_div_field(num0, det_s)?, scale_c)?;
    let y1 = checked_div_field(checked_div_field(num1, det_s)?, scale_c)?;

    Ok((y0, y1))
}

pub(super) fn solve_bk_in_place<R: KernelReal>(
    bk: &DynamicBkComplexSymFactor<R>,
    n: usize,
    mut rhs: MatrixViewMut<'_, Complex<R>>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let nrhs = rhs.ncols();
    let (mut work, _) =
        stack.make_aligned_with::<Complex<R>>(n, LANE_ALIGN, |_| Complex::<R>::ZERO);

    for col in 0..nrhs {
        exec.check_cancelled()?;

        for (k, &orig) in bk.perm.iter().enumerate() {
            work[k] = rhs[(orig, col)];
        }

        // 1. Forward solve: unit-lower L * z = P * b.
        for j in 0..n {
            if j.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let zj = work[j];

            if zj != Complex::<R>::ZERO {
                let neg_zj = -zj;

                for pos in bk.l_col_ptrs[j]..bk.l_col_ptrs[j + 1] {
                    let i = bk.l_row_indices[pos];
                    work[i] = Arithmetic::mul_add(bk.l_values[pos], neg_zj, work[i]);
                }
            }
        }

        // 2. Block-diagonal solve: D * y = z (`1 × 1` and `2 × 2` complex-symmetric blocks).
        let mut j = 0usize;

        while j < n {
            if j.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            if bk.pivot_size[j] == 2 {
                let (y0, y1) = solve_2x2_complex_sym_block(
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
                work[j] = checked_div_field(work[j], bk.d[j])?;
                j += 1;
            }
        }

        // 3. Unconjugated backward solve: unit-upper Lᵀ * u = y.
        for j in (0..n).rev() {
            if j.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let mut sum = work[j];

            for pos in bk.l_col_ptrs[j]..bk.l_col_ptrs[j + 1] {
                let i = bk.l_row_indices[pos];
                sum = Arithmetic::mul_add(-bk.l_values[pos], work[i], sum);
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

#[derive(Clone, Copy)]
struct BkUnionEntry<R: KernelReal> {
    v: usize,
    a_vu: Complex<R>,
    a_vw: Complex<R>,
    l0: Complex<R>,
    l1: Complex<R>,
}

#[derive(Clone, Copy)]
enum BkChoice {
    One(usize),
    Two(usize, usize),
}

#[inline]
fn clean_adj_and_max<R: KernelReal>(
    adj_u: &mut Vec<(usize, Complex<R>)>,
    eliminated: &[bool],
) -> (R, usize, Complex<R>) {
    adj_u.retain(|&(v, val)| !eliminated[v] && val != Complex::<R>::ZERO);

    let mut omega = R::ZERO;
    let mut r_best = NONE;
    let mut e_best = Complex::<R>::ZERO;

    for &(v, val) in adj_u.iter() {
        let a = val.abs();

        if a > omega {
            omega = a;
            r_best = v;
            e_best = val;
        }
    }

    (omega, r_best, e_best)
}

#[inline]
fn swap_order_pos(order: &mut [usize], inv_order: &mut [usize], pos_a: usize, pos_b: usize) {
    if pos_a != pos_b {
        order.swap(pos_a, pos_b);
        inv_order[order[pos_a]] = pos_a;
        inv_order[order[pos_b]] = pos_b;
    }
}

/// Sparse complex-symmetric threshold Bunch–Kaufman factorization `P A Pᵀ = L D Lᵀ` with
/// explicit complex-symmetric `2 × 2` determinant guard and alternative candidate search.
pub(super) fn factor_sparse_complex_symmetric_bk<R: KernelReal, I: SparseIndex>(
    vals: &[Complex<R>],
    symbolic: &SymbolicComplexSymmetric<I>,
    options: ComplexSymmetricOptions,
    exec: Executor<'_>,
) -> Result<DynamicBkComplexSymFactor<R>, SolveError> {
    let n = symbolic.dim();
    let sym_perm = symbolic.perm();

    let mut diag = vec![Complex::<R>::ZERO; n];
    let mut local_scale = vec![R::ZERO; n];
    let mut adj: Vec<Vec<(usize, Complex<R>)>> = vec![Vec::new(); n];

    // Scatter upper-triangle entries of `B = P_sym A P_symᵀ` into active symmetric adjacency
    // without conjugation (`B[row, col] = B[col, row] = v`).
    for col in 0..n {
        if col.is_multiple_of(128) {
            exec.check_cancelled()?;
        }

        let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]];

        for entry in b_slice {
            let row = entry.row.to_usize();
            let v = gather_sym_value(vals, entry);
            let mag = v.abs();

            if row == col {
                diag[col] = v;

                if mag > local_scale[col] {
                    local_scale[col] = mag;
                }
            } else {
                if mag > local_scale[row] {
                    local_scale[row] = mag;
                }

                if mag > local_scale[col] {
                    local_scale[col] = mag;
                }

                if v != Complex::<R>::ZERO {
                    adj[row].push((col, v));
                    adj[col].push((row, v));
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    let mut inv_order: Vec<usize> = (0..n).collect();
    let mut eliminated = vec![false; n];
    let mut mark = vec![NONE; n];

    let mut raw_l: Vec<Vec<(usize, Complex<R>)>> = vec![Vec::new(); n];
    let mut d = vec![Complex::<R>::ZERO; n];
    let mut d_off = vec![Complex::<R>::ZERO; n];
    let mut pivot_size = vec![1u8; n];
    let mut num_2x2 = 0usize;

    // Bunch–Kaufman constant `alpha = (1 + sqrt(17)) / 8` scaled by `options.pivot_threshold`.
    let bk_alpha = R::from_f64((1.0 + 17.0_f64.sqrt()) / 8.0);
    let piv_t = R::from_f64(options.pivot_threshold);
    let u_bk = (bk_alpha * piv_t).max(R::from_f64(1e-12)).min(bk_alpha);
    let min_piv = R::from_f64(options.min_pivot_abs);
    let det_tau = (u_bk * u_bk * R::from_f64(1e-2)).max(R::EPSILON * R::from_f64(128.0));
    let sing_mult = if R::IS_F32 {
        R::from_f64(16.0)
    } else {
        R::from_f64(64.0)
    };
    let sing_eps = R::EPSILON * sing_mult;

    let mut k = 0usize;

    while k < n {
        if k.is_multiple_of(64) {
            exec.check_cancelled()?;
        }

        let u = order[k];
        let (omega1, r_vert, e_ur) = clean_adj_and_max(&mut adj[u], &eliminated);
        let d_u = diag[u];
        let d_u_abs = d_u.abs();
        let u_sing_tol = (sing_eps * local_scale[u]).max(min_piv);

        if d_u_abs <= u_sing_tol && omega1 <= u_sing_tol {
            return Err(SolveError::singular(sym_perm[u]));
        }

        // 1. Primary Bunch–Kaufman complex-symmetric pivot test anchored at `u`.
        let mut choice: Option<BkChoice> = None;

        if omega1 == R::ZERO {
            if d_u_abs > u_sing_tol {
                choice = Some(BkChoice::One(u));
            }
        } else if d_u_abs > u_sing_tol && d_u_abs >= u_bk * omega1 {
            choice = Some(BkChoice::One(u));
        } else if r_vert != NONE {
            let (omega_r, _, _) = clean_adj_and_max(&mut adj[r_vert], &eliminated);
            let d_r = diag[r_vert];
            let d_r_abs = d_r.abs();
            let r_sing_tol = (sing_eps * local_scale[r_vert]).max(min_piv);

            if d_u_abs > u_sing_tol && d_u_abs * omega_r >= u_bk * omega1 * omega1 {
                choice = Some(BkChoice::One(u));
            } else if d_r_abs > r_sing_tol && d_r_abs >= u_bk * omega_r {
                choice = Some(BkChoice::One(r_vert));
            } else if check_complex_sym_2x2_det(d_u, d_r, e_ur, det_tau, min_piv).is_some() {
                choice = Some(BkChoice::Two(u, r_vert));
            }
        }

        // 2. Alternative candidate search if `(u, r_vert)` suffered complex-symmetric `2 × 2`
        //    determinant cancellation (`d_u * d_r - e² ≈ 0`) or violated `min_pivot_abs`.
        if choice.is_none() {
            // 2a. Inspect other active neighbors of `u` in descending coupling magnitude.
            let mut neighbors: Vec<(usize, Complex<R>)> = adj[u].clone();
            neighbors.sort_unstable_by(|a, b| {
                b.1.abs()
                    .partial_cmp(&a.1.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let mut best_2x2: Option<(usize, R)> = None;

            for &(v, e_uv) in &neighbors {
                if v == r_vert {
                    continue;
                }

                let (omega_v, _, _) = clean_adj_and_max(&mut adj[v], &eliminated);
                let d_v = diag[v];
                let d_v_abs = d_v.abs();
                let v_sing_tol = (sing_eps * local_scale[v]).max(min_piv);

                if d_v_abs > v_sing_tol && d_v_abs >= u_bk * omega_v {
                    choice = Some(BkChoice::One(v));
                    break;
                }

                if e_uv.abs() >= u_bk * omega1
                    && let Some((_, det_abs)) =
                        check_complex_sym_2x2_det(d_u, d_v, e_uv, det_tau, min_piv)
                    && best_2x2.is_none_or(|(_, best)| det_abs > best)
                {
                    best_2x2 = Some((v, det_abs));
                }
            }

            if choice.is_none()
                && let Some((v, _)) = best_2x2
            {
                choice = Some(BkChoice::Two(u, v));
            }
        }

        // 2b. Scan remaining uneliminated vertices in fill-reducing order for a well-conditioned
        //     `1 × 1` or `2 × 2` pivot.
        if choice.is_none() {
            for &w in &order[(k + 1)..n] {
                let (omega_w, r_w, e_wr) = clean_adj_and_max(&mut adj[w], &eliminated);
                let d_w = diag[w];
                let d_w_abs = d_w.abs();
                let w_sing_tol = (sing_eps * local_scale[w]).max(min_piv);

                if d_w_abs > w_sing_tol && (omega_w == R::ZERO || d_w_abs >= u_bk * omega_w) {
                    choice = Some(BkChoice::One(w));
                    break;
                }

                if r_w != NONE
                    && check_complex_sym_2x2_det(d_w, diag[r_w], e_wr, det_tau, min_piv).is_some()
                {
                    choice = Some(BkChoice::Two(w, r_w));
                    break;
                }
            }
        }

        // 2c. Final rescue pass over the entire active submatrix with relaxed determinant floor
        //     `sing_eps`, picking the best-conditioned nonsingular `1 × 1` or `2 × 2` pivot.
        if choice.is_none() {
            let mut best_score = R::ZERO;
            let mut best_choice: Option<BkChoice> = None;

            for &w in &order[k..n] {
                let (omega_w, _, _) = clean_adj_and_max(&mut adj[w], &eliminated);
                let d_w = diag[w];
                let d_w_abs = d_w.abs();
                let w_sing_tol = (sing_eps * local_scale[w]).max(min_piv);

                if d_w_abs > w_sing_tol {
                    let denom = d_w_abs.max(omega_w);
                    let score = KernelScalar::div_fast(d_w_abs, denom);

                    if score > best_score {
                        best_score = score;
                        best_choice = Some(BkChoice::One(w));
                    }
                }

                for &(v, e_wv) in &adj[w] {
                    if let Some((_, det_abs)) =
                        check_complex_sym_2x2_det(d_w, diag[v], e_wv, sing_eps, min_piv)
                        && det_abs > best_score
                    {
                        best_score = det_abs;
                        best_choice = Some(BkChoice::Two(w, v));
                    }
                }
            }

            choice = best_choice;
        }

        let Some(selected) = choice else {
            return Err(SolveError::singular(sym_perm[u]));
        };

        match selected {
            BkChoice::One(piv_u) => {
                let pos_u = inv_order[piv_u];
                swap_order_pos(&mut order, &mut inv_order, k, pos_u);
                eliminated[piv_u] = true;

                let du = diag[piv_u];

                if du == Complex::<R>::ZERO || !du.is_finite() || du.abs() <= min_piv {
                    return Err(SolveError::singular(sym_perm[piv_u]));
                }

                d[k] = du;
                pivot_size[k] = 1;

                let col_entries = std::mem::take(&mut adj[piv_u]);
                let mut front: Vec<(usize, Complex<R>, Complex<R>)> =
                    Vec::with_capacity(col_entries.len());

                for (v, a_vu) in col_entries {
                    if eliminated[v] || a_vu == Complex::<R>::ZERO {
                        continue;
                    }

                    // Unconjugated multiplier: L_{v, k} = A_{v, piv_u} / d_u.
                    let l_vu = KernelScalar::div_fast(a_vu, du);

                    if !l_vu.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    raw_l[k].push((v, l_vu));
                    front.push((v, a_vu, l_vu));
                }

                // Rank-1 complex-symmetric Schur update: A[vi, vj] -= l_vi * a_vj (unconjugated!).
                for &(vi, a_vi, l_vi) in &front {
                    diag[vi] -= KernelScalar::mul_fast(l_vi, a_vi);

                    if !diag[vi].is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                }

                for (j_idx, &(vj, a_vj, _)) in front.iter().enumerate() {
                    let adj_vj = &mut adj[vj];
                    adj_vj.retain(|&(v, _)| !eliminated[v]);

                    for (slot, &(v, _)) in adj_vj.iter().enumerate() {
                        mark[v] = slot;
                    }

                    let neg_a_vj = -a_vj;

                    for (i_idx, &(vi, _, l_vi)) in front.iter().enumerate() {
                        if i_idx == j_idx {
                            continue;
                        }

                        let delta = KernelScalar::mul_fast(l_vi, neg_a_vj);
                        let slot = mark[vi];

                        if slot != NONE {
                            adj_vj[slot].1 += delta;
                        } else if delta != Complex::<R>::ZERO {
                            mark[vi] = adj_vj.len();
                            adj_vj.push((vi, delta));
                        }
                    }

                    for &(v, _) in adj_vj.iter() {
                        mark[v] = NONE;
                    }
                }

                k += 1;
            }
            BkChoice::Two(piv_u, piv_w) => {
                debug_assert_ne!(piv_u, piv_w);
                let pos_u = inv_order[piv_u];
                swap_order_pos(&mut order, &mut inv_order, k, pos_u);
                let pos_w = inv_order[piv_w];
                swap_order_pos(&mut order, &mut inv_order, k + 1, pos_w);

                eliminated[piv_u] = true;
                eliminated[piv_w] = true;

                let d0 = diag[piv_u];
                let d1 = diag[piv_w];
                let col_u = std::mem::take(&mut adj[piv_u]);
                let col_w = std::mem::take(&mut adj[piv_w]);

                let mut e_wu = Complex::<R>::ZERO;

                for &(v, val) in &col_u {
                    if v == piv_w {
                        e_wu = val;
                        break;
                    }
                }

                let scale = d0.abs().max(d1.abs()).max(e_wu.abs());

                if scale == R::ZERO {
                    return Err(SolveError::singular(sym_perm[piv_u]));
                }

                let inv_s = KernelScalar::div_fast(R::ONE, scale);
                let a_s = d0.scale(inv_s);
                let b_s = d1.scale(inv_s);
                let e_s = e_wu.scale(inv_s);
                let det_s = KernelScalar::mul_fast(a_s, b_s) - KernelScalar::mul_fast(e_s, e_s);

                if det_s == Complex::<R>::ZERO
                    || !det_s.is_finite()
                    || (min_piv > R::ZERO && scale * det_s.abs() <= min_piv)
                {
                    return Err(SolveError::singular(sym_perm[piv_u]));
                }

                d[k] = d0;
                d[k + 1] = d1;
                d_off[k] = e_wu;
                pivot_size[k] = 2;
                pivot_size[k + 1] = 0;
                num_2x2 += 1;

                // Union of active neighbors of `piv_u` and `piv_w`.
                let mut union_front: Vec<BkUnionEntry<R>> =
                    Vec::with_capacity(col_u.len() + col_w.len());

                for (v, val) in col_u {
                    if eliminated[v] || val == Complex::<R>::ZERO {
                        continue;
                    }

                    mark[v] = union_front.len();
                    union_front.push(BkUnionEntry {
                        v,
                        a_vu: val,
                        a_vw: Complex::<R>::ZERO,
                        l0: Complex::<R>::ZERO,
                        l1: Complex::<R>::ZERO,
                    });
                }

                for (v, val) in col_w {
                    if eliminated[v] || val == Complex::<R>::ZERO {
                        continue;
                    }

                    let slot = mark[v];

                    if slot != NONE {
                        union_front[slot].a_vw = val;
                    } else {
                        mark[v] = union_front.len();
                        union_front.push(BkUnionEntry {
                            v,
                            a_vu: Complex::<R>::ZERO,
                            a_vw: val,
                            l0: Complex::<R>::ZERO,
                            l1: Complex::<R>::ZERO,
                        });
                    }
                }

                for entry in &union_front {
                    mark[entry.v] = NONE;
                }

                // Compute `[L_{v, k}, L_{v, k+1}] = [a_vu, a_vw] * D_2⁻¹` (unconjugated!):
                //   L_{v, k}   = ( b_s * a_vu - e_s * a_vw) / (scale * det_s)
                //   L_{v, k+1} = (-e_s * a_vu + a_s * a_vw) / (scale * det_s)
                let scale_c = Complex::new(scale, R::ZERO);

                for entry in &mut union_front {
                    let num0 = Arithmetic::mul_add(
                        -e_s,
                        entry.a_vw,
                        KernelScalar::mul_fast(b_s, entry.a_vu),
                    );
                    let num1 = Arithmetic::mul_add(
                        -e_s,
                        entry.a_vu,
                        KernelScalar::mul_fast(a_s, entry.a_vw),
                    );
                    entry.l0 = KernelScalar::div_fast(KernelScalar::div_fast(num0, det_s), scale_c);
                    entry.l1 = KernelScalar::div_fast(KernelScalar::div_fast(num1, det_s), scale_c);

                    if !entry.l0.is_finite() || !entry.l1.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    if entry.l0 != Complex::<R>::ZERO {
                        raw_l[k].push((entry.v, entry.l0));
                    }

                    if entry.l1 != Complex::<R>::ZERO {
                        raw_l[k + 1].push((entry.v, entry.l1));
                    }
                }

                // Rank-2 complex-symmetric Schur update (unconjugated!):
                //   A[vi, vj] -= a_vi_u * l_vj_0 + a_vi_w * l_vj_1.
                for entry in &union_front {
                    let upd = Arithmetic::mul_add(
                        entry.a_vu,
                        entry.l0,
                        KernelScalar::mul_fast(entry.a_vw, entry.l1),
                    );
                    diag[entry.v] -= upd;

                    if !diag[entry.v].is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                }

                for (j_idx, ej) in union_front.iter().enumerate() {
                    let adj_vj = &mut adj[ej.v];
                    adj_vj.retain(|&(v, _)| !eliminated[v]);

                    for (slot, &(v, _)) in adj_vj.iter().enumerate() {
                        mark[v] = slot;
                    }

                    let neg_l0 = -ej.l0;
                    let neg_l1 = -ej.l1;

                    for (i_idx, ei) in union_front.iter().enumerate() {
                        if i_idx == j_idx {
                            continue;
                        }

                        let delta = Arithmetic::mul_add(
                            ei.a_vu,
                            neg_l0,
                            KernelScalar::mul_fast(ei.a_vw, neg_l1),
                        );
                        let slot = mark[ei.v];

                        if slot != NONE {
                            adj_vj[slot].1 += delta;
                        } else if delta != Complex::<R>::ZERO {
                            mark[ei.v] = adj_vj.len();
                            adj_vj.push((ei.v, delta));
                        }
                    }

                    for &(v, _) in adj_vj.iter() {
                        mark[v] = NONE;
                    }
                }

                k += 2;
            }
        }
    }

    // Assemble final permuted strict-lower CSC factor `L` in finalized pivot coordinates.
    let mut total_perm = Vec::with_capacity(n);

    for &v in &order {
        total_perm.push(sym_perm[v]);
    }

    let mut l_col_ptrs = Vec::with_capacity(n + 1);
    let mut l_row_indices = Vec::new();
    let mut l_values = Vec::new();
    l_col_ptrs.push(0usize);

    for col_entries in &mut raw_l {
        for (v, _) in col_entries.iter_mut() {
            *v = inv_order[*v];
        }

        col_entries.sort_unstable_by_key(|&(row, _)| row);

        for &(row, val) in col_entries.iter() {
            l_row_indices.push(row);
            l_values.push(val);
        }

        l_col_ptrs.push(l_values.len());
    }

    Ok(DynamicBkComplexSymFactor {
        perm: total_perm,
        l_col_ptrs,
        l_row_indices,
        l_values,
        d,
        d_off,
        pivot_size,
        num_2x2,
    })
}
