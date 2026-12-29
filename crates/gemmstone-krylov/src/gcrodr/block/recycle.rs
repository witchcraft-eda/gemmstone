//! Shared harmonic Ritz subspace refresh, projection, and extraction for [`BlockGcroDr`].
#![forbid(unsafe_code)]

use super::BlockGcroDr;
use crate::gcrodr::kernels::{
    axpy_neg, basis_axpy_add_tiled, basis_axpy_sub_tiled, basis_dot_conj_tiled, scale_div_in_place,
    scale_div_slice, solve_upper_triangular,
};
use crate::gcrodr::schur::{small_householder_qr_tall_in_place, small_schur_largest_mag_in_place};
use crate::{inner_product as dot_conj, norm2};
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Elementary, Executor, Float, KernelScalar, LANE_ALIGN, LinOp,
    MatrixView, MatrixViewMut, MemStack, One, Preconditioner, ShapeError, SolveError, Zero,
};

impl<T: KernelScalar> BlockGcroDr<T> {
    pub(super) fn refresh_recycled_block<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        z_blk: &mut [T],
        w_blk: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.dim;
        let old_k = self.recycled_cols;

        if old_k == 0 {
            return Ok(());
        }

        let k_slot = old_k.max(1);
        let (mut new_u, stack) = stack.make_aligned_with::<T>(k_slot * n, LANE_ALIGN, |_| T::ZERO);
        let (mut new_c, stack) = stack.make_aligned_with::<T>(k_slot * n, LANE_ALIGN, |_| T::ZERO);
        let (mut u_cand, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut proj, stack) = stack.make_aligned_with::<T>(k_slot, LANE_ALIGN, |_| T::ZERO);

        // Batched `Z = M⁻¹ U_k` and `W = A Z` via `apply_block`.
        precond.apply_block(
            ConjTrans::NoTrans,
            MatrixView::from_col_major(&self.u_data[..old_k * n], n, old_k)?,
            MatrixViewMut::from_col_major(&mut z_blk[..old_k * n], n, old_k)?,
            exec,
            stack,
        )?;
        op.apply_block(
            ConjTrans::NoTrans,
            MatrixView::from_col_major(&z_blk[..old_k * n], n, old_k)?,
            MatrixViewMut::from_col_major(&mut w_blk[..old_k * n], n, old_k)?,
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;

        let defl_tol = T::Real::EPSILON * T::Real::from_f64(1024.0);
        let mut new_cols = 0usize;

        for col in 0..old_k {
            u_cand.copy_from_slice(&self.u_data[col * n..(col + 1) * n]);
            let w_col = &mut w_blk[col * n..(col + 1) * n];
            let w_init = norm2(w_col);

            if !w_init.is_finite() || w_init == T::Real::ZERO {
                continue;
            }

            if new_cols > 0 {
                let mut cur_w_norm = w_init;

                for _pass in 0..2 {
                    basis_dot_conj_tiled(
                        &new_c,
                        n,
                        new_cols,
                        w_col,
                        cur_w_norm,
                        &mut proj[..new_cols],
                    )?;
                    basis_axpy_sub_tiled(&new_c, n, new_cols, &proj[..new_cols], w_col);
                    basis_axpy_sub_tiled(&new_u, n, new_cols, &proj[..new_cols], &mut u_cand);
                    cur_w_norm = norm2(w_col);
                }
            }

            let rem = norm2(w_col);
            if !rem.is_finite() || rem <= defl_tol * w_init {
                continue;
            }

            scale_div_slice(w_col, rem, &mut new_c[new_cols * n..(new_cols + 1) * n]);
            scale_div_slice(&u_cand, rem, &mut new_u[new_cols * n..(new_cols + 1) * n]);
            new_cols += 1;
        }

        if new_cols == 0 {
            self.clear_subspace();
        } else {
            let total = new_cols * n;
            self.u_data.clear();
            self.u_data.extend_from_slice(&new_u[..total]);
            self.c_data.clear();
            self.c_data.extend_from_slice(&new_c[..total]);
            self.recycled_cols = new_cols;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_block_onto_recycled<P: Preconditioner<T> + ?Sized>(
        &self,
        precond: &P,
        nrhs: usize,
        r_all: &mut [T],
        mut x: MatrixViewMut<'_, T>,
        dx_u_blk: &mut [T],
        z_blk: &mut [T],
        gamma: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let k = self.recycled_cols;
        let n = self.dim;

        if k == 0 {
            return Ok(());
        }

        dx_u_blk.fill(T::ZERO);

        for c in 0..nrhs {
            let r_col = &mut r_all[c * n..(c + 1) * n];
            let dx_col = &mut dx_u_blk[c * n..(c + 1) * n];

            for _pass in 0..2 {
                let rn = norm2(r_col);
                if !rn.is_finite() || rn == T::Real::ZERO {
                    break;
                }

                basis_dot_conj_tiled(&self.c_data, n, k, r_col, rn, &mut gamma[..k])?;
                basis_axpy_sub_tiled(&self.c_data, n, k, &gamma[..k], r_col);
                basis_axpy_add_tiled(&self.u_data, n, k, &gamma[..k], dx_col);
            }
        }

        precond.apply_block(
            ConjTrans::NoTrans,
            MatrixView::from_col_major(dx_u_blk, n, nrhs)?,
            MatrixViewMut::from_col_major(z_blk, n, nrhs)?,
            exec,
            stack,
        )?;

        for c in 0..nrhs {
            let z_col = &z_blk[c * n..(c + 1) * n];

            for (r, &zr) in z_col.iter().enumerate() {
                x[(r, c)] += zr;
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_harmonic_ritz_block(
        &mut self,
        n: usize,
        v_basis: &[T],
        b_mat: &[T],
        h_raw: &[T],
        h_stride: usize,
        h_cols: usize,
        v_cols: usize,
        k_target: usize,
        k_max: usize,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let k = self.recycled_cols;
        let p = k + h_cols;
        let rows = k + v_cols;

        if p == 0 || k_target == 0 || rows < p {
            return Ok(());
        }

        let k_slot = k_max.max(1);
        let (mut d_scales, stack) = stack.make_with::<T::Real>(k_slot, |_| T::Real::ONE);
        let (mut g_hat, stack) = stack.make_aligned_with::<T>(rows * p, LANE_ALIGN, |_| T::ZERO);
        let (mut q_g, stack) = stack.make_aligned_with::<T>(rows * p, LANE_ALIGN, |_| T::ZERO);
        let (mut r_g, stack) = stack.make_aligned_with::<T>(p * p, LANE_ALIGN, |_| T::ZERO);
        let (mut z_k, stack) = stack.make_aligned_with::<T>(p * p, LANE_ALIGN, |_| T::ZERO);

        for i in 0..k {
            let un = norm2(&self.u_data[i * n..(i + 1) * n]);
            if !un.is_finite() || un == T::Real::ZERO {
                return Ok(());
            }
            d_scales[i] = KernelScalar::div_fast(T::Real::ONE, un);
        }

        for i in 0..k {
            g_hat[i * rows + i] = T::from_real(d_scales[i]);
        }

        for j in 0..h_cols {
            let col = k + j;

            for i in 0..k {
                g_hat[col * rows + i] = b_mat[j * k + i];
            }

            for i in 0..v_cols {
                g_hat[col * rows + (k + i)] = h_raw[j * h_stride + i];
            }
        }

        small_householder_qr_tall_in_place(&g_hat, rows, p, &mut q_g, &mut r_g, stack);

        let mut r_norm_sq = T::Real::ZERO;
        for &entry in r_g.iter() {
            r_norm_sq += entry.abs_sq();
        }
        let r_norm = r_norm_sq.sqrt();
        let sing_tol = T::Real::EPSILON * r_norm.max(T::Real::ONE) * T::Real::from_f64(16.0);

        if !r_norm.is_finite() || r_norm == T::Real::ZERO {
            return Ok(());
        }

        for i in 0..p {
            if r_g[i * p + i].abs() <= sing_tol {
                return Ok(());
            }
        }

        let k_keep = if p <= k_target {
            for i in 0..p {
                z_k[i * p + i] = T::ONE;
            }
            p
        } else {
            let (mut m_hat, stack) =
                stack.make_aligned_with::<T>(rows * p, LANE_ALIGN, |_| T::ZERO);
            let (mut a1, stack) = stack.make_aligned_with::<T>(p * p, LANE_ALIGN, |_| T::ZERO);
            let (mut s_mat, stack) = stack.make_aligned_with::<T>(p * p, LANE_ALIGN, |_| T::ZERO);

            for j in 0..k {
                let uj = &self.u_data[j * n..(j + 1) * n];
                let dj = d_scales[j];
                let u_norm = KernelScalar::div_fast(T::Real::ONE, dj);
                let col_slice = &mut m_hat[j * rows..(j + 1) * rows];

                basis_dot_conj_tiled(&self.c_data, n, k, uj, u_norm, &mut col_slice[..k])?;
                basis_dot_conj_tiled(v_basis, n, v_cols, uj, u_norm, &mut col_slice[k..rows])?;

                for slot in col_slice.iter_mut() {
                    *slot = slot.scale(dj);
                }
            }

            for j in 0..h_cols {
                m_hat[(k + j) * rows + (k + j)] = T::ONE;
            }

            for c in 0..p {
                for r in 0..p {
                    let mut sum = T::ZERO;

                    for l in 0..rows {
                        sum =
                            Arithmetic::mul_add(q_g[r * rows + l].conj(), m_hat[c * rows + l], sum);
                    }

                    a1[c * p + r] = sum;
                }
            }

            for c in 0..p {
                let diag = r_g[c * p + c];

                for r in 0..p {
                    let mut acc = a1[c * p + r];

                    for l in 0..c {
                        acc = Arithmetic::mul_add(-s_mat[l * p + r], r_g[c * p + l], acc);
                    }

                    s_mat[c * p + r] = KernelScalar::div_fast(acc, diag);
                }
            }

            if s_mat.iter().any(|val| !val.is_finite()) {
                return Ok(());
            }

            let Ok(moved_dim) =
                small_schur_largest_mag_in_place(&mut s_mat, &mut z_k, p, k_target, n, stack)
            else {
                return Ok(());
            };

            if moved_dim == 0 {
                return Ok(());
            }

            moved_dim.min(k_max)
        };

        let (mut p_mat, stack) = stack.make_aligned_with::<T>(p * k_keep, LANE_ALIGN, |_| T::ZERO);
        let (mut gp, stack) = stack.make_aligned_with::<T>(rows * k_keep, LANE_ALIGN, |_| T::ZERO);
        let (mut q_final, stack) =
            stack.make_aligned_with::<T>(rows * k_keep, LANE_ALIGN, |_| T::ZERO);
        let (mut p_final, stack) =
            stack.make_aligned_with::<T>(p * k_keep, LANE_ALIGN, |_| T::ZERO);
        let (mut gp_col, stack) = stack.make_aligned_with::<T>(rows, LANE_ALIGN, |_| T::ZERO);
        let (mut p_col, stack) = stack.make_aligned_with::<T>(p, LANE_ALIGN, |_| T::ZERO);
        let (mut new_u, stack) = stack.make_aligned_with::<T>(k_keep * n, LANE_ALIGN, |_| T::ZERO);
        let (mut new_c, stack) = stack.make_aligned_with::<T>(k_keep * n, LANE_ALIGN, |_| T::ZERO);
        let (mut u_coeffs, _) = stack.make_aligned_with::<T>(k_slot, LANE_ALIGN, |_| T::ZERO);

        for col in 0..k_keep {
            let rhs_col = &z_k[col * p..(col + 1) * p];
            let dst_col = &mut p_mat[col * p..(col + 1) * p];

            if solve_upper_triangular(&r_g, p, rhs_col, p, dst_col).is_err() {
                return Ok(());
            }
        }

        for col in 0..k_keep {
            for c in 0..p {
                let coeff = p_mat[col * p + c];
                if coeff == T::ZERO {
                    continue;
                }

                for r in 0..rows {
                    gp[col * rows + r] =
                        Arithmetic::mul_add(g_hat[c * rows + r], coeff, gp[col * rows + r]);
                }
            }
        }

        let mut k_new = 0usize;
        let defl_tol = T::Real::EPSILON * T::Real::from_f64(1024.0);

        for col in 0..k_keep {
            gp_col.copy_from_slice(&gp[col * rows..(col + 1) * rows]);
            p_col.copy_from_slice(&p_mat[col * p..(col + 1) * p]);

            let init_norm = norm2(&gp_col);
            if !init_norm.is_finite() || init_norm == T::Real::ZERO {
                continue;
            }

            for _pass in 0..2 {
                for i in 0..k_new {
                    let qi = &q_final[i * rows..(i + 1) * rows];
                    let pi = &p_final[i * p..(i + 1) * p];
                    let proj = dot_conj(qi, &gp_col)?;
                    axpy_neg(&mut gp_col, proj, qi);
                    axpy_neg(&mut p_col, proj, pi);
                }
            }

            let rem = norm2(&gp_col);
            if !rem.is_finite() || rem <= defl_tol * init_norm {
                continue;
            }

            scale_div_in_place(&mut gp_col, rem);
            scale_div_in_place(&mut p_col, rem);

            q_final[k_new * rows..(k_new + 1) * rows].copy_from_slice(&gp_col);
            p_final[k_new * p..(k_new + 1) * p].copy_from_slice(&p_col);
            k_new += 1;
        }

        if k_new == 0 {
            return Ok(());
        }

        for col in 0..k_new {
            let p_c = &p_final[col * p..(col + 1) * p];
            let q_c = &q_final[col * rows..(col + 1) * rows];
            let u_dst = &mut new_u[col * n..(col + 1) * n];
            let c_dst = &mut new_c[col * n..(col + 1) * n];

            if k > 0 {
                for i in 0..k {
                    u_coeffs[i] = p_c[i].scale(d_scales[i]);
                }

                basis_axpy_add_tiled(&self.u_data, n, k, &u_coeffs[..k], u_dst);
                basis_axpy_add_tiled(&self.c_data, n, k, &q_c[..k], c_dst);
            }

            basis_axpy_add_tiled(v_basis, n, h_cols, &p_c[k..p], u_dst);
            basis_axpy_add_tiled(v_basis, n, v_cols, &q_c[k..rows], c_dst);

            if u_dst.iter().any(|val| !val.is_finite()) || c_dst.iter().any(|val| !val.is_finite())
            {
                return Ok(());
            }
        }

        let cap_needed = k_max.saturating_mul(n);
        let total = k_new * n;

        self.u_data.clear();
        if self.u_data.capacity() < cap_needed {
            self.u_data.try_reserve_exact(cap_needed).map_err(|_| {
                SolveError::from(ShapeError::AllocationFailed {
                    elements: cap_needed,
                })
            })?;
        }
        self.u_data.extend_from_slice(&new_u[..total]);

        self.c_data.clear();
        if self.c_data.capacity() < cap_needed {
            self.c_data.try_reserve_exact(cap_needed).map_err(|_| {
                SolveError::from(ShapeError::AllocationFailed {
                    elements: cap_needed,
                })
            })?;
        }
        self.c_data.extend_from_slice(&new_c[..total]);

        self.dim = n;
        self.recycled_cols = k_new;

        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn initial_block_qr_orth_c<T: KernelScalar>(
    work: &mut [T],
    c_data: &[T],
    k_rec: usize,
    v_basis: &mut [T],
    n: usize,
    s_act: usize,
    max_v: usize,
    col_norms: &mut [T::Real],
    piv_used: &mut [bool],
    delta_c: &mut [T],
    defl_tol: T::Real,
) -> Result<(usize, usize), SolveError> {
    for c in 0..s_act {
        let col = &mut work[c * n..(c + 1) * n];
        let cn = norm2(col);

        if cn == T::Real::ZERO {
            piv_used[c] = true;
            col_norms[c] = T::Real::ZERO;
        } else {
            scale_div_in_place(col, cn);
            piv_used[c] = false;
            col_norms[c] = T::Real::ONE;
        }
    }

    let max_rank = s_act.min(max_v);
    let mut rank = 0usize;

    while rank < max_rank {
        let mut best_col = None;
        let mut best_norm = T::Real::ZERO;

        for c in 0..s_act {
            if !piv_used[c] && col_norms[c] > best_norm {
                best_norm = col_norms[c];
                best_col = Some(c);
            }
        }

        let Some(piv) = best_col else {
            break;
        };

        if best_norm <= defl_tol {
            break;
        }

        piv_used[piv] = true;

        let (prev, rest) = v_basis.split_at_mut(rank * n);
        let cur = &mut rest[..n];
        cur.copy_from_slice(&work[piv * n..(piv + 1) * n]);

        for _pass in 0..2 {
            if k_rec > 0 {
                let cn = norm2(cur);
                if cn > T::Real::ZERO {
                    basis_dot_conj_tiled(c_data, n, k_rec, cur, cn, &mut delta_c[..k_rec])?;
                    basis_axpy_sub_tiled(c_data, n, k_rec, &delta_c[..k_rec], cur);
                }
            }

            for i in 0..rank {
                let qi = &prev[i * n..(i + 1) * n];
                let proj = dot_conj(qi, cur)?;
                axpy_neg(cur, proj, qi);
            }
        }

        let rem = norm2(cur);
        if rem <= defl_tol {
            continue;
        }

        scale_div_in_place(cur, rem);
        let q_new = &v_basis[rank * n..(rank + 1) * n];
        rank += 1;

        for c in 0..s_act {
            if piv_used[c] {
                continue;
            }

            let wc = &mut work[c * n..(c + 1) * n];
            let proj = dot_conj(q_new, wc)?;
            axpy_neg(wc, proj, q_new);
            col_norms[c] = norm2(wc);
        }
    }

    Ok((rank, s_act - rank))
}
