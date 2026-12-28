use super::GcroDr;
use super::kernels::{
    axpy_neg, basis_axpy_add_tiled, basis_axpy_sub_tiled, basis_dot_conj_tiled, n_of,
    scale_div_in_place, scale_div_slice, solve_upper_triangular,
};
use super::schur::{small_householder_qr_tall_in_place, small_schur_largest_mag_in_place};
use crate::{TerminationReason, inner_product as dot_conj, norm2};
use gemmstone_core::{
    Accum, Arithmetic, Elementary, Executor, Float, KernelScalar, LANE_ALIGN, LinOp, MemStack, One,
    Preconditioner, ShapeError, SolveError, VectorView, VectorViewMut, Zero,
};

impl<T: KernelScalar> GcroDr<T> {
    /// Recompute `W_k = A M⁻¹ U_k` for the current `(op, precond)` and simultaneously orthonormalize
    /// `W_k = C_k R_k` via blocked two-pass DGKS while applying `R_k⁻¹` to `U_k` and deflating any
    /// numerically dependent columns.
    pub(super) fn refresh_recycled_subspace<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        z: &mut [T],
        w: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Result<(), TerminationReason>, SolveError> {
        let n = self.dim;
        let old_k = self.recycled_cols;
        let k_slot = old_k.max(1);

        let (mut new_u, stack) = stack.make_aligned_with::<T>(k_slot * n, LANE_ALIGN, |_| T::ZERO);
        let (mut new_c, stack) = stack.make_aligned_with::<T>(k_slot * n, LANE_ALIGN, |_| T::ZERO);
        let (mut u_cand, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut proj, stack) = stack.make_aligned_with::<T>(k_slot, LANE_ALIGN, |_| T::ZERO);

        let mut new_cols = 0usize;
        let defl_tol = T::Real::EPSILON * T::Real::from_f64(1024.0);

        for col in 0..old_k {
            exec.check_cancelled()?;

            u_cand.copy_from_slice(&self.u_data[col * n..(col + 1) * n]);

            let u_norm = norm2(&u_cand);
            if !u_norm.is_finite() {
                self.clear_subspace();

                return Ok(Err(TerminationReason::NonFinite));
            }
            if u_norm == T::Real::ZERO {
                continue;
            }
            scale_div_in_place(&mut u_cand, u_norm);

            precond.apply(
                VectorView::from_slice(&u_cand),
                VectorViewMut::from_slice(z),
                exec,
                stack,
            )?;

            if z.iter().any(|val| !val.is_finite()) {
                self.clear_subspace();

                return Ok(Err(TerminationReason::NonFinite));
            }

            op.apply(
                VectorView::from_slice(z),
                VectorViewMut::from_slice(w),
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;

            let w_init = norm2(w);
            if !w_init.is_finite() {
                self.clear_subspace();

                return Ok(Err(TerminationReason::NonFinite));
            }
            if w_init == T::Real::ZERO {
                continue;
            }

            // Two-pass blocked DGKS preserving `A M⁻¹ u_cand = w` at every subtraction.
            if new_cols > 0 {
                let mut cur_w_norm = w_init;

                for _pass in 0..2 {
                    basis_dot_conj_tiled(
                        &new_c,
                        n,
                        new_cols,
                        w,
                        cur_w_norm,
                        &mut proj[..new_cols],
                    )?;

                    if proj[..new_cols].iter().any(|val| !val.is_finite()) {
                        self.clear_subspace();

                        return Ok(Err(TerminationReason::NonFinite));
                    }

                    basis_axpy_sub_tiled(&new_c, n, new_cols, &proj[..new_cols], w);
                    basis_axpy_sub_tiled(&new_u, n, new_cols, &proj[..new_cols], &mut u_cand);

                    cur_w_norm = norm2(w);
                    if !cur_w_norm.is_finite() {
                        self.clear_subspace();

                        return Ok(Err(TerminationReason::NonFinite));
                    }
                }
            }

            let rem = norm2(w);
            if !rem.is_finite() {
                self.clear_subspace();

                return Ok(Err(TerminationReason::NonFinite));
            }
            if rem <= defl_tol * w_init {
                continue;
            }

            let dst_c = &mut new_c[new_cols * n..(new_cols + 1) * n];
            let dst_u = &mut new_u[new_cols * n..(new_cols + 1) * n];
            scale_div_slice(w, rem, dst_c);
            scale_div_slice(&u_cand, rem, dst_u);

            if dst_u.iter().any(|val| !val.is_finite()) || dst_c.iter().any(|val| !val.is_finite())
            {
                continue;
            }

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

        Ok(Ok(()))
    }

    /// Project residual `r` orthogonally to `C_k` (two blocked passes) and update `x <- x + M⁻¹ U_k γ`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_residual_onto_recycled<P: Preconditioner<T> + ?Sized>(
        &self,
        precond: &P,
        r: &mut [T],
        mut x: VectorViewMut<'_, T>,
        dx_u: &mut [T],
        z: &mut [T],
        gamma: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Result<(), TerminationReason>, SolveError> {
        let k = self.recycled_cols;
        if k == 0 {
            return Ok(Ok(()));
        }

        dx_u.fill(T::ZERO);

        for _pass in 0..2 {
            let r_norm = norm2(r);
            if !r_norm.is_finite() {
                return Ok(Err(TerminationReason::NonFinite));
            }
            if r_norm == T::Real::ZERO {
                break;
            }

            basis_dot_conj_tiled(&self.c_data, n_of(r), k, r, r_norm, &mut gamma[..k])?;

            if gamma[..k].iter().any(|val| !val.is_finite()) {
                return Ok(Err(TerminationReason::NonFinite));
            }

            basis_axpy_sub_tiled(&self.c_data, n_of(r), k, &gamma[..k], r);
            basis_axpy_add_tiled(&self.u_data, n_of(r), k, &gamma[..k], dx_u);
        }

        precond.apply(
            VectorView::from_slice(dx_u),
            VectorViewMut::from_slice(z),
            exec,
            stack,
        )?;

        if z.iter().any(|val| !val.is_finite()) {
            return Ok(Err(TerminationReason::NonFinite));
        }

        for (xi, &zi) in x.iter_mut().zip(z.iter()) {
            *xi += zi;
        }

        if x.as_view().iter().any(|val| !val.is_finite()) {
            return Ok(Err(TerminationReason::NonFinite));
        }

        Ok(Ok(()))
    }

    /// Solve the exact Parks et al. (2006) harmonic Ritz problem on the combined `(k + s)`-dim
    /// subspace and update `(self.u_data, self.c_data)` to the smallest-magnitude harmonic Ritz
    /// vectors (preserving real `2 × 2` conjugate pairs whenever `k_target + 1 < subspace_dim`)
    /// while maintaining `A M⁻¹ U_k = C_k` and `C_kᴴ C_k = I_k`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_harmonic_ritz_subspace(
        &mut self,
        n: usize,
        subspace_dim: usize,
        v_basis: &[T],
        b_mat: &[T],
        h_raw: &[T],
        h_stride: usize,
        steps: usize,
        k_target: usize,
        k_max: usize,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let k = self.recycled_cols;
        let p = k + steps;
        let rows = p + 1;

        if p == 0 || k_target == 0 {
            return Ok(());
        }

        let k_slot = k_max.max(1);
        let (mut d_scales, stack) = stack.make_with::<T::Real>(k_slot, |_| T::Real::ONE);
        let (mut g_hat, stack) = stack.make_aligned_with::<T>(rows * p, LANE_ALIGN, |_| T::ZERO);
        let (mut q_g, stack) = stack.make_aligned_with::<T>(rows * p, LANE_ALIGN, |_| T::ZERO);
        let (mut r_g, stack) = stack.make_aligned_with::<T>(p * p, LANE_ALIGN, |_| T::ZERO);
        let (mut z_k, stack) = stack.make_aligned_with::<T>(p * p, LANE_ALIGN, |_| T::ZERO);

        // Compute `D_k = diag(1 / ||u_i||_2)` normalizing `U_k` for numerical conditioning.
        for i in 0..k {
            let un = norm2(&self.u_data[i * n..(i + 1) * n]);
            if !un.is_finite() || un == T::Real::ZERO {
                return Ok(());
            }
            d_scales[i] = KernelScalar::div_fast(T::Real::ONE, un);
        }

        // Assemble `(p + 1) × p` column-major `G_hat = [[D_k, B_s], [0, H_bar_s]]`.
        for i in 0..k {
            g_hat[i * rows + i] = T::from_real(d_scales[i]);
        }

        for j in 0..steps {
            let col = k + j;

            for i in 0..k {
                g_hat[col * rows + i] = b_mat[j * k + i];
            }

            for i in 0..=(j + 1) {
                g_hat[col * rows + (k + i)] = h_raw[j * h_stride + i];
            }
        }

        // Thin Householder QR: `G_hat = Q_G * R_G` (`Q_G`: `(p+1) × p`, `R_G`: `p × p`).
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
                // Rank-deficient `G_hat` (e.g. singular operator); keep existing valid subspace.
                return Ok(());
            }
        }

        // Determine invariant subspace basis `Z_k` (`p × k_keep`) for the largest-magnitude
        // eigenvalues of `S = (Q_Gᴴ M_hat) R_G⁻¹` (= smallest harmonic Ritz).
        let k_keep = if p <= k_target {
            for i in 0..p {
                z_k[i * p + i] = T::ONE;
            }
            p
        } else {
            // Assemble `(p + 1) × p` matrix `M_hat = V_hatᴴ W_hat`:
            // left `k` cols: `[C_kᴴ (U_k D_k); V_{s+1}ᴴ (U_k D_k)]`,
            // right `steps` cols: `[0; [I_steps; 0]]`.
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
                basis_dot_conj_tiled(v_basis, n, steps + 1, uj, u_norm, &mut col_slice[k..rows])?;

                for slot in col_slice.iter_mut() {
                    *slot = slot.scale(dj);
                }
            }

            for j in 0..steps {
                m_hat[(k + j) * rows + (k + j)] = T::ONE;
            }

            // `A1 = Q_Gᴴ * M_hat` (`p × p`, column-major).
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

            // `S = A1 * R_G⁻¹` (`p × p`, column-major): solve `S * R_G = A1` by forward sweep.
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

            let Ok(moved_dim) = small_schur_largest_mag_in_place(
                &mut s_mat,
                &mut z_k,
                p,
                k_target,
                subspace_dim,
                stack,
            ) else {
                return Ok(());
            };

            if moved_dim == 0 {
                return Ok(());
            }

            moved_dim.min(k_max)
        };

        // Post-Schur reconstruction using caller scratch (zero heap allocations).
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

        // Solve `R_G * P_k = Z_k[:, 0..k_keep]` (`p × k_keep`).
        for col in 0..k_keep {
            let rhs_col = &z_k[col * p..(col + 1) * p];
            let dst_col = &mut p_mat[col * p..(col + 1) * p];

            if solve_upper_triangular(&r_g, p, rhs_col, p, dst_col).is_err() {
                return Ok(());
            }
        }

        // Compute `GP = G_hat * P_k` (`rows × k_keep`) and run two-pass MGS QR on `GP = Q_tilde R`
        // while applying `R⁻¹` to `P_k`, guaranteeing `G_hat * P_k = Q_tilde` and
        // `Q_tildeᴴ Q_tilde = I` to machine precision.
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
                    if !proj.is_finite() {
                        return Ok(());
                    }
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

            if gp_col.iter().any(|val| !val.is_finite()) || p_col.iter().any(|val| !val.is_finite())
            {
                continue;
            }

            q_final[k_new * rows..(k_new + 1) * rows].copy_from_slice(&gp_col);
            p_final[k_new * p..(k_new + 1) * p].copy_from_slice(&p_col);
            k_new += 1;
        }

        if k_new == 0 {
            return Ok(());
        }

        // Reconstruct `U_new = W_hat * P_final` and `C_new = V_hat * Q_final` using tiled 4-way
        // BLAS-2 updates over contiguous column-major basis slabs.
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

            basis_axpy_add_tiled(v_basis, n, steps, &p_c[k..p], u_dst);
            basis_axpy_add_tiled(v_basis, n, steps + 1, &q_c[k..rows], c_dst);

            if u_dst.iter().any(|val| !val.is_finite()) || c_dst.iter().any(|val| !val.is_finite())
            {
                return Ok(());
            }
        }

        // Reserve `k_max * n` capacity once so warm same-operator solves never reallocate even
        // when `recycled_cols` fluctuates up to `k_max`.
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
