use super::basis::{
    DetRng, basis_axpy_add_real_tiled_exec, basis_axpy_sub_tiled_exec, basis_dot_conj_tiled_exec,
    compare_real_which, generate_orthogonal_unit, initialize_start_vector,
    scale_div_slice_real_exec,
};
use super::{SparseEigenOptions, SymmetricEigenResult};
use crate::vec_ops::par_norm2;
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Accum, Arithmetic, Elementary, Executor, Float, KernelReal, KernelScalar, LinOp, Magnitude,
    MemBuffer, MemStack, One, SolveError, VectorView, VectorViewMut, Zero,
};
use gemmstone_matrix::Mat;

/// Self-contained small `m × m` real symmetric eigensolver (Householder tridiagonalization +
/// implicit QL with Wilkinson shifts, `tql2`).
///
/// Input `a` is column-major `m × m` symmetric. Returns `(eigenvalues, eigenvectors_col_major)`.
pub(crate) fn symmetric_eigen_small<R: KernelReal>(
    a: &[R],
    m: usize,
) -> Result<(Vec<R>, Vec<R>), SolveError> {
    if m == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if m == 1 {
        return Ok((vec![a[0]], vec![R::ONE]));
    }

    let mut z = a.to_vec();
    let mut d = vec![R::ZERO; m];
    let mut e = vec![R::ZERO; m];
    let half = R::from_f64(0.5);

    // 1. Householder reduction to symmetric tridiagonal form (`tred2`).
    for i in (1..m).rev() {
        let l = i - 1;
        let mut h = R::ZERO;
        let mut scale = R::ZERO;

        if l > 0 {
            for k in 0..=l {
                scale += z[i * m + k].abs();
            }

            if scale == R::ZERO {
                e[i] = z[i * m + l];
            } else {
                let inv_scale = KernelScalar::div_fast(R::ONE, scale);
                for k in 0..=l {
                    z[i * m + k] *= inv_scale;
                    h += z[i * m + k] * z[i * m + k];
                }

                let f = z[i * m + l];
                let g = if f >= R::ZERO { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[i * m + l] = f - g;

                let mut f_acc = R::ZERO;
                for j in 0..=l {
                    z[j * m + i] = KernelScalar::div_fast(z[i * m + j], h);
                    let mut g_acc = R::ZERO;
                    for k in 0..=j {
                        g_acc += z[j * m + k] * z[i * m + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[k * m + j] * z[i * m + k];
                    }
                    e[j] = KernelScalar::div_fast(g_acc, h);
                    f_acc += e[j] * z[i * m + j];
                }

                let hh = KernelScalar::div_fast(f_acc, h + h);
                for j in 0..=l {
                    let f_j = z[i * m + j];
                    let g_j = e[j] - hh * f_j;
                    e[j] = g_j;
                    for k in 0..=j {
                        let z_ik = z[i * m + k];
                        z[j * m + k] -= f_j * e[k] + g_j * z_ik;
                    }
                }
            }
        } else {
            e[i] = z[i * m + l];
        }

        d[i] = h;
    }

    d[0] = R::ZERO;
    e[0] = R::ZERO;

    // Accumulate orthogonal transformation matrix Q in `z`.
    for i in 0..m {
        if d[i] != R::ZERO {
            for j in 0..i {
                let mut g = R::ZERO;
                for k in 0..i {
                    g += z[i * m + k] * z[j * m + k];
                }
                for k in 0..i {
                    let z_ki = z[k * m + i];
                    z[j * m + k] -= g * z_ki;
                }
            }
        }
        d[i] = z[i * m + i];
        z[i * m + i] = R::ONE;
        for j in 0..i {
            z[j * m + i] = R::ZERO;
            z[i * m + j] = R::ZERO;
        }
    }

    // Shift off-diagonal `e[1..m]` to `e[0..m-1]` for `tql2`.
    for i in 1..m {
        e[i - 1] = e[i];
    }
    e[m - 1] = R::ZERO;

    // 2. Implicit QL iteration with Wilkinson shifts (`tql2`).
    let eps = R::EPSILON;
    let two = R::from_f64(2.0);
    let max_iter = 40 * m.max(10);

    for l in 0..m {
        let mut iter = 0usize;
        loop {
            let mut mm = l;
            while mm + 1 < m {
                let dd = d[mm].abs() + d[mm + 1].abs();
                if e[mm].abs() <= eps * dd {
                    e[mm] = R::ZERO;
                    break;
                }
                mm += 1;
            }

            if mm == l {
                break;
            }
            if iter >= max_iter {
                return Err(SolveError::ConvergenceFailure);
            }
            iter += 1;

            let g0 = KernelScalar::div_fast(d[l + 1] - d[l], two * e[l]);
            let r0 = g0.hypot(R::ONE);
            let denom = if g0 >= R::ZERO { g0 + r0 } else { g0 - r0 };
            let mut g = d[mm] - d[l] + KernelScalar::div_fast(e[l], denom);

            let mut s = R::ONE;
            let mut c = R::ONE;
            let mut p = R::ZERO;
            let mut broke_early = false;

            for i in (l..mm).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let r = f.hypot(g);
                e[i + 1] = r;

                if r == R::ZERO {
                    d[i + 1] -= p;
                    e[mm] = R::ZERO;
                    broke_early = true;
                    break;
                }

                s = KernelScalar::div_fast(f, r);
                c = KernelScalar::div_fast(g, r);
                g = d[i + 1] - p;
                let r_rot = (d[i] - g) * s + two * c * b;
                p = s * r_rot;
                d[i + 1] = g + p;
                g = c * r_rot - b;

                for row in 0..m {
                    let fz = z[(i + 1) * m + row];
                    let zi = z[i * m + row];
                    z[(i + 1) * m + row] = s * zi + c * fz;
                    z[i * m + row] = c * zi - s * fz;
                }
            }

            if !broke_early {
                d[l] -= p;
                e[l] = g;
                e[mm] = R::ZERO;
            }
        }
    }

    let _ = half;
    Ok((d, z))
}

/// Compute `options.nev` eigenpairs of a real symmetric or complex Hermitian matrix-free linear
/// operator `op` using Wu–Simon Thick-Restart Lanczos with full two-pass DGKS reorthogonalization.
///
/// # Errors
/// Returns [`SolveError`] if `op` is non-square or empty, `options` (`nev`, `ncv`, or `tol`) are
/// invalid, `v0` has mismatched length, is zero, or is non-finite, execution is cancelled, a
/// non-finite projection is encountered, or `op.apply` / the projected eigensolve fails.
pub fn thick_restart_lanczos<T, A>(
    op: &A,
    v0: Option<VectorView<'_, T>>,
    options: SparseEigenOptions<T::Real>,
    exec: Executor<'_>,
) -> Result<SymmetricEigenResult<T>, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
{
    exec.check_cancelled()?;
    if op.nrows() != op.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = op.nrows();
    let nev = options.nev;
    let m = options.validate_and_choose_ncv(n)?;
    let eps = T::Real::EPSILON;

    let mut rng = DetRng::new(0x51a7_9c3d_2e1b_4f09);
    let mut v_basis = vec![T::ZERO; (m + 1) * n];
    let mut v_scratch = vec![T::ZERO; m * n];
    let mut w = vec![T::ZERO; n];
    let mut proj_buf = vec![T::ZERO; m];
    let mut h_mat = vec![T::Real::ZERO; m * m];
    let mut op_buf = MemBuffer::new(op.apply_scratch_req(exec));
    let dgks_eta = T::Real::from_f64(core::f64::consts::FRAC_1_SQRT_2);

    initialize_start_vector(v0, n, &mut v_basis[0..n], &mut rng)?;

    let mut start_step = 0usize;
    let mut restarts = 0usize;
    let mut best_evals = vec![T::Real::ZERO; nev];
    let mut best_evecs = Mat::zeros(n, nev);
    let mut best_res = vec![T::Real::MAX; nev];
    let mut best_converged = 0usize;

    loop {
        exec.check_cancelled()?;

        // Expand Lanczos basis from `start_step` to `m`.
        let mut active_m = m;
        let mut beta_m = T::Real::ZERO;

        for j in start_step..m {
            exec.check_cancelled()?;

            let vj = &v_basis[j * n..(j + 1) * n];
            op.apply(
                VectorView::from_slice(vj),
                VectorViewMut::from_slice(&mut w),
                Accum::Replace,
                T::ONE,
                exec,
                MemStack::new(&mut op_buf),
            )?;

            let w_norm = par_norm2(&w, exec);
            if !w_norm.is_finite() {
                return Err(SolveError::NonFinite);
            }

            // Blocked 4-way tiled DGKS reorthogonalization against all current basis vectors 0..=j.
            let mut alpha_j = T::Real::ZERO;
            let mut cur_norm = w_norm;
            let mut beta_next = T::Real::ZERO;

            for _pass in 0..3 {
                basis_dot_conj_tiled_exec(
                    &v_basis,
                    n,
                    j + 1,
                    &w,
                    (T::Real::ONE, T::Real::ONE),
                    cur_norm,
                    &mut proj_buf[..=j],
                    exec,
                )?;

                if proj_buf[..=j].iter().any(|val| !val.is_finite()) {
                    return Err(SolveError::NonFinite);
                }

                alpha_j += proj_buf[j].real();
                basis_axpy_sub_tiled_exec(&v_basis, n, j + 1, &proj_buf[..=j], &mut w, exec);

                beta_next = par_norm2(&w, exec);
                if !beta_next.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                if beta_next >= dgks_eta * cur_norm || beta_next <= eps * w_norm {
                    break;
                }

                cur_norm = beta_next;
            }

            h_mat[j * m + j] = alpha_j;

            let invariant = beta_next <= eps * w_norm.max(T::Real::ONE) * T::Real::from_f64(16.0);

            if j + 1 < m {
                if invariant {
                    h_mat[(j + 1) * m + j] = T::Real::ZERO;
                    h_mat[j * m + (j + 1)] = T::Real::ZERO;

                    let (prefix, rest) = v_basis.split_at_mut((j + 1) * n);
                    let ok = generate_orthogonal_unit(prefix, n, j + 1, &mut rest[..n], &mut rng)?;
                    if !ok {
                        active_m = j + 1;
                        beta_m = T::Real::ZERO;
                        break;
                    }
                } else {
                    h_mat[(j + 1) * m + j] = beta_next;
                    h_mat[j * m + (j + 1)] = beta_next;

                    let dst = &mut v_basis[(j + 1) * n..(j + 2) * n];
                    scale_div_slice_real_exec(&w, beta_next, dst, exec);
                }
            } else if invariant {
                beta_m = T::Real::ZERO;
            } else {
                beta_m = beta_next;
                let dst = &mut v_basis[m * n..(m + 1) * n];
                scale_div_slice_real_exec(&w, beta_next, dst, exec);
            }
        }

        // Extract active submatrix H_sub (active_m × active_m) and diagonalize.
        let mut h_sub = vec![T::Real::ZERO; active_m * active_m];
        let mut h_norm_sq = T::Real::ZERO;
        for c in 0..active_m {
            for r in 0..active_m {
                let val = h_mat[c * m + r];
                h_sub[c * active_m + r] = val;
                h_norm_sq += val * val;
            }
        }
        let h_norm = h_norm_sq.sqrt().max(T::Real::ONE);

        let (ritz_vals, ritz_vecs) = symmetric_eigen_small(&h_sub, active_m)?;

        let mut order: Vec<usize> = (0..active_m).collect();
        order.sort_by(|&a, &b| compare_real_which(ritz_vals[a], ritz_vals[b], options.which));

        let mut converged_count = 0usize;
        for &idx in order.iter().take(nev) {
            let last_comp = ritz_vecs[idx * active_m + (active_m - 1)];
            let est_res = (beta_m * last_comp).abs();
            let scale = ritz_vals[idx].abs().max(h_norm);
            if est_res <= options.tol * scale {
                converged_count += 1;
            }
        }

        let done =
            converged_count == nev || active_m < m || m == n || restarts >= options.max_restarts;

        if done {
            // Form the `nev` Ritz vectors and compute exact true residual norms.
            best_converged = 0;
            for (out_j, &idx) in order.iter().take(nev).enumerate() {
                let lambda = ritz_vals[idx];
                best_evals[out_j] = lambda;

                let mut col_vec = vec![T::ZERO; n];
                basis_axpy_add_real_tiled_exec(
                    &v_basis,
                    n,
                    active_m,
                    &ritz_vecs[idx * active_m..(idx + 1) * active_m],
                    &mut col_vec,
                    exec,
                );

                let vn = par_norm2(&col_vec, exec);
                if vn > T::Real::ZERO {
                    let inv = KernelScalar::div_fast(T::Real::ONE, vn);
                    for entry in &mut col_vec {
                        *entry = entry.scale(inv);
                    }
                }

                for (r, &val) in col_vec.iter().enumerate() {
                    best_evecs[(r, out_j)] = val;
                }

                op.apply(
                    VectorView::from_slice(&col_vec),
                    VectorViewMut::from_slice(&mut w),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut op_buf),
                )?;
                let neg_lam = T::from_real(-lambda);
                for r in 0..n {
                    w[r] = Arithmetic::mul_add(neg_lam, col_vec[r], w[r]);
                }
                let true_res = par_norm2(&w, exec);
                best_res[out_j] = true_res;
                if true_res <= options.tol * lambda.abs().max(h_norm) {
                    best_converged += 1;
                }
            }

            return Ok(SymmetricEigenResult {
                eigenvalues: best_evals,
                eigenvectors: best_evecs,
                residuals: best_res,
                converged: best_converged,
                restarts,
            });
        }

        // Wu–Simon thick restart: retain `k` Ritz pairs and arrow-couple with `v_{m+1}`.
        let extra = ((m - nev) / 2).max(1);
        let k = (nev + extra).min(m - 1);

        v_scratch[..k * n].fill(T::ZERO);
        for (new_j, &idx) in order.iter().take(k).enumerate() {
            let dst = &mut v_scratch[new_j * n..(new_j + 1) * n];
            basis_axpy_add_real_tiled_exec(
                &v_basis,
                n,
                m,
                &ritz_vecs[idx * m..(idx + 1) * m],
                dst,
                exec,
            );
        }

        v_basis[..k * n].copy_from_slice(&v_scratch[..k * n]);

        if beta_m == T::Real::ZERO {
            let (prefix, rest) = v_basis.split_at_mut(k * n);
            let ok = generate_orthogonal_unit(prefix, n, k, &mut rest[..n], &mut rng)?;
            if !ok {
                restarts += 1;
                break;
            }
        } else {
            let (left, right) = v_basis.split_at_mut(m * n);
            left[k * n..(k + 1) * n].copy_from_slice(&right[..n]);
        }

        h_mat.fill(T::Real::ZERO);
        for (new_j, &idx) in order.iter().take(k).enumerate() {
            let res_entry = beta_m * ritz_vecs[idx * m + (m - 1)];
            h_mat[new_j * m + new_j] = ritz_vals[idx];
            h_mat[k * m + new_j] = res_entry;
            h_mat[new_j * m + k] = res_entry;
        }

        start_step = k;
        restarts += 1;
    }

    Ok(SymmetricEigenResult {
        eigenvalues: best_evals,
        eigenvectors: best_evecs,
        residuals: best_res,
        converged: best_converged,
        restarts,
    })
}
