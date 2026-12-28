use super::basis::{
    DetRng, basis_axpy_add_tiled, basis_axpy_sub_tiled, basis_dot_conj_tiled,
    compare_complex_which, generate_orthogonal_unit, initialize_start_vector, scale_div_slice_real,
};
use super::schur::{
    SmallOrderedSchur, SmallSchurEigenpairs, small_schur_and_order, small_schur_blocks,
    small_schur_eigenvalues, small_schur_right_eigenvectors, swap_small_schur_blocks, to_complex,
};
use super::{EigenWhich, SparseEigenOptions, UnsymmetricEigenResult};
use crate::norm2 as vec_norm2;
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Accum, Arithmetic, Complex, Elementary, Executor, Float, KernelReal, KernelScalar, LinOp,
    Magnitude, MemBuffer, MemStack, One, SolveError, VectorView, VectorViewMut, Zero,
};
use gemmstone_matrix::Mat;

/// Compute the true residual norm `||A x - λ x||_2` for a complex Ritz vector `x` against an
/// operator `op` over `T` (applying `op` separately to `Re(x)` and `Im(x)` when `T` is real).
fn true_complex_residual<T, A>(
    op: &A,
    x: &[Complex<T::Real>],
    lambda: Complex<T::Real>,
    exec: Executor<'_>,
    op_buf: &mut MemBuffer,
) -> Result<T::Real, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
{
    let n = x.len();
    if T::IS_REAL {
        let x_re: Vec<T> = x.iter().map(|z| T::from_real(z.re)).collect();
        let x_im: Vec<T> = x.iter().map(|z| T::from_real(z.im)).collect();
        let mut ax_re = vec![T::ZERO; n];
        let mut ax_im = vec![T::ZERO; n];

        op.apply(
            VectorView::from_slice(&x_re),
            VectorViewMut::from_slice(&mut ax_re),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;
        op.apply(
            VectorView::from_slice(&x_im),
            VectorViewMut::from_slice(&mut ax_im),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;

        let mut res = vec![Complex::<T::Real>::ZERO; n];
        for i in 0..n {
            let ax = Complex::from_cartesian(ax_re[i].real(), ax_im[i].real());
            res[i] = ax - lambda * x[i];
        }
        Ok(vec_norm2(&res))
    } else {
        let x_t: Vec<T> = x.iter().map(|z| T::from_real_imag(z.re, z.im)).collect();
        let mut ax_t = vec![T::ZERO; n];

        op.apply(
            VectorView::from_slice(&x_t),
            VectorViewMut::from_slice(&mut ax_t),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;

        let lam_t = T::from_real_imag(lambda.re, lambda.im);
        for i in 0..n {
            ax_t[i] = Arithmetic::mul_add(-lam_t, x_t[i], ax_t[i]);
        }
        Ok(vec_norm2(&ax_t))
    }
}

pub(super) struct KrylovSchurStep<T: KernelScalar> {
    pub(super) t22: Vec<T>,
    pub(super) u2: Vec<T>,
    pub(super) m_act: usize,
    pub(super) k_keep_act: usize,
    pub(super) eigs: Vec<Complex<T::Real>>,
    pub(super) z_ritz: Vec<Complex<T::Real>>,
    pub(super) order: Vec<usize>,
    pub(super) converged_count: usize,
}

#[inline]
fn krylov_schur_scale<R: KernelReal>(eig: Complex<R>, h_norm: R, shift_invert: bool) -> R {
    if shift_invert {
        eig.abs().max(R::MIN_POSITIVE)
    } else {
        eig.abs().max(h_norm)
    }
}

/// Analyze the active trailing submatrix `H[locked..active_m, locked..active_m]`, compute its
/// ordered Schur form `(T_22, U_2)`, assemble the full `active_m × active_m` Schur form
/// `[[T_11, H_12 U_2], [0, T_22]]`, and compute all projected eigenpairs and convergence status.
#[allow(clippy::too_many_arguments)]
pub(super) fn krylov_schur_analyze_and_order<T: KernelScalar>(
    h_mat: &[T],
    m: usize,
    active_m: usize,
    locked: usize,
    nev: usize,
    beta_m: T::Real,
    h_norm: T::Real,
    which: EigenWhich,
    shift_invert: bool,
    tol: T::Real,
) -> Result<KrylovSchurStep<T>, SolveError> {
    let m_act = active_m - locked;
    let mut t22 = vec![T::ZERO; m_act * m_act];

    for c in 0..m_act {
        for r in 0..m_act {
            t22[c * m_act + r] = h_mat[(locked + c) * m + (locked + r)];
        }
    }

    let extra = ((active_m.saturating_sub(nev)) / 2).max(1);
    let k_total_want = if active_m > nev {
        (nev + extra).min(active_m - 1)
    } else {
        active_m
    };
    let k_want_act = if m_act > 1 && active_m > nev {
        k_total_want
            .saturating_sub(locked)
            .max(1)
            .min(m_act.saturating_sub(1))
    } else {
        m_act
    };

    let SmallOrderedSchur {
        u: u2,
        k_keep: k_keep_act,
    } = small_schur_and_order(&mut t22, m_act, k_want_act, which)?;

    // Assemble full Schur form `T_full = [[T_11, H_12 U_2], [0, T_22]]`, `U_full = blkdiag(I, U_2)`.
    let mut t_full = vec![T::ZERO; active_m * active_m];
    let mut u_full = vec![T::ZERO; active_m * active_m];

    for c in 0..locked {
        u_full[c * active_m + c] = T::ONE;

        for r in 0..locked {
            t_full[c * active_m + r] = h_mat[c * m + r];
        }
    }

    for c2 in 0..m_act {
        let fc = locked + c2;

        for r in 0..locked {
            let mut sum = T::ZERO;

            for p in 0..m_act {
                sum = Arithmetic::mul_add(h_mat[(locked + p) * m + r], u2[c2 * m_act + p], sum);
            }

            t_full[fc * active_m + r] = sum;
        }

        for r2 in 0..m_act {
            t_full[fc * active_m + (locked + r2)] = t22[c2 * m_act + r2];
            u_full[fc * active_m + (locked + r2)] = u2[c2 * m_act + r2];
        }
    }

    let SmallSchurEigenpairs {
        eigenvalues: eigs,
        eigenvectors: z_ritz,
    } = small_schur_right_eigenvectors(&t_full, &u_full, active_m);

    let mut order: Vec<usize> = (0..active_m).collect();
    order.sort_by(|&a, &b| compare_complex_which(eigs[a], eigs[b], which));

    let mut converged_count = 0usize;

    for &idx in order.iter().take(nev) {
        let last_comp = z_ritz[idx * active_m + (active_m - 1)];
        let est_res = beta_m * last_comp.abs();
        let scale = krylov_schur_scale(eigs[idx], h_norm, shift_invert);

        if est_res <= tol * scale {
            converged_count += 1;
        }
    }

    Ok(KrylovSchurStep {
        t22,
        u2,
        m_act,
        k_keep_act,
        eigs,
        z_ritz,
        order,
        converged_count,
    })
}

/// Lock newly converged leading Schur blocks (preserving both `1 × 1` blocks and real `2 × 2`
/// conjugate pairs intact), truncate the active Krylov–Schur basis `V[:, locked..m] * U_2`, and
/// update `(v_basis, h_mat, locked)` for the next Arnoldi cycle without touching `0..locked`.
///
/// Returns `Ok(Some(next_start_step))` on success, or `Ok(None)` if `beta_m == 0` and no
/// orthogonal continuation vector exists (full space spanned).
#[allow(clippy::too_many_arguments)]
pub(super) fn krylov_schur_lock_and_truncate<T: KernelScalar>(
    v_basis: &mut [T],
    v_scratch: &mut [T],
    h_mat: &mut [T],
    step: &mut KrylovSchurStep<T>,
    n: usize,
    m: usize,
    nev: usize,
    locked: &mut usize,
    beta_m: T::Real,
    h_norm: T::Real,
    shift_invert: bool,
    generalized: bool,
    tol: T::Real,
    rng: &mut DetRng,
) -> Result<Option<usize>, SolveError> {
    let l_old = *locked;
    let m_act = step.m_act;
    let k_keep_act = step.k_keep_act;
    let min_active = if T::IS_REAL { 3 } else { 2 };
    let lock_cap = (nev + usize::from(T::IS_REAL)).min(m.saturating_sub(min_active));
    // Stewart (2001) Krylov-Schur deflation requires the zeroed bulge entry `beta_m * u_{m,i}`
    // to sit comfortably below the user tolerance — and tighter still on generalized /
    // shift-invert pencils where `||B||` or `1/|mu|` amplifies operator residuals.
    let lock_tol = if shift_invert || generalized {
        (tol * T::Real::from_f64(1e-3)).max(T::Real::EPSILON * T::Real::from_f64(8.0))
    } else {
        (tol * T::Real::from_f64(1e-2)).max(T::Real::EPSILON * T::Real::from_f64(16.0))
    };

    // Identify wanted indices among `0..m` from `step.order[..nev]`.
    let mut is_wanted = vec![false; m];

    for &idx in step.order.iter().take(nev) {
        if idx < m {
            is_wanted[idx] = true;
        }
    }

    // Move any converged wanted blocks within `0..k_keep_act` to the leading positions of `T_22`.
    let raw_blocks = small_schur_blocks(&step.t22, m_act);
    let mut active_blocks: Vec<(usize, usize, bool)> = Vec::with_capacity(raw_blocks.len());

    for &(start, sz) in &raw_blocks {
        if start + sz > k_keep_act {
            break;
        }

        let mut wanted_block = false;
        let mut all_conv = true;

        for offset in 0..sz {
            let full_idx = l_old + start + offset;

            if is_wanted[full_idx] {
                wanted_block = true;
            }

            let last_comp = step.z_ritz[full_idx * m + (m - 1)];
            let est_res = beta_m * last_comp.abs();
            let scale = krylov_schur_scale(step.eigs[full_idx], h_norm, shift_invert);

            if est_res > lock_tol * scale {
                all_conv = false;
            }
        }

        active_blocks.push((start, sz, wanted_block && all_conv));
    }

    let mut target_block = 0usize;

    for b in 0..active_blocks.len() {
        if !active_blocks[b].2 {
            continue;
        }

        let mut cur = b;

        while cur > target_block {
            let prev = cur - 1;
            let j1 = active_blocks[prev].0;
            let n1 = active_blocks[prev].1;
            let n2 = active_blocks[cur].1;

            if swap_small_schur_blocks(&mut step.t22, &mut step.u2, m_act, j1, n1, n2).is_err() {
                break;
            }

            let prev_flag = active_blocks[prev].2;
            let cur_flag = active_blocks[cur].2;
            active_blocks[prev] = (j1, n2, cur_flag);
            active_blocks[cur] = (j1 + n2, n1, prev_flag);
            cur = prev;
        }

        if cur == target_block {
            target_block += 1;
        }
    }

    // Verify exact invariant-subspace Schur residual on the leading contiguous prefix of `T_22`
    // before locking each block (never splitting a real 2x2 conjugate pair).
    let mut newly_locked = 0usize;
    let t22_eigs = small_schur_eigenvalues(&step.t22, m_act);

    for &(pos, sz, conv_wanted) in &active_blocks {
        if !conv_wanted || l_old + newly_locked + sz > lock_cap {
            break;
        }

        let block_res = if sz == 1 {
            beta_m * step.u2[pos * m_act + (m_act - 1)].abs()
        } else {
            beta_m
                * step.u2[pos * m_act + (m_act - 1)]
                    .abs()
                    .hypot(step.u2[(pos + 1) * m_act + (m_act - 1)].abs())
        };
        let scale = krylov_schur_scale(t22_eigs[pos], h_norm, shift_invert);

        if block_res <= lock_tol * scale {
            newly_locked += sz;
        } else {
            break;
        }
    }

    // Rotate ONLY the active basis columns `l_old..(l_old + k_keep_act)`; locked columns `0..l_old`
    // remain completely untouched.
    v_scratch[..k_keep_act * n].fill(T::ZERO);

    for col in 0..k_keep_act {
        let dst = &mut v_scratch[col * n..(col + 1) * n];
        let u_col = &step.u2[col * m_act..(col + 1) * m_act];

        basis_axpy_add_tiled(&v_basis[l_old * n..], n, m_act, u_col, dst);
    }

    let k_total = l_old + k_keep_act;
    v_basis[l_old * n..k_total * n].copy_from_slice(&v_scratch[..k_keep_act * n]);

    if beta_m == T::Real::ZERO {
        let (prefix, rest) = v_basis.split_at_mut(k_total * n);
        let ok = generate_orthogonal_unit(prefix, n, k_total, &mut rest[..n], rng)?;

        if !ok {
            return Ok(None);
        }
    } else {
        let (left, right) = v_basis.split_at_mut(m * n);
        left[k_total * n..(k_total + 1) * n].copy_from_slice(&right[..n]);
    }

    // Compute updated upper-right coupling block `H_12_new = H[0..l_old, l_old..m] * U_2[:, 0..k_keep_act]`.
    let mut h12_new = vec![T::ZERO; l_old * k_keep_act];

    for c2 in 0..k_keep_act {
        for r in 0..l_old {
            let mut sum = T::ZERO;

            for p in 0..m_act {
                sum = Arithmetic::mul_add(h_mat[(l_old + p) * m + r], step.u2[c2 * m_act + p], sum);
            }

            h12_new[c2 * l_old + r] = sum;
        }
    }

    // Update `h_mat` preserving `T_11 = H[0..l_old, 0..l_old]` identically and zeroing the
    // residual row under all locked columns `0..(l_old + newly_locked)`.
    for c in 0..l_old {
        h_mat[c * m + l_old..(c + 1) * m].fill(T::ZERO);
    }

    h_mat[l_old * m..m * m].fill(T::ZERO);

    for c2 in 0..k_keep_act {
        let col = l_old + c2;

        for r in 0..l_old {
            h_mat[col * m + r] = h12_new[c2 * l_old + r];
        }

        for r2 in 0..k_keep_act {
            h_mat[col * m + (l_old + r2)] = step.t22[c2 * m_act + r2];
        }

        if c2 >= newly_locked {
            h_mat[col * m + k_total] = step.u2[c2 * m_act + (m_act - 1)].scale(beta_m);
        }
    }

    *locked = l_old + newly_locked;

    Ok(Some(k_total))
}

/// Compute `options.nev` eigenpairs of a general real or complex non-symmetric matrix-free linear
/// operator `op` using Krylov–Schur implicitly restarted Arnoldi with Schur locking and blocked
/// 4-way DGKS reorthogonalization.
///
/// # Errors
/// Returns [`SolveError`] if `op` is non-square or empty, `options` (`nev`, `ncv`, or `tol`) are
/// invalid, `v0` has mismatched length, is zero, or is non-finite, execution is cancelled, a
/// non-finite projection is encountered, or `op.apply` / the projected Schur solve fails.
pub fn implicitly_restarted_arnoldi<T, A>(
    op: &A,
    v0: Option<VectorView<'_, T>>,
    options: SparseEigenOptions<T::Real>,
    exec: Executor<'_>,
) -> Result<UnsymmetricEigenResult<T>, SolveError>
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
    let dgks_eta = T::Real::from_f64(core::f64::consts::FRAC_1_SQRT_2);

    let mut rng = DetRng::new(0x7c3e_29a1_8b45_d617);
    let mut v_basis = vec![T::ZERO; (m + 1) * n];
    let mut v_scratch = vec![T::ZERO; m * n];
    let mut w = vec![T::ZERO; n];
    let mut proj_buf = vec![T::ZERO; m];
    let mut h_mat = vec![T::ZERO; m * m];
    let mut op_buf = MemBuffer::new(op.apply_scratch_req(exec));

    initialize_start_vector(v0, n, &mut v_basis[0..n], &mut rng)?;

    let mut locked = 0usize;
    let mut start_step = 0usize;
    let mut restarts = 0usize;
    let mut best_eigs = vec![Complex::<T::Real>::ZERO; nev];
    let mut best_vecs = Mat::zeros(n, nev);
    let mut best_res = vec![T::Real::MAX; nev];
    let mut best_converged = 0usize;

    loop {
        exec.check_cancelled()?;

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

            let w_norm = vec_norm2(&w);
            if !w_norm.is_finite() {
                return Err(SolveError::NonFinite);
            }

            h_mat[j * m..j * m + j + 1].fill(T::ZERO);

            let mut cur_norm = w_norm;
            let mut beta_next = T::Real::ZERO;

            for _pass in 0..3 {
                basis_dot_conj_tiled(
                    &v_basis,
                    n,
                    j + 1,
                    &w,
                    (T::Real::ONE, T::Real::ONE),
                    cur_norm,
                    &mut proj_buf[..=j],
                )?;

                if proj_buf[..=j].iter().any(|val| !val.is_finite()) {
                    return Err(SolveError::NonFinite);
                }

                for i in 0..=j {
                    h_mat[j * m + i] += proj_buf[i];
                }

                basis_axpy_sub_tiled(&v_basis, n, j + 1, &proj_buf[..=j], &mut w);

                beta_next = vec_norm2(&w);
                if !beta_next.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                if beta_next >= dgks_eta * cur_norm || beta_next <= eps * w_norm {
                    break;
                }

                cur_norm = beta_next;
            }

            let invariant = beta_next <= eps * w_norm.max(T::Real::ONE) * T::Real::from_f64(16.0);

            if j + 1 < m {
                if invariant {
                    h_mat[j * m + (j + 1)] = T::ZERO;
                    let (prefix, rest) = v_basis.split_at_mut((j + 1) * n);
                    let ok = generate_orthogonal_unit(prefix, n, j + 1, &mut rest[..n], &mut rng)?;
                    if !ok {
                        active_m = j + 1;
                        beta_m = T::Real::ZERO;
                        break;
                    }
                } else {
                    h_mat[j * m + (j + 1)] = T::from_real(beta_next);
                    scale_div_slice_real(&w, beta_next, &mut v_basis[(j + 1) * n..(j + 2) * n]);
                }
            } else if invariant {
                beta_m = T::Real::ZERO;
            } else {
                beta_m = beta_next;
                scale_div_slice_real(&w, beta_next, &mut v_basis[m * n..(m + 1) * n]);
            }
        }

        let mut h_norm_sq = T::Real::ZERO;
        for c in 0..active_m {
            for r in 0..active_m {
                h_norm_sq += h_mat[c * m + r].abs_sq();
            }
        }
        let h_norm = h_norm_sq.sqrt().max(T::Real::ONE);

        let mut step = krylov_schur_analyze_and_order(
            &h_mat,
            m,
            active_m,
            locked,
            nev,
            beta_m,
            h_norm,
            options.which,
            false,
            options.tol,
        )?;

        let must_stop = active_m < m
            || m == n
            || restarts >= options.max_restarts
            || step.k_keep_act == 0
            || step.k_keep_act >= step.m_act;

        if step.converged_count == nev || must_stop {
            let out_count = nev.min(active_m);
            let mut out_eigs = Vec::with_capacity(out_count);
            let mut out_vecs = Mat::zeros(n, out_count);
            let mut out_res = Vec::with_capacity(out_count);
            let mut true_converged = 0usize;

            for (out_j, &idx) in step.order.iter().take(out_count).enumerate() {
                let lambda = step.eigs[idx];
                out_eigs.push(lambda);

                let mut vec_c = vec![Complex::<T::Real>::ZERO; n];
                for i in 0..active_m {
                    let coeff = step.z_ritz[idx * active_m + i];
                    let vi = &v_basis[i * n..(i + 1) * n];
                    for r in 0..n {
                        vec_c[r] = Arithmetic::mul_add(coeff, to_complex(vi[r]), vec_c[r]);
                    }
                }

                let vn = vec_norm2(&vec_c);
                if vn > T::Real::ZERO {
                    let inv = KernelScalar::div_fast(T::Real::ONE, vn);
                    for entry in &mut vec_c {
                        *entry = entry.scale(inv);
                    }
                }

                for (r, &val) in vec_c.iter().enumerate() {
                    out_vecs[(r, out_j)] = val;
                }

                let res = true_complex_residual(op, &vec_c, lambda, exec, &mut op_buf)?;
                out_res.push(res);
                if res <= options.tol * lambda.abs().max(h_norm) {
                    true_converged += 1;
                }
            }

            best_eigs = out_eigs;
            best_vecs = out_vecs;
            best_res = out_res;
            best_converged = true_converged;

            if true_converged == nev || must_stop {
                return Ok(UnsymmetricEigenResult {
                    eigenvalues: best_eigs,
                    eigenvectors: best_vecs,
                    residuals: best_res,
                    converged: best_converged,
                    restarts,
                });
            }
        }

        let Some(next_start) = krylov_schur_lock_and_truncate(
            &mut v_basis,
            &mut v_scratch,
            &mut h_mat,
            &mut step,
            n,
            m,
            nev,
            &mut locked,
            beta_m,
            h_norm,
            false,
            false,
            options.tol,
            &mut rng,
        )?
        else {
            restarts += 1;
            break;
        };

        start_step = next_start;
        restarts += 1;
    }

    Ok(UnsymmetricEigenResult {
        eigenvalues: best_eigs,
        eigenvectors: best_vecs,
        residuals: best_res,
        converged: best_converged,
        restarts,
    })
}
