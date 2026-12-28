use super::basis::{
    DetRng, basis_axpy_add_real_tiled, basis_axpy_sub_tiled, basis_dot_conj_tiled,
    compare_complex_which, compare_real_which, generate_orthogonal_unit, initialize_start_vector,
    scale_div_slice_real,
};
use super::ira::{krylov_schur_analyze_and_order, krylov_schur_lock_and_truncate};
use super::lanczos::symmetric_eigen_small;
use super::schur::to_complex;
use super::{EigenWhich, SparseEigenOptions, SymmetricEigenResult, UnsymmetricEigenResult};
use crate::{
    MaxGain, check_hermitian_positive, inner_product as dot_conj, inner_product_scaled_with_norms,
    norm2 as vec_norm2,
};
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Accum, Arithmetic, Complex, Elementary, Executor, Float, KernelScalar, LinOp, Magnitude,
    MemBuffer, MemStack, One, SolveError, VectorView, VectorViewMut, Zero,
};
use gemmstone_matrix::Mat;

fn validate_generalized_ops<T, A, B, S>(
    a_op: &A,
    b_op: &B,
    solve_op: &S,
) -> Result<usize, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
    B: LinOp<T> + ?Sized,
    S: LinOp<T> + ?Sized,
{
    if a_op.nrows() != a_op.ncols()
        || b_op.nrows() != b_op.ncols()
        || solve_op.nrows() != solve_op.ncols()
    {
        return Err(SolveError::NonSquare);
    }

    let n = a_op.nrows();

    if b_op.nrows() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, n),
            actual: (b_op.nrows(), b_op.ncols()),
        });
    }

    if solve_op.nrows() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, n),
            actual: (solve_op.nrows(), solve_op.ncols()),
        });
    }

    Ok(n)
}

/// Apply `m_op` to `v` into `mv`, verify that `M` is Hermitian positive-definite on `v`, and
/// return the $M$-norm `sqrt(vᴴ M v)`.
#[allow(clippy::too_many_arguments)]
fn m_norm_checked<T, M>(
    m_op: &M,
    v: &[T],
    mv: &mut [T],
    sqrt_n: T::Real,
    max_m_gain: &mut MaxGain<T::Real>,
    exec: Executor<'_>,
    op_buf: &mut MemBuffer,
) -> Result<T::Real, SolveError>
where
    T: KernelScalar,
    M: LinOp<T> + ?Sized,
{
    m_op.apply(
        VectorView::from_slice(v),
        VectorViewMut::from_slice(mv),
        Accum::Replace,
        T::ONE,
        exec,
        MemStack::new(op_buf),
    )?;

    if mv.iter().any(|x| !x.is_finite()) {
        return Err(SolveError::NonFinite);
    }

    let v_euc = vec_norm2(v);
    if !v_euc.is_finite() {
        return Err(SolveError::NonFinite);
    }
    if v_euc == T::Real::ZERO {
        return Ok(T::Real::ZERO);
    }

    let (dot_s, v_inf, mv_inf) = inner_product_scaled_with_norms(v, mv)?;
    if !dot_s.is_finite() {
        return Err(SolveError::NonFinite);
    }
    if !check_hermitian_positive(dot_s, v_inf, mv_inf, sqrt_n, max_m_gain) {
        return Err(SolveError::not_positive_definite(0));
    }

    let raw = dot_conj(v, mv)?.real();
    let min_safe = T::Real::MIN_POSITIVE * T::Real::from_f64(1e4);

    if raw.is_finite() && raw > min_safe {
        return Ok(raw.sqrt());
    }

    let inv_euc = KernelScalar::div_fast(T::Real::ONE, v_euc);
    let mut scaled_sum = T::Real::ZERO;
    for (&vi, &mvi) in v.iter().zip(mv.iter()) {
        let vs = vi.scale(inv_euc);
        let mvs = mvi.scale(inv_euc);
        scaled_sum += KernelScalar::mul_fast(vs.conj(), mvs).real();
    }

    if !scaled_sum.is_finite() {
        return Err(SolveError::NonFinite);
    }
    if scaled_sum <= T::Real::ZERO {
        return Err(SolveError::not_positive_definite(0));
    }

    Ok(v_euc * scaled_sum.sqrt())
}

/// Draw a deterministic $M$-unit vector $M$-orthogonal to `v_basis[0..cols * n]` via blocked
/// two-pass DGKS $M$-reorthogonalization, storing `v` in `dst` and `M v` in `mdst`.
#[allow(clippy::too_many_arguments)]
fn generate_orthogonal_unit_m<T, M>(
    m_op: &M,
    v_basis: &[T],
    mv_basis: &[T],
    mv_norm_lo: T::Real,
    mv_norm_hi: T::Real,
    n: usize,
    cols: usize,
    dst: &mut [T],
    mdst: &mut [T],
    sqrt_n: T::Real,
    max_m_gain: &mut MaxGain<T::Real>,
    rng: &mut DetRng,
    exec: Executor<'_>,
    op_buf: &mut MemBuffer,
) -> Result<bool, SolveError>
where
    T: KernelScalar,
    M: LinOp<T> + ?Sized,
{
    let eps = T::Real::EPSILON;
    let mut proj = vec![T::ZERO; cols];

    for _attempt in 0..4 {
        rng.fill_scalar(dst);
        let init_m = m_norm_checked(m_op, dst, mdst, sqrt_n, max_m_gain, exec, op_buf)?;
        if init_m == T::Real::ZERO {
            continue;
        }

        for _pass in 0..2 {
            let dst_euc = vec_norm2(dst);
            if !dst_euc.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if dst_euc == T::Real::ZERO {
                break;
            }

            basis_dot_conj_tiled(
                mv_basis,
                n,
                cols,
                dst,
                (mv_norm_lo, mv_norm_hi),
                dst_euc,
                &mut proj,
            )?;

            if proj.iter().any(|val| !val.is_finite()) {
                return Err(SolveError::NonFinite);
            }

            basis_axpy_sub_tiled(v_basis, n, cols, &proj, dst);
        }

        let rem_euc = vec_norm2(dst);
        if !rem_euc.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if rem_euc == T::Real::ZERO {
            continue;
        }

        let rem_m = m_norm_checked(m_op, dst, mdst, sqrt_n, max_m_gain, exec, op_buf)?;

        if rem_m > eps * init_m * T::Real::from_f64(16.0) {
            let inv = KernelScalar::div_fast(T::Real::ONE, rem_m);
            if inv.is_finite() && inv > T::Real::MIN_POSITIVE {
                for slot in dst.iter_mut() {
                    *slot = slot.scale(inv);
                }
                for slot in mdst.iter_mut() {
                    *slot = slot.scale(inv);
                }
            } else {
                let denom = T::from_real(rem_m);
                for slot in dst.iter_mut() {
                    *slot = KernelScalar::div_fast(*slot, denom);
                }
                for slot in mdst.iter_mut() {
                    *slot = KernelScalar::div_fast(*slot, denom);
                }
            }
            return Ok(true);
        }
    }

    Ok(false)
}

/// Compute `options.nev` eigenpairs of the generalized symmetric/Hermitian eigenvalue problem
/// `A x = λ M x` (`A` symmetric/Hermitian, `M` SPD/HPD) using $M$-orthogonal Wu–Simon
/// Thick-Restart Lanczos with full two-pass DGKS $M$-reorthogonalization.
///
/// The returned eigenvectors satisfy `Vᴴ M V = I` and `residuals[i] = ||A v_i - λ_i M v_i||_2`.
///
/// Two spectral modes are selected by `shift`:
/// - **Standard mode (`shift == None`)**: `a_op` applies `A`, `m_op` applies `M`, and `solve_op`
///   applies `M⁻¹`. The $M$-self-adjoint Krylov operator is `M⁻¹ A` and eigenvalues are selected
///   directly by `options.which`.
/// - **Shift-invert mode (`shift == Some(sigma)`)**: `a_op` applies `A` (for Rayleigh quotients
///   and exact generalized residual validation), `m_op` applies `M`, and `solve_op` applies
///   `(A - σ M)⁻¹`. The $M$-self-adjoint Krylov operator is `(A - σ M)⁻¹ M`, targeting interior
///   eigenvalues closest to `sigma` (largest `|μ|` where `λ = σ + 1 / μ`). When `options.which`
///   is [`EigenWhich::LargestMagnitude`] (the default), the returned eigenpairs are ordered
///   closest-to-`sigma` first; otherwise they are ordered according to `options.which`.
///
/// # Errors
/// Returns [`SolveError`] if any operator is non-square, empty, or dimension-mismatched, `shift`
/// is non-finite, `options` (`nev`, `ncv`, or `tol`) are invalid, `v0` has mismatched length, is
/// zero, or is non-finite, `m_op` fails the SPD/HPD positive-definiteness check
/// ([`SolveError::not_positive_definite`]), execution is cancelled, a non-finite projection is
/// encountered, or an operator application / projected eigensolve fails.
#[allow(clippy::too_many_arguments)]
pub fn thick_restart_lanczos_generalized<T, A, M, S>(
    a_op: &A,
    m_op: &M,
    solve_op: &S,
    shift: Option<T::Real>,
    v0: Option<VectorView<'_, T>>,
    options: SparseEigenOptions<T::Real>,
    exec: Executor<'_>,
) -> Result<SymmetricEigenResult<T>, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
    M: LinOp<T> + ?Sized,
    S: LinOp<T> + ?Sized,
{
    exec.check_cancelled()?;
    let n = validate_generalized_ops(a_op, m_op, solve_op)?;

    if let Some(sigma) = shift
        && !sigma.is_finite()
    {
        return Err(SolveError::NonFinite);
    }

    let nev = options.nev;
    let m = options.validate_and_choose_ncv(n)?;
    let eps = T::Real::EPSILON;
    let sqrt_n = T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE).sqrt();
    let krylov_which = if shift.is_some() {
        EigenWhich::LargestMagnitude
    } else {
        options.which
    };

    let mut rng = DetRng::new(0x63c1_a4b7_9d0e_5283);
    let mut v_basis = vec![T::ZERO; (m + 1) * n];
    let mut mv_basis = vec![T::ZERO; (m + 1) * n];
    let mut v_scratch = vec![T::ZERO; m * n];
    let mut mv_scratch = vec![T::ZERO; m * n];
    let mut w = vec![T::ZERO; n];
    let mut mw = vec![T::ZERO; n];
    let mut tmp = vec![T::ZERO; n];
    let mut proj_buf = vec![T::ZERO; m];
    let mut h_mat = vec![T::Real::ZERO; m * m];
    let op_req = a_op
        .apply_scratch_req(exec)
        .or(m_op.apply_scratch_req(exec))
        .or(solve_op.apply_scratch_req(exec));
    let mut op_buf = MemBuffer::new(op_req);
    let mut max_m_gain: MaxGain<T::Real> = None;

    initialize_start_vector(v0, n, &mut v_basis[0..n], &mut rng)?;
    let v0_m_norm = m_norm_checked(
        m_op,
        &v_basis[0..n],
        &mut mv_basis[0..n],
        sqrt_n,
        &mut max_m_gain,
        exec,
        &mut op_buf,
    )?;
    if v0_m_norm == T::Real::ZERO {
        return Err(SolveError::not_positive_definite(0));
    }

    {
        let inv = KernelScalar::div_fast(T::Real::ONE, v0_m_norm);
        if inv.is_finite() && inv > T::Real::MIN_POSITIVE {
            for slot in &mut v_basis[0..n] {
                *slot = slot.scale(inv);
            }
            for slot in &mut mv_basis[0..n] {
                *slot = slot.scale(inv);
            }
        } else {
            let denom = T::from_real(v0_m_norm);
            for slot in &mut v_basis[0..n] {
                *slot = KernelScalar::div_fast(*slot, denom);
            }
            for slot in &mut mv_basis[0..n] {
                *slot = KernelScalar::div_fast(*slot, denom);
            }
        }
    }

    let mut mv_norm_lo = vec_norm2(&mv_basis[0..n]);
    let mut mv_norm_hi = mv_norm_lo;

    let mut start_step = 0usize;
    let mut restarts = 0usize;
    let mut best_evals = vec![T::Real::ZERO; nev];
    let mut best_evecs = Mat::zeros(n, nev);
    let mut best_res = vec![T::Real::MAX; nev];
    let mut best_converged = 0usize;

    loop {
        exec.check_cancelled()?;

        let mut active_m = m;
        let mut beta_m = T::Real::ZERO;

        for j in start_step..m {
            exec.check_cancelled()?;

            if shift.is_none() {
                let vj = &v_basis[j * n..(j + 1) * n];
                a_op.apply(
                    VectorView::from_slice(vj),
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut op_buf),
                )?;
                solve_op.apply(
                    VectorView::from_slice(&tmp),
                    VectorViewMut::from_slice(&mut w),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut op_buf),
                )?;
            } else {
                let qj = &mv_basis[j * n..(j + 1) * n];
                solve_op.apply(
                    VectorView::from_slice(qj),
                    VectorViewMut::from_slice(&mut w),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut op_buf),
                )?;
            }

            if w.iter().any(|x| !x.is_finite()) {
                return Err(SolveError::NonFinite);
            }

            // Two-pass blocked 4-way DGKS M-reorthogonalization against v_0..=v_j using q_i = M v_i.
            let mut alpha_j = T::Real::ZERO;
            let mut proj_sq = T::Real::ZERO;

            for pass in 0..2 {
                let w_euc_cur = vec_norm2(&w);
                if !w_euc_cur.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                if w_euc_cur == T::Real::ZERO {
                    break;
                }

                basis_dot_conj_tiled(
                    &mv_basis,
                    n,
                    j + 1,
                    &w,
                    (mv_norm_lo, mv_norm_hi),
                    w_euc_cur,
                    &mut proj_buf[..=j],
                )?;

                if proj_buf[..=j].iter().any(|val| !val.is_finite()) {
                    return Err(SolveError::NonFinite);
                }

                if pass == 0 {
                    for &p in proj_buf.iter().take(j + 1) {
                        proj_sq += p.abs_sq();
                    }
                }

                alpha_j += proj_buf[j].real();
                basis_axpy_sub_tiled(&v_basis, n, j + 1, &proj_buf[..=j], &mut w);
            }

            h_mat[j * m + j] = alpha_j;

            let w_euc = vec_norm2(&w);
            if !w_euc.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let beta_next = if w_euc == T::Real::ZERO {
                T::Real::ZERO
            } else {
                m_norm_checked(
                    m_op,
                    &w,
                    &mut mw,
                    sqrt_n,
                    &mut max_m_gain,
                    exec,
                    &mut op_buf,
                )?
            };

            let op_m_scale = proj_sq.sqrt().hypot(beta_next).max(T::Real::ONE);
            let invariant = beta_next <= eps * op_m_scale * T::Real::from_f64(16.0);

            if j + 1 < m {
                if invariant {
                    h_mat[(j + 1) * m + j] = T::Real::ZERO;
                    h_mat[j * m + (j + 1)] = T::Real::ZERO;

                    let (v_prefix, v_rest) = v_basis.split_at_mut((j + 1) * n);
                    let (mv_prefix, mv_rest) = mv_basis.split_at_mut((j + 1) * n);
                    let ok = generate_orthogonal_unit_m(
                        m_op,
                        v_prefix,
                        mv_prefix,
                        mv_norm_lo,
                        mv_norm_hi,
                        n,
                        j + 1,
                        &mut v_rest[..n],
                        &mut mv_rest[..n],
                        sqrt_n,
                        &mut max_m_gain,
                        &mut rng,
                        exec,
                        &mut op_buf,
                    )?;
                    if !ok {
                        active_m = j + 1;
                        beta_m = T::Real::ZERO;
                        break;
                    }
                    let qn = vec_norm2(&mv_basis[(j + 1) * n..(j + 2) * n]);
                    mv_norm_lo = mv_norm_lo.min(qn);
                    mv_norm_hi = mv_norm_hi.max(qn);
                } else {
                    h_mat[(j + 1) * m + j] = beta_next;
                    h_mat[j * m + (j + 1)] = beta_next;

                    scale_div_slice_real(&w, beta_next, &mut v_basis[(j + 1) * n..(j + 2) * n]);
                    scale_div_slice_real(&mw, beta_next, &mut mv_basis[(j + 1) * n..(j + 2) * n]);
                    let qn = vec_norm2(&mv_basis[(j + 1) * n..(j + 2) * n]);
                    mv_norm_lo = mv_norm_lo.min(qn);
                    mv_norm_hi = mv_norm_hi.max(qn);
                }
            } else if invariant {
                beta_m = T::Real::ZERO;
            } else {
                beta_m = beta_next;
                scale_div_slice_real(&w, beta_next, &mut v_basis[m * n..(m + 1) * n]);
                scale_div_slice_real(&mw, beta_next, &mut mv_basis[m * n..(m + 1) * n]);
            }
        }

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
        order.sort_by(|&a, &b| compare_real_which(ritz_vals[a], ritz_vals[b], krylov_which));

        let mut converged_count = 0usize;
        for &idx in order.iter().take(nev) {
            let last_comp = ritz_vecs[idx * active_m + (active_m - 1)];
            let est_res = (beta_m * last_comp).abs();
            let scale = if shift.is_some() {
                ritz_vals[idx].abs().max(T::Real::MIN_POSITIVE)
            } else {
                ritz_vals[idx].abs().max(h_norm)
            };
            if est_res <= options.tol * scale {
                converged_count += 1;
            }
        }

        let must_stop = active_m < m || m == n || restarts >= options.max_restarts;

        if converged_count == nev || must_stop {
            let out_count = nev.min(active_m);
            let mut evals = vec![T::Real::ZERO; out_count];
            let mut evecs = Mat::zeros(n, out_count);
            let mut res_norms = vec![T::Real::ZERO; out_count];
            let mut true_converged = 0usize;

            for (out_j, &idx) in order.iter().take(out_count).enumerate() {
                let mut col_vec = vec![T::ZERO; n];
                basis_axpy_add_real_tiled(
                    &v_basis,
                    n,
                    active_m,
                    &ritz_vecs[idx * active_m..(idx + 1) * active_m],
                    &mut col_vec,
                );

                let vn_m = m_norm_checked(
                    m_op,
                    &col_vec,
                    &mut mw,
                    sqrt_n,
                    &mut max_m_gain,
                    exec,
                    &mut op_buf,
                )?;
                if vn_m > T::Real::ZERO {
                    let inv = KernelScalar::div_fast(T::Real::ONE, vn_m);
                    if inv.is_finite() && inv > T::Real::MIN_POSITIVE {
                        for entry in &mut col_vec {
                            *entry = entry.scale(inv);
                        }
                        for entry in &mut mw {
                            *entry = entry.scale(inv);
                        }
                    } else {
                        let denom = T::from_real(vn_m);
                        for entry in &mut col_vec {
                            *entry = KernelScalar::div_fast(*entry, denom);
                        }
                        for entry in &mut mw {
                            *entry = KernelScalar::div_fast(*entry, denom);
                        }
                    }
                }

                for (r, &val) in col_vec.iter().enumerate() {
                    evecs[(r, out_j)] = val;
                }

                a_op.apply(
                    VectorView::from_slice(&col_vec),
                    VectorViewMut::from_slice(&mut w),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut op_buf),
                )?;

                let rq = dot_conj(&col_vec, &w)?.real();
                let lambda = if rq.is_finite() {
                    rq
                } else if let Some(sigma) = shift {
                    let mu = ritz_vals[idx];
                    if mu != T::Real::ZERO {
                        sigma + KernelScalar::div_fast(T::Real::ONE, mu)
                    } else {
                        T::Real::INFINITY
                    }
                } else {
                    ritz_vals[idx]
                };

                evals[out_j] = lambda;

                let aw_norm = vec_norm2(&w);
                let mw_norm = vec_norm2(&mw);
                let neg_lam = T::from_real(-lambda);
                for r in 0..n {
                    w[r] = Arithmetic::mul_add(neg_lam, mw[r], w[r]);
                }

                let true_res = vec_norm2(&w);
                res_norms[out_j] = true_res;
                let res_scale = (lambda.abs() * mw_norm).max(aw_norm).max(T::Real::ONE);
                if true_res.is_finite() && true_res <= options.tol * res_scale {
                    true_converged += 1;
                }
            }

            if shift.is_some() && options.which != EigenWhich::LargestMagnitude && out_count > 1 {
                let mut perm: Vec<usize> = (0..out_count).collect();
                perm.sort_by(|&a, &b| compare_real_which(evals[a], evals[b], options.which));

                let mut sorted_evals = Vec::with_capacity(out_count);
                let mut sorted_res = Vec::with_capacity(out_count);
                let mut sorted_evecs = Mat::zeros(n, out_count);

                for (new_c, &old_c) in perm.iter().enumerate() {
                    sorted_evals.push(evals[old_c]);
                    sorted_res.push(res_norms[old_c]);
                    for r in 0..n {
                        sorted_evecs[(r, new_c)] = evecs[(r, old_c)];
                    }
                }

                evals = sorted_evals;
                res_norms = sorted_res;
                evecs = sorted_evecs;
            }

            best_evals = evals;
            best_evecs = evecs;
            best_res = res_norms;
            best_converged = true_converged;

            if true_converged == nev || must_stop {
                return Ok(SymmetricEigenResult {
                    eigenvalues: best_evals,
                    eigenvectors: best_evecs,
                    residuals: best_res,
                    converged: best_converged,
                    restarts,
                });
            }
        }

        // Wu–Simon thick restart in the M-inner product: retain `k` Ritz pairs.
        let extra = ((m - nev) / 2).max(1);
        let k = (nev + extra).min(m - 1);

        v_scratch[..k * n].fill(T::ZERO);
        mv_scratch[..k * n].fill(T::ZERO);

        for (new_j, &idx) in order.iter().take(k).enumerate() {
            let v_dst = &mut v_scratch[new_j * n..(new_j + 1) * n];
            let mv_dst = &mut mv_scratch[new_j * n..(new_j + 1) * n];
            let coeffs = &ritz_vecs[idx * m..(idx + 1) * m];

            basis_axpy_add_real_tiled(&v_basis, n, m, coeffs, v_dst);
            basis_axpy_add_real_tiled(&mv_basis, n, m, coeffs, mv_dst);
        }

        v_basis[..k * n].copy_from_slice(&v_scratch[..k * n]);
        mv_basis[..k * n].copy_from_slice(&mv_scratch[..k * n]);

        mv_norm_lo = T::Real::INFINITY;
        mv_norm_hi = T::Real::ZERO;

        for c in 0..k {
            let qn = vec_norm2(&mv_basis[c * n..(c + 1) * n]);
            mv_norm_lo = mv_norm_lo.min(qn);
            mv_norm_hi = mv_norm_hi.max(qn);
        }

        if beta_m == T::Real::ZERO {
            let (v_prefix, v_rest) = v_basis.split_at_mut(k * n);
            let (mv_prefix, mv_rest) = mv_basis.split_at_mut(k * n);
            let ok = generate_orthogonal_unit_m(
                m_op,
                v_prefix,
                mv_prefix,
                mv_norm_lo,
                mv_norm_hi,
                n,
                k,
                &mut v_rest[..n],
                &mut mv_rest[..n],
                sqrt_n,
                &mut max_m_gain,
                &mut rng,
                exec,
                &mut op_buf,
            )?;
            if !ok {
                restarts += 1;
                break;
            }
            let qn = vec_norm2(&mv_basis[k * n..(k + 1) * n]);
            mv_norm_lo = mv_norm_lo.min(qn);
            mv_norm_hi = mv_norm_hi.max(qn);
        } else {
            let (v_left, v_right) = v_basis.split_at_mut(m * n);
            v_left[k * n..(k + 1) * n].copy_from_slice(&v_right[..n]);

            let (mv_left, mv_right) = mv_basis.split_at_mut(m * n);
            mv_left[k * n..(k + 1) * n].copy_from_slice(&mv_right[..n]);

            let qn = vec_norm2(&mv_basis[k * n..(k + 1) * n]);
            mv_norm_lo = mv_norm_lo.min(qn);
            mv_norm_hi = mv_norm_hi.max(qn);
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

type GeneralizedResidualNorms<R> = (R, R, R);

/// Compute `(||A x - λ B x||_2, ||A x||_2, ||B x||_2)` for a complex Ritz vector `x` against
/// matrix pencil `(a_op, b_op)` over scalar type `T`.
fn true_complex_generalized_residual<T, A, B>(
    a_op: &A,
    b_op: &B,
    x: &[Complex<T::Real>],
    lambda: Complex<T::Real>,
    exec: Executor<'_>,
    op_buf: &mut MemBuffer,
) -> Result<GeneralizedResidualNorms<T::Real>, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
    B: LinOp<T> + ?Sized,
{
    let n = x.len();

    if T::IS_REAL {
        let x_re: Vec<T> = x.iter().map(|z| T::from_real(z.re)).collect();
        let x_im: Vec<T> = x.iter().map(|z| T::from_real(z.im)).collect();
        let mut ax_re = vec![T::ZERO; n];
        let mut ax_im = vec![T::ZERO; n];
        let mut bx_re = vec![T::ZERO; n];
        let mut bx_im = vec![T::ZERO; n];

        a_op.apply(
            VectorView::from_slice(&x_re),
            VectorViewMut::from_slice(&mut ax_re),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;
        a_op.apply(
            VectorView::from_slice(&x_im),
            VectorViewMut::from_slice(&mut ax_im),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;
        b_op.apply(
            VectorView::from_slice(&x_re),
            VectorViewMut::from_slice(&mut bx_re),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;
        b_op.apply(
            VectorView::from_slice(&x_im),
            VectorViewMut::from_slice(&mut bx_im),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;

        let mut ax_c = vec![Complex::<T::Real>::ZERO; n];
        let mut bx_c = vec![Complex::<T::Real>::ZERO; n];
        let mut res = vec![Complex::<T::Real>::ZERO; n];

        for i in 0..n {
            let ax = Complex::from_cartesian(ax_re[i].real(), ax_im[i].real());
            let bx = Complex::from_cartesian(bx_re[i].real(), bx_im[i].real());
            ax_c[i] = ax;
            bx_c[i] = bx;
            res[i] = Arithmetic::mul_add(-lambda, bx, ax);
        }

        Ok((vec_norm2(&res), vec_norm2(&ax_c), vec_norm2(&bx_c)))
    } else {
        let x_t: Vec<T> = x.iter().map(|z| T::from_real_imag(z.re, z.im)).collect();
        let mut ax_t = vec![T::ZERO; n];
        let mut bx_t = vec![T::ZERO; n];

        a_op.apply(
            VectorView::from_slice(&x_t),
            VectorViewMut::from_slice(&mut ax_t),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;
        b_op.apply(
            VectorView::from_slice(&x_t),
            VectorViewMut::from_slice(&mut bx_t),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;

        let ax_norm = vec_norm2(&ax_t);
        let bx_norm = vec_norm2(&bx_t);
        let lam_t = T::from_real_imag(lambda.re, lambda.im);

        for i in 0..n {
            ax_t[i] = Arithmetic::mul_add(-lam_t, bx_t[i], ax_t[i]);
        }

        Ok((vec_norm2(&ax_t), ax_norm, bx_norm))
    }
}

/// Compute `options.nev` eigenpairs of a general real or complex matrix pencil `A x = λ B x`
/// using Krylov–Schur implicitly restarted Arnoldi with full two-pass DGKS reorthogonalization.
///
/// The returned eigenvectors have unit Euclidean norm and `residuals[i] = ||A v_i - λ_i B v_i||_2`.
///
/// Two spectral modes are selected by `shift`:
/// - **Standard mode (`shift == None`)**: `a_op` applies `A`, `b_op` applies `B`, and `solve_op`
///   applies `B⁻¹`. The Krylov operator is `B⁻¹ A` and eigenpairs are selected directly by
///   `options.which`.
/// - **Shift-invert mode (`shift == Some(sigma)`)**: `a_op` applies `A`, `b_op` applies `B`, and
///   `solve_op` applies `(A - σ B)⁻¹`. The Krylov operator is `(A - σ B)⁻¹ B`, targeting interior
///   eigenvalues closest to `sigma` (largest `|μ|` during Krylov–Schur restarts, recovering
///   `λ = σ + 1 / μ`). When `options.which` is [`EigenWhich::LargestMagnitude`] (the default),
///   the returned eigenpairs are ordered closest-to-`sigma` first; otherwise they are ordered
///   according to `options.which`.
///
/// # Errors
/// Returns [`SolveError`] if any operator is non-square, empty, or dimension-mismatched, `shift`
/// is non-finite, `options` (`nev`, `ncv`, or `tol`) are invalid, `v0` has mismatched length, is
/// zero, or is non-finite, execution is cancelled, a non-finite projection is encountered, or an
/// operator application / projected Schur solve fails.
#[allow(clippy::too_many_arguments)]
pub fn implicitly_restarted_arnoldi_generalized<T, A, B, S>(
    a_op: &A,
    b_op: &B,
    solve_op: &S,
    shift: Option<T>,
    v0: Option<VectorView<'_, T>>,
    options: SparseEigenOptions<T::Real>,
    exec: Executor<'_>,
) -> Result<UnsymmetricEigenResult<T>, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
    B: LinOp<T> + ?Sized,
    S: LinOp<T> + ?Sized,
{
    exec.check_cancelled()?;
    let n = validate_generalized_ops(a_op, b_op, solve_op)?;

    if let Some(sigma) = shift
        && !sigma.is_finite()
    {
        return Err(SolveError::NonFinite);
    }

    let nev = options.nev;
    let m = options.validate_and_choose_ncv(n)?;
    let eps = T::Real::EPSILON;
    let krylov_which = if shift.is_some() {
        EigenWhich::LargestMagnitude
    } else {
        options.which
    };

    let mut rng = DetRng::new(0x4b9e_17c5_d238_a6f1);
    let mut v_basis = vec![T::ZERO; (m + 1) * n];
    let mut v_scratch = vec![T::ZERO; m * n];
    let mut w = vec![T::ZERO; n];
    let mut tmp = vec![T::ZERO; n];
    let mut proj_buf = vec![T::ZERO; m];
    let mut h_mat = vec![T::ZERO; m * m];
    let op_req = a_op
        .apply_scratch_req(exec)
        .or(b_op.apply_scratch_req(exec))
        .or(solve_op.apply_scratch_req(exec));
    let mut op_buf = MemBuffer::new(op_req);
    let dgks_eta = T::Real::from_f64(core::f64::consts::FRAC_1_SQRT_2);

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
            if shift.is_none() {
                a_op.apply(
                    VectorView::from_slice(vj),
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut op_buf),
                )?;
            } else {
                b_op.apply(
                    VectorView::from_slice(vj),
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut op_buf),
                )?;
            }

            solve_op.apply(
                VectorView::from_slice(&tmp),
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
            krylov_which,
            shift.is_some(),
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
                let mu = step.eigs[idx];
                let lambda = if let Some(sigma) = shift {
                    if mu.abs() > T::Real::ZERO {
                        to_complex(sigma) + KernelScalar::div_fast(Complex::ONE, mu)
                    } else {
                        Complex::from_cartesian(T::Real::INFINITY, T::Real::ZERO)
                    }
                } else {
                    mu
                };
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

                let (res, ax_norm, bx_norm) = true_complex_generalized_residual(
                    a_op,
                    b_op,
                    &vec_c,
                    lambda,
                    exec,
                    &mut op_buf,
                )?;
                out_res.push(res);

                let res_scale = (lambda.abs() * bx_norm).max(ax_norm).max(T::Real::ONE);
                if res.is_finite() && res <= options.tol * res_scale {
                    true_converged += 1;
                }
            }

            if shift.is_some() && options.which != EigenWhich::LargestMagnitude && out_count > 1 {
                let mut perm: Vec<usize> = (0..out_count).collect();
                perm.sort_by(|&a, &b| {
                    compare_complex_which(out_eigs[a], out_eigs[b], options.which)
                });

                let mut sorted_eigs = Vec::with_capacity(out_count);
                let mut sorted_res = Vec::with_capacity(out_count);
                let mut sorted_vecs = Mat::zeros(n, out_count);

                for (new_c, &old_c) in perm.iter().enumerate() {
                    sorted_eigs.push(out_eigs[old_c]);
                    sorted_res.push(out_res[old_c]);
                    for r in 0..n {
                        sorted_vecs[(r, new_c)] = out_vecs[(r, old_c)];
                    }
                }

                out_eigs = sorted_eigs;
                out_res = sorted_res;
                out_vecs = sorted_vecs;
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
            shift.is_some(),
            true,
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
