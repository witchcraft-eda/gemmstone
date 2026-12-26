//! Continuous- and discrete-time Algebraic Riccati Equation (`CARE` and `DARE`) solvers using
//! Van Dooren's `(2n + m) × (2n + m)` extended deflating-subspace pencil method over [`Qr`] and
//! [`GeneralizedSchur`] (`QZ`), supporting `f32`, `f64`, `Complex<f32>`, and `Complex<f64>`.
//!
//! - [`solve_care`]: solves `Aᴴ X + X A − X B R⁻¹ Bᴴ X + Q = 0` for the stabilizing Hermitian
//!   solution (`Re(λ(A − B K)) < 0`) with optional Newton–Kleinman Lyapunov polishing.
//! - [`solve_dare`]: solves `Aᴴ X A − X − Aᴴ X B (R + Bᴴ X B)⁻¹ Bᴴ X A + Q = 0` for the
//!   stabilizing Hermitian solution (`|λ(A − B K)| < 1`) without inverting `A` (supports singular
//!   `A`), with optional Newton–Hewer Stein polishing.
#![forbid(unsafe_code)]

use crate::error::{ConjTrans, SolveError};
use crate::lu::Lu;
use crate::mat::Mat;
use crate::qr::Qr;
use crate::spectral::qz::{GeneralizedSchur, QzOptions};
use crate::spectral::schur::Schur;
use crate::spectral::sylvester::{schur_blocks, solve_lyapunov, solve_small_complete_pivot};
use gemmstone_core::{
    Arithmetic, Complex, Elementary, Executor, Float, KernelReal, KernelScalar, Magnitude,
    MatrixView, MemBuffer, MemStack, One, Zero,
};
use gemmstone_kernels::{Accum, Conj, gemm, gemm_conj, gemm_scratch_req};

/// Compute the continuous-time Algebraic Riccati Equation residual matrix
/// `R_care(X) = Aᴴ X + X A − X B R⁻¹ Bᴴ X + Q`.
///
/// # Errors
/// Returns [`SolveError::NonSquare`] if `a` or `r` is not square,
/// [`SolveError::DimensionMismatch`] if `b`, `q`, or `x` has incompatible dimensions,
/// [`SolveError::NonFinite`] if any input contains non-finite entries,
/// [`SolveError::Numeric`] (`Singular`) if `r` is singular (`m > 0`), or [`SolveError::OutOfRange`]
/// if intermediate arithmetic overflows.
pub fn care_residual<T: KernelScalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    q: MatrixView<'_, T>,
    r: MatrixView<'_, T>,
    x: MatrixView<'_, T>,
) -> Result<Mat<T>, SolveError> {
    let (n, m) = validate_riccati_inputs(a, b, q, r)?;

    if x.shape() != (n, n) {
        return Err(SolveError::DimensionMismatch {
            expected: (n, n),
            actual: x.shape(),
        });
    }

    crate::owned::check_finite(x)?;

    if n == 0 {
        if m > 0 {
            let _ = Lu::new(r)?;
        }
        return Ok(Mat::try_zeros(0, 0)?);
    }

    let lu_r = if m > 0 { Some(Lu::new(r)?) } else { None };
    care_residual_with_lu(a, b, q, x, lu_r.as_ref())
}

/// Compute the discrete-time Algebraic Riccati Equation residual matrix
/// `R_dare(X) = Aᴴ X A − X − Aᴴ X B (R + Bᴴ X B)⁻¹ Bᴴ X A + Q`.
///
/// # Errors
/// Returns [`SolveError::NonSquare`] if `a` or `r` is not square,
/// [`SolveError::DimensionMismatch`] if `b`, `q`, or `x` has incompatible dimensions,
/// [`SolveError::NonFinite`] if any input contains non-finite entries,
/// [`SolveError::Numeric`] (`Singular`) if `R + Bᴴ X B` is singular (`m > 0`), or
/// [`SolveError::OutOfRange`] if intermediate arithmetic overflows.
pub fn dare_residual<T: KernelScalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    q: MatrixView<'_, T>,
    r: MatrixView<'_, T>,
    x: MatrixView<'_, T>,
) -> Result<Mat<T>, SolveError> {
    let (n, m) = validate_riccati_inputs(a, b, q, r)?;

    if x.shape() != (n, n) {
        return Err(SolveError::DimensionMismatch {
            expected: (n, n),
            actual: x.shape(),
        });
    }

    crate::owned::check_finite(x)?;

    if n == 0 {
        return Ok(Mat::try_zeros(0, 0)?);
    }

    let (res, _) = dare_residual_and_gain(a, b, q, r, x, m)?;
    Ok(res)
}

/// Solve the continuous-time Algebraic Riccati Equation (`CARE`)
///
/// `Aᴴ X + X A − X B R⁻¹ Bᴴ X + Q = 0`
///
/// for the unique stabilizing Hermitian solution `X` (such that all eigenvalues of
/// `A − B R⁻¹ Bᴴ X` lie in the open left half-plane `Re(λ) < 0`) using Van Dooren's extended
/// Hamiltonian pencil, QR compression, balanced [`GeneralizedSchur`] (`QZ`) deflating-subspace
/// reordering, and optional Newton–Kleinman Lyapunov polishing.
///
/// # Errors
/// Returns [`SolveError::NonSquare`] if `a` or `r` is not square,
/// [`SolveError::DimensionMismatch`] if `b` or `q` has incompatible dimensions,
/// [`SolveError::NonFinite`] if any input contains non-finite entries,
/// [`SolveError::Numeric`] (`Singular`) if `r` is singular or the deflating-subspace basis `X₁`
/// is singular, [`SolveError::ConvergenceFailure`] if the Hamiltonian pencil does not admit an
/// `n`-dimensional stable deflating subspace or QZ/reordering fails to converge, or
/// [`SolveError::OutOfRange`] if intermediate scaling overflows.
pub fn solve_care<T: KernelScalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    q: MatrixView<'_, T>,
    r: MatrixView<'_, T>,
) -> Result<Mat<T>, SolveError> {
    let (n, m) = validate_riccati_inputs(a, b, q, r)?;

    let lu_r = if m > 0 { Some(Lu::new(r)?) } else { None };

    if n == 0 {
        return Ok(Mat::try_zeros(0, 0)?);
    }

    let (exp_rho, exp_sigma) = choose_riccati_scaling(b, q, r);
    let rho = pow2_exact::<T::Real>(exp_rho);
    let inv_rho = pow2_exact::<T::Real>(-exp_rho);
    let sigma = pow2_exact::<T::Real>(exp_sigma);
    let rho_sigma2 = pow2_exact::<T::Real>(exp_rho + 2 * exp_sigma);

    // Build Van Dooren's `(2n + m) × 2n` left blocks of the extended Hamiltonian pencil:
    // `M = [[A, 0, B], [-Q, -Aᴴ, 0], [0, Bᴴ, R]]`, `N = [[I, 0, 0], [0, I, 0], [0, 0, 0]]`.
    let p_dim = 2 * n + m;
    let mut m_left = Mat::<T>::try_zeros(p_dim, 2 * n)?;
    let mut n_left = Mat::<T>::try_zeros(p_dim, 2 * n)?;

    for j in 0..n {
        for i in 0..n {
            m_left[(i, j)] = a[(i, j)];
            m_left[(n + i, j)] = -q[(i, j)].scale(rho);
            m_left[(n + i, n + j)] = -a[(j, i)].conj();
        }
        n_left[(j, j)] = T::ONE;
        n_left[(n + j, n + j)] = T::ONE;
    }

    for j in 0..m {
        for i in 0..n {
            m_left[(2 * n + j, n + i)] = b[(i, j)].conj().scale(sigma);
        }
    }

    let (m_tilde, n_tilde) =
        compress_extended_pencil(n, m, b, r, sigma, rho_sigma2, &mut m_left, &mut n_left)?;

    let mut x =
        solve_pencil_deflating_subspace(m_tilde.view(), n_tilde.view(), n, |alpha, beta| {
            beta > T::Real::ZERO && alpha.re < T::Real::ZERO
        })?;

    if exp_rho != 0 {
        for j in 0..n {
            for i in 0..n {
                let scaled = x[(i, j)].scale(inv_rho);
                if !scaled.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                x[(i, j)] = scaled;
            }
        }
    }

    // Optional Newton–Kleinman Lyapunov polish when residual exceeds `10 * eps * scale`.
    polish_care_newton_kleinman(a, b, q, lu_r.as_ref(), &mut x)?;

    Ok(x)
}

/// Solve the discrete-time Algebraic Riccati Equation (`DARE`)
///
/// `Aᴴ X A − X − Aᴴ X B (R + Bᴴ X B)⁻¹ Bᴴ X A + Q = 0`
///
/// for the unique stabilizing Hermitian solution `X` (such that all eigenvalues of
/// `A − B (R + Bᴴ X B)⁻¹ Bᴴ X A` lie strictly inside the unit disk `|λ| < 1`) using Van Dooren's
/// extended symplectic pencil, QR compression, balanced [`GeneralizedSchur`] (`QZ`)
/// deflating-subspace reordering, and optional Newton–Hewer Stein polishing.
///
/// Does not invert `A` and handles singular state-transition matrices (`det(A) == 0`).
///
/// # Errors
/// Returns [`SolveError::NonSquare`] if `a` or `r` is not square,
/// [`SolveError::DimensionMismatch`] if `b` or `q` has incompatible dimensions,
/// [`SolveError::NonFinite`] if any input contains non-finite entries,
/// [`SolveError::Numeric`] (`Singular` or `RankDeficient`) if `[B; 0; R]` is rank-deficient,
/// `R + Bᴴ X B` is singular, or the deflating-subspace basis `X₁` is singular,
/// [`SolveError::ConvergenceFailure`] if the symplectic pencil does not admit an `n`-dimensional
/// stable deflating subspace or QZ/reordering fails to converge, or [`SolveError::OutOfRange`] if
/// intermediate scaling overflows.
pub fn solve_dare<T: KernelScalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    q: MatrixView<'_, T>,
    r: MatrixView<'_, T>,
) -> Result<Mat<T>, SolveError> {
    let (n, m) = validate_riccati_inputs(a, b, q, r)?;

    if n == 0 {
        return Ok(Mat::try_zeros(0, 0)?);
    }

    let (exp_rho, exp_sigma) = choose_riccati_scaling(b, q, r);
    let rho = pow2_exact::<T::Real>(exp_rho);
    let inv_rho = pow2_exact::<T::Real>(-exp_rho);
    let sigma = pow2_exact::<T::Real>(exp_sigma);
    let rho_sigma2 = pow2_exact::<T::Real>(exp_rho + 2 * exp_sigma);

    // Build Van Dooren's `(2n + m) × 2n` left blocks of the extended symplectic pencil:
    // `M = [[A, 0, B], [-Q, I, 0], [0, 0, R]]`, `N = [[I, 0, 0], [0, Aᴴ, 0], [0, -Bᴴ, 0]]`.
    let p_dim = 2 * n + m;
    let mut m_left = Mat::<T>::try_zeros(p_dim, 2 * n)?;
    let mut n_left = Mat::<T>::try_zeros(p_dim, 2 * n)?;

    for j in 0..n {
        for i in 0..n {
            m_left[(i, j)] = a[(i, j)];
            m_left[(n + i, j)] = -q[(i, j)].scale(rho);
            n_left[(n + i, n + j)] = a[(j, i)].conj();
        }
        m_left[(n + j, n + j)] = T::ONE;
        n_left[(j, j)] = T::ONE;
    }

    for j in 0..m {
        for i in 0..n {
            n_left[(2 * n + j, n + i)] = -b[(i, j)].conj().scale(sigma);
        }
    }

    let (m_tilde, n_tilde) =
        compress_extended_pencil(n, m, b, r, sigma, rho_sigma2, &mut m_left, &mut n_left)?;

    let mut x =
        solve_pencil_deflating_subspace(m_tilde.view(), n_tilde.view(), n, |alpha, beta| {
            beta > T::Real::ZERO && alpha.abs() < beta
        })?;

    if exp_rho != 0 {
        for j in 0..n {
            for i in 0..n {
                let scaled = x[(i, j)].scale(inv_rho);
                if !scaled.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                x[(i, j)] = scaled;
            }
        }
    }

    // Validate `R + Bᴴ X B` invertibility and run optional Newton–Hewer Stein polish when residual
    // exceeds `10 * eps * scale`.
    polish_dare_newton_hewer(a, b, q, r, m, &mut x)?;

    Ok(x)
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn validate_riccati_inputs<T: KernelScalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    q: MatrixView<'_, T>,
    r: MatrixView<'_, T>,
) -> Result<(usize, usize), SolveError> {
    if a.nrows() != a.ncols() || r.nrows() != r.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();
    let m = r.nrows();

    if q.shape() != (n, n) {
        return Err(SolveError::DimensionMismatch {
            expected: (n, n),
            actual: q.shape(),
        });
    }

    if b.shape() != (n, m) {
        return Err(SolveError::DimensionMismatch {
            expected: (n, m),
            actual: b.shape(),
        });
    }

    crate::owned::check_finite(a)?;
    crate::owned::check_finite(b)?;
    crate::owned::check_finite(q)?;
    crate::owned::check_finite(r)?;

    Ok((n, m))
}

#[inline]
fn pow2_exact<R: KernelReal>(exp: i32) -> R {
    let clamped = if R::IS_F32 {
        exp.clamp(-126, 127)
    } else {
        exp.clamp(-1022, 1023)
    };
    R::from_f64(f64::from_bits(((clamped + 1023) as u64) << 52))
}

fn mat_view_norm_max<T: KernelScalar>(mat: MatrixView<'_, T>) -> f64 {
    let mut max_v = 0.0_f64;

    for j in 0..mat.ncols() {
        for i in 0..mat.nrows() {
            let v = mat[(i, j)].abs().to_f64();
            if v > max_v {
                max_v = v;
            }
        }
    }

    max_v
}

/// Choose exact power-of-two scaling exponents `(exp_rho, exp_sigma)` such that
/// `Q_tilde = 2^{exp_rho} Q`, `B_tilde = 2^{exp_sigma} B`, and
/// `R_tilde = 2^{exp_rho + 2*exp_sigma} R` have balanced norms before QR compression of
/// `[B_tilde; 0; R_tilde]`, introducing zero mantissa rounding error.
fn choose_riccati_scaling<T: KernelScalar>(
    b: MatrixView<'_, T>,
    q: MatrixView<'_, T>,
    r: MatrixView<'_, T>,
) -> (i32, i32) {
    let nb = mat_view_norm_max(b);
    let nq = mat_view_norm_max(q);
    let nr = mat_view_norm_max(r);

    if nb == 0.0 || nr == 0.0 || !nb.is_finite() || !nr.is_finite() {
        return (0, 0);
    }

    let safe_lim = if T::Real::IS_F32 { 40_i32 } else { 300_i32 };
    let eb = <f64 as Elementary>::log2(nb);
    let er = <f64 as Elementary>::log2(nr);

    if nq == 0.0 || !nq.is_finite() {
        let exp_sigma = <f64 as Float>::round(eb - er) as i32;
        let clamped_sigma = exp_sigma.clamp(-safe_lim / 2, safe_lim / 2);
        return (0, clamped_sigma);
    }

    let eq = <f64 as Elementary>::log2(nq);
    let raw_rho = <f64 as Float>::round(eb - 0.5 * (eq + er)) as i32;
    let raw_sigma = <f64 as Float>::round(0.5 * (eq - er)) as i32;

    let exp_rho = raw_rho.clamp(-safe_lim, safe_lim);
    let exp_sigma = raw_sigma.clamp(-safe_lim / 2, safe_lim / 2);

    // Ensure none of the scaled blocks approach overflow or underflow.
    let eq_s = eq + f64::from(exp_rho);
    let eb_s = eb + f64::from(exp_sigma);
    let er_s = er + f64::from(exp_rho + 2 * exp_sigma);
    let lim_f = f64::from(safe_lim);

    if eq_s.abs() > lim_f || eb_s.abs() > lim_f || er_s.abs() > lim_f {
        (0, 0)
    } else {
        (exp_rho, exp_sigma)
    }
}

/// Compress out the last `m` columns `[B_tilde; 0; R_tilde]` of the `(2n + m) × (2n + m)` extended
/// pencil via full Householder [`Qr`], returning the `2n × 2n` compressed pencil `(M_tilde, N_tilde)`.
#[allow(clippy::too_many_arguments)]
fn compress_extended_pencil<T: KernelScalar>(
    n: usize,
    m: usize,
    b: MatrixView<'_, T>,
    r: MatrixView<'_, T>,
    sigma: T::Real,
    rho_sigma2: T::Real,
    m_left: &mut Mat<T>,
    n_left: &mut Mat<T>,
) -> Result<(Mat<T>, Mat<T>), SolveError> {
    if m == 0 {
        let m_tilde = Mat::try_from_view(m_left.view())?;
        let n_tilde = Mat::try_from_view(n_left.view())?;
        return Ok((m_tilde, n_tilde));
    }

    let p_dim = 2 * n + m;
    let mut c_col = Mat::<T>::try_zeros(p_dim, m)?;

    for j in 0..m {
        for i in 0..n {
            c_col[(i, j)] = b[(i, j)].scale(sigma);
        }
        for i in 0..m {
            c_col[(2 * n + i, j)] = r[(i, j)].scale(rho_sigma2);
        }
    }

    let qr = Qr::new(c_col.view())?;
    let factors = qr.factors();
    let c_max = mat_view_norm_max(c_col.view());
    let rank_tol = T::Real::EPSILON.to_f64() * (p_dim as f64) * c_max;

    for j in 0..m {
        let diag_abs = factors[(j, j)].abs().to_f64();
        if diag_abs == 0.0 || diag_abs <= rank_tol {
            return Err(SolveError::singular(j));
        }
    }

    let req = Qr::<T>::solve_scratch_req(p_dim, m, 2 * n, Executor::Seq);
    let mut buf = MemBuffer::new(req);

    qr.apply_q_conj_trans_in_place(m_left.view_mut(), Executor::Seq, MemStack::new(&mut buf))?;
    qr.apply_q_conj_trans_in_place(n_left.view_mut(), Executor::Seq, MemStack::new(&mut buf))?;

    let m_tilde = Mat::try_from_view(m_left.view().slice(m..p_dim, 0..(2 * n))?)?;
    let n_tilde = Mat::try_from_view(n_left.view().slice(m..p_dim, 0..(2 * n))?)?;

    Ok((m_tilde, n_tilde))
}

/// Extract the Hermitian matrix `X` from the leading `n`-dimensional deflating subspace
/// `[X₁; X₂] = D_c Z[:, 0..n]` of the `2n × 2n` compressed pencil `(M_tilde, N_tilde)`.
fn solve_pencil_deflating_subspace<T: KernelScalar>(
    m_tilde: MatrixView<'_, T>,
    n_tilde: MatrixView<'_, T>,
    n: usize,
    mut select: impl FnMut(Complex<T::Real>, T::Real) -> bool,
) -> Result<Mat<T>, SolveError> {
    let qz_balanced =
        GeneralizedSchur::new_with_options(m_tilde, n_tilde, QzOptions::default().balance(true))?;

    let (qz_ord, selected) = match qz_balanced.reorder(&mut select) {
        Ok(res) if res.1 == n => res,
        _ => {
            let qz_unbal = GeneralizedSchur::new_with_options(
                m_tilde,
                n_tilde,
                QzOptions::default().balance(false),
            )?;
            qz_unbal.reorder(&mut select)?
        }
    };

    if selected != n {
        return Err(SolveError::ConvergenceFailure);
    }

    let z = qz_ord.z();
    let balance = qz_ord.balance();
    let mut x1 = Mat::<T>::try_zeros(n, n)?;
    let mut x2 = Mat::<T>::try_zeros(n, n)?;

    for j in 0..n {
        for i in 0..n {
            let mut v1 = z[(i, j)];
            let mut v2 = z[(n + i, j)];

            if let Some(bal) = balance {
                v1 = v1.scale(bal.col_scale(i));
                v2 = v2.scale(bal.col_scale(n + i));
            }

            if !v1.is_finite() || !v2.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            x1[(i, j)] = v1;
            x2[(i, j)] = v2;
        }
    }

    // Solve `X X₁ = X₂` via its adjoint `X₁ᴴ Y = X₂ᴴ`, where `Y = Xᴴ`.
    let lu_x1 = Lu::new(x1.view())?;
    let mut x2_h = Mat::<T>::try_zeros(n, n)?;

    for j in 0..n {
        for i in 0..n {
            x2_h[(i, j)] = x2[(j, i)].conj();
        }
    }

    let y = lu_x1.solve_trans(ConjTrans::ConjTrans, x2_h.view())?;

    // Symmetrize `X = 0.5 * (Yᴴ + Y)` so `X = Xᴴ` exactly.
    let half = T::Real::from_f64(0.5);
    let mut x = Mat::<T>::try_zeros(n, n)?;

    for i in 0..n {
        let diag_re = y[(i, i)].real();
        if !diag_re.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        x[(i, i)] = T::from_real(diag_re);

        for j in (i + 1)..n {
            let v = (y[(j, i)].conj() + y[(i, j)]).scale(half);
            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            x[(i, j)] = v;
            x[(j, i)] = v.conj();
        }
    }

    Ok(x)
}

fn care_residual_with_lu<T: KernelScalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    q: MatrixView<'_, T>,
    x: MatrixView<'_, T>,
    lu_r: Option<&Lu<T>>,
) -> Result<Mat<T>, SolveError> {
    let n = a.nrows();
    let m = b.ncols();
    let mut res = Mat::<T>::try_from_view(q)?;

    let req = gemm_scratch_req::<T>(n, n, n, Executor::Seq)
        .or(gemm_scratch_req::<T>(m, n, n, Executor::Seq))
        .or(gemm_scratch_req::<T>(n, m, n, Executor::Seq));
    let mut buf = MemBuffer::new(req);
    let stack = MemStack::new(&mut buf);

    // `res += Aᴴ * X`
    gemm_conj(
        a.transpose(),
        Conj::Yes,
        x,
        Conj::No,
        res.view_mut(),
        Accum::Add,
        T::ONE,
        Executor::Seq,
        stack,
    )?;

    // `res += X * A`
    gemm(
        x,
        a,
        res.view_mut(),
        Accum::Add,
        T::ONE,
        Executor::Seq,
        stack,
    )?;

    if let Some(lu) = lu_r {
        // `bh_x = Bᴴ * X` (`m × n`), `k = R⁻¹ Bᴴ X` (`m × n`), `x_b = X * B` (`n × m`).
        let mut bh_x = Mat::<T>::try_zeros(m, n)?;
        gemm_conj(
            b.transpose(),
            Conj::Yes,
            x,
            Conj::No,
            bh_x.view_mut(),
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            stack,
        )?;

        let k = lu.solve(bh_x.view())?;

        let mut x_b = Mat::<T>::try_zeros(n, m)?;
        gemm(
            x,
            b,
            x_b.view_mut(),
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            stack,
        )?;

        // `res -= (X B) * (R⁻¹ Bᴴ X)`
        gemm(
            x_b.view(),
            k.view(),
            res.view_mut(),
            Accum::Add,
            -T::ONE,
            Executor::Seq,
            stack,
        )?;
    }

    for &val in res.view().iter() {
        if !val.is_finite() {
            return Err(SolveError::OutOfRange);
        }
    }

    Ok(res)
}

fn polish_care_newton_kleinman<T: KernelScalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    q: MatrixView<'_, T>,
    lu_r: Option<&Lu<T>>,
    x: &mut Mat<T>,
) -> Result<(), SolveError> {
    let n = a.nrows();
    let m = b.ncols();

    let mut res = care_residual_with_lu(a, b, q, x.view(), lu_r)?;
    let mut res_norm = res.norm_frobenius().to_f64();

    let norm_a = Mat::try_from_view(a)?.norm_frobenius().to_f64();
    let norm_q = Mat::try_from_view(q)?.norm_frobenius().to_f64();
    let norm_x = x.norm_frobenius().to_f64();
    let scale = (2.0 * norm_a * norm_x + norm_q).max(1.0);
    let threshold = 10.0 * T::Real::EPSILON.to_f64() * scale;

    if res_norm <= threshold {
        return Ok(());
    }

    let req = gemm_scratch_req::<T>(m, n, n, Executor::Seq).or(gemm_scratch_req::<T>(
        n,
        m,
        n,
        Executor::Seq,
    ));
    let mut buf = MemBuffer::new(req);

    for _ in 0..2 {
        // Form closed-loop `A_cl = A - B * (R⁻¹ Bᴴ X)` and solve
        // `A_clᴴ ΔX + ΔX A_cl = -res`.
        let mut a_cl = Mat::try_from_view(a)?;

        if let Some(lu) = lu_r {
            let stack = MemStack::new(&mut buf);
            let mut bh_x = Mat::<T>::try_zeros(m, n)?;
            gemm_conj(
                b.transpose(),
                Conj::Yes,
                x.view(),
                Conj::No,
                bh_x.view_mut(),
                Accum::Replace,
                T::ONE,
                Executor::Seq,
                stack,
            )?;

            let k = match lu.solve(bh_x.view()) {
                Ok(k) => k,
                Err(_) => break,
            };

            gemm(
                b,
                k.view(),
                a_cl.view_mut(),
                Accum::Add,
                -T::ONE,
                Executor::Seq,
                stack,
            )?;
        }

        let a_cl_h = Mat::try_from_fn(n, n, |i, j| a_cl[(j, i)].conj())?;
        let neg_res = Mat::try_from_fn(n, n, |i, j| -res[(i, j)])?;

        let delta = match solve_lyapunov(a_cl_h.view(), neg_res.view()) {
            Ok(d) => d,
            Err(_) => break,
        };

        let cand = hermitian_sum(x, &delta)?;
        let cand_res = match care_residual_with_lu(a, b, q, cand.view(), lu_r) {
            Ok(r_mat) => r_mat,
            Err(_) => break,
        };
        let cand_norm = cand_res.norm_frobenius().to_f64();

        if cand_norm < res_norm {
            *x = cand;
            res = cand_res;
            res_norm = cand_norm;
            if res_norm <= threshold {
                break;
            }
        } else {
            break;
        }
    }

    Ok(())
}

fn dare_residual_and_gain<T: KernelScalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    q: MatrixView<'_, T>,
    r: MatrixView<'_, T>,
    x: MatrixView<'_, T>,
    m: usize,
) -> Result<(Mat<T>, Option<Mat<T>>), SolveError> {
    let n = a.nrows();
    let req = gemm_scratch_req::<T>(n, n, n, Executor::Seq)
        .or(gemm_scratch_req::<T>(n, n, m, Executor::Seq))
        .or(gemm_scratch_req::<T>(m, n, m, Executor::Seq))
        .or(gemm_scratch_req::<T>(m, n, n, Executor::Seq))
        .or(gemm_scratch_req::<T>(n, m, n, Executor::Seq));
    let mut buf = MemBuffer::new(req);
    let stack = MemStack::new(&mut buf);

    // `x_a = X * A` (`n × n`)
    let mut x_a = Mat::<T>::try_zeros(n, n)?;
    gemm(
        x,
        a,
        x_a.view_mut(),
        Accum::Replace,
        T::ONE,
        Executor::Seq,
        stack,
    )?;

    // `res = Q - X + Aᴴ * (X A)`
    let mut res = Mat::try_from_fn(n, n, |i, j| q[(i, j)] - x[(i, j)])?;
    gemm_conj(
        a.transpose(),
        Conj::Yes,
        x_a.view(),
        Conj::No,
        res.view_mut(),
        Accum::Add,
        T::ONE,
        Executor::Seq,
        stack,
    )?;

    let gain = if m > 0 {
        let mut x_b = Mat::<T>::try_zeros(n, m)?;
        gemm(
            x,
            b,
            x_b.view_mut(),
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            stack,
        )?;

        // `g = R + Bᴴ (X B)` (`m × m`)
        let mut g = Mat::<T>::try_from_view(r)?;
        gemm_conj(
            b.transpose(),
            Conj::Yes,
            x_b.view(),
            Conj::No,
            g.view_mut(),
            Accum::Add,
            T::ONE,
            Executor::Seq,
            stack,
        )?;

        let lu_g = Lu::new(g.view())?;

        // `bh_xa = Bᴴ (X A)` (`m × n`), `k = (R + Bᴴ X B)⁻¹ Bᴴ X A` (`m × n`)
        let mut bh_xa = Mat::<T>::try_zeros(m, n)?;
        gemm_conj(
            b.transpose(),
            Conj::Yes,
            x_a.view(),
            Conj::No,
            bh_xa.view_mut(),
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            stack,
        )?;

        let k = lu_g.solve(bh_xa.view())?;

        // `ah_xb = Aᴴ (X B)` (`n × m`), `res -= ah_xb * k`
        let mut ah_xb = Mat::<T>::try_zeros(n, m)?;
        gemm_conj(
            a.transpose(),
            Conj::Yes,
            x_b.view(),
            Conj::No,
            ah_xb.view_mut(),
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            stack,
        )?;

        gemm(
            ah_xb.view(),
            k.view(),
            res.view_mut(),
            Accum::Add,
            -T::ONE,
            Executor::Seq,
            stack,
        )?;

        Some(k)
    } else {
        None
    };

    for &val in res.view().iter() {
        if !val.is_finite() {
            return Err(SolveError::OutOfRange);
        }
    }

    Ok((res, gain))
}

fn polish_dare_newton_hewer<T: KernelScalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    q: MatrixView<'_, T>,
    r: MatrixView<'_, T>,
    m: usize,
    x: &mut Mat<T>,
) -> Result<(), SolveError> {
    let n = a.nrows();

    let (mut res, mut gain) = dare_residual_and_gain(a, b, q, r, x.view(), m)?;
    let mut res_norm = res.norm_frobenius().to_f64();

    let norm_a = Mat::try_from_view(a)?.norm_frobenius().to_f64();
    let norm_q = Mat::try_from_view(q)?.norm_frobenius().to_f64();
    let norm_x = x.norm_frobenius().to_f64();
    let scale = ((norm_a * norm_a + 1.0) * norm_x + norm_q).max(1.0);
    let threshold = 10.0 * T::Real::EPSILON.to_f64() * scale;

    if res_norm <= threshold {
        return Ok(());
    }

    let req = gemm_scratch_req::<T>(n, m, n, Executor::Seq);
    let mut buf = MemBuffer::new(req);

    for _ in 0..2 {
        // Closed-loop `A_cl = A - B * K`, solve discrete Lyapunov `A_clᴴ ΔX A_cl - ΔX = -res`.
        let mut a_cl = Mat::try_from_view(a)?;

        if let Some(ref k) = gain {
            let stack = MemStack::new(&mut buf);
            gemm(
                b,
                k.view(),
                a_cl.view_mut(),
                Accum::Add,
                -T::ONE,
                Executor::Seq,
                stack,
            )?;
        }

        let neg_res = Mat::try_from_fn(n, n, |i, j| -res[(i, j)])?;
        let delta = match solve_discrete_lyapunov(a_cl.view(), neg_res.view()) {
            Ok(d) => d,
            Err(_) => break,
        };

        let cand = hermitian_sum(x, &delta)?;
        let (cand_res, cand_gain) = match dare_residual_and_gain(a, b, q, r, cand.view(), m) {
            Ok(pair) => pair,
            Err(_) => break,
        };
        let cand_norm = cand_res.norm_frobenius().to_f64();

        if cand_norm < res_norm {
            *x = cand;
            res = cand_res;
            gain = cand_gain;
            res_norm = cand_norm;
            if res_norm <= threshold {
                break;
            }
        } else {
            break;
        }
    }

    Ok(())
}

/// Solve the discrete-time Lyapunov (Stein) equation `Aᴴ X A − X = C` using a single [`Schur`]
/// decomposition `A = U S Uᴴ` (Barraud / Bartels–Stewart).
fn solve_discrete_lyapunov<T: KernelScalar>(
    a: MatrixView<'_, T>,
    c: MatrixView<'_, T>,
) -> Result<Mat<T>, SolveError> {
    let n = a.nrows();
    if n == 0 {
        return Ok(Mat::try_zeros(0, 0)?);
    }

    let schur = Schur::new(a)?;
    let u = Mat::try_from_view(schur.q())?;
    let s = schur.t();

    // Transform RHS: `F = Uᴴ C U`.
    let c_mat = Mat::try_from_view(c)?;
    let f = &(u.adjoint() * &c_mat) * &u;

    let blocks = schur_blocks(s);
    let scale = Mat::try_from_view(s)?.norm_max();
    let tol = (T::Real::EPSILON * T::Real::from_usize(n.max(1) * 16).unwrap_or(T::Real::ONE))
        * (scale * scale).max(T::Real::ONE);

    let mut y = Mat::<T>::try_zeros(n, n)?;
    let mut ys = Mat::<T>::try_zeros(n, n)?;

    // Solve `Sᴴ Y S - Y = F`: column blocks `l` left-to-right, row blocks `k` top-to-bottom.
    for &(l_start, nl) in &blocks {
        for &(k_start, nk) in &blocks {
            // `w[p, q] = sum_{j < l_start} Y[k_start + p, j] * S[j, l_start + q]`
            let mut w = [[T::ZERO; 2]; 2];
            for q_off in 0..nl {
                for p_off in 0..nk {
                    let mut sum = T::ZERO;
                    for j in 0..l_start {
                        sum = Arithmetic::mul_add(
                            y[(k_start + p_off, j)],
                            s[(j, l_start + q_off)],
                            sum,
                        );
                    }
                    w[p_off][q_off] = sum;
                }
            }

            let mut rhs = [T::ZERO; 4];
            for q_off in 0..nl {
                for p_off in 0..nk {
                    let mut val = f[(k_start + p_off, l_start + q_off)];

                    for i in 0..k_start {
                        val = Arithmetic::mul_add(
                            -s[(i, k_start + p_off)].conj(),
                            ys[(i, l_start + q_off)],
                            val,
                        );
                    }

                    for a_off in 0..nk {
                        val = Arithmetic::mul_add(
                            -s[(k_start + a_off, k_start + p_off)].conj(),
                            w[a_off][q_off],
                            val,
                        );
                    }

                    rhs[q_off * nk + p_off] = val;
                }
            }

            let d = nk * nl;
            let mut sys = [[T::ZERO; 4]; 4];

            for q_off in 0..nl {
                for p_off in 0..nk {
                    let row_idx = q_off * nk + p_off;
                    sys[row_idx][row_idx] -= T::ONE;

                    for b_off in 0..nl {
                        for a_off in 0..nk {
                            let col_idx = b_off * nk + a_off;
                            let coeff = KernelScalar::mul_fast(
                                s[(k_start + a_off, k_start + p_off)].conj(),
                                s[(l_start + b_off, l_start + q_off)],
                            );
                            sys[row_idx][col_idx] += coeff;
                        }
                    }
                }
            }

            let sol = solve_small_complete_pivot(sys, rhs, d, tol)?;

            for q_off in 0..nl {
                for p_off in 0..nk {
                    y[(k_start + p_off, l_start + q_off)] = sol[q_off * nk + p_off];
                }
            }

            // Update `ys[k_start..k_start+nk, l_start..l_start+nl] = w + Y_{kl} S_{ll}`.
            for q_off in 0..nl {
                for p_off in 0..nk {
                    let mut sum = w[p_off][q_off];
                    for b_off in 0..nl {
                        sum = Arithmetic::mul_add(
                            y[(k_start + p_off, l_start + b_off)],
                            s[(l_start + b_off, l_start + q_off)],
                            sum,
                        );
                    }
                    ys[(k_start + p_off, l_start + q_off)] = sum;
                }
            }
        }
    }

    // Back-transform `X = U Y Uᴴ`.
    Ok(&(&u * &y) * u.adjoint())
}

fn hermitian_sum<T: KernelScalar>(x: &Mat<T>, delta: &Mat<T>) -> Result<Mat<T>, SolveError> {
    let n = x.nrows();
    let half = T::Real::from_f64(0.5);
    let mut out = Mat::<T>::try_zeros(n, n)?;

    for i in 0..n {
        let diag_re = (x[(i, i)] + delta[(i, i)]).real();
        if !diag_re.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        out[(i, i)] = T::from_real(diag_re);

        for j in (i + 1)..n {
            let s_ij = x[(i, j)] + delta[(i, j)];
            let s_ji = x[(j, i)] + delta[(j, i)];
            let v = (s_ij + s_ji.conj()).scale(half);
            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            out[(i, j)] = v;
            out[(j, i)] = v.conj();
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectral::schur::Schur;
    use gemmstone_core::{Complex, NumericError};

    fn mat_mul<T: KernelScalar>(a: &Mat<T>, b: &Mat<T>) -> Mat<T> {
        let (m, k) = a.shape();
        let (kb, n) = b.shape();
        assert_eq!(k, kb);

        Mat::from_fn(m, n, |r, c| {
            let mut sum = T::ZERO;
            for l in 0..k {
                sum = Arithmetic::mul_add(a[(r, l)], b[(l, c)], sum);
            }
            sum
        })
    }

    fn mat_adjoint<T: KernelScalar>(a: &Mat<T>) -> Mat<T> {
        Mat::from_fn(a.ncols(), a.nrows(), |r, c| a[(c, r)].conj())
    }

    fn verify_care<T: KernelScalar>(
        a: &Mat<T>,
        b: &Mat<T>,
        q: &Mat<T>,
        r: &Mat<T>,
        res_tol: f64,
    ) -> Mat<T> {
        let x = solve_care(a.view(), b.view(), q.view(), r.view()).expect("solve_care");
        let res =
            care_residual(a.view(), b.view(), q.view(), r.view(), x.view()).expect("care_residual");

        // Relative residual check (scaled by actual Riccati term magnitudes, min 1.0).
        let lu_r = Lu::new(r.view()).expect("R invertible");
        let bh_x = mat_mul(&mat_adjoint(b), &x);
        let k = lu_r.solve(bh_x.view()).expect("gain K");
        let ah_x = mat_mul(&mat_adjoint(a), &x);
        let xb_k = mat_mul(&mat_mul(&x, b), &k);
        let term_scale = (2.0 * ah_x.norm_frobenius().to_f64()
            + xb_k.norm_frobenius().to_f64()
            + q.norm_frobenius().to_f64())
        .max(1.0);
        let rel_res = res.norm_frobenius().to_f64() / term_scale;

        assert!(
            rel_res < res_tol,
            "CARE relative residual too large: {rel_res:.3e} (abs {:.3e}, scale {term_scale:.3e}, tol {res_tol:.3e})",
            res.norm_frobenius().to_f64()
        );

        // Hermitian symmetry check.
        let xh = mat_adjoint(&x);
        let sym_diff = Mat::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)] - xh[(i, j)]);
        assert!(sym_diff.norm_frobenius().to_f64() < 1e-13 * x.norm_frobenius().to_f64().max(1.0));

        // Closed-loop stability: `Re(λ(A - B R⁻¹ Bᴴ X)) < 0`.
        let bk = mat_mul(b, &k);
        let a_cl = Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] - bk[(i, j)]);
        let eigs = Schur::new(a_cl.view()).expect("Schur(A_cl)").eigenvalues();

        for lam in eigs {
            assert!(
                lam.re.to_f64() < 0.0,
                "CARE closed-loop eigenvalue not stable: {lam:?}"
            );
        }

        x
    }

    fn verify_dare<T: KernelScalar>(
        a: &Mat<T>,
        b: &Mat<T>,
        q: &Mat<T>,
        r: &Mat<T>,
        res_tol: f64,
    ) -> Mat<T> {
        let x = solve_dare(a.view(), b.view(), q.view(), r.view()).expect("solve_dare");
        let res =
            dare_residual(a.view(), b.view(), q.view(), r.view(), x.view()).expect("dare_residual");

        assert!(
            res.norm_frobenius().to_f64() < res_tol,
            "DARE residual too large: {} (tol {})",
            res.norm_frobenius().to_f64(),
            res_tol
        );

        let xh = mat_adjoint(&x);
        let sym_diff = Mat::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)] - xh[(i, j)]);
        assert!(sym_diff.norm_frobenius().to_f64() < 1e-13);

        // Closed-loop stability: `|λ(A - B (R + Bᴴ X B)⁻¹ Bᴴ X A)| < 1`.
        let bh = mat_adjoint(b);
        let xb = mat_mul(&x, b);
        let bh_xb = mat_mul(&bh, &xb);
        let g = Mat::from_fn(r.nrows(), r.ncols(), |i, j| r[(i, j)] + bh_xb[(i, j)]);
        let lu_g = Lu::new(g.view()).expect("R + Bᴴ X B invertible");
        let xa = mat_mul(&x, a);
        let bh_xa = mat_mul(&bh, &xa);
        let k = lu_g.solve(bh_xa.view()).expect("DARE gain K");
        let bk = mat_mul(b, &k);
        let a_cl = Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] - bk[(i, j)]);
        let eigs = Schur::new(a_cl.view()).expect("Schur(A_cl)").eigenvalues();

        for lam in eigs {
            assert!(
                lam.abs().to_f64() < 1.0,
                "DARE closed-loop eigenvalue not inside unit disk: {lam:?}"
            );
        }

        x
    }

    #[test]
    fn care_1d_2d_4d_multi_input_complex_and_badly_scaled() {
        // 1D scalar CARE: `2 a x - (b^2 / r) x^2 + q = 0`.
        // `a = 1, b = 1, q = 3, r = 1` => `x^2 - 2x - 3 = 0` => `x = 3`.
        let a1 = Mat::from_rows([[1.0_f64]]);
        let b1 = Mat::from_rows([[1.0_f64]]);
        let q1 = Mat::from_rows([[3.0_f64]]);
        let r1 = Mat::from_rows([[1.0_f64]]);

        let x1 = verify_care(&a1, &b1, &q1, &r1, 1e-13);
        assert!((x1[(0, 0)] - 3.0).abs() < 1e-13);

        // 2D double integrator: `x'' = u`, `Q = I_2`, `R = 1`.
        // Exact analytical solution: `X = [[sqrt(3), 1], [1, sqrt(3)]]`.
        let a2 = Mat::from_rows([[0.0_f64, 1.0], [0.0, 0.0]]);
        let b2 = Mat::from_rows([[0.0_f64], [1.0]]);
        let q2 = Mat::<f64>::identity(2);
        let r2 = Mat::from_rows([[1.0_f64]]);

        let x2 = verify_care(&a2, &b2, &q2, &r2, 1e-13);
        let s3 = 3.0_f64.sqrt();
        assert!((x2[(0, 0)] - s3).abs() < 1e-13);
        assert!((x2[(0, 1)] - 1.0).abs() < 1e-13);
        assert!((x2[(1, 0)] - 1.0).abs() < 1e-13);
        assert!((x2[(1, 1)] - s3).abs() < 1e-13);

        // 4D coupled LQR with multi-input (`m = 2`).
        let a4 = Mat::from_rows([
            [0.0_f64, 1.0, 0.0, 0.0],
            [-2.0, -0.5, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, -3.0, 0.2],
        ]);
        let b4 = Mat::from_rows([[0.0_f64, 0.0], [1.0, 0.2], [0.0, 0.0], [0.1, 1.0]]);
        let q4 = Mat::from_rows([
            [2.0_f64, 0.0, 0.5, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.5, 0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 1.5],
        ]);
        let r4 = Mat::from_rows([[1.5_f64, 0.25], [0.25, 2.0]]);

        let _x4 = verify_care(&a4, &b4, &q4, &r4, 1e-12);

        // Complex Hermitian CARE (`Complex<f64>`, multi-input).
        let ac = Mat::from_rows([
            [Complex::new(0.5_f64, 1.0), Complex::new(1.0, -0.5)],
            [Complex::new(-0.3, 0.4), Complex::new(-0.2, -0.8)],
        ]);
        let bc = Mat::from_rows([
            [Complex::new(1.0_f64, 0.5), Complex::new(0.2, -0.3)],
            [Complex::new(0.0, 1.0), Complex::new(1.0, 0.0)],
        ]);
        let qc = Mat::from_rows([
            [Complex::new(3.0_f64, 0.0), Complex::new(0.5, -0.4)],
            [Complex::new(0.5, 0.4), Complex::new(2.0, 0.0)],
        ]);
        let rc = Mat::from_rows([
            [Complex::new(2.0_f64, 0.0), Complex::new(0.2, 0.3)],
            [Complex::new(0.2, -0.3), Complex::new(1.5, 0.0)],
        ]);

        let _xc = verify_care(&ac, &bc, &qc, &rc, 1e-12);

        // Badly scaled CARE (multi-decade spread in `A`, `B`, `Q`, `R`).
        let a_bad = Mat::from_rows([[1.0e3_f64, 1.0], [0.0, -1.0e-2]]);
        let b_bad = Mat::from_rows([[1.0e-2_f64], [1.0]]);
        let q_bad = Mat::from_rows([[1.0e-4_f64, 0.0], [0.0, 1.0e4]]);
        let r_bad = Mat::from_rows([[1.0e-6_f64]]);

        let _x_bad = verify_care(&a_bad, &b_bad, &q_bad, &r_bad, 1e-12);

        // f32 CARE.
        let a32 = Mat::from_rows([[0.0_f32, 1.0], [0.0, 0.0]]);
        let b32 = Mat::from_rows([[0.0_f32], [1.0]]);
        let q32 = Mat::<f32>::identity(2);
        let r32 = Mat::from_rows([[1.0_f32]]);

        let _x32 = verify_care(&a32, &b32, &q32, &r32, 1e-5);
    }

    #[test]
    fn dare_1d_2d_singular_a_multi_input_and_complex() {
        // 1D scalar DARE: `a = 1, b = 1, q = 1, r = 1` => `x^2 - x - 1 = 0` => `x = (1 + sqrt(5))/2`.
        let a1 = Mat::from_rows([[1.0_f64]]);
        let b1 = Mat::from_rows([[1.0_f64]]);
        let q1 = Mat::from_rows([[1.0_f64]]);
        let r1 = Mat::from_rows([[1.0_f64]]);

        let x1 = verify_dare(&a1, &b1, &q1, &r1, 1e-13);
        let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
        assert!((x1[(0, 0)] - phi).abs() < 1e-13);

        // 2D controllable discrete-time system.
        let a2 = Mat::from_rows([[1.0_f64, 0.5], [0.0, 1.0]]);
        let b2 = Mat::from_rows([[0.125_f64], [0.5]]);
        let q2 = Mat::from_rows([[2.0_f64, 0.0], [0.0, 1.0]]);
        let r2 = Mat::from_rows([[0.5_f64]]);

        let _x2 = verify_dare(&a2, &b2, &q2, &r2, 1e-12);

        // Singular `A` (`det(A) == 0`): 3-state pure-delay / deadbeat shift register!
        let a_sing = Mat::from_rows([[0.0_f64, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]);
        let b_sing = Mat::from_rows([[0.0_f64], [0.0], [1.0]]);
        let q_sing = Mat::from_rows([[1.0_f64, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]);
        let r_sing = Mat::from_rows([[1.0_f64]]);

        let _x_sing = verify_dare(&a_sing, &b_sing, &q_sing, &r_sing, 1e-12);

        // Singular `A` with nonzero coupling and multi-input (`m = 2`).
        let a_sm = Mat::from_rows([[0.5_f64, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 1.0, 0.0]]);
        let b_sm = Mat::from_rows([[1.0_f64, 0.0], [0.2, 1.0], [0.0, 0.5]]);
        let q_sm = Mat::<f64>::identity(3);
        let r_sm = Mat::from_rows([[1.0_f64, 0.1], [0.1, 2.0]]);

        let _x_sm = verify_dare(&a_sm, &b_sm, &q_sm, &r_sm, 1e-12);

        // Complex Hermitian DARE (`Complex<f64>`).
        let ac = Mat::from_rows([
            [Complex::new(0.8_f64, 0.4), Complex::new(0.3, -0.2)],
            [Complex::new(0.0, 0.5), Complex::new(0.9, -0.3)],
        ]);
        let bc = Mat::from_rows([
            [Complex::new(0.5_f64, 0.2), Complex::new(0.1, -0.4)],
            [Complex::new(0.0, 0.6), Complex::new(0.8, 0.1)],
        ]);
        let qc = Mat::from_rows([
            [Complex::new(2.0_f64, 0.0), Complex::new(0.3, -0.5)],
            [Complex::new(0.3, 0.5), Complex::new(1.5, 0.0)],
        ]);
        let rc = Mat::from_rows([
            [Complex::new(1.2_f64, 0.0), Complex::new(0.1, 0.2)],
            [Complex::new(0.1, -0.2), Complex::new(1.8, 0.0)],
        ]);

        let _xc = verify_dare(&ac, &bc, &qc, &rc, 1e-12);

        // Complex<f32> DARE.
        let ac32 = Mat::from_rows([
            [Complex::new(0.7_f32, 0.3), Complex::new(0.2, -0.1)],
            [Complex::new(0.1, 0.2), Complex::new(0.8, -0.2)],
        ]);
        let bc32 = Mat::from_rows([[Complex::new(0.5_f32, 0.1)], [Complex::new(0.2, 0.6)]]);
        let qc32 = Mat::<Complex<f32>>::identity(2);
        let rc32 = Mat::from_rows([[Complex::new(1.0_f32, 0.0)]]);

        let _xc32 = verify_dare(&ac32, &bc32, &qc32, &rc32, 1e-5);
    }

    #[test]
    fn riccati_validation_and_singular_r_errors() {
        let a = Mat::<f64>::identity(2);
        let b = Mat::from_rows([[1.0_f64], [0.0]]);
        let q = Mat::<f64>::identity(2);
        let r_zero = Mat::from_rows([[0.0_f64]]);

        // Singular R must fail CARE.
        assert!(matches!(
            solve_care(a.view(), b.view(), q.view(), r_zero.view()),
            Err(SolveError::Numeric(NumericError::Singular { .. }))
        ));

        // Dimension mismatch checks.
        let bad_b = Mat::from_rows([[1.0_f64, 2.0]]);
        assert!(matches!(
            solve_care(a.view(), bad_b.view(), q.view(), Mat::identity(1).view()),
            Err(SolveError::DimensionMismatch { .. })
        ));

        let rect_a = Mat::<f64>::zeros(2, 3);
        assert_eq!(
            solve_dare(rect_a.view(), b.view(), q.view(), Mat::identity(1).view()).unwrap_err(),
            SolveError::NonSquare
        );
    }
}
