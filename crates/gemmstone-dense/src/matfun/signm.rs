use crate::error::SolveError;
use crate::lu::{Lu, LuOptions, LuWorkspace};
use crate::mat::Mat;
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelReal, KernelScalar, MatrixView, MatrixViewMut,
    One, Scratch, StackReq, Zero,
};

// Maximum Newton iterations for `signm`.
const SIGNM_MAX_ITERS: usize = 100;

/// Scratch memory required for [`signm_into`] on an `n × n` matrix.
pub fn signm_scratch_req<T: KernelScalar>(n: usize, exec: Executor<'_>) -> StackReq {
    if n <= 1 {
        return StackReq::EMPTY;
    }

    Lu::<T>::factor_scratch_req(n, exec).or(Lu::<T>::solve_scratch_req_for(n, n, exec))
}

/// Compute the matrix sign function `S = sign(mat)` (`S² = I`, `mat * S = S * mat`) via
/// determinantal-scaled Newton iteration with internally managed scratch memory on
/// [`Executor::Seq`].
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, allocation fails,
/// `mat` is singular or encounters a singular Newton iterate (`Singular`), iteration does not
/// converge (for example when eigenvalues lie on the imaginary axis,
/// [`SolveError::ConvergenceFailure`]), or intermediate arithmetic overflows
/// ([`SolveError::OutOfRange`]).
pub fn signm<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = mat.nrows();
    let mut out = Mat::<T>::try_zeros(n, n)?;
    signm_into(
        mat,
        out.view_mut(),
        Executor::Seq,
        &mut crate::owned::scratch(),
    )?;

    Ok(out)
}

/// Compute the matrix sign function `S = sign(mat)` into caller-provided `out` (`n × n`) using an
/// explicit [`Executor`] and [`Scratch`].
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square, `out.shape() != mat.shape()`, `mat` contains
/// non-finite entries, `scratch` cannot satisfy [`signm_scratch_req`], allocation fails, execution
/// is cancelled, `mat` or a Newton iterate is singular (`Singular`), iteration fails to converge
/// ([`SolveError::ConvergenceFailure`]), or intermediate arithmetic overflows
/// ([`SolveError::OutOfRange`]).
pub fn signm_into<'s, T: KernelScalar>(
    mat: MatrixView<'_, T>,
    mut out: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    scratch: impl Into<Scratch<'s>>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = mat.nrows();

    if out.shape() != (n, n) {
        return Err(SolveError::DimensionMismatch {
            expected: (n, n),
            actual: out.shape(),
        });
    }

    let mut scratch = scratch.into();
    let stack = scratch.try_as_stack(signm_scratch_req::<T>(n, exec))?;

    if n == 0 {
        return Ok(());
    }

    if n == 1 {
        let val = mat[(0, 0)];

        if !val.is_finite() {
            return Err(SolveError::NonFinite);
        }

        let re = val.real();

        if re > T::Real::ZERO {
            out[(0, 0)] = T::ONE;
            return Ok(());
        }

        if re < T::Real::ZERO {
            out[(0, 0)] = -T::ONE;
            return Ok(());
        }

        if val == T::ZERO {
            return Err(SolveError::singular(0));
        }

        return Err(SolveError::ConvergenceFailure);
    }

    crate::owned::check_finite(mat)?;

    let mut x = Mat::<T>::try_from_view(mat)?;
    let mut x_inv = Mat::<T>::try_zeros(n, n)?;
    let mut lu_ws = LuWorkspace::<T>::new();

    let half = T::Real::from_f64(0.5);
    let disable_scale_tol = if T::Real::IS_F32 {
        5.0e-2_f64
    } else {
        1.0e-2_f64
    };
    let quad_tol = T::Real::EPSILON.sqrt().to_f64();
    let mut use_scaling = true;
    let mut converged = false;

    for _ in 0..SIGNM_MAX_ITERS {
        exec.check_cancelled()?;

        let lu = lu_ws.factor_with(
            x.view(),
            LuOptions::default().equilibrate(true),
            (exec, &mut *stack),
        )?;

        let gamma = if use_scaling {
            determinantal_scale(lu)?
        } else {
            T::Real::ONE
        };

        lu.inverse_into(x_inv.view_mut(), exec, &mut *stack)?;

        let inv_gamma = KernelScalar::div_fast(T::Real::ONE, gamma);
        let c_x = half * gamma;
        let c_inv = half * inv_gamma;

        if !c_x.is_finite() || !c_inv.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        let mut diff_norm1 = T::Real::ZERO;
        let mut next_norm1 = T::Real::ZERO;

        for j in 0..n {
            let mut col_diff = T::Real::ZERO;
            let mut col_next = T::Real::ZERO;

            for i in 0..n {
                let old_v = x[(i, j)];
                let new_v = old_v.scale(c_x) + x_inv[(i, j)].scale(c_inv);

                if !new_v.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                x[(i, j)] = new_v;
                col_diff += (new_v - old_v).abs();
                col_next += new_v.abs();
            }

            if col_diff > diff_norm1 {
                diff_norm1 = col_diff;
            }

            if col_next > next_norm1 {
                next_norm1 = col_next;
            }
        }

        if next_norm1 == T::Real::ZERO || !diff_norm1.is_finite() || !next_norm1.is_finite() {
            return Err(SolveError::ConvergenceFailure);
        }

        let rel_diff = KernelScalar::div_fast(diff_norm1, next_norm1).to_f64();

        if rel_diff <= disable_scale_tol {
            use_scaling = false;
        }

        if rel_diff <= quad_tol && !use_scaling {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(SolveError::ConvergenceFailure);
    }

    // One final unscaled Newton polish step: `X <- 0.5 * (X + X^{-1})`.
    exec.check_cancelled()?;
    let lu = lu_ws.factor_with(
        x.view(),
        LuOptions::default().equilibrate(true),
        (exec, &mut *stack),
    )?;
    lu.inverse_into(x_inv.view_mut(), exec, &mut *stack)?;

    let mut polish_diff1 = T::Real::ZERO;
    let mut polish_norm1 = T::Real::ZERO;

    for j in 0..n {
        let mut col_diff = T::Real::ZERO;
        let mut col_norm = T::Real::ZERO;

        for i in 0..n {
            let old_v = x[(i, j)];
            let new_v = (old_v + x_inv[(i, j)]).scale(half);

            if !new_v.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            x[(i, j)] = new_v;
            col_diff += (new_v - old_v).abs();
            col_norm += new_v.abs();
        }

        if col_diff > polish_diff1 {
            polish_diff1 = col_diff;
        }

        if col_norm > polish_norm1 {
            polish_norm1 = col_norm;
        }
    }

    if polish_norm1 == T::Real::ZERO
        || !polish_diff1.is_finite()
        || !polish_norm1.is_finite()
        || KernelScalar::div_fast(polish_diff1, polish_norm1).to_f64() > 0.1
    {
        return Err(SolveError::ConvergenceFailure);
    }

    out.copy_from(x.view())?;

    Ok(())
}

/// Overflow-safe determinantal scaling `γ = |det(X)|^{-1/n} = exp(-mean(ln|U_ii| + ln d_r + ln d_c))`
/// extracted from an [`Lu`] factorization.
fn determinantal_scale<T: KernelScalar>(lu: &Lu<T>) -> Result<T::Real, SolveError> {
    let n = lu.nrows();

    if n == 0 {
        return Ok(T::Real::ONE);
    }

    let factors = lu.factors();
    let eq = lu.equilibration();
    let mut sum_ln = 0.0_f64;

    for i in 0..n {
        let u_abs = factors[(i, i)].abs().to_f64();

        if u_abs == 0.0 || !u_abs.is_finite() {
            return Err(SolveError::singular(i));
        }

        sum_ln += <f64 as Elementary>::ln(u_abs);

        if let Some(scales) = eq {
            let dr = scales.row_scales[i].to_f64();
            let dc = scales.col_scales[i].to_f64();

            if dr > 0.0 && dr.is_finite() {
                sum_ln += <f64 as Elementary>::ln(dr);
            }

            if dc > 0.0 && dc.is_finite() {
                sum_ln += <f64 as Elementary>::ln(dc);
            }
        }
    }

    let mean_ln = sum_ln / (n as f64);
    let max_exp = if T::Real::IS_F32 { 60.0_f64 } else { 500.0_f64 };
    let clamped = (-mean_ln).clamp(-max_exp, max_exp);
    let gamma = T::Real::from_f64(<f64 as Elementary>::exp(clamped));

    if gamma > T::Real::ZERO && gamma.is_finite() {
        Ok(gamma)
    } else {
        Ok(T::Real::ONE)
    }
}
