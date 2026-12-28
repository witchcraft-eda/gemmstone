use super::check_finite_result;
use super::logm::logm;
use super::sqrtm::sqrtm;
use crate::error::SolveError;
use crate::expm::expm;
use crate::lu::Lu;
use crate::mat::Mat;
use gemmstone_core::{
    Arithmetic, Executor, Float, KernelScalar, Magnitude, MatrixView, MemBuffer, MemStack, One,
    Zero,
};
use gemmstone_kernels::{Accum, gemm, gemm_scratch_req};

/// Compute the integer matrix power `mat^exp` via binary exponentiation (using [`Lu::inverse`]
/// for negative exponents).
///
/// For `exp == 0`, returns the `n × n` identity matrix after validating that `mat` is square and
/// finite.
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, allocation fails,
/// `exp < 0` and `mat` is singular (`Singular`), or intermediate products overflow
/// ([`SolveError::OutOfRange`]).
pub fn powm_int<T: KernelScalar>(mat: MatrixView<'_, T>, exp: i64) -> Result<Mat<T>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    crate::owned::check_finite(mat)?;

    let n = mat.nrows();

    if n == 0 {
        return Ok(Mat::try_zeros(0, 0)?);
    }

    if exp == 0 {
        return Ok(Mat::try_identity(n)?);
    }

    if exp == 1 {
        return Ok(Mat::try_from_view(mat)?);
    }

    if exp == -1 {
        let lu = Lu::new(mat)?;
        return lu.inverse();
    }

    let mut base = if exp > 0 {
        Mat::try_from_view(mat)?
    } else {
        Lu::new(mat)?.inverse()?
    };

    let mut result = Mat::<T>::try_zeros(n, n)?;
    let mut tmp = Mat::<T>::try_zeros(n, n)?;
    let mut buf = MemBuffer::new(gemm_scratch_req::<T>(n, n, n, Executor::Seq));
    let stack = MemStack::new(&mut buf);

    let mut power = exp.unsigned_abs();
    let mut has_result = false;

    while power > 0 {
        if (power & 1) == 1 {
            if !has_result {
                result.view_mut().copy_from(base.view())?;
                has_result = true;
            } else {
                gemm(
                    result.view(),
                    base.view(),
                    tmp.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    Executor::Seq,
                    stack,
                )?;
                check_finite_result(tmp.view())?;
                core::mem::swap(&mut result, &mut tmp);
            }
        }

        power >>= 1;

        if power > 0 {
            gemm(
                base.view(),
                base.view(),
                tmp.view_mut(),
                Accum::Replace,
                T::ONE,
                Executor::Seq,
                stack,
            )?;
            check_finite_result(tmp.view())?;
            core::mem::swap(&mut base, &mut tmp);
        }
    }

    Ok(result)
}

/// Compute the principal real matrix power `mat^p` for an arbitrary finite real exponent `p`.
///
/// Uses direct fast paths for `p ∈ {0, 1, 2, 0.5, -0.5}` and small exact integer exponents via
/// [`powm_int`] and [`sqrtm`], and evaluates general real exponents via `expm(p * logm(mat))`.
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square, `mat` or `p` is non-finite, allocation fails,
/// the required [`powm_int`], [`sqrtm`], [`logm`], or [`expm`] evaluation fails (for example,
/// negative real eigenvalues on real non-integer powers or singular negative powers), or the
/// result overflows ([`SolveError::OutOfRange`]).
pub fn powm<T: KernelScalar>(mat: MatrixView<'_, T>, p: T::Real) -> Result<Mat<T>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    if !p.is_finite() {
        return Err(SolveError::NonFinite);
    }

    crate::owned::check_finite(mat)?;

    let n = mat.nrows();

    if n == 0 {
        return Ok(Mat::try_zeros(0, 0)?);
    }

    if p == T::Real::ZERO {
        return Ok(Mat::try_identity(n)?);
    }

    if p == T::Real::ONE {
        return Ok(Mat::try_from_view(mat)?);
    }

    let two = T::Real::from_f64(2.0);

    if p == two {
        return powm_int(mat, 2);
    }

    let half = T::Real::from_f64(0.5);

    if p == half {
        return sqrtm(mat);
    }

    if p == -half {
        let root = sqrtm(mat)?;
        return Lu::new(root.view())?.inverse();
    }

    // Exact small integer fast path (`|p| <= 2^20`, exact in both `f32` and `f64`).
    if p.fract() == T::Real::ZERO && p.abs().to_f64() <= 1_048_576.0 {
        return powm_int(mat, p.to_f64() as i64);
    }

    // General real power: `A^p = exp(p * log(A))`.
    let mut scaled_log = logm(mat)?;

    for j in 0..n {
        for i in 0..n {
            let v = scaled_log[(i, j)].scale(p);

            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            scaled_log[(i, j)] = v;
        }
    }

    expm(scaled_log.view())
}
