use super::{check_finite_result, collect_schur_blocks};
use crate::equilibrate::checked_div_field;
use crate::error::SolveError;
use crate::mat::Mat;
use crate::spectral::schur::{Schur, SchurWorkspace};
use crate::spectral::sylvester::solve_small_complete_pivot;
use alloc::vec::Vec;
use gemmstone_core::{
    Arithmetic, Elementary, ExecContext, Executor, Float, KernelScalar, Magnitude, MatrixView,
    MatrixViewMut, MemStack, Scratch, StackReq, Zero,
};
use gemmstone_kernels::{Accum, Conj, gemm, gemm_conj, gemm_scratch_req};

/// Scratch memory required for [`sqrtm_into`], [`SqrtmWorkspace::compute_into`], and
/// [`SqrtmWorkspace::compute`] on an `n × n` matrix.
pub fn sqrtm_scratch_req<T: KernelScalar>(n: usize, exec: Executor<'_>) -> StackReq {
    if n <= 1 {
        return StackReq::EMPTY;
    }

    Schur::<T>::compute_scratch_req(n, exec).or(gemm_scratch_req::<T>(n, n, n, exec))
}

/// Compute the principal matrix square root `X` (`X² = mat`) of square matrix `mat` using Higham's
/// Schur–Björck–Hammarling algorithm with internally managed scratch memory on [`Executor::Seq`].
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, allocation fails,
/// `T` is real and `mat` has a negative real eigenvalue ([`SolveError::OutOfRange`]), `mat` has a
/// singular non-diagonalizable zero-eigenvalue block (`Singular`), Schur iteration fails to
/// converge, or intermediate arithmetic overflows.
pub fn sqrtm<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = mat.nrows();
    let mut out = Mat::<T>::try_zeros(n, n)?;
    sqrtm_into(
        mat,
        out.view_mut(),
        Executor::Seq,
        &mut crate::owned::scratch(),
    )?;

    Ok(out)
}

/// Compute the principal matrix square root `X` (`X² = mat`) into caller-provided `out` (`n × n`)
/// using an explicit [`Executor`] and [`Scratch`].
///
/// For repeated calls without intermediate matrix buffer reallocations, reuse a
/// [`SqrtmWorkspace`].
///
/// # Errors
/// Returns [`SolveError`] if `mat` is non-square, `out.shape() != mat.shape()`, `mat` contains
/// non-finite entries, `scratch` cannot satisfy [`sqrtm_scratch_req`], allocation fails, execution
/// is cancelled, `T` is real and `mat` has a negative real eigenvalue
/// ([`SolveError::OutOfRange`]), `mat` has a singular non-diagonalizable zero-eigenvalue block, or
/// Schur decomposition fails to converge.
pub fn sqrtm_into<'s, T: KernelScalar>(
    mat: MatrixView<'_, T>,
    out: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    scratch: impl Into<Scratch<'s>>,
) -> Result<(), SolveError> {
    let mut ws = SqrtmWorkspace::<T>::new();
    ws.compute_into(mat, out, (exec, scratch.into()))
}

/// Reusable buffer storage for [`sqrtm`] combining a [`SchurWorkspace`] and dense Schur-space
/// buffers for **zero-allocation** warm calls once capacities cover `n × n`.
pub struct SqrtmWorkspace<T: KernelScalar> {
    schur: SchurWorkspace<T>,
    u: Mat<T>,
    tmp: Mat<T>,
    blocks: Vec<(usize, usize)>,
}

impl<T: KernelScalar> core::fmt::Debug for SqrtmWorkspace<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SqrtmWorkspace")
            .field("capacity", &self.u.capacity())
            .finish_non_exhaustive()
    }
}

impl<T: KernelScalar> Default for SqrtmWorkspace<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> SqrtmWorkspace<T> {
    /// Construct an empty workspace with **zero heap allocations**.
    #[inline]
    pub const fn new() -> Self {
        Self {
            schur: SchurWorkspace::new(),
            u: Mat::empty(),
            tmp: Mat::empty(),
            blocks: Vec::new(),
        }
    }

    /// Scratch memory required for [`Self::compute_into`] and [`Self::compute`] on an `n × n`
    /// matrix.
    #[inline]
    pub fn compute_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        sqrtm_scratch_req::<T>(n, exec)
    }

    /// Compute the principal matrix square root `sqrt(mat)` and return a newly allocated `n × n`
    /// matrix, reusing internal Schur and workspace buffers across calls.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, `ctx` has
    /// insufficient scratch or is cancelled, allocation fails, `T` is real and `mat` has a
    /// negative real eigenvalue ([`SolveError::OutOfRange`]), `mat` has a singular
    /// non-diagonalizable zero-eigenvalue block, or Schur iteration fails to converge.
    pub fn compute<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<Mat<T>, SolveError> {
        let ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = mat.nrows();
        let stack = scratch.try_as_stack(sqrtm_scratch_req::<T>(n, exec))?;
        let mut out = Mat::<T>::try_zeros(n, n)?;
        self.compute_into_stack(mat, out.view_mut(), exec, stack)?;

        Ok(out)
    }

    /// Compute the principal matrix square root `sqrt(mat)` into `out` (`n × n`) using `ctx`,
    /// reusing all internal buffers with **zero heap allocations** on warm calls.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, `out.shape() != mat.shape()`, `mat` contains
    /// non-finite entries, `ctx` has insufficient scratch or is cancelled, buffer reservation
    /// fails, `T` is real and `mat` has a negative real eigenvalue ([`SolveError::OutOfRange`]),
    /// `mat` has a singular non-diagonalizable zero-eigenvalue block, or Schur iteration fails to
    /// converge.
    pub fn compute_into<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        out: MatrixViewMut<'_, T>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<(), SolveError> {
        let ExecContext { exec, mut scratch } = ctx.into();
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

        let stack = scratch.try_as_stack(sqrtm_scratch_req::<T>(n, exec))?;
        self.compute_into_stack(mat, out, exec, stack)
    }

    fn compute_into_stack(
        &mut self,
        mat: MatrixView<'_, T>,
        mut out: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = mat.nrows();

        if n == 0 {
            return Ok(());
        }

        if n == 1 {
            out[(0, 0)] = scalar_sqrt(mat[(0, 0)])?;
            return Ok(());
        }

        let schur = self.schur.compute(mat, (exec, &mut *stack))?;
        let q = schur.q();
        let t = schur.t();

        collect_schur_blocks(t, &mut self.blocks)?;
        self.u.try_resize_zeros(n, n)?;
        self.tmp.try_resize_zeros(n, n)?;

        sqrtm_schur_into(t, &self.blocks, &mut self.u, exec)?;

        // Reconstruct `X = Q * U * Qᴴ`.
        exec.check_cancelled()?;
        gemm(
            q,
            self.u.view(),
            self.tmp.view_mut(),
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;

        exec.check_cancelled()?;
        gemm_conj(
            self.tmp.view(),
            Conj::No,
            q.transpose(),
            Conj::Yes,
            out.reborrow(),
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;

        check_finite_result(out.as_view())?;

        Ok(())
    }
}

#[inline]
fn scalar_sqrt<T: KernelScalar>(val: T) -> Result<T, SolveError> {
    if !val.is_finite() {
        return Err(SolveError::NonFinite);
    }

    if T::IS_REAL {
        let re = val.real();

        if re < T::Real::ZERO {
            return Err(SolveError::OutOfRange);
        }

        return Ok(T::from_real(re.sqrt()));
    }

    Ok(complex_principal_sqrt(val))
}

#[inline]
fn complex_principal_sqrt<T: KernelScalar>(z: T) -> T {
    let re = z.real();
    let im = z.imag();

    if re == T::Real::ZERO && im == T::Real::ZERO {
        return T::ZERO;
    }

    let r = re.hypot(im);
    let half = T::Real::from_f64(0.5);
    let two = T::Real::from_f64(2.0);

    if re >= T::Real::ZERO {
        let u = ((r + re) * half).sqrt();
        let v = if u == T::Real::ZERO {
            T::Real::ZERO
        } else {
            KernelScalar::div_fast(im, two * u)
        };

        T::from_real_imag(u, v)
    } else {
        let v_mag = ((r - re) * half).sqrt();
        // On the negative real branch cut (`im == ±0.0`), choose `+i * sqrt(|re|)`.
        let v = if im < T::Real::ZERO { -v_mag } else { v_mag };
        let u = if v_mag == T::Real::ZERO {
            T::Real::ZERO
        } else {
            KernelScalar::div_fast(im.abs(), two * v_mag)
        };

        T::from_real_imag(u, v)
    }
}

fn sqrtm_real_2x2_block<T: KernelScalar>(
    t: MatrixView<'_, T>,
    i: usize,
    u: &mut Mat<T>,
) -> Result<(), SolveError> {
    let a = t[(i, i)].real();
    let b = t[(i, i + 1)].real();
    let c = t[(i + 1, i)].real();
    let d = t[(i + 1, i + 1)].real();

    let theta = a.midpoint(d);
    let diff = a.midpoint(-d);
    let neg_disc = -(diff * diff + b * c);

    let half = T::Real::from_f64(0.5);
    let two = T::Real::from_f64(2.0);

    let alpha = if neg_disc > T::Real::ZERO {
        let mu = neg_disc.sqrt();
        let r = theta.hypot(mu);

        if theta >= T::Real::ZERO {
            ((r + theta) * half).sqrt()
        } else {
            let denom = two * ((r - theta) * half).sqrt();
            KernelScalar::div_fast(mu, denom)
        }
    } else if theta > T::Real::ZERO && diff == T::Real::ZERO {
        // Extreme underflow of `b * c` during repeated `logm` square roots.
        theta.sqrt()
    } else {
        return Err(SolveError::OutOfRange);
    };

    if alpha == T::Real::ZERO || !alpha.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    let two_alpha = two * alpha;
    let diff_term = if diff == T::Real::ZERO {
        T::Real::ZERO
    } else {
        KernelScalar::div_fast(diff, two_alpha)
    };
    let u00 = alpha + diff_term;
    let u11 = alpha - diff_term;
    let u01 = KernelScalar::div_fast(b, two_alpha);
    let u10 = KernelScalar::div_fast(c, two_alpha);

    if !u00.is_finite() || !u11.is_finite() || !u01.is_finite() || !u10.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    u[(i, i)] = T::from_real(u00);
    u[(i, i + 1)] = T::from_real(u01);
    u[(i + 1, i)] = T::from_real(u10);
    u[(i + 1, i + 1)] = T::from_real(u11);

    Ok(())
}

/// Higham's Schur–Björck–Hammarling algorithm computing quasi-upper-triangular `U` (`U² = T`)
/// directly in Schur form.
pub(super) fn sqrtm_schur_into<T: KernelScalar>(
    t: MatrixView<'_, T>,
    blocks: &[(usize, usize)],
    u: &mut Mat<T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = t.nrows();

    for j in 0..n {
        for i in 0..n {
            u[(i, j)] = T::ZERO;
        }
    }

    let mut t_max = T::Real::ZERO;

    for j in 0..n {
        for i in 0..n {
            let v = t[(i, j)].abs();

            if v > t_max {
                t_max = v;
            }
        }
    }

    if t_max == T::Real::ZERO {
        return Ok(());
    }

    // 1. Diagonal blocks `U_ii = T_ii^{1/2}`.
    for &(i, sz) in blocks {
        if sz == 1 {
            u[(i, i)] = scalar_sqrt(t[(i, i)])?;
        } else {
            sqrtm_real_2x2_block(t, i, u)?;
        }
    }

    // 2. Strictly upper block-triangular recursion:
    //    `U_rr U_rs + U_rs U_ss = T_rs - sum_{k=ir+nr..is} U[ir.., k] U[k, is..]`.
    let zero_rhs_tol = T::Real::EPSILON * t_max;
    let p = blocks.len();

    for s in 1..p {
        exec.check_cancelled()?;
        let (is, ns) = blocks[s];

        for r in (0..s).rev() {
            let (ir, nr) = blocks[r];

            if nr == 1 && ns == 1 {
                let mut rhs = t[(ir, is)];

                for k in (ir + 1)..is {
                    rhs = Arithmetic::mul_add(-u[(ir, k)], u[(k, is)], rhs);
                }

                let denom = u[(ir, ir)] + u[(is, is)];

                if denom == T::ZERO {
                    if rhs.abs() <= zero_rhs_tol {
                        u[(ir, is)] = T::ZERO;
                    } else {
                        return Err(SolveError::singular(ir));
                    }
                } else {
                    u[(ir, is)] = checked_div_field(rhs, denom)?;
                }

                continue;
            }

            let d = nr * ns;
            let mut rhs = [T::ZERO; 4];

            for q_off in 0..ns {
                for p_off in 0..nr {
                    let mut val = t[(ir + p_off, is + q_off)];

                    for k in (ir + nr)..is {
                        val = Arithmetic::mul_add(-u[(ir + p_off, k)], u[(k, is + q_off)], val);
                    }

                    rhs[q_off * nr + p_off] = val;
                }
            }

            let mut sys = [[T::ZERO; 4]; 4];

            for q_off in 0..ns {
                for p_off in 0..nr {
                    let row_idx = q_off * nr + p_off;

                    for a in 0..nr {
                        sys[row_idx][q_off * nr + a] += u[(ir + p_off, ir + a)];
                    }

                    for b in 0..ns {
                        sys[row_idx][b * nr + p_off] += u[(is + b, is + q_off)];
                    }
                }
            }

            let sol = solve_small_complete_pivot(sys, rhs, d, T::Real::ZERO)?;

            for q_off in 0..ns {
                for p_off in 0..nr {
                    u[(ir + p_off, is + q_off)] = sol[q_off * nr + p_off];
                }
            }
        }
    }

    Ok(())
}
