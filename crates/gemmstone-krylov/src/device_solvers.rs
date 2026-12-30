//! Generic device-resident Krylov linear and eigen solvers operating directly over
//! [`DeviceVectorSpace<T>`], [`DeviceLinOp<T, S>`], and [`DevicePreconditioner<T, S>`] with
//! **zero per-iteration host↔device vector copies** and reusable workspaces for **zero warm-loop
//! heap allocations**:
//!
//! - [`DeviceCg`] / [`DeviceCgWorkspace`] (CG & PCG)
//! - [`DeviceGmres`] / [`DeviceGmresWorkspace`] (restarted right-preconditioned GMRES)
//! - [`DeviceBlockGmres`] / [`DeviceBlockGmresWorkspace`] (deflated multi-RHS Block GMRES)
//! - [`DeviceLanczos`] / [`DeviceLanczosWorkspace`] (Wu–Simon Thick-Restart Lanczos)
//! - [`DeviceKrylovSchur`] / [`DeviceKrylovSchurWorkspace`] (Stewart Krylov–Schur)
#![forbid(unsafe_code)]

use crate::eig::basis::{DetRng, compare_real_which};
use crate::eig::lanczos::symmetric_eigen_small;
use crate::eig::schur::{
    SmallOrderedSchur, SmallSchurEigenpairs, compare_complex_target,
    small_schur_and_order_with_shift, small_schur_right_eigenvectors, to_complex,
};
use crate::{
    BlockIterativeOutcome, IterativeOptions, IterativeOutcome, KrylovSchurOptions,
    SparseEigenOptions, SymmetricEigenResult, TerminationReason,
};
use alloc::{vec, vec::Vec};
use core::marker::PhantomData;
use gemmstone_core::{
    Accum, Arithmetic, Complex, DeviceLinOp, DevicePreconditioner, DeviceVectorSpace, Elementary,
    Float, Givens, KernelReal, KernelScalar, Magnitude, One, SolveError, Zero,
};
use gemmstone_matrix::Mat;

/// Maximum stack-array batch width for zero-allocation `&[&S::Vec]` slices into `dot_many` and
/// `gemv_basis`.
const DEVICE_BASIS_CHUNK: usize = 64;

/// Execute batched `out[0..count] = V[0..count]^H * y` via `space.dot_many` using stack-allocated
/// reference chunks (strictly zero heap allocations!).
fn device_dot_many_chunked<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized>(
    space: &S,
    basis: &[S::Vec],
    count: usize,
    y: &S::Vec,
    out: &mut [T],
    scratch: &mut S::Scratch,
) -> Result<(), SolveError> {
    if count == 0 {
        return Ok(());
    }

    let first = &basis[0];
    let mut offset = 0usize;

    while offset < count {
        let len = (count - offset).min(DEVICE_BASIS_CHUNK);
        let mut refs = [first; DEVICE_BASIS_CHUNK];

        for (k, slot) in refs.iter_mut().take(len).enumerate() {
            *slot = &basis[offset + k];
        }

        space.dot_many(&refs[..len], y, &mut out[offset..offset + len], scratch)?;
        offset += len;
    }

    Ok(())
}

/// Execute `y = beta * y + sum_{j=0..count} coeffs[j] * basis[j]` via `space.gemv_basis` using
/// stack-allocated reference chunks (strictly zero heap allocations!).
fn device_gemv_basis_chunked<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized>(
    space: &S,
    basis: &[S::Vec],
    count: usize,
    coeffs: &[T],
    beta: T,
    y: &mut S::Vec,
    scratch: &mut S::Scratch,
) -> Result<(), SolveError> {
    if count == 0 {
        if beta == T::ZERO {
            space.zero(y)?;
        } else if beta != T::ONE {
            space.scale(beta, y)?;
        }

        return Ok(());
    }

    let first = &basis[0];
    let mut offset = 0usize;

    while offset < count {
        let len = (count - offset).min(DEVICE_BASIS_CHUNK);
        let mut refs = [first; DEVICE_BASIS_CHUNK];

        for (k, slot) in refs.iter_mut().take(len).enumerate() {
            *slot = &basis[offset + k];
        }

        let chunk_beta = if offset == 0 { beta } else { T::ONE };
        space.gemv_basis(
            &refs[..len],
            &coeffs[offset..offset + len],
            chunk_beta,
            y,
            scratch,
        )?;
        offset += len;
    }

    Ok(())
}

/// Execute `y -= sum_{j=0..count} coeffs[j] * basis[j]` via `space.gemv_basis` using
/// stack-allocated reference chunks and stack-negated coefficients (strictly zero heap
/// allocations!).
fn device_gemv_basis_sub_chunked<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized>(
    space: &S,
    basis: &[S::Vec],
    count: usize,
    coeffs: &[T],
    y: &mut S::Vec,
    scratch: &mut S::Scratch,
) -> Result<(), SolveError> {
    if count == 0 {
        return Ok(());
    }

    let first = &basis[0];
    let mut offset = 0usize;

    while offset < count {
        let len = (count - offset).min(DEVICE_BASIS_CHUNK);
        let mut refs = [first; DEVICE_BASIS_CHUNK];
        let mut neg = [T::ZERO; DEVICE_BASIS_CHUNK];

        for k in 0..len {
            refs[k] = &basis[offset + k];
            neg[k] = -coeffs[offset + k];
        }

        space.gemv_basis(&refs[..len], &neg[..len], T::ONE, y, scratch)?;
        offset += len;
    }

    Ok(())
}

/// Scale `src` by `1 / denom` into `dst` directly on the device (`dst = (1 / denom) * src`).
#[inline]
fn device_scale_div_real<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized>(
    space: &S,
    src: &S::Vec,
    denom: T::Real,
    dst: &mut S::Vec,
) -> Result<(), SolveError> {
    let inv = KernelScalar::div_fast(T::Real::ONE, denom);

    if !inv.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    space.axpby(T::from_real(inv), src, T::ZERO, dst)
}

/// Orthogonalize `w` on device against `basis[0..count]` using 2-pass DGKS CGS2, writing
/// projections into `proj_out[0..count]` and returning `(w_norm_in, h_next)`.
#[allow(clippy::too_many_arguments)]
fn device_dgks_orthogonalize<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized>(
    space: &S,
    basis: &[S::Vec],
    count: usize,
    w: &mut S::Vec,
    proj_out: &mut [T],
    dh_buf: &mut [T],
    scratch: &mut S::Scratch,
) -> Result<(T::Real, T::Real), SolveError> {
    let w_norm = space.norm2(w, scratch)?;

    if !w_norm.is_finite() {
        return Err(SolveError::NonFinite);
    }

    proj_out[..count].fill(T::ZERO);

    let dgks_eta = T::Real::from_f64(core::f64::consts::FRAC_1_SQRT_2);
    let mut cur_norm = w_norm;
    let mut h_next = w_norm;

    for pass in 0..2 {
        device_dot_many_chunked(space, basis, count, w, &mut dh_buf[..count], scratch)?;

        for &val in &dh_buf[..count] {
            if !val.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        if pass == 0 {
            proj_out[..count].copy_from_slice(&dh_buf[..count]);
        } else {
            for (slot, &d) in proj_out[..count].iter_mut().zip(&dh_buf[..count]) {
                *slot += d;
            }
        }

        device_gemv_basis_sub_chunked(space, basis, count, &dh_buf[..count], w, scratch)?;
        h_next = space.norm2(w, scratch)?;

        if !h_next.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if pass == 0 && h_next >= dgks_eta * cur_norm {
            break;
        }

        cur_norm = h_next;
    }

    Ok((w_norm, h_next))
}

fn apply_givens_col<T: KernelScalar>(
    h_col: &mut [T],
    rotations: &mut [Givens<T>],
    g: &mut [T],
    j: usize,
) -> Result<T::Real, SolveError> {
    for (i, rot) in rotations.iter().copied().enumerate().take(j) {
        let (h0, h1) = rot.apply_2(h_col[i], h_col[i + 1]);
        h_col[i] = h0;
        h_col[i + 1] = h1;
    }

    let (rot_j, r_jj) = Givens::lartg(h_col[j], h_col[j + 1]);

    if !r_jj.is_finite() || !rot_j.c.is_finite() || !rot_j.s.is_finite() {
        return Err(SolveError::NonFinite);
    }

    rotations[j] = rot_j;
    h_col[j] = r_jj;
    h_col[j + 1] = T::ZERO;

    let (g0, g1) = rot_j.apply_2(g[j], g[j + 1]);
    let res = g1.abs();

    if !g0.is_finite() || !res.is_finite() {
        return Err(SolveError::NonFinite);
    }

    g[j] = g0;
    g[j + 1] = g1;
    Ok(res)
}

fn solve_upper_triangular<T: KernelScalar>(
    h_cols: &[T],
    col_stride: usize,
    g: &[T],
    k: usize,
    y: &mut [T],
) -> Result<(), SolveError> {
    for i in (0..k).rev() {
        let mut sum = g[i];

        for col in (i + 1)..k {
            sum = Arithmetic::mul_add(-h_cols[col * col_stride + i], y[col], sum);
        }

        let diag = h_cols[i * col_stride + i];

        if !diag.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if diag == T::ZERO {
            return Err(SolveError::singular(i));
        }

        let yi = KernelScalar::div_fast(sum, diag);

        if !yi.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        y[i] = yi;
    }

    Ok(())
}

// ================================================================================================
// 1. Device-Resident Conjugate Gradient / Preconditioned Conjugate Gradient (`DeviceCg`)
// ================================================================================================

/// Reusable device-resident workspace for [`DeviceCg`] enabling **zero warm-loop heap
/// allocations** and zero per-solve device buffer allocations.
pub struct DeviceCgWorkspace<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized> {
    dim: usize,
    r: S::Vec,
    z: S::Vec,
    p: S::Vec,
    ap: S::Vec,
    scratch: S::Scratch,
    _marker: PhantomData<T>,
}

impl<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized> DeviceCgWorkspace<T, S> {
    /// Allocate device vectors and scratch for solving systems in `space`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if any device vector or scratch allocation fails.
    pub fn new(space: &S) -> Result<Self, SolveError> {
        Ok(Self {
            dim: space.dim(),
            r: space.alloc_zero()?,
            z: space.alloc_zero()?,
            p: space.alloc_zero()?,
            ap: space.alloc_zero()?,
            scratch: space.alloc_scratch()?,
            _marker: PhantomData,
        })
    }

    /// Logical vector dimension this workspace was allocated for.
    #[inline]
    pub const fn dim(&self) -> usize {
        self.dim
    }
}

/// Device-resident Preconditioned Conjugate Gradient (`CG` / `PCG`) solver operating directly on
/// [`DeviceVectorSpace`] handles with zero per-iteration host↔device vector copies.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeviceCg;

impl DeviceCg {
    /// Solve `A * x = b` directly on device vectors using a reusable [`DeviceCgWorkspace`] with
    /// **zero warm-loop heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `op`, `precond`, or `ws` dimensions mismatch `space.dim()`,
    /// `options` are invalid, tolerance scaling overflows, execution is cancelled, or any device
    /// kernel fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_workspace<T, S, A, P>(
        space: &S,
        op: &A,
        precond: &P,
        rhs: &S::Vec,
        x: &mut S::Vec,
        options: IterativeOptions<T::Real>,
        ws: &mut DeviceCgWorkspace<T, S>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError>
    where
        T: KernelScalar,
        S: DeviceVectorSpace<T> + ?Sized,
        A: DeviceLinOp<T, S> + ?Sized,
        P: DevicePreconditioner<T, S> + ?Sized,
    {
        space.check_cancelled()?;
        let n = space.dim();

        if op.nrows() != op.ncols() {
            return Err(SolveError::NonSquare);
        }

        if op.nrows() != n || precond.dim() != n || ws.dim != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (op.nrows(), 1),
            });
        }

        options.validate(false)?;

        if n == 0 {
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: T::Real::ZERO,
            });
        }

        let b_norm = space.norm2(rhs, &mut ws.scratch)?;

        if !b_norm.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: b_norm,
            });
        }

        let tol = crate::plan::compute_tolerance(options, b_norm)?;

        // r = b - A * x
        space.copy(rhs, &mut ws.r)?;
        op.apply_device(space, x, &mut ws.r, Accum::Add, -T::ONE, &mut ws.scratch)?;
        let mut res_norm = space.norm2(&ws.r, &mut ws.scratch)?;

        if !res_norm.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: res_norm,
            });
        }

        if res_norm <= tol {
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: res_norm,
            });
        }

        if options.max_iterations == 0 {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::MaxIterations,
                iterations: 0,
                last_residual: res_norm,
            });
        }

        // z = M^{-1} r, rz = <r, z>, p = z.
        let rz_t = precond.apply_and_dot_device(space, &ws.r, &mut ws.z, &mut ws.scratch)?;
        let mut rz = rz_t.real();

        if !rz.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: res_norm,
            });
        }

        if rz <= T::Real::ZERO {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NotPositiveDefinite,
                iterations: 0,
                last_residual: res_norm,
            });
        }

        space.copy(&ws.z, &mut ws.p)?;

        for iter in 1..=options.max_iterations {
            space.check_cancelled()?;

            // Fused `ap = A * p` and `pap = <p, ap>` (1 GPU command buffer on Metal/HIP).
            let pap_t = op.apply_and_dot_device(space, &ws.p, &mut ws.ap, &mut ws.scratch)?;
            let pap = pap_t.real();

            if !pap.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            if pap <= T::Real::ZERO {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NotPositiveDefinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            let alpha = KernelScalar::div_fast(rz, pap);

            if !alpha.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            // Fused `x += alpha * p`, `r -= alpha * ap`, and `||r||_2` (1 GPU kernel pass).
            res_norm = space.fused_cg_update_and_norm2(
                T::from_real(alpha),
                &ws.p,
                &ws.ap,
                x,
                &mut ws.r,
                &mut ws.scratch,
            )?;

            if !res_norm.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            if res_norm <= tol {
                // Verify true residual `b - A * x` on device before reporting convergence.
                space.copy(rhs, &mut ws.r)?;
                op.apply_device(space, x, &mut ws.r, Accum::Add, -T::ONE, &mut ws.scratch)?;
                res_norm = space.norm2(&ws.r, &mut ws.scratch)?;

                if !res_norm.is_finite() {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: iter,
                        last_residual: res_norm,
                    });
                }

                if res_norm <= tol {
                    return Ok(IterativeOutcome::Converged {
                        iterations: iter,
                        residual: res_norm,
                    });
                }
            }

            if iter == options.max_iterations {
                break;
            }

            let rz_new_t =
                precond.apply_and_dot_device(space, &ws.r, &mut ws.z, &mut ws.scratch)?;
            let rz_new = rz_new_t.real();

            if !rz_new.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            if rz_new <= T::Real::ZERO {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NotPositiveDefinite,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            let beta = KernelScalar::div_fast(rz_new, rz);

            if !beta.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: res_norm,
                });
            }

            space.axpby(T::ONE, &ws.z, T::from_real(beta), &mut ws.p)?;
            rz = rz_new;
        }

        Ok(IterativeOutcome::NotConverged {
            reason: TerminationReason::MaxIterations,
            iterations: options.max_iterations,
            last_residual: res_norm,
        })
    }

    /// Convenience one-shot solve allocating a [`DeviceCgWorkspace`] internally.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`DeviceCgWorkspace::new`] or [`Self::solve_with_workspace`].
    pub fn solve_in_place<T, S, A, P>(
        space: &S,
        op: &A,
        precond: &P,
        rhs: &S::Vec,
        x: &mut S::Vec,
        options: IterativeOptions<T::Real>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError>
    where
        T: KernelScalar,
        S: DeviceVectorSpace<T> + ?Sized,
        A: DeviceLinOp<T, S> + ?Sized,
        P: DevicePreconditioner<T, S> + ?Sized,
    {
        let mut ws = DeviceCgWorkspace::new(space)?;
        Self::solve_with_workspace(space, op, precond, rhs, x, options, &mut ws)
    }
}

// ================================================================================================
// 2. Device-Resident Restarted GMRES (`DeviceGmres`)
// ================================================================================================

/// Reusable device-resident workspace for [`DeviceGmres`] enabling **zero warm-loop heap
/// allocations** and batched `dot_many` / `gemv_basis` GPU passes.
pub struct DeviceGmresWorkspace<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized> {
    dim: usize,
    restart: usize,
    v_basis: Vec<S::Vec>,
    w: S::Vec,
    z: S::Vec,
    dx: S::Vec,
    h: Vec<T>,
    g: Vec<T>,
    y: Vec<T>,
    dh: Vec<T>,
    rotations: Vec<Givens<T>>,
    scratch: S::Scratch,
}

impl<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized> DeviceGmresWorkspace<T, S> {
    /// Allocate device basis vectors and host Hessenberg scratch for restart length `restart`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `restart == 0` or any device allocation fails.
    pub fn new(space: &S, restart: usize) -> Result<Self, SolveError> {
        if restart == 0 {
            return Err(SolveError::InvalidOption {
                name: "restart",
                requirement: "at least one",
            });
        }

        let dim = space.dim();
        let m = restart.min(dim.max(1));
        let mut v_basis = Vec::with_capacity(m + 1);

        for _ in 0..=m {
            v_basis.push(space.alloc_zero()?);
        }

        Ok(Self {
            dim,
            restart: m,
            v_basis,
            w: space.alloc_zero()?,
            z: space.alloc_zero()?,
            dx: space.alloc_zero()?,
            h: vec![T::ZERO; (m + 1) * m],
            g: vec![T::ZERO; m + 1],
            y: vec![T::ZERO; m],
            dh: vec![T::ZERO; m + 1],
            rotations: vec![Givens::IDENTITY; m],
            scratch: space.alloc_scratch()?,
        })
    }

    /// Logical vector dimension this workspace was allocated for.
    #[inline]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Maximum restart subspace dimension supported by this workspace.
    #[inline]
    pub const fn restart(&self) -> usize {
        self.restart
    }
}

/// Device-resident restarted right-preconditioned GMRES(`m`) solver.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeviceGmres;

impl DeviceGmres {
    /// Solve `A * x = b` directly on device vectors using a reusable [`DeviceGmresWorkspace`]
    /// with **zero warm-loop heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions mismatch, `options` are invalid, `ws.restart()` is
    /// smaller than the active restart cycle, execution is cancelled, or any device op fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_workspace<T, S, A, P>(
        space: &S,
        op: &A,
        precond: &P,
        rhs: &S::Vec,
        x: &mut S::Vec,
        options: IterativeOptions<T::Real>,
        ws: &mut DeviceGmresWorkspace<T, S>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError>
    where
        T: KernelScalar,
        S: DeviceVectorSpace<T> + ?Sized,
        A: DeviceLinOp<T, S> + ?Sized,
        P: DevicePreconditioner<T, S> + ?Sized,
    {
        space.check_cancelled()?;
        let n = space.dim();

        if op.nrows() != op.ncols() {
            return Err(SolveError::NonSquare);
        }

        if op.nrows() != n || precond.dim() != n || ws.dim != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (op.nrows(), 1),
            });
        }

        options.validate(true)?;

        if n == 0 {
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: T::Real::ZERO,
            });
        }

        let b_norm = space.norm2(rhs, &mut ws.scratch)?;

        if !b_norm.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: b_norm,
            });
        }

        let tol = crate::plan::compute_tolerance(options, b_norm)?;
        let m = options.cycle_len().min(n).min(ws.restart).max(1);
        let stride = ws.restart + 1;

        let mut total_iters = 0usize;
        let mut prev_cycle_beta = T::Real::ZERO;
        let mut stagnant_cycles = 0usize;

        loop {
            space.check_cancelled()?;
            space.copy(rhs, &mut ws.w)?;
            op.apply_device(space, x, &mut ws.w, Accum::Add, -T::ONE, &mut ws.scratch)?;

            let beta = space.norm2(&ws.w, &mut ws.scratch)?;

            if !beta.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: beta,
                });
            }

            if beta <= tol {
                return Ok(IterativeOutcome::Converged {
                    iterations: total_iters,
                    residual: beta,
                });
            }

            if total_iters >= options.max_iterations {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::MaxIterations,
                    iterations: total_iters,
                    last_residual: beta,
                });
            }

            if total_iters > 0
                && beta
                    >= prev_cycle_beta * (T::Real::ONE - T::Real::EPSILON * T::Real::from_f64(16.0))
            {
                stagnant_cycles += 1;

                if stagnant_cycles >= 3 {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::Stagnated,
                        iterations: total_iters,
                        last_residual: beta,
                    });
                }
            } else {
                stagnant_cycles = 0;
            }

            prev_cycle_beta = beta;
            let last_res = beta;

            device_scale_div_real(space, &ws.w, beta, &mut ws.v_basis[0])?;
            ws.g.fill(T::ZERO);
            ws.g[0] = T::from_real(beta);
            ws.h.fill(T::ZERO);

            let steps_this_cycle = m.min(options.max_iterations - total_iters);
            let mut steps_done = 0usize;

            for j in 0..steps_this_cycle {
                space.check_cancelled()?;
                total_iters += 1;

                precond.apply_device(space, &ws.v_basis[j], &mut ws.z, &mut ws.scratch)?;
                op.apply_device(
                    space,
                    &ws.z,
                    &mut ws.w,
                    Accum::Replace,
                    T::ONE,
                    &mut ws.scratch,
                )?;

                let h_col = &mut ws.h[j * stride..(j + 1) * stride];
                h_col[..=(j + 1)].fill(T::ZERO);

                let (w_norm, h_next) = match device_dgks_orthogonalize(
                    space,
                    &ws.v_basis,
                    j + 1,
                    &mut ws.w,
                    &mut h_col[..=j],
                    &mut ws.dh[..=j],
                    &mut ws.scratch,
                ) {
                    Ok(pair) => pair,
                    Err(err) => {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: crate::arnoldi::termination_reason(err),
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }
                };

                h_col[j + 1] = T::from_real(h_next);
                let happy_breakdown = h_next <= T::Real::EPSILON * w_norm;

                if h_next > T::Real::ZERO && !happy_breakdown {
                    device_scale_div_real(space, &ws.w, h_next, &mut ws.v_basis[j + 1])?;
                }

                let est_res = match apply_givens_col(h_col, &mut ws.rotations, &mut ws.g, j) {
                    Ok(r) => r,
                    Err(err) => {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: crate::arnoldi::termination_reason(err),
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }
                };

                steps_done = j + 1;

                if est_res <= tol || happy_breakdown {
                    break;
                }
            }

            if let Err(err) = solve_upper_triangular(&ws.h, stride, &ws.g, steps_done, &mut ws.y) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: crate::arnoldi::termination_reason(err),
                    iterations: total_iters,
                    last_residual: last_res,
                });
            }

            device_gemv_basis_chunked(
                space,
                &ws.v_basis,
                steps_done,
                &ws.y[..steps_done],
                T::ZERO,
                &mut ws.dx,
                &mut ws.scratch,
            )?;
            precond.apply_device(space, &ws.dx, &mut ws.z, &mut ws.scratch)?;
            space.axpy(T::ONE, &ws.z, x)?;
        }
    }

    /// Convenience one-shot solve allocating a [`DeviceGmresWorkspace`] internally.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`DeviceGmresWorkspace::new`] or
    /// [`Self::solve_with_workspace`].
    pub fn solve_in_place<T, S, A, P>(
        space: &S,
        op: &A,
        precond: &P,
        rhs: &S::Vec,
        x: &mut S::Vec,
        options: IterativeOptions<T::Real>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError>
    where
        T: KernelScalar,
        S: DeviceVectorSpace<T> + ?Sized,
        A: DeviceLinOp<T, S> + ?Sized,
        P: DevicePreconditioner<T, S> + ?Sized,
    {
        options.validate(true)?;
        let mut ws = DeviceGmresWorkspace::new(space, options.restart)?;
        Self::solve_with_workspace(space, op, precond, rhs, x, options, &mut ws)
    }
}

// ================================================================================================
// 3. Device-Resident Deflated Block GMRES (`DeviceBlockGmres`)
// ================================================================================================

/// Allocation-free convergence summary returned by [`DeviceBlockGmres::solve_with_workspace`].
#[must_use = "check convergence before using the iterates"]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceBlockOutcome<R: KernelReal> {
    /// Whether every right-hand side column met its tolerance.
    pub converged: bool,
    /// Termination reason when `converged == false`.
    pub reason: Option<TerminationReason>,
    /// Block iterations executed.
    pub iterations: usize,
    /// Maximum residual norm across all right-hand side columns.
    pub max_residual: R,
    /// Total linearly dependent or zero block columns deflated across the solve.
    pub deflated_columns: usize,
}

/// Reusable device-resident workspace for [`DeviceBlockGmres`] enabling **zero warm-loop heap
/// allocations** across multi-RHS solves.
pub struct DeviceBlockGmresWorkspace<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized> {
    dim: usize,
    nrhs: usize,
    restart: usize,
    max_h: usize,
    max_v: usize,
    v_basis: Vec<S::Vec>,
    r_all: Vec<S::Vec>,
    w_blk: Vec<S::Vec>,
    z_blk: Vec<S::Vec>,
    dx_tmp: S::Vec,
    r_qr: Vec<T>,
    g_qr: Vec<T>,
    y_ls: Vec<T>,
    r_col: Vec<T>,
    dh: Vec<T>,
    refl_vecs: Vec<T>,
    refl_tau: Vec<T::Real>,
    refl_end: Vec<usize>,
    tols: Vec<T::Real>,
    col_res: Vec<T::Real>,
    col_norms: Vec<T::Real>,
    active_idx: Vec<usize>,
    piv_used: Vec<bool>,
    scratch: S::Scratch,
}

impl<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized> DeviceBlockGmresWorkspace<T, S> {
    /// Allocate device basis slabs and host Householder QR workspace for `nrhs` right-hand sides
    /// and block restart length `restart`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `restart == 0` or any device allocation fails.
    pub fn new(space: &S, nrhs: usize, restart: usize) -> Result<Self, SolveError> {
        if restart == 0 {
            return Err(SolveError::InvalidOption {
                name: "restart",
                requirement: "at least one",
            });
        }

        let dim = space.dim();
        let max_h = restart.saturating_mul(nrhs).min(dim.max(1));
        let max_v = max_h.saturating_add(nrhs).min(dim.max(1));
        let refl_stride = nrhs.saturating_add(1);

        let mut v_basis = Vec::with_capacity(max_v);

        for _ in 0..max_v {
            v_basis.push(space.alloc_zero()?);
        }

        let mut r_all = Vec::with_capacity(nrhs);
        let mut w_blk = Vec::with_capacity(nrhs);
        let mut z_blk = Vec::with_capacity(nrhs);

        for _ in 0..nrhs {
            r_all.push(space.alloc_zero()?);
            w_blk.push(space.alloc_zero()?);
            z_blk.push(space.alloc_zero()?);
        }

        Ok(Self {
            dim,
            nrhs,
            restart,
            max_h,
            max_v,
            v_basis,
            r_all,
            w_blk,
            z_blk,
            dx_tmp: space.alloc_zero()?,
            r_qr: vec![T::ZERO; max_h * max_h],
            g_qr: vec![T::ZERO; max_v * nrhs.max(1)],
            y_ls: vec![T::ZERO; max_h * nrhs.max(1)],
            r_col: vec![T::ZERO; max_v],
            dh: vec![T::ZERO; max_v],
            refl_vecs: vec![T::ZERO; max_h * refl_stride],
            refl_tau: vec![T::Real::ZERO; max_h],
            refl_end: vec![0usize; max_h],
            tols: vec![T::Real::ZERO; nrhs],
            col_res: vec![T::Real::ZERO; nrhs],
            col_norms: vec![T::Real::ZERO; nrhs],
            active_idx: vec![0usize; nrhs],
            piv_used: vec![false; nrhs],
            scratch: space.alloc_scratch()?,
        })
    }

    /// Borrow the per-column residual norms from the most recent solve.
    #[inline]
    pub fn column_residuals(&self) -> &[T::Real] {
        &self.col_res
    }
}

/// Device-resident Deflated Block GMRES(`m`) solver for multi-RHS systems `A * X = B`.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeviceBlockGmres;

impl DeviceBlockGmres {
    /// Solve `A * x[c] = rhs[c]` for `c in 0..rhs.len()` directly on device vectors using a
    /// reusable [`DeviceBlockGmresWorkspace`] with **zero warm-loop heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions mismatch, `options` are invalid, execution is
    /// cancelled, or any device operation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_workspace<T, S, A, P>(
        space: &S,
        op: &A,
        precond: &P,
        rhs: &[S::Vec],
        x: &mut [S::Vec],
        options: IterativeOptions<T::Real>,
        ws: &mut DeviceBlockGmresWorkspace<T, S>,
    ) -> Result<DeviceBlockOutcome<T::Real>, SolveError>
    where
        T: KernelScalar,
        S: DeviceVectorSpace<T> + ?Sized,
        A: DeviceLinOp<T, S> + ?Sized,
        P: DevicePreconditioner<T, S> + ?Sized,
    {
        space.check_cancelled()?;
        let n = space.dim();
        let nrhs = rhs.len();

        if op.nrows() != op.ncols() {
            return Err(SolveError::NonSquare);
        }

        if op.nrows() != n || precond.dim() != n || ws.dim != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: (op.nrows(), nrhs),
            });
        }

        if x.len() != nrhs || ws.nrhs != nrhs {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: (n, x.len()),
            });
        }

        options.validate(true)?;

        if n == 0 || nrhs == 0 {
            return Ok(DeviceBlockOutcome {
                converged: true,
                reason: None,
                iterations: 0,
                max_residual: T::Real::ZERO,
                deflated_columns: 0,
            });
        }

        for c in 0..nrhs {
            let b_norm = space.norm2(&rhs[c], &mut ws.scratch)?;

            if !b_norm.is_finite() {
                ws.col_res.fill(T::Real::from_f64(f64::NAN));
                return Ok(DeviceBlockOutcome {
                    converged: false,
                    reason: Some(TerminationReason::NonFinite),
                    iterations: 0,
                    max_residual: T::Real::from_f64(f64::NAN),
                    deflated_columns: 0,
                });
            }

            ws.tols[c] = crate::plan::compute_tolerance(options, b_norm)?;
        }

        let cycle_restart = options.cycle_len().min(ws.restart).max(1);
        let max_h = ws.max_h;
        let max_v = ws.max_v;
        let refl_stride = nrhs + 1;
        let defl_tol = (T::Real::EPSILON * T::Real::from_f64(16.0))
            .max(options.rtol * T::Real::from_f64(1e-2))
            .min(T::Real::EPSILON.sqrt());

        let mut total_iters = 0usize;
        let mut deflated_columns = 0usize;
        let mut prev_cycle_beta = T::Real::ZERO;
        let mut stagnant_cycles = 0usize;

        loop {
            space.check_cancelled()?;
            let mut cycle_beta = T::Real::ZERO;
            let mut s_act = 0usize;
            let mut max_res = T::Real::ZERO;

            for c in 0..nrhs {
                space.copy(&rhs[c], &mut ws.r_all[c])?;
                op.apply_device(
                    space,
                    &x[c],
                    &mut ws.r_all[c],
                    Accum::Add,
                    -T::ONE,
                    &mut ws.scratch,
                )?;
                let rc = space.norm2(&ws.r_all[c], &mut ws.scratch)?;
                ws.col_res[c] = rc;

                if !rc.is_finite() {
                    return Ok(DeviceBlockOutcome {
                        converged: false,
                        reason: Some(TerminationReason::NonFinite),
                        iterations: total_iters,
                        max_residual: rc,
                        deflated_columns,
                    });
                }

                if rc > max_res {
                    max_res = rc;
                }

                cycle_beta = cycle_beta.hypot(rc);

                if rc > ws.tols[c] {
                    ws.active_idx[s_act] = c;
                    s_act += 1;
                }
            }

            if s_act == 0 {
                return Ok(DeviceBlockOutcome {
                    converged: true,
                    reason: None,
                    iterations: total_iters,
                    max_residual: max_res,
                    deflated_columns,
                });
            }

            if total_iters >= options.max_iterations {
                return Ok(DeviceBlockOutcome {
                    converged: false,
                    reason: Some(TerminationReason::MaxIterations),
                    iterations: total_iters,
                    max_residual: max_res,
                    deflated_columns,
                });
            }

            if total_iters > 0
                && cycle_beta
                    >= prev_cycle_beta * (T::Real::ONE - T::Real::EPSILON * T::Real::from_f64(16.0))
            {
                stagnant_cycles += 1;

                if stagnant_cycles >= 3 {
                    return Ok(DeviceBlockOutcome {
                        converged: false,
                        reason: Some(TerminationReason::Stagnated),
                        iterations: total_iters,
                        max_residual: max_res,
                        deflated_columns,
                    });
                }
            } else {
                stagnant_cycles = 0;
            }

            prev_cycle_beta = cycle_beta;

            // Pivoted thin QR of active residuals on device -> initial orthonormal block V_0.
            for slot in 0..s_act {
                let orig = ws.active_idx[slot];
                let cn = ws.col_res[orig];

                if cn == T::Real::ZERO {
                    ws.piv_used[slot] = true;
                    ws.col_norms[slot] = T::Real::ZERO;
                } else {
                    device_scale_div_real(space, &ws.r_all[orig], cn, &mut ws.w_blk[slot])?;
                    ws.piv_used[slot] = false;
                    ws.col_norms[slot] = T::Real::ONE;
                }
            }

            let mut p0 = 0usize;
            let max_rank = s_act.min(max_v);

            while p0 < max_rank {
                let mut best_slot = None;
                let mut best_norm = T::Real::ZERO;

                for slot in 0..s_act {
                    if !ws.piv_used[slot] && ws.col_norms[slot] > best_norm {
                        best_norm = ws.col_norms[slot];
                        best_slot = Some(slot);
                    }
                }

                let Some(piv) = best_slot else {
                    break;
                };

                if best_norm <= defl_tol {
                    break;
                }

                ws.piv_used[piv] = true;
                space.copy(&ws.w_blk[piv], &mut ws.dx_tmp)?;

                if p0 > 0 {
                    let (_, rem) = device_dgks_orthogonalize(
                        space,
                        &ws.v_basis,
                        p0,
                        &mut ws.dx_tmp,
                        &mut ws.r_col[..p0],
                        &mut ws.dh[..p0],
                        &mut ws.scratch,
                    )?;

                    if rem <= defl_tol {
                        continue;
                    }

                    device_scale_div_real(space, &ws.dx_tmp, rem, &mut ws.v_basis[p0])?;
                } else {
                    let rem = space.norm2(&ws.dx_tmp, &mut ws.scratch)?;

                    if rem <= defl_tol {
                        continue;
                    }

                    device_scale_div_real(space, &ws.dx_tmp, rem, &mut ws.v_basis[p0])?;
                }

                let new_idx = p0;
                p0 += 1;

                for slot in 0..s_act {
                    if ws.piv_used[slot] {
                        continue;
                    }

                    let proj = space.dot(&ws.v_basis[new_idx], &ws.w_blk[slot], &mut ws.scratch)?;
                    space.axpy(-proj, &ws.v_basis[new_idx], &mut ws.w_blk[slot])?;
                    ws.col_norms[slot] = space.norm2(&ws.w_blk[slot], &mut ws.scratch)?;
                }
            }

            deflated_columns += s_act - p0;

            if p0 == 0 {
                return Ok(DeviceBlockOutcome {
                    converged: false,
                    reason: Some(TerminationReason::Breakdown),
                    iterations: total_iters,
                    max_residual: max_res,
                    deflated_columns,
                });
            }

            // Initialize rotated RHS g_qr = [V_0^H R_act; 0] (`max_v × s_act`).
            ws.g_qr[..max_v * s_act].fill(T::ZERO);

            for slot in 0..s_act {
                let orig = ws.active_idx[slot];
                device_dot_many_chunked(
                    space,
                    &ws.v_basis,
                    p0,
                    &ws.r_all[orig],
                    &mut ws.g_qr[slot * max_v..slot * max_v + p0],
                    &mut ws.scratch,
                )?;
            }

            let mut v_cols = p0;
            let mut h_cols = 0usize;
            let steps_this_cycle = cycle_restart.min(options.max_iterations - total_iters);

            for _step in 0..steps_this_cycle {
                space.check_cancelled()?;
                let blk_start = h_cols;
                let avail = v_cols.saturating_sub(h_cols);
                let blk_width = avail.min(max_h.saturating_sub(h_cols));

                if blk_width == 0 {
                    break;
                }

                total_iters += 1;

                // Apply right preconditioner and operator across the active block on device.
                for c in 0..blk_width {
                    precond.apply_device(
                        space,
                        &ws.v_basis[blk_start + c],
                        &mut ws.z_blk[c],
                        &mut ws.scratch,
                    )?;
                    op.apply_device(
                        space,
                        &ws.z_blk[c],
                        &mut ws.w_blk[c],
                        Accum::Replace,
                        T::ONE,
                        &mut ws.scratch,
                    )?;
                }

                for c in 0..blk_width {
                    let j = h_cols;
                    ws.r_col[..max_v].fill(T::ZERO);

                    let (w_norm, h_next) = match device_dgks_orthogonalize(
                        space,
                        &ws.v_basis,
                        v_cols,
                        &mut ws.w_blk[c],
                        &mut ws.r_col[..v_cols],
                        &mut ws.dh[..v_cols],
                        &mut ws.scratch,
                    ) {
                        Ok(pair) => pair,
                        Err(err) => {
                            return Ok(DeviceBlockOutcome {
                                converged: false,
                                reason: Some(crate::arnoldi::termination_reason(err)),
                                iterations: total_iters,
                                max_residual: max_res,
                                deflated_columns,
                            });
                        }
                    };

                    if h_next > defl_tol * w_norm && v_cols < max_v {
                        device_scale_div_real(
                            space,
                            &ws.w_blk[c],
                            h_next,
                            &mut ws.v_basis[v_cols],
                        )?;
                        ws.r_col[v_cols] = T::from_real(h_next);
                        v_cols += 1;
                    } else if v_cols < n && h_next <= defl_tol * w_norm {
                        deflated_columns += 1;
                    }

                    // Apply previous Householder reflectors `0..j` to `r_col[0..v_cols]`.
                    for q in 0..j {
                        let tau_q = ws.refl_tau[q];

                        if tau_q == T::Real::ZERO {
                            continue;
                        }

                        let end_q = ws.refl_end[q];
                        let u_q = &ws.refl_vecs[q * refl_stride..q * refl_stride + (end_q - q)];
                        let mut dot = T::ZERO;

                        for (off, &uq) in u_q.iter().enumerate() {
                            dot = Arithmetic::mul_add(uq.conj(), ws.r_col[q + off], dot);
                        }

                        let scaled = dot.scale(tau_q);

                        for (off, &uq) in u_q.iter().enumerate() {
                            ws.r_col[q + off] = Arithmetic::mul_add(-uq, scaled, ws.r_col[q + off]);
                        }
                    }

                    // Householder reflector `j` eliminating `r_col[j+1..v_cols]`.
                    let len = v_cols - j;
                    ws.refl_end[j] = v_cols;

                    if len <= 1 {
                        ws.refl_tau[j] = T::Real::ZERO;
                    } else {
                        let mut tail_sq = T::Real::ZERO;

                        for &val in &ws.r_col[(j + 1)..v_cols] {
                            tail_sq += val.abs_sq();
                        }

                        let tail_norm = tail_sq.sqrt();

                        if tail_norm == T::Real::ZERO {
                            ws.refl_tau[j] = T::Real::ZERO;
                        } else {
                            let x0 = ws.r_col[j];
                            let x0_abs = x0.abs();
                            let x_norm = x0_abs.hypot(tail_norm);
                            let phase = if x0_abs == T::Real::ZERO {
                                T::ONE
                            } else {
                                x0.scale(KernelScalar::div_fast(T::Real::ONE, x0_abs))
                            };
                            let beta = -phase.scale(x_norm);
                            let v0 = x0 - beta;

                            let u_j = &mut ws.refl_vecs[j * refl_stride..j * refl_stride + len];
                            u_j[0] = T::ONE;
                            let mut u_sq = T::Real::ONE;

                            for k in 1..len {
                                let uk = KernelScalar::div_fast(ws.r_col[j + k], v0);
                                u_j[k] = uk;
                                u_sq += uk.abs_sq();
                            }

                            let tau_j = KernelScalar::div_fast(T::Real::from_f64(2.0), u_sq);
                            ws.refl_tau[j] = tau_j;
                            ws.r_col[j] = beta;

                            for slot in &mut ws.r_col[j + 1..v_cols] {
                                *slot = T::ZERO;
                            }

                            for slot in 0..s_act {
                                let g_col = &mut ws.g_qr[slot * max_v..(slot + 1) * max_v];
                                let mut dot = T::ZERO;

                                for (off, &uj) in u_j.iter().enumerate() {
                                    dot = Arithmetic::mul_add(uj.conj(), g_col[j + off], dot);
                                }

                                let scaled = dot.scale(tau_j);

                                for (off, &uj) in u_j.iter().enumerate() {
                                    g_col[j + off] =
                                        Arithmetic::mul_add(-uj, scaled, g_col[j + off]);
                                }
                            }
                        }
                    }

                    for i in 0..=j {
                        ws.r_qr[j * max_h + i] = ws.r_col[i];
                    }

                    h_cols += 1;
                }

                // Check estimated residual across active columns.
                let mut all_est_converged = true;

                for slot in 0..s_act {
                    let orig = ws.active_idx[slot];
                    let mut est_sq = T::Real::ZERO;

                    for r in h_cols..v_cols {
                        est_sq += ws.g_qr[slot * max_v + r].abs_sq();
                    }

                    if est_sq.sqrt() > ws.tols[orig] {
                        all_est_converged = false;
                        break;
                    }
                }

                if all_est_converged || h_cols == max_h {
                    break;
                }
            }

            // Solve triangular least-squares for each active RHS and update x[orig] on device.
            for slot in 0..s_act {
                let orig = ws.active_idx[slot];
                let g_col = &ws.g_qr[slot * max_v..slot * max_v + h_cols];
                let y_col = &mut ws.y_ls[slot * max_h..slot * max_h + h_cols];

                if let Err(err) = solve_upper_triangular(&ws.r_qr, max_h, g_col, h_cols, y_col) {
                    return Ok(DeviceBlockOutcome {
                        converged: false,
                        reason: Some(crate::arnoldi::termination_reason(err)),
                        iterations: total_iters,
                        max_residual: max_res,
                        deflated_columns,
                    });
                }

                device_gemv_basis_chunked(
                    space,
                    &ws.v_basis,
                    h_cols,
                    y_col,
                    T::ZERO,
                    &mut ws.dx_tmp,
                    &mut ws.scratch,
                )?;
                precond.apply_device(space, &ws.dx_tmp, &mut ws.z_blk[0], &mut ws.scratch)?;
                space.axpy(T::ONE, &ws.z_blk[0], &mut x[orig])?;
            }
        }
    }

    /// Convenience one-shot solve returning a [`BlockIterativeOutcome`].
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from workspace creation or [`Self::solve_with_workspace`].
    pub fn solve_in_place<T, S, A, P>(
        space: &S,
        op: &A,
        precond: &P,
        rhs: &[S::Vec],
        x: &mut [S::Vec],
        options: IterativeOptions<T::Real>,
    ) -> Result<BlockIterativeOutcome<T::Real>, SolveError>
    where
        T: KernelScalar,
        S: DeviceVectorSpace<T> + ?Sized,
        A: DeviceLinOp<T, S> + ?Sized,
        P: DevicePreconditioner<T, S> + ?Sized,
    {
        options.validate(true)?;
        let mut ws = DeviceBlockGmresWorkspace::new(space, rhs.len(), options.restart)?;
        let out = Self::solve_with_workspace(space, op, precond, rhs, x, options, &mut ws)?;
        let col_res = ws.column_residuals().to_vec();

        if out.converged {
            Ok(BlockIterativeOutcome::Converged {
                iterations: out.iterations,
                column_residuals: col_res,
                deflated_columns: out.deflated_columns,
            })
        } else {
            Ok(BlockIterativeOutcome::NotConverged {
                reason: out.reason.unwrap_or(TerminationReason::MaxIterations),
                iterations: out.iterations,
                column_residuals: col_res,
                deflated_columns: out.deflated_columns,
            })
        }
    }
}

// ================================================================================================
// 4. Device-Resident Thick-Restart Lanczos (`DeviceLanczos`)
// ================================================================================================

/// Converged (or best-available) device-resident eigenpairs returned by [`DeviceLanczos`].
pub struct DeviceSymmetricEigenResult<T: KernelScalar, V> {
    /// Real eigenvalues ordered according to [`SparseEigenOptions::which`].
    pub eigenvalues: Vec<T::Real>,
    /// Device-resident orthonormal eigenvectors corresponding to `eigenvalues`.
    pub eigenvectors: Vec<V>,
    /// True Euclidean residual norms `||A v_j - λ_j v_j||_2` computed directly on device.
    pub residuals: Vec<T::Real>,
    /// Number of returned eigenpairs meeting the requested residual tolerance.
    pub converged: usize,
    /// Number of restart cycles executed.
    pub restarts: usize,
}

impl<T: KernelScalar, V> DeviceSymmetricEigenResult<T, V> {
    /// Return `true` when all requested eigenpairs met tolerance.
    #[inline]
    pub fn all_converged(&self) -> bool {
        self.converged >= self.eigenvalues.len()
    }

    /// Download device-resident eigenvectors into a host [`SymmetricEigenResult<T>`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if downloading any eigenvector fails.
    pub fn to_host<S: DeviceVectorSpace<T, Vec = V> + ?Sized>(
        &self,
        space: &S,
    ) -> Result<SymmetricEigenResult<T>, SolveError> {
        let n = space.dim();
        let nev = self.eigenvectors.len();
        let mut evecs = Mat::try_zeros(n, nev)?;
        let mut host_col = vec![T::ZERO; n];

        for (c, vec_c) in self.eigenvectors.iter().enumerate() {
            space.download(vec_c, &mut host_col)?;

            for (r, &val) in host_col.iter().enumerate() {
                evecs[(r, c)] = val;
            }
        }

        Ok(SymmetricEigenResult {
            eigenvalues: self.eigenvalues.clone(),
            eigenvectors: evecs,
            residuals: self.residuals.clone(),
            converged: self.converged,
            restarts: self.restarts,
        })
    }
}

/// Reusable workspace for [`DeviceLanczos`].
pub struct DeviceLanczosWorkspace<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized> {
    dim: usize,
    ncv: usize,
    v_basis: Vec<S::Vec>,
    v_scratch: Vec<S::Vec>,
    w: S::Vec,
    proj_buf: Vec<T>,
    dh_buf: Vec<T>,
    coeffs_t: Vec<T>,
    h_mat: Vec<T::Real>,
    scratch: S::Scratch,
}

impl<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized> DeviceLanczosWorkspace<T, S> {
    /// Allocate device basis slabs for subspace dimension `ncv`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `ncv == 0` or any device allocation fails.
    pub fn new(space: &S, ncv: usize) -> Result<Self, SolveError> {
        if ncv == 0 {
            return Err(SolveError::InvalidOption {
                name: "ncv",
                requirement: "at least one",
            });
        }

        let dim = space.dim();
        let m = ncv.min(dim.max(1));
        let mut v_basis = Vec::with_capacity(m + 1);
        let mut v_scratch = Vec::with_capacity(m);

        for _ in 0..=m {
            v_basis.push(space.alloc_zero()?);
        }

        for _ in 0..m {
            v_scratch.push(space.alloc_zero()?);
        }

        Ok(Self {
            dim,
            ncv: m,
            v_basis,
            v_scratch,
            w: space.alloc_zero()?,
            proj_buf: vec![T::ZERO; m],
            dh_buf: vec![T::ZERO; m],
            coeffs_t: vec![T::ZERO; m],
            h_mat: vec![T::Real::ZERO; m * m],
            scratch: space.alloc_scratch()?,
        })
    }
}

/// Device-resident Wu–Simon Thick-Restart Lanczos eigensolver for symmetric / Hermitian
/// [`DeviceLinOp`] operators.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeviceLanczos;

#[allow(clippy::too_many_arguments)]
fn generate_device_orthogonal_unit<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized>(
    space: &S,
    basis: &[S::Vec],
    cols: usize,
    dst: &mut S::Vec,
    proj: &mut [T],
    dh: &mut [T],
    scratch: &mut S::Scratch,
    rng: &mut DetRng,
) -> Result<bool, SolveError> {
    let n = space.dim();
    let eps = T::Real::EPSILON;
    let mut host_tmp = vec![T::ZERO; n];

    for _attempt in 0..4 {
        rng.fill_scalar(&mut host_tmp);
        space.upload(&host_tmp, dst)?;
        let init_norm = space.norm2(dst, scratch)?;

        if init_norm == T::Real::ZERO {
            continue;
        }

        let (_, rem) = device_dgks_orthogonalize(space, basis, cols, dst, proj, dh, scratch)?;

        if rem > eps * init_norm * T::Real::from_f64(16.0) {
            let inv = KernelScalar::div_fast(T::Real::ONE, rem);
            space.scale(T::from_real(inv), dst)?;
            return Ok(true);
        }
    }

    Ok(false)
}

impl DeviceLanczos {
    /// Compute `options.nev` symmetric/Hermitian eigenpairs directly on device using a reusable
    /// [`DeviceLanczosWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `op` is non-square, dimensions mismatch, options are invalid,
    /// execution is cancelled, or any device op / projected eigensolve fails.
    pub fn solve_with_workspace<T, S, A>(
        space: &S,
        op: &A,
        v0: Option<&S::Vec>,
        options: SparseEigenOptions<T::Real>,
        ws: &mut DeviceLanczosWorkspace<T, S>,
    ) -> Result<DeviceSymmetricEigenResult<T, S::Vec>, SolveError>
    where
        T: KernelScalar,
        S: DeviceVectorSpace<T> + ?Sized,
        A: DeviceLinOp<T, S> + ?Sized,
    {
        space.check_cancelled()?;
        let n = space.dim();

        if op.nrows() != op.ncols() {
            return Err(SolveError::NonSquare);
        }

        if op.nrows() != n || ws.dim != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: (op.nrows(), op.ncols()),
            });
        }

        let nev = options.nev;
        let m = options.validate_and_choose_ncv(n)?;

        if m > ws.ncv {
            return Err(SolveError::InvalidOption {
                name: "ncv",
                requirement: "less than or equal to workspace ncv",
            });
        }

        let eps = T::Real::EPSILON;
        let mut rng = DetRng::new(0x51a7_9c3d_2e1b_4f09);

        if let Some(init) = v0 {
            let norm = space.norm2(init, &mut ws.scratch)?;

            if !norm.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if norm == T::Real::ZERO {
                return Err(SolveError::InvalidOption {
                    name: "v0",
                    requirement: "nonzero initial vector",
                });
            }

            device_scale_div_real(space, init, norm, &mut ws.v_basis[0])?;
        } else {
            let mut host_v0 = vec![T::ZERO; n];
            rng.fill_scalar(&mut host_v0);
            space.upload(&host_v0, &mut ws.v_basis[0])?;
            let norm = space.norm2(&ws.v_basis[0], &mut ws.scratch)?;
            space.scale(
                T::from_real(KernelScalar::div_fast(T::Real::ONE, norm)),
                &mut ws.v_basis[0],
            )?;
        }

        ws.h_mat.fill(T::Real::ZERO);
        let mut start_step = 0usize;
        let mut restarts = 0usize;

        loop {
            space.check_cancelled()?;
            let mut active_m = m;
            let mut beta_m = T::Real::ZERO;

            for j in start_step..m {
                space.check_cancelled()?;
                op.apply_device(
                    space,
                    &ws.v_basis[j],
                    &mut ws.w,
                    Accum::Replace,
                    T::ONE,
                    &mut ws.scratch,
                )?;

                let (w_norm, beta_next) = device_dgks_orthogonalize(
                    space,
                    &ws.v_basis,
                    j + 1,
                    &mut ws.w,
                    &mut ws.proj_buf[..=j],
                    &mut ws.dh_buf[..=j],
                    &mut ws.scratch,
                )?;

                ws.h_mat[j * m + j] = ws.proj_buf[j].real();
                let invariant =
                    beta_next <= eps * w_norm.max(T::Real::ONE) * T::Real::from_f64(16.0);

                if j + 1 < m {
                    if invariant {
                        ws.h_mat[(j + 1) * m + j] = T::Real::ZERO;
                        ws.h_mat[j * m + (j + 1)] = T::Real::ZERO;
                        let (prefix, rest) = ws.v_basis.split_at_mut(j + 1);
                        let ok = generate_device_orthogonal_unit(
                            space,
                            prefix,
                            j + 1,
                            &mut rest[0],
                            &mut ws.proj_buf[..=j],
                            &mut ws.dh_buf[..=j],
                            &mut ws.scratch,
                            &mut rng,
                        )?;

                        if !ok {
                            active_m = j + 1;
                            beta_m = T::Real::ZERO;
                            break;
                        }
                    } else {
                        ws.h_mat[(j + 1) * m + j] = beta_next;
                        ws.h_mat[j * m + (j + 1)] = beta_next;
                        device_scale_div_real(space, &ws.w, beta_next, &mut ws.v_basis[j + 1])?;
                    }
                } else if invariant {
                    beta_m = T::Real::ZERO;
                } else {
                    beta_m = beta_next;
                    device_scale_div_real(space, &ws.w, beta_next, &mut ws.v_basis[m])?;
                }
            }

            let mut h_sub = vec![T::Real::ZERO; active_m * active_m];
            let mut h_norm_sq = T::Real::ZERO;

            for c in 0..active_m {
                for r in 0..active_m {
                    let val = ws.h_mat[c * m + r];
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

            let done = converged_count == nev
                || active_m < m
                || m == n
                || restarts >= options.max_restarts;

            if done {
                let out_k = nev.min(active_m);
                let mut out_evals = Vec::with_capacity(out_k);
                let mut out_evecs = Vec::with_capacity(out_k);
                let mut out_res = Vec::with_capacity(out_k);
                let mut true_converged = 0usize;

                for &idx in order.iter().take(out_k) {
                    let lambda = ritz_vals[idx];
                    out_evals.push(lambda);

                    for r in 0..active_m {
                        ws.coeffs_t[r] = T::from_real(ritz_vecs[idx * active_m + r]);
                    }

                    let mut evec = space.alloc_zero()?;
                    device_gemv_basis_chunked(
                        space,
                        &ws.v_basis,
                        active_m,
                        &ws.coeffs_t[..active_m],
                        T::ZERO,
                        &mut evec,
                        &mut ws.scratch,
                    )?;

                    let vn = space.norm2(&evec, &mut ws.scratch)?;

                    if vn > T::Real::ZERO {
                        space.scale(
                            T::from_real(KernelScalar::div_fast(T::Real::ONE, vn)),
                            &mut evec,
                        )?;
                    }

                    op.apply_device(
                        space,
                        &evec,
                        &mut ws.w,
                        Accum::Replace,
                        T::ONE,
                        &mut ws.scratch,
                    )?;
                    space.axpy(T::from_real(-lambda), &evec, &mut ws.w)?;
                    let true_res = space.norm2(&ws.w, &mut ws.scratch)?;
                    out_res.push(true_res);

                    if true_res <= options.tol * lambda.abs().max(h_norm) {
                        true_converged += 1;
                    }

                    out_evecs.push(evec);
                }

                return Ok(DeviceSymmetricEigenResult {
                    eigenvalues: out_evals,
                    eigenvectors: out_evecs,
                    residuals: out_res,
                    converged: true_converged,
                    restarts,
                });
            }

            // Wu–Simon thick restart directly on device.
            let extra = ((m - nev) / 2).max(1);
            let k = (nev + extra).min(m - 1);

            for (new_j, &idx) in order.iter().take(k).enumerate() {
                for r in 0..m {
                    ws.coeffs_t[r] = T::from_real(ritz_vecs[idx * m + r]);
                }

                device_gemv_basis_chunked(
                    space,
                    &ws.v_basis,
                    m,
                    &ws.coeffs_t[..m],
                    T::ZERO,
                    &mut ws.v_scratch[new_j],
                    &mut ws.scratch,
                )?;
            }

            for new_j in 0..k {
                space.copy(&ws.v_scratch[new_j], &mut ws.v_basis[new_j])?;
            }

            if beta_m == T::Real::ZERO {
                let (prefix, rest) = ws.v_basis.split_at_mut(k);
                let ok = generate_device_orthogonal_unit(
                    space,
                    prefix,
                    k,
                    &mut rest[0],
                    &mut ws.proj_buf[..k],
                    &mut ws.dh_buf[..k],
                    &mut ws.scratch,
                    &mut rng,
                )?;

                if !ok {
                    restarts += 1;
                    continue;
                }
            } else {
                let (left, right) = ws.v_basis.split_at_mut(m);
                space.copy(&right[0], &mut left[k])?;
            }

            ws.h_mat.fill(T::Real::ZERO);

            for (new_j, &idx) in order.iter().take(k).enumerate() {
                let res_entry = beta_m * ritz_vecs[idx * m + (m - 1)];
                ws.h_mat[new_j * m + new_j] = ritz_vals[idx];
                ws.h_mat[k * m + new_j] = res_entry;
                ws.h_mat[new_j * m + k] = res_entry;
            }

            start_step = k;
            restarts += 1;
        }
    }

    /// Convenience one-shot solve allocating a [`DeviceLanczosWorkspace`] internally.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from workspace allocation or [`Self::solve_with_workspace`].
    pub fn solve<T, S, A>(
        space: &S,
        op: &A,
        v0: Option<&S::Vec>,
        options: SparseEigenOptions<T::Real>,
    ) -> Result<DeviceSymmetricEigenResult<T, S::Vec>, SolveError>
    where
        T: KernelScalar,
        S: DeviceVectorSpace<T> + ?Sized,
        A: DeviceLinOp<T, S> + ?Sized,
    {
        let m = options.validate_and_choose_ncv(space.dim())?;
        let mut ws = DeviceLanczosWorkspace::new(space, m)?;
        Self::solve_with_workspace(space, op, v0, options, &mut ws)
    }
}

// ================================================================================================
// 5. Device-Resident Stewart Krylov–Schur (`DeviceKrylovSchur`)
// ================================================================================================

/// Converged (or best-available) device-resident eigenpairs returned by [`DeviceKrylovSchur`].
pub struct DeviceKrylovSchurResult<T: KernelScalar, V> {
    /// Computed complex eigenvalues `λ_j` ordered according to options.
    pub eigenvalues: Vec<Complex<T::Real>>,
    /// Real part of each device-resident right eigenvector (or the full complex eigenvector when
    /// `T` is already complex).
    pub right_eigenvectors_re: Vec<V>,
    /// Imaginary part of each device-resident right eigenvector when `T` is real and complex
    /// conjugate eigenpairs occur (`None` when `T` is complex).
    pub right_eigenvectors_im: Option<Vec<V>>,
    /// True Euclidean residual norms `||A v_j - λ_j v_j||_2` computed directly on device.
    pub right_residuals: Vec<T::Real>,
    /// Number of right eigenpairs meeting tolerance.
    pub converged: usize,
    /// Number of Krylov–Schur restart cycles executed.
    pub restarts: usize,
}

impl<T: KernelScalar, V> DeviceKrylovSchurResult<T, V> {
    /// Return `true` when all requested eigenpairs met tolerance.
    #[inline]
    pub fn all_converged(&self) -> bool {
        self.converged >= self.eigenvalues.len()
    }

    /// Download device-resident right eigenvectors into a host complex matrix `n × nev`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if downloading any vector fails.
    pub fn download_right_eigenvectors<S: DeviceVectorSpace<T, Vec = V> + ?Sized>(
        &self,
        space: &S,
    ) -> Result<Mat<Complex<T::Real>>, SolveError> {
        let n = space.dim();
        let k = self.eigenvalues.len();
        let mut mat = Mat::try_zeros(n, k)?;
        let mut tmp_re = vec![T::ZERO; n];
        let mut tmp_im = vec![T::ZERO; n];

        for j in 0..k {
            space.download(&self.right_eigenvectors_re[j], &mut tmp_re)?;

            if let Some(ref im_vecs) = self.right_eigenvectors_im {
                space.download(&im_vecs[j], &mut tmp_im)?;

                for r in 0..n {
                    mat[(r, j)] = Complex::from_cartesian(tmp_re[r].real(), tmp_im[r].real());
                }
            } else {
                for r in 0..n {
                    mat[(r, j)] = to_complex(tmp_re[r]);
                }
            }
        }

        Ok(mat)
    }
}

/// Reusable device-resident workspace for [`DeviceKrylovSchur`].
pub struct DeviceKrylovSchurWorkspace<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized> {
    dim: usize,
    ncv: usize,
    v_basis: Vec<S::Vec>,
    v_scratch: Vec<S::Vec>,
    w: S::Vec,
    w_aux: S::Vec,
    proj_buf: Vec<T>,
    dh_buf: Vec<T>,
    h_mat: Vec<T>,
    scratch: S::Scratch,
}

impl<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized> DeviceKrylovSchurWorkspace<T, S> {
    /// Allocate device basis slabs for Krylov subspace dimension `ncv`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `ncv == 0` or any device allocation fails.
    pub fn new(space: &S, ncv: usize) -> Result<Self, SolveError> {
        if ncv == 0 {
            return Err(SolveError::InvalidOption {
                name: "ncv",
                requirement: "at least one",
            });
        }

        let dim = space.dim();
        let m = ncv.min(dim.max(1));
        let mut v_basis = Vec::with_capacity(m + 1);
        let mut v_scratch = Vec::with_capacity(m);

        for _ in 0..=m {
            v_basis.push(space.alloc_zero()?);
        }

        for _ in 0..m {
            v_scratch.push(space.alloc_zero()?);
        }

        Ok(Self {
            dim,
            ncv: m,
            v_basis,
            v_scratch,
            w: space.alloc_zero()?,
            w_aux: space.alloc_zero()?,
            proj_buf: vec![T::ZERO; m],
            dh_buf: vec![T::ZERO; m],
            h_mat: vec![T::ZERO; m * m],
            scratch: space.alloc_scratch()?,
        })
    }
}

/// Device-resident Stewart (2001) Krylov–Schur eigensolver for general non-symmetric /
/// non-Hermitian [`DeviceLinOp`] operators.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeviceKrylovSchur;

fn choose_krylov_schur_ncv<R: KernelReal>(
    options: &KrylovSchurOptions<R>,
    n: usize,
) -> Result<usize, SolveError> {
    if n == 0 {
        return Err(SolveError::InvalidOption {
            name: "dim",
            requirement: "at least one",
        });
    }

    if options.nev == 0 || options.nev > n {
        return Err(SolveError::InvalidOption {
            name: "nev",
            requirement: "between 1 and operator dimension",
        });
    }

    if !options.tol.is_finite() || options.tol < R::ZERO {
        return Err(SolveError::InvalidOption {
            name: "tol",
            requirement: "finite and nonnegative",
        });
    }

    if let Some(sigma) = options.shift
        && !sigma.is_finite()
    {
        return Err(SolveError::NonFinite);
    }

    let m = if options.ncv == 0 {
        n.min((2 * options.nev + 2).max(20))
    } else {
        if options.ncv < options.nev || (options.nev < n && options.ncv <= options.nev) {
            return Err(SolveError::InvalidOption {
                name: "ncv",
                requirement: "greater than nev (or equal to operator dimension)",
            });
        }

        options.ncv.min(n)
    };

    Ok(m)
}

impl DeviceKrylovSchur {
    /// Compute `options.nev` general eigenpairs directly on device using a reusable
    /// [`DeviceKrylovSchurWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `op` is non-square, dimensions mismatch, options are invalid,
    /// execution is cancelled, or any device op / projected Schur step fails.
    pub fn solve_with_workspace<T, S, A>(
        space: &S,
        op: &A,
        v0: Option<&S::Vec>,
        options: KrylovSchurOptions<T::Real>,
        ws: &mut DeviceKrylovSchurWorkspace<T, S>,
    ) -> Result<DeviceKrylovSchurResult<T, S::Vec>, SolveError>
    where
        T: KernelScalar,
        S: DeviceVectorSpace<T> + ?Sized,
        A: DeviceLinOp<T, S> + ?Sized,
    {
        space.check_cancelled()?;
        let n = space.dim();

        if op.nrows() != op.ncols() {
            return Err(SolveError::NonSquare);
        }

        if op.nrows() != n || ws.dim != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: (op.nrows(), op.ncols()),
            });
        }

        let nev = options.nev;
        let m = choose_krylov_schur_ncv(&options, n)?;

        if m > ws.ncv {
            return Err(SolveError::InvalidOption {
                name: "ncv",
                requirement: "less than or equal to workspace ncv",
            });
        }

        let eps = T::Real::EPSILON;
        let mut rng = DetRng::new(0x7c3e_29a1_8b45_d617);

        if let Some(init) = v0 {
            let norm = space.norm2(init, &mut ws.scratch)?;

            if !norm.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if norm == T::Real::ZERO {
                return Err(SolveError::InvalidOption {
                    name: "v0",
                    requirement: "nonzero initial vector",
                });
            }

            device_scale_div_real(space, init, norm, &mut ws.v_basis[0])?;
        } else {
            let mut host_v0 = vec![T::ZERO; n];
            rng.fill_scalar(&mut host_v0);
            space.upload(&host_v0, &mut ws.v_basis[0])?;
            let norm = space.norm2(&ws.v_basis[0], &mut ws.scratch)?;
            space.scale(
                T::from_real(KernelScalar::div_fast(T::Real::ONE, norm)),
                &mut ws.v_basis[0],
            )?;
        }

        ws.h_mat.fill(T::ZERO);
        let mut start_step = 0usize;
        let mut restarts = 0usize;

        loop {
            space.check_cancelled()?;
            let mut active_m = m;
            let mut beta_m = T::Real::ZERO;

            for j in start_step..m {
                space.check_cancelled()?;
                op.apply_device(
                    space,
                    &ws.v_basis[j],
                    &mut ws.w,
                    Accum::Replace,
                    T::ONE,
                    &mut ws.scratch,
                )?;

                ws.h_mat[j * m..j * m + j + 1].fill(T::ZERO);
                let (w_norm, beta_next) = device_dgks_orthogonalize(
                    space,
                    &ws.v_basis,
                    j + 1,
                    &mut ws.w,
                    &mut ws.proj_buf[..=j],
                    &mut ws.dh_buf[..=j],
                    &mut ws.scratch,
                )?;

                ws.h_mat[j * m..j * m + j + 1].copy_from_slice(&ws.proj_buf[..=j]);
                let invariant =
                    beta_next <= eps * w_norm.max(T::Real::ONE) * T::Real::from_f64(16.0);

                if j + 1 < m {
                    if invariant {
                        ws.h_mat[j * m + (j + 1)] = T::ZERO;
                        let (prefix, rest) = ws.v_basis.split_at_mut(j + 1);
                        let ok = generate_device_orthogonal_unit(
                            space,
                            prefix,
                            j + 1,
                            &mut rest[0],
                            &mut ws.proj_buf[..=j],
                            &mut ws.dh_buf[..=j],
                            &mut ws.scratch,
                            &mut rng,
                        )?;

                        if !ok {
                            active_m = j + 1;
                            beta_m = T::Real::ZERO;
                            break;
                        }
                    } else {
                        ws.h_mat[j * m + (j + 1)] = T::from_real(beta_next);
                        device_scale_div_real(space, &ws.w, beta_next, &mut ws.v_basis[j + 1])?;
                    }
                } else if invariant {
                    beta_m = T::Real::ZERO;
                } else {
                    beta_m = beta_next;
                    device_scale_div_real(space, &ws.w, beta_next, &mut ws.v_basis[m])?;
                }
            }

            let mut t_mat = vec![T::ZERO; active_m * active_m];
            let mut h_norm_sq = T::Real::ZERO;

            for c in 0..active_m {
                for r in 0..active_m {
                    let val = ws.h_mat[c * m + r];
                    t_mat[c * active_m + r] = val;
                    h_norm_sq += val.abs_sq();
                }
            }

            let h_norm = h_norm_sq.sqrt().max(T::Real::ONE);
            let extra = ((active_m.saturating_sub(nev)) / 2).max(1);
            let k_want = if active_m > nev {
                (nev + extra).min(active_m - 1)
            } else {
                active_m
            };

            let SmallOrderedSchur { u, k_keep } = small_schur_and_order_with_shift(
                &mut t_mat,
                active_m,
                k_want,
                options.which,
                options.shift,
            )?;

            let SmallSchurEigenpairs {
                eigenvalues: eigs,
                eigenvectors: z_ritz,
            } = small_schur_right_eigenvectors(&t_mat, &u, active_m);

            let mut order: Vec<usize> = (0..active_m).collect();
            order.sort_by(|&a, &b| {
                compare_complex_target(eigs[a], eigs[b], options.which, options.shift)
            });

            let mut est_converged = 0usize;

            for &idx in order.iter().take(nev) {
                let last_comp = z_ritz[idx * active_m + (active_m - 1)];
                let est_res = beta_m * last_comp.abs();
                let scale = eigs[idx].abs().max(h_norm);

                if est_res <= options.tol * scale {
                    est_converged += 1;
                }
            }

            let must_stop = active_m < m
                || m == n
                || restarts >= options.max_restarts
                || k_keep == 0
                || k_keep >= active_m;

            if est_converged == nev || must_stop {
                let out_k = nev.min(active_m);
                let mut out_eigs = Vec::with_capacity(out_k);
                let mut out_re = Vec::with_capacity(out_k);
                let mut out_im = if T::IS_REAL {
                    Some(Vec::with_capacity(out_k))
                } else {
                    None
                };
                let mut out_res = Vec::with_capacity(out_k);
                let mut true_converged = 0usize;
                let mut coeff_re = vec![T::ZERO; active_m];
                let mut coeff_im = vec![T::ZERO; active_m];

                for &idx in order.iter().take(out_k) {
                    let lambda = eigs[idx];
                    out_eigs.push(lambda);

                    if T::IS_REAL {
                        for i in 0..active_m {
                            let c = z_ritz[idx * active_m + i];
                            coeff_re[i] = T::from_real(c.re);
                            coeff_im[i] = T::from_real(c.im);
                        }

                        let mut vr = space.alloc_zero()?;
                        let mut vi = space.alloc_zero()?;
                        device_gemv_basis_chunked(
                            space,
                            &ws.v_basis,
                            active_m,
                            &coeff_re,
                            T::ZERO,
                            &mut vr,
                            &mut ws.scratch,
                        )?;
                        device_gemv_basis_chunked(
                            space,
                            &ws.v_basis,
                            active_m,
                            &coeff_im,
                            T::ZERO,
                            &mut vi,
                            &mut ws.scratch,
                        )?;

                        let nr = space.norm2(&vr, &mut ws.scratch)?;
                        let ni = space.norm2(&vi, &mut ws.scratch)?;
                        let vn = nr.hypot(ni);

                        if vn > T::Real::ZERO {
                            let inv = T::from_real(KernelScalar::div_fast(T::Real::ONE, vn));
                            space.scale(inv, &mut vr)?;
                            space.scale(inv, &mut vi)?;
                        }

                        // True residual on device:
                        // Re(A v - λ v) = A v_r - (λ_r v_r - λ_i v_i)
                        // Im(A v - λ v) = A v_i - (λ_r v_i + λ_i v_r)
                        op.apply_device(
                            space,
                            &vr,
                            &mut ws.w,
                            Accum::Replace,
                            T::ONE,
                            &mut ws.scratch,
                        )?;
                        space.axpbypcz(
                            T::from_real(-lambda.re),
                            &vr,
                            T::from_real(lambda.im),
                            &vi,
                            T::ONE,
                            &mut ws.w,
                        )?;

                        op.apply_device(
                            space,
                            &vi,
                            &mut ws.w_aux,
                            Accum::Replace,
                            T::ONE,
                            &mut ws.scratch,
                        )?;
                        space.axpbypcz(
                            T::from_real(-lambda.re),
                            &vi,
                            T::from_real(-lambda.im),
                            &vr,
                            T::ONE,
                            &mut ws.w_aux,
                        )?;

                        let res = space
                            .norm2(&ws.w, &mut ws.scratch)?
                            .hypot(space.norm2(&ws.w_aux, &mut ws.scratch)?);
                        out_res.push(res);

                        if res <= options.tol * lambda.abs().max(h_norm) {
                            true_converged += 1;
                        }

                        out_re.push(vr);

                        if let Some(ref mut im_list) = out_im {
                            im_list.push(vi);
                        }
                    } else {
                        for i in 0..active_m {
                            let c = z_ritz[idx * active_m + i];
                            coeff_re[i] = T::from_real_imag(c.re, c.im);
                        }

                        let mut v = space.alloc_zero()?;
                        device_gemv_basis_chunked(
                            space,
                            &ws.v_basis,
                            active_m,
                            &coeff_re,
                            T::ZERO,
                            &mut v,
                            &mut ws.scratch,
                        )?;

                        let vn = space.norm2(&v, &mut ws.scratch)?;

                        if vn > T::Real::ZERO {
                            let inv = T::from_real(KernelScalar::div_fast(T::Real::ONE, vn));
                            space.scale(inv, &mut v)?;
                        }

                        op.apply_device(
                            space,
                            &v,
                            &mut ws.w,
                            Accum::Replace,
                            T::ONE,
                            &mut ws.scratch,
                        )?;
                        space.axpy(-T::from_real_imag(lambda.re, lambda.im), &v, &mut ws.w)?;
                        let res = space.norm2(&ws.w, &mut ws.scratch)?;
                        out_res.push(res);

                        if res <= options.tol * lambda.abs().max(h_norm) {
                            true_converged += 1;
                        }

                        out_re.push(v);
                    }
                }

                if true_converged == nev || must_stop {
                    return Ok(DeviceKrylovSchurResult {
                        eigenvalues: out_eigs,
                        right_eigenvectors_re: out_re,
                        right_eigenvectors_im: out_im,
                        right_residuals: out_res,
                        converged: true_converged,
                        restarts,
                    });
                }
            }

            // Krylov–Schur basis truncation directly on device: V_new[:, 0..k_keep] = V[:, 0..m] * U[:, 0..k_keep].
            for col in 0..k_keep {
                let u_col = &u[col * active_m..(col + 1) * active_m];
                device_gemv_basis_chunked(
                    space,
                    &ws.v_basis,
                    active_m,
                    u_col,
                    T::ZERO,
                    &mut ws.v_scratch[col],
                    &mut ws.scratch,
                )?;
            }

            for col in 0..k_keep {
                space.copy(&ws.v_scratch[col], &mut ws.v_basis[col])?;
            }

            if beta_m == T::Real::ZERO {
                let (prefix, rest) = ws.v_basis.split_at_mut(k_keep);
                let ok = generate_device_orthogonal_unit(
                    space,
                    prefix,
                    k_keep,
                    &mut rest[0],
                    &mut ws.proj_buf[..k_keep],
                    &mut ws.dh_buf[..k_keep],
                    &mut ws.scratch,
                    &mut rng,
                )?;

                if !ok {
                    restarts += 1;
                    continue;
                }
            } else {
                let (left, right) = ws.v_basis.split_at_mut(m);
                space.copy(&right[0], &mut left[k_keep])?;
            }

            ws.h_mat.fill(T::ZERO);

            for c in 0..k_keep {
                for r in 0..k_keep {
                    ws.h_mat[c * m + r] = t_mat[c * active_m + r];
                }

                // Bulge row `k_keep` = beta_m * U[active_m - 1, c].
                ws.h_mat[c * m + k_keep] = u[c * active_m + (active_m - 1)].scale(beta_m);
            }

            start_step = k_keep;
            restarts += 1;
        }
    }

    /// Convenience one-shot solve allocating a [`DeviceKrylovSchurWorkspace`] internally.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from workspace allocation or [`Self::solve_with_workspace`].
    pub fn solve<T, S, A>(
        space: &S,
        op: &A,
        v0: Option<&S::Vec>,
        options: KrylovSchurOptions<T::Real>,
    ) -> Result<DeviceKrylovSchurResult<T, S::Vec>, SolveError>
    where
        T: KernelScalar,
        S: DeviceVectorSpace<T> + ?Sized,
        A: DeviceLinOp<T, S> + ?Sized,
    {
        let m = choose_krylov_schur_ncv(&options, space.dim())?;
        let mut ws = DeviceKrylovSchurWorkspace::new(space, m)?;
        Self::solve_with_workspace(space, op, v0, options, &mut ws)
    }
}
