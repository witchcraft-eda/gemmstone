//! Multi-RHS deflated restarted GMRES with shared harmonic Ritz subspace recycling
//! (`BlockGcroDr`, Parks et al. 2006 / Jolivet & Tournier 2016).
//!
//! Solves `A * X = B` for `p` right-hand side columns simultaneously via batched
//! [`LinOp::apply_block`] (`SpMM`) and [`Preconditioner::apply_block`] while maintaining a shared
//! recycled subspace `(U_k, C_k)` satisfying `A M⁻¹ U_k = C_k` and `C_kᴴ C_k = I_k` across both
//! restart cycles and consecutive multi-RHS linear systems, with **zero warm-loop heap
//! allocations** via caller-owned [`BlockGcroDrWorkspace`].
#![forbid(unsafe_code)]

mod recycle;
mod solver;

use super::kernels::max_recycled_dim;
use crate::{NonConvergence, StoppingNorm, TerminationReason};
use alloc::vec::Vec;
use gemmstone_core::{
    Complex, ConjTrans, Executor, KernelReal, KernelScalar, LANE_ALIGN, LinOp, MatrixView,
    MatrixViewMut, MemBuffer, Preconditioner, SolveError, StackReq,
};

/// Configuration options for [`BlockGcroDr`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockGcroDrOptions<R: KernelReal> {
    /// Maximum number of block Arnoldi steps per solve (default `200`).
    pub max_iterations: usize,
    /// Relative per-column residual tolerance (`||b_c - A x_c|| <= max(atol, rtol * ||b_c||)`).
    pub rtol: R,
    /// Absolute per-column residual floor.
    pub atol: R,
    /// Number of block Arnoldi steps per restart cycle (default `15`).
    pub block_restart: usize,
    /// Maximum number of shared harmonic Ritz vectors `k` recycled across restarts and
    /// consecutive multi-RHS solves (default `10`).
    pub recycle_dim: usize,
    /// Stopping norm applied per column (defaults to [`StoppingNorm::L2`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub norm: StoppingNorm,
}

impl<R: KernelReal> Default for BlockGcroDrOptions<R> {
    #[inline]
    fn default() -> Self {
        Self {
            max_iterations: 200,
            rtol: R::from_f64(if R::IS_F32 { 1e-5 } else { 1e-12 }),
            atol: R::ZERO,
            block_restart: 15,
            recycle_dim: 10,
            norm: StoppingNorm::L2,
        }
    }
}

impl<R: KernelReal> BlockGcroDrOptions<R> {
    /// Return a copy with [`Self::max_iterations`] updated.
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Return a copy with [`Self::rtol`] updated.
    #[inline]
    pub fn with_rtol(mut self, rtol: R) -> Self {
        self.rtol = rtol;
        self
    }

    /// Return a copy with [`Self::atol`] updated.
    #[inline]
    pub fn with_atol(mut self, atol: R) -> Self {
        self.atol = atol;
        self
    }

    /// Return a copy with [`Self::block_restart`] updated.
    #[inline]
    pub fn with_block_restart(mut self, block_restart: usize) -> Self {
        self.block_restart = block_restart;
        self
    }

    /// Return a copy with [`Self::recycle_dim`] updated.
    #[inline]
    pub fn with_recycle_dim(mut self, recycle_dim: usize) -> Self {
        self.recycle_dim = recycle_dim;
        self
    }

    /// Return a copy with [`Self::norm`] updated.
    #[inline]
    pub fn with_norm(mut self, norm: StoppingNorm) -> Self {
        self.norm = norm;
        self
    }

    /// Validate all option fields.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `rtol` or `atol` is negative/non-finite or if
    /// `block_restart == 0`.
    pub fn validate(&self) -> Result<(), SolveError> {
        for (name, value) in [("rtol", self.rtol), ("atol", self.atol)] {
            if !value.is_finite() || value < R::ZERO {
                return Err(SolveError::InvalidOption {
                    name,
                    requirement: "finite and nonnegative",
                });
            }
        }

        if self.block_restart == 0 {
            return Err(SolveError::InvalidOption {
                name: "block_restart",
                requirement: "at least one",
            });
        }

        Ok(())
    }
}

/// Zero-allocation copyable convergence report returned by [`BlockGcroDr`].
///
/// Inspect per-column residual norms via [`BlockGcroDrWorkspace::column_residuals`].
#[must_use = "check convergence before using the iterate"]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockGcroDrOutcome<R: KernelReal> {
    /// Whether every RHS column satisfied its stopping tolerance.
    pub converged: bool,
    /// Termination reason when `converged == false`, or `None` if converged.
    pub reason: Option<TerminationReason>,
    /// Number of batched block Arnoldi steps executed.
    pub iterations: usize,
    /// Maximum final residual norm across all RHS columns.
    pub max_residual: R,
    /// Number of linearly dependent or zero block columns deflated.
    pub deflated_columns: usize,
    /// Number of shared harmonic Ritz vectors retained after this solve.
    pub recycled_dim: usize,
}

impl<R: KernelReal> BlockGcroDrOutcome<R> {
    /// Whether every right-hand side column met tolerance.
    #[inline]
    pub fn is_converged(&self) -> bool {
        self.converged
    }

    /// Require convergence across all columns, returning [`NonConvergence`] diagnostics on failure.
    ///
    /// # Errors
    ///
    /// Returns [`NonConvergence`] if `self.converged` is `false`.
    #[inline]
    pub fn ensure_converged(self) -> Result<(), NonConvergence<R>> {
        if self.converged {
            Ok(())
        } else {
            Err(NonConvergence {
                reason: self.reason.unwrap_or(TerminationReason::MaxIterations),
                iterations: self.iterations,
                last_residual: self.max_residual,
            })
        }
    }
}

/// Caller-owned reusable workspace for [`BlockGcroDr`] ensuring **zero warm-loop heap
/// allocations**.
pub struct BlockGcroDrWorkspace<T: KernelScalar> {
    pub(super) scratch: MemBuffer,
    pub(super) column_residuals: Vec<T::Real>,
}

impl<T: KernelScalar> Default for BlockGcroDrWorkspace<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> core::fmt::Debug for BlockGcroDrWorkspace<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BlockGcroDrWorkspace")
            .field("scratch_bytes", &self.scratch.len())
            .field("nrhs", &self.column_residuals.len())
            .finish()
    }
}

impl<T: KernelScalar> BlockGcroDrWorkspace<T> {
    /// Construct an empty workspace without allocating.
    #[inline]
    pub fn new() -> Self {
        Self {
            scratch: MemBuffer::new(StackReq::EMPTY),
            column_residuals: Vec::new(),
        }
    }

    /// Pre-size the workspace for operator `op`, preconditioner `precond`, `nrhs` right-hand sides,
    /// and `options` so even the first solve performs minimal or zero workspace reallocation.
    pub fn for_problem<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        nrhs: usize,
        options: BlockGcroDrOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Self {
        let req = BlockGcroDr::<T>::scratch_req(op, precond, nrhs, options, exec);
        Self {
            scratch: MemBuffer::new(req),
            column_residuals: Vec::with_capacity(nrhs),
        }
    }

    /// Per-column residual norms reported at the end of the last solve.
    #[inline]
    pub fn column_residuals(&self) -> &[T::Real] {
        &self.column_residuals
    }
}

/// Multi-RHS right-preconditioned Deflated Restarted GMRES (`BlockGcroDr`) maintaining a shared
/// harmonic Ritz recycled subspace `(U_k, C_k)` across restarts and consecutive multi-RHS solves.
#[derive(Clone, Debug)]
pub struct BlockGcroDr<T: KernelScalar> {
    pub(super) dim: usize,
    pub(super) recycled_cols: usize,
    pub(super) u_data: Vec<T>,
    pub(super) c_data: Vec<T>,
    pub(super) options: BlockGcroDrOptions<T::Real>,
}

impl<T: KernelScalar> Default for BlockGcroDr<T> {
    #[inline]
    fn default() -> Self {
        Self::new(BlockGcroDrOptions::default())
    }
}

#[inline]
pub(super) fn block_basis_dims<T: KernelScalar>(
    n: usize,
    nrhs: usize,
    options: BlockGcroDrOptions<T::Real>,
) -> (usize, usize, usize, usize) {
    let m_steps = options.block_restart.max(1);
    let max_h = m_steps.saturating_mul(nrhs).min(n).max(1).min(n);
    let max_v = max_h.saturating_add(nrhs).min(n);
    let k_target = options.recycle_dim.min(n.saturating_sub(1));
    let k_max = max_recycled_dim::<T>(n, k_target);
    (max_h, max_v, k_target, k_max)
}

impl<T: KernelScalar> BlockGcroDr<T> {
    /// Construct a new [`BlockGcroDr`] solver with an empty recycled subspace.
    #[inline]
    pub fn new(options: BlockGcroDrOptions<T::Real>) -> Self {
        Self {
            dim: 0,
            recycled_cols: 0,
            u_data: Vec::new(),
            c_data: Vec::new(),
            options,
        }
    }

    /// Return current solver options.
    #[inline]
    pub fn options(&self) -> BlockGcroDrOptions<T::Real> {
        self.options
    }

    /// Replace solver options while retaining any recycled subspace.
    #[inline]
    pub fn set_options(&mut self, options: BlockGcroDrOptions<T::Real>) {
        self.options = options;
    }

    /// Discard the stored recycled subspace.
    #[inline]
    pub fn clear_subspace(&mut self) {
        self.dim = 0;
        self.recycled_cols = 0;
        self.u_data.clear();
        self.c_data.clear();
    }

    /// Number of shared harmonic Ritz vectors `k` currently retained.
    #[inline]
    pub fn recycled_dim(&self) -> usize {
        self.recycled_cols
    }

    /// Pre-allocate recycled subspace storage for problem dimension `n` so warm solves never
    /// grow `u_data` or `c_data`.
    pub fn preallocate(&mut self, n: usize) {
        let k_target = self.options.recycle_dim.min(n.saturating_sub(1));
        let k_max = max_recycled_dim::<T>(n, k_target);
        let cap = k_max.saturating_mul(n);

        if self.u_data.capacity() < cap {
            self.u_data.reserve(cap - self.u_data.capacity());
        }

        if self.c_data.capacity() < cap {
            self.c_data.reserve(cap - self.c_data.capacity());
        }
    }

    /// Compute the exact [`StackReq`] required by [`Self::solve_in_place`] and
    /// [`Self::solve_same_operator_in_place`] for zero-allocation execution.
    pub fn scratch_req<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        nrhs: usize,
        options: BlockGcroDrOptions<T::Real>,
        exec: Executor<'_>,
    ) -> StackReq {
        let n = op.nrows();

        if n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let (max_h, max_v, _, k_max) = block_basis_dims::<T>(n, nrhs, options);
        let k_slot = k_max.max(1);
        let refl_stride = nrhs.saturating_add(1);
        let max_blk_cols = nrhs.max(k_slot);

        let top = StackReq::new_aligned::<T>(n.saturating_mul(max_v), LANE_ALIGN)
            .and(StackReq::new_aligned::<T>(
                n.saturating_mul(nrhs),
                LANE_ALIGN,
            ))
            .and(StackReq::new_aligned::<T>(
                n.saturating_mul(max_blk_cols),
                LANE_ALIGN,
            ))
            .and(StackReq::new_aligned::<T>(
                n.saturating_mul(max_blk_cols),
                LANE_ALIGN,
            ))
            .and(StackReq::new_aligned::<T>(
                max_v.saturating_mul(max_h),
                LANE_ALIGN,
            ))
            .and(StackReq::new_aligned::<T>(
                max_h.saturating_mul(max_h),
                LANE_ALIGN,
            ))
            .and(StackReq::new_aligned::<T>(
                k_slot.saturating_mul(max_h),
                LANE_ALIGN,
            ))
            .and(StackReq::new_aligned::<T>(
                max_v.saturating_mul(nrhs),
                LANE_ALIGN,
            ))
            .and(StackReq::new_aligned::<T>(
                max_h.saturating_mul(nrhs),
                LANE_ALIGN,
            ))
            .and(StackReq::new_aligned::<T>(max_v, LANE_ALIGN))
            .and(StackReq::new_aligned::<T>(
                max_h.saturating_mul(refl_stride),
                LANE_ALIGN,
            ))
            .and(StackReq::new::<T::Real>(max_h))
            .and(StackReq::new::<usize>(max_h))
            .and(StackReq::new::<T::Real>(nrhs))
            .and(StackReq::new::<T::Real>(nrhs))
            .and(StackReq::new::<usize>(nrhs))
            .and(StackReq::new::<bool>(nrhs))
            .and(StackReq::new_aligned::<T>(k_slot, LANE_ALIGN))
            .and(StackReq::new_aligned::<T>(max_v, LANE_ALIGN));

        let op_req = op
            .apply_block_scratch_req(ConjTrans::NoTrans, max_blk_cols, exec)
            .or(op.apply_scratch_req(exec))
            .or(precond.apply_block_scratch_req(ConjTrans::NoTrans, max_blk_cols, exec))
            .or(precond.apply_scratch_req(exec));

        let p_max = k_max.saturating_add(max_h);
        let rows_max = k_max.saturating_add(max_v);
        let hr_req = if k_max > 0 {
            let hr_base = StackReq::new::<T::Real>(k_slot)
                .and(StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(p_max * p_max, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(p_max * p_max, LANE_ALIGN));

            let qr_sub = StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN)
                .and(StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN))
                .and(StackReq::new::<T::Real>(p_max));

            let schur_reorder = StackReq::new::<(usize, usize)>(p_max)
                .and(StackReq::new::<Complex<T::Real>>(p_max))
                .and(StackReq::new::<usize>(p_max))
                .and(StackReq::new::<bool>(p_max))
                .and(StackReq::new::<(usize, usize, bool)>(p_max));

            let schur_sub = StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN)
                .and(StackReq::new_aligned::<T>(p_max * p_max, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(p_max * p_max, LANE_ALIGN))
                .and(StackReq::new::<T>(p_max).or(schur_reorder));

            let recon_sub = StackReq::new_aligned::<T>(p_max * k_slot, LANE_ALIGN)
                .and(StackReq::new_aligned::<T>(rows_max * k_slot, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(rows_max * k_slot, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(p_max * k_slot, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(rows_max, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(p_max, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(k_slot * n, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(k_slot * n, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(k_slot, LANE_ALIGN));

            hr_base.and(qr_sub.or(schur_sub).or(recon_sub))
        } else {
            StackReq::EMPTY
        };

        let refresh_req = if k_max > 0 {
            StackReq::new_aligned::<T>(k_slot * n, LANE_ALIGN)
                .and(StackReq::new_aligned::<T>(k_slot * n, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(n, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(k_slot, LANE_ALIGN))
                .and(op_req)
        } else {
            StackReq::EMPTY
        };

        top.and(op_req.or(hr_req).or(refresh_req))
    }

    /// Solve `A * X = B` in place for `p` right-hand sides simultaneously using batched `SpMM`
    /// (`apply_block`), refreshing any recycled subspace for `(op, precond)` and updating
    /// `(U_k, C_k)` for future solves.
    ///
    /// Executes with **zero heap allocations** once `self` and `work` are warmed up.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions mismatch, `options` are invalid, tolerance scaling
    /// overflows, execution is cancelled, or an operator/preconditioner application fails.
    pub fn solve_in_place<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: MatrixView<'_, T>,
        x: MatrixViewMut<'_, T>,
        work: &mut BlockGcroDrWorkspace<T>,
        exec: Executor<'_>,
    ) -> Result<BlockGcroDrOutcome<T::Real>, SolveError> {
        self.solve_impl(op, precond, rhs, x, false, work, exec)
    }

    /// Solve `A * X = B` in place for a new multi-RHS block `B` with the **exact same**
    /// `(op, precond)` pair as the previous solve, skipping recycled-subspace refresh and
    /// executing with **zero warm-loop heap allocations**.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve_same_operator_in_place<A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        precond: &P,
        rhs: MatrixView<'_, T>,
        x: MatrixViewMut<'_, T>,
        work: &mut BlockGcroDrWorkspace<T>,
        exec: Executor<'_>,
    ) -> Result<BlockGcroDrOutcome<T::Real>, SolveError> {
        self.solve_impl(op, precond, rhs, x, true, work, exec)
    }
}
