//! Unified symmetric positive-definite (`SPD`) sparse solver automatically dispatching between
//! direct [`SparseCholesky`], `FP64` [`Cg`] + [`Ic0Preconditioner`], and equilibrated
//! mixed-precision [`MixedPcg`] (`FP32` `IC(0)` or `AMG`).
use super::amg::AmgOptions;
use super::ic0::{Ic0Options, Ic0Preconditioner};
use super::mixed_pcg::{MixedPcg, MixedPcgPreconditioner, PreparedMixedPcg};
use super::spd::{SpdStorageMode, SymmetricSpdOp, classify_spd_storage};
use crate::cholesky::{CholeskyOptions, SparseCholesky, SymbolicCholesky};
use crate::{CompressedView, SparseIndex};
use gemmstone_core::{
    Executor, MemBuffer, MemStack, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_krylov::{Cg, IterativeOptions, IterativeOutcome, NonConvergence, StoppingNorm};

/// Solver strategy selected by [`SpdSolverOptions`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpdMethod {
    /// Automatically choose between direct [`Self::Cholesky`] (`n <= direct_max_dim`),
    /// [`Self::MixedPcgIc0`] (`direct_max_dim < n < amg_min_dim`), and [`Self::MixedPcgAmg`]
    /// (`n >= amg_min_dim`).
    #[default]
    Auto,
    /// Direct AMD-ordered sparse Cholesky factorization (`P A Pᵀ = L Lᵀ`).
    Cholesky,
    /// `FP64` Preconditioned Conjugate Gradient with `FP64` `IC(0)` preconditioning.
    CgIc0,
    /// Equilibrated `FP64` Flexible PCG with `FP32` `IC(0)` preconditioning.
    MixedPcgIc0,
    /// Equilibrated `FP64` Flexible PCG with `FP32` Aggregation AMG preconditioning.
    MixedPcgAmg,
}

/// Configuration for [`SpdSolver`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpdSolverOptions {
    /// Explicit solver method or [`SpdMethod::Auto`] threshold-based dispatch.
    pub method: SpdMethod,
    /// Maximum system dimension routed to direct [`SpdMethod::Cholesky`] under [`SpdMethod::Auto`]
    /// (default `4_096`).
    pub direct_max_dim: usize,
    /// Minimum system dimension routed to [`SpdMethod::MixedPcgAmg`] under [`SpdMethod::Auto`]
    /// (default `16_384`). Dimensions strictly between `direct_max_dim` and `amg_min_dim` use
    /// [`SpdMethod::MixedPcgIc0`].
    pub amg_min_dim: usize,
    /// Stopping criteria for iterative methods (supports both [`StoppingNorm::L2`] and
    /// [`StoppingNorm::LInf`]).
    pub iterative: IterativeOptions<f64>,
    /// Multigrid hierarchy options used by [`SpdMethod::MixedPcgAmg`].
    pub amg: AmgOptions,
    /// Symbolic ordering options used by [`SpdMethod::Cholesky`].
    pub cholesky: CholeskyOptions,
    /// Incomplete Cholesky options used by [`SpdMethod::CgIc0`].
    pub ic0: Ic0Options,
}

impl Default for SpdSolverOptions {
    fn default() -> Self {
        Self {
            method: SpdMethod::Auto,
            direct_max_dim: 4_096,
            amg_min_dim: 16_384,
            iterative: IterativeOptions::default(),
            amg: AmgOptions::default(),
            cholesky: CholeskyOptions::default(),
            ic0: Ic0Options::default(),
        }
    }
}

impl SpdSolverOptions {
    /// Return a copy with [`Self::method`] updated.
    #[inline]
    pub fn with_method(mut self, method: SpdMethod) -> Self {
        self.method = method;
        self
    }

    /// Return a copy with [`Self::direct_max_dim`] updated.
    #[inline]
    pub fn with_direct_max_dim(mut self, direct_max_dim: usize) -> Self {
        self.direct_max_dim = direct_max_dim;
        self
    }

    /// Return a copy with [`Self::amg_min_dim`] updated.
    #[inline]
    pub fn with_amg_min_dim(mut self, amg_min_dim: usize) -> Self {
        self.amg_min_dim = amg_min_dim;
        self
    }

    /// Return a copy with [`Self::iterative`] updated.
    #[inline]
    pub fn with_iterative(mut self, iterative: IterativeOptions<f64>) -> Self {
        self.iterative = iterative;
        self
    }

    /// Return a copy with `iterative.rtol` updated.
    #[inline]
    pub fn with_rtol(mut self, rtol: f64) -> Self {
        self.iterative.rtol = rtol;
        self
    }

    /// Return a copy with `iterative.atol` updated.
    #[inline]
    pub fn with_atol(mut self, atol: f64) -> Self {
        self.iterative.atol = atol;
        self
    }

    /// Return a copy with `iterative.max_iterations` updated.
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.iterative.max_iterations = max_iterations;
        self
    }

    /// Return a copy with `iterative.norm` updated.
    #[inline]
    pub fn with_norm(mut self, norm: StoppingNorm) -> Self {
        self.iterative.norm = norm;
        self
    }

    /// Return a copy with [`Self::amg`] updated.
    #[inline]
    pub fn with_amg(mut self, amg: AmgOptions) -> Self {
        self.amg = amg;
        self
    }

    /// Return a copy with [`Self::cholesky`] updated.
    #[inline]
    pub fn with_cholesky(mut self, cholesky: CholeskyOptions) -> Self {
        self.cholesky = cholesky;
        self
    }

    /// Return a copy with [`Self::ic0`] updated.
    #[inline]
    pub fn with_ic0(mut self, ic0: Ic0Options) -> Self {
        self.ic0 = ic0;
        self
    }

    /// Resolve [`Self::method`] to a concrete backend for a matrix of dimension `dim`.
    #[inline]
    pub fn resolve(&self, dim: usize) -> SpdMethod {
        match self.method {
            SpdMethod::Auto => {
                if dim <= self.direct_max_dim {
                    SpdMethod::Cholesky
                } else if dim < self.amg_min_dim {
                    SpdMethod::MixedPcgIc0
                } else {
                    SpdMethod::MixedPcgAmg
                }
            }
            explicit => explicit,
        }
    }

    /// Validate all nested option blocks.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if any setting in `iterative`, `amg`, or `ic0` is
    /// invalid.
    pub fn validate(&self) -> Result<(), SolveError> {
        self.iterative.validate_tolerances()?;
        self.amg.validate()?;
        self.ic0.validate()?;
        Ok(())
    }
}

/// Summary returned by [`SpdSolver`] solves.
#[must_use = "check convergence before accepting an iterative SPD solution"]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpdSolveReport {
    /// Concrete method executed (never [`SpdMethod::Auto`]).
    pub method: SpdMethod,
    /// Iterative Krylov outcome when an iterative method ran; `None` for direct Cholesky.
    pub outcome: Option<IterativeOutcome<f64>>,
}

impl SpdSolveReport {
    /// Whether the solve succeeded to the requested tolerance (always `true` for direct Cholesky).
    #[inline]
    pub fn is_converged(&self) -> bool {
        self.outcome.is_none_or(|o| o.is_converged())
    }

    /// Number of iterations performed (`1` for direct Cholesky).
    #[inline]
    pub fn iterations(&self) -> usize {
        self.outcome.map_or(1, |o| o.iterations())
    }

    /// Reported residual norm from iterative solves, or `None` for direct Cholesky.
    #[inline]
    pub fn residual(&self) -> Option<f64> {
        self.outcome.map(|o| o.residual())
    }

    /// Return `Err(NonConvergence)` if an iterative backend failed to reach tolerance.
    ///
    /// # Errors
    ///
    /// Returns [`NonConvergence`] with the termination reason, iteration count, and final residual
    /// if an iterative backend did not converge.
    #[inline]
    pub fn ensure_converged(self) -> Result<(), NonConvergence<f64>> {
        match self.outcome {
            Some(outcome) => outcome.ensure_converged(),
            None => Ok(()),
        }
    }
}

enum SpdBackend<'a, I: SparseIndex> {
    Cholesky {
        factor: SparseCholesky<f64, I>,
        scratch: MemBuffer,
    },
    CgIc0 {
        mat: CompressedView<'a, f64, I>,
        mode: SpdStorageMode,
        ic0: Ic0Preconditioner<f64, I>,
        scratch: MemBuffer,
    },
    MixedPcg(PreparedMixedPcg<'a, I>),
}

/// Reusable sparse SPD solver supporting CSC or CSR, full-symmetric or single-triangle input,
/// repeated right-hand sides, and automatic direct/iterative method selection.
pub struct SpdSolver<'a, I: SparseIndex = usize> {
    dim: usize,
    method: SpdMethod,
    options: SpdSolverOptions,
    backend: SpdBackend<'a, I>,
}

impl<I: SparseIndex> std::fmt::Debug for SpdSolver<'_, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpdSolver")
            .field("dim", &self.dim)
            .field("method", &self.method)
            .field("options", &self.options)
            .finish()
    }
}

impl<'a, I: SparseIndex> SpdSolver<'a, I> {
    /// Validate `mat`, select the concrete backend according to `options`, and prepare reusable
    /// factorization / preconditioner storage.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` is invalid, [`SolveError::NonSquare`] if
    /// `mat` is not square, or propagates [`SolveError`] from the chosen backend's validation,
    /// symbolic analysis, factorization, or preconditioner setup (such as [`SolveError::NonFinite`],
    /// [`SolveError::NotHermitian`], [`SolveError::not_positive_definite`],
    /// [`SolveError::OutOfRange`], or [`SolveError::Structure`]).
    pub fn prepare(
        mat: CompressedView<'a, f64, I>,
        options: SpdSolverOptions,
    ) -> Result<Self, SolveError> {
        options.validate()?;
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        let dim = mat.nrows();
        let method = options.resolve(dim);
        let backend = match method {
            SpdMethod::Cholesky => {
                let pattern = mat.to_pattern();
                let symbolic = SymbolicCholesky::analyze(
                    &pattern,
                    options.cholesky,
                    Executor::Seq,
                    MemStack::new(&mut []),
                )?;
                let mut scratch = MemBuffer::new(
                    symbolic
                        .factor_scratch_req::<f64>(Executor::Seq)
                        .or(symbolic.solve_scratch_req::<f64>(1, Executor::Seq)),
                );
                let factor = SparseCholesky::factor(mat, &symbolic, Executor::Seq, &mut scratch)?;
                SpdBackend::Cholesky { factor, scratch }
            }
            SpdMethod::CgIc0 => {
                let mut cursor = Vec::new();
                let mode = classify_spd_storage(mat, &mut cursor)?;
                let ic0 = Ic0Preconditioner::factor_with_options(mat, options.ic0)?;
                SpdBackend::CgIc0 {
                    mat,
                    mode,
                    ic0,
                    scratch: MemBuffer::new(StackReq::EMPTY),
                }
            }
            SpdMethod::MixedPcgIc0 => {
                let prep = MixedPcg::prepare(mat, MixedPcgPreconditioner::Ic0)?;
                SpdBackend::MixedPcg(prep)
            }
            SpdMethod::MixedPcgAmg => {
                let prep = MixedPcg::prepare(mat, MixedPcgPreconditioner::Amg)?
                    .with_amg_options(options.amg)?;
                SpdBackend::MixedPcg(prep)
            }
            SpdMethod::Auto => unreachable!("SpdSolverOptions::resolve never returns Auto"),
        };
        Ok(Self {
            dim,
            method,
            options,
            backend,
        })
    }

    /// System dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Concrete solver backend chosen during [`Self::prepare`] (never [`SpdMethod::Auto`]).
    #[inline]
    pub fn method(&self) -> SpdMethod {
        self.method
    }

    /// Configuration snapshot bound to this solver.
    #[inline]
    pub fn options(&self) -> SpdSolverOptions {
        self.options
    }

    /// Solve `A x = rhs` in place using `x` as the initial guess for iterative backends (and
    /// overwriting `x` for direct Cholesky), using `exec` for parallelism and cancellation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::DimensionMismatch`] if `rhs` or `x` does not have length [`Self::dim`], or
    /// propagates [`SolveError`] from the active backend (such as numeric failure in Cholesky
    /// substitution or lazy preconditioner construction).
    pub fn solve_with_executor(
        &mut self,
        rhs: VectorView<'_, f64>,
        mut x: VectorViewMut<'_, f64>,
        exec: Executor<'_>,
    ) -> Result<SpdSolveReport, SolveError> {
        exec.check_cancelled()?;
        if rhs.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (rhs.len(), 1),
            });
        }
        if x.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (x.len(), 1),
            });
        }
        match &mut self.backend {
            SpdBackend::Cholesky { factor, scratch } => {
                x.copy_from(rhs)?;
                factor.solve_vec_in_place(x, exec, scratch)?;
                Ok(SpdSolveReport {
                    method: self.method,
                    outcome: None,
                })
            }
            SpdBackend::CgIc0 {
                mat,
                mode,
                ic0,
                scratch,
            } => {
                let op = SymmetricSpdOp {
                    mat: *mat,
                    mode: *mode,
                };
                let outcome =
                    Cg::solve_in_place(&op, ic0, rhs, x, self.options.iterative, exec, scratch)?;
                Ok(SpdSolveReport {
                    method: self.method,
                    outcome: Some(outcome),
                })
            }
            SpdBackend::MixedPcg(prep) => {
                let outcome = prep.solve_with_executor(rhs, x, self.options.iterative, exec)?;
                Ok(SpdSolveReport {
                    method: self.method,
                    outcome: Some(outcome),
                })
            }
        }
    }

    /// Sequential counterpart of [`Self::solve_with_executor`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `x` does not have length
    /// [`Self::dim`], or propagates [`SolveError`] from the active backend.
    #[inline]
    pub fn solve_in_place(
        &mut self,
        rhs: VectorView<'_, f64>,
        x: VectorViewMut<'_, f64>,
    ) -> Result<SpdSolveReport, SolveError> {
        self.solve_with_executor(rhs, x, Executor::Seq)
    }

    /// Slice convenience wrapper around [`Self::solve_in_place`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len()` or `x.len()` does not match
    /// [`Self::dim`], or propagates [`SolveError`] from the active backend.
    #[inline]
    pub fn solve_slices(
        &mut self,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<SpdSolveReport, SolveError> {
        self.solve_in_place(VectorView::from_slice(rhs), VectorViewMut::from_slice(x))
    }

    /// Allocate a zero-initialized solution vector `x`, solve `A x = rhs`, and return `(x, report)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len()` does not match [`Self::dim`], or
    /// propagates [`SolveError`] from the active backend.
    pub fn solve(&mut self, rhs: &[f64]) -> Result<(Vec<f64>, SpdSolveReport), SolveError> {
        if rhs.len() != self.dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dim, 1),
                actual: (rhs.len(), 1),
            });
        }
        let mut x = vec![0.0_f64; self.dim];
        let report = self.solve_slices(rhs, &mut x)?;
        Ok((x, report))
    }
}
