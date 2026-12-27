//! Frangella–Tropp–Udell (2023) Randomized Nyström Preconditioned Conjugate Gradient
//! (`NystromPcg`) for large-scale regularized SPD/HPD kernel and Gaussian Process linear systems
//! `(K + μ I) x = y`.
//!
//! Given a Hermitian positive semidefinite (PSD) matrix or matrix-free linear operator
//! `K ∈ F^{n × n}` and ridge regularization `μ > 0`, a stabilized rank-`ℓ` randomized Nyström
//! approximation `K̂_ℓ = U Λ̂ Uᴴ` (with descending eigenvalues `λ̂_1 >= ... >= λ̂_r >= 0`) induces
//! the Frangella–Tropp–Udell shifted preconditioner:
//!
//! ```text
//! P   = (λ̂_ℓ + μ)⁻¹ U (Λ̂ + μ I) Uᴴ + (I - U Uᴴ)
//! P⁻¹ = (λ̂_ℓ + μ) U (Λ̂ + μ I)⁻¹ Uᴴ + (I - U Uᴴ)
//!     = I - U diag((λ̂_i - λ̂_ℓ) / (λ̂_i + μ)) Uᴴ
//! ```
//!
//! Unlike unscaled Woodbury preconditioning, `P⁻¹` has unit spectral norm regardless of how small
//! `μ` is, and clusters the preconditioned spectrum around `[1, 1 + λ_{ℓ+1} / μ]`. When
//! `adaptive_rank_doubling` is enabled (Algorithm 3 of Frangella–Tropp–Udell 2023), the sketch
//! rank `ℓ` doubles incrementally up to `max_sketch_rank` (reusing all previously sketched columns
//! of `K Ω`) whenever `λ̂_ℓ / μ > max_tail_ratio`.
//!
//! Internally, sketching uses executor-parallel BLAS-3 GEMM (`gemm_conj`) or `LinOp::apply_block`,
//! tall-skinny factorizations use shifted-CholeskyQR2 with automatic Householder QR fallback, and
//! preconditioner application uses Kahan–Parlett re-orthogonalized direct projection to preserve
//! Hermitian positive definiteness even at extreme `λ_1 / μ` ratios.
#![forbid(unsafe_code)]

use crate::rng::{DEFAULT_SEED, DeterministicRng};
use crate::util::{check_matrix_finite, gemv_conj_notrans_add, validate_tol};
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;
use gemmstone_core::reduction::norm2 as view_norm2;
use gemmstone_core::{
    Accum, Accuracy, Arithmetic, Conj, ConjTrans, Diag, Elementary, Executor, Float, KernelScalar,
    LANE_ALIGN, LinOp, MatrixView, MatrixViewMut, MemBuffer, MemStack, One, OpSide, Preconditioner,
    Scratch, ShapeError, Side, SolveError, StackReq, VectorView, VectorViewMut, Zero,
};
use gemmstone_dense::{Cholesky, Qr, Svd, SvdJob};
use gemmstone_kernels::panel::{axpy_contiguous, gemv_row_streaming, hemv_lower_col_range};
use gemmstone_kernels::{axpy, gemm_conj, gemm_scratch_req, gemv, trsm, trsm_scratch_req};
use gemmstone_krylov::{Cg, IterativeOptions, IterativeOutcome, TerminationReason};
use gemmstone_matrix::{Col, Mat};

/// Minimum multiply-add work before splitting dense GEMV across parallel executor lanes.
///
/// Kept large enough (~8 MB of `f64` matrix data) that small `O(n r)` preconditioner projections
/// stay single-threaded without thread-dispatch overhead, while large `O(n²)` kernel matvecs
/// saturate multi-core memory bandwidth.
const PARALLEL_GEMV_MIN_OPS: usize = 1_000_000;

/// Default L1-friendly tile edge for [`KernelLinOp`].
const DEFAULT_KERNEL_TILE_SIZE: usize = 64;

/// Configuration for [`NystromPcg`], [`nystrom_pcg_solve`], and [`nystrom_pcg_solve_op`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NystromPcgOptions {
    /// Initial randomized Nyström sketch rank `ℓ` (default `64`).
    pub sketch_rank: usize,
    /// Oversampling columns added to the Gaussian sketch matrix (default `10`).
    pub oversampling: usize,
    /// Relative residual tolerance `||y - (K + μ I) x||_2 / ||y||_2` for CG (default `1e-10`).
    pub rtol: f64,
    /// Absolute residual tolerance floor for CG (default `0.0`).
    pub atol: f64,
    /// Maximum preconditioned CG iterations per solve stage (default `200`).
    pub max_iterations: usize,
    /// Deterministic PRNG seed for the randomized Nyström sketch (default [`DEFAULT_SEED`]).
    pub seed: u64,
    /// Optional explicit stabilizing Nyström shift `ν >= 0`.
    ///
    /// When `None`, `T::Real::EPSILON * ||Y||_F` is selected automatically.
    pub shift: Option<f64>,
    /// Enable Frangella–Tropp–Udell Algorithm 3 adaptive sketch-rank doubling (default `true`).
    ///
    /// Doubles `sketch_rank` up to [`Self::max_sketch_rank`] whenever `λ̂_ℓ / μ > max_tail_ratio`.
    pub adaptive_rank_doubling: bool,
    /// Upper bound on sketch rank reached by adaptive rank doubling (default `512`).
    pub max_sketch_rank: usize,
    /// Tail-to-ridge threshold `λ̂_ℓ / μ` triggering adaptive rank doubling (default `10.0`).
    pub max_tail_ratio: f64,
}

impl Default for NystromPcgOptions {
    fn default() -> Self {
        Self {
            sketch_rank: 64,
            oversampling: 10,
            rtol: 1e-10,
            atol: 0.0,
            max_iterations: 200,
            seed: DEFAULT_SEED,
            shift: None,
            adaptive_rank_doubling: true,
            max_sketch_rank: 512,
            max_tail_ratio: 10.0,
        }
    }
}

impl NystromPcgOptions {
    /// Construct options targeting initial sketch rank `sketch_rank` with standard defaults.
    ///
    /// If `sketch_rank > 512`, `max_sketch_rank` is raised to `sketch_rank` automatically.
    #[inline]
    pub const fn new(sketch_rank: usize) -> Self {
        let max_sketch_rank = if sketch_rank > 512 { sketch_rank } else { 512 };

        Self {
            sketch_rank,
            oversampling: 10,
            rtol: 1e-10,
            atol: 0.0,
            max_iterations: 200,
            seed: DEFAULT_SEED,
            shift: None,
            adaptive_rank_doubling: true,
            max_sketch_rank,
            max_tail_ratio: 10.0,
        }
    }

    /// Set the initial Nyström sketch rank `ℓ`.
    #[inline]
    pub const fn with_sketch_rank(mut self, sketch_rank: usize) -> Self {
        self.sketch_rank = sketch_rank;
        self
    }

    /// Set the oversampling column count added to the Gaussian sketch.
    #[inline]
    pub const fn with_oversampling(mut self, oversampling: usize) -> Self {
        self.oversampling = oversampling;
        self
    }

    /// Set the relative residual stopping tolerance for CG.
    #[inline]
    pub const fn with_rtol(mut self, rtol: f64) -> Self {
        self.rtol = rtol;
        self
    }

    /// Set the absolute residual stopping tolerance floor for CG.
    #[inline]
    pub const fn with_atol(mut self, atol: f64) -> Self {
        self.atol = atol;
        self
    }

    /// Set the maximum number of CG iterations.
    #[inline]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Set the deterministic PRNG seed for the randomized sketch.
    #[inline]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set an explicit stabilizing shift `ν >= 0` for the Nyström approximation.
    #[inline]
    pub const fn with_shift(mut self, shift: Option<f64>) -> Self {
        self.shift = shift;
        self
    }

    /// Enable or disable adaptive sketch-rank doubling (Algorithm 3).
    #[inline]
    pub const fn with_adaptive_rank_doubling(mut self, adaptive_rank_doubling: bool) -> Self {
        self.adaptive_rank_doubling = adaptive_rank_doubling;
        self
    }

    /// Set the maximum sketch rank permitted during adaptive rank doubling.
    #[inline]
    pub const fn with_max_sketch_rank(mut self, max_sketch_rank: usize) -> Self {
        self.max_sketch_rank = max_sketch_rank;
        self
    }

    /// Set the tail-to-ridge ratio threshold `λ̂_ℓ / μ` triggering adaptive rank doubling.
    #[inline]
    pub const fn with_max_tail_ratio(mut self, max_tail_ratio: f64) -> Self {
        self.max_tail_ratio = max_tail_ratio;
        self
    }

    /// Validate all option fields.
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `rtol`, `atol`, `shift`, or `max_tail_ratio` is
    /// negative or non-finite, or if `adaptive_rank_doubling` is enabled with
    /// `max_sketch_rank < sketch_rank`.
    pub fn validate(self) -> Result<(), SolveError> {
        validate_tol("rtol", self.rtol)?;
        validate_tol("atol", self.atol)?;
        validate_tol("max_tail_ratio", self.max_tail_ratio)?;

        if let Some(shift) = self.shift {
            validate_tol("shift", shift)?;
        }

        if self.adaptive_rank_doubling && self.max_sketch_rank < self.sketch_rank {
            return Err(SolveError::InvalidOption {
                name: "max_sketch_rank",
                requirement: "at least sketch_rank when adaptive_rank_doubling is enabled",
            });
        }

        Ok(())
    }
}

/// Convergence and spectral diagnostics returned by [`NystromPcg`] solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NystromPcgReport {
    /// Total preconditioned CG iterations executed.
    pub iterations: usize,
    /// Final true relative residual `||y - (K + μ I) x||_2 / ||y||_2` (or absolute residual when
    /// `||y||_2 == 0`).
    pub relative_residual: f64,
    /// Sketch rank `ℓ` used to construct the Nyström preconditioner.
    pub sketch_rank: usize,
    /// Retained strictly positive Nyström eigenpair count `r <= ℓ`.
    pub retained_rank: usize,
    /// Spectral condition-number proxy `1 + λ̂_tail / μ` for the preconditioned system.
    pub estimated_condition_bound: f64,
    /// Whether CG met the requested residual tolerance.
    pub converged: bool,
}

/// Stabilized low-rank Hermitian PSD Nyström factor `K̂ = U diag(Λ̂) Uᴴ` constructed by
/// [`NystromPcg::fit`] / [`NystromPcg::fit_op`] using executor-accelerated BLAS-3 sketching and
/// CholeskyQR2 thin SVD.
#[derive(Clone, Debug)]
pub struct NystromFactor<T: KernelScalar> {
    eigenvectors: Mat<T>,
    eigenvalues: Vec<T::Real>,
}

impl<T: KernelScalar> NystromFactor<T> {
    /// Matrix dimension `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.eigenvectors.nrows()
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.eigenvectors.nrows()
    }

    /// Retained strictly positive numerical rank `r`.
    #[inline]
    pub fn rank(&self) -> usize {
        self.eigenvalues.len()
    }

    /// Approximate orthonormal eigenvectors `U` (`n × r`).
    #[inline]
    pub fn eigenvectors(&self) -> MatrixView<'_, T> {
        self.eigenvectors.view()
    }

    /// Approximate strictly positive eigenvalues `Λ̂` in descending order (`len == r`).
    #[inline]
    pub fn eigenvalues(&self) -> &[T::Real] {
        &self.eigenvalues
    }

    /// Reconstruct the dense Hermitian PSD approximation `U diag(Λ̂) Uᴴ` (`n × n`).
    pub fn reconstruct(&self) -> Mat<T> {
        let n = self.nrows();
        let r = self.rank();

        if n == 0 || r == 0 {
            return Mat::zeros(n, n);
        }

        let u_scaled = Mat::from_fn(n, r, |row, col| {
            self.eigenvectors[(row, col)].scale(self.eigenvalues[col])
        });

        gemm_alloc_exec(
            u_scaled.view(),
            ConjTrans::NoTrans,
            self.eigenvectors.view(),
            ConjTrans::ConjTrans,
            T::ONE,
            Executor::Seq,
        )
        .expect("reconstruct dimensions match")
    }
}

impl<T: KernelScalar> LinOp<T> for NystromFactor<T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.eigenvectors.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.eigenvectors.nrows()
    }

    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        if self.rank() == 0 {
            StackReq::EMPTY
        } else {
            StackReq::new_aligned::<T>(self.rank(), LANE_ALIGN)
        }
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, x, y, accum, alpha, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = self.nrows();

        if x.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x.len(), 1),
            });
        }

        if y.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (y.len(), 1),
            });
        }

        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }

        let r = self.rank();

        if n == 0 || r == 0 || alpha == T::ZERO {
            return Ok(());
        }

        let mut fixed = Scratch::Fixed(scratch);
        let stack = fixed.try_as_stack(self.apply_scratch_req(exec))?;
        let (mut tmp, sub_stack) = stack.make_aligned_with::<T>(r, LANE_ALIGN, |_| T::ZERO);
        let u = self.eigenvectors.view();

        match trans {
            ConjTrans::NoTrans | ConjTrans::ConjTrans => {
                parallel_gemv_u_conj_trans(
                    u,
                    x,
                    VectorViewMut::from_slice(&mut tmp),
                    exec,
                    sub_stack,
                )?;

                for (slot, &lam) in tmp.iter_mut().zip(&self.eigenvalues) {
                    *slot = slot.scale(lam);
                }

                parallel_gemv_u_notrans_update(
                    u,
                    VectorView::from_slice(&tmp),
                    y,
                    alpha,
                    exec,
                    sub_stack,
                )?;
            }
            ConjTrans::Trans => {
                gemv(
                    u,
                    ConjTrans::Trans,
                    x,
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                )?;

                for (slot, &lam) in tmp.iter_mut().zip(&self.eigenvalues) {
                    *slot = slot.scale(lam);
                }

                gemv_conj_notrans_add(u, VectorView::from_slice(&tmp), y, alpha)?;
            }
        }

        Ok(())
    }
}

/// Reusable Frangella–Tropp–Udell Randomized Nyström Preconditioned Conjugate Gradient solver
/// and [`Preconditioner<T>`] for regularized Hermitian PSD systems `(K + μ I) x = y`.
///
/// Construct once via [`Self::fit`] (dense matrix) or [`Self::fit_op`] (matrix-free [`LinOp`]),
/// then solve arbitrarily many right-hand sides without re-sketching using [`Self::solve_dense`],
/// [`Self::solve_op`], or zero-allocation [`Self::solve_op_with_scratch`].
#[derive(Clone, Debug)]
pub struct NystromPcg<T: KernelScalar> {
    approx: NystromFactor<T>,
    mu: T::Real,
    tail_lambda: T::Real,
    scales: Vec<T::Real>,
    options: NystromPcgOptions,
    sketch_rank_used: usize,
}

impl<T: KernelScalar> NystromPcg<T> {
    /// Fit a Frangella–Tropp–Udell randomized Nyström preconditioner for dense Hermitian PSD
    /// matrix `k` and ridge regularization `mu > 0`.
    ///
    /// Uses executor-parallel BLAS-3 GEMM (`gemm_conj`) for sketching `Y = K Ω`, CholeskyQR2 for
    /// fast tall-skinny factorizations, and incremental Algorithm 3 adaptive rank doubling when
    /// enabled in `options`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `exec` is cancelled, `options` or `mu` is invalid, `k` is
    /// non-square or contains non-finite entries, Nyström Cholesky stabilization fails (e.g.
    /// non-PSD input), or allocation fails.
    pub fn fit(
        k: MatrixView<'_, T>,
        mu: T::Real,
        options: NystromPcgOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;
        validate_mu(mu)?;

        if k.nrows() != k.ncols() {
            return Err(SolveError::NonSquare);
        }

        check_matrix_finite_fast(k, exec)?;

        let op = DenseSketchOp { k };

        Self::fit_incremental(&op, mu, options, exec)
    }

    /// Fit a Frangella–Tropp–Udell randomized Nyström preconditioner for a matrix-free Hermitian
    /// PSD operator `op` and ridge regularization `mu > 0`.
    ///
    /// Uses `op.apply_block` with `exec` for sketching `Y = op(Ω)` and incremental Algorithm 3
    /// adaptive rank doubling when enabled in `options`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `exec` is cancelled, `options` or `mu` is invalid, `op` is
    /// non-square, operator application fails or produces non-finite values, Nyström Cholesky
    /// stabilization fails, or allocation fails.
    pub fn fit_op<O: LinOp<T> + ?Sized>(
        op: &O,
        mu: T::Real,
        options: NystromPcgOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;
        validate_mu(mu)?;

        if op.nrows() != op.ncols() {
            return Err(SolveError::NonSquare);
        }

        Self::fit_incremental(op, mu, options, exec)
    }

    fn fit_incremental<O: LinOp<T> + ?Sized>(
        op: &O,
        mu: T::Real,
        options: NystromPcgOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let mut sketch = IncrementalSketchState::new(op.nrows(), options.seed)?;

        sketch.fit_from_rank(op, mu, options.sketch_rank, options, exec)
    }

    /// Problem dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.approx.nrows()
    }

    /// Ridge regularization parameter `μ > 0`.
    #[inline]
    pub fn mu(&self) -> T::Real {
        self.mu
    }

    /// Borrow the underlying stabilized [`NystromFactor<T>`].
    #[inline]
    pub fn approx(&self) -> &NystromFactor<T> {
        &self.approx
    }

    /// Approximate orthonormal Nyström eigenvectors `U` (`n × r`).
    #[inline]
    pub fn eigenvectors(&self) -> MatrixView<'_, T> {
        self.approx.eigenvectors()
    }

    /// Approximate strictly positive Nyström eigenvalues `Λ̂` in descending order.
    #[inline]
    pub fn eigenvalues(&self) -> &[T::Real] {
        self.approx.eigenvalues()
    }

    /// Sketch rank `ℓ` used to construct this preconditioner (reflecting any adaptive doubling).
    #[inline]
    pub fn sketch_rank(&self) -> usize {
        self.sketch_rank_used
    }

    /// Number of strictly positive Nyström eigenpairs retained (`r <= sketch_rank()`).
    #[inline]
    pub fn retained_rank(&self) -> usize {
        self.approx.rank()
    }

    /// Tail approximate eigenvalue `λ̂_ℓ` used to scale the Frangella–Tropp–Udell preconditioner.
    #[inline]
    pub fn tail_eigenvalue(&self) -> T::Real {
        self.tail_lambda
    }

    /// Configuration options stored with this solver.
    #[inline]
    pub fn options(&self) -> NystromPcgOptions {
        self.options
    }

    /// Spectral condition-number bound proxy `1 + λ̂_tail / μ` for `P⁻¹ (K + μ I)`.
    #[inline]
    pub fn estimated_condition_bound(&self) -> f64 {
        if self.approx.rank() >= self.dim() {
            1.0
        } else {
            1.0 + self.tail_lambda.to_f64() / self.mu.to_f64()
        }
    }

    /// Transient scratch required by [`Self::solve_op_with_scratch`] for operator `op` and `exec`.
    pub fn solve_scratch_req<O: LinOp<T> + ?Sized>(&self, op: &O, exec: Executor<'_>) -> StackReq {
        let shifted = ShiftedLinOpRef { op, mu: self.mu };

        Cg::scratch_req(&shifted, self, exec)
    }

    /// Transient scratch required by [`Self::solve_dense_with_scratch`] for `exec`.
    pub fn solve_dense_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.dim();

        if n == 0 {
            return StackReq::EMPTY;
        }

        let vec_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);

        vec_req.and(vec_req).and(vec_req).and(vec_req).and(
            self.apply_scratch_req(exec)
                .or(hermitian_dense_gemv_scratch_req::<T>(n, exec)),
        )
    }

    /// Solve `(k + μ I) x = rhs` in place using the initial guess in `x` with **zero heap
    /// allocations** on the warm path.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `exec` is cancelled, `k` is non-square or does not match
    /// [`Self::dim`], `rhs` or `x` has mismatched length or non-finite entries, tolerances
    /// overflow `T::Real`, `scratch` is insufficient, or CG detects non-finite / non-SPD behavior.
    pub fn solve_dense_with_scratch(
        &self,
        k: MatrixView<'_, T>,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<NystromPcgReport, SolveError> {
        exec.check_cancelled()?;

        if k.nrows() != k.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = self.dim();

        if k.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: k.shape(),
            });
        }

        validate_solve_vectors(n, rhs, x.as_view())?;

        let shifted = ShiftedDenseOp { k, mu: self.mu };

        self.run_cg(&shifted, rhs, x, exec, scratch)
    }

    /// Solve `(k + μ I) x = rhs` in place using the initial guess in `x`, allocating temporary CG
    /// scratch internally.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_dense_with_scratch`], or
    /// if scratch allocation fails.
    pub fn solve_dense(
        &self,
        k: MatrixView<'_, T>,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        exec: Executor<'_>,
    ) -> Result<NystromPcgReport, SolveError> {
        exec.check_cancelled()?;

        if k.nrows() != k.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = self.dim();

        if k.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: k.shape(),
            });
        }

        validate_solve_vectors(n, rhs, x.as_view())?;

        let req = self.solve_dense_scratch_req(exec);
        let mut buf = MemBuffer::new(req);

        self.solve_dense_with_scratch(k, rhs, x, exec, MemStack::new(&mut buf))
    }

    /// Solve `(k + μ I) x = rhs` starting from zero and return the owned solution column vector
    /// alongside [`NystromPcgReport`].
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_dense`], or if output
    /// allocation fails.
    pub fn solve_dense_alloc(
        &self,
        k: MatrixView<'_, T>,
        rhs: VectorView<'_, T>,
        exec: Executor<'_>,
    ) -> Result<(Col<T>, NystromPcgReport), SolveError> {
        exec.check_cancelled()?;

        if k.nrows() != k.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = self.dim();

        if k.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: k.shape(),
            });
        }

        if rhs.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (rhs.len(), 1),
            });
        }

        let mut x = Col::try_zeros(n)?;
        let report = self.solve_dense(k, rhs, x.view_mut(), exec)?;

        Ok((x, report))
    }

    /// Solve `(op + μ I) x = rhs` in place using the initial guess in `x` and caller-supplied
    /// `scratch` with **zero heap allocations**.
    ///
    /// Size `scratch` via [`Self::solve_scratch_req`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `exec` is cancelled, `op` is non-square or does not match
    /// [`Self::dim`], `rhs` or `x` has mismatched length or non-finite entries, tolerances
    /// overflow `T::Real`, `scratch` is insufficient, or operator / CG execution fails.
    pub fn solve_op_with_scratch<O: LinOp<T> + ?Sized>(
        &self,
        op: &O,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<NystromPcgReport, SolveError> {
        exec.check_cancelled()?;

        if op.nrows() != op.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = self.dim();

        if op.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: (op.nrows(), op.ncols()),
            });
        }

        validate_solve_vectors(n, rhs, x.as_view())?;

        let shifted = ShiftedLinOpRef { op, mu: self.mu };

        self.run_cg(&shifted, rhs, x, exec, scratch)
    }

    /// Solve `(op + μ I) x = rhs` in place using the initial guess in `x`, allocating temporary CG
    /// scratch internally.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_op_with_scratch`].
    pub fn solve_op<O: LinOp<T> + ?Sized>(
        &self,
        op: &O,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        exec: Executor<'_>,
    ) -> Result<NystromPcgReport, SolveError> {
        exec.check_cancelled()?;

        if op.nrows() != op.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = self.dim();

        if op.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: (op.nrows(), op.ncols()),
            });
        }

        validate_solve_vectors(n, rhs, x.as_view())?;

        let req = self.solve_scratch_req(op, exec);
        let mut buf = MemBuffer::new(req);

        self.solve_op_with_scratch(op, rhs, x, exec, MemStack::new(&mut buf))
    }

    /// Solve `(op + μ I) x = rhs` starting from zero and return the owned solution column vector
    /// alongside [`NystromPcgReport`].
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_op`], or if output
    /// allocation fails.
    pub fn solve_op_alloc<O: LinOp<T> + ?Sized>(
        &self,
        op: &O,
        rhs: VectorView<'_, T>,
        exec: Executor<'_>,
    ) -> Result<(Col<T>, NystromPcgReport), SolveError> {
        exec.check_cancelled()?;

        if op.nrows() != op.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = self.dim();

        if op.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: (op.nrows(), op.ncols()),
            });
        }

        if rhs.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (rhs.len(), 1),
            });
        }

        let mut x = Col::try_zeros(n)?;
        let report = self.solve_op(op, rhs, x.view_mut(), exec)?;

        Ok((x, report))
    }

    fn run_cg<A: LinOp<T> + ?Sized>(
        &self,
        shifted_op: &A,
        rhs: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<NystromPcgReport, SolveError> {
        let rtol = T::Real::from_f64(self.options.rtol);
        let atol = T::Real::from_f64(self.options.atol);

        if !rtol.is_finite() || !atol.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        let cg_opts = IterativeOptions::default()
            .with_max_iterations(self.options.max_iterations)
            .with_rtol(rtol)
            .with_atol(atol);

        let b_norm = view_norm2(rhs, Accuracy::Fast).to_f64();

        if !b_norm.is_finite() {
            return Err(SolveError::NonFinite);
        }

        let outcome = Cg::solve_in_place(shifted_op, self, rhs, x, cg_opts, exec, scratch)?;

        let (converged, iterations, residual_f64) = match outcome {
            IterativeOutcome::Converged {
                iterations,
                residual,
            } => (true, iterations, residual.to_f64()),
            IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                ..
            } => return Err(SolveError::NonFinite),
            IterativeOutcome::NotConverged {
                reason: TerminationReason::NotPositiveDefinite,
                ..
            } => return Err(SolveError::not_positive_definite(0)),
            IterativeOutcome::NotConverged {
                iterations,
                last_residual,
                ..
            } => (false, iterations, last_residual.to_f64()),
        };

        let relative_residual = if b_norm == 0.0 {
            residual_f64
        } else {
            residual_f64 / b_norm
        };

        Ok(NystromPcgReport {
            iterations,
            relative_residual,
            sketch_rank: self.sketch_rank_used,
            retained_rank: self.approx.rank(),
            estimated_condition_bound: self.estimated_condition_bound(),
            converged,
        })
    }
}

impl<T: KernelScalar> Preconditioner<T> for NystromPcg<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.approx.nrows()
    }

    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        let rank = self.approx.rank();

        if rank == 0 {
            StackReq::EMPTY
        } else {
            let slot = StackReq::new_aligned::<T>(rank, LANE_ALIGN);

            slot.and(slot)
        }
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = self.dim();

        if r.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }

        if z.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }

        if let (Some(rs), Some(zs)) = (r.as_slice(), z.as_mut_slice()) {
            zs.copy_from_slice(rs);
        } else {
            for i in 0..n {
                z[i] = r[i];
            }
        }

        let rank = self.approx.rank();

        if n == 0 || rank == 0 {
            return Ok(());
        }

        // Direct Frangella–Tropp–Udell preconditioner application:
        //   P⁻¹ r = r + U (S - I) c,   c = Uᴴ r,   S = diag((λ̂_ℓ + μ) / (λ̂_i + μ)).
        //
        // Because U has orthonormal columns, ||r - U c||₂² = ||r||₂² - ||c||₂².
        // When ||c||₂² <= 0.75 ||r||₂² (||r - U c||₂ >= 0.5 ||r||₂, common case), no cancellation
        // occurs and a single fused GEMV `z = r + U ((S - I) c)` cuts apply cost from 3 to 2 GEMVs.
        // When ||c||₂² > 0.75 ||r||₂² (near-collinear with span(U)), we run Kahan–Parlett
        // two-step orthogonal splitting so extreme λ_1 / μ ratios preserve HPD precision.
        let mut fixed = Scratch::Fixed(scratch);
        let stack = fixed.try_as_stack(self.apply_scratch_req(exec))?;
        let (mut coeffs, stack) = stack.make_aligned_with::<T>(rank, LANE_ALIGN, |_| T::ZERO);
        let u = self.approx.eigenvectors();
        let r_norm_sq = view_norm2_sq_f64(r);
        let one = T::Real::ONE;

        match trans {
            ConjTrans::NoTrans | ConjTrans::ConjTrans => {
                parallel_gemv_u_conj_trans(
                    u,
                    r,
                    VectorViewMut::from_slice(&mut coeffs),
                    exec,
                    stack,
                )?;

                let c_norm_sq = slice_norm2_sq_f64(&coeffs);
                let need_reorth = !r_norm_sq.is_finite()
                    || !c_norm_sq.is_finite()
                    || c_norm_sq > 0.75 * r_norm_sq;

                if need_reorth {
                    let (mut corr, sub_stack) =
                        stack.make_aligned_with::<T>(rank, LANE_ALIGN, |_| T::ZERO);

                    parallel_gemv_u_notrans_update(
                        u,
                        VectorView::from_slice(&coeffs),
                        z.reborrow(),
                        -T::ONE,
                        exec,
                        sub_stack,
                    )?;
                    parallel_gemv_u_conj_trans(
                        u,
                        z.as_view(),
                        VectorViewMut::from_slice(&mut corr),
                        exec,
                        sub_stack,
                    )?;
                    parallel_gemv_u_notrans_update(
                        u,
                        VectorView::from_slice(&corr),
                        z.reborrow(),
                        -T::ONE,
                        exec,
                        sub_stack,
                    )?;

                    for ((c, &dc), &s) in coeffs.iter_mut().zip(corr.iter()).zip(&self.scales) {
                        *c = (*c + dc).scale(s);
                    }

                    parallel_gemv_u_notrans_update(
                        u,
                        VectorView::from_slice(&coeffs),
                        z,
                        T::ONE,
                        exec,
                        sub_stack,
                    )?;
                } else {
                    for (slot, &s) in coeffs.iter_mut().zip(&self.scales) {
                        *slot = slot.scale(s - one);
                    }

                    parallel_gemv_u_notrans_update(
                        u,
                        VectorView::from_slice(&coeffs),
                        z,
                        T::ONE,
                        exec,
                        stack,
                    )?;
                }
            }
            ConjTrans::Trans => {
                gemv(
                    u,
                    ConjTrans::Trans,
                    r,
                    VectorViewMut::from_slice(&mut coeffs),
                    Accum::Replace,
                    T::ONE,
                )?;

                let c_norm_sq = slice_norm2_sq_f64(&coeffs);
                let need_reorth = !r_norm_sq.is_finite()
                    || !c_norm_sq.is_finite()
                    || c_norm_sq > 0.75 * r_norm_sq;

                if need_reorth {
                    let (mut corr, _) = stack.make_aligned_with::<T>(rank, LANE_ALIGN, |_| T::ZERO);

                    gemv_conj_notrans_add(
                        u,
                        VectorView::from_slice(&coeffs),
                        z.reborrow(),
                        -T::ONE,
                    )?;
                    gemv(
                        u,
                        ConjTrans::Trans,
                        z.as_view(),
                        VectorViewMut::from_slice(&mut corr),
                        Accum::Replace,
                        T::ONE,
                    )?;
                    gemv_conj_notrans_add(u, VectorView::from_slice(&corr), z.reborrow(), -T::ONE)?;

                    for ((c, &dc), &s) in coeffs.iter_mut().zip(corr.iter()).zip(&self.scales) {
                        *c = (*c + dc).scale(s);
                    }

                    gemv_conj_notrans_add(u, VectorView::from_slice(&coeffs), z, T::ONE)?;
                } else {
                    for (slot, &s) in coeffs.iter_mut().zip(&self.scales) {
                        *slot = slot.scale(s - one);
                    }

                    gemv_conj_notrans_add(u, VectorView::from_slice(&coeffs), z, T::ONE)?;
                }
            }
        }

        Ok(())
    }
}

/// One-shot convenience solver for dense regularized Hermitian PSD linear systems
/// `(k + μ I) x = rhs` via [`NystromPcg`].
///
/// When `options.adaptive_rank_doubling` is `true`, if the first CG solve does not converge and
/// the sketch rank is still below `options.max_sketch_rank`, the sketch rank is doubled and CG is
/// warm-started from the current iterate until convergence or `max_sketch_rank` is reached.
///
/// # Errors
/// Returns [`SolveError`] if validation, Nyström approximation, allocation, or CG solve fails.
pub fn nystrom_pcg_solve<T: KernelScalar>(
    k: MatrixView<'_, T>,
    mu: T::Real,
    rhs: VectorView<'_, T>,
    options: NystromPcgOptions,
    exec: Executor<'_>,
) -> Result<(Col<T>, NystromPcgReport), SolveError> {
    exec.check_cancelled()?;

    if k.nrows() != k.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = k.nrows();

    if rhs.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (rhs.len(), 1),
        });
    }

    options.validate()?;
    validate_mu(mu)?;
    check_matrix_finite_fast(k, exec)?;

    let sketch_op = DenseSketchOp { k };
    let mut sketch = IncrementalSketchState::new(n, options.seed)?;
    let mut solver = sketch.fit_from_rank(&sketch_op, mu, options.sketch_rank, options, exec)?;
    let mut x = Col::try_zeros(n)?;
    let mut report = solver.solve_dense(k, rhs, x.view_mut(), exec)?;
    let mut total_iters = report.iterations;
    let max_rank = options.max_sketch_rank.min(n);

    while !report.converged
        && options.adaptive_rank_doubling
        && solver.sketch_rank() > 0
        && solver.sketch_rank() < max_rank
    {
        let next_rank = solver.sketch_rank().saturating_mul(2).min(max_rank);

        if next_rank <= solver.sketch_rank() {
            break;
        }

        let stage_opts = options.with_sketch_rank(next_rank);
        solver = sketch.fit_from_rank(&sketch_op, mu, next_rank, stage_opts, exec)?;
        report = solver.solve_dense(k, rhs, x.view_mut(), exec)?;
        total_iters = total_iters.saturating_add(report.iterations);
    }

    report.iterations = total_iters;

    Ok((x, report))
}

/// One-shot convenience solver for matrix-free regularized Hermitian PSD linear systems
/// `(op + μ I) x = rhs` via [`NystromPcg`].
///
/// When `options.adaptive_rank_doubling` is `true`, if the first CG solve does not converge and
/// the sketch rank is still below `options.max_sketch_rank`, the sketch rank is doubled and CG is
/// warm-started from the current iterate until convergence or `max_sketch_rank` is reached.
///
/// # Errors
/// Returns [`SolveError`] if validation, Nyström approximation, allocation, or CG solve fails.
pub fn nystrom_pcg_solve_op<T: KernelScalar, O: LinOp<T> + ?Sized>(
    op: &O,
    mu: T::Real,
    rhs: VectorView<'_, T>,
    options: NystromPcgOptions,
    exec: Executor<'_>,
) -> Result<(Col<T>, NystromPcgReport), SolveError> {
    exec.check_cancelled()?;

    if op.nrows() != op.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = op.nrows();

    if rhs.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (rhs.len(), 1),
        });
    }

    options.validate()?;
    validate_mu(mu)?;

    let mut sketch = IncrementalSketchState::new(n, options.seed)?;
    let mut solver = sketch.fit_from_rank(op, mu, options.sketch_rank, options, exec)?;
    let mut x = Col::try_zeros(n)?;
    let mut report = solver.solve_op(op, rhs, x.view_mut(), exec)?;
    let mut total_iters = report.iterations;
    let max_rank = options.max_sketch_rank.min(n);

    while !report.converged
        && options.adaptive_rank_doubling
        && solver.sketch_rank() > 0
        && solver.sketch_rank() < max_rank
    {
        let next_rank = solver.sketch_rank().saturating_mul(2).min(max_rank);

        if next_rank <= solver.sketch_rank() {
            break;
        }

        let stage_opts = options.with_sketch_rank(next_rank);
        solver = sketch.fit_from_rank(op, mu, next_rank, stage_opts, exec)?;
        report = solver.solve_op(op, rhs, x.view_mut(), exec)?;
        total_iters = total_iters.saturating_add(report.iterations);
    }

    report.iterations = total_iters;

    Ok((x, report))
}

/// Matrix-free symmetric/Hermitian kernel operator backed by an entry-evaluation closure
/// `eval(i, j) -> T`.
///
/// Implements [`LinOp<T>`] without allocating an `n × n` matrix, using cache-tiled single-vector
/// (`apply`) and BLAS-3 tile-batched multi-column (`apply_block`) evaluation with parallel row
/// splitting across [`Executor`] lanes.
pub struct KernelLinOp<T: KernelScalar, F> {
    n: usize,
    eval: F,
    tile_size: usize,
    _marker: PhantomData<fn() -> T>,
}

impl<T: KernelScalar, F> fmt::Debug for KernelLinOp<T, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KernelLinOp")
            .field("n", &self.n)
            .field("tile_size", &self.tile_size)
            .finish()
    }
}

impl<T: KernelScalar, F> KernelLinOp<T, F>
where
    F: Fn(usize, usize) -> T + Sync,
{
    /// Construct an `n × n` matrix-free kernel operator from entry evaluator `eval(i, j)`.
    #[inline]
    pub fn new(n: usize, eval: F) -> Self {
        Self {
            n,
            eval,
            tile_size: DEFAULT_KERNEL_TILE_SIZE,
            _marker: PhantomData,
        }
    }

    /// Override the cache tile edge length (clamped to at least `1`).
    #[inline]
    pub fn with_tile_size(mut self, tile_size: usize) -> Self {
        self.tile_size = tile_size.max(1);
        self
    }

    /// Matrix dimension `n`.
    #[inline]
    pub const fn dim(&self) -> usize {
        self.n
    }

    /// Cache tile edge length used for tiled operator evaluation.
    #[inline]
    pub const fn tile_size(&self) -> usize {
        self.tile_size
    }

    #[inline]
    fn eval_entry(&self, trans: ConjTrans, row: usize, col: usize) -> T {
        match trans {
            ConjTrans::NoTrans => (self.eval)(row, col),
            ConjTrans::Trans => (self.eval)(col, row),
            ConjTrans::ConjTrans => (self.eval)(col, row).conj(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_vec_strip(
        &self,
        trans: ConjTrans,
        row_start: usize,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let rows = y.len();
        let tb = self.tile_size;

        if exec.lanes() > 1 && rows >= tb.saturating_mul(2) {
            let mid = ((rows / 2) / tb).max(1) * tb;
            let mid = mid.min(rows - 1);
            let (y_top, y_bot) = y.split_at(mid)?;

            let (r_top, r_bot) = exec.join(
                stack,
                |e_top, s_top| {
                    self.apply_vec_strip(trans, row_start, x, y_top, accum, alpha, e_top, s_top)
                },
                |e_bot, s_bot| {
                    self.apply_vec_strip(
                        trans,
                        row_start + mid,
                        x,
                        y_bot,
                        accum,
                        alpha,
                        e_bot,
                        s_bot,
                    )
                },
            );

            r_top?;
            r_bot?;

            return Ok(());
        }

        let n = self.n;
        let unit_alpha = alpha == T::ONE;
        let mut r_rel = 0usize;

        while r_rel + 4 <= rows {
            if r_rel.is_multiple_of(64) {
                exec.check_cancelled()?;
            }

            let gi0 = row_start + r_rel;
            let gi1 = gi0 + 1;
            let gi2 = gi0 + 2;
            let gi3 = gi0 + 3;

            let mut s0 = T::ZERO;
            let mut s1 = T::ZERO;
            let mut s2 = T::ZERO;
            let mut s3 = T::ZERO;

            for j0 in (0..n).step_by(tb) {
                let j_end = (j0 + tb).min(n);

                for j in j0..j_end {
                    let xj = x[j];
                    s0 = Arithmetic::mul_add(self.eval_entry(trans, gi0, j), xj, s0);
                    s1 = Arithmetic::mul_add(self.eval_entry(trans, gi1, j), xj, s1);
                    s2 = Arithmetic::mul_add(self.eval_entry(trans, gi2, j), xj, s2);
                    s3 = Arithmetic::mul_add(self.eval_entry(trans, gi3, j), xj, s3);
                }
            }

            let sums = [s0, s1, s2, s3];

            for (off, sum) in sums.into_iter().enumerate() {
                let scaled = if unit_alpha {
                    sum
                } else {
                    KernelScalar::mul_fast(alpha, sum)
                };

                y[r_rel + off] = if accum == Accum::Replace {
                    scaled
                } else {
                    y[r_rel + off] + scaled
                };
            }

            r_rel += 4;
        }

        while r_rel < rows {
            let gi = row_start + r_rel;
            let mut sum = T::ZERO;

            for j in 0..n {
                sum = Arithmetic::mul_add(self.eval_entry(trans, gi, j), x[j], sum);
            }

            let scaled = if unit_alpha {
                sum
            } else {
                KernelScalar::mul_fast(alpha, sum)
            };

            y[r_rel] = if accum == Accum::Replace {
                scaled
            } else {
                y[r_rel] + scaled
            };

            r_rel += 1;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_block_strip(
        &self,
        trans: ConjTrans,
        row_start: usize,
        x: MatrixView<'_, T>,
        mut y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let rows = y.nrows();
        let nrhs = x.ncols();
        let tb = self.tile_size.min(self.n).max(1);

        if exec.lanes() > 1 && rows >= tb.saturating_mul(2) {
            let mid = ((rows / 2) / tb).max(1) * tb;
            let mid = mid.min(rows - 1);
            let (y_top, y_bot) = y.split_at_rows(mid)?;

            let (r_top, r_bot) = exec.join(
                stack,
                |e_top, s_top| {
                    self.apply_block_strip(trans, row_start, x, y_top, accum, alpha, e_top, s_top)
                },
                |e_bot, s_bot| {
                    self.apply_block_strip(
                        trans,
                        row_start + mid,
                        x,
                        y_bot,
                        accum,
                        alpha,
                        e_bot,
                        s_bot,
                    )
                },
            );

            r_top?;
            r_bot?;

            return Ok(());
        }

        let n = self.n;
        let tile_req = kernel_block_lane_req::<T>(tb, nrhs);

        if stack.can_hold(tile_req) {
            let (mut k_tile, sub_stack) =
                stack.make_aligned_with::<T>(tb * tb, LANE_ALIGN, |_| T::ZERO);

            for i_rel in (0..rows).step_by(tb) {
                exec.check_cancelled()?;

                let ib = tb.min(rows - i_rel);
                let mut y_tile = y.slice_mut(i_rel..(i_rel + ib), 0..nrhs)?;

                for j0 in (0..n).step_by(tb) {
                    let jb = tb.min(n - j0);

                    for ii in 0..ib {
                        let gi = row_start + i_rel + ii;
                        let row_off = ii * jb;

                        for jj in 0..jb {
                            k_tile[row_off + jj] = self.eval_entry(trans, gi, j0 + jj);
                        }
                    }

                    let k_view = MatrixView::from_row_major(&k_tile[..ib * jb], ib, jb)?;
                    let x_tile = x.slice(j0..(j0 + jb), 0..nrhs)?;
                    let tile_accum = if j0 == 0 { accum } else { Accum::Add };

                    gemm_conj(
                        k_view,
                        Conj::No,
                        x_tile,
                        Conj::No,
                        y_tile.reborrow(),
                        tile_accum,
                        alpha,
                        Executor::Seq,
                        sub_stack,
                    )?;
                }
            }

            return Ok(());
        }

        // Allocation-free fallback when caller did not pre-size block scratch.
        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }

        let unit_alpha = alpha == T::ONE;

        for i_rel in 0..rows {
            if i_rel.is_multiple_of(32) {
                exec.check_cancelled()?;
            }

            let gi = row_start + i_rel;

            for j in 0..n {
                let raw = self.eval_entry(trans, gi, j);
                let val = if unit_alpha {
                    raw
                } else {
                    KernelScalar::mul_fast(alpha, raw)
                };

                for col in 0..nrhs {
                    y[(i_rel, col)] = Arithmetic::mul_add(val, x[(j, col)], y[(i_rel, col)]);
                }
            }
        }

        Ok(())
    }
}

impl<T: KernelScalar, F> LinOp<T> for KernelLinOp<T, F>
where
    F: Fn(usize, usize) -> T + Sync,
{
    #[inline]
    fn nrows(&self) -> usize {
        self.n
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.n
    }

    #[inline]
    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }

    fn apply_block_scratch_req(
        &self,
        _trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        if self.n == 0 || nrhs < 2 {
            return StackReq::EMPTY;
        }

        let tb = self.tile_size.min(self.n).max(1);

        exec.fission_scratch_req(kernel_block_lane_req::<T>(tb, nrhs))
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, x, y, accum, alpha, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if x.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (x.len(), 1),
            });
        }

        if y.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (y.len(), 1),
            });
        }

        if self.n == 0 || alpha == T::ZERO || is_all_zero_vec(x) {
            if accum == Accum::Replace {
                y.fill(T::ZERO);
            }

            return Ok(());
        }

        self.apply_vec_strip(trans, 0, x, y, accum, alpha, exec, scratch)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        mut y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let nrhs = x.ncols();

        if x.nrows() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, nrhs),
                actual: x.shape(),
            });
        }

        if y.shape() != (self.n, nrhs) {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, nrhs),
                actual: y.shape(),
            });
        }

        if self.n == 0 || nrhs == 0 || alpha == T::ZERO {
            if accum == Accum::Replace {
                y.fill(T::ZERO);
            }

            return Ok(());
        }

        if nrhs == 1 {
            return self.apply_trans(
                trans,
                x.column(0)?,
                y.into_column(0)?,
                accum,
                alpha,
                exec,
                scratch,
            );
        }

        self.apply_block_strip(trans, 0, x, y, accum, alpha, exec, scratch)
    }
}

// ============================================================================
// Fast incremental CholeskyQR2 stabilized Nyström helpers
// ============================================================================

/// Incremental randomized sketch state `(Ω, Y = K Ω)` preserved across both internal tail-ratio
/// doubling and outer CG rank-doubling retries so previously sketched columns are never recomputed.
struct IncrementalSketchState<T: KernelScalar> {
    n: usize,
    inv_sqrt_n: T::Real,
    rng: DeterministicRng,
    omega: Mat<T>,
    y: Mat<T>,
}

impl<T: KernelScalar> IncrementalSketchState<T> {
    fn new(n: usize, seed: u64) -> Result<Self, SolveError> {
        let inv_sqrt_n = if n > 0 {
            T::Real::from_f64(1.0 / Elementary::sqrt(n as f64))
        } else {
            T::Real::ZERO
        };

        Ok(Self {
            n,
            inv_sqrt_n,
            rng: DeterministicRng::new(seed),
            omega: Mat::try_zeros(n, 0)?,
            y: Mat::try_zeros(n, 0)?,
        })
    }

    fn fit_from_rank<O: LinOp<T> + ?Sized>(
        &mut self,
        op: &O,
        mu: T::Real,
        start_rank: usize,
        options: NystromPcgOptions,
        exec: Executor<'_>,
    ) -> Result<NystromPcg<T>, SolveError> {
        let n = self.n;

        if n == 0 || start_rank == 0 {
            return Ok(NystromPcg {
                approx: NystromFactor {
                    eigenvectors: Mat::try_zeros(n, 0)?,
                    eigenvalues: Vec::new(),
                },
                mu,
                tail_lambda: T::Real::ZERO,
                scales: Vec::new(),
                options,
                sketch_rank_used: 0,
            });
        }

        let max_rank = if options.adaptive_rank_doubling {
            options.max_sketch_rank.min(n)
        } else {
            start_rank.min(n)
        };

        let mut rank = start_rank.min(n);
        let mu_f64 = mu.to_f64();

        loop {
            exec.check_cancelled()?;

            let target_cols = rank.saturating_add(options.oversampling).min(n);

            if target_cols > self.omega.ncols() {
                let delta = target_cols - self.omega.ncols();
                let omega_delta =
                    draw_scaled_gaussian::<T>(&mut self.rng, n, delta, self.inv_sqrt_n)?;
                let y_delta = apply_sketch_block(op, omega_delta.view(), exec)?;

                let prev_omega = core::mem::replace(&mut self.omega, Mat::zeros(0, 0));
                let prev_y = core::mem::replace(&mut self.y, Mat::zeros(0, 0));
                self.omega = append_columns(prev_omega, omega_delta)?;
                self.y = append_columns(prev_y, y_delta)?;

                // Orthonormalize `omega` and apply the matching right transform to `y` so
                // `Y = K * Omega` holds identically without re-applying `K` to earlier columns.
                orthonormalize_sketch_pair(&mut self.omega, &mut self.y, op, exec)?;
            }

            let approx = finish_stabilized_nystrom(
                self.omega.view(),
                self.y.view(),
                rank,
                options.shift,
                exec,
            )?;

            let retained = approx.rank();
            let tail_lambda = if retained > 0 && retained == rank {
                approx.eigenvalues()[retained - 1]
            } else {
                T::Real::ZERO
            };

            let tail_ratio = if retained < n {
                tail_lambda.to_f64() / mu_f64
            } else {
                0.0
            };

            if options.adaptive_rank_doubling
                && rank < max_rank
                && retained == rank
                && retained < n
                && tail_ratio > options.max_tail_ratio
            {
                let next_rank = rank.saturating_mul(2).min(max_rank);

                if next_rank > rank {
                    rank = next_rank;
                    continue;
                }
            }

            let scales = build_ftu_scales::<T>(approx.eigenvalues(), tail_lambda, mu)?;

            return Ok(NystromPcg {
                approx,
                mu,
                tail_lambda,
                scales,
                options,
                sketch_rank_used: rank,
            });
        }
    }
}

fn draw_scaled_gaussian<T: KernelScalar>(
    rng: &mut DeterministicRng,
    nrows: usize,
    ncols: usize,
    scale: T::Real,
) -> Result<Mat<T>, SolveError> {
    let mat = Mat::try_from_fn(nrows, ncols, |_, _| rng.next_gaussian::<T>().scale(scale))?;

    Ok(mat)
}

fn apply_sketch_block<T: KernelScalar, O: LinOp<T> + ?Sized>(
    op: &O,
    omega: MatrixView<'_, T>,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let n = op.nrows();
    let l = omega.ncols();
    let mut y = Mat::try_zeros(n, l)?;

    if n == 0 || l == 0 {
        return Ok(y);
    }

    let req = op.apply_block_scratch_req(ConjTrans::NoTrans, l, exec);
    let mut buf = MemBuffer::new(req);

    op.apply_block(
        ConjTrans::NoTrans,
        omega,
        y.view_mut(),
        Accum::Replace,
        T::ONE,
        exec,
        MemStack::new(&mut buf),
    )?;

    Ok(y)
}

fn append_columns<T: KernelScalar>(left: Mat<T>, right: Mat<T>) -> Result<Mat<T>, SolveError> {
    let n = left.nrows();
    let c1 = left.ncols();
    let c2 = right.ncols();

    if c1 == 0 {
        return Ok(right);
    }

    if c2 == 0 {
        return Ok(left);
    }

    let mut out = Mat::try_zeros(n, c1 + c2)?;

    for j in 0..c1 {
        let src = left.view().column(j)?;
        let mut dst = out.view_mut().into_column(j)?;

        if let (Some(s), Some(d)) = (src.as_slice(), dst.as_mut_slice()) {
            d.copy_from_slice(s);
        } else {
            for i in 0..n {
                dst[i] = src[i];
            }
        }
    }

    for j in 0..c2 {
        let src = right.view().column(j)?;
        let mut dst = out.view_mut().into_column(c1 + j)?;

        if let (Some(s), Some(d)) = (src.as_slice(), dst.as_mut_slice()) {
            d.copy_from_slice(s);
        } else {
            for i in 0..n {
                dst[i] = src[i];
            }
        }
    }

    Ok(out)
}

/// Orthonormalize `omega` in place (`omega <- omega * R⁻¹`) and apply the exact same right
/// triangular transform to `y` (`y <- y * R⁻¹`) so `y == K * omega` is preserved without
/// re-multiplying `K`. Uses 1-2 passes of BLAS-3 CholeskyQR with automatic Householder QR fallback
/// when `omega` is nearly square or ill-conditioned.
fn orthonormalize_sketch_pair<T: KernelScalar, O: LinOp<T> + ?Sized>(
    omega: &mut Mat<T>,
    y: &mut Mat<T>,
    op: &O,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let (n, l) = omega.shape();

    if n == 0 || l == 0 {
        return Ok(());
    }

    if l <= n / 2 {
        let mut well_conditioned = true;

        for pass in 0..2 {
            let mut gram = gemm_alloc_exec(
                omega.view(),
                ConjTrans::ConjTrans,
                omega.view(),
                ConjTrans::NoTrans,
                T::ONE,
                exec,
            )?;

            symmetrize_hermitian_in_place(&mut gram);

            let chol_req = Cholesky::<T>::factor_scratch_req(l, exec);
            let mut chol_buf = MemBuffer::new(chol_req);

            let Ok(chol) = Cholesky::factor(gram.view(), Side::Lower, exec, &mut chol_buf) else {
                well_conditioned = false;
                break;
            };

            let ratio = cholesky_diag_ratio(chol.factors());

            if !ratio.is_finite() || ratio < 1e-3 {
                well_conditioned = false;
                break;
            }

            let trsm_req = trsm_scratch_req::<T>(OpSide::Right, n, l, exec);
            let mut trsm_buf = MemBuffer::new(trsm_req);

            trsm(
                OpSide::Right,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                chol.factors(),
                omega.view_mut(),
                exec,
                MemStack::new(&mut trsm_buf),
            )?;
            trsm(
                OpSide::Right,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                chol.factors(),
                y.view_mut(),
                exec,
                MemStack::new(&mut trsm_buf),
            )?;

            if pass == 0 && ratio >= 0.25 {
                // Single pass on a well-conditioned Gaussian sketch already achieves
                // `||Q^H Q - I|| <= O(eps * cond^2) <= 16 * eps`.
                return Ok(());
            }

            if pass == 1 && ratio < 0.5 {
                well_conditioned = false;
                break;
            }
        }

        if well_conditioned {
            return Ok(());
        }
    }

    // Householder QR fallback for nearly square (`l > n / 2`) or ill-conditioned sketches.
    let q = thin_qr_q_exec(omega.view(), exec)?;
    let y_q = apply_sketch_block(op, q.view(), exec)?;
    *omega = q;
    *y = y_q;

    Ok(())
}

fn finish_stabilized_nystrom<T: KernelScalar>(
    omega: MatrixView<'_, T>,
    y: MatrixView<'_, T>,
    target_rank: usize,
    shift: Option<f64>,
    exec: Executor<'_>,
) -> Result<NystromFactor<T>, SolveError> {
    let (n, l) = y.shape();
    let y_norm = matrix_norm_frobenius_f64(y);

    if !y_norm.is_finite() {
        return Err(SolveError::NonFinite);
    }

    if y_norm == 0.0 || target_rank == 0 {
        return Ok(NystromFactor {
            eigenvectors: Mat::try_zeros(n, 0)?,
            eigenvalues: Vec::new(),
        });
    }

    let eps = T::Real::EPSILON.to_f64();
    let mut nu = shift.unwrap_or(eps * y_norm);
    let (chol, mut z) = factor_shifted_gram_exec(omega, y, y_norm, &mut nu, exec)?;

    let trsm_req = trsm_scratch_req::<T>(OpSide::Right, n, l, exec);
    let mut trsm_buf = MemBuffer::new(trsm_req);

    trsm(
        OpSide::Right,
        Side::Lower,
        Diag::NonUnit,
        ConjTrans::ConjTrans,
        chol.factors(),
        z.view_mut(),
        exec,
        MemStack::new(&mut trsm_buf),
    )?;

    fast_tall_nystrom_svd(z, target_rank, nu, exec)
}

fn factor_shifted_gram_exec<T: KernelScalar>(
    omega: MatrixView<'_, T>,
    y: MatrixView<'_, T>,
    y_norm: f64,
    nu: &mut f64,
    exec: Executor<'_>,
) -> Result<(Cholesky<T>, Mat<T>), SolveError> {
    let (_n, l) = y.shape();
    let eps = T::Real::EPSILON.to_f64();
    let min_step = (eps * y_norm).max(T::Real::MIN_POSITIVE.to_f64() * 1024.0);
    let chol_req = Cholesky::<T>::factor_scratch_req(l, exec);
    let mut chol_buf = MemBuffer::new(chol_req);

    for attempt in 0..12 {
        exec.check_cancelled()?;

        let nu_real = T::Real::from_f64(*nu);
        let y_nu = add_scaled_matrix(y, omega, nu_real)?;

        let mut b = gemm_alloc_exec(
            omega,
            ConjTrans::ConjTrans,
            y_nu.view(),
            ConjTrans::NoTrans,
            T::ONE,
            exec,
        )?;

        symmetrize_hermitian_in_place(&mut b);

        match Cholesky::factor(b.view(), Side::Lower, exec, &mut chol_buf) {
            Ok(chol) => return Ok((chol, y_nu)),
            Err(SolveError::Numeric(gemmstone_core::NumericError::NotPositiveDefinite {
                pivot,
            })) => {
                if attempt == 11 {
                    return Err(SolveError::not_positive_definite(pivot));
                }

                *nu = if *nu <= 0.0 {
                    min_step
                } else {
                    (*nu * 10.0).max(min_step)
                };
            }
            Err(err) => return Err(err),
        }
    }

    Err(SolveError::not_positive_definite(0))
}

/// Fast backward-stable thin SVD of tall-skinny `Z ∈ F^{n × l}` for stabilized Nyström:
///
/// - For small or nearly square shapes (`n <= 2 * l` or `l <= 16`), computes `Svd::compute`
///   directly.
/// - For tall-skinny shapes (`n > 2 * l` and `l > 16`), computes `Z = Q * R` via BLAS-3
///   Shifted-CholeskyQR2/3 (falling back seamlessly to blocked Householder `Qr` if `Z` is
///   numerically rank-deficient), runs `Svd::compute` on the tiny `l × l` matrix `R`, and
///   forms `U = Q * U_R[:, 0..r]` in a single BLAS-3 GEMM.
fn fast_tall_nystrom_svd<T: KernelScalar>(
    z: Mat<T>,
    target_rank: usize,
    nu: f64,
    exec: Executor<'_>,
) -> Result<NystromFactor<T>, SolveError> {
    let (n, l) = z.shape();

    if n == 0 || l == 0 || target_rank == 0 {
        return Ok(NystromFactor {
            eigenvectors: Mat::try_zeros(n, 0)?,
            eigenvalues: Vec::new(),
        });
    }

    if n <= l.saturating_mul(2) || l <= 16 {
        let req = Svd::<T>::compute_scratch_req(n, l, SvdJob::Thin, exec);
        let mut buf = MemBuffer::new(req);
        let svd = Svd::compute(z.view(), SvdJob::Thin, exec, &mut buf)?;

        return extract_nystrom_from_svd(svd.u(), svd.singular_values(), target_rank, nu);
    }

    if let Some((q, r_mat)) = try_cholesky_qr_tall(z.view(), exec)? {
        let req = Svd::<T>::compute_scratch_req(l, l, SvdJob::Thin, exec);
        let mut buf = MemBuffer::new(req);
        let svd_r = Svd::compute(r_mat.view(), SvdJob::Thin, exec, &mut buf)?;
        let eigenvalues =
            extract_nystrom_eigenvalues::<T>(svd_r.singular_values(), target_rank, nu);
        let rank = eigenvalues.len();

        if rank == 0 {
            return Ok(NystromFactor {
                eigenvectors: Mat::try_zeros(n, 0)?,
                eigenvalues,
            });
        }

        let u_r = svd_r.u().slice(0..l, 0..rank)?;
        let eigenvectors = gemm_alloc_exec(
            q.view(),
            ConjTrans::NoTrans,
            u_r,
            ConjTrans::NoTrans,
            T::ONE,
            exec,
        )?;

        return Ok(NystromFactor {
            eigenvectors,
            eigenvalues,
        });
    }

    // Householder R-SVD fallback (always succeeds even for rank-deficient `Z`).
    let qr_req = Qr::<T>::factor_scratch_req(n, l, exec);
    let mut qr_buf = MemBuffer::new(qr_req);
    let qr = Qr::factor(z.view(), exec, &mut qr_buf)?;
    let factors = qr.factors();
    let mut r_mat = Mat::try_zeros(l, l)?;

    for col in 0..l {
        for row in 0..=col {
            r_mat[(row, col)] = factors[(row, col)];
        }
    }

    let svd_req = Svd::<T>::compute_scratch_req(l, l, SvdJob::Thin, exec);
    let mut svd_buf = MemBuffer::new(svd_req);
    let svd_r = Svd::compute(r_mat.view(), SvdJob::Thin, exec, &mut svd_buf)?;
    let eigenvalues = extract_nystrom_eigenvalues::<T>(svd_r.singular_values(), target_rank, nu);
    let rank = eigenvalues.len();

    if rank == 0 {
        return Ok(NystromFactor {
            eigenvectors: Mat::try_zeros(n, 0)?,
            eigenvalues,
        });
    }

    let mut u_out = Mat::try_zeros(n, rank)?;
    let u_r = svd_r.u();

    for col in 0..rank {
        for row in 0..l {
            u_out[(row, col)] = u_r[(row, col)];
        }
    }

    let apply_req = Qr::<T>::solve_scratch_req(n, l, rank, exec);
    let mut apply_buf = MemBuffer::new(apply_req);

    qr.apply_q_in_place(u_out.view_mut(), exec, MemStack::new(&mut apply_buf))?;

    Ok(NystromFactor {
        eigenvectors: u_out,
        eigenvalues,
    })
}

type ThinQrPair<T> = (Mat<T>, Mat<T>);

/// Attempt BLAS-3 Shifted-CholeskyQR2/3 factorization `Z = Q * R` (`Q^H Q = I` to machine
/// precision, `R = Q^H Z`). Returns `Ok(None)` to trigger Householder QR fallback if `Z` is
/// numerically rank-deficient.
fn try_cholesky_qr_tall<T: KernelScalar>(
    z: MatrixView<'_, T>,
    exec: Executor<'_>,
) -> Result<Option<ThinQrPair<T>>, SolveError> {
    let (n, l) = z.shape();
    let chol_req = Cholesky::<T>::factor_scratch_req(l, exec);
    let mut chol_buf = MemBuffer::new(chol_req);
    let trsm_req = trsm_scratch_req::<T>(OpSide::Right, n, l, exec);
    let mut trsm_buf = MemBuffer::new(trsm_req);

    let mut q = Mat::try_from_view(z)?;
    let mut g1 = gemm_alloc_exec(
        q.view(),
        ConjTrans::ConjTrans,
        q.view(),
        ConjTrans::NoTrans,
        T::ONE,
        exec,
    )?;

    symmetrize_hermitian_in_place(&mut g1);

    let mut shifted = false;
    let chol1 = match Cholesky::factor(g1.view(), Side::Lower, exec, &mut chol_buf) {
        Ok(c) => c,
        Err(SolveError::Numeric(gemmstone_core::NumericError::NotPositiveDefinite { .. })) => {
            // Shifted CholeskyQR3 preconditioning pass (Fukaya et al. 2020).
            let z_norm = matrix_norm_frobenius_f64(z);

            if !z_norm.is_finite() || z_norm == 0.0 {
                return Ok(None);
            }

            let shift = 11.0 * T::Real::EPSILON.to_f64() * (z_norm * z_norm);

            if !shift.is_finite() || shift <= 0.0 {
                return Ok(None);
            }

            let shift_t = T::from_real(T::Real::from_f64(shift));

            for i in 0..l {
                g1[(i, i)] += shift_t;
            }

            let Ok(c) = Cholesky::factor(g1.view(), Side::Lower, exec, &mut chol_buf) else {
                return Ok(None);
            };

            shifted = true;
            c
        }
        Err(err) => return Err(err),
    };

    trsm(
        OpSide::Right,
        Side::Lower,
        Diag::NonUnit,
        ConjTrans::ConjTrans,
        chol1.factors(),
        q.view_mut(),
        exec,
        MemStack::new(&mut trsm_buf),
    )?;

    // Pass 2 (and Pass 3 when Pass 1 was shifted or Pass 2 still saw moderate non-orthogonality).
    let mut fast_r: Option<Mat<T>> = None;

    for pass in 0..2 {
        let mut g = gemm_alloc_exec(
            q.view(),
            ConjTrans::ConjTrans,
            q.view(),
            ConjTrans::NoTrans,
            T::ONE,
            exec,
        )?;

        symmetrize_hermitian_in_place(&mut g);

        let Ok(chol) = Cholesky::factor(g.view(), Side::Lower, exec, &mut chol_buf) else {
            return Ok(None);
        };

        let ratio = cholesky_diag_ratio(chol.factors());

        trsm(
            OpSide::Right,
            Side::Lower,
            Diag::NonUnit,
            ConjTrans::ConjTrans,
            chol.factors(),
            q.view_mut(),
            exec,
            MemStack::new(&mut trsm_buf),
        )?;

        if pass == 0 && !shifted && ratio >= 0.5 {
            // `Q = Z * L1^{-H} * L2^{-H}` => `Z = Q * (L2^H * L1^H)` with exact upper-triangular R.
            let l1 = copy_lower_triangle(chol1.factors())?;
            let l2 = copy_lower_triangle(chol.factors())?;
            let r_prod = gemm_alloc_exec(
                l2.view(),
                ConjTrans::ConjTrans,
                l1.view(),
                ConjTrans::ConjTrans,
                T::ONE,
                exec,
            )?;

            fast_r = Some(r_prod);
            break;
        }

        if pass == 1 && ratio < 0.9 {
            // Still not orthogonally converged — fall back to Householder QR.
            return Ok(None);
        }
    }

    let r_mat = match fast_r {
        Some(r) => r,
        None => gemm_alloc_exec(
            q.view(),
            ConjTrans::ConjTrans,
            z,
            ConjTrans::NoTrans,
            T::ONE,
            exec,
        )?,
    };

    Ok(Some((q, r_mat)))
}

fn extract_nystrom_eigenvalues<T: KernelScalar>(
    singular_values: &[T::Real],
    target_rank: usize,
    nu: f64,
) -> Vec<T::Real> {
    let k_max = target_rank.min(singular_values.len());
    let mut eigenvalues = Vec::with_capacity(k_max);

    for &s in &singular_values[..k_max] {
        let s_f64 = s.to_f64();
        let lam = (s_f64 * s_f64 - nu).max(0.0);

        if lam > 0.0 {
            eigenvalues.push(T::Real::from_f64(lam));
        } else {
            break;
        }
    }

    eigenvalues
}

fn extract_nystrom_from_svd<T: KernelScalar>(
    u_full: MatrixView<'_, T>,
    singular_values: &[T::Real],
    target_rank: usize,
    nu: f64,
) -> Result<NystromFactor<T>, SolveError> {
    let n = u_full.nrows();
    let eigenvalues = extract_nystrom_eigenvalues::<T>(singular_values, target_rank, nu);
    let rank = eigenvalues.len();

    if rank == 0 {
        return Ok(NystromFactor {
            eigenvectors: Mat::try_zeros(n, 0)?,
            eigenvalues,
        });
    }

    let u_slice = u_full.slice(0..n, 0..rank)?;
    let eigenvectors = Mat::try_from_view(u_slice)?;

    Ok(NystromFactor {
        eigenvectors,
        eigenvalues,
    })
}

fn cholesky_diag_ratio<T: KernelScalar>(factors: MatrixView<'_, T>) -> f64 {
    let l = factors.nrows();

    if l == 0 {
        return 1.0;
    }

    let mut min_d = f64::INFINITY;
    let mut max_d = 0.0_f64;

    for i in 0..l {
        let d = factors[(i, i)].real().to_f64();

        if !d.is_finite() || d <= 0.0 {
            return 0.0;
        }

        if d < min_d {
            min_d = d;
        }

        if d > max_d {
            max_d = d;
        }
    }

    min_d / max_d
}

fn thin_qr_q_exec<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let (m, n) = mat.shape();
    let k = m.min(n);

    if k == 0 {
        return Ok(Mat::try_zeros(m, 0)?);
    }

    let factor_req = Qr::<T>::factor_scratch_req(m, n, exec);
    let mut factor_buf = MemBuffer::new(factor_req);
    let qr = Qr::factor(mat, exec, &mut factor_buf)?;

    let mut q = Mat::try_zeros(m, k)?;

    for i in 0..k {
        q[(i, i)] = T::ONE;
    }

    let solve_req = Qr::<T>::solve_scratch_req(m, n, k, exec);
    let mut solve_buf = MemBuffer::new(solve_req);

    qr.apply_q_in_place(q.view_mut(), exec, MemStack::new(&mut solve_buf))?;

    Ok(q)
}

fn symmetrize_hermitian_in_place<T: KernelScalar>(mat: &mut Mat<T>) {
    let n = mat.nrows();
    let half = T::Real::from_f64(0.5);

    for i in 0..n {
        let diag = mat[(i, i)].real();
        mat[(i, i)] = T::from_real(diag);

        for j in (i + 1)..n {
            let avg = (mat[(i, j)] + mat[(j, i)].conj()).scale(half);
            mat[(i, j)] = avg;
            mat[(j, i)] = avg.conj();
        }
    }
}

fn gemm_alloc_exec<T: KernelScalar>(
    a: MatrixView<'_, T>,
    trans_a: ConjTrans,
    b: MatrixView<'_, T>,
    trans_b: ConjTrans,
    alpha: T,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let (a_view, conj_a) = match trans_a {
        ConjTrans::NoTrans => (a, Conj::No),
        ConjTrans::Trans => (a.transpose(), Conj::No),
        ConjTrans::ConjTrans => (a.transpose(), Conj::Yes),
    };
    let (b_view, conj_b) = match trans_b {
        ConjTrans::NoTrans => (b, Conj::No),
        ConjTrans::Trans => (b.transpose(), Conj::No),
        ConjTrans::ConjTrans => (b.transpose(), Conj::Yes),
    };

    let m = a_view.nrows();
    let k = a_view.ncols();
    let n = b_view.ncols();

    if k != b_view.nrows() {
        return Err(SolveError::DimensionMismatch {
            expected: (k, n),
            actual: b_view.shape(),
        });
    }

    let mut out = Mat::try_zeros(m, n)?;

    if m == 0 || n == 0 || k == 0 || alpha == T::ZERO {
        return Ok(out);
    }

    let req = gemm_scratch_req::<T>(m, k, n, exec);
    let mut buf = MemBuffer::new(req);

    gemm_conj(
        a_view,
        conj_a,
        b_view,
        conj_b,
        out.view_mut(),
        Accum::Replace,
        alpha,
        exec,
        MemStack::new(&mut buf),
    )?;

    Ok(out)
}

#[inline]
fn kernel_block_lane_req<T: KernelScalar>(tb: usize, nrhs: usize) -> StackReq {
    StackReq::new_aligned::<T>(tb.saturating_mul(tb), LANE_ALIGN).and(gemm_scratch_req::<T>(
        tb,
        tb,
        nrhs,
        Executor::Seq,
    ))
}

#[inline]
fn validate_mu<R: Float>(mu: R) -> Result<(), SolveError> {
    if !mu.is_finite() || mu <= R::ZERO {
        return Err(SolveError::InvalidOption {
            name: "mu",
            requirement: "finite and strictly positive",
        });
    }

    Ok(())
}

fn add_scaled_matrix<T: KernelScalar>(
    y: MatrixView<'_, T>,
    omega: MatrixView<'_, T>,
    nu: T::Real,
) -> Result<Mat<T>, SolveError> {
    let mut out = Mat::try_from_view(y)?;

    if nu == T::Real::ZERO {
        return Ok(out);
    }

    let nu_t = T::from_real(nu);

    if let (Some(src), Some(dst)) = (omega.as_col_major_slice(), out.as_col_major_slice_mut()) {
        axpy_contiguous(nu_t, src, dst)?;

        return Ok(out);
    }

    let (n, l) = y.shape();

    for j in 0..l {
        for i in 0..n {
            out[(i, j)] += omega[(i, j)].scale(nu);
        }
    }

    Ok(out)
}

fn copy_lower_triangle<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
    let l = mat.nrows();
    let mut out = Mat::try_zeros(l, l)?;

    for j in 0..l {
        for i in j..l {
            out[(i, j)] = mat[(i, j)];
        }
    }

    Ok(out)
}

#[allow(clippy::eq_op)]
fn check_slice_finite_parallel<T: KernelScalar>(slice: &[T], exec: Executor<'_>) -> bool {
    const MIN_PARALLEL_LEN: usize = 65_536;

    if exec.lanes() > 1 && slice.len() >= MIN_PARALLEL_LEN {
        let mid = slice.len() / 2;
        let (left, right) = slice.split_at(mid);
        let mut empty = [];
        let (ok_l, ok_r) = exec.join(
            MemStack::new(&mut empty),
            |e_l, _| check_slice_finite_parallel(left, e_l),
            |e_r, _| check_slice_finite_parallel(right, e_r),
        );

        return ok_l && ok_r;
    }

    let (chunks, rem) = slice.as_chunks::<8>();
    let mut a0 = T::ZERO;
    let mut a1 = T::ZERO;
    let mut a2 = T::ZERO;
    let mut a3 = T::ZERO;
    for chunk in chunks {
        a0 += (chunk[0] - chunk[0]) + (chunk[4] - chunk[4]);
        a1 += (chunk[1] - chunk[1]) + (chunk[5] - chunk[5]);
        a2 += (chunk[2] - chunk[2]) + (chunk[6] - chunk[6]);
        a3 += (chunk[3] - chunk[3]) + (chunk[7] - chunk[7]);
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    for &v in rem {
        acc += v - v;
    }
    acc.is_finite() && (acc == T::ZERO || slice.iter().all(|v| v.is_finite()))
}

fn check_matrix_finite_fast<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    if let Some(slice) = mat
        .as_col_major_slice()
        .or_else(|| mat.as_row_major_slice())
    {
        if check_slice_finite_parallel(slice, exec) {
            return Ok(());
        }

        return Err(SolveError::NonFinite);
    }

    check_matrix_finite(mat)
}

fn validate_solve_vectors<T: KernelScalar>(
    n: usize,
    rhs: VectorView<'_, T>,
    x: VectorView<'_, T>,
) -> Result<(), SolveError> {
    if rhs.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (rhs.len(), 1),
        });
    }

    if x.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (x.len(), 1),
        });
    }

    if !rhs.iter().all(|v| v.is_finite()) || !x.iter().all(|v| v.is_finite()) {
        return Err(SolveError::NonFinite);
    }

    Ok(())
}

fn build_ftu_scales<T: KernelScalar>(
    eigenvalues: &[T::Real],
    tail_lambda: T::Real,
    mu: T::Real,
) -> Result<Vec<T::Real>, SolveError> {
    let mut scales = Vec::new();
    scales.try_reserve_exact(eigenvalues.len()).map_err(|_| {
        SolveError::from(ShapeError::AllocationFailed {
            elements: eigenvalues.len(),
        })
    })?;

    let mf = mu.to_f64();
    let tf = tail_lambda.to_f64();
    let min_scale = T::Real::MIN_POSITIVE.to_f64();

    for &lam in eigenvalues {
        let lf = lam.to_f64();
        let s = ((tf + mf) / (lf + mf)).clamp(min_scale, 1.0);
        scales.push(T::Real::from_f64(s));
    }

    Ok(scales)
}

#[inline]
fn is_all_zero_vec<T: KernelScalar>(v: VectorView<'_, T>) -> bool {
    if let Some(slice) = v.as_slice() {
        slice.iter().all(|&x| x == T::ZERO)
    } else {
        v.iter().all(|&x| x == T::ZERO)
    }
}

#[inline]
fn scalar_abs_sq_f64<T: KernelScalar>(x: T) -> f64 {
    let re = x.real().to_f64();

    if T::IS_REAL {
        re * re
    } else {
        let im = x.imag().to_f64();
        re * re + im * im
    }
}

#[inline]
fn slice_norm2_sq_f64<T: KernelScalar>(slice: &[T]) -> f64 {
    let (chunks, rem) = slice.as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;

    for chunk in chunks {
        s0 += scalar_abs_sq_f64(chunk[0]);
        s1 += scalar_abs_sq_f64(chunk[1]);
        s2 += scalar_abs_sq_f64(chunk[2]);
        s3 += scalar_abs_sq_f64(chunk[3]);
    }

    let mut sum = (s0 + s1) + (s2 + s3);

    for &x in rem {
        sum += scalar_abs_sq_f64(x);
    }

    sum
}

#[inline]
fn view_norm2_sq_f64<T: KernelScalar>(v: VectorView<'_, T>) -> f64 {
    if let Some(slice) = v.as_slice() {
        return slice_norm2_sq_f64(slice);
    }

    let mut sum = 0.0_f64;

    for &x in v.iter() {
        sum += scalar_abs_sq_f64(x);
    }

    sum
}

fn matrix_norm_frobenius_f64<T: KernelScalar>(mat: MatrixView<'_, T>) -> f64 {
    let mut max_abs = 0.0_f64;

    if let Some(slice) = mat
        .as_col_major_slice()
        .or_else(|| mat.as_row_major_slice())
    {
        for &x in slice {
            let a = x.abs().to_f64();

            if !a.is_finite() {
                return a;
            }

            if a > max_abs {
                max_abs = a;
            }
        }

        if max_abs == 0.0 {
            return 0.0;
        }

        let inv = 1.0 / max_abs;
        let mut sum_sq = 0.0_f64;

        for &x in slice {
            let s = x.abs().to_f64() * inv;
            sum_sq += s * s;
        }

        return max_abs * Elementary::sqrt(sum_sq);
    }

    let (m, n) = mat.shape();

    for j in 0..n {
        for i in 0..m {
            let a = mat[(i, j)].abs().to_f64();

            if !a.is_finite() {
                return a;
            }

            if a > max_abs {
                max_abs = a;
            }
        }
    }

    if max_abs == 0.0 {
        return 0.0;
    }

    let inv = 1.0 / max_abs;
    let mut sum_sq = 0.0_f64;

    for j in 0..n {
        for i in 0..m {
            let s = mat[(i, j)].abs().to_f64() * inv;
            sum_sq += s * s;
        }
    }

    max_abs * Elementary::sqrt(sum_sq)
}

/// Internal dense sketching operator using BLAS-3 `gemm_conj` with the caller's [`Executor`].
struct DenseSketchOp<'a, T: KernelScalar> {
    k: MatrixView<'a, T>,
}

impl<T: KernelScalar> LinOp<T> for DenseSketchOp<'_, T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.k.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.k.ncols()
    }

    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        let (m, k_dim) = self.shape_for(trans);

        gemm_scratch_req::<T>(m, k_dim, nrhs, exec)
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        parallel_hermitian_dense_gemv(
            self.k,
            ConjTrans::NoTrans,
            x,
            y,
            accum,
            alpha,
            exec,
            scratch,
        )
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let (k_view, conj_k) = match trans {
            ConjTrans::NoTrans => (self.k, Conj::No),
            ConjTrans::Trans => (self.k.transpose(), Conj::No),
            ConjTrans::ConjTrans => (self.k.transpose(), Conj::Yes),
        };

        gemm_conj(k_view, conj_k, x, Conj::No, y, accum, alpha, exec, scratch)?;

        Ok(())
    }
}

/// Internal dense shifted operator `(K + μ I)` using SIMD streaming row-major GEMV + `exec.join`.
struct ShiftedDenseOp<'a, T: KernelScalar> {
    k: MatrixView<'a, T>,
    mu: T::Real,
}

impl<T: KernelScalar> LinOp<T> for ShiftedDenseOp<'_, T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.k.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.k.ncols()
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        hermitian_dense_gemv_scratch_req::<T>(self.k.nrows(), exec)
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, x, y, accum, alpha, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = self.k.nrows();

        if x.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x.len(), 1),
            });
        }

        if y.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (y.len(), 1),
            });
        }

        if n == 0 || alpha == T::ZERO || is_all_zero_vec(x) {
            if accum == Accum::Replace {
                y.fill(T::ZERO);
            }

            return Ok(());
        }

        parallel_hermitian_dense_gemv(self.k, trans, x, y.reborrow(), accum, alpha, exec, scratch)?;

        let shift_coeff = alpha.scale(self.mu);

        if shift_coeff != T::ZERO {
            axpy(shift_coeff, x, y)?;
        }

        Ok(())
    }
}

/// Lightweight borrowed shifted operator `(op + μ I)` using SIMD `axpy` for the ridge term.
struct ShiftedLinOpRef<'a, T: KernelScalar, O: LinOp<T> + ?Sized> {
    op: &'a O,
    mu: T::Real,
}

impl<T: KernelScalar, O: LinOp<T> + ?Sized> LinOp<T> for ShiftedLinOpRef<'_, T, O> {
    #[inline]
    fn nrows(&self) -> usize {
        self.op.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.op.ncols()
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.op.apply_scratch_req(exec)
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, x, y, accum, alpha, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        self.op
            .apply_trans(trans, x, y.reborrow(), accum, alpha, exec, scratch)?;

        let shift_coeff = alpha.scale(self.mu);

        if shift_coeff != T::ZERO {
            axpy(shift_coeff, x, y)?;
        }

        Ok(())
    }
}

#[inline]
fn hermitian_dense_gemv_scratch_req<T: KernelScalar>(n: usize, exec: Executor<'_>) -> StackReq {
    if T::IS_REAL && n >= 256 {
        StackReq::new_aligned::<T>(exec.lanes().max(1).saturating_mul(n), LANE_ALIGN)
    } else {
        StackReq::EMPTY
    }
}

/// Equal-area lower-triangle split index in `[j_start, j_end)` so `left_lanes` and `right_lanes`
/// read the same number of lower-triangle entries (`~0.5 * n^2 / lanes` per lane).
#[inline]
fn split_lower_tri_equal_area(
    n: usize,
    j_start: usize,
    j_end: usize,
    left_lanes: usize,
    total_lanes: usize,
) -> usize {
    let rem_s = (n - j_start) as f64;
    let rem_e = (n - j_end) as f64;
    let frac = (left_lanes as f64) / (total_lanes as f64);
    let rem_mid_sq = rem_s * rem_s - (rem_s * rem_s - rem_e * rem_e) * frac;
    let rem_mid = Elementary::sqrt(rem_mid_sq.max(0.0));
    let raw = n.saturating_sub(rem_mid as usize);
    let aligned = raw & !3;
    aligned.clamp(j_start + 1, j_end - 1)
}

#[allow(clippy::too_many_arguments)]
fn parallel_hemv_lower_rec<T: KernelScalar>(
    cols: &[T],
    n: usize,
    j_start: usize,
    j_end: usize,
    x: &[T],
    y_out: &mut [T],
    y_extra: &mut [T],
    lanes: usize,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    if lanes > 1 && j_end - j_start >= 8 && y_extra.len() >= n {
        let left_lanes = lanes / 2;
        let right_lanes = lanes - left_lanes;
        let j_mid = split_lower_tri_equal_area(n, j_start, j_end, left_lanes, lanes);
        let left_extra_len = (left_lanes - 1) * n;
        let (left_extra, rest) = y_extra.split_at_mut(left_extra_len);
        let (y_right, right_extra) = rest.split_at_mut(n);

        let mut empty = [];
        let (r1, r2) = exec.join(
            MemStack::new(&mut empty),
            |e1, _| {
                parallel_hemv_lower_rec(
                    cols, n, j_start, j_mid, x, y_out, left_extra, left_lanes, e1,
                )
            },
            |e2, _| {
                parallel_hemv_lower_rec(
                    cols,
                    n,
                    j_mid,
                    j_end,
                    x,
                    y_right,
                    right_extra,
                    right_lanes,
                    e2,
                )
            },
        );
        r1?;
        r2?;

        axpy_contiguous(T::ONE, &y_right[j_mid..n], &mut y_out[j_mid..n])?;
        return Ok(());
    }

    hemv_lower_col_range(cols, n, j_start, j_end, x, y_out)?;
    Ok(())
}

/// Fast Hermitian dense GEMV `y <- alpha * op(K) * x` exploiting `Kᴴ == K` so column-major `K`
/// reads only the lower triangle (`50%` DRAM traffic) on real symmetric systems with sufficient
/// scratch, or streams contiguous row-major SIMD GEMV otherwise.
#[allow(clippy::too_many_arguments)]
fn parallel_hermitian_dense_gemv<T: KernelScalar>(
    k: MatrixView<'_, T>,
    trans: ConjTrans,
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = k.nrows();
    if T::IS_REAL
        && n >= 256
        && n == k.ncols()
        && let (Some(col_slice), Some(xs), Some(ys)) =
            (k.as_col_major_slice(), x.as_slice(), y.as_mut_slice())
    {
        let lanes = exec.lanes().max(1);
        let need_direct = accum == Accum::Replace && alpha == T::ONE;
        let scratch_vecs = if need_direct { lanes - 1 } else { lanes };
        let req = StackReq::new_aligned::<T>(scratch_vecs.saturating_mul(n), LANE_ALIGN);
        if stack.can_hold(req) {
            if need_direct {
                ys.fill(T::ZERO);
                let (mut y_extra, _) =
                    stack.make_aligned_with::<T>(scratch_vecs * n, LANE_ALIGN, |_| T::ZERO);
                parallel_hemv_lower_rec(col_slice, n, 0, n, xs, ys, &mut y_extra, lanes, exec)?;
            } else {
                let (mut scratch_buf, _) =
                    stack.make_aligned_with::<T>(scratch_vecs * n, LANE_ALIGN, |_| T::ZERO);
                let (y_acc, y_extra) = scratch_buf.split_at_mut(n);
                parallel_hemv_lower_rec(col_slice, n, 0, n, xs, y_acc, y_extra, lanes, exec)?;
                if accum == Accum::Replace {
                    for (dst, &src) in ys.iter_mut().zip(y_acc.iter()) {
                        *dst = KernelScalar::mul_fast(alpha, src);
                    }
                } else {
                    axpy_contiguous(alpha, y_acc, ys)?;
                }
            }
            return Ok(());
        }
    }

    // Column-major `K` (`K == Kᴴ`): `K * x == Kᴴ * x`, whose transpose is contiguous row-major.
    if k.as_col_major_slice().is_some() {
        let mode = match trans {
            ConjTrans::NoTrans | ConjTrans::ConjTrans => ConjTrans::ConjTrans,
            ConjTrans::Trans => ConjTrans::Trans,
        };

        return parallel_gemv_split_cols(k, mode, x, y, accum, alpha, exec, stack);
    }

    // Row-major `K` (`K == Kᴴ`): `NoTrans` / `ConjTrans` already streams contiguous rows.
    if k.as_row_major_slice().is_some() && !matches!(trans, ConjTrans::Trans) {
        return parallel_gemv_split_rows(k, ConjTrans::NoTrans, x, y, accum, alpha, exec, stack);
    }

    // General strided fallback.
    if matches!(trans, ConjTrans::NoTrans) {
        parallel_gemv_split_rows(k, ConjTrans::NoTrans, x, y, accum, alpha, exec, stack)
    } else {
        gemv(k, trans, x, y, accum, alpha)?;
        Ok(())
    }
}

/// Split a column-major matrix `a` (`k × m`) by columns so each sub-view remains contiguous
/// column-major and `gemv(sub, Trans/ConjTrans, ...)` runs contiguous row-major SIMD GEMV.
#[allow(clippy::too_many_arguments)]
fn parallel_gemv_split_cols<T: KernelScalar>(
    a: MatrixView<'_, T>,
    mode: ConjTrans,
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    let (k_dim, out_rows) = a.shape();

    if exec.lanes() > 1 && out_rows >= 32 && k_dim.saturating_mul(out_rows) >= PARALLEL_GEMV_MIN_OPS
    {
        let mid = ((out_rows / 2) / 16).max(1) * 16;
        let mid = mid.min(out_rows - 1);
        let (a_left, a_right) = a.split_at_columns(mid)?;
        let (y_top, y_bot) = y.split_at(mid)?;

        let (r1, r2) = exec.join(
            stack,
            |e1, s1| parallel_gemv_split_cols(a_left, mode, x, y_top, accum, alpha, e1, s1),
            |e2, s2| parallel_gemv_split_cols(a_right, mode, x, y_bot, accum, alpha, e2, s2),
        );

        r1?;
        r2?;

        return Ok(());
    }

    if let (Some(col_slice), Some(xs), Some(ys)) =
        (a.as_col_major_slice(), x.as_slice(), y.as_mut_slice())
    {
        let conj = matches!(mode, ConjTrans::ConjTrans);
        gemv_row_streaming(col_slice, out_rows, k_dim, xs, ys, conj, accum, alpha)?;
    } else {
        gemv(a, mode, x, y, accum, alpha)?;
    }

    Ok(())
}

/// Split a row-major (or general) matrix `a` (`m × k`) by rows across parallel executor lanes.
#[allow(clippy::too_many_arguments)]
fn parallel_gemv_split_rows<T: KernelScalar>(
    a: MatrixView<'_, T>,
    mode: ConjTrans,
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    let (out_rows, k_dim) = a.shape();

    if exec.lanes() > 1 && out_rows >= 32 && out_rows.saturating_mul(k_dim) >= PARALLEL_GEMV_MIN_OPS
    {
        let mid = ((out_rows / 2) / 16).max(1) * 16;
        let mid = mid.min(out_rows - 1);
        let (a_top, a_bot) = a.split_at_rows(mid)?;
        let (y_top, y_bot) = y.split_at(mid)?;

        let (r1, r2) = exec.join(
            stack,
            |e1, s1| parallel_gemv_split_rows(a_top, mode, x, y_top, accum, alpha, e1, s1),
            |e2, s2| parallel_gemv_split_rows(a_bot, mode, x, y_bot, accum, alpha, e2, s2),
        );

        r1?;
        r2?;

        return Ok(());
    }

    if matches!(mode, ConjTrans::NoTrans)
        && let (Some(row_slice), Some(xs), Some(ys)) =
            (a.as_row_major_slice(), x.as_slice(), y.as_mut_slice())
    {
        gemv_row_streaming(row_slice, out_rows, k_dim, xs, ys, false, accum, alpha)?;
    } else {
        gemv(a, mode, x, y, accum, alpha)?;
    }

    Ok(())
}

/// Compute `out = Uᴴ * r` (`rank` outputs) splitting columns of `U` (`n × rank`) across lanes.
fn parallel_gemv_u_conj_trans<T: KernelScalar>(
    u: MatrixView<'_, T>,
    r: VectorView<'_, T>,
    out: VectorViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    if u.as_col_major_slice().is_some() {
        return parallel_gemv_split_cols(
            u,
            ConjTrans::ConjTrans,
            r,
            out,
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        );
    }

    gemv(u, ConjTrans::ConjTrans, r, out, Accum::Replace, T::ONE)?;

    Ok(())
}

/// Compute `z += alpha * U * tmp` (`n` outputs) using SIMD `gemv` on single-lane executors and
/// parallel row-strip contiguous `axpy` when `exec.lanes() > 1` on column-major `U`.
fn parallel_gemv_u_notrans_update<T: KernelScalar>(
    u: MatrixView<'_, T>,
    tmp: VectorView<'_, T>,
    mut z: VectorViewMut<'_, T>,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (n, r) = u.shape();

    if exec.lanes() > 1
        && n >= 128
        && n.saturating_mul(r) >= PARALLEL_GEMV_MIN_OPS
        && let (Some(u_cols), Some(tmp_s), Some(z_s)) =
            (u.as_col_major_slice(), tmp.as_slice(), z.as_mut_slice())
    {
        return parallel_col_major_axpy_update(u_cols, n, tmp_s, z_s, 0, alpha, exec, stack);
    }

    gemv(u, ConjTrans::NoTrans, tmp, z, Accum::Add, alpha)?;

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn parallel_col_major_axpy_update<T: KernelScalar>(
    u_cols: &[T],
    n: usize,
    tmp: &[T],
    z_strip: &mut [T],
    row_start: usize,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    let len = z_strip.len();

    if exec.lanes() > 1 && len >= 128 && len.saturating_mul(tmp.len()) >= PARALLEL_GEMV_MIN_OPS {
        let mid = ((len / 2) / 32).max(1) * 32;
        let mid = mid.min(len - 1);
        let (z_top, z_bot) = z_strip.split_at_mut(mid);

        let (r1, r2) = exec.join(
            stack,
            |e1, s1| {
                parallel_col_major_axpy_update(u_cols, n, tmp, z_top, row_start, alpha, e1, s1)
            },
            |e2, s2| {
                parallel_col_major_axpy_update(
                    u_cols,
                    n,
                    tmp,
                    z_bot,
                    row_start + mid,
                    alpha,
                    e2,
                    s2,
                )
            },
        );

        r1?;
        r2?;

        return Ok(());
    }

    let row_end = row_start + len;

    for (j, &coeff) in tmp.iter().enumerate() {
        let scaled = KernelScalar::mul_fast(alpha, coeff);

        if scaled != T::ZERO {
            let col_slice = &u_cols[(j * n + row_start)..(j * n + row_end)];
            axpy_contiguous(scaled, col_slice, z_strip)?;
        }
    }

    Ok(())
}
