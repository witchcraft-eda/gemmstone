use super::factor::NystromFactor;
use super::ops::{
    DenseSketchOp, ShiftedDenseOp, ShiftedLinOpRef, hermitian_dense_gemv_scratch_req,
    parallel_gemv_u_conj_trans, parallel_gemv_u_notrans_update,
};
use super::options::{NystromPcgOptions, NystromPcgReport};
use super::sketch::IncrementalSketchState;
use crate::util::{check_matrix_finite, gemv_conj_notrans_add};
use alloc::vec::Vec;
use gemmstone_core::reduction::norm2 as view_norm2;
use gemmstone_core::{
    Accum, Accuracy, Arithmetic, ConjTrans, Executor, Float, KernelScalar, LANE_ALIGN, LinOp,
    MatrixView, MemBuffer, MemStack, One, Preconditioner, Scratch, SolveError, StackReq,
    VectorView, VectorViewMut,
};
use gemmstone_kernels::gemv;
use gemmstone_krylov::{Cg, IterativeOptions, IterativeOutcome, TerminationReason};
use gemmstone_matrix::Col;

/// Reusable Frangella–Tropp–Udell Randomized Nyström Preconditioned Conjugate Gradient solver
/// and [`Preconditioner<T>`] for regularized Hermitian PSD systems `(K + μ I) x = y`.
///
/// Construct once via [`Self::fit`] (dense matrix) or [`Self::fit_op`] (matrix-free [`LinOp`]),
/// then solve arbitrarily many right-hand sides without re-sketching using [`Self::solve_dense`],
/// [`Self::solve_op`], or zero-allocation [`Self::solve_op_with_scratch`].
#[derive(Clone, Debug)]
pub struct NystromPcg<T: KernelScalar> {
    pub(super) approx: NystromFactor<T>,
    pub(super) mu: T::Real,
    pub(super) tail_lambda: T::Real,
    pub(super) scales: Vec<T::Real>,
    pub(super) options: NystromPcgOptions,
    pub(super) sketch_rank_used: usize,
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
