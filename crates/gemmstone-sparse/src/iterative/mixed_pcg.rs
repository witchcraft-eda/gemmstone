//! Equilibrated mixed-precision PCG facade (`FP64` outer [`FlexibleCg`] + `FP32` inner
//! [`AmgPreconditioner`], [`Ic0Preconditioner`], Jacobi, or custom GPU/CPU callback).
use super::amg::{AmgOptions, AmgPreconditioner};
use super::ic0::Ic0Preconditioner;
use super::spd::{
    SpdStorageMode, SymmetricSpdOp, classify_spd_storage, diagonal_scaling_and_mode,
    equilibrate_spd_fp32_with_scaling,
};
use crate::{CompressedView, SparseIndex};
use gemmstone_core::{
    Executor, IdentityPreconditioner, LANE_ALIGN, MemBuffer, MemStack, Preconditioner, SolveError,
    StackReq, VectorView, VectorViewMut,
};
use gemmstone_krylov::{
    FlexibleCg, IterativeOptions, IterativeOutcome, MixedPrecisionPreconditioner,
};

/// Built-in `FP32` inner preconditioner choice for [`MixedPcg`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixedPcgPreconditioner {
    /// Multi-level `FP32` aggregation Algebraic Multigrid V-cycle (`O(N)` for large 2D/3D grids).
    Amg,
    /// Zero-fill `FP32` Incomplete Cholesky `IC(0)` (fast setup for medium grids).
    Ic0,
    /// Diagonal Jacobi preconditioner (unit identity after symmetric equilibration).
    Jacobi,
}

/// Equilibrated Mixed-Precision Preconditioned Conjugate Gradient (`FP64` outer [`FlexibleCg`] +
/// `FP32` inner preconditioner).
pub struct MixedPcg;

/// Reusable scratch buffer for custom equilibrated `FP32` preconditioner callbacks.
pub struct MixedPcgWorkspace {
    scratch: MemBuffer,
    sym_cursor: Vec<usize>,
}

impl Default for MixedPcgWorkspace {
    fn default() -> Self {
        Self {
            scratch: MemBuffer::new(StackReq::EMPTY),
            sym_cursor: Vec::new(),
        }
    }
}

impl std::fmt::Debug for MixedPcgWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MixedPcgWorkspace")
            .field("scratch_bytes", &self.scratch.len())
            .finish()
    }
}

/// A matrix-bound preconditioner and reusable scratch buffer for repeated right-hand sides.
/// The first nontrivial solve lazily builds the requested `FP32` preconditioner.
pub struct PreparedMixedPcg<'a, I: SparseIndex = usize> {
    mat: CompressedView<'a, f64, I>,
    storage_mode: SpdStorageMode,
    scaling: Vec<f64>,
    kind: MixedPcgPreconditioner,
    amg_options: AmgOptions,
    built: Option<BuiltPreconditioner>,
    scratch: MemBuffer,
}

impl<I: SparseIndex> std::fmt::Debug for PreparedMixedPcg<'_, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedMixedPcg")
            .field("dim", &self.mat.nrows())
            .field("kind", &self.kind)
            .field("built", &self.built.is_some())
            .finish()
    }
}

#[derive(Debug)]
enum BuiltPreconditioner {
    Amg(Box<AmgPreconditioner>),
    Ic0(Ic0Preconditioner<f32, u32>),
    Jacobi(IdentityPreconditioner),
}

impl Preconditioner<f32> for BuiltPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        match self {
            Self::Amg(amg) => amg.dim(),
            Self::Ic0(ic0) => ic0.dim(),
            Self::Jacobi(id) => Preconditioner::<f32>::dim(id),
        }
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        match self {
            Self::Amg(amg) => amg.apply_scratch_req(exec),
            Self::Ic0(ic0) => ic0.apply_scratch_req(exec),
            Self::Jacobi(id) => Preconditioner::<f32>::apply_scratch_req(id, exec),
        }
    }

    #[inline]
    fn apply(
        &self,
        r: VectorView<'_, f32>,
        z: VectorViewMut<'_, f32>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        match self {
            Self::Amg(amg) => amg.apply(r, z, exec, stack),
            Self::Ic0(ic0) => ic0.apply(r, z, exec, stack),
            Self::Jacobi(id) => id.apply(r, z, exec, stack),
        }
    }
}

impl<I: SparseIndex> PreparedMixedPcg<'_, I> {
    /// Customize [`AmgOptions`] used if `kind == MixedPcgPreconditioner::Amg` (takes effect if
    /// called before the first nontrivial solve builds the AMG hierarchy).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if [`AmgOptions::validate`] rejects `options`.
    pub fn with_amg_options(mut self, options: AmgOptions) -> Result<Self, SolveError> {
        options.validate()?;
        self.amg_options = options;
        Ok(self)
    }

    /// Solve for this right-hand side, using `x` as the initial guess and reusing prepared storage.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `x` does not match the matrix
    /// dimension, [`SolveError::InvalidOption`] if `options` tolerances are invalid, or propagates
    /// [`SolveError`] from lazy `FP32` preconditioner construction or [`FlexibleCg`] execution.
    pub fn solve(
        &mut self,
        rhs: VectorView<'_, f64>,
        x: VectorViewMut<'_, f64>,
        options: IterativeOptions<f64>,
    ) -> Result<IterativeOutcome<f64>, SolveError> {
        self.solve_with_executor(rhs, x, options, Executor::Seq)
    }

    /// Use the supplied lane budget for large CSR products and cooperative cancellation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::DimensionMismatch`] if `rhs` or `x` does not match the matrix dimension,
    /// [`SolveError::InvalidOption`] if `options` tolerances are invalid, or propagates
    /// [`SolveError`] from lazy `FP32` preconditioner construction or [`FlexibleCg`] execution.
    pub fn solve_with_executor(
        &mut self,
        rhs: VectorView<'_, f64>,
        mut x: VectorViewMut<'_, f64>,
        options: IterativeOptions<f64>,
        exec: Executor<'_>,
    ) -> Result<IterativeOutcome<f64>, SolveError> {
        let op = SymmetricSpdOp {
            mat: self.mat,
            mode: self.storage_mode,
        };
        let n = self.mat.nrows();

        // Check `max_iterations == 0` (or exact initial guess / non-finite input before lazy
        // preconditioner construction) without building AMG or IC(0).
        if options.max_iterations == 0 || self.built.is_none() {
            let init_outcome = FlexibleCg::solve_with_fn(
                &op,
                StackReq::EMPTY,
                |_, _, _, _| unreachable!("zero budget must not invoke preconditioner"),
                rhs,
                x.reborrow(),
                options.with_max_iterations(0),
                exec,
                &mut self.scratch,
            )?;
            if options.max_iterations == 0
                || init_outcome.is_converged()
                || matches!(
                    init_outcome,
                    IterativeOutcome::NotConverged {
                        reason: gemmstone_krylov::TerminationReason::NonFinite,
                        ..
                    }
                )
            {
                return Ok(init_outcome);
            }
        }

        // Build the preconditioner lazily on the first nontrivial solve.
        let inner = match &self.built {
            Some(ready) => ready,
            None => self.built.insert(match self.kind {
                MixedPcgPreconditioner::Jacobi => {
                    BuiltPreconditioner::Jacobi(IdentityPreconditioner::new(n))
                }
                MixedPcgPreconditioner::Ic0 => {
                    let csr32 = equilibrate_spd_fp32_with_scaling(
                        self.mat,
                        &self.scaling,
                        self.storage_mode,
                    )?;
                    BuiltPreconditioner::Ic0(Ic0Preconditioner::factor(csr32.as_view())?)
                }
                MixedPcgPreconditioner::Amg => {
                    let csr32 = equilibrate_spd_fp32_with_scaling(
                        self.mat,
                        &self.scaling,
                        self.storage_mode,
                    )?;
                    BuiltPreconditioner::Amg(Box::new(AmgPreconditioner::build_with_options(
                        csr32.as_view(),
                        self.amg_options,
                    )?))
                }
            }),
        };

        let precond =
            MixedPrecisionPreconditioner::with_diagonal_scaling(inner, self.scaling.as_slice())?;
        FlexibleCg::solve_in_place(&op, &precond, rhs, x, options, exec, &mut self.scratch)
    }
}

impl MixedPcg {
    /// Validate the matrix and reuse its diagonal scaling across solves.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::OutOfRange`] if
    /// dimensions or expanded nonzeros exceed `u32::MAX`, [`SolveError::NonFinite`] if `mat`
    /// contains a non-finite entry, [`SolveError::NotHermitian`] if full storage is asymmetric, or
    /// [`SolveError::not_positive_definite`] if any diagonal entry is missing, non-positive, or
    /// non-finite.
    pub fn prepare<I: SparseIndex>(
        mat: CompressedView<'_, f64, I>,
        kind: MixedPcgPreconditioner,
    ) -> Result<PreparedMixedPcg<'_, I>, SolveError> {
        let (scaling, storage_mode) = diagonal_scaling_and_mode(mat)?;
        Ok(PreparedMixedPcg {
            mat,
            storage_mode,
            scaling,
            kind,
            amg_options: AmgOptions::default(),
            built: None,
            scratch: MemBuffer::new(StackReq::EMPTY),
        })
    }

    /// Solve symmetric positive-definite `A * x = b` in `FP64` using symmetric diagonal
    /// equilibration + the requested `FP32` preconditioner (`Amg`, `Ic0`, or `Jacobi`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `x` does not have length
    /// `mat.nrows()`, [`SolveError::InvalidOption`] if `options` tolerances are invalid, or
    /// propagates [`SolveError`] from [`Self::prepare`] and [`PreparedMixedPcg::solve`].
    pub fn solve<I: SparseIndex>(
        mat: CompressedView<'_, f64, I>,
        rhs: VectorView<'_, f64>,
        x: VectorViewMut<'_, f64>,
        precond_kind: MixedPcgPreconditioner,
        options: IterativeOptions<f64>,
    ) -> Result<IterativeOutcome<f64>, SolveError> {
        let n = mat.nrows();
        for len in [rhs.len(), x.len()] {
            if len != n {
                return Err(SolveError::DimensionMismatch {
                    expected: (n, 1),
                    actual: (len, 1),
                });
            }
        }
        options.validate_tolerances()?;
        Self::prepare(mat, precond_kind)?.solve(rhs, x, options)
    }

    /// Solve with a custom `FP32` preconditioner operating in equilibrated coordinates
    /// (`Â = D^{-1/2} A D^{-1/2}`).
    ///
    /// Use [`MixedPcgWorkspace::solve_with_fp32_precond`] to retain scratch storage across calls.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`MixedPcgWorkspace::solve_with_fp32_precond`] (such as
    /// [`SolveError::NonSquare`], [`SolveError::DimensionMismatch`], [`SolveError::NonFinite`],
    /// [`SolveError::not_positive_definite`], [`SolveError::NotHermitian`], or
    /// [`SolveError::InvalidOption`]).
    pub fn solve_with_fp32_precond<I, F>(
        mat: CompressedView<'_, f64, I>,
        inv_sqrt_diag: &[f64],
        rhs: VectorView<'_, f64>,
        x: VectorViewMut<'_, f64>,
        options: IterativeOptions<f64>,
        apply_fp32_precond: F,
    ) -> Result<IterativeOutcome<f64>, SolveError>
    where
        I: SparseIndex,
        F: FnMut(&[f32], &mut [f32]),
    {
        MixedPcgWorkspace::default().solve_with_fp32_precond(
            mat,
            inv_sqrt_diag,
            rhs,
            x,
            options,
            apply_fp32_precond,
        )
    }
}

impl MixedPcgWorkspace {
    /// Reuse scratch storage while solving with a custom equilibrated `FP32` preconditioner
    /// callback `apply_fp32_precond(r32, z32)`.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`Self::solve_with_fp32_precond_and_executor`] (such as
    /// [`SolveError::NonSquare`], [`SolveError::DimensionMismatch`], [`SolveError::NonFinite`],
    /// [`SolveError::not_positive_definite`], [`SolveError::NotHermitian`], or
    /// [`SolveError::InvalidOption`]).
    pub fn solve_with_fp32_precond<I, F>(
        &mut self,
        mat: CompressedView<'_, f64, I>,
        inv_sqrt_diag: &[f64],
        rhs: VectorView<'_, f64>,
        x: VectorViewMut<'_, f64>,
        options: IterativeOptions<f64>,
        apply_fp32_precond: F,
    ) -> Result<IterativeOutcome<f64>, SolveError>
    where
        I: SparseIndex,
        F: FnMut(&[f32], &mut [f32]),
    {
        self.solve_with_fp32_precond_and_executor(
            mat,
            inv_sqrt_diag,
            rhs,
            x,
            options,
            Executor::Seq,
            apply_fp32_precond,
        )
    }

    /// Executor-aware version of [`Self::solve_with_fp32_precond`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`] if
    /// `mat` is not square, [`SolveError::DimensionMismatch`] if `inv_sqrt_diag`, `rhs`, or `x`
    /// does not have length `mat.nrows()`, [`SolveError::NonFinite`] if `inv_sqrt_diag` or `mat`
    /// contains a non-finite entry, [`SolveError::not_positive_definite`] if any entry of
    /// `inv_sqrt_diag` is non-positive, [`SolveError::NotHermitian`] if full storage is
    /// asymmetric, or [`SolveError::InvalidOption`] if `options` tolerances are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_fp32_precond_and_executor<I, F>(
        &mut self,
        mat: CompressedView<'_, f64, I>,
        inv_sqrt_diag: &[f64],
        rhs: VectorView<'_, f64>,
        x: VectorViewMut<'_, f64>,
        options: IterativeOptions<f64>,
        exec: Executor<'_>,
        mut apply_fp32_precond: F,
    ) -> Result<IterativeOutcome<f64>, SolveError>
    where
        I: SparseIndex,
        F: FnMut(&[f32], &mut [f32]),
    {
        exec.check_cancelled()?;
        let n = mat.nrows();
        if mat.ncols() != n {
            return Err(SolveError::NonSquare);
        }
        if inv_sqrt_diag.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (inv_sqrt_diag.len(), 1),
            });
        }
        for (i, &s) in inv_sqrt_diag.iter().enumerate() {
            if !s.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if s <= 0.0 {
                return Err(SolveError::not_positive_definite(i));
            }
        }
        let storage_mode = classify_spd_storage(mat, &mut self.sym_cursor)?;
        let op = SymmetricSpdOp {
            mat,
            mode: storage_mode,
        };

        let precond_scratch = if n == 0 {
            StackReq::EMPTY
        } else {
            let v = StackReq::new_aligned::<f32>(n, LANE_ALIGN);
            v.and(v)
        };

        FlexibleCg::solve_with_fn(
            &op,
            precond_scratch,
            |r, mut z, _e, stack| {
                let mut s_max = 0.0_f64;
                for i in 0..n {
                    let a = (r[i] * inv_sqrt_diag[i]).abs();
                    if !a.is_finite() {
                        for j in 0..n {
                            z[j] = f64::NAN;
                        }
                        return Ok(());
                    }
                    if a > s_max {
                        s_max = a;
                    }
                }
                if s_max == 0.0 {
                    for j in 0..n {
                        z[j] = 0.0;
                    }
                    return Ok(());
                }
                let (mut r32, stack) = stack.make_aligned_with::<f32>(n, LANE_ALIGN, |i| {
                    ((r[i] * inv_sqrt_diag[i]) / s_max) as f32
                });
                let (mut z32, _) = stack.make_aligned_with::<f32>(n, LANE_ALIGN, |_| 0.0);
                if r32.iter().any(|v| !v.is_finite()) {
                    for j in 0..n {
                        z[j] = f64::NAN;
                    }
                    return Ok(());
                }
                apply_fp32_precond(&r32, &mut z32);
                for i in 0..n {
                    let z32_i = z32[i];
                    if !z32_i.is_finite() {
                        z[i] = f64::NAN;
                    } else {
                        z[i] = f64::from(z32_i) * s_max * inv_sqrt_diag[i];
                    }
                }
                let _ = &mut r32;
                Ok(())
            },
            rhs,
            x,
            options,
            exec,
            &mut self.scratch,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Coo;
    use gemmstone_krylov::TerminationReason;

    #[test]
    fn mixed_pcg_honors_max_iterations_zero_without_invoking_or_building_preconditioner() {
        let mut coo = Coo::<f64>::new(2, 2);
        coo.push(0, 0, 4.0);
        coo.push(0, 1, -1.0);
        coo.push(1, 0, -1.0);
        coo.push(1, 1, 4.0);
        let mat = coo.compile_csr().unwrap().0;

        let rhs = [1.0_f64, 2.0];
        let mut x = [0.0_f64; 2];
        let opts = IterativeOptions {
            max_iterations: 0,
            rtol: 1e-12,
            atol: 0.0,
            restart: 1,
            ..IterativeOptions::default()
        };

        // 1. PreparedMixedPcg must not build its AMG/IC0 preconditioner when max_iterations == 0.
        let mut prep = MixedPcg::prepare(mat.as_view(), MixedPcgPreconditioner::Amg).unwrap();
        let out = prep
            .solve(
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut x),
                opts,
            )
            .unwrap();
        assert!(matches!(
            out,
            IterativeOutcome::NotConverged {
                reason: TerminationReason::MaxIterations,
                iterations: 0,
                ..
            }
        ));
        assert!(
            prep.built.is_none(),
            "max_iterations == 0 must not lazily build the preconditioner"
        );

        // 2. Custom FP32 preconditioner callback must not be invoked when max_iterations == 0.
        let mut calls = 0usize;
        let out2 = MixedPcg::solve_with_fp32_precond(
            mat.as_view(),
            &[0.5, 0.5],
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut x),
            opts,
            |_, _| {
                calls += 1;
            },
        )
        .unwrap();
        assert!(matches!(
            out2,
            IterativeOutcome::NotConverged {
                reason: TerminationReason::MaxIterations,
                iterations: 0,
                ..
            }
        ));
        assert_eq!(calls, 0);
    }
}
