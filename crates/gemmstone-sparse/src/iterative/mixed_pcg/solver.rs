//! FP64 outer iteration and reusable preconditioner setup.
use super::{
    AmgScratch, Fp32AmgPreconditioner, Fp32Csr, Fp32Ic0Preconditioner,
    scaling::{SpdStorageMode, classify_storage, diagonal_scaling_and_mode},
};
use crate::{CompressedView, Major, SparseIndex};
use gemmstone_core::{Executor, MemStack, SolveError, VectorView, VectorViewMut};
use gemmstone_krylov::{
    IterativeOptions, IterativeOutcome, TerminationReason, inner_product_scaled, norm2,
};

/// Preconditioner choice for [`MixedPcg`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixedPcgPreconditioner {
    /// Multi-level `FP32` aggregation Algebraic Multigrid V-cycle (`O(N)` for large 2D/3D grids).
    Amg,
    /// Zero-fill `FP32` Incomplete Cholesky `IC(0)` (fast setup for medium grids).
    Ic0,
    /// Diagonal Jacobi preconditioner (unit identity after symmetric equilibration).
    Jacobi,
}

/// Equilibrated Mixed-Precision Preconditioned Conjugate Gradient (`FP64` outer state/residuals +
/// `FP32` inner preconditioner).
pub struct MixedPcg;

/// Reusable work vectors for built-in or custom mixed-precision preconditioners.
/// Capacity grows on demand. An exact initial guess needs only the residual work.
#[derive(Clone, Debug, Default)]
pub struct MixedPcgWorkspace {
    x64: Vec<f64>,
    r64: Vec<f64>,
    ap64: Vec<f64>,
    p64: Vec<f64>,
    z64: Vec<f64>,
    r_prev: Vec<f64>,
    r32: Vec<f32>,
    z32: Vec<f32>,
    sym_cursor: Vec<usize>,
}

/// A matrix-bound preconditioner and workspace for repeated right-hand sides.
/// The first nontrivial solve builds the requested FP32 preconditioner.
#[derive(Debug)]
pub struct PreparedMixedPcg<'a, I: SparseIndex = usize> {
    mat: CompressedView<'a, f64, I>,
    storage_mode: SpdStorageMode,
    scaling: Vec<f64>,
    kind: MixedPcgPreconditioner,
    built: Option<BuiltPreconditioner>,
    workspace: MixedPcgWorkspace,
}

#[derive(Debug)]
enum BuiltPreconditioner {
    Amg(Box<(Fp32AmgPreconditioner, AmgScratch)>),
    Ic0(Fp32Ic0Preconditioner),
    Jacobi,
}

impl<I: SparseIndex> PreparedMixedPcg<'_, I> {
    /// Solve for this right-hand side, using `x` as the initial guess and reusing prepared storage.
    pub fn solve(
        &mut self,
        rhs: VectorView<'_, f64>,
        x: VectorViewMut<'_, f64>,
        options: IterativeOptions<f64>,
    ) -> Result<IterativeOutcome<f64>, SolveError> {
        self.solve_with_executor(rhs, x, options, gemmstone_core::Executor::Seq)
    }

    /// Use the supplied lane budget for large CSR products and cooperative cancellation.
    pub fn solve_with_executor(
        &mut self,
        rhs: VectorView<'_, f64>,
        x: VectorViewMut<'_, f64>,
        options: IterativeOptions<f64>,
        exec: gemmstone_core::Executor<'_>,
    ) -> Result<IterativeOutcome<f64>, SolveError> {
        let Self {
            mat,
            storage_mode,
            scaling,
            kind,
            built,
            workspace,
        } = self;
        let mode = *storage_mode;
        workspace.solve_validated((*mat, mode, exec), scaling, rhs, x, options, |r, z| {
            let preconditioner = match built {
                Some(ready) => ready,
                None => built.insert(match kind {
                    MixedPcgPreconditioner::Jacobi => BuiltPreconditioner::Jacobi,
                    MixedPcgPreconditioner::Ic0 => BuiltPreconditioner::Ic0(
                        Fp32Ic0Preconditioner::build(&Fp32Csr::from_scaling(*mat, scaling, mode)?),
                    ),
                    MixedPcgPreconditioner::Amg => {
                        let amg = Fp32AmgPreconditioner::build(Fp32Csr::from_scaling(
                            *mat, scaling, mode,
                        )?);
                        let scratch = AmgScratch::default();
                        BuiltPreconditioner::Amg(Box::new((amg, scratch)))
                    }
                }),
            };

            match preconditioner {
                // In equilibrated coordinates the diagonal rounds to one in FP32.
                BuiltPreconditioner::Jacobi => z.copy_from_slice(r),
                BuiltPreconditioner::Ic0(ic) => ic.solve_into(r, z, exec)?,
                BuiltPreconditioner::Amg(pair) => pair.0.solve_level(0, r, z, exec, &mut pair.1)?,
            }
            Ok(())
        })
    }
}

impl MixedPcg {
    /// Validate the matrix and reuse its diagonal scaling across solves.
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
            built: None,
            workspace: MixedPcgWorkspace::default(),
        })
    }

    /// Solve symmetric positive-definite `A * x = b` in `FP64` using symmetric diagonal
    /// equilibration + the requested `FP32` preconditioner (`Amg`, `Ic0`, or `Jacobi`).
    pub fn solve<I: SparseIndex>(
        mat: CompressedView<'_, f64, I>,
        rhs: VectorView<'_, f64>,
        x: VectorViewMut<'_, f64>,
        precond_kind: MixedPcgPreconditioner,
        options: IterativeOptions<f64>,
    ) -> Result<IterativeOutcome<f64>, SolveError> {
        super::check_vectors(mat.nrows(), rhs.len(), x.len())?;
        options.validate_tolerances()?;
        Self::prepare(mat, precond_kind)?.solve(rhs, x, options)
    }

    /// Solve with a custom preconditioner operating in equilibrated coordinates.
    /// Use [`MixedPcgWorkspace::solve_with_fp32_precond`] to retain work vectors.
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
    /// Reuse storage while solving with a custom equilibrated FP32 preconditioner.
    pub fn solve_with_fp32_precond<I, F>(
        &mut self,
        mat: CompressedView<'_, f64, I>,
        inv_sqrt_diag: &[f64],
        rhs: VectorView<'_, f64>,
        x: VectorViewMut<'_, f64>,
        options: IterativeOptions<f64>,
        mut apply_fp32_precond: F,
    ) -> Result<IterativeOutcome<f64>, SolveError>
    where
        I: SparseIndex,
        F: FnMut(&[f32], &mut [f32]),
    {
        let n = mat.nrows();
        if mat.ncols() != n {
            return Err(SolveError::NonSquare);
        }
        let storage_mode = classify_storage(mat, &mut self.sym_cursor)?;
        self.solve_validated(
            (mat, storage_mode, Executor::Seq),
            inv_sqrt_diag,
            rhs,
            x,
            options,
            |r, z| {
                apply_fp32_precond(r, z);
                Ok(())
            },
        )
    }

    fn solve_validated<I, F>(
        &mut self,
        (mat, storage_mode, exec): (CompressedView<'_, f64, I>, SpdStorageMode, Executor<'_>),
        inv_sqrt_diag: &[f64],
        rhs: VectorView<'_, f64>,
        mut x: VectorViewMut<'_, f64>,
        options: IterativeOptions<f64>,
        mut apply_fp32_precond: F,
    ) -> Result<IterativeOutcome<f64>, SolveError>
    where
        I: SparseIndex,
        F: FnMut(&[f32], &mut [f32]) -> Result<(), SolveError>,
    {
        exec.check_cancelled()?;
        let n = mat.nrows();
        if mat.ncols() != n {
            return Err(SolveError::NonSquare);
        }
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
        if inv_sqrt_diag.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (inv_sqrt_diag.len(), 1),
            });
        }
        options.validate_tolerances()?;
        if n == 0 {
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: 0.0,
            });
        }

        // The outer iteration uses physical coordinates. Equilibrate only the preconditioner.
        let Self {
            x64,
            r64,
            ap64,
            p64,
            z64,
            r_prev,
            r32,
            z32,
            sym_cursor: _,
        } = self;
        x64.resize(n, 0.0);
        r64.resize(n, 0.0);
        ap64.resize(n, 0.0);
        for i in 0..n {
            if !rhs[i].is_finite() || !x[i].is_finite() || !inv_sqrt_diag[i].is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: 0,
                    last_residual: f64::NAN,
                });
            }
            if inv_sqrt_diag[i] <= 0.0 {
                return Err(SolveError::not_positive_definite(i));
            }
            x64[i] = x[i];
            r64[i] = rhs[i];
        }
        let b_norm = norm2(r64);
        if !b_norm.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: b_norm,
            });
        }
        let rel_tol = options.rtol * b_norm;
        if !rel_tol.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        let tol = options.atol.max(rel_tol);
        if !tol.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        // Compute exact initial FP64 residual r = b - A * x
        exec.check_cancelled()?;
        spmv_fp64(exec, mat, storage_mode, x64, ap64);
        for i in 0..n {
            r64[i] -= ap64[i];
        }
        let mut r_norm = norm2(r64);
        if !r_norm.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: r_norm,
            });
        }
        if r_norm <= tol {
            if x.as_view().iter().any(|v| !v.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: 0,
                    last_residual: f64::NAN,
                });
            }
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: r_norm,
            });
        }
        if options.max_iterations == 0 {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::MaxIterations,
                iterations: 0,
                last_residual: r_norm,
            });
        }

        z64.resize(n, 0.0);
        p64.resize(n, 0.0);
        r32.resize(n, 0.0);
        z32.resize(n, 0.0);
        z32.fill(0.0);

        let apply_scaled_precond = |r_in: &[f64],
                                    z_out: &mut [f64],
                                    r32_buf: &mut [f32],
                                    z32_buf: &mut [f32],
                                    precond: &mut F|
         -> Result<bool, SolveError> {
            // Scale equilibrated residual D^{-1/2} r by its max-norm before f32 cast so
            // arbitrarily small residuals (`1e-12`) never underflow f32!
            let mut s_max = 0.0_f64;
            for i in 0..n {
                let a = (r_in[i] * inv_sqrt_diag[i]).abs();
                if !a.is_finite() {
                    return Ok(false);
                }
                if a > s_max {
                    s_max = a;
                }
            }
            if s_max == 0.0 {
                z_out.fill(0.0);
                return Ok(true);
            }
            for i in 0..n {
                r32_buf[i] = (r_in[i] * inv_sqrt_diag[i] / s_max) as f32;
                if !r32_buf[i].is_finite() {
                    return Ok(false);
                }
            }
            precond(r32_buf, z32_buf)?;
            for i in 0..n {
                if !z32_buf[i].is_finite() {
                    return Ok(false);
                }
                let zi = (z32_buf[i] as f64) * s_max * inv_sqrt_diag[i];
                if !zi.is_finite() {
                    return Ok(false);
                }
                z_out[i] = zi;
            }
            Ok(true)
        };

        if !apply_scaled_precond(r64, z64, r32, z32, &mut apply_fp32_precond)? {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: r_norm,
            });
        }
        p64.copy_from_slice(z64);
        let mut rz_old = inner_product_scaled(r64, z64)?;
        if !rz_old.is_finite() {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: r_norm,
            });
        }
        if rz_old.is_zero() || rz_old.mantissa <= 0.0 {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NotPositiveDefinite,
                iterations: 0,
                last_residual: r_norm,
            });
        }

        // Flexible Polak-Ribière-aware PCG in full FP64 (tolerates slight f32 rounding in M^{-1}!)
        r_prev.resize(n, 0.0);
        for iter in 1..=options.max_iterations {
            exec.check_cancelled()?;
            spmv_fp64(exec, mat, storage_mode, p64, ap64);
            let pap = inner_product_scaled(p64, ap64)?;
            if !pap.is_finite() {
                for i in 0..n {
                    x[i] = x64[i];
                }
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: r_norm,
                });
            }
            if pap.is_zero() || pap.mantissa <= 0.0 {
                for i in 0..n {
                    x[i] = x64[i];
                }
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NotPositiveDefinite,
                    iterations: iter,
                    last_residual: r_norm,
                });
            }
            let alpha = rz_old.div_real(pap);
            if !alpha.is_finite() || alpha == 0.0 {
                return Err(SolveError::OutOfRange);
            }

            // Refresh the true residual every 16 steps and before accepting convergence.
            r_prev.copy_from_slice(r64);
            for i in 0..n {
                x64[i] = alpha.mul_add(p64[i], x64[i]);
                r64[i] = (-alpha).mul_add(ap64[i], r64[i]);
            }
            if x64.iter().any(|v| !v.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: f64::NAN,
                });
            }
            r_norm = norm2(r64);
            if iter % 16 == 0 || r_norm <= tol {
                exec.check_cancelled()?;
                spmv_fp64(exec, mat, storage_mode, x64, ap64);
                for i in 0..n {
                    r64[i] = rhs[i] - ap64[i];
                }
                r_norm = norm2(r64);
            }

            if !r_norm.is_finite() {
                for i in 0..n {
                    x[i] = x64[i];
                }
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: r_norm,
                });
            }

            if r_norm <= tol {
                for i in 0..n {
                    x[i] = x64[i];
                }
                if x.as_view().iter().any(|v| !v.is_finite()) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: iter,
                        last_residual: f64::NAN,
                    });
                }
                return Ok(IterativeOutcome::Converged {
                    iterations: iter,
                    residual: r_norm,
                });
            }
            if iter == options.max_iterations {
                break;
            }

            if !apply_scaled_precond(r64, z64, r32, z32, &mut apply_fp32_precond)? {
                for i in 0..n {
                    x[i] = x64[i];
                }
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: r_norm,
                });
            }
            let rz_new = inner_product_scaled(r64, z64)?;
            if !rz_new.is_finite() {
                for i in 0..n {
                    x[i] = x64[i];
                }
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: iter,
                    last_residual: r_norm,
                });
            }
            // Polak–Ribière numerator (r_new - r_old)^T z_new. Keep the
            // exponent separate until division, just as for alpha.
            for i in 0..n {
                r_prev[i] = r64[i] - r_prev[i];
            }
            let beta = inner_product_scaled(r_prev, z64)?.div_real(rz_old);
            if rz_new.is_zero() || rz_new.mantissa <= 0.0 || !beta.is_finite() {
                for i in 0..n {
                    x[i] = x64[i];
                }
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::Breakdown,
                    iterations: iter,
                    last_residual: r_norm,
                });
            }
            let beta = beta.max(0.0);
            for i in 0..n {
                p64[i] = beta.mul_add(p64[i], z64[i]);
            }
            rz_old = rz_new;
        }

        for i in 0..n {
            x[i] = x64[i];
        }
        Ok(IterativeOutcome::NotConverged {
            reason: TerminationReason::MaxIterations,
            iterations: options.max_iterations,
            last_residual: r_norm,
        })
    }
}

/// Exact `FP64` SpMV supporting both CSR and CSC symmetric matrices.
///
/// Automatically dispatches row-major CSR SpMVs with `n >= 16_384` across `WorkScheduler`
/// fast performance lanes (`0` `unsafe` code, deterministic per-row dot products) to saturate
/// Unified Memory bandwidth on large `100k–2M+`-node power grids.
#[inline]
fn spmv_fp64<I: SparseIndex>(
    exec: Executor<'_>,
    mat: CompressedView<'_, f64, I>,
    storage_mode: SpdStorageMode,
    x: &[f64],
    y: &mut [f64],
) {
    let n = mat.nrows();
    if storage_mode == SpdStorageMode::SingleTriangle {
        y.fill(0.0);
        match mat.major() {
            Major::Row => {
                for r in 0..n {
                    let xr = x[r];
                    let (cols, vals) = mat.lane(r);
                    let mut row_acc = 0.0_f64;
                    for (&c_i, &v) in cols.iter().zip(vals.iter()) {
                        let c = c_i.to_usize();
                        row_acc = v.mul_add(x[c], row_acc);
                        if c != r {
                            y[c] = v.mul_add(xr, y[c]);
                        }
                    }
                    y[r] += row_acc;
                }
            }
            Major::Col => {
                for c in 0..n {
                    let xc = x[c];
                    let (rows, vals) = mat.lane(c);
                    let mut col_acc = 0.0_f64;
                    for (&r_i, &v) in rows.iter().zip(vals.iter()) {
                        let r = r_i.to_usize();
                        y[r] = v.mul_add(xc, y[r]);
                        if r != c {
                            col_acc = v.mul_add(x[r], col_acc);
                        }
                    }
                    y[c] += col_acc;
                }
            }
        }
        return;
    }

    match mat.major() {
        Major::Row => {
            if n >= 1_000_000 && exec.lanes() > 1 && !exec.is_in_parallel_scope() {
                // Disjoint rows require no per-lane storage.
                fn rows<I: SparseIndex>(
                    mat: CompressedView<'_, f64, I>,
                    x: &[f64],
                    y: &mut [f64],
                    start: usize,
                    exec: Executor<'_>,
                    stack: &mut MemStack,
                ) {
                    if exec.lanes() > 1 && y.len() > 2048 {
                        let mid = y.len() / 2;
                        let (lo, hi) = y.split_at_mut(mid);
                        exec.join(
                            stack,
                            |e, s| rows(mat, x, lo, start, e, s),
                            |e, s| rows(mat, x, hi, start + mid, e, s),
                        );
                    } else {
                        for (off, dst) in y.iter_mut().enumerate() {
                            let (cols, vals) = mat.lane(start + off);
                            *dst = cols
                                .iter()
                                .zip(vals)
                                .fold(0., |sum, (&c, &v)| v.mul_add(x[c.to_usize()], sum));
                        }
                    }
                }
                if exec
                    .fission_scratch_req(gemmstone_core::StackReq::EMPTY)
                    .size_bytes()
                    == 0
                {
                    rows(mat, x, y, 0, exec, MemStack::new(&mut []));
                    return;
                }
            }
            for (r, dst) in y.iter_mut().enumerate().take(n) {
                let (cols, vals) = mat.lane(r);
                let mut sum = 0.0_f64;
                for (&c, &v) in cols.iter().zip(vals.iter()) {
                    sum = v.mul_add(x[c.to_usize()], sum);
                }
                *dst = sum;
            }
        }
        Major::Col => {
            y.fill(0.0);
            for (c, &xc) in x.iter().enumerate().take(n) {
                if xc == 0.0 {
                    continue;
                }
                let (rows, vals) = mat.lane(c);
                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    let ri = r.to_usize();
                    y[ri] = v.mul_add(xc, y[ri]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Coo;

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
