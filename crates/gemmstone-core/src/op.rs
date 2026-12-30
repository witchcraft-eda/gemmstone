//! Matrix-free linear operator ([`LinOp<T>`]) and preconditioner ([`Preconditioner<T>`]) traits
//! supporting transpose/adjoint modes and block multi-RHS application across dense, sparse,
//! and hardware-accelerated solvers.
#![forbid(unsafe_code)]

use crate::error::{Accum, SolveError};
use crate::{Executor, MemStack};

use crate::{
    Arithmetic, ConjTrans, KernelScalar, MatrixView, MatrixViewMut, StackReq, VectorView,
    VectorViewMut,
};

use crate::product::{extended_row, needs_extended};

pub use crate::op_combinators::{
    AdditivePreconditioner, Block2x2Op, ComposedOp, CompositePreconditioner, FnAdjointLinOp,
    FnLinOp, FnPreconditioner, ScaledOp, ScaledPreconditioner, ShiftedOp, SumOp, TransposeOp,
};

/// Matrix-free linear operator interface consumed by Krylov, adjoint, and block solvers.
///
/// Check cancellation before writing output and periodically during long operations.
/// Cancellation during execution can leave partial results.
pub trait LinOp<T: KernelScalar> {
    /// Dimension of the output space (`NoTrans` row count).
    fn nrows(&self) -> usize;

    /// Dimension of the input space (`NoTrans` column count).
    fn ncols(&self) -> usize;

    /// Effective `(output_rows, input_cols)` dimensions under `trans`.
    #[inline]
    fn shape_for(&self, trans: ConjTrans) -> (usize, usize) {
        match trans {
            ConjTrans::NoTrans => (self.nrows(), self.ncols()),
            ConjTrans::Trans | ConjTrans::ConjTrans => (self.ncols(), self.nrows()),
        }
    }

    /// Transient scratch storage needed by [`Self::apply`] for this executor.
    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }

    /// Transient scratch storage needed by [`Self::apply_block`] for `nrhs` columns under `trans`.
    fn apply_block_scratch_req(
        &self,
        _trans: ConjTrans,
        _nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.apply_scratch_req(exec)
    }

    /// Compute `y = alpha * A * x` (`Accum::Replace`) or `y += alpha * A * x` (`Accum::Add`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if execution is cancelled ([`SolveError::Cancelled`]), `x` or `y`
    /// has incompatible dimensions ([`SolveError::DimensionMismatch`]), `scratch` cannot satisfy
    /// [`Self::apply_scratch_req`] ([`SolveError::InsufficientScratch`]), or the operator fails.
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError>;

    /// Compute `y = alpha * op(A) * x` (`Accum::Replace`) or `y += alpha * op(A) * x` (`Accum::Add`)
    /// under `trans` (`NoTrans`, `Trans`, or `ConjTrans`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::UnsupportedOperation`] if `trans` is not supported by this operator,
    /// [`SolveError::Cancelled`] if execution is cancelled, or any [`SolveError`] returned by the
    /// underlying application (such as [`SolveError::DimensionMismatch`] or
    /// [`SolveError::InsufficientScratch`]).
    #[allow(clippy::too_many_arguments)]
    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        match trans {
            ConjTrans::NoTrans => self.apply(x, y, accum, alpha, exec, scratch),
            ConjTrans::Trans | ConjTrans::ConjTrans => Err(SolveError::UnsupportedOperation),
        }
    }

    /// Compute block operator application `Y = alpha * op(A) * X` (`Accum::Replace`) or
    /// `Y += alpha * op(A) * X` (`Accum::Add`) across `X.ncols()` right-hand sides.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::DimensionMismatch`] if `x` or `y` does not match `self.shape_for(trans)` and
    /// `x.ncols()`, [`SolveError::UnsupportedOperation`] if `trans` is unsupported, or any
    /// [`SolveError`] returned while applying a column.
    #[allow(clippy::too_many_arguments)]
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
        let (out_rows, in_cols) = self.shape_for(trans);
        let nrhs = x.ncols();
        if x.nrows() != in_cols {
            return Err(SolveError::DimensionMismatch {
                expected: (in_cols, nrhs),
                actual: x.shape(),
            });
        }
        if y.shape() != (out_rows, nrhs) {
            return Err(SolveError::DimensionMismatch {
                expected: (out_rows, nrhs),
                actual: y.shape(),
            });
        }
        for col in 0..nrhs {
            exec.check_cancelled()?;
            let x_col = x.column(col)?;
            let y_col = y.reborrow().into_column(col)?;
            self.apply_trans(trans, x_col, y_col, accum, alpha, exec, scratch)?;
        }
        Ok(())
    }
}

impl<T: KernelScalar, A: LinOp<T> + ?Sized> LinOp<T> for &A {
    #[inline]
    fn nrows(&self) -> usize {
        (**self).nrows()
    }
    #[inline]
    fn ncols(&self) -> usize {
        (**self).ncols()
    }
    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        (**self).apply_scratch_req(exec)
    }
    #[inline]
    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        (**self).apply_block_scratch_req(trans, nrhs, exec)
    }
    #[inline]
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        (**self).apply(x, y, accum, alpha, exec, scratch)
    }
    #[inline]
    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        (**self).apply_trans(trans, x, y, accum, alpha, exec, scratch)
    }
    #[inline]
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
        (**self).apply_block(trans, x, y, accum, alpha, exec, scratch)
    }
}

#[cfg(feature = "alloc")]
impl<T: KernelScalar, A: LinOp<T> + ?Sized> LinOp<T> for alloc::boxed::Box<A> {
    #[inline]
    fn nrows(&self) -> usize {
        (**self).nrows()
    }
    #[inline]
    fn ncols(&self) -> usize {
        (**self).ncols()
    }
    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        (**self).apply_scratch_req(exec)
    }
    #[inline]
    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        (**self).apply_block_scratch_req(trans, nrhs, exec)
    }
    #[inline]
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        (**self).apply(x, y, accum, alpha, exec, scratch)
    }
    #[inline]
    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        (**self).apply_trans(trans, x, y, accum, alpha, exec, scratch)
    }
    #[inline]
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
        (**self).apply_block(trans, x, y, accum, alpha, exec, scratch)
    }
}

#[allow(clippy::too_many_arguments)]
fn gemm_tile_chunk<T: KernelScalar>(
    a: MatrixView<'_, T>,
    trans: ConjTrans,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    row_offset: usize,
    in_cols: usize,
    alpha: T,
    unit_alpha: bool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    const KC: usize = 64;
    let rows = y.nrows();
    let nrhs = x.ncols();

    if exec.lanes() > 1
        && !exec.is_in_parallel_scope()
        && rows >= 32
        && rows.saturating_mul(in_cols).saturating_mul(nrhs) >= 32_768
        && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0
    {
        let mid = rows / 2;

        if let Ok((y_lo, y_hi)) = y.reborrow().split_at_rows(mid) {
            exec.join(
                stack,
                |e, s| {
                    gemm_tile_chunk(
                        a, trans, x, y_lo, row_offset, in_cols, alpha, unit_alpha, e, s,
                    );
                },
                |e, s| {
                    gemm_tile_chunk(
                        a,
                        trans,
                        x,
                        y_hi,
                        row_offset + mid,
                        in_cols,
                        alpha,
                        unit_alpha,
                        e,
                        s,
                    );
                },
            );
            return;
        }
    }

    let mut j0 = 0usize;

    while j0 + 4 <= nrhs {
        let mut i0 = 0usize;

        while i0 + 4 <= rows {
            let mut c = [[T::ZERO; 4]; 4];
            let mut k0 = 0usize;

            while k0 < in_cols {
                let k_end = (k0 + KC).min(in_cols);

                for k in k0..k_end {
                    let x0 = x[(k, j0)];
                    let x1 = x[(k, j0 + 1)];
                    let x2 = x[(k, j0 + 2)];
                    let x3 = x[(k, j0 + 3)];

                    for (r_off, row_c) in c.iter_mut().enumerate() {
                        let r = row_offset + i0 + r_off;
                        let av = match trans {
                            ConjTrans::NoTrans => a[(r, k)],
                            ConjTrans::Trans => a[(k, r)],
                            ConjTrans::ConjTrans => a[(k, r)].conj(),
                        };
                        row_c[0] = Arithmetic::mul_add(av, x0, row_c[0]);
                        row_c[1] = Arithmetic::mul_add(av, x1, row_c[1]);
                        row_c[2] = Arithmetic::mul_add(av, x2, row_c[2]);
                        row_c[3] = Arithmetic::mul_add(av, x3, row_c[3]);
                    }
                }

                k0 = k_end;
            }

            for (r_off, row_c) in c.iter().enumerate() {
                for (c_off, &val) in row_c.iter().enumerate() {
                    let scaled = if unit_alpha {
                        val
                    } else {
                        KernelScalar::mul_fast(alpha, val)
                    };
                    y[(i0 + r_off, j0 + c_off)] += scaled;
                }
            }

            i0 += 4;
        }

        for i in i0..rows {
            let r = row_offset + i;
            let mut c0 = T::ZERO;
            let mut c1 = T::ZERO;
            let mut c2 = T::ZERO;
            let mut c3 = T::ZERO;

            for k in 0..in_cols {
                let av = match trans {
                    ConjTrans::NoTrans => a[(r, k)],
                    ConjTrans::Trans => a[(k, r)],
                    ConjTrans::ConjTrans => a[(k, r)].conj(),
                };
                c0 = Arithmetic::mul_add(av, x[(k, j0)], c0);
                c1 = Arithmetic::mul_add(av, x[(k, j0 + 1)], c1);
                c2 = Arithmetic::mul_add(av, x[(k, j0 + 2)], c2);
                c3 = Arithmetic::mul_add(av, x[(k, j0 + 3)], c3);
            }

            if unit_alpha {
                y[(i, j0)] += c0;
                y[(i, j0 + 1)] += c1;
                y[(i, j0 + 2)] += c2;
                y[(i, j0 + 3)] += c3;
            } else {
                y[(i, j0)] += KernelScalar::mul_fast(alpha, c0);
                y[(i, j0 + 1)] += KernelScalar::mul_fast(alpha, c1);
                y[(i, j0 + 2)] += KernelScalar::mul_fast(alpha, c2);
                y[(i, j0 + 3)] += KernelScalar::mul_fast(alpha, c3);
            }
        }

        j0 += 4;
    }

    for j in j0..nrhs {
        for i in 0..rows {
            let r = row_offset + i;
            let mut sum = T::ZERO;

            for k in 0..in_cols {
                let av = match trans {
                    ConjTrans::NoTrans => a[(r, k)],
                    ConjTrans::Trans => a[(k, r)],
                    ConjTrans::ConjTrans => a[(k, r)].conj(),
                };
                sum = Arithmetic::mul_add(av, x[(k, j)], sum);
            }

            y[(i, j)] += if unit_alpha {
                sum
            } else {
                KernelScalar::mul_fast(alpha, sum)
            };
        }
    }
}

impl<T: KernelScalar> LinOp<T> for MatrixView<'_, T> {
    #[inline]
    fn nrows(&self) -> usize {
        (*self).nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        (*self).ncols()
    }

    #[inline]
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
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
        _scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let (out_rows, in_cols) = self.shape_for(trans);
        if x.len() != in_cols {
            return Err(SolveError::DimensionMismatch {
                expected: (in_cols, 1),
                actual: (x.len(), 1),
            });
        }
        if y.len() != out_rows {
            return Err(SolveError::DimensionMismatch {
                expected: (out_rows, 1),
                actual: (y.len(), 1),
            });
        }
        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }
        if out_rows == 0 || alpha == T::ZERO {
            return Ok(());
        }
        if needs_extended(alpha, in_cols, self.iter().copied(), x.iter().copied()) {
            for r in 0..out_rows {
                if r % 64 == 0 {
                    exec.check_cancelled()?;
                }
                y[r] += extended_row(
                    alpha,
                    (0..in_cols).map(|c| {
                        let a_rc = match trans {
                            ConjTrans::NoTrans => self[(r, c)],
                            ConjTrans::Trans => self[(c, r)],
                            ConjTrans::ConjTrans => self[(c, r)].conj(),
                        };
                        (a_rc, x[c])
                    }),
                );
            }
            return Ok(());
        }
        let unit_alpha = alpha == T::ONE;
        for r in 0..out_rows {
            if r % 64 == 0 {
                exec.check_cancelled()?;
            }
            let mut sum = T::ZERO;
            for c in 0..in_cols {
                let a_rc = match trans {
                    ConjTrans::NoTrans => self[(r, c)],
                    ConjTrans::Trans => self[(c, r)],
                    ConjTrans::ConjTrans => self[(c, r)].conj(),
                };
                sum = Arithmetic::mul_add(a_rc, x[c], sum);
            }
            if !unit_alpha {
                sum = KernelScalar::mul_fast(alpha, sum);
            }
            y[r] += sum;
        }
        Ok(())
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
        let (out_rows, in_cols) = self.shape_for(trans);
        let nrhs = x.ncols();

        if x.nrows() != in_cols {
            return Err(SolveError::DimensionMismatch {
                expected: (in_cols, nrhs),
                actual: x.shape(),
            });
        }

        if y.shape() != (out_rows, nrhs) {
            return Err(SolveError::DimensionMismatch {
                expected: (out_rows, nrhs),
                actual: y.shape(),
            });
        }

        if nrhs <= 1 {
            if nrhs == 0 {
                return Ok(());
            }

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

        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }

        if out_rows == 0 || in_cols == 0 || alpha == T::ZERO {
            return Ok(());
        }

        if needs_extended(alpha, in_cols, self.iter().copied(), x.iter().copied()) {
            for col in 0..nrhs {
                exec.check_cancelled()?;
                let x_col = x.column(col)?;
                let mut y_col = y.reborrow().into_column(col)?;

                for r in 0..out_rows {
                    if r % 64 == 0 {
                        exec.check_cancelled()?;
                    }

                    y_col[r] += extended_row(
                        alpha,
                        (0..in_cols).map(|c| {
                            let a_rc = match trans {
                                ConjTrans::NoTrans => self[(r, c)],
                                ConjTrans::Trans => self[(c, r)],
                                ConjTrans::ConjTrans => self[(c, r)].conj(),
                            };
                            (a_rc, x_col[c])
                        }),
                    );
                }
            }

            return Ok(());
        }

        // Cache-blocked 4×4 register-tiled BLAS-3 kernel over `MatrixView`, eliminating
        // column-by-column matvec reloads of `A`.
        let unit_alpha = alpha == T::ONE;
        let a_view = *self;

        gemm_tile_chunk(
            a_view,
            trans,
            x,
            y,
            0,
            in_cols,
            alpha,
            unit_alpha,
            exec,
            MemStack::new(&mut []),
        );
        exec.check_cancelled()?;
        Ok(())
    }
}

/// Preconditioner operator approximating `A^{-1}` (`z = op(M)^{-1} r`).
///
/// Like [`LinOp`], check cancellation before modifying output.
pub trait Preconditioner<T: KernelScalar> {
    /// Dimension of both the residual and preconditioned vectors.
    fn dim(&self) -> usize;

    /// Transient scratch storage needed by [`Self::apply`] for this executor.
    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }

    /// Transient scratch storage needed by [`Self::apply_block`] for `nrhs` columns under `trans`.
    fn apply_block_scratch_req(
        &self,
        _trans: ConjTrans,
        _nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.apply_scratch_req(exec)
    }

    /// Write the preconditioned residual `M⁻¹ r` into `z`, replacing its previous contents.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if execution is cancelled ([`SolveError::Cancelled`]), `r` or `z`
    /// does not have length [`Self::dim`] ([`SolveError::DimensionMismatch`]), `scratch` cannot
    /// satisfy [`Self::apply_scratch_req`] ([`SolveError::InsufficientScratch`]), or the
    /// preconditioner fails.
    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError>;

    /// Write `op(M)⁻¹ r` into `z` under `trans` (`NoTrans`, `Trans`, or `ConjTrans`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::UnsupportedOperation`] if `trans` is not supported by this
    /// preconditioner, [`SolveError::Cancelled`] if execution is cancelled, or any [`SolveError`]
    /// returned by the underlying application.
    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        match trans {
            ConjTrans::NoTrans => self.apply(r, z, exec, scratch),
            ConjTrans::Trans | ConjTrans::ConjTrans => Err(SolveError::UnsupportedOperation),
        }
    }

    /// Apply `Z = op(M)⁻¹ R` across `R.ncols()` right-hand sides.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::DimensionMismatch`] if `r` or `z` does not have shape
    /// `(self.dim(), r.ncols())`, [`SolveError::UnsupportedOperation`] if `trans` is unsupported,
    /// or any [`SolveError`] returned while applying a column.
    fn apply_block(
        &self,
        trans: ConjTrans,
        r: MatrixView<'_, T>,
        mut z: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.dim();
        let nrhs = r.ncols();
        if r.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: r.shape(),
            });
        }
        if z.shape() != (n, nrhs) {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: z.shape(),
            });
        }
        for col in 0..nrhs {
            exec.check_cancelled()?;
            let r_col = r.column(col)?;
            let z_col = z.reborrow().into_column(col)?;
            self.apply_trans(trans, r_col, z_col, exec, scratch)?;
        }
        Ok(())
    }
}

impl<T: KernelScalar, P: Preconditioner<T> + ?Sized> Preconditioner<T> for &P {
    #[inline]
    fn dim(&self) -> usize {
        (**self).dim()
    }
    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        (**self).apply_scratch_req(exec)
    }
    #[inline]
    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        (**self).apply_block_scratch_req(trans, nrhs, exec)
    }
    #[inline]
    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        (**self).apply(r, z, exec, scratch)
    }
    #[inline]
    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        (**self).apply_trans(trans, r, z, exec, scratch)
    }
    #[inline]
    fn apply_block(
        &self,
        trans: ConjTrans,
        r: MatrixView<'_, T>,
        z: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        (**self).apply_block(trans, r, z, exec, scratch)
    }
}

#[cfg(feature = "alloc")]
impl<T: KernelScalar, P: Preconditioner<T> + ?Sized> Preconditioner<T> for alloc::boxed::Box<P> {
    #[inline]
    fn dim(&self) -> usize {
        (**self).dim()
    }
    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        (**self).apply_scratch_req(exec)
    }
    #[inline]
    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        (**self).apply_block_scratch_req(trans, nrhs, exec)
    }
    #[inline]
    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        (**self).apply(r, z, exec, scratch)
    }
    #[inline]
    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        (**self).apply_trans(trans, r, z, exec, scratch)
    }
    #[inline]
    fn apply_block(
        &self,
        trans: ConjTrans,
        r: MatrixView<'_, T>,
        z: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        (**self).apply_block(trans, r, z, exec, scratch)
    }
}

/// No-op identity preconditioner (`z = r`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdentityPreconditioner {
    n: usize,
}

impl IdentityPreconditioner {
    /// Construct an identity preconditioner for vectors of length `n`.
    #[inline]
    pub const fn new(n: usize) -> Self {
        Self { n }
    }
}

impl<T: KernelScalar> Preconditioner<T> for IdentityPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.n
    }

    #[inline]
    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        _scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        if r.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (r.len(), 1),
            });
        }
        if z.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (z.len(), 1),
            });
        }
        for (i, (dst, &src)) in z.iter_mut().zip(r.iter()).enumerate() {
            if i % 1024 == 0 {
                exec.check_cancelled()?;
            }
            *dst = src;
        }
        Ok(())
    }

    #[inline]
    fn apply_trans(
        &self,
        _trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        self.apply(r, z, exec, scratch)
    }
}
