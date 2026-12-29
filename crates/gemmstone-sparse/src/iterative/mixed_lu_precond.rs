//! Mixed-precision `FP32`-factor / `FP64`-residual sparse LU preconditioner
//! ([`MixedPrecisionLuPrecond`]) and `$C_c$-split` operator hook ([`SplitOperator`],
//! [`SplitOperatorPrecond`]) for coupled circuit and multi-physics systems `(M + C_c) x = b`.
//!
//! - [`MixedPrecisionLuPrecond`] stores sparse LU factors `(L, U)` in narrow precision (`f32` or
//!   `Complex<f32>`) with optional Ruiz $\ell_\infty$ equilibration while driving `f64` /
//!   `Complex<f64>` iterative refinement or preconditioned `GcroDr` / `GMRES` with **zero
//!   warm-loop heap allocations**.
//! - [`SplitOperator`] + [`SplitOperatorPrecond`] solve `(M + C_c) x = b` where only the sparse
//!   backbone `M` (e.g. `G + C_gnd / h`) is factored (in `f32` or `f64`) while off-diagonal
//!   coupling `C_c` enters strictly via SpMV/MatVec inside `GcroDr` or `GMRES`.
#![forbid(unsafe_code)]

use crate::compressed::{CompressedPattern, CompressedView};
use crate::index::SparseIndex;
use crate::lu::{LuOptions, NumericLuOptions, Ordering, SparseLu, SparseLuWorkspace, SymbolicLu};
use crate::scaling::{RuizWork, equilibrate_ruiz};
use crate::spmv::spmv_with_executor;
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Executor, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut,
    MemBuffer, MemStack, Preconditioner, Scratch, SolveError, StackReq, VectorView, VectorViewMut,
    Zero,
};
use gemmstone_krylov::{MixedPrecisionScalar, norm_inf, norm2};

/// Configuration options for [`MixedPrecisionLuPrecond`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixedPrecisionLuOptions {
    /// Fill-reducing ordering for the narrow-precision sparse LU factorization.
    pub ordering: Ordering,
    /// Enable Block Triangular Form (BTF) decomposition before ordering (default `true`).
    pub use_btf: bool,
    /// Apply Ruiz $\ell_\infty$ equilibration before casting entries to `FP32` (default `true`).
    pub use_equilibration: bool,
    /// Maximum Ruiz $\ell_\infty$ equilibration sweeps when `use_equilibration` is enabled.
    pub ruiz_max_iters: usize,
    /// Convergence tolerance for Ruiz $\ell_\infty$ equilibration.
    pub ruiz_tol: f64,
    /// Numeric pivot policy for the narrow-precision sparse LU factorizer.
    pub numeric: NumericLuOptions,
}

impl Default for MixedPrecisionLuOptions {
    #[inline]
    fn default() -> Self {
        Self {
            ordering: Ordering::Amd,
            use_btf: true,
            use_equilibration: true,
            ruiz_max_iters: 15,
            ruiz_tol: 1e-3,
            numeric: NumericLuOptions::default(),
        }
    }
}

impl MixedPrecisionLuOptions {
    /// Validate all option fields.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `ruiz_tol` is negative/non-finite or
    /// `self.numeric.validate()` fails.
    pub fn validate(&self) -> Result<(), SolveError> {
        if !self.ruiz_tol.is_finite() || self.ruiz_tol < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "ruiz_tol",
                requirement: "finite and nonnegative",
            });
        }

        self.numeric.validate()
    }
}

/// Convergence report returned by [`MixedPrecisionLuPrecond::solve_ir_in_place`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixedLuIrReport {
    /// Whether the `FP64` backward error or relative residual met `rtol`.
    pub converged: bool,
    /// Number of iterative refinement correction steps executed.
    pub iterations: usize,
    /// Final normwise backward error `||b - A x||_∞ / (||A||_∞ ||x||_∞ + ||b||_∞)`.
    pub backward_error: f64,
    /// Final relative Euclidean residual `||b - A x||_2 / max(||b||_2, 1)`.
    pub relative_residual: f64,
}

/// Sparse `FP32`-factor / `FP64`-residual preconditioner wrapping a narrow-precision
/// ([`SparseLuWorkspace<T::Narrow, I>`]) factorization with optional Ruiz equilibration.
///
/// Implements [`Preconditioner<T>`] (`T = f64` or `Complex<f64>`) across `NoTrans`, `Trans`,
/// `ConjTrans`, and multi-RHS `apply_block` with **zero warm-loop heap allocations**, composing
/// directly with [`gemmstone_krylov::GcroDr`], [`gemmstone_krylov::Gmres`],
/// [`gemmstone_krylov::Fgmres`], and
/// [`gemmstone_krylov::BlockGcroDr`].
pub struct MixedPrecisionLuPrecond<T: MixedPrecisionScalar = f64, I: SparseIndex = usize> {
    n: usize,
    options: MixedPrecisionLuOptions,
    pattern: CompressedPattern<I>,
    lu_ws: SparseLuWorkspace<T::Narrow, I>,
    row_scale: Vec<f64>,
    col_scale: Vec<f64>,
    scaled_vals: Vec<T::Narrow>,
    ruiz_work: RuizWork<f64>,
    factor_buf: MemBuffer,
}

impl<T: MixedPrecisionScalar, I: SparseIndex> std::fmt::Debug for MixedPrecisionLuPrecond<T, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MixedPrecisionLuPrecond")
            .field("dim", &self.n)
            .field("use_equilibration", &self.options.use_equilibration)
            .field("has_factor", &self.lu_ws.current().is_some())
            .finish()
    }
}

impl<T: MixedPrecisionScalar, I: SparseIndex> MixedPrecisionLuPrecond<T, I> {
    /// Analyze and factor `mat` into narrow-precision (`f32` / `Complex<f32>`) sparse LU factors
    /// using default [`MixedPrecisionLuOptions`].
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`Self::factor_with_options`].
    pub fn factor(mat: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        Self::factor_with_options(mat, MixedPrecisionLuOptions::default(), Executor::Seq)
    }

    /// Analyze and factor `mat` into narrow-precision (`f32` / `Complex<f32>`) sparse LU factors
    /// with explicit options and [`Executor`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::InvalidOption`] if
    /// `options` is invalid, [`SolveError::NonFinite`] if any entry is non-finite, or propagates
    /// [`SolveError`] from Ruiz equilibration or narrow-precision sparse LU factorization.
    pub fn factor_with_options(
        mat: CompressedView<'_, T, I>,
        options: MixedPrecisionLuOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = mat.nrows();
        let nnz = mat.nnz();
        let lu_opts = LuOptions {
            symbolic: crate::lu::SymbolicLuOptions {
                ordering: options.ordering,
                use_btf: options.use_btf,
            },
            numeric: options.numeric,
        };

        let pattern = mat.to_pattern();
        let lu_ws = SparseLuWorkspace::<T::Narrow, I>::analyze_with_options(&pattern, lu_opts)?;
        let factor_req = lu_ws.factor_scratch_req(exec);

        let mut precond = Self {
            n,
            options,
            pattern,
            lu_ws,
            row_scale: vec![1.0; n],
            col_scale: vec![1.0; n],
            scaled_vals: vec![T::Narrow::ZERO; nnz],
            ruiz_work: RuizWork::with_capacity(n, n),
            factor_buf: MemBuffer::new(factor_req),
        };

        precond.refactor(mat, exec)?;

        Ok(precond)
    }

    /// Update the narrow-precision (`f32` / `Complex<f32>`) sparse LU factors in place for an
    /// updated `FP64` matrix sharing the same sparsity pattern with **zero heap allocations**
    /// once warmed up (when pivots remain stable).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::SymbolicMismatch`] or
    /// [`SolveError::DimensionMismatch`] if `mat` does not match the analyzed pattern,
    /// [`SolveError::NonFinite`] if any entry is non-finite, or propagates [`SolveError`] from
    /// Ruiz equilibration or narrow-precision refactorization.
    pub fn refactor(
        &mut self,
        mat: CompressedView<'_, T, I>,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        mat.check_pattern(self.lu_ws.symbolic().pattern())?;

        if self.n == 0 {
            let narrow_view = CompressedView::from_parts(&self.pattern, &self.scaled_vals)?;
            let _ = self
                .lu_ws
                .factor(narrow_view, (exec, MemStack::new(&mut self.factor_buf)))?;
            return Ok(());
        }

        if self.options.use_equilibration {
            equilibrate_ruiz(
                mat,
                self.options.ruiz_max_iters,
                self.options.ruiz_tol,
                &mut self.ruiz_work,
            )?;
            self.row_scale.copy_from_slice(self.ruiz_work.row_scale());
            self.col_scale.copy_from_slice(self.ruiz_work.col_scale());
        } else {
            self.row_scale.fill(1.0);
            self.col_scale.fill(1.0);
        }

        scale_and_narrow_values(mat, &self.row_scale, &self.col_scale, &mut self.scaled_vals)?;

        let req = self.lu_ws.factor_scratch_req(exec);
        if !MemStack::new(&mut self.factor_buf).can_hold(req) {
            self.factor_buf = MemBuffer::new(req);
        }

        let narrow_view = CompressedView::from_parts(&self.pattern, &self.scaled_vals)?;
        let _ = self
            .lu_ws
            .factor(narrow_view, (exec, MemStack::new(&mut self.factor_buf)))?;

        Ok(())
    }

    /// Borrow the underlying narrow-precision [`SymbolicLu`] analysis.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicLu<I> {
        self.lu_ws.symbolic()
    }

    /// Borrow the current converged narrow-precision sparse LU factors, if available.
    #[inline]
    pub fn narrow_lu(&self) -> Option<&SparseLu<T::Narrow, I>> {
        self.lu_ws.current()
    }

    /// Row equilibration scalers applied before narrowing (`len == dim()`).
    #[inline]
    pub fn row_scale(&self) -> &[f64] {
        &self.row_scale
    }

    /// Column equilibration scalers applied before narrowing (`len == dim()`).
    #[inline]
    pub fn col_scale(&self) -> &[f64] {
        &self.col_scale
    }

    /// Scratch memory required by [`Self::solve_ir_in_place`].
    pub fn solve_ir_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        if self.n == 0 {
            return StackReq::EMPTY;
        }

        let vec_n = StackReq::new_aligned::<T>(self.n, LANE_ALIGN);
        vec_n.and(vec_n).and(self.apply_scratch_req(exec))
    }

    /// Solve `A x = rhs` in working precision (`FP64` / `Complex64`) using the stored `FP32` LU
    /// factors with `FP64` residual iterative refinement and **zero warm-loop heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `a`, `rhs`, or `x` dimensions mismatch, [`SolveError::InvalidFactorization`] if narrow LU
    /// factors are unavailable, [`SolveError::InsufficientScratch`] if fixed scratch is smaller
    /// than [`Self::solve_ir_scratch_req`], [`SolveError::InvalidOption`] if `rtol` is negative
    /// or non-finite, or [`SolveError::NonFinite`] if inputs contain non-finite values.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_ir_in_place<'s>(
        &self,
        a: CompressedView<'_, T, I>,
        rhs: VectorView<'_, T>,
        mut x: VectorViewMut<'_, T>,
        max_ir_steps: usize,
        rtol: f64,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<MixedLuIrReport, SolveError> {
        exec.check_cancelled()?;

        if !rtol.is_finite() || rtol < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "rtol",
                requirement: "finite and nonnegative",
            });
        }

        if a.shape() != (self.n, self.n) {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, self.n),
                actual: a.shape(),
            });
        }

        if rhs.len() != self.n || x.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (rhs.len(), 1),
            });
        }

        if self.n == 0 {
            return Ok(MixedLuIrReport {
                converged: true,
                iterations: 0,
                backward_error: 0.0,
                relative_residual: 0.0,
            });
        }

        for v in rhs.iter() {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(self.solve_ir_scratch_req(exec))?;

        let (mut r_buf, stack) = stack.make_aligned_with::<T>(self.n, LANE_ALIGN, |_| T::ZERO);
        let (mut dx_buf, stack) = stack.make_aligned_with::<T>(self.n, LANE_ALIGN, |_| T::ZERO);

        // Compute `||A||_inf` for normwise backward error without allocating.
        let a_inf = compressed_norm_inf_max_row_sum(a, &mut r_buf);
        let b_inf = view_norm_inf_f64(rhs);
        let b_l2 = view_norm2_f64(rhs);

        // Initial approximation `x = M_f32^{-1} b`.
        self.apply(rhs, x.reborrow(), exec, stack)?;

        let mut iterations = 0usize;
        let mut last_berr = f64::INFINITY;
        let mut last_rel = f64::INFINITY;

        for step in 0..=max_ir_steps {
            exec.check_cancelled()?;

            // Compute exact FP64 residual `r = rhs - A * x`.
            for i in 0..self.n {
                r_buf[i] = rhs[i];
            }

            spmv_with_executor(
                a,
                ConjTrans::NoTrans,
                x.as_view(),
                VectorViewMut::from_slice(&mut r_buf),
                Accum::Add,
                -T::ONE,
                exec,
            )?;

            let r_inf = norm_inf(&r_buf);
            let r_l2 = norm2(&r_buf);
            let x_inf = view_norm_inf_f64(x.as_view());
            let denom = (a_inf * x_inf + b_inf).max(f64::MIN_POSITIVE);
            last_berr = r_inf / denom;
            last_rel = if b_l2 > 0.0 { r_l2 / b_l2 } else { r_l2 };

            if last_berr.is_finite() && last_berr <= rtol {
                return Ok(MixedLuIrReport {
                    converged: true,
                    iterations,
                    backward_error: last_berr,
                    relative_residual: last_rel,
                });
            }

            if step == max_ir_steps {
                break;
            }

            self.apply(
                VectorView::from_slice(&r_buf),
                VectorViewMut::from_slice(&mut dx_buf),
                exec,
                stack,
            )?;

            for i in 0..self.n {
                x[i] += dx_buf[i];
            }

            iterations += 1;
        }

        Ok(MixedLuIrReport {
            converged: last_berr.is_finite() && last_berr <= rtol,
            iterations,
            backward_error: last_berr,
            relative_residual: last_rel,
        })
    }

    fn apply_single(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.n;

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

        let Some(lu) = self.lu_ws.current() else {
            return Err(SolveError::InvalidFactorization);
        };

        if n == 0 {
            return Ok(());
        }

        let (in_scale, out_scale): (&[f64], &[f64]) = match trans {
            ConjTrans::NoTrans => (&self.row_scale, &self.col_scale),
            ConjTrans::Trans | ConjTrans::ConjTrans => (&self.col_scale, &self.row_scale),
        };

        let mut s_max = 0.0_f64;

        for i in 0..n {
            let ri = r[i];

            if !ri.is_finite() {
                for j in 0..n {
                    z[j] = T::from_real(f64::NAN);
                }
                return Ok(());
            }

            let m = ri.abs() * in_scale[i];

            if !m.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if m > s_max {
                s_max = m;
            }
        }

        if s_max == 0.0 {
            for j in 0..n {
                z[j] = T::ZERO;
            }
            return Ok(());
        }

        let (mut narrow_buf, sub_stack) =
            stack.make_aligned_with::<T::Narrow>(n, LANE_ALIGN, |_| T::Narrow::ZERO);

        let inv_s = 1.0 / s_max;
        let use_mul = inv_s.is_finite() && inv_s > 0.0;

        for i in 0..n {
            let scaled = r[i].scale(in_scale[i]);
            let norm_v = if use_mul {
                scaled.scale(inv_s)
            } else {
                KernelScalar::div_fast(scaled, T::from_real(s_max))
            };
            narrow_buf[i] = norm_v.narrow();
        }

        lu.solve_vec_in_place(
            VectorViewMut::from_slice(&mut narrow_buf),
            trans,
            exec,
            Scratch::Fixed(sub_stack),
        )?;

        for i in 0..n {
            let w = T::widen(narrow_buf[i]);
            z[i] = w.scale(s_max).scale(out_scale[i]);
        }

        Ok(())
    }
}

impl<T: MixedPrecisionScalar, I: SparseIndex> Preconditioner<T> for MixedPrecisionLuPrecond<T, I> {
    #[inline]
    fn dim(&self) -> usize {
        self.n
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        if self.n == 0 {
            return StackReq::EMPTY;
        }

        StackReq::new_aligned::<T::Narrow>(self.n, LANE_ALIGN).and(
            self.lu_ws
                .symbolic()
                .solve_scratch_req::<T::Narrow>(1, exec),
        )
    }

    fn apply_block_scratch_req(
        &self,
        _trans: ConjTrans,
        _nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.apply_scratch_req(exec)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_single(ConjTrans::NoTrans, r, z, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_single(trans, r, z, exec, stack)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        r: MatrixView<'_, T>,
        mut z: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let expected = (self.n, r.ncols());

        if r.shape() != expected || z.shape() != expected {
            return Err(SolveError::DimensionMismatch {
                expected,
                actual: z.shape(),
            });
        }

        for col in 0..r.ncols() {
            let rc = r.column(col)?;
            let zc = z.column_mut(col)?;
            self.apply_single(trans, rc, zc, exec, stack)?;
        }

        Ok(())
    }
}

fn scale_and_narrow_values<T: MixedPrecisionScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    row_scale: &[f64],
    col_scale: &[f64],
    dst: &mut [T::Narrow],
) -> Result<(), SolveError> {
    let n = mat.nrows();
    let ptrs = mat.ptrs();
    let indices = mat.indices();
    let values = mat.values();

    match mat.major() {
        crate::compressed::Major::Col => {
            for c in 0..n {
                let dc = col_scale[c];
                let s = ptrs[c].to_usize();
                let e = ptrs[c + 1].to_usize();

                for pos in s..e {
                    let v = values[pos];

                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    let r = indices[pos].to_usize();
                    let scaled = v.scale(row_scale[r]).scale(dc);
                    let narrowed = scaled.narrow();

                    if !narrowed.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    dst[pos] = narrowed;
                }
            }
        }
        crate::compressed::Major::Row => {
            for r in 0..n {
                let dr = row_scale[r];
                let s = ptrs[r].to_usize();
                let e = ptrs[r + 1].to_usize();

                for pos in s..e {
                    let v = values[pos];

                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    let c = indices[pos].to_usize();
                    let scaled = v.scale(dr).scale(col_scale[c]);
                    let narrowed = scaled.narrow();

                    if !narrowed.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    dst[pos] = narrowed;
                }
            }
        }
    }

    Ok(())
}

#[inline]
fn view_norm_inf_f64<T: MixedPrecisionScalar>(v: VectorView<'_, T>) -> f64 {
    let mut m = 0.0_f64;

    for x in v.iter() {
        let a = x.abs();

        if a > m {
            m = a;
        }
    }

    m
}

#[inline]
fn view_norm2_f64<T: MixedPrecisionScalar>(v: VectorView<'_, T>) -> f64 {
    gemmstone_core::reduction::norm2(v, gemmstone_core::Accuracy::Fast)
}

fn compressed_norm_inf_max_row_sum<T: MixedPrecisionScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    tmp: &mut [T],
) -> f64 {
    let n = mat.nrows();

    for slot in &mut tmp[..n] {
        *slot = T::ZERO;
    }

    match mat.major() {
        crate::compressed::Major::Row => {
            let mut max_sum = 0.0_f64;

            for r in 0..n {
                let (_, vals) = mat.lane(r);
                let mut sum = 0.0_f64;

                for &v in vals {
                    sum += v.abs();
                }

                if sum > max_sum {
                    max_sum = sum;
                }
            }

            max_sum
        }
        crate::compressed::Major::Col => {
            for c in 0..n {
                let (rows, vals) = mat.lane(c);

                for (&r_i, &v) in rows.iter().zip(vals.iter()) {
                    let r = r_i.to_usize();
                    tmp[r] += T::from_real(v.abs());
                }
            }

            let mut max_sum = 0.0_f64;

            for &slot in &tmp[..n] {
                let s = slot.real();

                if s > max_sum {
                    max_sum = s;
                }
            }

            max_sum
        }
    }
}
