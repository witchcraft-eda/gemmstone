//! Sparse matrix 1-norms (`compressed_norm_1*`, `compressed_hermitian_norm_1*`),
//! `NumericLu::estimate_rcond_1`, extended-range `ProductAccumulator` componentwise backward error,
//! and allocation-free iterative refinement.

use crate::compressed::{CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::SymbolicLu;
use gemmstone_core::Arithmetic;
use gemmstone_core::Float;
use gemmstone_core::scaled::{ProductAccumulator, Scaled, ScaledSum};
use gemmstone_core::{ConjTrans, RefinementReport, RefinementStatus, SolveError};
use gemmstone_core::{
    Executor, KernelReal, KernelScalar, LANE_ALIGN, MatrixViewMut, MemStack, StackReq, VectorView,
    VectorViewMut, Zero,
};

use super::NumericLu;

impl<T: KernelScalar, I: SparseIndex> NumericLu<T, I> {
    /// Estimate the 1-norm reciprocal condition number `rcond₁(A) ∈ [0, 1]`
    /// given `a_norm_1 = ||A||_1` (computed via [`compressed_norm_1`]) using Higham's
    /// Algorithm 4.1 (`<= 5` `NoTrans`/`ConjTrans` solves, **zero heap allocations**).
    pub fn estimate_rcond_1(
        &self,
        symbolic: &SymbolicLu<I>,
        a_norm_1: T::Real,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<T::Real, SolveError> {
        self.check_factors(symbolic)?;
        gemmstone_core::rcond::estimate_rcond_1_with(
            self.n,
            a_norm_1,
            stack,
            |trans, v, sub_stack| self.solve_vec_in_place(symbolic, v, trans, exec, sub_stack),
        )
    }

    /// Scratch memory required for [`NumericLu::refine_with_trans_in_place`].
    pub fn refine_scratch_req(&self, symbolic: &SymbolicLu<I>, exec: Executor<'_>) -> StackReq {
        let n = self.n;
        let res_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let cand_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let berr_req = sparse_componentwise_backward_error_scratch_req::<T>(n);
        let solve_req = symbolic.solve_scratch_req::<T>(1, exec);
        res_req.and(cand_req).and(berr_req.or(solve_req))
    }

    /// Composable iterative refinement for `op(A) * x = b` (`NoTrans`, `Trans`, or `ConjTrans`)
    /// taking `original: CompressedView` by reference (zero matrix cloning).
    #[allow(clippy::too_many_arguments)]
    pub fn refine_with_trans_in_place(
        &self,
        symbolic: &SymbolicLu<I>,
        original: CompressedView<'_, T, I>,
        trans: ConjTrans,
        rhs: VectorView<'_, T>,
        mut sol: VectorViewMut<'_, T>,
        max_steps: usize,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<RefinementReport<T::Real>, SolveError> {
        let n = self.n;
        self.check_factors(symbolic)?;
        if original.shape() != (n, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: original.shape(),
            });
        }
        if rhs.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (rhs.len(), 1),
            });
        }
        if sol.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (sol.len(), 1),
            });
        }

        let initial_err = sparse_componentwise_backward_error_trans_with_scratch(
            original,
            trans,
            rhs,
            sol.as_view(),
            &mut *stack,
        )?;
        let target = T::Real::EPSILON * T::Real::from_f64(4.0);
        if initial_err <= target || n == 0 {
            return Ok(RefinementReport {
                status: RefinementStatus::Converged,
                iterations: 0,
                initial_backward_error: initial_err,
                final_backward_error: initial_err,
            });
        }
        if max_steps == 0 {
            return Ok(RefinementReport {
                status: RefinementStatus::MaxIterations,
                iterations: 0,
                initial_backward_error: initial_err,
                final_backward_error: initial_err,
            });
        }

        let (mut res_buf, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut cand_buf, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let mut best_err = initial_err;
        let half = T::Real::from_f64(0.5);
        let stagnated = |iterations, final_backward_error| {
            Ok(RefinementReport {
                status: RefinementStatus::Stagnated,
                iterations,
                initial_backward_error: initial_err,
                final_backward_error,
            })
        };

        for iter in 1..=max_steps {
            exec.check_cancelled()?;
            match compute_sparse_residual_scaled_trans(
                original,
                trans,
                rhs,
                sol.as_view(),
                &mut res_buf,
                stack,
            ) {
                Ok(()) => {}
                Err(SolveError::OutOfRange) => return stagnated(iter, best_err),
                Err(err) => return Err(err),
            }
            match self.solve_in_place(
                symbolic,
                MatrixViewMut::from_row_major(&mut res_buf, n, 1)?,
                trans,
                exec,
                stack,
            ) {
                Ok(()) => {}
                Err(SolveError::OutOfRange) => return stagnated(iter, best_err),
                Err(err) => return Err(err),
            }

            for i in 0..n {
                let updated = sol[i] + res_buf[i];
                if !updated.is_finite() {
                    return stagnated(iter, best_err);
                }
                cand_buf[i] = updated;
            }

            let cand_err = match sparse_componentwise_backward_error_trans_with_scratch(
                original,
                trans,
                rhs,
                VectorView::from_slice(&cand_buf),
                &mut *stack,
            ) {
                Ok(err) => err,
                Err(SolveError::OutOfRange) => return stagnated(iter, best_err),
                Err(err) => return Err(err),
            };

            if cand_err < best_err {
                for (dst, &src) in sol.iter_mut().zip(cand_buf.iter()) {
                    *dst = src;
                }
                let improved = cand_err <= best_err * half;
                best_err = cand_err;
                if best_err <= target {
                    return Ok(RefinementReport {
                        status: RefinementStatus::Converged,
                        iterations: iter,
                        initial_backward_error: initial_err,
                        final_backward_error: best_err,
                    });
                }
                if !improved {
                    return stagnated(iter, best_err);
                }
            } else {
                return stagnated(iter, best_err);
            }
        }

        Ok(RefinementReport {
            status: RefinementStatus::MaxIterations,
            iterations: max_steps,
            initial_backward_error: initial_err,
            final_backward_error: best_err,
        })
    }
}

/// Scratch required for zero-allocation [`sparse_componentwise_backward_error_with_scratch`].
pub fn sparse_componentwise_backward_error_scratch_req<T: KernelScalar>(nrows: usize) -> StackReq {
    if nrows == 0 {
        return StackReq::EMPTY;
    }
    StackReq::new::<ProductAccumulator<T>>(nrows).and(StackReq::new::<ScaledSum<T::Real>>(nrows))
}

/// Componentwise backward error with checked scratch for `op(A) * x = b` (`CSC` or `CSR`).
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `rhs` or `sol` does not match `op(A)`,
/// [`SolveError::NonFinite`] if any input contains NaN or infinity,
/// [`SolveError::InsufficientScratch`] if fixed scratch is too small for a column-major effective
/// view, [`SolveError::Inaccurate`] if a nonzero residual has zero scaling denominator, or
/// [`SolveError::OutOfRange`] if the computed ratio overflows.
pub fn sparse_componentwise_backward_error_trans_with_scratch<
    's,
    T: KernelScalar,
    I: SparseIndex,
>(
    original: CompressedView<'_, T, I>,
    trans: ConjTrans,
    rhs: VectorView<'_, T>,
    sol: VectorView<'_, T>,
    scratch: impl Into<gemmstone_core::Scratch<'s>>,
) -> Result<T::Real, SolveError> {
    sparse_backward_error_with_residuals(original, trans, rhs, sol, scratch, |_, _| {})
}

/// Compute the componentwise backward error and visit each absolute residual
/// `|(op(A)x - b)[i]|` in row order before rounding it to the scalar range.
/// Uses the workspace from [`sparse_componentwise_backward_error_scratch_req`].
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `rhs` or `sol` does not match `op(A)`,
/// [`SolveError::NonFinite`] if any input contains NaN or infinity,
/// [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
/// [`sparse_componentwise_backward_error_scratch_req`] for a column-major effective view,
/// [`SolveError::Inaccurate`] if a nonzero residual has zero scaling denominator, or
/// [`SolveError::OutOfRange`] if the computed ratio overflows.
pub fn sparse_backward_error_with_residuals<'s, T: KernelScalar, I: SparseIndex>(
    original: CompressedView<'_, T, I>,
    trans: ConjTrans,
    rhs: VectorView<'_, T>,
    sol: VectorView<'_, T>,
    scratch: impl Into<gemmstone_core::Scratch<'s>>,
    mut visit: impl FnMut(usize, Scaled<T::Real>),
) -> Result<T::Real, SolveError> {
    let conj = trans == ConjTrans::ConjTrans;
    let effective = match trans {
        ConjTrans::NoTrans => original,
        ConjTrans::Trans | ConjTrans::ConjTrans => original.transpose(),
    };
    let (m, n) = effective.shape();
    if rhs.len() != m {
        return Err(SolveError::DimensionMismatch {
            expected: (m, 1),
            actual: (rhs.len(), 1),
        });
    }
    if sol.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (sol.len(), 1),
        });
    }
    if rhs.iter().any(|v| !v.is_finite()) || sol.iter().any(|v| !v.is_finite()) {
        return Err(SolveError::NonFinite);
    }
    if m == 0 {
        return Ok(T::Real::ZERO);
    }

    match effective.major() {
        Major::Row => {
            let mut worst = T::Real::ZERO;
            for i in 0..m {
                let mut res = ProductAccumulator::<T>::new();
                let mut mag = ScaledSum::<T::Real>::new();
                res.sub_term(rhs[i]);
                mag.add(Scaled::new(rhs[i].abs()));
                let (cols, vals) = effective.lane(i);
                for (&c, &raw_a) in cols.iter().zip(vals) {
                    let a = if conj { raw_a.conj() } else { raw_a };
                    if !a.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    let x = sol[c.to_usize()];
                    res.add_product(a, x);
                    mag.add(Scaled::new(a.abs()).product(Scaled::new(x.abs())));
                }
                let residual = res.abs_total();
                let ratio = finish_row_ratio(residual, mag.total())?;
                visit(i, residual);
                if ratio > worst {
                    worst = ratio;
                }
            }
            Ok(worst)
        }
        Major::Col => {
            let mut scratch = scratch.into();
            let stack =
                scratch.try_as_stack(sparse_componentwise_backward_error_scratch_req::<T>(m))?;
            let (mut res_sums, stack) =
                stack.make_with::<ProductAccumulator<T>>(m, |_| ProductAccumulator::new());
            let (mut mag_sums, _) = stack.make_with::<ScaledSum<T::Real>>(m, |_| ScaledSum::new());

            for i in 0..m {
                res_sums[i].sub_term(rhs[i]);
                mag_sums[i].add(Scaled::new(rhs[i].abs()));
            }
            for j in 0..n {
                let xj = sol[j];
                let xj_abs = Scaled::new(xj.abs());
                let (rows, vals) = effective.lane(j);
                for (&r, &raw_a) in rows.iter().zip(vals) {
                    let a = if conj { raw_a.conj() } else { raw_a };
                    if !a.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    let row = r.to_usize();
                    res_sums[row].add_product(a, xj);
                    mag_sums[row].add(Scaled::new(a.abs()).product(xj_abs));
                }
            }
            let mut worst = T::Real::ZERO;
            for i in 0..m {
                let r_sum = std::mem::take(&mut res_sums[i]);
                let m_sum = std::mem::take(&mut mag_sums[i]);
                let residual = r_sum.abs_total();
                let ratio = finish_row_ratio(residual, m_sum.total())?;
                visit(i, residual);
                if ratio > worst {
                    worst = ratio;
                }
            }
            Ok(worst)
        }
    }
}

/// Componentwise backward error with checked scratch for a sparse matrix (`CSC` or `CSR`).
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `rhs` or `sol` does not match `original`,
/// [`SolveError::NonFinite`] if any input contains NaN or infinity,
/// [`SolveError::InsufficientScratch`] if fixed scratch is too small for a `CSC` view,
/// [`SolveError::Inaccurate`] if a nonzero residual has zero scaling denominator, or
/// [`SolveError::OutOfRange`] if the computed ratio overflows.
pub fn sparse_componentwise_backward_error_with_scratch<'s, T: KernelScalar, I: SparseIndex>(
    original: CompressedView<'_, T, I>,
    rhs: VectorView<'_, T>,
    sol: VectorView<'_, T>,
    scratch: impl Into<gemmstone_core::Scratch<'s>>,
) -> Result<T::Real, SolveError> {
    sparse_componentwise_backward_error_trans_with_scratch(
        original,
        ConjTrans::NoTrans,
        rhs,
        sol,
        scratch,
    )
}

/// Componentwise backward error for `op(A) * x = b` (`CSC` or `CSR`).
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `rhs` or `sol` does not match `op(A)`,
/// [`SolveError::NonFinite`] if any input contains NaN or infinity,
/// [`SolveError::Inaccurate`] if a nonzero residual has zero scaling denominator, or
/// [`SolveError::OutOfRange`] if the computed ratio overflows.
pub fn sparse_componentwise_backward_error_trans<T: KernelScalar, I: SparseIndex>(
    original: CompressedView<'_, T, I>,
    trans: ConjTrans,
    rhs: VectorView<'_, T>,
    sol: VectorView<'_, T>,
) -> Result<T::Real, SolveError> {
    let op_rows = match trans {
        ConjTrans::NoTrans => original.nrows(),
        ConjTrans::Trans | ConjTrans::ConjTrans => original.ncols(),
    };
    let mut buf = gemmstone_core::MemBuffer::new(
        sparse_componentwise_backward_error_scratch_req::<T>(op_rows),
    );
    sparse_componentwise_backward_error_trans_with_scratch(
        original,
        trans,
        rhs,
        sol,
        MemStack::new(&mut buf),
    )
}

/// Componentwise backward error for a sparse matrix (`CSC` or `CSR`).
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `rhs` or `sol` does not match `original`,
/// [`SolveError::NonFinite`] if any input contains NaN or infinity,
/// [`SolveError::Inaccurate`] if a nonzero residual has zero scaling denominator, or
/// [`SolveError::OutOfRange`] if the computed ratio overflows.
pub fn sparse_componentwise_backward_error<T: KernelScalar, I: SparseIndex>(
    original: CompressedView<'_, T, I>,
    rhs: VectorView<'_, T>,
    sol: VectorView<'_, T>,
) -> Result<T::Real, SolveError> {
    sparse_componentwise_backward_error_trans(original, ConjTrans::NoTrans, rhs, sol)
}

/// Scratch memory required for [`compressed_norm_1_with_scratch`].
#[inline]
pub fn compressed_norm_1_scratch_req<T: KernelScalar>(major: Major, ncols: usize) -> StackReq {
    match (major, ncols) {
        (Major::Col, _) | (_, 0) => StackReq::EMPTY,
        (Major::Row, n) => StackReq::new_aligned::<T::Real>(n, LANE_ALIGN),
    }
}

/// Compute the induced matrix 1-norm `‖A‖₁ = maxⱼ Σᵢ |Aᵢⱼ|` of a `CSC` or `CSR`
/// sparse matrix view with checked scratch.
///
/// # Errors
///
/// Returns [`SolveError::NonFinite`] if any entry is NaN or infinite,
/// [`SolveError::InsufficientScratch`] if `mat` is `CSR` and fixed scratch is smaller than
/// [`compressed_norm_1_scratch_req`], or [`SolveError::OutOfRange`] if a column sum overflows.
pub fn compressed_norm_1_with_scratch<'s, T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    scratch: impl Into<gemmstone_core::Scratch<'s>>,
) -> Result<T::Real, SolveError> {
    let (m, n) = mat.shape();
    if m == 0 || n == 0 {
        return Ok(T::Real::ZERO);
    }
    match mat.major() {
        Major::Col => {
            let mut max_col = T::Real::ZERO;
            for col in 0..n {
                let (_, vals) = mat.lane(col);
                let mut col_sum = T::Real::ZERO;
                for &v in vals {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    col_sum += v.abs();
                }
                if !col_sum.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                if col_sum > max_col {
                    max_col = col_sum;
                }
            }
            Ok(max_col)
        }
        Major::Row => {
            let mut scratch = scratch.into();
            let stack = scratch.try_as_stack(compressed_norm_1_scratch_req::<T>(mat.major(), n))?;
            let (mut col_sums, _) =
                stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
            for row in 0..m {
                let (cols, vals) = mat.lane(row);
                for (&c, &v) in cols.iter().zip(vals) {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    col_sums[c.to_usize()] += v.abs();
                }
            }
            let mut max_col = T::Real::ZERO;
            for &s in col_sums.iter() {
                if !s.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                if s > max_col {
                    max_col = s;
                }
            }
            Ok(max_col)
        }
    }
}

/// Compute the induced matrix 1-norm `‖A‖₁ = maxⱼ Σᵢ |Aᵢⱼ|` of a `CSC` or `CSR`
/// sparse matrix view (`CSC` executes with **zero heap allocations**).
///
/// # Errors
///
/// Returns [`SolveError::NonFinite`] if any entry is NaN or infinite, or
/// [`SolveError::OutOfRange`] if a column sum overflows.
pub fn compressed_norm_1<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
) -> Result<T::Real, SolveError> {
    match mat.major() {
        Major::Col => compressed_norm_1_with_scratch(mat, MemStack::new(&mut [])),
        Major::Row => {
            let mut buf = gemmstone_core::MemBuffer::new(compressed_norm_1_scratch_req::<T>(
                Major::Row,
                mat.ncols(),
            ));
            compressed_norm_1_with_scratch(mat, MemStack::new(&mut buf))
        }
    }
}

/// Scratch memory required by [`compressed_hermitian_norm_1_with_scratch`] for an `n × n`
/// symmetric/Hermitian matrix (`CSC` or `CSR`, full or single-triangle storage).
#[inline]
pub fn compressed_hermitian_norm_1_scratch_req<T: KernelScalar>(n: usize) -> StackReq {
    if n == 0 {
        StackReq::EMPTY
    } else {
        StackReq::new_aligned::<T::Real>(n, LANE_ALIGN)
    }
}

/// Compute the induced 1-norm `‖A‖₁ = maxⱼ Σᵢ |Aᵢⱼ|` of a square symmetric or
/// Hermitian sparse matrix (`CSC` or `CSR`) with checked scratch,
/// accounting for single-triangle (lower-only or upper-only) Hermitian storage.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if any
/// entry is NaN or infinite, [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
/// [`compressed_hermitian_norm_1_scratch_req`], or [`SolveError::OutOfRange`] if a column sum
/// overflows.
pub fn compressed_hermitian_norm_1_with_scratch<'s, T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    scratch: impl Into<gemmstone_core::Scratch<'s>>,
) -> Result<T::Real, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }
    let n = mat.nrows();
    if n == 0 {
        return Ok(T::Real::ZERO);
    }

    let is_col = mat.major() == Major::Col;
    let mut has_strict_lower = false;
    let mut has_strict_upper = false;
    for outer in 0..n {
        let (inners, vals) = mat.lane(outer);
        for (&inner_i, &v) in inners.iter().zip(vals) {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if v == T::ZERO {
                continue;
            }
            let (row, col) = if is_col {
                (inner_i.to_usize(), outer)
            } else {
                (outer, inner_i.to_usize())
            };
            if row > col {
                has_strict_lower = true;
            } else if row < col {
                has_strict_upper = true;
            }
        }
    }

    let mut scratch = scratch.into();
    let stack = scratch.try_as_stack(compressed_hermitian_norm_1_scratch_req::<T>(n))?;
    let single_triangle = has_strict_lower ^ has_strict_upper;
    let (mut col_sums, _) = stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
    for outer in 0..n {
        let (inners, vals) = mat.lane(outer);
        for (&inner_i, &v) in inners.iter().zip(vals) {
            let (row, col) = if is_col {
                (inner_i.to_usize(), outer)
            } else {
                (outer, inner_i.to_usize())
            };
            let a = v.abs();
            col_sums[col] += a;
            if single_triangle && row != col {
                col_sums[row] += a;
            }
        }
    }

    let mut max_col = T::Real::ZERO;
    for &s in col_sums.iter() {
        if !s.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        if s > max_col {
            max_col = s;
        }
    }
    Ok(max_col)
}

/// Compute the induced 1-norm `‖A‖₁ = maxⱼ Σᵢ |Aᵢⱼ|` of a square symmetric or
/// Hermitian sparse matrix (`CSC` or `CSR`), supporting both full and single-triangle storage.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if any
/// entry is NaN or infinite, or [`SolveError::OutOfRange`] if a column sum overflows.
pub fn compressed_hermitian_norm_1<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
) -> Result<T::Real, SolveError> {
    let mut buf =
        gemmstone_core::MemBuffer::new(compressed_hermitian_norm_1_scratch_req::<T>(mat.ncols()));
    compressed_hermitian_norm_1_with_scratch(mat, MemStack::new(&mut buf))
}

fn compute_sparse_residual_scaled_trans<T: KernelScalar, I: SparseIndex>(
    original: CompressedView<'_, T, I>,
    trans: ConjTrans,
    rhs: VectorView<'_, T>,
    sol: VectorView<'_, T>,
    out: &mut [T],
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let conj = trans == ConjTrans::ConjTrans;
    let effective = match trans {
        ConjTrans::NoTrans => original,
        ConjTrans::Trans | ConjTrans::ConjTrans => original.transpose(),
    };
    let (m, n) = effective.shape();
    match effective.major() {
        Major::Row => {
            for (i, slot) in out.iter_mut().enumerate().take(m) {
                let mut acc = ProductAccumulator::<T>::new();
                acc.add_term(rhs[i]);
                let (cols, vals) = effective.lane(i);
                for (&c, &raw_a) in cols.iter().zip(vals) {
                    let a = if conj { raw_a.conj() } else { raw_a };
                    acc.sub_product(a, sol[c.to_usize()]);
                }
                let val = acc.rounded();
                if !val.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                *slot = val;
            }
        }
        Major::Col => {
            let (mut accs, _) =
                stack.make_with::<ProductAccumulator<T>>(m, |_| ProductAccumulator::new());
            for i in 0..m {
                accs[i].add_term(rhs[i]);
            }
            for j in 0..n {
                let xj = sol[j];
                let (rows, vals) = effective.lane(j);
                for (&r, &raw_a) in rows.iter().zip(vals) {
                    let a = if conj { raw_a.conj() } else { raw_a };
                    accs[r.to_usize()].sub_product(a, xj);
                }
            }
            for (i, slot) in out.iter_mut().enumerate().take(m) {
                let val = std::mem::take(&mut accs[i]).rounded();
                if !val.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                *slot = val;
            }
        }
    }
    Ok(())
}

#[inline]
fn finish_row_ratio<R: KernelReal>(r_abs: Scaled<R>, m_tot: Scaled<R>) -> Result<R, SolveError> {
    if !r_abs.is_finite() || !m_tot.is_finite() {
        return Err(SolveError::NonFinite);
    }
    if r_abs.is_zero() {
        return Ok(R::ZERO);
    }
    if m_tot.is_zero() {
        return Err(SolveError::Inaccurate);
    }
    let ratio = r_abs.ratio(m_tot);
    if !ratio.is_finite() {
        return Err(SolveError::OutOfRange);
    }
    Ok(ratio)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CompressedPattern;

    #[test]
    fn compressed_hermitian_norm_1_ignores_explicit_zero_in_opposite_triangle() {
        // Lower-triangular 2x2 Hermitian matrix [[2, _], [5, 3]] with an explicit 0.0
        // stored at (0, 1) in the upper triangle. True 1-norm of [[2, 5], [5, 3]] is max(7, 8) = 8.
        let pat =
            CompressedPattern::new(Major::Col, 2, 2, vec![0usize, 2, 4], vec![0, 1, 0, 1]).unwrap();
        let mat = crate::CompressedMat::from_pattern_and_values(pat, vec![2.0_f64, 5.0, 0.0, 3.0])
            .unwrap();
        let norm = compressed_hermitian_norm_1(mat.as_view()).unwrap();
        assert_eq!(norm, 8.0);
    }
}
