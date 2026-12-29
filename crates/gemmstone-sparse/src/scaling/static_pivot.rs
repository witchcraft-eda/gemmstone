//! Combined static pivoting (`MC64` row/column matching) and Ruiz equilibration helper
//! ([`StaticPivotScaling`]).
#![forbid(unsafe_code)]

use super::{
    Mc64Work, RuizWork, UNMATCHED, complete_matching_permutations, equilibrate_ruiz,
    equilibrate_ruiz_from_initial,
};
use crate::compressed::{CompressedMat, CompressedPattern, CompressedView, Major};
use crate::coo::Coo;
use crate::index::SparseIndex;
use crate::lu::btf::{
    max_product_transversal_scratch_req, max_product_transversal_with_duals_into,
};
use gemmstone_core::{KernelReal, KernelScalar, MemBuffer, MemStack, One, SolveError};

/// Combined static pivoting (`MC64` row/column matching permutation `P`) and two-sided diagonal
/// equilibration (`D_r`, `D_c`) for severely ill-conditioned sparse systems.
///
/// Represents the scaled and permuted operator `Â = P D_r A D_c`, where:
/// - `P` permutes rows via `row_perm[k]` (so `(P D_r A D_c)[k, j] = D_r[row_perm[k]] * A[row_perm[k], j] * D_c[j]`).
/// - Solving `A x = b` reduces to:
///   1. Scale & permute RHS: `b_hat = P D_r b` ([`Self::scale_rhs_in_place`]).
///   2. Solve `Â y = b_hat` with any sparse direct or iterative solver.
///   3. Unscale solution: `x = D_c y` ([`Self::unscale_solution_in_place`]).
/// - When only scaling without permuting (`Â_unperm = D_r A D_c`), use
///   [`Self::apply_to_values_in_place`], [`Self::scale_rhs_unpermuted_in_place`], and
///   [`Self::unscale_solution_in_place`].
#[derive(Clone, Debug)]
pub struct StaticPivotScaling<R: KernelReal> {
    n: usize,
    row_perm: Vec<usize>,
    col_perm: Vec<usize>,
    row_scale: Vec<R>,
    col_scale: Vec<R>,
    structural_rank: usize,
}

impl<R: KernelReal> Default for StaticPivotScaling<R> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<R: KernelReal> StaticPivotScaling<R> {
    /// Construct an empty [`StaticPivotScaling`] container without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            n: 0,
            row_perm: Vec::new(),
            col_perm: Vec::new(),
            row_scale: Vec::new(),
            col_scale: Vec::new(),
            structural_rank: 0,
        }
    }

    /// Pre-allocate storage for matrices of order up to `n`.
    pub fn with_capacity(n: usize) -> Self {
        Self {
            n: 0,
            row_perm: Vec::with_capacity(n),
            col_perm: Vec::with_capacity(n),
            row_scale: Vec::with_capacity(n),
            col_scale: Vec::with_capacity(n),
            structural_rank: 0,
        }
    }

    /// Compute combined `MC64` matching + dual scaling followed by `ruiz_iters` sweeps of Ruiz
    /// $\ell_\infty$ equilibration polish (`ruiz_iters == 0` retains pure `MC64` dual scales).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::InvalidOption`] if
    /// `ruiz_tol` is negative or non-finite, [`SolveError::NonFinite`] if any entry of `mat` is
    /// non-finite, or [`SolveError::OutOfRange`] on scaling overflow.
    pub fn compute<T: KernelScalar<Real = R>, I: SparseIndex>(
        mat: CompressedView<'_, T, I>,
        ruiz_iters: usize,
        ruiz_tol: R,
    ) -> Result<Self, SolveError> {
        let mut scaling = Self::with_capacity(mat.nrows());
        let mut mc64_work = Mc64Work::with_capacity(mat.nrows(), mat.nnz());
        let mut ruiz_work = RuizWork::with_capacity(mat.nrows(), mat.ncols());
        scaling.compute_with_work(mat, ruiz_iters, ruiz_tol, &mut mc64_work, &mut ruiz_work)?;
        Ok(scaling)
    }

    /// Compute pure `MC64` static pivoting and dual scaling without extra Ruiz sweeps.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`Self::compute`].
    pub fn from_mc64<T: KernelScalar<Real = R>, I: SparseIndex>(
        mat: CompressedView<'_, T, I>,
    ) -> Result<Self, SolveError> {
        Self::compute(mat, 0, R::ZERO)
    }

    /// Compute pure Ruiz $\ell_\infty$ equilibration with identity row/column permutations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, or propagates [`SolveError`]
    /// from [`equilibrate_ruiz`].
    pub fn from_ruiz<T: KernelScalar<Real = R>, I: SparseIndex>(
        mat: CompressedView<'_, T, I>,
        max_iters: usize,
        tol: R,
    ) -> Result<Self, SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = mat.nrows();
        let mut work = RuizWork::with_capacity(n, n);
        equilibrate_ruiz(mat, max_iters, tol, &mut work)?;

        Ok(Self {
            n,
            row_perm: (0..n).collect(),
            col_perm: (0..n).collect(),
            row_scale: work.row_scale,
            col_scale: work.col_scale,
            structural_rank: n,
        })
    }

    /// Recompute `self` in place from `mat` using caller-owned `mc64_work` and `ruiz_work` with
    /// **zero heap allocations** once buffers are sized for `mat`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::InvalidOption`] if
    /// `ruiz_tol` is negative or non-finite, [`SolveError::NonFinite`] if any entry of `mat` is
    /// non-finite, or [`SolveError::OutOfRange`] on scaling overflow.
    pub fn compute_with_work<T: KernelScalar<Real = R>, I: SparseIndex>(
        &mut self,
        mat: CompressedView<'_, T, I>,
        ruiz_iters: usize,
        ruiz_tol: R,
        mc64_work: &mut Mc64Work<R>,
        ruiz_work: &mut RuizWork<R>,
    ) -> Result<(), SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        if !ruiz_tol.is_finite() || ruiz_tol < R::ZERO {
            return Err(SolveError::InvalidOption {
                name: "ruiz_tol",
                requirement: "finite and nonnegative",
            });
        }

        let n = mat.nrows();
        let nnz = mat.nnz();

        mc64_work.row_match.clear();
        mc64_work.row_match.resize(n, UNMATCHED);
        mc64_work.col_match.clear();
        mc64_work.col_match.resize(n, UNMATCHED);
        mc64_work.row_perm.clear();
        mc64_work.row_perm.resize(n, 0);
        mc64_work.col_perm.clear();
        mc64_work.col_perm.resize(n, 0);
        mc64_work.row_scale.clear();
        mc64_work.row_scale.resize(n, R::ONE);
        mc64_work.col_scale.clear();
        mc64_work.col_scale.resize(n, R::ONE);
        mc64_work.u_dual.clear();
        mc64_work.u_dual.resize(n, 0.0);
        mc64_work.v_dual.clear();
        mc64_work.v_dual.resize(n, 0.0);

        let req = max_product_transversal_scratch_req(n, nnz);
        if !MemStack::new(&mut mc64_work.scratch).can_hold(req) {
            mc64_work.scratch = MemBuffer::new(req);
        }

        let rank = max_product_transversal_with_duals_into::<T, R, I>(
            mat,
            &mut mc64_work.row_match,
            &mut mc64_work.col_match,
            &mut mc64_work.row_scale,
            &mut mc64_work.col_scale,
            &mut mc64_work.u_dual,
            &mut mc64_work.v_dual,
            MemStack::new(&mut mc64_work.scratch),
        )?;

        complete_matching_permutations(
            &mc64_work.row_match,
            &mc64_work.col_match,
            &mut mc64_work.row_perm,
            &mut mc64_work.col_perm,
        );

        self.n = n;
        self.structural_rank = rank;
        self.row_perm.clear();
        self.row_perm.extend_from_slice(&mc64_work.row_perm);
        self.col_perm.clear();
        self.col_perm.extend_from_slice(&mc64_work.col_perm);

        if ruiz_iters > 0 {
            equilibrate_ruiz_from_initial(
                mat,
                Some(&mc64_work.row_scale),
                Some(&mc64_work.col_scale),
                ruiz_iters,
                ruiz_tol,
                ruiz_work,
            )?;

            self.row_scale.clear();
            self.row_scale.extend_from_slice(&ruiz_work.row_scale);
            self.col_scale.clear();
            self.col_scale.extend_from_slice(&ruiz_work.col_scale);
        } else {
            self.row_scale.clear();
            self.row_scale.extend_from_slice(&mc64_work.row_scale);
            self.col_scale.clear();
            self.col_scale.extend_from_slice(&mc64_work.col_scale);
        }

        Ok(())
    }

    /// Matrix order `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Structural rank reported by `MC64`.
    #[inline]
    pub fn structural_rank(&self) -> usize {
        self.structural_rank
    }

    /// Row permutation `row_perm[k]` = original row placed at position `k` of `P D_r A D_c`.
    #[inline]
    pub fn row_perm(&self) -> &[usize] {
        &self.row_perm
    }

    /// Inverse row permutation `col_perm[orig_r]` = new row position of original row `orig_r`
    /// (equivalently, column permutation placing matched entries on the diagonal of `D_r A D_c P_c`).
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Multiplicative positive row scalers `D_r` indexed by original row.
    #[inline]
    pub fn row_scale(&self) -> &[R] {
        &self.row_scale
    }

    /// Multiplicative positive column scalers `D_c` indexed by original column.
    #[inline]
    pub fn col_scale(&self) -> &[R] {
        &self.col_scale
    }

    /// Build the row-permuted and equilibrated sparse matrix `Â = P D_r A D_c` preserving the
    /// storage major (`CSC` or `CSR`) of `mat`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `mat.shape() != (self.dim(), self.dim())`,
    /// [`SolveError::NonFinite`] if any entry of `mat` is non-finite, or [`SolveError::OutOfRange`]
    /// if a scaled entry overflows.
    pub fn apply_to_matrix<T: KernelScalar<Real = R>, I: SparseIndex>(
        &self,
        mat: CompressedView<'_, T, I>,
    ) -> Result<CompressedMat<T, I>, SolveError> {
        if mat.shape() != (self.n, self.n) {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, self.n),
                actual: mat.shape(),
            });
        }

        let mut coo = Coo::<T, I>::with_capacity(self.n, self.n, mat.nnz());

        match mat.major() {
            Major::Col => {
                for c in 0..self.n {
                    let dc = self.col_scale[c];
                    let (rows, vals) = mat.lane(c);

                    for (&r_i, &val) in rows.iter().zip(vals.iter()) {
                        if !val.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        let orig_r = r_i.to_usize();
                        let new_r = self.col_perm[orig_r];
                        let scaled = scale_value(val, self.row_scale[orig_r], dc)?;
                        coo.push(new_r, c, scaled);
                    }
                }

                Ok(coo.compile_csc()?.0)
            }
            Major::Row => {
                for orig_r in 0..self.n {
                    let dr = self.row_scale[orig_r];
                    let new_r = self.col_perm[orig_r];
                    let (cols, vals) = mat.lane(orig_r);

                    for (&c_i, &val) in cols.iter().zip(vals.iter()) {
                        if !val.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        let c = c_i.to_usize();
                        let scaled = scale_value(val, dr, self.col_scale[c])?;
                        coo.push(new_r, c, scaled);
                    }
                }

                Ok(coo.compile_csr()?.0)
            }
        }
    }

    /// Scale a pattern-aligned sparse value slice in place (`A <- D_r A D_c`) without permuting
    /// coordinates (**zero heap allocations**).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `pattern.shape() != (self.dim(), self.dim())`
    /// or `values.len() != pattern.nnz()`, [`SolveError::NonFinite`] if any value is non-finite,
    /// or [`SolveError::OutOfRange`] on scaling overflow.
    pub fn apply_to_values_in_place<T: KernelScalar<Real = R>, I: SparseIndex>(
        &self,
        pattern: &CompressedPattern<I>,
        values: &mut [T],
    ) -> Result<(), SolveError> {
        if pattern.nrows() != self.n || pattern.ncols() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, self.n),
                actual: (pattern.nrows(), pattern.ncols()),
            });
        }

        if values.len() != pattern.nnz() {
            return Err(SolveError::DimensionMismatch {
                expected: (pattern.nnz(), 1),
                actual: (values.len(), 1),
            });
        }

        let ptrs = pattern.ptrs();
        let indices = pattern.indices();

        match pattern.major() {
            Major::Col => {
                for c in 0..self.n {
                    let dc = self.col_scale[c];
                    let start = ptrs[c].to_usize();
                    let end = ptrs[c + 1].to_usize();

                    for pos in start..end {
                        let val = values[pos];

                        if !val.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        let r = indices[pos].to_usize();
                        values[pos] = scale_value(val, self.row_scale[r], dc)?;
                    }
                }
            }
            Major::Row => {
                for r in 0..self.n {
                    let dr = self.row_scale[r];
                    let start = ptrs[r].to_usize();
                    let end = ptrs[r + 1].to_usize();

                    for pos in start..end {
                        let val = values[pos];

                        if !val.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        let c = indices[pos].to_usize();
                        values[pos] = scale_value(val, dr, self.col_scale[c])?;
                    }
                }
            }
        }

        Ok(())
    }

    /// Transform right-hand side `b -> P D_r b` in place using caller-provided `scratch`
    /// (`scratch.len() == self.dim()`, **zero heap allocations**) for solving `(P D_r A D_c) y = P D_r b`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `b.len() != self.dim()` or
    /// `scratch.len() != self.dim()`, [`SolveError::NonFinite`] if `b` contains a non-finite
    /// value, or [`SolveError::OutOfRange`] on overflow.
    pub fn scale_rhs_in_place<T: KernelScalar<Real = R>>(
        &self,
        b: &mut [T],
        scratch: &mut [T],
    ) -> Result<(), SolveError> {
        if b.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (b.len(), 1),
            });
        }

        if scratch.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (scratch.len(), 1),
            });
        }

        for (k, &orig_r) in self.row_perm.iter().enumerate() {
            let v = b[orig_r];

            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let scaled = v.scale(self.row_scale[orig_r]);

            if !scaled.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            scratch[k] = scaled;
        }

        b.copy_from_slice(scratch);

        Ok(())
    }

    /// Transform right-hand side `b -> D_r b` in place without permuting (**zero heap allocations**)
    /// for solving `(D_r A D_c) y = D_r b`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `b.len() != self.dim()`,
    /// [`SolveError::NonFinite`] if `b` contains a non-finite value, or [`SolveError::OutOfRange`]
    /// on overflow.
    pub fn scale_rhs_unpermuted_in_place<T: KernelScalar<Real = R>>(
        &self,
        b: &mut [T],
    ) -> Result<(), SolveError> {
        if b.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (b.len(), 1),
            });
        }

        for (bi, &dr) in b.iter_mut().zip(self.row_scale.iter()) {
            if !bi.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let scaled = bi.scale(dr);

            if !scaled.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            *bi = scaled;
        }

        Ok(())
    }

    /// Unscale solution `y -> x = D_c y` in place (**zero heap allocations**).
    ///
    /// Works identically for both `(P D_r A D_c) y = P D_r b` and `(D_r A D_c) y = D_r b`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `x.len() != self.dim()`,
    /// [`SolveError::NonFinite`] if `x` contains a non-finite value, or [`SolveError::OutOfRange`]
    /// on overflow.
    pub fn unscale_solution_in_place<T: KernelScalar<Real = R>>(
        &self,
        x: &mut [T],
    ) -> Result<(), SolveError> {
        if x.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (x.len(), 1),
            });
        }

        for (xi, &dc) in x.iter_mut().zip(self.col_scale.iter()) {
            if !xi.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let scaled = xi.scale(dc);

            if !scaled.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            *xi = scaled;
        }

        Ok(())
    }

    /// Transform transpose/adjoint right-hand side `b -> D_c b` in place (**zero heap allocations**)
    /// for solving `op(P D_r A D_c) y = D_c b`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `b.len() != self.dim()`,
    /// [`SolveError::NonFinite`] if `b` contains a non-finite value, or [`SolveError::OutOfRange`]
    /// on overflow.
    pub fn scale_rhs_trans_in_place<T: KernelScalar<Real = R>>(
        &self,
        b: &mut [T],
    ) -> Result<(), SolveError> {
        self.unscale_solution_in_place(b)
    }

    /// Unscale transpose/adjoint solution `y -> x = D_r Pᵀ y` in place using `scratch`
    /// (`scratch.len() == self.dim()`, **zero heap allocations**) after solving
    /// `op(P D_r A D_c) y = D_c b`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `x.len() != self.dim()` or
    /// `scratch.len() != self.dim()`, [`SolveError::NonFinite`] if `x` contains a non-finite
    /// value, or [`SolveError::OutOfRange`] on overflow.
    pub fn unscale_solution_trans_in_place<T: KernelScalar<Real = R>>(
        &self,
        x: &mut [T],
        scratch: &mut [T],
    ) -> Result<(), SolveError> {
        if x.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (x.len(), 1),
            });
        }

        if scratch.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (scratch.len(), 1),
            });
        }

        for (k, &orig_r) in self.row_perm.iter().enumerate() {
            let v = x[k];

            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let scaled = v.scale(self.row_scale[orig_r]);

            if !scaled.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            scratch[orig_r] = scaled;
        }

        x.copy_from_slice(scratch);

        Ok(())
    }
}

#[inline]
fn scale_value<T: KernelScalar>(val: T, dr: T::Real, dc: T::Real) -> Result<T, SolveError> {
    if val == T::ZERO {
        return Ok(T::ZERO);
    }

    let (first, second) = if val.abs() <= T::Real::ONE {
        if dr > dc { (dr, dc) } else { (dc, dr) }
    } else if dr < dc {
        (dr, dc)
    } else {
        (dc, dr)
    };

    let step1 = val.scale(first);
    let step2 = step1.scale(second);

    if !step2.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    Ok(step2)
}
