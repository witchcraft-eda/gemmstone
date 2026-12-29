//! Unpivoted sparse complex-symmetric `LLᵀ` (`P A Pᵀ = L Lᵀ`, unconjugated) factorization
//! for complex-symmetric matrices `A = G + j ω C` with positive-definite real part
//! `Re(A) = G ≻ 0`.
//!
//! Because `Re(A) ≻ 0` guarantees every Schur complement retains strictly positive-definite real
//! part across all frequencies `ω ∈ ℝ`, every diagonal pivot has strictly positive real part and
//! principal complex square root with **zero pivoting**, allowing one shared
//! [`SymbolicComplexSymmetric`] symbolic factorization to be reused across `K` frequency points
//! `ω₁ … ω_K` with **zero warm-loop heap allocations**.
#![forbid(unsafe_code)]

use std::sync::Arc;

use crate::compressed::CompressedView;
use crate::index::SparseIndex;
use gemmstone_core::{
    Arithmetic, Complex, ConjTrans, DirectWorkspace, ExecContext, Executor, Factorization,
    KernelReal, KernelScalar, LANE_ALIGN, Magnitude, MatrixView, MatrixViewMut, MemBuffer,
    MemStack, Preconditioner, Scratch, SolveError, StackReq, VectorView, VectorViewMut,
    checked_div_field,
};
use gemmstone_matrix::{Col, Mat};

use super::etree::ereach_row;
use super::{ComplexSymmetricOptions, NONE, SymbolicComplexSymmetric, gather_sym_value};

/// Principal complex square root `sqrt(z)` with `Re(sqrt(z)) >= 0`, safe against overflow and
/// cancellation across the full floating-point exponent range.
#[inline]
fn complex_principal_sqrt<R: KernelReal>(z: Complex<R>) -> Complex<R> {
    let re = z.re;
    let im = z.im;

    if re == R::ZERO && im == R::ZERO {
        return Complex::<R>::ZERO;
    }

    let mag = z.abs();
    let half = R::from_f64(0.5);
    let two = R::from_f64(2.0);

    if re >= R::ZERO {
        let u = ((mag + re) * half).sqrt();
        let v = if u == R::ZERO {
            R::ZERO
        } else {
            KernelScalar::div_fast(im, two * u)
        };
        Complex::from_cartesian(u, v)
    } else {
        let v_mag = ((mag - re) * half).sqrt();
        let v = if im >= R::ZERO { v_mag } else { -v_mag };
        let u = if v_mag == R::ZERO {
            R::ZERO
        } else {
            KernelScalar::div_fast(im.abs(), two * v_mag)
        };
        Complex::from_cartesian(u, v)
    }
}

#[inline]
fn safe_inv_complex<R: KernelReal>(d: Complex<R>) -> Complex<R> {
    let inv = KernelScalar::div_fast(Complex::<R>::ONE, d);

    if !inv.is_finite() || inv == Complex::<R>::ZERO {
        return Complex::<R>::ZERO;
    }

    let min_norm = R::MIN_POSITIVE * R::from_f64(1024.0);
    let d_max = d.re.abs().max(d.im.abs());
    let inv_max = inv.re.abs().max(inv.im.abs());

    if d_max >= min_norm && inv_max >= min_norm {
        inv
    } else {
        Complex::<R>::ZERO
    }
}

#[inline(always)]
fn div_complex_cached<R: KernelReal>(
    v: Complex<R>,
    diag: Complex<R>,
    inv_diag: Complex<R>,
) -> Result<Complex<R>, SolveError> {
    if inv_diag != Complex::<R>::ZERO {
        let m = KernelScalar::mul_fast(v, inv_diag);

        if m.is_finite() && (m != Complex::<R>::ZERO || v == Complex::<R>::ZERO) {
            return Ok(m);
        }
    }

    checked_div_field(v, diag)
}

/// Unpivoted sparse complex-symmetric `P A Pᵀ = L Lᵀ` factorization for passive dissipative
/// matrices `A = G + j ω C` (`A = Aᵀ`, `Re(A) = G ≻ 0`).
///
/// Shares [`SymbolicComplexSymmetric`] across arbitrary frequency sweeps `ω₁ … ω_K` with zero
/// pivoting and **zero warm-loop heap allocations** in [`Self::refactor`] and
/// [`Self::solve_in_place`].
#[derive(Clone, Debug)]
pub struct SparseComplexSymmetricLlt<R: KernelReal, I: SparseIndex = usize> {
    symbolic: SymbolicComplexSymmetric<I>,
    valid: bool,
    l_diag: Vec<Complex<R>>,
    l_inv_diag: Vec<Complex<R>>,
    l_values: Vec<Complex<R>>,
}

impl<R: KernelReal, I: SparseIndex> SparseComplexSymmetricLlt<R, I> {
    /// Analyze and factor a square complex-symmetric matrix (`A = Aᵀ`, `Re(A) ≻ 0`) using default
    /// symbolic ordering.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`SymbolicComplexSymmetric::analyze`] and [`Self::factor`].
    pub fn new(mat: CompressedView<'_, Complex<R>, I>) -> Result<Self, SolveError> {
        let options = ComplexSymmetricOptions::default().with_use_supernodal(false);
        let symbolic = SymbolicComplexSymmetric::analyze(
            &mat.to_pattern(),
            options,
            Executor::Seq,
            MemStack::new(&mut []),
        )?;
        let mut scratch = MemBuffer::new(Self::factor_scratch_req(&symbolic));

        Self::factor(mat, &symbolic, Executor::Seq, &mut scratch)
    }

    /// Transient scratch memory required by [`Self::factor`] and [`Self::refactor`].
    pub fn factor_scratch_req(symbolic: &SymbolicComplexSymmetric<I>) -> StackReq {
        let n = symbolic.dim();

        if n == 0 {
            return StackReq::EMPTY;
        }

        let y_req = StackReq::new_aligned::<Complex<R>>(n, LANE_ALIGN);
        let idx_req = StackReq::new::<usize>(n);
        y_req.and(idx_req).and(idx_req).and(idx_req).and(idx_req)
    }

    /// Transient scratch memory required by [`Self::solve_in_place`] and
    /// [`Self::solve_vec_in_place`].
    pub fn solve_scratch_req(symbolic: &SymbolicComplexSymmetric<I>, nrhs: usize) -> StackReq {
        let n = symbolic.dim();

        if n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let blk = nrhs.min(16);
        StackReq::new_aligned::<Complex<R>>(n.saturating_mul(blk), LANE_ALIGN)
    }

    /// Factor `mat` (`A = Aᵀ`, `Re(A) ≻ 0`) against an existing [`SymbolicComplexSymmetric`] plan
    /// with zero pivoting.
    ///
    /// Accepts full symmetric CSC/CSR inputs (verifying `A[i, j] == A[j, i]` without conjugation)
    /// as well as single-triangle (lower-only or upper-only) inputs matching `symbolic`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::NonSquare`],
    /// [`SolveError::DimensionMismatch`], or [`SolveError::SymbolicMismatch`] if `mat` does not
    /// match `symbolic`, [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::factor_scratch_req`], [`SolveError::NonFinite`] if `mat` contains a non-finite
    /// entry, [`SolveError::NotHermitian`] if mirror entries disagree (`A[i, j] != A[j, i]`),
    /// [`SolveError::Numeric`] (`Singular`) if a zero pivot is encountered, or
    /// [`SolveError::OutOfRange`] on overflow.
    pub fn factor<'s>(
        mat: CompressedView<'_, Complex<R>, I>,
        symbolic: &SymbolicComplexSymmetric<I>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        validate_llt_input(mat, symbolic)?;

        let mut factor = Self {
            symbolic: symbolic.clone(),
            valid: false,
            l_diag: vec![Complex::<R>::ZERO; symbolic.dim()],
            l_inv_diag: vec![Complex::<R>::ZERO; symbolic.dim()],
            l_values: vec![Complex::<R>::ZERO; symbolic.nnz_l()],
        };

        factor.refactor(mat, symbolic, exec, scratch)?;

        Ok(factor)
    }

    /// Recompute unpivoted complex-symmetric `L Lᵀ` factors in place for a new frequency point
    /// `A(ω_k) = G + j ω_k C` sharing `symbolic` with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::SymbolicMismatch`] if
    /// `symbolic` differs from the plan used to construct `self` or `mat` does not match
    /// `symbolic`, [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::factor_scratch_req`], [`SolveError::NonFinite`] if `mat` contains a non-finite
    /// entry, [`SolveError::NotHermitian`] if symmetric mirror entries disagree,
    /// [`SolveError::Numeric`] (`Singular`) if a diagonal pivot vanishes, or
    /// [`SolveError::OutOfRange`] on overflow.
    pub fn refactor<'s>(
        &mut self,
        mat: CompressedView<'_, Complex<R>, I>,
        symbolic: &SymbolicComplexSymmetric<I>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if !Arc::ptr_eq(&self.symbolic.plan, &symbolic.plan) {
            return Err(SolveError::SymbolicMismatch);
        }

        validate_llt_input(mat, symbolic)?;

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::factor_scratch_req(symbolic))?;
        let n = symbolic.dim();

        self.valid = false;

        if n == 0 {
            self.valid = true;
            return Ok(());
        }

        let vals = mat.values();

        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        if self.l_diag.len() != n {
            self.l_diag.resize(n, Complex::<R>::ZERO);
        }

        if self.l_inv_diag.len() != n {
            self.l_inv_diag.resize(n, Complex::<R>::ZERO);
        }

        if self.l_values.len() != symbolic.nnz_l() {
            self.l_values.resize(symbolic.nnz_l(), Complex::<R>::ZERO);
        }

        let (mut y, stack) =
            stack.make_aligned_with::<Complex<R>>(n, LANE_ALIGN, |_| Complex::<R>::ZERO);
        let (mut flag, stack) = stack.make_with::<usize>(n, |_| NONE);
        let (mut reach_tmp, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut s_stack, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut col_cursor, _) = stack.make_with::<usize>(n, |j| symbolic.l_col_ptrs[j]);

        for k in 0..n {
            if k.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];
            let mut d_k = Complex::<R>::ZERO;

            for entry in b_slice {
                let row = entry.row.to_usize();
                let v = gather_sym_value(vals, entry);

                if row == k {
                    d_k = v;
                } else {
                    y[row] = v;
                }
            }

            let top = ereach_row(
                k,
                b_slice,
                &symbolic.etree,
                &mut flag,
                &mut reach_tmp,
                &mut s_stack,
            );

            for &j in &s_stack[top..n] {
                let yj = y[j];
                y[j] = Complex::<R>::ZERO;

                let l_kj = div_complex_cached(yj, self.l_diag[j], self.l_inv_diag[j])?;
                let col_end = col_cursor[j];
                let neg_lkj = -l_kj;

                for pos in symbolic.l_col_ptrs[j]..col_end {
                    let i = symbolic.l_row_indices[pos].to_usize();
                    y[i] = Arithmetic::mul_add(self.l_values[pos], neg_lkj, y[i]);
                }

                self.l_values[col_end] = l_kj;
                col_cursor[j] = col_end + 1;

                // Unconjugated Schur update: d_k -= L_{k, j}^2.
                d_k = Arithmetic::mul_add(-l_kj, l_kj, d_k);

                if !d_k.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
            }

            if !d_k.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if d_k == Complex::<R>::ZERO {
                return Err(SolveError::singular(symbolic.perm()[k]));
            }

            let l_kk = complex_principal_sqrt(d_k);

            if !l_kk.is_finite() || l_kk == Complex::<R>::ZERO {
                return Err(SolveError::singular(symbolic.perm()[k]));
            }

            self.l_diag[k] = l_kk;
            self.l_inv_diag[k] = safe_inv_complex(l_kk);
        }

        debug_assert_eq!(&*col_cursor, &symbolic.l_col_ptrs[1..]);
        self.valid = true;

        Ok(())
    }

    /// Borrow the underlying shared [`SymbolicComplexSymmetric`] analysis.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicComplexSymmetric<I> {
        &self.symbolic
    }

    /// Whether the stored `L` factor is currently valid.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.valid
    }

    /// Matrix order `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    /// Number of strict lower-triangular entries in `L`.
    #[inline]
    pub fn nnz_l(&self) -> usize {
        if self.valid { self.l_values.len() } else { 0 }
    }

    /// Complex diagonal entries of `L` in permuted order (`&[]` when invalid).
    #[inline]
    pub fn l_diag(&self) -> &[Complex<R>] {
        if self.valid { &self.l_diag } else { &[] }
    }

    /// Strict lower-triangular CSC values of `L` matching `symbolic().l_col_ptrs()` and
    /// `symbolic().l_row_indices()` (`&[]` when invalid).
    #[inline]
    pub fn l_values(&self) -> &[Complex<R>] {
        if self.valid { &self.l_values } else { &[] }
    }

    /// Transfer factor buffers into a reusable [`SparseComplexSymmetricLltWorkspace`].
    pub fn into_workspace(self) -> SparseComplexSymmetricLltWorkspace<R, I> {
        SparseComplexSymmetricLltWorkspace {
            symbolic: self.symbolic.clone(),
            storage: Some(self),
        }
    }

    /// Solve `A * X = rhs`, allocating the output matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions mismatch, factors are invalid, `rhs` is non-finite, or
    /// triangular substitution overflows.
    pub fn solve(&self, rhs: MatrixView<'_, Complex<R>>) -> Result<Mat<Complex<R>>, SolveError> {
        gemmstone_matrix::solve::solve(self, rhs)
    }

    /// Solve `op(A) * X = rhs`, allocating the output matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions mismatch, factors are invalid, `rhs` is non-finite, or
    /// triangular substitution overflows.
    pub fn solve_trans(
        &self,
        rhs: MatrixView<'_, Complex<R>>,
        mode: ConjTrans,
    ) -> Result<Mat<Complex<R>>, SolveError> {
        gemmstone_matrix::solve::solve_trans(self, mode, rhs)
    }

    /// Solve `A * x = rhs` for a single vector, allocating the output vector.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions mismatch, factors are invalid, `rhs` is non-finite, or
    /// triangular substitution overflows.
    pub fn solve_vec(
        &self,
        rhs: VectorView<'_, Complex<R>>,
    ) -> Result<Col<Complex<R>>, SolveError> {
        gemmstone_matrix::solve::solve_vec(self, rhs)
    }

    /// Solve `op(A) * x = rhs` for a single vector, allocating the output vector.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions mismatch, factors are invalid, `rhs` is non-finite, or
    /// triangular substitution overflows.
    pub fn solve_vec_trans(
        &self,
        rhs: VectorView<'_, Complex<R>>,
        mode: ConjTrans,
    ) -> Result<Col<Complex<R>>, SolveError> {
        gemmstone_matrix::solve::solve_vec_trans(self, mode, rhs)
    }

    /// Solve `op(A) * X = rhs` in place with checked scratch and **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidFactorization`] if
    /// factors are invalid, [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::InsufficientScratch`] if fixed scratch is too small,
    /// [`SolveError::NonFinite`] if `rhs` contains non-finite values, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, Complex<R>>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_with_scratch(rhs, mode, exec, scratch.into())
    }

    /// Solve `op(A) * x = rhs` in place for a single vector with checked scratch and **zero heap
    /// allocations**.
    ///
    /// # Errors
    ///
    /// Returns the same error variants as [`Self::solve_in_place`].
    pub fn solve_vec_in_place<'s>(
        &self,
        rhs: VectorViewMut<'_, Complex<R>>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_vec_with_scratch(rhs, mode, exec, scratch.into())
    }

    fn solve_direct_in_place(
        &self,
        mut rhs: MatrixViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.dim();
        let nrhs = rhs.ncols();

        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        let perm = self.symbolic.perm();
        let l_ptrs = self.symbolic.l_col_ptrs();
        let l_rows = self.symbolic.l_row_indices();
        let blk = nrhs.min(16);

        if blk > 1 && stack.can_hold(StackReq::new_aligned::<Complex<R>>(n * blk, LANE_ALIGN)) {
            let (mut work, _) =
                stack.make_aligned_with::<Complex<R>>(n * blk, LANE_ALIGN, |_| Complex::<R>::ZERO);

            for col0 in (0..nrhs).step_by(blk) {
                exec.check_cancelled()?;
                let bcols = blk.min(nrhs - col0);

                for (k, &orig) in perm.iter().enumerate() {
                    let dst = &mut work[k * bcols..(k + 1) * bcols];

                    for c in 0..bcols {
                        dst[c] = rhs[(orig, col0 + c)];
                    }
                }

                // 1. Forward solve `L * Y = P * B`.
                for j in 0..n {
                    if j.is_multiple_of(128) {
                        exec.check_cancelled()?;
                    }

                    let (head, tail) = work.split_at_mut((j + 1) * bcols);
                    let row_j = &mut head[j * bcols..(j + 1) * bcols];
                    let dj = self.l_diag[j];
                    let inv_dj = self.l_inv_diag[j];

                    for v in row_j.iter_mut() {
                        *v = div_complex_cached(*v, dj, inv_dj)?;
                    }

                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        let neg_lij = -self.l_values[pos];
                        let off = (i - (j + 1)) * bcols;
                        let row_i = &mut tail[off..off + bcols];

                        for (dst, &yj) in row_i.iter_mut().zip(row_j.iter()) {
                            *dst = Arithmetic::mul_add(neg_lij, yj, *dst);
                        }
                    }
                }

                // 2. Unconjugated backward solve `Lᵀ * Z = Y`.
                for j in (0..n).rev() {
                    if j.is_multiple_of(128) {
                        exec.check_cancelled()?;
                    }

                    let (head, tail) = work.split_at_mut((j + 1) * bcols);
                    let row_j = &mut head[j * bcols..(j + 1) * bcols];

                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        let neg_lij = -self.l_values[pos];
                        let off = (i - (j + 1)) * bcols;
                        let row_i = &tail[off..off + bcols];

                        for (dst, &zi) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = Arithmetic::mul_add(neg_lij, zi, *dst);
                        }
                    }

                    let dj = self.l_diag[j];
                    let inv_dj = self.l_inv_diag[j];

                    for v in row_j.iter_mut() {
                        *v = div_complex_cached(*v, dj, inv_dj)?;
                    }
                }

                for (k, &orig) in perm.iter().enumerate() {
                    let src = &work[k * bcols..(k + 1) * bcols];

                    for c in 0..bcols {
                        rhs[(orig, col0 + c)] = src[c];
                    }
                }
            }

            return Ok(());
        }

        let (mut work, _) =
            stack.make_aligned_with::<Complex<R>>(n, LANE_ALIGN, |_| Complex::<R>::ZERO);

        for col in 0..nrhs {
            exec.check_cancelled()?;

            for (k, &orig) in perm.iter().enumerate() {
                work[k] = rhs[(orig, col)];
            }

            // 1. Forward solve `L * y = P * b`.
            for j in 0..n {
                if j.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }

                let yj = div_complex_cached(work[j], self.l_diag[j], self.l_inv_diag[j])?;
                work[j] = yj;

                if yj != Complex::<R>::ZERO {
                    let neg_yj = -yj;

                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        work[i] = Arithmetic::mul_add(self.l_values[pos], neg_yj, work[i]);
                    }
                }
            }

            // 2. Unconjugated backward solve `Lᵀ * z = y`.
            for j in (0..n).rev() {
                if j.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }

                let mut sum = work[j];

                for pos in l_ptrs[j]..l_ptrs[j + 1] {
                    let i = l_rows[pos].to_usize();
                    sum = Arithmetic::mul_add(-self.l_values[pos], work[i], sum);
                }

                work[j] = div_complex_cached(sum, self.l_diag[j], self.l_inv_diag[j])?;
            }

            for (k, &orig) in perm.iter().enumerate() {
                rhs[(orig, col)] = work[k];
            }
        }

        Ok(())
    }
}

impl<R: KernelReal, I: SparseIndex> Factorization<Complex<R>> for SparseComplexSymmetricLlt<R, I> {
    #[inline]
    fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    fn solve_scratch_req(&self, nrhs: usize, _exec: Executor<'_>) -> StackReq {
        Self::solve_scratch_req(&self.symbolic, nrhs)
    }

    fn solve_with_scratch(
        &self,
        mut rhs: MatrixViewMut<'_, Complex<R>>,
        mode: ConjTrans,
        exec: Executor<'_>,
        mut scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if !self.valid {
            return Err(SolveError::InvalidFactorization);
        }

        let n = self.dim();
        let nrhs = rhs.ncols();

        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: rhs.shape(),
            });
        }

        for col in 0..nrhs {
            for row in 0..n {
                if !rhs[(row, col)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        let stack = scratch.try_as_stack(Self::solve_scratch_req(&self.symbolic, nrhs))?;

        match mode {
            ConjTrans::NoTrans | ConjTrans::Trans => self.solve_direct_in_place(rhs, exec, stack),
            ConjTrans::ConjTrans => {
                for col in 0..nrhs {
                    for row in 0..n {
                        rhs[(row, col)] = rhs[(row, col)].conj();
                    }
                }

                self.solve_direct_in_place(rhs.reborrow(), exec, stack)?;

                for col in 0..nrhs {
                    for row in 0..n {
                        rhs[(row, col)] = rhs[(row, col)].conj();
                    }
                }

                Ok(())
            }
        }
    }
}

impl<R: KernelReal, I: SparseIndex> Preconditioner<Complex<R>> for SparseComplexSymmetricLlt<R, I> {
    #[inline]
    fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        Self::solve_scratch_req(&self.symbolic, 1)
    }

    fn apply_block_scratch_req(
        &self,
        _trans: ConjTrans,
        nrhs: usize,
        _exec: Executor<'_>,
    ) -> StackReq {
        Self::solve_scratch_req(&self.symbolic, nrhs)
    }

    fn apply(
        &self,
        r: VectorView<'_, Complex<R>>,
        z: VectorViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, Complex<R>>,
        z: VectorViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_block(trans, r.as_matrix(), z.into_matrix(), exec, stack)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        r: MatrixView<'_, Complex<R>>,
        mut z: MatrixViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let expected = (self.dim(), r.ncols());

        if r.shape() != expected || z.shape() != expected {
            return Err(SolveError::DimensionMismatch {
                expected,
                actual: z.shape(),
            });
        }

        z.copy_from(r)?;
        self.solve_with_scratch(z, trans, exec, Scratch::Fixed(stack))
    }
}

/// Reusable workspace for [`SparseComplexSymmetricLlt`] frequency-sweep factorizations.
#[derive(Clone, Debug)]
pub struct SparseComplexSymmetricLltWorkspace<R: KernelReal, I: SparseIndex = usize> {
    symbolic: SymbolicComplexSymmetric<I>,
    storage: Option<SparseComplexSymmetricLlt<R, I>>,
}

impl<R: KernelReal, I: SparseIndex> SparseComplexSymmetricLltWorkspace<R, I> {
    /// Create a reusable workspace from an existing [`SymbolicComplexSymmetric`] analysis.
    pub fn new(symbolic: &SymbolicComplexSymmetric<I>) -> Self {
        Self {
            symbolic: symbolic.clone(),
            storage: None,
        }
    }

    /// Borrow the underlying symbolic analysis.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicComplexSymmetric<I> {
        &self.symbolic
    }

    /// Scratch requirement for factoring or refactoring.
    #[inline]
    pub fn factor_scratch_req(&self) -> StackReq {
        SparseComplexSymmetricLlt::<R, I>::factor_scratch_req(&self.symbolic)
    }

    /// Borrow the current valid factor, if available.
    #[inline]
    pub fn current(&self) -> Option<&SparseComplexSymmetricLlt<R, I>> {
        self.storage.as_ref().filter(|f| f.valid)
    }

    /// Factor or refactor `mat` in place, reusing factor storage across frequency points with
    /// **zero warm-loop heap allocations**.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`SparseComplexSymmetricLlt::factor`] or
    /// [`SparseComplexSymmetricLlt::refactor`].
    pub fn factor<'a, 'c>(
        &'a mut self,
        mat: CompressedView<'_, Complex<R>, I>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<&'a SparseComplexSymmetricLlt<R, I>, SolveError> {
        let ExecContext { exec, scratch } = ctx.into();

        match &mut self.storage {
            Some(existing) => {
                existing.refactor(mat, &self.symbolic, exec, scratch)?;
                Ok(existing)
            }
            slot @ None => {
                let built = SparseComplexSymmetricLlt::factor(mat, &self.symbolic, exec, scratch)?;
                Ok(slot.insert(built))
            }
        }
    }
}

impl<R: KernelReal, I: SparseIndex> DirectWorkspace for SparseComplexSymmetricLltWorkspace<R, I> {
    type Scalar = Complex<R>;
    type Input<'a> = CompressedView<'a, Complex<R>, I>;
    type Factor = SparseComplexSymmetricLlt<R, I>;

    fn factor_with_context(
        &mut self,
        input: CompressedView<'_, Complex<R>, I>,
        ctx: ExecContext<'_>,
    ) -> Result<&Self::Factor, SolveError> {
        self.factor(input, ctx)
    }

    fn current_factor(&self) -> Option<&Self::Factor> {
        self.current()
    }
}

fn validate_llt_input<R: KernelReal, I: SparseIndex>(
    mat: CompressedView<'_, Complex<R>, I>,
    symbolic: &SymbolicComplexSymmetric<I>,
) -> Result<(), SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    if mat.nrows() != symbolic.dim() {
        return Err(SolveError::DimensionMismatch {
            expected: (symbolic.dim(), symbolic.dim()),
            actual: mat.shape(),
        });
    }

    if mat.major() != symbolic.major
        || mat.nnz() != symbolic.nnz
        || mat.pattern_hash() != symbolic.pattern.pattern_hash()
    {
        return Err(SolveError::SymbolicMismatch);
    }

    let vals = mat.values();
    let tol = R::EPSILON * R::from_f64(64.0);

    for &(i0, i1) in symbolic.mirrors.iter() {
        let v0 = vals[i0];
        let v1 = vals[i1];

        if !v0.is_finite() || !v1.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if v0 != v1 {
            let diff = (v0 - v1).abs();
            let scale = v0.abs().max(v1.abs());

            if !diff.is_finite() || diff > tol * scale {
                return Err(SolveError::NotHermitian);
            }
        }
    }

    Ok(())
}
