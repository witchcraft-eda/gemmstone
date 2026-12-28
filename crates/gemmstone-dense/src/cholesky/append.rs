use super::{Cholesky, copy_triangle_into, dot_conj_left_slice, vec_norm_sq};
use crate::{ConjTrans, Diag, Mat, OpSide, Side, SolveError};
use alloc::vec::Vec;
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelScalar, Magnitude, MatrixView, One, Scratch,
    ShapeError, VectorView, Zero, div_entry_scale,
};
use gemmstone_kernels::{Accum, HerkTrans, herk, herk_scratch_req, trsm, trsm_scratch_req};

impl<T: KernelScalar> Cholesky<T> {
    /// Augment the factorized `n × n` Hermitian positive-definite matrix `A₁₁` in place to the
    /// `(n + k) × (n + k)` Hermitian matrix `[[A₁₁, A₂₁ᴴ], [A₂₁, A₂₂]]` in `O(k n² + k³)` time.
    ///
    /// `cross` has shape `k × n` (`A₂₁`), and `diag_block` has shape `k × k` (`A₂₂`, reading only
    /// the triangle matching [`Self::side`]).
    ///
    /// This operation is strictly atomic: if validation, Schur factorization, or buffer growth
    /// fails, `self` is left completely unchanged.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `diag_block` is non-square, `cross` does not have shape `(k, n)`,
    /// `n + k` overflows, any referenced entry is non-finite, a diagonal entry of `diag_block` is
    /// non-Hermitian, the augmented matrix is not positive definite (with pivot offset `n + i`),
    /// allocation fails, or execution is cancelled.
    pub fn append_rows_in_place(
        &mut self,
        cross: MatrixView<'_, T>,
        diag_block: MatrixView<'_, T>,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if diag_block.nrows() != diag_block.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = self.dim;
        let k = diag_block.nrows();

        if cross.shape() != (k, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (k, n),
                actual: cross.shape(),
            });
        }

        if k == 0 {
            return Ok(());
        }

        let new_dim = n
            .checked_add(k)
            .ok_or(ShapeError::DimensionOverflow { rows: n, cols: k })?;

        if k == 1 {
            let row = cross.row(0)?;
            return self.append_row_in_place(row, diag_block[(0, 0)], exec);
        }

        if n == 0 {
            let mut s = copy_diag_triangle_validated(diag_block, self.side, k, 0)?;
            let req = Self::factor_scratch_req(k, exec);
            let mut buf = crate::owned::scratch();
            let mut scratch = Scratch::Growable(&mut buf);
            let stack = scratch.try_as_stack(req)?;

            Self::factor_in_place(s.view_mut(), self.side, exec, stack)?;

            self.factors = s;
            self.dim = k;

            return Ok(());
        }

        let (border, schur_factor) =
            compute_append_block(self.factors(), self.side, cross, diag_block, exec)?;

        self.ensure_capacity_for_append(new_dim)?;
        self.write_appended_block(n, k, border.view(), schur_factor.view());
        self.dim = new_dim;

        Ok(())
    }

    /// Return a new [`Cholesky<T>`] factorizing the augmented `(n + k) × (n + k)` Hermitian matrix
    /// `[[A₁₁, A₂₁ᴴ], [A₂₁, A₂₂]]` in `O(k n² + k³)` time without modifying `self`.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::append_rows_in_place`].
    pub fn append_rows(
        &self,
        cross: MatrixView<'_, T>,
        diag_block: MatrixView<'_, T>,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;

        if diag_block.nrows() != diag_block.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = self.dim;
        let k = diag_block.nrows();

        if cross.shape() != (k, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (k, n),
                actual: cross.shape(),
            });
        }

        if k == 0 {
            let mut out = Mat::<T>::try_zeros(n, n)?;
            copy_triangle_into(self.factors(), out.view_mut(), self.side, n);

            return Ok(Self {
                factors: out,
                dim: n,
                side: self.side,
            });
        }

        let new_dim = n
            .checked_add(k)
            .ok_or(ShapeError::DimensionOverflow { rows: n, cols: k })?;

        if n == 0 {
            let mut s = copy_diag_triangle_validated(diag_block, self.side, k, 0)?;
            let req = Self::factor_scratch_req(k, exec);
            let mut buf = crate::owned::scratch();
            let mut scratch = Scratch::Growable(&mut buf);
            let stack = scratch.try_as_stack(req)?;

            Self::factor_in_place(s.view_mut(), self.side, exec, stack)?;

            return Ok(Self {
                factors: s,
                dim: k,
                side: self.side,
            });
        }

        if k == 1 {
            let row = cross.row(0)?;
            let (border, root) =
                compute_append_1(self.factors(), self.side, row, diag_block[(0, 0)], exec)?;

            let mut out = Mat::<T>::try_zeros(new_dim, new_dim)?;
            copy_triangle_into(self.factors(), out.view_mut(), self.side, n);

            let mut chol = Self {
                factors: out,
                dim: n,
                side: self.side,
            };
            chol.write_appended_row(n, &border, root);
            chol.dim = new_dim;

            return Ok(chol);
        }

        let (border, schur_factor) =
            compute_append_block(self.factors(), self.side, cross, diag_block, exec)?;

        let mut out = Mat::<T>::try_zeros(new_dim, new_dim)?;
        copy_triangle_into(self.factors(), out.view_mut(), self.side, n);

        let mut chol = Self {
            factors: out,
            dim: n,
            side: self.side,
        };
        chol.write_appended_block(n, k, border.view(), schur_factor.view());
        chol.dim = new_dim;

        Ok(chol)
    }

    /// Convenience specialization of [`Self::append_rows_in_place`] appending a single row/column
    /// `(cross_row, diag)` in `O(n²)` time.
    ///
    /// `cross_row` has length `n` (the new bottom row `A₂₁`), and `diag` is the new `(n, n)`
    /// diagonal scalar `A₂₂`.
    ///
    /// This operation is strictly atomic: on any error `self` is left untouched.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `cross_row.len() != self.nrows()`, `n + 1` overflows, any entry
    /// is non-finite, `diag` is non-Hermitian, the augmented matrix is not positive definite,
    /// allocation fails, or execution is cancelled.
    pub fn append_row_in_place(
        &mut self,
        cross_row: VectorView<'_, T>,
        diag: T,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = self.dim;

        if cross_row.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (cross_row.len(), 1),
            });
        }

        let new_dim = n
            .checked_add(1)
            .ok_or(ShapeError::DimensionOverflow { rows: n, cols: 1 })?;

        let (border, root) = compute_append_1(self.factors(), self.side, cross_row, diag, exec)?;

        self.ensure_capacity_for_append(new_dim)?;
        self.write_appended_row(n, &border, root);
        self.dim = new_dim;

        Ok(())
    }

    fn ensure_capacity_for_append(&mut self, new_dim: usize) -> Result<(), SolveError> {
        if new_dim <= self.factors.nrows() && new_dim <= self.factors.ncols() {
            return Ok(());
        }

        let old_cap = self.factors.nrows();
        let growth = (old_cap / 16).clamp(16, 64);
        let new_cap = old_cap
            .checked_add(growth)
            .map_or(new_dim, |cap| cap.max(new_dim));

        let mut grown = Mat::<T>::try_zeros(new_cap, new_cap)?;
        copy_triangle_into(self.factors(), grown.view_mut(), self.side, self.dim);
        self.factors = grown;

        Ok(())
    }

    fn write_appended_row(&mut self, n: usize, border: &[T], root: T::Real) {
        match self.side {
            Side::Lower => {
                for (j, &val) in border.iter().enumerate() {
                    self.factors[(n, j)] = val;
                    self.factors[(j, n)] = T::ZERO;
                }

                self.factors[(n, n)] = T::from_real(root);
            }
            Side::Upper => {
                for (j, &val) in border.iter().enumerate() {
                    self.factors[(j, n)] = val;
                    self.factors[(n, j)] = T::ZERO;
                }

                self.factors[(n, n)] = T::from_real(root);
            }
        }
    }

    fn write_appended_block(
        &mut self,
        n: usize,
        k: usize,
        border: MatrixView<'_, T>,
        schur_factor: MatrixView<'_, T>,
    ) {
        match self.side {
            Side::Lower => {
                for j in 0..n {
                    for i in 0..k {
                        self.factors[(n + i, j)] = border[(i, j)];
                        self.factors[(j, n + i)] = T::ZERO;
                    }
                }

                for j in 0..k {
                    for i in 0..k {
                        self.factors[(n + i, n + j)] = if i >= j {
                            schur_factor[(i, j)]
                        } else {
                            T::ZERO
                        };
                    }
                }
            }
            Side::Upper => {
                for i in 0..k {
                    for j in 0..n {
                        self.factors[(j, n + i)] = border[(j, i)];
                        self.factors[(n + i, j)] = T::ZERO;
                    }
                }

                for j in 0..k {
                    for i in 0..k {
                        self.factors[(n + i, n + j)] = if i <= j {
                            schur_factor[(i, j)]
                        } else {
                            T::ZERO
                        };
                    }
                }
            }
        }
    }
}

#[inline]
fn validate_spd_diag<T: KernelScalar>(
    diag: T,
    n: usize,
    pivot: usize,
) -> Result<T::Real, SolveError> {
    if !diag.is_finite() {
        return Err(SolveError::NonFinite);
    }

    let re = diag.real();

    if re <= T::Real::ZERO {
        return Err(SolveError::not_positive_definite(pivot));
    }

    let imag_tol = T::Real::EPSILON
        * re
        * T::Real::from_usize(n.max(1).saturating_mul(16)).unwrap_or(T::Real::ONE);

    if diag.imag().abs() > imag_tol {
        return Err(SolveError::NotHermitian);
    }

    let root = re.sqrt();

    if !root.is_finite() || root == T::Real::ZERO {
        return Err(SolveError::not_positive_definite(pivot));
    }

    Ok(root)
}

fn copy_diag_triangle_validated<T: KernelScalar>(
    diag_block: MatrixView<'_, T>,
    side: Side,
    total_dim: usize,
    pivot_offset: usize,
) -> Result<Mat<T>, SolveError> {
    let k = diag_block.nrows();
    let mut out = Mat::<T>::try_zeros(k, k)?;

    // Check finiteness of the entire referenced triangle before checking positivity or Hermiticity.
    match side {
        Side::Lower => {
            for j in 0..k {
                for i in j..k {
                    let v = diag_block[(i, j)];

                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    out[(i, j)] = v;
                }
            }
        }
        Side::Upper => {
            for j in 0..k {
                for i in 0..=j {
                    let v = diag_block[(i, j)];

                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    out[(i, j)] = v;
                }
            }
        }
    }

    for i in 0..k {
        let _ = validate_spd_diag(out[(i, i)], total_dim, pivot_offset + i)?;
    }

    Ok(out)
}

fn solve_lower_vec<T: KernelScalar>(l: MatrixView<'_, T>, x: &mut [T]) -> Result<(), SolveError> {
    let n = x.len();

    if l.layout().row_stride() == 1 {
        for j in 0..n {
            let col = l.column(j)?.as_slice().expect("unit row stride");
            let ljj = col[j].real();
            let xj = div_entry_scale(x[j], ljj)?;
            x[j] = xj;

            if xj == T::ZERO {
                continue;
            }

            let neg_xj = -xj;
            let _ =
                gemmstone_kernels::panel::axpy_contiguous(neg_xj, &col[j + 1..n], &mut x[j + 1..n]);
        }
    } else {
        for j in 0..n {
            let ljj = l[(j, j)].real();
            let xj = div_entry_scale(x[j], ljj)?;
            x[j] = xj;

            if xj == T::ZERO {
                continue;
            }

            let neg_xj = -xj;

            for i in (j + 1)..n {
                x[i] = Arithmetic::mul_add(neg_xj, l[(i, j)], x[i]);
            }
        }
    }

    Ok(())
}

fn solve_upper_conj_trans_vec<T: KernelScalar>(
    u: MatrixView<'_, T>,
    x: &mut [T],
) -> Result<(), SolveError> {
    let n = x.len();

    if u.layout().row_stride() == 1 {
        for j in 0..n {
            let col = u.column(j)?.as_slice().expect("unit row stride");
            let sum = dot_conj_left_slice(&col[..j], &x[..j]);

            let rhs = x[j] - sum;
            let ujj = col[j].real();
            x[j] = div_entry_scale(rhs, ujj)?;
        }
    } else {
        for j in 0..n {
            let mut sum = T::ZERO;

            for i in 0..j {
                sum = Arithmetic::mul_add(u[(i, j)].conj(), x[i], sum);
            }

            let rhs = x[j] - sum;
            let ujj = u[(j, j)].real();
            x[j] = div_entry_scale(rhs, ujj)?;
        }
    }

    Ok(())
}

fn compute_append_1<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    side: Side,
    cross_row: VectorView<'_, T>,
    diag: T,
    exec: Executor<'_>,
) -> Result<(Vec<T>, T::Real), SolveError> {
    exec.check_cancelled()?;

    let n = factors.nrows();

    if !diag.is_finite() {
        return Err(SolveError::NonFinite);
    }

    for j in 0..n {
        if !cross_row[j].is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    let diag_root = validate_spd_diag(diag, n + 1, n)?;

    if n == 0 {
        return Ok((Vec::new(), diag_root));
    }

    let mut work = Vec::new();
    crate::owned::reserve(&mut work, n)?;

    for j in 0..n {
        work.push(cross_row[j].conj());
    }

    match side {
        Side::Lower => solve_lower_vec(factors, &mut work)?,
        Side::Upper => solve_upper_conj_trans_vec(factors, &mut work)?,
    }

    let norm_sq = vec_norm_sq(&work);
    let schur = diag.real() - norm_sq;

    if schur.is_nan() {
        return Err(SolveError::NonFinite);
    }

    if schur <= T::Real::ZERO {
        return Err(SolveError::not_positive_definite(n));
    }

    let root = schur.sqrt();

    if !root.is_finite() || root == T::Real::ZERO {
        return Err(SolveError::not_positive_definite(n));
    }

    if side == Side::Lower {
        for v in &mut work {
            *v = v.conj();
        }
    }

    Ok((work, root))
}

fn compute_append_block<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    side: Side,
    cross: MatrixView<'_, T>,
    diag_block: MatrixView<'_, T>,
    exec: Executor<'_>,
) -> Result<(Mat<T>, Mat<T>), SolveError> {
    exec.check_cancelled()?;

    let n = factors.nrows();
    let k = diag_block.nrows();

    for j in 0..n {
        for i in 0..k {
            if !cross[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    let mut s = copy_diag_triangle_validated(diag_block, side, n + k, n)?;

    match side {
        Side::Lower => {
            let mut l21 = Mat::<T>::try_from_view(cross)?;
            let req = trsm_scratch_req::<T>(OpSide::Right, k, n, exec)
                .or(herk_scratch_req::<T>(k, n, exec))
                .or(Cholesky::<T>::factor_scratch_req(k, exec));
            let mut buf = crate::owned::scratch();
            let mut scratch = Scratch::Growable(&mut buf);
            let stack = scratch.try_as_stack(req)?;

            trsm(
                OpSide::Right,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                factors,
                l21.view_mut(),
                exec,
                stack,
            )?;

            herk(
                Side::Lower,
                HerkTrans::NoTrans,
                l21.view(),
                s.view_mut(),
                Accum::Add,
                -T::Real::ONE,
                exec,
                stack,
            )?;

            Cholesky::factor_in_place(s.view_mut(), Side::Lower, exec, &mut *stack)
                .map_err(|e| e.map_pivot(|i| n + i))?;

            Ok((l21, s))
        }
        Side::Upper => {
            let mut u12 = Mat::<T>::try_from_fn(n, k, |j, i| cross[(i, j)].conj())?;
            let req = trsm_scratch_req::<T>(OpSide::Left, n, k, exec)
                .or(herk_scratch_req::<T>(k, n, exec))
                .or(Cholesky::<T>::factor_scratch_req(k, exec));
            let mut buf = crate::owned::scratch();
            let mut scratch = Scratch::Growable(&mut buf);
            let stack = scratch.try_as_stack(req)?;

            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                factors,
                u12.view_mut(),
                exec,
                stack,
            )?;

            herk(
                Side::Upper,
                HerkTrans::ConjTrans,
                u12.view(),
                s.view_mut(),
                Accum::Add,
                -T::Real::ONE,
                exec,
                stack,
            )?;

            Cholesky::factor_in_place(s.view_mut(), Side::Upper, exec, &mut *stack)
                .map_err(|e| e.map_pivot(|i| n + i))?;

            Ok((u12, s))
        }
    }
}
