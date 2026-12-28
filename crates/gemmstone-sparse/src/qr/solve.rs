//! Single-RHS and multi-RHS least-squares triangular solves for [`SparseQr`].

use crate::SolveError;
use gemmstone_core::{
    Arithmetic, Float, KernelScalar, MatrixView, MatrixViewMut, MemBuffer, NumericError, StackReq,
    Zero, checked_div_field,
};
use gemmstone_matrix::Mat;

use super::householder::{
    QR_FRONT_BLOCK, QR_WY_MIN_PANEL, QR_WY_MIN_ROWS, apply_packed_reflectors_to_col,
    apply_packed_wy_left_col_major,
};
use super::{NONE, SparseQr};

impl<T: KernelScalar> SparseQr<T> {
    /// Solve `min_x ||A x - rhs||_2`, returning the least-squares solution vector `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`] if the factor is
    /// rank-deficient, [`SolveError::DimensionMismatch`] if `rhs.len() != self.nrows()`,
    /// [`SolveError::NonFinite`] if `rhs` contains a non-finite entry, [`SolveError::OutOfRange`]
    /// on numerical overflow/underflow, or [`SolveError::singular`] if a zero diagonal is hit.
    pub fn solve(&self, rhs: &[T]) -> Result<Vec<T>, SolveError> {
        let mut x = vec![T::ZERO; self.cols];
        self.solve_into(rhs, &mut x)?;
        Ok(x)
    }

    /// Solve `min_x ||A x - rhs||_2` into caller storage `x`, returning the optimal residual
    /// Euclidean 2-norm `||A x - rhs||_2`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`] if the factor is
    /// rank-deficient, [`SolveError::DimensionMismatch`] if `rhs.len() != self.nrows()` or
    /// `x.len() != self.ncols()`, [`SolveError::NonFinite`] if `rhs` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if back-substitution or residual norm computation overflows or
    /// underflows out of representable range, or [`SolveError::singular`] if a zero diagonal entry
    /// is encountered in `R`.
    pub fn solve_into(&self, rhs: &[T], x: &mut [T]) -> Result<T::Real, SolveError> {
        if !self.is_full_rank() {
            return Err(SolveError::rank_deficient(self.rank, self.cols));
        }

        if rhs.len() != self.rows {
            return Err(SolveError::DimensionMismatch {
                expected: (self.rows, 1),
                actual: (rhs.len(), 1),
            });
        }

        if x.len() != self.cols {
            return Err(SolveError::DimensionMismatch {
                expected: (self.cols, 1),
                actual: (x.len(), 1),
            });
        }

        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(NumericError::NonFinite.into());
        }

        x.fill(T::ZERO);
        let mut norm = T::Real::ZERO;

        // 1. Apply stored frontal Householder reflectors Q^H to `rhs` without forming dense `Q`.
        let num_fronts = self.front_metas.len();
        let mut front_rhs: Vec<T> = Vec::new();
        let mut contrib_rhs: Vec<T> = Vec::new();
        let mut contrib_off: Vec<usize> = vec![0usize; num_fronts];

        for (f, meta) in self.front_metas.iter().enumerate() {
            if meta.m_c == 0 {
                continue;
            }

            front_rhs.clear();
            front_rhs.resize(meta.m_c, T::ZERO);

            let n_orig = meta.orig_row_end - meta.orig_row_start;

            for (local_r, &orig_row) in self.front_orig_rows[meta.orig_row_start..meta.orig_row_end]
                .iter()
                .enumerate()
            {
                front_rhs[local_r] = rhs[orig_row];
            }

            let mut row_off = n_orig;

            for &child in &self.front_children[meta.child_ptr..meta.child_end] {
                let cr = self.front_metas[child].contrib_rows;

                if cr == 0 {
                    continue;
                }

                let off = contrib_off[child];
                front_rhs[row_off..row_off + cr].copy_from_slice(&contrib_rhs[off..off + cr]);
                row_off += cr;
            }

            if meta.num_reflectors > 0 {
                apply_packed_reflectors_to_col(
                    &self.v_data[meta.v_start..],
                    &self.tau[meta.tau_start..meta.tau_start + meta.num_reflectors],
                    meta.m_c,
                    &mut front_rhs,
                )?;
            }

            for k in 0..meta.pivot_cols {
                let ord_c = meta.col_start + k;
                let pr = self.pivot_rows[ord_c];

                if pr != NONE {
                    x[ord_c] = front_rhs[pr];
                }
            }

            let contrib_end = meta.r_piv_end + meta.contrib_rows;

            if meta.contrib_rows > 0 {
                contrib_off[f] = contrib_rhs.len();
                contrib_rhs.extend_from_slice(&front_rhs[meta.r_piv_end..contrib_end]);
            }

            for &res_entry in &front_rhs[contrib_end..meta.m_c] {
                norm = norm.hypot(res_entry.abs());
            }
        }

        // 2. Include untouched (empty-in-A) rows in the residual Euclidean norm.
        let mut active_pos = 0usize;
        let num_active = self.sorted_active_rows.len();

        for (i, &value) in rhs.iter().enumerate() {
            if active_pos < num_active && self.sorted_active_rows[active_pos] == i {
                active_pos += 1;
                continue;
            }

            norm = norm.hypot(value.abs());
        }

        // 3. Back-substitute flat CSR `R * y = c_1` in place in `x`.
        for i in (0..self.cols).rev() {
            let start = self.r_ptrs[i];
            let end = self.r_ptrs[i + 1];

            if start == end || self.r_cols[start] != i {
                return Err(SolveError::singular(self.col_perm[i]));
            }

            let diag = self.r_vals[start];
            let mut v = x[i];

            for p in (start + 1)..end {
                v = Arithmetic::mul_add(-self.r_vals[p], x[self.r_cols[p]], v);
            }

            x[i] = checked_div_field(v, diag)?;
        }

        // 4. Unpermute `x` from COLAMD order back into original column order in place.
        for &(a, b) in &self.unperm_swaps {
            x.swap(a, b);
        }

        if !norm.is_finite() {
            return Err(NumericError::OutOfRange.into());
        }

        Ok(norm)
    }

    /// Solve the multi-RHS least-squares problem `min_X ||A X - rhs||_F`, returning a newly
    /// allocated column-major [`Mat<T>`] of shape `(self.ncols(), rhs.ncols())`.
    ///
    /// Uses Compact-WY Level-3 BLAS updates (`gemm_conj`) to apply frontal Householder blocks
    /// across multiple right-hand sides simultaneously without forming dense `Q`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`] if the factor is
    /// rank-deficient, [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`SolveError::NonFinite`] if `rhs` contains a non-finite entry, [`SolveError::OutOfRange`]
    /// on numerical overflow/underflow, [`SolveError::singular`] if a zero diagonal is hit, or
    /// [`SolveError::Shape`] if allocating the output matrix fails.
    pub fn solve_multi_rhs(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        if !self.is_full_rank() {
            return Err(SolveError::rank_deficient(self.rank, self.cols));
        }

        let nrhs = rhs.ncols();

        if rhs.nrows() != self.rows {
            return Err(SolveError::DimensionMismatch {
                expected: (self.rows, nrhs),
                actual: rhs.shape(),
            });
        }

        let mut x = Mat::<T>::try_zeros(self.cols, nrhs)?;
        self.solve_multi_rhs_into(rhs, x.view_mut())?;
        Ok(x)
    }

    /// Solve the multi-RHS least-squares problem `min_X ||A X - rhs||_F` into caller matrix `x`
    /// of shape `(self.ncols(), rhs.ncols())`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`] if the factor is
    /// rank-deficient, [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()` or
    /// `x.shape() != (self.ncols(), rhs.ncols())`, [`SolveError::NonFinite`] if `rhs` contains a
    /// non-finite entry, [`SolveError::OutOfRange`] on numerical overflow/underflow, or
    /// [`SolveError::singular`] if a zero diagonal is hit.
    pub fn solve_multi_rhs_into(
        &self,
        rhs: MatrixView<'_, T>,
        mut x: MatrixViewMut<'_, T>,
    ) -> Result<(), SolveError> {
        if !self.is_full_rank() {
            return Err(SolveError::rank_deficient(self.rank, self.cols));
        }

        let nrhs = rhs.ncols();

        if rhs.nrows() != self.rows {
            return Err(SolveError::DimensionMismatch {
                expected: (self.rows, nrhs),
                actual: rhs.shape(),
            });
        }

        if x.shape() != (self.cols, nrhs) {
            return Err(SolveError::DimensionMismatch {
                expected: (self.cols, nrhs),
                actual: x.shape(),
            });
        }

        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(NumericError::NonFinite.into());
        }

        if nrhs == 0 || self.cols == 0 {
            return Ok(());
        }

        let n = self.cols;
        let num_fronts = self.front_metas.len();
        let mut x_work = vec![T::ZERO; n * nrhs];
        let mut front_rhs: Vec<T> = Vec::new();
        let mut contrib_rhs: Vec<T> = Vec::new();
        let mut contrib_off: Vec<usize> = vec![0usize; num_fronts];

        let mut wy_t: Vec<T> = Vec::new();
        let mut wy_y: Vec<T> = Vec::new();
        let mut wy_w: Vec<T> = Vec::new();
        let mut wy_w2: Vec<T> = Vec::new();
        let mut gemm_scratch = MemBuffer::new(StackReq::EMPTY);

        // 1. Apply Q^H to all `nrhs` right-hand sides front-by-front.
        for (f, meta) in self.front_metas.iter().enumerate() {
            if meta.m_c == 0 {
                continue;
            }

            let m_c = meta.m_c;
            front_rhs.clear();
            front_rhs.resize(m_c * nrhs, T::ZERO);

            let n_orig = meta.orig_row_end - meta.orig_row_start;

            for col in 0..nrhs {
                let dst_col = &mut front_rhs[col * m_c..(col + 1) * m_c];

                for (local_r, &orig_row) in self.front_orig_rows
                    [meta.orig_row_start..meta.orig_row_end]
                    .iter()
                    .enumerate()
                {
                    dst_col[local_r] = rhs[(orig_row, col)];
                }

                let mut row_off = n_orig;

                for &child in &self.front_children[meta.child_ptr..meta.child_end] {
                    let cr = self.front_metas[child].contrib_rows;

                    if cr == 0 {
                        continue;
                    }

                    let off = contrib_off[child] + col * cr;
                    dst_col[row_off..row_off + cr].copy_from_slice(&contrib_rhs[off..off + cr]);
                    row_off += cr;
                }
            }

            if meta.num_reflectors > 0 {
                let use_wy = meta.num_reflectors >= QR_WY_MIN_PANEL
                    && nrhs >= QR_WY_MIN_PANEL
                    && m_c >= QR_WY_MIN_ROWS;

                if use_wy {
                    let mut v_off = meta.v_start;
                    let mut k0 = 0usize;

                    while k0 < meta.num_reflectors {
                        let kb = QR_FRONT_BLOCK.min(meta.num_reflectors - k0);
                        let rem_m = m_c - k0;

                        if kb >= QR_WY_MIN_PANEL && rem_m >= QR_WY_MIN_ROWS {
                            apply_packed_wy_left_col_major(
                                &self.v_data[v_off..],
                                &self.tau[meta.tau_start + k0..meta.tau_start + k0 + kb],
                                rem_m,
                                &mut front_rhs,
                                m_c,
                                nrhs,
                                k0,
                                0,
                                nrhs,
                                &mut wy_t,
                                &mut wy_y,
                                &mut wy_w,
                                &mut wy_w2,
                                &mut gemm_scratch,
                            )?;
                        } else {
                            for col in 0..nrhs {
                                apply_packed_reflectors_to_col(
                                    &self.v_data[v_off..],
                                    &self.tau[meta.tau_start + k0..meta.tau_start + k0 + kb],
                                    rem_m,
                                    &mut front_rhs[col * m_c + k0..(col + 1) * m_c],
                                )?;
                            }
                        }

                        v_off += kb * (2 * rem_m - kb - 1) / 2;
                        k0 += kb;
                    }
                } else {
                    for col in 0..nrhs {
                        apply_packed_reflectors_to_col(
                            &self.v_data[meta.v_start..],
                            &self.tau[meta.tau_start..meta.tau_start + meta.num_reflectors],
                            m_c,
                            &mut front_rhs[col * m_c..(col + 1) * m_c],
                        )?;
                    }
                }
            }

            for k in 0..meta.pivot_cols {
                let ord_c = meta.col_start + k;
                let pr = self.pivot_rows[ord_c];

                if pr != NONE {
                    for col in 0..nrhs {
                        x_work[col * n + ord_c] = front_rhs[col * m_c + pr];
                    }
                }
            }

            if meta.contrib_rows > 0 {
                let contrib_end = meta.r_piv_end + meta.contrib_rows;
                contrib_off[f] = contrib_rhs.len();

                for col in 0..nrhs {
                    contrib_rhs.extend_from_slice(
                        &front_rhs[col * m_c + meta.r_piv_end..col * m_c + contrib_end],
                    );
                }
            }
        }

        // 2. Back-substitute flat CSR `R * Y = C_1` across all RHS columns.
        for col in 0..nrhs {
            let y_col = &mut x_work[col * n..(col + 1) * n];

            for i in (0..n).rev() {
                let start = self.r_ptrs[i];
                let end = self.r_ptrs[i + 1];

                if start == end || self.r_cols[start] != i {
                    return Err(SolveError::singular(self.col_perm[i]));
                }

                let diag = self.r_vals[start];
                let mut v = y_col[i];

                for p in (start + 1)..end {
                    v = Arithmetic::mul_add(-self.r_vals[p], y_col[self.r_cols[p]], v);
                }

                y_col[i] = checked_div_field(v, diag)?;
            }

            for &(a, b) in &self.unperm_swaps {
                y_col.swap(a, b);
            }
        }

        // 3. Copy validated solutions into caller output matrix `x`.
        for col in 0..nrhs {
            let y_col = &x_work[col * n..(col + 1) * n];

            for (row, &val) in y_col.iter().enumerate() {
                x[(row, col)] = val;
            }
        }

        Ok(())
    }
}
