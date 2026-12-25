//! Column-pivoted rank-revealing Householder QR factorization (`A * P = Q * R`).
//!
//! Supports arbitrary `m × n` matrices (`m >= n`, `m == n`, and underdetermined `m < n`)
//! across `f32`, `f64`, `Complex<f32>`, and `Complex<f64>` with tracked Euclidean
//! column-norm downdates, automatic cancellation recomputation (Businger–Golub / Drmac),
//! numerical rank determination, and rank-truncated least-squares solving.
use crate::col::Col;
use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::householder::{
    apply_householder_left, apply_wy_sequence_left, householder_column, wy_scratch_req,
};
use crate::mat::Mat;
use crate::qr::QR_WY_MIN_COLS;
use crate::trsm::{trsm, trsm_scratch_req};
use alloc::vec::Vec;
use gemmstone_core::Arithmetic;
use gemmstone_core::{
    Elementary, Executor, Float, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack,
    One, StackReq, VectorView, VectorViewMut, Zero,
};
use gemmstone_kernels::{Accum, Conj, gemm_conj, gemm_scratch_req};

const CPQR_BLOCK: usize = 32;
const CPQR_BLOCK_THRESHOLD: usize = 64;

/// Column-pivoted rank-revealing Householder QR factorization (`A * P = Q * R`)
/// for arbitrary `m × n` matrices.
///
/// - `Q` is an `m × m` unitary/orthogonal matrix represented implicitly as the product of
///   `k = min(m, n)` Householder reflectors stored below the diagonal of `factors[0..m, 0..k]`
///   with reflector scalars `tau[0..k]`.
/// - `R` is the `k × n` upper-trapezoidal matrix stored on and above the diagonal of `factors`.
/// - `col_perm[j]` is the original column index of `A` permuted into column `j` of `A * P`
///   (`(A * P)[:, j] = A[:, col_perm[j]]`).
///
/// Reuse storage through [`ColPivQrWorkspace`].
#[derive(Clone, Debug)]
pub struct ColPivQr<T: KernelScalar> {
    factors: Mat<T>,
    tau: Vec<T>,
    col_perm: Vec<usize>,
}

impl<T: KernelScalar> ColPivQr<T> {
    /// Construct an empty [`ColPivQr<T>`] workspace ready for [`ColPivQrWorkspace::factor`]
    /// with **zero heap allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            factors: Mat::empty(),
            tau: Vec::new(),
            col_perm: Vec::new(),
        }
    }
}

impl<T: KernelScalar> ColPivQr<T> {
    /// Scratch memory required for [`ColPivQr::factor`], [`ColPivQr::factor_in_place`],
    /// or [`ColPivQrWorkspace::factor`].
    pub fn factor_scratch_req(m: usize, n: usize, exec: Executor<'_>) -> StackReq {
        if m == 0 || n == 0 {
            return StackReq::EMPTY;
        }
        let c_norm_req = StackReq::new_aligned::<T::Real>(n, LANE_ALIGN);
        let orig_norm_req = StackReq::new_aligned::<T::Real>(n, LANE_ALIGN);
        let work_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let base = c_norm_req.and(orig_norm_req).and(work_req);
        if m.min(n) >= CPQR_BLOCK_THRESHOLD {
            let v_req = StackReq::new_aligned::<T>(m.saturating_mul(CPQR_BLOCK), LANE_ALIGN);
            let f_req = StackReq::new_aligned::<T>(n.saturating_mul(CPQR_BLOCK), LANE_ALIGN);
            let aux_req = StackReq::new_aligned::<T>(CPQR_BLOCK, LANE_ALIGN);
            let recomp_req = StackReq::new::<bool>(n);
            let gemm_req = gemm_scratch_req::<T>(m, CPQR_BLOCK, n, exec);
            base.and(v_req.and(f_req).and(aux_req).and(recomp_req).and(gemm_req))
        } else {
            base
        }
    }

    /// Scratch memory required for [`ColPivQr::apply_q_in_place`] or
    /// [`ColPivQr::apply_q_conj_trans_in_place`] on an `m × nrhs` matrix.
    pub fn apply_q_scratch_req(m: usize, n: usize, nrhs: usize, exec: Executor<'_>) -> StackReq {
        let k_max = m.min(n);
        if m == 0 || k_max == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }
        if k_max >= CPQR_BLOCK_THRESHOLD || (k_max >= QR_WY_MIN_COLS && nrhs >= QR_WY_MIN_COLS) {
            wy_scratch_req::<T>(m, CPQR_BLOCK.min(k_max), nrhs, exec)
        } else {
            StackReq::new_aligned::<T>(nrhs, LANE_ALIGN)
        }
    }

    /// Scratch memory required for [`ColPivQr::solve_least_squares_into`] or
    /// [`solve_col_piv_qr_least_squares_raw`] with `nrhs` right-hand side columns.
    pub fn solve_scratch_req(m: usize, n: usize, nrhs: usize, exec: Executor<'_>) -> StackReq {
        let k_max = m.min(n);
        let seen = StackReq::new::<bool>(n);
        if m == 0 || n == 0 || nrhs == 0 {
            return seen;
        }
        let qtb_req = StackReq::new_aligned::<T>(m.saturating_mul(nrhs), LANE_ALIGN);
        let q_req = Self::apply_q_scratch_req(m, n, nrhs, exec);
        let trsm_req = trsm_scratch_req::<T>(OpSide::Left, k_max, nrhs, exec);
        seen.or(qtb_req.and(q_req.or(trsm_req)))
    }

    /// Factorize `mat` (`m × n`, arbitrary aspect ratio) into an owned [`ColPivQr<T>`]
    /// without retaining a separate copy of `mat`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, allocation fails, scratch is
    /// insufficient, an intermediate Householder step overflows, or execution is cancelled.
    pub fn factor<'s>(
        mat: MatrixView<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        let mut scratch = scratch.into();
        let stack =
            scratch.try_as_stack(Self::factor_scratch_req(mat.nrows(), mat.ncols(), exec))?;
        let mut qr = Self::empty();
        qr.factor_into(mat, exec, stack)?;
        Ok(qr)
    }

    /// Factorize `mat` (`m × n`) into `self`, reusing internal `factors`, `tau`, and `col_perm`
    /// buffers with **zero heap allocations** whenever capacities are `>= (m * n, min(m, n), n)`.
    ///
    pub(crate) fn factor_into(
        &mut self,
        mat: MatrixView<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let (m, n) = mat.shape();
        let k_max = m.min(n);
        self.factors.try_resize_and_copy_from(mat)?;
        crate::owned::reserve(&mut self.tau, k_max)?;
        self.tau.clear();
        self.tau.resize(k_max, T::ZERO);
        crate::owned::reserve(&mut self.col_perm, n)?;
        self.col_perm.clear();
        self.col_perm.resize(n, 0);
        Self::factor_in_place(
            self.factors.view_mut(),
            &mut self.tau,
            &mut self.col_perm,
            exec,
            stack,
        )?;
        Ok(())
    }

    /// Factorize `mat` (`m × n`) in place with **zero heap allocations**.
    ///
    /// - `tau` must have length `min(m, n)`.
    /// - `col_perm` must have length `n` and receives the pivot permutation.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `tau` or `col_perm` has mismatched length, `mat` contains
    /// non-finite entries, scratch is insufficient, a Householder reflection fails, or execution
    /// is cancelled.
    pub fn factor_in_place<'s>(
        mut mat: MatrixViewMut<'_, T>,
        tau: &mut [T],
        col_perm: &mut [usize],
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let (m, n) = mat.shape();
        let k_max = m.min(n);
        if tau.len() != k_max {
            return Err(SolveError::DimensionMismatch {
                expected: (k_max, 1),
                actual: (tau.len(), 1),
            });
        }
        if col_perm.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (col_perm.len(), 1),
            });
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::factor_scratch_req(m, n, exec))?;
        for (j, slot) in col_perm.iter_mut().enumerate() {
            *slot = j;
        }
        tau.fill(T::ZERO);
        if m == 0 || n == 0 {
            return Ok(());
        }

        // Validate finiteness upfront across all entries.
        for i in 0..m {
            for j in 0..n {
                if !mat[(i, j)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        let (mut c_norm, stack) =
            stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut orig_norm, stack) =
            stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut work, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        for j in 0..n {
            let cn = column_norm2(mat.as_view(), 0, j)?;
            c_norm[j] = cn;
            orig_norm[j] = cn;
        }

        // LAPACK dgeqp3 / zgeqp3 cancellation threshold: recompute exact column norm whenever
        // tracked norm drops below sqrt(EPSILON) of the last exact norm computation.
        let tol3z = T::Real::EPSILON.sqrt();

        let mut offset = 0usize;
        if k_max >= CPQR_BLOCK_THRESHOLD {
            let blk_req = StackReq::new_aligned::<T>(m.saturating_mul(CPQR_BLOCK), LANE_ALIGN)
                .and(StackReq::new_aligned::<T>(
                    n.saturating_mul(CPQR_BLOCK),
                    LANE_ALIGN,
                ))
                .and(StackReq::new_aligned::<T>(CPQR_BLOCK, LANE_ALIGN))
                .and(StackReq::new::<bool>(n))
                .and(gemm_scratch_req::<T>(m, CPQR_BLOCK, n, exec));
            if stack.can_hold(blk_req) {
                while k_max - offset > CPQR_BLOCK {
                    exec.check_cancelled()?;
                    let nb = CPQR_BLOCK;
                    let m_rem = m - offset;
                    let n_rem = n - offset;
                    let (mut v_buf, sub_stack) =
                        stack.make_aligned_with::<T>(m_rem * nb, LANE_ALIGN, |_| T::ZERO);
                    let (mut f_buf, sub_stack) =
                        sub_stack.make_aligned_with::<T>(n_rem * nb, LANE_ALIGN, |_| T::ZERO);
                    let (mut aux, sub_stack) =
                        sub_stack.make_aligned_with::<T>(nb, LANE_ALIGN, |_| T::ZERO);
                    let (mut recomp, sub_stack) = sub_stack.make_with::<bool>(n_rem, |_| false);

                    let mut kb = 0usize;
                    for j in 0..nb {
                        let k = offset + j;
                        let mut piv = k;
                        let mut max_cn = c_norm[k];
                        for (col_idx, &cn) in c_norm.iter().enumerate().take(n).skip(k + 1) {
                            if cn > max_cn {
                                max_cn = cn;
                                piv = col_idx;
                            }
                        }

                        if piv != k {
                            swap_columns(mat.reborrow(), k, piv);
                            col_perm.swap(k, piv);
                            c_norm.swap(k, piv);
                            orig_norm.swap(k, piv);
                            let piv_rel = piv - offset;
                            for p in 0..j {
                                f_buf.swap(j * nb + p, piv_rel * nb + p);
                            }
                        }

                        if j > 0 {
                            for r in j..m_rem {
                                let mut val = mat[(offset + r, k)];
                                for p in 0..j {
                                    val -= KernelScalar::mul_fast(
                                        v_buf[r * nb + p],
                                        f_buf[j * nb + p].conj(),
                                    );
                                }
                                if !val.is_finite() {
                                    return Err(SolveError::NonFinite);
                                }
                                mat[(offset + r, k)] = val;
                            }
                        }

                        let tk = householder_column(mat.reborrow(), k, k)?;
                        tau[k] = tk;
                        v_buf[j * nb + j] = T::ONE;
                        for r in (j + 1)..m_rem {
                            v_buf[r * nb + j] = mat[(offset + r, k)];
                        }

                        if tk != T::ZERO && j + 1 < n_rem {
                            for c in (j + 1)..n_rem {
                                f_buf[c * nb + j] = mat[(k, offset + c)].conj();
                            }
                            for r in (j + 1)..m_rem {
                                let vr = v_buf[r * nb + j];
                                if vr == T::ZERO {
                                    continue;
                                }
                                for c in (j + 1)..n_rem {
                                    f_buf[c * nb + j] = gemmstone_core::Arithmetic::mul_add(
                                        mat[(offset + r, offset + c)].conj(),
                                        vr,
                                        f_buf[c * nb + j],
                                    );
                                }
                            }
                            let tk_conj = tk.conj();
                            for c in (j + 1)..n_rem {
                                let scaled = KernelScalar::mul_fast(tk_conj, f_buf[c * nb + j]);
                                if !scaled.is_finite() {
                                    return Err(SolveError::NonFinite);
                                }
                                f_buf[c * nb + j] = scaled;
                            }

                            for p in 0..j {
                                let mut dot = T::ZERO;
                                for r in j..m_rem {
                                    dot = gemmstone_core::Arithmetic::mul_add(
                                        v_buf[r * nb + p].conj(),
                                        v_buf[r * nb + j],
                                        dot,
                                    );
                                }
                                aux[p] = KernelScalar::mul_fast(-tk_conj, dot);
                            }
                            for p in 0..j {
                                let ap = aux[p];
                                if ap != T::ZERO {
                                    for c in (j + 1)..n_rem {
                                        let updated = gemmstone_core::Arithmetic::mul_add(
                                            f_buf[c * nb + p],
                                            ap,
                                            f_buf[c * nb + j],
                                        );
                                        if !updated.is_finite() {
                                            return Err(SolveError::NonFinite);
                                        }
                                        f_buf[c * nb + j] = updated;
                                    }
                                }
                            }
                        }

                        // Finalize pivot row `k` across trailing columns `(j + 1)..n_rem`.
                        for c in (j + 1)..n_rem {
                            let mut val = mat[(k, offset + c)];
                            for p in 0..=j {
                                val -= KernelScalar::mul_fast(
                                    v_buf[j * nb + p],
                                    f_buf[c * nb + p].conj(),
                                );
                            }
                            if !val.is_finite() {
                                return Err(SolveError::NonFinite);
                            }
                            mat[(k, offset + c)] = val;
                        }

                        let mut flush_early = false;
                        if k + 1 < m {
                            for c in (j + 1)..n_rem {
                                let col_idx = offset + c;
                                let cn = c_norm[col_idx];
                                if cn != T::Real::ZERO {
                                    let r_kj = mat[(k, col_idx)].abs();
                                    let ratio = KernelScalar::div_fast(r_kj, cn);
                                    let temp = ((T::Real::ONE - ratio) * (T::Real::ONE + ratio))
                                        .max(T::Real::ZERO);
                                    let base = orig_norm[col_idx];
                                    let drift = if base > T::Real::ZERO {
                                        let d = KernelScalar::div_fast(cn, base);
                                        temp * (d * d)
                                    } else {
                                        T::Real::ZERO
                                    };
                                    if drift <= tol3z {
                                        recomp[c] = true;
                                        flush_early = true;
                                    } else {
                                        c_norm[col_idx] = cn * temp.sqrt();
                                    }
                                }
                            }
                        } else {
                            c_norm[(k + 1)..n].fill(T::Real::ZERO);
                        }

                        kb = j + 1;
                        if flush_early {
                            break;
                        }
                    }

                    // Flush deferred blocked GEMM update onto `mat[(offset + kb)..m, (offset + kb)..n]`.
                    if kb < m_rem && kb < n_rem {
                        let v_bot = MatrixView::from_strided(
                            &v_buf[(kb * nb)..],
                            m_rem - kb,
                            kb,
                            nb as isize,
                            1,
                        )?;
                        let f_bot = MatrixView::from_strided(
                            &f_buf[(kb * nb)..],
                            n_rem - kb,
                            kb,
                            nb as isize,
                            1,
                        )?;
                        let dst = mat.slice_mut((offset + kb)..m, (offset + kb)..n)?;
                        gemm_conj(
                            v_bot,
                            Conj::No,
                            f_bot.transpose(),
                            Conj::Yes,
                            dst,
                            Accum::Add,
                            -T::ONE,
                            exec,
                            sub_stack,
                        )?;
                    }

                    if offset + kb < m {
                        for (c, &needs) in recomp.iter().enumerate().take(n_rem).skip(kb) {
                            if needs {
                                let col_idx = offset + c;
                                let exact = column_norm2(mat.as_view(), offset + kb, col_idx)?;
                                c_norm[col_idx] = exact;
                                orig_norm[col_idx] = exact;
                            }
                        }
                    }

                    offset += kb;
                }
            }
        }

        for (k, tau_slot) in tau.iter_mut().enumerate().take(k_max).skip(offset) {
            // 1. Select column `piv` in `k..n` with maximum Euclidean norm.
            let mut piv = k;
            let mut max_cn = c_norm[k];
            for (j, &cn) in c_norm.iter().enumerate().take(n).skip(k + 1) {
                if cn > max_cn {
                    max_cn = cn;
                    piv = j;
                }
            }

            if piv != k {
                swap_columns(mat.reborrow(), k, piv);
                col_perm.swap(k, piv);
                c_norm.swap(k, piv);
                orig_norm.swap(k, piv);
            }

            // 2. Generate Householder reflector H_k = I - tau_k * v_k * v_k^H on column `k` (`k..m`).
            let tk = householder_column(mat.reborrow(), k, k)?;
            *tau_slot = tk;

            // 3. Apply H_k to trailing columns `(k + 1)..n`.
            if k + 1 < n {
                if tk != T::ZERO {
                    let (left, right) = mat.reborrow().split_at_columns(k + 1)?;
                    let v_tail = left.as_view().slice((k + 1)..m, k..(k + 1))?.column(0)?;
                    let trailing = right.into_slice(k..m, 0..(n - k - 1))?;
                    apply_householder_left(v_tail, tk, trailing, &mut work[(k + 1)..n])?;
                }

                // 4. Update tracked column norms for `j in (k + 1)..n` with cancellation guard.
                if k + 1 < m {
                    for j in (k + 1)..n {
                        let cn = c_norm[j];
                        if cn != T::Real::ZERO {
                            let r_kj = mat[(k, j)].abs();
                            let ratio = KernelScalar::div_fast(r_kj, cn);
                            let temp = ((T::Real::ONE - ratio) * (T::Real::ONE + ratio))
                                .max(T::Real::ZERO);
                            let base = orig_norm[j];
                            let drift = if base > T::Real::ZERO {
                                let d = KernelScalar::div_fast(cn, base);
                                temp * (d * d)
                            } else {
                                T::Real::ZERO
                            };
                            if drift <= tol3z {
                                let exact = column_norm2(mat.as_view(), k + 1, j)?;
                                c_norm[j] = exact;
                                orig_norm[j] = exact;
                            } else {
                                c_norm[j] = cn * temp.sqrt();
                            }
                        }
                    }
                } else {
                    c_norm[(k + 1)..n].fill(T::Real::ZERO);
                }
            }
        }

        Ok(())
    }

    /// Number of rows in the input matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.factors.nrows()
    }

    /// Number of columns in the input matrix.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.factors.ncols()
    }

    /// Input dimensions as `(rows, columns)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        self.factors.shape()
    }

    /// Packed Householder vectors (strict lower triangle of `0..m, 0..min(m, n)`) and
    /// upper-trapezoidal factor `R` (on and above the diagonal of `0..min(m, n), 0..n`).
    #[inline]
    pub fn factors(&self) -> MatrixView<'_, T> {
        self.factors.view()
    }

    /// Householder reflector scalar coefficients (`len == min(m, n)`).
    #[inline]
    pub fn tau(&self) -> &[T] {
        &self.tau
    }

    /// Column pivot permutation (`len == n`) satisfying `(A * P)[:, j] = A[:, col_perm[j]]`.
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Default relative rank threshold `max(m, n) * EPSILON`.
    #[inline]
    pub fn default_rtol(&self) -> T::Real {
        let dim = self.nrows().max(self.ncols()).max(1);
        T::Real::from_usize(dim).unwrap_or(T::Real::ONE) * T::Real::EPSILON
    }

    /// Numerical rank at relative threshold `rtol`: length of the leading prefix of diagonal
    /// pivots of `R` satisfying `|R[i, i]| > max(rtol, 0) * max_k |R[k, k]|`
    /// (or `|R[i, i]| > 0` when `rtol == 0`).
    #[inline]
    pub fn numerical_rank(&self, rtol: T::Real) -> usize {
        numerical_rank_from_factors(self.factors.view(), rtol)
    }

    /// Numerical rank using [`Self::default_rtol`].
    #[inline]
    pub fn rank(&self) -> usize {
        self.numerical_rank(self.default_rtol())
    }

    /// Materialize the explicit `min(m, n) × n` upper-trapezoidal factor `R`.
    pub fn r(&self) -> Mat<T> {
        let (m, n) = self.shape();
        let k_max = m.min(n);
        Mat::from_fn(k_max, n, |r, c| {
            if r <= c {
                self.factors[(r, c)]
            } else {
                T::ZERO
            }
        })
    }

    /// Materialize the full `m × m` unitary/orthogonal factor `Q`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if allocation fails, scratch is insufficient, applying reflectors
    /// produces a non-finite value, or execution is cancelled.
    pub fn q_full<'s>(
        &self,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Mat<T>, SolveError> {
        exec.check_cancelled()?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::apply_q_scratch_req(
            self.nrows(),
            self.ncols(),
            self.nrows(),
            exec,
        ))?;
        let m = self.nrows();
        let mut q = Mat::<T>::empty();
        q.try_resize_identity(m)?;
        self.apply_q_in_place(q.view_mut(), exec, stack)?;
        Ok(q)
    }

    /// Materialize the thin `m × min(m, n)` unitary/orthogonal factor `Q_1`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if allocation fails, scratch is insufficient, applying reflectors
    /// produces a non-finite value, or execution is cancelled.
    pub fn q_thin<'s>(
        &self,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Mat<T>, SolveError> {
        exec.check_cancelled()?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::apply_q_scratch_req(
            self.nrows(),
            self.ncols(),
            self.ncols().min(self.nrows()),
            exec,
        ))?;
        let (m, n) = self.shape();
        let k_max = m.min(n);
        let mut q = Mat::try_from_fn(m, k_max, |r, c| if r == c { T::ONE } else { T::ZERO })?;
        self.apply_q_in_place(q.view_mut(), exec, stack)?;
        Ok(q)
    }

    /// Apply `Q` from the left in place (`rhs <- Q * rhs`, `rhs` has `m` rows)
    /// with **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs.nrows() != self.nrows()`, scratch is insufficient, applying
    /// the reflectors produces a non-finite value, or execution is cancelled.
    pub fn apply_q_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        crate::owned::check_rhs(self.nrows(), rhs.shape())?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::apply_q_scratch_req(
            self.nrows(),
            self.ncols(),
            rhs.ncols(),
            exec,
        ))?;
        let (m, n) = self.shape();
        let k_max = m.min(n);
        let q_factors = self.factors.view().slice(0..m, 0..k_max)?;
        apply_col_piv_q_raw(q_factors, &self.tau[..k_max], rhs, false, exec, stack)
    }

    /// Apply `Q^H` from the left in place (`rhs <- Q^H * rhs`, `rhs` has `m` rows)
    /// with **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs.nrows() != self.nrows()`, scratch is insufficient, applying
    /// the reflectors produces a non-finite value, or execution is cancelled.
    pub fn apply_q_conj_trans_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        crate::owned::check_rhs(self.nrows(), rhs.shape())?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::apply_q_scratch_req(
            self.nrows(),
            self.ncols(),
            rhs.ncols(),
            exec,
        ))?;
        let (m, n) = self.shape();
        let k_max = m.min(n);
        let q_factors = self.factors.view().slice(0..m, 0..k_max)?;
        apply_col_piv_q_raw(q_factors, &self.tau[..k_max], rhs, true, exec, stack)
    }

    /// Solve the (possibly rank-deficient, overdetermined, or underdetermined) linear
    /// least-squares problem `min_X ‖A X − B‖_F` into caller-supplied `sol` (`n × nrhs`)
    /// with **zero heap allocations**, returning the effective numerical rank `r` used.
    ///
    /// Truncates `R` to its leading `r × r` nonsingular block `R_{11}` (using `rtol` or
    /// [`Self::default_rtol`] when `None`), solves `R_{11} * Y_1 = (Q^H * B)[0..r, :]`,
    /// sets `Y_2 = 0` on truncated/free columns `r..n`, and scatters `X = P * [Y_1; 0]`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rtol` is negative or non-finite, `rhs` or `sol` dimensions do
    /// not match `self.shape()`, `rhs` contains non-finite entries, scratch is insufficient, the
    /// triangular solve fails, or execution is cancelled.
    pub fn solve_least_squares_into<'s>(
        &self,
        rhs: MatrixView<'_, T>,
        sol: MatrixViewMut<'_, T>,
        rtol: Option<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        crate::owned::check_rtol(rtol)?;
        crate::owned::check_least_squares(self.shape(), rhs.shape(), sol.shape())?;

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::solve_scratch_req(
            self.nrows(),
            self.ncols(),
            rhs.ncols(),
            exec,
        ))?;
        solve_validated(
            self.factors.view(),
            &self.tau,
            &self.col_perm,
            rhs,
            sol,
            rtol,
            exec,
            stack,
        )
    }

    /// Single-vector convenience wrapper around [`Self::solve_least_squares_into`].
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_least_squares_into`].
    pub fn solve_vec_least_squares_into<'s>(
        &self,
        rhs: VectorView<'_, T>,
        sol: VectorViewMut<'_, T>,
        rtol: Option<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<usize, SolveError> {
        self.solve_least_squares_into(rhs.as_matrix(), sol.into_matrix(), rtol, exec, scratch)
    }

    /// Factorize `mat` (`m × n`) with internally managed scratch memory on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, allocation fails, or a
    /// Householder reflection overflows.
    pub fn new(mat: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::factor(mat, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Solve the rank-truncated linear least-squares problem `min_X ‖A X − rhs‖_F`
    /// using [`Self::default_rtol`] and return the owned `n × nrhs` solution matrix.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs` has mismatched rows or non-finite entries, allocation
    /// fails, or the triangular solve fails.
    pub fn solve(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        let (m, n) = self.shape();
        crate::owned::check_rhs(m, rhs.shape())?;
        let mut sol = Mat::try_zeros(n, rhs.ncols())?;

        self.solve_least_squares_into(
            rhs,
            sol.view_mut(),
            None,
            Executor::Seq,
            &mut crate::owned::scratch(),
        )?;
        Ok(sol)
    }

    /// Solve the rank-truncated linear least-squares problem `min_x ‖A x − rhs‖₂`
    /// using [`Self::default_rtol`] and return the owned length-`n` solution column vector.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs` has mismatched length or non-finite entries, allocation
    /// fails, or the triangular solve fails.
    pub fn solve_vec(&self, rhs: VectorView<'_, T>) -> Result<Col<T>, SolveError> {
        let (m, n) = self.shape();
        crate::owned::check_rhs(m, (rhs.len(), 1))?;
        let mut sol = Col::try_zeros(n)?;

        self.solve_vec_least_squares_into(
            rhs,
            sol.view_mut(),
            None,
            Executor::Seq,
            &mut crate::owned::scratch(),
        )?;
        Ok(sol)
    }
}

/// Rank-truncated least-squares solve directly from caller-owned [`ColPivQr`] buffers
/// (`factors`, `tau`, `col_perm`) with **zero heap allocations**, returning the effective rank.
///
/// # Errors
/// Returns [`SolveError`] if `rtol` is invalid, `tau`, `col_perm`, `rhs`, or `sol` dimensions do
/// not match `factors`, `col_perm` is not a valid permutation of `0..n`, any input buffer contains
/// non-finite entries, scratch is insufficient, the triangular solve fails, or execution is
/// cancelled.
#[allow(clippy::too_many_arguments)]
pub fn solve_col_piv_qr_least_squares_raw<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    col_perm: &[usize],
    rhs: MatrixView<'_, T>,
    sol: MatrixViewMut<'_, T>,
    rtol: Option<T::Real>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<usize, SolveError> {
    exec.check_cancelled()?;
    crate::owned::check_rtol(rtol)?;
    crate::owned::check_least_squares(factors.shape(), rhs.shape(), sol.shape())?;

    let mut scratch = gemmstone_core::Scratch::Fixed(stack);
    let stack = scratch.try_as_stack(ColPivQr::<T>::solve_scratch_req(
        factors.nrows(),
        factors.ncols(),
        rhs.ncols(),
        exec,
    ))?;
    let (m, n) = factors.shape();
    let k_max = m.min(n);
    if tau.len() != k_max {
        return Err(SolveError::DimensionMismatch {
            expected: (k_max, 1),
            actual: (tau.len(), 1),
        });
    }
    if col_perm.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (col_perm.len(), 1),
        });
    }
    // Validate all caller-owned data before rank truncation or any output writes.
    // Reuse the solve workspace, including for wide and rank-zero problems.
    {
        let (mut seen, _) = stack.make_with::<bool>(n, |_| false);
        for &col in col_perm {
            if col >= n || seen[col] {
                return Err(SolveError::InvalidFactorization);
            }
            seen[col] = true;
        }
    }
    if tau.iter().any(|v| !v.is_finite()) {
        return Err(SolveError::NonFinite);
    }
    for i in 0..m {
        for j in 0..n {
            if !factors[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    solve_validated(factors, tau, col_perm, rhs, sol, rtol, exec, stack)
}

// Owned factors already satisfy these invariants. Avoid rescanning the
// entire factorization on every solve with the same QR.
#[allow(clippy::too_many_arguments)]
fn solve_validated<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    col_perm: &[usize],
    rhs: MatrixView<'_, T>,
    mut sol: MatrixViewMut<'_, T>,
    rtol: Option<T::Real>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<usize, SolveError> {
    let (m, n) = factors.shape();
    let k_max = m.min(n);
    let nrhs = rhs.ncols();

    crate::owned::check_finite(rhs)?;
    crate::owned::check_rtol(rtol)?;

    let eff_rtol = rtol.unwrap_or_else(|| {
        let dim = m.max(n).max(1);
        T::Real::from_usize(dim).unwrap_or(T::Real::ONE) * T::Real::EPSILON
    });
    let rank = numerical_rank_from_factors(factors, eff_rtol);

    // Zero all solution entries upfront (handles nrhs == 0, rank == 0, and truncated columns >= rank).
    for i in 0..n {
        for j in 0..nrhs {
            sol[(i, j)] = T::ZERO;
        }
    }
    if rank == 0 || nrhs == 0 || m == 0 || n == 0 {
        return Ok(rank);
    }

    // 1. Copy `rhs` into `qtb` (`m × nrhs`) on `MemStack` and apply `Q^H` in place.
    let (mut qtb_buf, sub_stack) =
        stack.make_aligned_with::<T>(m * nrhs, LANE_ALIGN, |idx| rhs[(idx / nrhs, idx % nrhs)]);
    let mut qtb = MatrixViewMut::from_row_major(&mut qtb_buf, m, nrhs)?;
    let q_factors = factors.slice(0..m, 0..k_max)?;
    apply_col_piv_q_raw(
        q_factors,
        &tau[..k_max],
        qtb.reborrow(),
        true,
        exec,
        sub_stack,
    )?;

    // 2. Solve `R_{11} * Y_1 = (Q^H * B)[0..rank, :]` (`rank × rank` upper triangular).
    let r11 = factors.slice(0..rank, 0..rank)?;
    let y1 = qtb.slice_mut(0..rank, 0..nrhs)?;
    trsm(
        OpSide::Left,
        Side::Upper,
        Diag::NonUnit,
        ConjTrans::NoTrans,
        r11,
        y1,
        exec,
        sub_stack,
    )?;

    // 3. Scatter basic solution `X[col_perm[i], :] = Y_1[i, :]` for `i in 0..rank`.
    for (i, &orig_col) in col_perm.iter().enumerate().take(rank) {
        for j in 0..nrhs {
            sol[(orig_col, j)] = qtb_buf[i * nrhs + j];
        }
    }

    Ok(rank)
}

#[inline]
fn numerical_rank_from_factors<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    rtol: T::Real,
) -> usize {
    let (m, n) = factors.shape();
    let k_max = m.min(n);
    if k_max == 0 {
        return 0;
    }
    let mut max_diag = T::Real::ZERO;
    for i in 0..k_max {
        let a = factors[(i, i)].abs();
        if a > max_diag {
            max_diag = a;
        }
    }
    if max_diag == T::Real::ZERO || !max_diag.is_finite() {
        return 0;
    }
    let clamped_rtol = rtol.max(T::Real::ZERO);
    let mut rank = 0usize;
    for i in 0..k_max {
        // The ratio may underflow even for a nonzero pivot. When the
        // threshold is zero, compare the pivot itself.
        let pivot = factors[(i, i)].abs();
        let relative = if clamped_rtol == T::Real::ZERO {
            pivot
        } else {
            KernelScalar::div_fast(pivot, max_diag)
        };
        if relative > clamped_rtol {
            rank += 1;
        } else {
            break;
        }
    }
    rank
}

/// Overflow/underflow-safe Euclidean norm of `mat[row_start..m, col]`.
#[inline]
pub(crate) fn column_norm2<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    row_start: usize,
    col: usize,
) -> Result<T::Real, SolveError> {
    let values = || (row_start..mat.nrows()).map(|r| mat[(r, col)]);
    let norm = gemmstone_core::reduction::norm2_iter(values, gemmstone_core::Accuracy::Fast);
    if norm.is_finite() {
        Ok(norm)
    } else if values().any(|v| !v.is_finite()) {
        Err(SolveError::NonFinite)
    } else {
        Err(SolveError::OutOfRange)
    }
}

#[inline]
fn swap_columns<T: Copy>(mut mat: MatrixViewMut<'_, T>, c1: usize, c2: usize) {
    let m = mat.nrows();
    for r in 0..m {
        let tmp = mat[(r, c1)];
        mat[(r, c1)] = mat[(r, c2)];
        mat[(r, c2)] = tmp;
    }
}

fn apply_col_piv_q_raw<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    rhs: MatrixViewMut<'_, T>,
    conj_trans: bool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (m, k_max) = factors.shape();
    let nc = rhs.ncols();
    if rhs.nrows() != m {
        return Err(SolveError::DimensionMismatch {
            expected: (m, nc),
            actual: rhs.shape(),
        });
    }
    if tau.len() < k_max {
        return Err(SolveError::DimensionMismatch {
            expected: (k_max, 1),
            actual: (tau.len(), 1),
        });
    }
    for &tk in &tau[..k_max] {
        if !tk.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }
    for j in 0..nc {
        for i in 0..m {
            if !rhs[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }
    for k in 0..k_max {
        if tau[k] != T::ZERO {
            for r in (k + 1)..m {
                if !factors[(r, k)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }
    }
    let use_wy = k_max >= CPQR_BLOCK_THRESHOLD || (k_max >= QR_WY_MIN_COLS && nc >= QR_WY_MIN_COLS);
    apply_wy_sequence_left(
        factors,
        &tau[..k_max],
        rhs,
        conj_trans,
        CPQR_BLOCK,
        use_wy,
        exec,
        stack,
    )
}

/// Reusable factor storage for [`ColPivQr`]. Only a successful update yields a factor.
pub struct ColPivQrWorkspace<T: KernelScalar> {
    factor: ColPivQr<T>,
    valid: bool,
}
/// A factor borrowed until the next mutable use of the workspace.
pub type ColPivQrRef<'a, T> = &'a ColPivQr<T>;

impl<T: KernelScalar> Default for ColPivQrWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T: KernelScalar> ColPivQrWorkspace<T> {
    /// Create storage without allocating.
    pub const fn new() -> Self {
        Self {
            factor: ColPivQr::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed factor, if any.
    #[inline]
    pub fn current(&self) -> Option<ColPivQrRef<'_, T>> {
        self.valid.then_some(&self.factor)
    }

    /// Reuse storage and check scratch before any buffers are overwritten.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, allocation fails, scratch is
    /// insufficient, a Householder reflection fails, or execution is cancelled.
    pub fn factor<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<ColPivQrRef<'_, T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;
        let stack = scratch.try_as_stack(ColPivQr::<T>::factor_scratch_req(
            mat.nrows(),
            mat.ncols(),
            exec,
        ))?;
        self.valid = false;
        self.factor.factor_into(mat, exec, stack)?;
        self.valid = true;
        Ok(&self.factor)
    }
}
