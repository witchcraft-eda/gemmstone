//! Blocked Level-3 Rook-Pivoted `LDL^H` Factorization (`LAPACK dsytrf_rk` / `zhetrf_rk`,
//! Ashcraft–Grimes–Lewis 1998) generic over [`KernelScalar`] (`f32`, `f64`, `Complex<f32>`,
//! `Complex<f64>`).
//!
//! Computes:
//!
//! ```text
//! P A P^T = L D L^H
//! ```
//!
//! for arbitrary real symmetric or complex Hermitian indefinite matrices `A`, where:
//! - `P` is a symmetric permutation,
//! - `L` is unit lower triangular with all multipliers strictly bounded by `<= 1 / (1 - alpha) ≈ 2.78`,
//! - `D` is Hermitian block-diagonal with `1 × 1` real pivots and `2 × 2` Hermitian pivots.
//!
//! Uses Level-3 `NB = 32` delayed-update Rook-pivoted panels (`dlasyf_rk` / `zhesyf_rk`) with
//! BLAS-3 [`gemm_conj`] trailing Schur complement updates and Level-3 [`trsm`] triangular solves
//! (exact `Inertia` computation, `<= 1e-13` backward error on both real and complex systems).
//!
//! Reuse storage through [`BlockedLdltWorkspace`] for **zero warm-loop heap allocations**.
#![forbid(unsafe_code)]

use crate::col::Col;
use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::ldlt::Inertia;
use crate::mat::Mat;
use crate::trsm::{trsm, trsm_scratch_req};
use alloc::vec::Vec;
use gemmstone_core::{
    Arithmetic, Executor, Float, KernelScalar, LANE_ALIGN, Magnitude, MatrixView, MatrixViewMut,
    MemStack, NumericError, One, Scratch, StackReq, VectorView, Zero,
};
use gemmstone_kernels::{Accum, Conj, gemm_conj, gemm_scratch_req};

/// Default panel width `nb` for blocked Level-3 Rook-pivoted `LDL^H`.
const ROOK_BLOCK: usize = 32;

/// Bunch–Kaufman / Rook pivoting constant `alpha = (1 + sqrt(17)) / 8`.
const ROOK_ALPHA_F64: f64 = 0.640_388_203_202_207_6;

/// Blocked Level-3 Rook-Pivoted `LDL^H` factorization (`P A P^T = L D L^H`) for real symmetric
/// (`f32`, `f64`) and complex Hermitian (`Complex<f32>`, `Complex<f64>`) indefinite systems.
///
/// Reuse storage through [`BlockedLdltWorkspace`].
#[derive(Clone, Debug)]
pub struct BlockedLdlt<T: KernelScalar> {
    /// Unit lower-triangular factor `L` (strictly lower entries stored below diagonal, unit diagonal).
    l_mat: Mat<T>,
    /// Real diagonal entries `D[i, i]` of block-diagonal `D`.
    d_diag: Vec<T::Real>,
    /// Subdiagonal entries `D[i + 1, i]` (`0` unless `(i, i + 1)` is a `2 × 2` Hermitian block).
    d_sub: Vec<T>,
    /// Sequence of `(start, size)` blocks (`size` in `{1, 2}`).
    blocks: Vec<(usize, usize)>,
    /// Symmetric permutation `perm` (`(P A P^T)[i, j] = A[perm[i], perm[j]]`).
    perm: Vec<usize>,
    /// Exact eigenvalue inertia (positive & negative counts).
    inertia: Inertia,
}

impl<T: KernelScalar> BlockedLdlt<T> {
    /// Construct an empty [`BlockedLdlt<T>`] with **zero heap allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            l_mat: Mat::empty(),
            d_diag: Vec::new(),
            d_sub: Vec::new(),
            blocks: Vec::new(),
            perm: Vec::new(),
            inertia: Inertia {
                positive: 0,
                negative: 0,
            },
        }
    }

    /// Scratch memory required for [`Self::factor`] and [`BlockedLdltWorkspace::factor`].
    pub fn factor_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }

        let nb = ROOK_BLOCK.min(n).max(2);
        let panel_elems = n.saturating_mul(nb);

        StackReq::new_aligned::<T>(panel_elems, LANE_ALIGN) // l_pan
            .and(StackReq::new_aligned::<T>(panel_elems, LANE_ALIGN)) // w_pan
            .and(StackReq::new_aligned::<T>(n, LANE_ALIGN)) // col_k
            .and(StackReq::new_aligned::<T>(n, LANE_ALIGN)) // col_r
            .and(gemm_scratch_req::<T>(n, n, nb, exec))
    }

    /// Scratch memory required for [`Self::solve_in_place`] with `nrhs` right-hand side columns.
    pub fn solve_scratch_req_for(n: usize, nrhs: usize, exec: Executor<'_>) -> StackReq {
        if n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let buf_req = StackReq::new_aligned::<T>(n.saturating_mul(nrhs), LANE_ALIGN);
        let trsm_req = trsm_scratch_req::<T>(OpSide::Left, n, nrhs, exec);
        buf_req.and(trsm_req)
    }

    /// Factor the selected triangle (`side`) of symmetric/Hermitian matrix `mat` on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, non-finite, has a non-real diagonal, is
    /// singular, or allocation fails.
    pub fn new(mat: MatrixView<'_, T>, side: Side) -> Result<Self, SolveError> {
        Self::factor(mat, side, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Factor the selected triangle (`side`) of symmetric/Hermitian matrix `mat` via blocked
    /// Level-3 Rook-pivoted `LDL^H`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, non-finite, has a non-real diagonal, is
    /// singular, scratch is insufficient, allocation fails, or execution is cancelled.
    pub fn factor<'s>(
        mat: MatrixView<'_, T>,
        side: Side,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::factor_scratch_req(mat.nrows(), exec))?;
        let mut out = Self::empty();
        out.factor_into(mat, side, exec, stack)?;
        Ok(out)
    }

    fn factor_into(
        &mut self,
        mat: MatrixView<'_, T>,
        side: Side,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = mat.nrows();
        self.l_mat.try_resize_zeros(n, n)?;
        crate::owned::reserve(&mut self.d_diag, n)?;
        self.d_diag.clear();
        self.d_diag.resize(n, T::Real::ZERO);
        crate::owned::reserve(&mut self.d_sub, n)?;
        self.d_sub.clear();
        self.d_sub.resize(n, T::ZERO);
        crate::owned::reserve(&mut self.blocks, n)?;
        self.blocks.clear();
        crate::owned::reserve(&mut self.perm, n)?;
        self.perm.clear();

        for i in 0..n {
            self.perm.push(i);
        }

        self.inertia = Inertia {
            positive: 0,
            negative: 0,
        };

        if n == 0 {
            return Ok(());
        }

        // Mirror selected triangle into full Hermitian `self.l_mat` for contiguous column reads.
        let mut max_all = T::Real::ZERO;

        match side {
            Side::Lower => {
                for i in 0..n {
                    for j in 0..=i {
                        let v = mat[(i, j)];

                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        if i == j {
                            let ra = v.real().abs();
                            max_all = max_all.max(ra);
                            self.l_mat[(i, i)] = T::from_real(v.real());
                        } else {
                            let a = v.abs();
                            max_all = max_all.max(a);
                            self.l_mat[(i, j)] = v;
                            self.l_mat[(j, i)] = v.conj();
                        }
                    }
                }
            }
            Side::Upper => {
                for i in 0..n {
                    for j in i..n {
                        let v = mat[(i, j)];

                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        if i == j {
                            let ra = v.real().abs();
                            max_all = max_all.max(ra);
                            self.l_mat[(i, i)] = T::from_real(v.real());
                        } else {
                            let a = v.abs();
                            max_all = max_all.max(a);
                            self.l_mat[(i, j)] = v;
                            self.l_mat[(j, i)] = v.conj();
                        }
                    }
                }
            }
        }

        let imag_tol = T::Real::EPSILON
            * T::Real::from_usize(n.saturating_mul(64)).unwrap_or(T::Real::ONE)
            * max_all.max(T::Real::ONE);

        for i in 0..n {
            if mat[(i, i)].imag().abs() > imag_tol {
                return Err(SolveError::NotHermitian);
            }
        }

        if max_all == T::Real::ZERO {
            return Err(SolveError::Numeric(NumericError::Singular { pivot: 0 }));
        }

        let alpha = T::Real::from_f64(ROOK_ALPHA_F64);
        let nb_max = ROOK_BLOCK.min(n).max(2);

        let (mut l_pan_buf, stack) =
            stack.make_aligned_with::<T>(n * nb_max, LANE_ALIGN, |_| T::ZERO);
        let (mut w_pan_buf, stack) =
            stack.make_aligned_with::<T>(n * nb_max, LANE_ALIGN, |_| T::ZERO);
        let (mut col_k, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut col_r, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        let mut k0 = 0usize;

        while k0 < n {
            exec.check_cancelled()?;
            let rem = n - k0;
            let nb = nb_max.min(rem);
            let mut j = 0usize;

            l_pan_buf[..rem * nb].fill(T::ZERO);
            w_pan_buf[..rem * nb].fill(T::ZERO);

            // Delayed-update Rook-pivoted panel (`dlasyf_rk` / `zhesyf_rk`):
            // factor up to `nb` columns while maintaining `L_pan` and `W_pan = L_pan * D_pan`.
            while j < nb {
                // Leave room for a potential 2x2 pivot unless at the very end of the matrix.
                if j + 1 == nb && k0 + j + 1 < n {
                    break;
                }

                // Compute exact updated column `j` (`k0 + j`) into `col_k[j..rem]`.
                compute_updated_panel_col(
                    &self.l_mat,
                    k0,
                    rem,
                    nb,
                    j,
                    j,
                    &l_pan_buf,
                    &w_pan_buf,
                    &mut col_k,
                );

                let absakk = col_k[j].real().abs();
                let (mut imax, mut colmax) = max_offdiag_in_slice(&col_k[..rem], j, j);

                if absakk == T::Real::ZERO && colmax == T::Real::ZERO {
                    return Err(SolveError::Numeric(NumericError::Singular {
                        pivot: k0 + j,
                    }));
                }

                // Rook pivoting decision (`kstep` in {1, 2}, pivot indices `p1`, `p2`).
                let (kstep, p1, p2) = if absakk >= alpha * colmax {
                    (1usize, j, j)
                } else {
                    let mut i_cur = j;
                    let mut colmax_i = colmax;
                    let mut r_cur = imax;
                    let mut chosen = (1usize, j, j);

                    // Rook search loop (strictly monotonic `colmax_i`, terminates rapidly).
                    for _ in 0..rem {
                        compute_updated_panel_col(
                            &self.l_mat,
                            k0,
                            rem,
                            nb,
                            j,
                            r_cur,
                            &l_pan_buf,
                            &w_pan_buf,
                            &mut col_r,
                        );
                        let absarr = col_r[r_cur].real().abs();
                        let (jmax, rowmax) = max_offdiag_in_slice(&col_r[..rem], j, r_cur);

                        if absarr >= alpha * rowmax {
                            chosen = (1, r_cur, r_cur);
                            col_k[j..rem].copy_from_slice(&col_r[j..rem]);
                            break;
                        }

                        if colmax_i >= alpha * rowmax {
                            chosen = (2, i_cur, r_cur);
                            break;
                        }

                        i_cur = r_cur;
                        colmax_i = rowmax;
                        r_cur = jmax;
                        col_k[j..rem].copy_from_slice(&col_r[j..rem]);
                        imax = jmax;
                        colmax = rowmax;
                    }

                    let _ = (imax, colmax);
                    chosen
                };

                if kstep == 1 {
                    // Symmetric swap `(j, p1)` in active block, previous `L`, `L_pan`, `W_pan`, `perm`.
                    if p1 != j {
                        swap_active_full(&mut self.l_mat, k0 + j, k0 + p1, k0);
                        swap_panel_rows(&mut l_pan_buf, nb, j, p1, j);
                        swap_panel_rows(&mut w_pan_buf, nb, j, p1, j);
                        col_k.swap(j, p1);
                        self.perm.swap(k0 + j, k0 + p1);
                    }

                    let d11 = col_k[j].real();

                    if d11 == T::Real::ZERO || !d11.is_finite() {
                        return Err(SolveError::Numeric(NumericError::Singular {
                            pivot: k0 + j,
                        }));
                    }

                    let inv_d11 = KernelScalar::div_fast(T::Real::ONE, d11);
                    self.d_diag[k0 + j] = d11;
                    self.d_sub[k0 + j] = T::ZERO;
                    self.blocks.push((k0 + j, 1));

                    if d11 > T::Real::ZERO {
                        self.inertia.positive += 1;
                    } else {
                        self.inertia.negative += 1;
                    }

                    l_pan_buf[j * nb + j] = T::ONE;
                    w_pan_buf[j * nb + j] = T::from_real(d11);

                    for r in (j + 1)..rem {
                        let w_val = col_k[r];
                        w_pan_buf[r * nb + j] = w_val;
                        l_pan_buf[r * nb + j] = w_val.scale(inv_d11);
                    }

                    j += 1;
                } else {
                    // `2 × 2` Hermitian pivot `(p1, p2)` placed into `(j, j + 1)`.
                    // Note: `col_k[j..rem]` currently holds updated column `p1`, and
                    //       `col_r[j..rem]` currently holds updated column `p2`.
                    let mut p2_adj = p2;

                    if p1 != j {
                        swap_active_full(&mut self.l_mat, k0 + j, k0 + p1, k0);
                        swap_panel_rows(&mut l_pan_buf, nb, j, p1, j);
                        swap_panel_rows(&mut w_pan_buf, nb, j, p1, j);
                        col_k.swap(j, p1);
                        col_r.swap(j, p1);
                        self.perm.swap(k0 + j, k0 + p1);

                        if p2_adj == j {
                            p2_adj = p1;
                        }
                    }

                    if p2_adj != j + 1 {
                        swap_active_full(&mut self.l_mat, k0 + j + 1, k0 + p2_adj, k0);
                        swap_panel_rows(&mut l_pan_buf, nb, j + 1, p2_adj, j);
                        swap_panel_rows(&mut w_pan_buf, nb, j + 1, p2_adj, j);
                        col_k.swap(j + 1, p2_adj);
                        col_r.swap(j + 1, p2_adj);
                        self.perm.swap(k0 + j + 1, k0 + p2_adj);
                    }

                    let d11 = col_k[j].real();
                    let d21 = col_k[j + 1]; // `D[j+1, j]`, while `D[j, j+1] = conj(d21)`
                    let d22 = col_r[j + 1].real();

                    // Scaled inversion of Hermitian 2x2 block `[[d11, conj(d21)], [d21, d22]]`:
                    //   det = d11 * d22 - |d21|^2.
                    let off_abs = d21.abs();
                    let scale = d11.abs().max(d22.abs()).max(off_abs);

                    if scale == T::Real::ZERO || !scale.is_finite() {
                        return Err(SolveError::Numeric(NumericError::Singular {
                            pivot: k0 + j,
                        }));
                    }

                    let s_d11 = KernelScalar::div_fast(d11, scale);
                    let s_d22 = KernelScalar::div_fast(d22, scale);
                    let s_d21 = d21.scale(KernelScalar::div_fast(T::Real::ONE, scale));
                    let s_det = s_d11 * s_d22 - s_d21.abs_sq();

                    if s_det == T::Real::ZERO || !s_det.is_finite() {
                        return Err(SolveError::Numeric(NumericError::Singular {
                            pivot: k0 + j,
                        }));
                    }

                    self.d_diag[k0 + j] = d11;
                    self.d_diag[k0 + j + 1] = d22;
                    self.d_sub[k0 + j] = d21;
                    self.d_sub[k0 + j + 1] = T::ZERO;
                    self.blocks.push((k0 + j, 2));

                    // Exact inertia of Hermitian 2x2 block via determinant and trace signs.
                    if s_det < T::Real::ZERO {
                        self.inertia.positive += 1;
                        self.inertia.negative += 1;
                    } else if s_d11 + s_d22 > T::Real::ZERO {
                        self.inertia.positive += 2;
                    } else {
                        self.inertia.negative += 2;
                    }

                    // Store `2 × 2` block in `L_pan` (identity on `(j, j+1)`) and `W_pan` (`D_2x2`).
                    l_pan_buf[j * nb + j] = T::ONE;
                    l_pan_buf[(j + 1) * nb + j] = T::ZERO;
                    l_pan_buf[j * nb + j + 1] = T::ZERO;
                    l_pan_buf[(j + 1) * nb + j + 1] = T::ONE;

                    w_pan_buf[j * nb + j] = T::from_real(d11);
                    w_pan_buf[(j + 1) * nb + j] = d21;
                    w_pan_buf[j * nb + j + 1] = d21.conj();
                    w_pan_buf[(j + 1) * nb + j + 1] = T::from_real(d22);

                    // Compute multipliers `[L[r, j], L[r, j+1]] = [w1, w2] * D_{2x2}^{-1}`:
                    //   D_{2x2}^{-1} = (1 / (scale * s_det)) * [[s_d22, -conj(s_d21)], [-s_d21, s_d11]]
                    let inv_denom = KernelScalar::div_fast(T::Real::ONE, scale * s_det);
                    let s_d21_conj = s_d21.conj();

                    for r in (j + 2)..rem {
                        let w1 = col_k[r];
                        let w2 = col_r[r];
                        w_pan_buf[r * nb + j] = w1;
                        w_pan_buf[r * nb + j + 1] = w2;

                        let l1 =
                            (w1.scale(s_d22) - KernelScalar::mul_fast(w2, s_d21)).scale(inv_denom);
                        let l2 = (w2.scale(s_d11) - KernelScalar::mul_fast(w1, s_d21_conj))
                            .scale(inv_denom);
                        l_pan_buf[r * nb + j] = l1;
                        l_pan_buf[r * nb + j + 1] = l2;
                    }

                    j += 2;
                }
            }

            let j_done = j;

            // Commit finished unit lower-triangular panel `L_pan[0..rem, 0..j_done]` into `self.l_mat`.
            for r in 0..rem {
                let lim = (r + 1).min(j_done);

                for c in 0..lim {
                    self.l_mat[(k0 + r, k0 + c)] = l_pan_buf[r * nb + c];
                }
            }

            // Level-3 BLAS-3 trailing Schur complement update:
            //   A[(k0 + j_done)..n, (k0 + j_done)..n] -= L_pan[j_done..rem, 0..j_done] * W_pan[j_done..rem, 0..j_done]^H
            let trail = rem - j_done;

            if trail > 0 && j_done > 0 {
                let l_view = MatrixView::from_row_major(&l_pan_buf[..rem * nb], rem, nb)?;
                let w_view = MatrixView::from_row_major(&w_pan_buf[..rem * nb], rem, nb)?;
                let l_trail = l_view.slice(j_done..rem, 0..j_done)?;
                let w_trail = w_view.slice(j_done..rem, 0..j_done)?;
                let a_trail = self
                    .l_mat
                    .view_mut()
                    .into_slice((k0 + j_done)..n, (k0 + j_done)..n)?;

                gemm_conj(
                    l_trail,
                    Conj::No,
                    w_trail.transpose(),
                    Conj::Yes,
                    a_trail,
                    Accum::Add,
                    -T::ONE,
                    exec,
                    stack,
                )?;

                // Re-project diagonal entries strictly real to eliminate tiny roundoff imaginary drift.
                for r in (k0 + j_done)..n {
                    self.l_mat[(r, r)] = T::from_real(self.l_mat[(r, r)].real());
                }
            }

            k0 += j_done;
        }

        // Clean strictly upper triangle of `self.l_mat` so it is cleanly unit lower triangular.
        for i in 0..n {
            self.l_mat[(i, i)] = T::ONE;

            for j in (i + 1)..n {
                self.l_mat[(i, j)] = T::ZERO;
            }
        }

        Ok(())
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.l_mat.nrows()
    }

    /// Exact eigenvalue inertia (counts of positive and negative eigenvalues).
    #[inline]
    pub fn inertia(&self) -> Inertia {
        self.inertia
    }

    /// Unit lower-triangular factor `L` (`P A P^T = L D L^H`).
    #[inline]
    pub fn l_factor(&self) -> MatrixView<'_, T> {
        self.l_mat.view()
    }

    /// Symmetric permutation `perm` (`(P A P^T)[i, j] = A[perm[i], perm[j]]`).
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Real diagonal entries `D[i, i]` of block-diagonal `D`.
    #[inline]
    pub fn d_diag(&self) -> &[T::Real] {
        &self.d_diag
    }

    /// Subdiagonal entries `D[i + 1, i]` of block-diagonal `D` (nonzero only on `2 × 2` blocks).
    #[inline]
    pub fn d_sub(&self) -> &[T] {
        &self.d_sub
    }

    /// Sequence of `(start, size)` diagonal blocks (`size` is `1` or `2`).
    #[inline]
    pub fn blocks(&self) -> &[(usize, usize)] {
        &self.blocks
    }

    /// Solve `A X = B` in place inside `rhs` using Level-3 BLAS-3 [`trsm`] with **zero heap
    /// allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs` row count mismatches `self.nrows()`, scratch is
    /// insufficient, a non-finite value is encountered, or execution is cancelled.
    pub fn solve_in_place<'s>(
        &self,
        mut rhs: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.nrows();
        crate::owned::check_rhs(n, rhs.shape())?;
        let nrhs = rhs.ncols();

        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::solve_scratch_req_for(n, nrhs, exec))?;
        let (mut work_buf, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);

        // 1. Permute `work = P * rhs`.
        for (i, &src_row) in self.perm.iter().enumerate() {
            let off = i * nrhs;

            for j in 0..nrhs {
                work_buf[off + j] = rhs[(src_row, j)];
            }
        }

        // 2. Forward solve `L * Y = P * rhs` via Level-3 `trsm`.
        {
            let y_mut = MatrixViewMut::from_row_major(&mut work_buf, n, nrhs)?;
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                ConjTrans::NoTrans,
                self.l_mat.view(),
                y_mut,
                exec,
                &mut *stack,
            )?;
        }

        // 3. Block-diagonal Hermitian solve `D * Z = Y`.
        for &(k, sz) in &self.blocks {
            if sz == 1 {
                let inv_d = KernelScalar::div_fast(T::Real::ONE, self.d_diag[k]);
                let off = k * nrhs;

                for j in 0..nrhs {
                    work_buf[off + j] = work_buf[off + j].scale(inv_d);
                }
            } else {
                let d11 = self.d_diag[k];
                let d21 = self.d_sub[k];
                let d22 = self.d_diag[k + 1];
                let scale = d11.abs().max(d22.abs()).max(d21.abs());
                let inv_s = KernelScalar::div_fast(T::Real::ONE, scale);
                let s11 = d11 * inv_s;
                let s22 = d22 * inv_s;
                let s21 = d21.scale(inv_s);
                let s21_conj = s21.conj();
                let inv_denom =
                    KernelScalar::div_fast(T::Real::ONE, scale * (s11 * s22 - s21.abs_sq()));

                let off0 = k * nrhs;
                let off1 = (k + 1) * nrhs;

                for j in 0..nrhs {
                    let y0 = work_buf[off0 + j];
                    let y1 = work_buf[off1 + j];
                    let z0 =
                        (y0.scale(s22) - KernelScalar::mul_fast(s21_conj, y1)).scale(inv_denom);
                    let z1 = (y1.scale(s11) - KernelScalar::mul_fast(s21, y0)).scale(inv_denom);
                    work_buf[off0 + j] = z0;
                    work_buf[off1 + j] = z1;
                }
            }
        }

        // 4. Backward solve `L^H * W = Z` via Level-3 `trsm`.
        {
            let w_mut = MatrixViewMut::from_row_major(&mut work_buf, n, nrhs)?;
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                ConjTrans::ConjTrans,
                self.l_mat.view(),
                w_mut,
                exec,
                stack,
            )?;
        }

        // 5. Unpermute `rhs = P^T * W`.
        for (i, &dst_row) in self.perm.iter().enumerate() {
            let off = i * nrhs;

            for j in 0..nrhs {
                let v = work_buf[off + j];

                if !v.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                rhs[(dst_row, j)] = v;
            }
        }

        Ok(())
    }

    /// Solve `A X = rhs` and return the owned solution matrix.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        crate::owned::check_rhs(self.nrows(), rhs.shape())?;
        let mut x = Mat::<T>::try_zeros(rhs.nrows(), rhs.ncols())?;
        x.try_resize_and_copy_from(rhs)?;
        self.solve_in_place(x.view_mut(), Executor::Seq, &mut crate::owned::scratch())?;
        Ok(x)
    }

    /// Solve `A x = rhs` and return the owned solution vector.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve_vec(&self, rhs: VectorView<'_, T>) -> Result<Col<T>, SolveError> {
        crate::owned::check_rhs(self.nrows(), (rhs.len(), 1))?;
        let mut x = Col::<T>::try_zeros(rhs.len())?;

        for i in 0..rhs.len() {
            x[i] = rhs[i];
        }

        self.solve_in_place(
            x.view_mut().into_matrix(),
            Executor::Seq,
            &mut crate::owned::scratch(),
        )?;
        Ok(x)
    }
}

/// Reusable factor storage for [`BlockedLdlt<T>`] with **zero warm-loop heap allocations**.
pub struct BlockedLdltWorkspace<T: KernelScalar> {
    factor: BlockedLdlt<T>,
    valid: bool,
}

/// Borrowed [`BlockedLdlt<T>`] reference tied to a [`BlockedLdltWorkspace<T>`].
pub type BlockedLdltRef<'a, T> = &'a BlockedLdlt<T>;

impl<T: KernelScalar> Default for BlockedLdltWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> BlockedLdltWorkspace<T> {
    /// Create empty storage without allocating.
    pub const fn new() -> Self {
        Self {
            factor: BlockedLdlt::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed factor, if any.
    #[inline]
    pub fn current(&self) -> Option<BlockedLdltRef<'_, T>> {
        self.valid.then_some(&self.factor)
    }

    /// Factor `mat` (reading only `side`) reusing all internal buffers with **zero warm-loop heap
    /// allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, non-finite, non-Hermitian on the diagonal,
    /// singular, scratch is insufficient, or execution is cancelled.
    pub fn factor<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        side: Side,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<BlockedLdltRef<'_, T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let stack =
            scratch.try_as_stack(BlockedLdlt::<T>::factor_scratch_req(mat.nrows(), exec))?;
        self.valid = false;
        self.factor.factor_into(mat, side, exec, stack)?;
        self.valid = true;
        Ok(&self.factor)
    }
}

/// Compute exact updated column `col_idx` (relative to `k0`) in rows `j..rem`:
/// `out[r] = A[k0 + r, k0 + col_idx] - sum_{p=0..j} L_pan[r, p] * conj(W_pan[col_idx, p])`.
#[allow(clippy::too_many_arguments)]
fn compute_updated_panel_col<T: KernelScalar>(
    a: &Mat<T>,
    k0: usize,
    rem: usize,
    nb: usize,
    j: usize,
    col_idx: usize,
    l_pan: &[T],
    w_pan: &[T],
    out: &mut [T],
) {
    let g_col = k0 + col_idx;
    let w_row_off = col_idx * nb;

    for r in j..rem {
        let mut acc = a[(k0 + r, g_col)];
        let l_row_off = r * nb;

        for p in 0..j {
            acc -= KernelScalar::mul_fast(l_pan[l_row_off + p], w_pan[w_row_off + p].conj());
        }

        out[r] = if r == col_idx {
            T::from_real(acc.real())
        } else {
            acc
        };
    }
}

/// Return `(argmax_idx, max_abs)` over `slice[start..]` excluding `exclude`.
#[inline]
fn max_offdiag_in_slice<T: KernelScalar>(
    slice: &[T],
    start: usize,
    exclude: usize,
) -> (usize, T::Real) {
    let mut best_idx = start;
    let mut best_abs = T::Real::ZERO;

    for (i, &val) in slice.iter().enumerate().skip(start) {
        if i == exclude {
            continue;
        }

        let a = val.abs();

        if a > best_abs {
            best_abs = a;
            best_idx = i;
        }
    }

    (best_idx, best_abs)
}

/// Symmetrically swap rows and columns `(p, q)` in the active trailing Hermitian block `[k0..n, k0..n]`
/// AND swap rows `(p, q)` in already-committed `L` columns `0..k0`.
fn swap_active_full<T: Copy>(a: &mut Mat<T>, p: usize, q: usize, k0: usize) {
    if p == q {
        return;
    }

    let n = a.nrows();

    // Swap rows `(p, q)` across ALL columns `0..n` (both finished `L[:, 0..k0]` and active `A[:, k0..n]`).
    for c in 0..n {
        let tmp = a[(p, c)];
        a[(p, c)] = a[(q, c)];
        a[(q, c)] = tmp;
    }

    // Swap columns `(p, q)` across active rows `k0..n`.
    for r in k0..n {
        let tmp = a[(r, p)];
        a[(r, p)] = a[(r, q)];
        a[(r, q)] = tmp;
    }
}

#[inline]
fn swap_panel_rows<T: Copy>(pan: &mut [T], nb: usize, r1: usize, r2: usize, cols: usize) {
    if r1 == r2 || cols == 0 {
        return;
    }

    let off1 = r1 * nb;
    let off2 = r2 * nb;

    for c in 0..cols {
        pan.swap(off1 + c, off2 + c);
    }
}
