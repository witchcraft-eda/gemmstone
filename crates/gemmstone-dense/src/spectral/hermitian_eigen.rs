//! Real symmetric and complex Hermitian eigendecomposition
//! `A = V diag(λ) Vᴴ`
//! via unitary Householder tridiagonalization (`dsytd2` / `zhetd2`), unit-modulus phase gauge
//! reduction to a strictly real symmetric tridiagonal matrix, and implicit Wilkinson-shift QL
//! iteration (`dsteqr` / `zsteqr`).
//!
//! Supports `f32`, `f64`, `Complex<f32>`, and `Complex<f64>`, reads only the selected triangle
//! ([`Side::Lower`] or [`Side::Upper`]), normalizes extreme matrix magnitudes to prevent
//! intermediate overflow/underflow, and sorts real eigenvalues in ascending order with matching
//! orthonormal/unitary eigenvector columns in `V`.
use super::bdcsvd::{apply_real_right_gemm_into, apply_real_right_gemm_scratch_req};
use super::hermitian_dc::{tridiag_dc_scratch_req, tridiag_eig_dc_into};
use super::mrrr::{EigenRange, MrrrOptions, tridiag_mrrr, validate_mrrr_args};
use crate::equilibrate::checked_div_field;
use crate::error::{Side, SolveError};
use crate::givens::Givens;
use crate::householder::{
    apply_householder_left, apply_wy_block_left, apply_wy_sequence_left, householder_column,
    wy_scratch_req,
};
use crate::mat::Mat;
use alloc::vec::Vec;
use gemmstone_core::Arithmetic;
use gemmstone_core::Float;
use gemmstone_core::Magnitude;
use gemmstone_core::{
    Elementary, Executor, KernelReal, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut,
    MemStack, One, StackReq, Zero,
};
use gemmstone_kernels::{Accum, HerkTrans, her2k, her2k_scratch_req};

const HERM_BLOCK: usize = 32;
const HERM_BLOCK_THRESHOLD: usize = 64;

/// Tridiagonal eigensolver strategy for [`HermitianEigen::compute_with_algorithm`] and
/// [`HermitianEigenWorkspace::compute_with_algorithm`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HermitianEigenAlgorithm {
    /// Automatic selection: uses Level-3 Divide-and-Conquer (`dsyevd` / `dstedc`) for `n >= 64`,
    /// and implicit Wilkinson-shift QL/QR (`dsteqr`) for smaller matrices.
    #[default]
    Auto,
    /// Force Level-3 Divide-and-Conquer (`dsyevd` / `dstedc`) with BLAS-3 GEMM eigenvector
    /// back-transformation.
    DivideAndConquer,
    /// Force implicit Wilkinson-shift QL/QR (`dsteqr`).
    Qr,
    /// Force Multiple Relatively Robust Representations (`MRRR` / `dsyevr`).
    Mrrr,
}

/// Real symmetric / complex Hermitian eigendecomposition `A = V Λ Vᴴ`
/// (`T: KernelScalar`, supporting `f32`, `f64`, `Complex<f32>`, and `Complex<f64>`).
///
/// Eigenvalues are real (`&[T::Real]`) sorted in ascending order, and `V` (`Mat<T>`) is
/// orthogonal (real `T`) or unitary (complex `T`) with `Vᴴ V = I`.
///
/// Reuse storage through [`HermitianEigenWorkspace`].
#[derive(Clone, Debug)]
pub struct HermitianEigen<T: KernelScalar> {
    eigenvalues: Vec<T::Real>,
    eigenvectors: Mat<T>,
}

impl<T: KernelScalar> HermitianEigen<T> {
    /// Construct an empty [`HermitianEigen<T>`] workspace ready for [`HermitianEigenWorkspace::compute`]
    /// with **zero heap allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            eigenvalues: Vec::new(),
            eigenvectors: Mat::empty(),
        }
    }

    /// Workspace requirement for [`Self::compute`] and [`HermitianEigenWorkspace::compute`].
    pub fn compute_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        Self::compute_scratch_req_with_algorithm(n, HermitianEigenAlgorithm::Auto, exec)
    }

    /// Workspace requirement for [`Self::compute_with_algorithm`] and
    /// [`HermitianEigenWorkspace::compute_with_algorithm`].
    pub fn compute_scratch_req_with_algorithm(
        n: usize,
        algorithm: HermitianEigenAlgorithm,
        exec: Executor<'_>,
    ) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }

        let base = StackReq::new_aligned::<T::Real>(n, LANE_ALIGN)
            .and(StackReq::new_aligned::<T::Real>(n, LANE_ALIGN))
            .and(StackReq::new_aligned::<T>(n, LANE_ALIGN))
            .and(StackReq::new_aligned::<T>(n, LANE_ALIGN));

        let mut phase_extra = StackReq::EMPTY;

        if n >= HERM_BLOCK_THRESHOLD {
            let panel_elems = n.saturating_mul(HERM_BLOCK);
            let tridiag_req = StackReq::new_aligned::<T>(panel_elems, LANE_ALIGN)
                .and(StackReq::new_aligned::<T>(panel_elems, LANE_ALIGN))
                .and(her2k_scratch_req::<T>(n, HERM_BLOCK, exec));
            let wy_q_req = StackReq::new_aligned::<T>(panel_elems, LANE_ALIGN)
                .and(wy_scratch_req::<T>(n, HERM_BLOCK, n, exec));
            phase_extra = phase_extra.or(tridiag_req).or(wy_q_req);
        }

        let use_dc = matches!(algorithm, HermitianEigenAlgorithm::DivideAndConquer)
            || (matches!(algorithm, HermitianEigenAlgorithm::Auto) && n >= HERM_BLOCK_THRESHOLD);

        if use_dc {
            let q_tri_req = StackReq::new_aligned::<T::Real>(n.saturating_mul(n), LANE_ALIGN);
            let dc_phase = tridiag_dc_scratch_req::<T::Real>(n, exec)
                .or(apply_real_right_gemm_scratch_req::<T>(n, n, exec));
            phase_extra = phase_extra.or(q_tri_req.and(dc_phase));
        }

        base.and(phase_extra)
    }

    /// Compute the symmetric / Hermitian eigendecomposition of `mat`, reading only `side`,
    /// with internally managed scratch memory on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, contains non-finite entries or non-real
    /// diagonal entries, allocation fails, scaling overflows, or the eigensolver fails to
    /// converge.
    pub fn new(mat: MatrixView<'_, T>, side: Side) -> Result<Self, SolveError> {
        Self::compute(mat, side, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Compute the symmetric / Hermitian eigendecomposition of `mat`, reading only `side`.
    ///
    /// Eigenvalues are returned in ascending order; column `j` of [`Self::eigenvectors`]
    /// is the unit eigenvector corresponding to `self.eigenvalues()[j]`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, contains non-finite entries or non-real
    /// diagonal entries, scratch is insufficient, allocation fails, execution is cancelled, or
    /// the tridiagonal QR iteration fails to converge.
    pub fn compute<'s>(
        mat: MatrixView<'_, T>,
        side: Side,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        Self::compute_with_algorithm(mat, side, HermitianEigenAlgorithm::Auto, exec, scratch)
    }

    /// Compute the symmetric / Hermitian eigendecomposition of `mat` with an explicit
    /// [`HermitianEigenAlgorithm`] (`DivideAndConquer` / `Qr` / `Mrrr` / `Auto`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, contains non-finite entries or non-real
    /// diagonal entries, scratch is insufficient, allocation fails, execution is cancelled, or
    /// the tridiagonal eigensolver fails to converge.
    pub fn compute_with_algorithm<'s>(
        mat: MatrixView<'_, T>,
        side: Side,
        algorithm: HermitianEigenAlgorithm,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        if matches!(algorithm, HermitianEigenAlgorithm::Mrrr) {
            return Self::compute_range(
                mat,
                side,
                EigenRange::All,
                MrrrOptions::default(),
                exec,
                scratch,
            );
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::compute_scratch_req_with_algorithm(
            mat.nrows(),
            algorithm,
            exec,
        ))?;
        let mut out = Self::empty();
        out.compute_into_with_algorithm(mat, side, algorithm, exec, stack)?;
        Ok(out)
    }

    /// Compute a full or partial spectrum of `mat` (`EigenRange::All`, closed value interval
    /// `EigenRange::Value { low, high }`, or 0-based inclusive index range
    /// `EigenRange::Index { first, last }`) via `MRRR` (`dsyevr` / `dstemr`).
    ///
    /// Computes ONLY the `k` requested tridiagonal eigenvectors in $O(n k)$ time and
    /// back-transforms ONLY those `k` vectors through the unitary Householder reflectors in
    /// $O(n^2 k)$ time, returning `eigenvalues` of length `k` and `eigenvectors` of shape `n × k`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, `range` or `options` are invalid, `mat`
    /// contains non-finite entries or non-real diagonals, scratch is insufficient, allocation
    /// fails, or execution is cancelled.
    pub fn compute_range<'s>(
        mat: MatrixView<'_, T>,
        side: Side,
        range: EigenRange<T::Real>,
        options: MrrrOptions<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = mat.nrows();
        validate_mrrr_args(n, range, options)?;

        if n == 0 {
            return Ok(Self {
                eigenvalues: Vec::new(),
                eigenvectors: Mat::zeros(0, 0),
            });
        }

        let mut scratch = scratch.into();
        let req = Self::compute_scratch_req_with_algorithm(n, HermitianEigenAlgorithm::Qr, exec);
        let stack = scratch.try_as_stack(req)?;

        let mut h_work = Mat::<T>::try_zeros(n, n)?;
        let (max_herm, diagonal) = validate_and_mirror_hermitian(mat, side, &mut h_work)?;

        if n == 1 {
            let ev = h_work[(0, 0)].real();
            let keep = match range {
                EigenRange::All | EigenRange::Index { .. } => true,
                EigenRange::Value { low, high } => ev >= low && ev <= high,
            };

            if keep {
                let mut v = Mat::<T>::zeros(1, 1);
                v[(0, 0)] = T::ONE;
                return Ok(Self {
                    eigenvalues: alloc::vec![ev],
                    eigenvectors: v,
                });
            }

            return Ok(Self {
                eigenvalues: Vec::new(),
                eigenvectors: Mat::zeros(1, 0),
            });
        }

        if max_herm == T::Real::ZERO {
            let mut full_eigs = alloc::vec![T::Real::ZERO; n];
            let mut full_vecs = Mat::<T>::identity(n);
            return filter_diagonal_range(&mut full_eigs, &mut full_vecs, range);
        }

        if diagonal {
            let mut full_eigs = Vec::with_capacity(n);
            let mut full_vecs = Mat::<T>::identity(n);

            for i in 0..n {
                full_eigs.push(h_work[(i, i)].real());
            }

            for i in 0..(n - 1) {
                let mut min_idx = i;
                let mut min_val = full_eigs[i];

                for (j, &val) in full_eigs.iter().enumerate().skip(i + 1) {
                    if val < min_val {
                        min_idx = j;
                        min_val = val;
                    }
                }

                if min_idx != i {
                    full_eigs.swap(i, min_idx);

                    for r in 0..n {
                        let tmp = full_vecs[(r, i)];
                        full_vecs[(r, i)] = full_vecs[(r, min_idx)];
                        full_vecs[(r, min_idx)] = tmp;
                    }
                }
            }

            return filter_diagonal_range(&mut full_eigs, &mut full_vecs, range);
        }

        if !max_herm.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        let scale_t = T::from_real(max_herm);

        for i in 0..n {
            for j in 0..n {
                h_work[(i, j)] = checked_div_field(h_work[(i, j)], scale_t)?;
            }
        }

        let (mut d, stack) = stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut e, stack) = stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut tau, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut work, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        let last_phase = tridiagonalize_hermitian(
            &mut h_work,
            &mut d,
            &mut e,
            &mut tau,
            &mut work,
            exec,
            stack,
        )?;

        let scaled_range = match range {
            EigenRange::All => EigenRange::All,
            EigenRange::Index { first, last } => EigenRange::Index { first, last },
            EigenRange::Value { low, high } => EigenRange::Value {
                low: KernelScalar::div_fast(low, max_herm),
                high: KernelScalar::div_fast(high, max_herm),
            },
        };
        let scaled_opts = MrrrOptions {
            abstol: options.abstol.map(|a| KernelScalar::div_fast(a, max_herm)),
            rel_gap_tol: options.rel_gap_tol,
        };

        let (mut eigs_scaled, z_real) =
            tridiag_mrrr(&d[..n], &e[..(n - 1)], scaled_range, scaled_opts, exec)?;

        let k = eigs_scaled.len();
        let mut v_out = Mat::<T>::try_zeros(n, k)?;

        if k > 0 {
            for r in 0..(n - 1) {
                for j in 0..k {
                    v_out[(r, j)] = T::from_real(z_real[(r, j)]);
                }
            }

            for j in 0..k {
                v_out[(n - 1, j)] = last_phase.scale(z_real[(n - 1, j)]);
            }

            if n > 2 {
                let h_factors = h_work.view().slice(1..n, 0..(n - 2))?;
                let v_sub = v_out.view_mut().into_slice(1..n, 0..k)?;
                let use_wy = n >= HERM_BLOCK_THRESHOLD
                    && stack.can_hold(wy_scratch_req::<T>(n - 1, HERM_BLOCK, k, exec));
                apply_wy_sequence_left(
                    h_factors,
                    &tau[..(n - 2)],
                    v_sub,
                    false,
                    HERM_BLOCK,
                    use_wy,
                    exec,
                    stack,
                )?;
            }
        }

        for lam in &mut eigs_scaled {
            let scaled = *lam * max_herm;

            if !scaled.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            *lam = scaled;
        }

        Ok(Self {
            eigenvalues: eigs_scaled,
            eigenvectors: v_out,
        })
    }

    /// Compute the symmetric / Hermitian eigendecomposition of `mat` into `self`, reading only `side`,
    /// reusing owned `eigenvalues` and `eigenvectors` buffers with **zero heap allocations**
    /// whenever physical capacities are `>= (n, n * n)`.
    fn compute_into_with_algorithm(
        &mut self,
        mat: MatrixView<'_, T>,
        side: Side,
        algorithm: HermitianEigenAlgorithm,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = mat.nrows();
        if n == 0 {
            self.eigenvalues.clear();
            self.eigenvectors.try_resize_zeros(0, 0)?;
            return Ok(());
        }

        // 1. Validate finiteness on the active triangle and mirror Hermiticity into `eigenvectors`.
        crate::owned::reserve(&mut self.eigenvalues, n)?;
        self.eigenvectors.try_resize_zeros(n, n)?;
        let q = &mut self.eigenvectors;
        let mut max_herm = T::Real::ZERO;
        let mut diagonal = true;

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
                            if ra > max_herm {
                                max_herm = ra;
                            }
                            q[(i, i)] = T::from_real(v.real());
                        } else {
                            diagonal &= v == T::ZERO;
                            let a = v.abs();
                            if a > max_herm {
                                max_herm = a;
                            }
                            q[(i, j)] = v;
                            q[(j, i)] = v.conj();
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
                            if ra > max_herm {
                                max_herm = ra;
                            }
                            q[(i, i)] = T::from_real(v.real());
                        } else {
                            diagonal &= v == T::ZERO;
                            let a = v.abs();
                            if a > max_herm {
                                max_herm = a;
                            }
                            q[(i, j)] = v;
                            q[(j, i)] = v.conj();
                        }
                    }
                }
            }
        }

        // Reject genuinely non-real complex diagonals while projecting O(eps) roundoff cleanly.
        let imag_tol_factor = T::Real::from_usize(n.saturating_mul(64)).unwrap_or(T::Real::ONE);
        let diag_imag_tol = T::Real::EPSILON * imag_tol_factor * max_herm;
        for i in 0..n {
            if mat[(i, i)].imag().abs() > diag_imag_tol {
                return Err(SolveError::NotHermitian);
            }
        }

        if n == 1 {
            let ev = q[(0, 0)].real();
            self.eigenvalues.clear();
            self.eigenvalues.push(ev);
            q[(0, 0)] = T::ONE;
            return Ok(());
        }
        if max_herm == T::Real::ZERO {
            self.eigenvalues.clear();
            self.eigenvalues.resize(n, T::Real::ZERO);
            q.try_resize_identity(n)?;
            return Ok(());
        }

        // A diagonal matrix needs only sorting, so retain its full range.
        if diagonal {
            max_herm = T::Real::ONE;
        } else {
            if !max_herm.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            let scale_t = T::from_real(max_herm);
            for i in 0..n {
                for j in 0..n {
                    q[(i, j)] = checked_div_field(q[(i, j)], scale_t)?;
                }
            }
        }

        let (mut d, stack) = stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut e, stack) = stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut tau, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut work, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        let half = T::Real::from_f64(0.5);
        let two = T::Real::from_f64(2.0);

        // 2. Unitary Householder tridiagonalization: Level-3 blocked panel `dsytrd` / `zhetrd`
        //    (`NB = 32` for `n >= 64`) followed by unblocked cleanup (`dsytd2` / `zhetd2`).
        let mut k_start = 0usize;
        if n >= HERM_BLOCK_THRESHOLD {
            let panel_elems = n.saturating_mul(HERM_BLOCK);
            let tridiag_req = StackReq::new_aligned::<T>(panel_elems, LANE_ALIGN)
                .and(StackReq::new_aligned::<T>(panel_elems, LANE_ALIGN))
                .and(her2k_scratch_req::<T>(n, HERM_BLOCK, exec));
            if stack.can_hold(tridiag_req) {
                while n - k_start > HERM_BLOCK + 2 {
                    exec.check_cancelled()?;
                    let k0 = k_start;
                    let nb = HERM_BLOCK;
                    let m_panel = n - k0;
                    let (mut v_buf, sub_stack) =
                        stack.make_aligned_with::<T>(m_panel * nb, LANE_ALIGN, |_| T::ZERO);
                    let (mut w_buf, sub_stack) =
                        sub_stack.make_aligned_with::<T>(m_panel * nb, LANE_ALIGN, |_| T::ZERO);

                    for j in 0..nb {
                        let k = k0 + j;
                        // Lazy update of column `k` (`rows (k0 + j)..n`) from panel steps `0..j`.
                        if j > 0 {
                            for r in j..m_panel {
                                let mut val = q[(k0 + r, k)];
                                for p in 0..j {
                                    let vrp = v_buf[r * nb + p];
                                    let wjp_c = w_buf[j * nb + p].conj();
                                    let wrp = w_buf[r * nb + p];
                                    let vjp_c = v_buf[j * nb + p].conj();
                                    val -= KernelScalar::mul_fast(vrp, wjp_c)
                                        + KernelScalar::mul_fast(wrp, vjp_c);
                                }
                                q[(k0 + r, k)] = if r == j {
                                    T::from_real(val.real())
                                } else {
                                    val
                                };
                            }
                        }

                        let tk = householder_column(q.view_mut(), k + 1, k)?;
                        tau[k] = tk;
                        e[k] = q[(k + 1, k)].real();

                        if tk != T::ZERO {
                            v_buf[(j + 1) * nb + j] = T::ONE;
                            for r in (j + 2)..m_panel {
                                v_buf[r * nb + j] = q[(k0 + r, k)];
                            }

                            // Compute u = A_sub[(j+1).., (j+1)..] * v_j into `work[(j+1)..m_panel]`.
                            let q_view = q.view();
                            for r in (j + 1)..m_panel {
                                let row = q_view.row(k0 + r)?;
                                let mut sum = T::ZERO;
                                if let Some(rs) = row.as_slice() {
                                    let seg = &rs[(k0 + j + 1)..n];
                                    for (idx, &aij) in seg.iter().enumerate() {
                                        let vc = v_buf[(j + 1 + idx) * nb + j];
                                        sum = gemmstone_core::Arithmetic::mul_add(aij, vc, sum);
                                    }
                                } else {
                                    for c in (j + 1)..m_panel {
                                        let vc = v_buf[c * nb + j];
                                        sum = gemmstone_core::Arithmetic::mul_add(
                                            q[(k0 + r, k0 + c)],
                                            vc,
                                            sum,
                                        );
                                    }
                                }
                                work[r] = sum;
                            }

                            // Subtract deferred rank-2 contributions `- (V W^H + W V^H) v_j`.
                            for p in 0..j {
                                let mut s1 = T::ZERO;
                                let mut s2 = T::ZERO;
                                for r in (j + 1)..m_panel {
                                    let vrj = v_buf[r * nb + j];
                                    s1 = gemmstone_core::Arithmetic::mul_add(
                                        w_buf[r * nb + p].conj(),
                                        vrj,
                                        s1,
                                    );
                                    s2 = gemmstone_core::Arithmetic::mul_add(
                                        v_buf[r * nb + p].conj(),
                                        vrj,
                                        s2,
                                    );
                                }
                                for r in (j + 1)..m_panel {
                                    work[r] -= KernelScalar::mul_fast(v_buf[r * nb + p], s1)
                                        + KernelScalar::mul_fast(w_buf[r * nb + p], s2);
                                }
                            }

                            let mut vh_u = T::ZERO;
                            for r in (j + 1)..m_panel {
                                vh_u = gemmstone_core::Arithmetic::mul_add(
                                    v_buf[r * nb + j].conj(),
                                    work[r],
                                    vh_u,
                                );
                            }
                            let alpha = -half * tk.abs_sq() * vh_u.real();
                            let tk_conj = tk.conj();
                            for r in (j + 1)..m_panel {
                                let vr = v_buf[r * nb + j];
                                w_buf[r * nb + j] =
                                    KernelScalar::mul_fast(tk_conj, work[r]) + vr.scale(alpha);
                            }
                        }
                    }

                    // Trailing Level-3 Hermitian rank-2k update:
                    // `A_22 <- A_22 - V_2 * W_2^H - W_2 * V_2^H` (half the FLOPs of two full GEMMs).
                    let rem = m_panel - nb;
                    let v2 =
                        MatrixView::from_row_major(&v_buf[(nb * nb)..(m_panel * nb)], rem, nb)?;
                    let w2 =
                        MatrixView::from_row_major(&w_buf[(nb * nb)..(m_panel * nb)], rem, nb)?;
                    let mut a22 = q.view_mut().into_slice((k0 + nb)..n, (k0 + nb)..n)?;
                    her2k(
                        Side::Lower,
                        HerkTrans::NoTrans,
                        v2,
                        w2,
                        a22.reborrow(),
                        Accum::Add,
                        -T::ONE,
                        exec,
                        sub_stack,
                    )?;
                    // Mirror lower triangle into upper triangle for contiguous panel matvecs.
                    for c in 0..rem {
                        for r in (c + 1)..rem {
                            a22[(c, r)] = a22[(r, c)].conj();
                        }
                    }

                    k_start += nb;
                }
            }
        }

        for k in k_start..n.saturating_sub(2) {
            let tk = householder_column(q.view_mut(), k + 1, k)?;
            tau[k] = tk;
            e[k] = q[(k + 1, k)].real();

            if tk != T::ZERO {
                let m_k = n - 1 - k;
                // Compute u = A_{22} * v into `work[0..m_k]`, with v = [1; q[(k+2)..n, k]].
                for r in 0..m_k {
                    let mut sum = q[(k + 1 + r, k + 1)];
                    for c in 1..m_k {
                        let vc = q[(k + 1 + c, k)];
                        sum =
                            gemmstone_core::Arithmetic::mul_add(q[(k + 1 + r, k + 1 + c)], vc, sum);
                    }
                    work[r] = sum;
                }

                // gamma = Re(v^H * u), alpha = -0.5 * |tau|^2 * gamma
                let mut vh_u = work[0];
                for r in 1..m_k {
                    let vr = q[(k + 1 + r, k)];
                    vh_u = gemmstone_core::Arithmetic::mul_add(vr.conj(), work[r], vh_u);
                }
                let alpha = -half * tk.abs_sq() * vh_u.real();
                let tk_conj = tk.conj();

                // Overwrite `work[0..m_k]` with w = conj(tau) * u + alpha * v.
                work[0] = KernelScalar::mul_fast(tk_conj, work[0]) + T::from_real(alpha);
                for r in 1..m_k {
                    let vr = q[(k + 1 + r, k)];
                    work[r] = KernelScalar::mul_fast(tk_conj, work[r]) + vr.scale(alpha);
                }

                // Hermitian rank-2 update: A_{22} -= v * w^H + w * v^H.
                for r in 0..m_k {
                    let vr = if r == 0 { T::ONE } else { q[(k + 1 + r, k)] };
                    let wr = work[r];
                    for c in 0..r {
                        let vc = if c == 0 { T::ONE } else { q[(k + 1 + c, k)] };
                        let wc = work[c];
                        let delta = KernelScalar::mul_fast(vr, wc.conj())
                            + KernelScalar::mul_fast(wr, vc.conj());
                        let updated = q[(k + 1 + r, k + 1 + c)] - delta;
                        q[(k + 1 + r, k + 1 + c)] = updated;
                        q[(k + 1 + c, k + 1 + r)] = updated.conj();
                    }
                    let diag_delta = two * KernelScalar::mul_fast(vr, wr.conj()).real();
                    let updated_diag = q[(k + 1 + r, k + 1 + r)].real() - diag_delta;
                    q[(k + 1 + r, k + 1 + r)] = T::from_real(updated_diag);
                }
            }
        }

        for i in 0..n {
            d[i] = q[(i, i)].real();
        }
        let last_sub = q[(n - 1, n - 2)];
        let last_phase = if last_sub.imag() == T::Real::ZERO {
            e[n - 2] = last_sub.real();
            T::ONE
        } else {
            let r = last_sub.abs();
            e[n - 2] = r;
            if r > T::Real::ZERO {
                let p = KernelScalar::div_fast(last_sub, T::from_real(r));
                if p.is_finite() { p } else { T::ONE }
            } else {
                T::ONE
            }
        };
        e[n - 1] = T::Real::ZERO;

        // 3. Accumulate unitary `Q_1 * D` in place inside `q` (`dorgtr` / `zungtr`), using
        //    blocked Compact-WY GEMM panels (`NB = 32`) when `n >= 64`.
        let wy_q_req = StackReq::new_aligned::<T>(n.saturating_mul(HERM_BLOCK), LANE_ALIGN)
            .and(wy_scratch_req::<T>(n, HERM_BLOCK, n, exec));
        if n >= HERM_BLOCK_THRESHOLD && stack.can_hold(wy_q_req) {
            let n_refl = n - 2;
            let m_sub = n - 1;
            for k in (0..n_refl).rev() {
                for r in (k + 2)..n {
                    q[(r, k + 1)] = q[(r, k)];
                }
            }
            q[(0, 0)] = T::ONE;
            for i in 1..n {
                q[(i, 0)] = T::ZERO;
                q[(0, i)] = T::ZERO;
            }
            for r in 1..(n - 1) {
                q[(r, n - 1)] = T::ZERO;
            }
            q[(n - 1, n - 1)] = last_phase;

            let mut m_mat = q.view_mut().into_slice(1..n, 1..n)?;
            let num_blocks = n_refl.div_ceil(HERM_BLOCK);
            for b in (0..num_blocks).rev() {
                let b_start = b * HERM_BLOCK;
                let b_end = (b_start + HERM_BLOCK).min(n_refl);
                let kb = b_end - b_start;
                let rem_m = m_sub - b_start;
                let (p_buf, sub_stack) =
                    stack.make_aligned_with::<T>(rem_m * kb, LANE_ALIGN, |idx| {
                        m_mat[(b_start + idx / kb, b_start + idx % kb)]
                    });
                for r in 0..m_sub {
                    for c in b_start..b_end {
                        m_mat[(r, c)] = if r == c { T::ONE } else { T::ZERO };
                    }
                }
                let p_view = MatrixView::from_row_major(&p_buf, rem_m, kb)?;
                let dst = m_mat.slice_mut(b_start..m_sub, b_start..m_sub)?;
                apply_wy_block_left(p_view, &tau[b_start..b_end], dst, false, exec, sub_stack)?;
            }
        } else {
            q[(n - 1, n - 1)] = last_phase;
            q[(n - 2, n - 1)] = T::ZERO;
            q[(n - 1, n - 2)] = T::ZERO;
            q[(n - 2, n - 2)] = T::ONE;

            for k in (0..n.saturating_sub(2)).rev() {
                let tk_conj = tau[k].conj();
                if tk_conj != T::ZERO {
                    let m_k = n - 1 - k;
                    let (left, right) = q.view_mut().split_at_columns(k + 1)?;
                    let v_tail = left.as_view().slice((k + 2)..n, k..(k + 1))?.column(0)?;
                    let dst = right.into_slice((k + 1)..n, 0..m_k)?;
                    apply_householder_left(v_tail, tk_conj, dst, &mut work[..m_k])?;
                }
                q[(k, k)] = T::ONE;
                for j in (k + 1)..n {
                    q[(k, j)] = T::ZERO;
                    q[(j, k)] = T::ZERO;
                }
            }
        }

        // 4. Solve real symmetric tridiagonal `(d, e)`:
        //    Level-3 Divide-and-Conquer (`dstedc`) or implicit Wilkinson-shift QL/QR (`dsteqr`).
        let use_dc = match algorithm {
            HermitianEigenAlgorithm::DivideAndConquer => true,
            HermitianEigenAlgorithm::Qr => false,
            HermitianEigenAlgorithm::Auto => n >= HERM_BLOCK_THRESHOLD,
            HermitianEigenAlgorithm::Mrrr => false,
        };

        let dc_req = StackReq::new_aligned::<T::Real>(n.saturating_mul(n), LANE_ALIGN).and(
            tridiag_dc_scratch_req::<T::Real>(n, exec)
                .or(apply_real_right_gemm_scratch_req::<T>(n, n, exec)),
        );

        if use_dc && stack.can_hold(dc_req) {
            let (mut q_tri_buf, stack) =
                stack.make_aligned_with::<T::Real>(n * n, LANE_ALIGN, |_| T::Real::ZERO);

            {
                let q_tri_mut = MatrixViewMut::from_row_major(&mut q_tri_buf, n, n)?;
                tridiag_eig_dc_into(&mut d[..n], &mut e[..n - 1], q_tri_mut, exec, stack)?;
            }

            let q_tri_view = MatrixView::from_row_major(&q_tri_buf, n, n)?;
            apply_real_right_gemm_into(q.view_mut(), q_tri_view, exec, stack)?;
        } else {
            tridiag_ql_qr_in_place(&mut d[..n], &mut e[..n], q.view_mut(), exec)?;
        }

        // 5. Rescale eigenvalues into `self.eigenvalues` and sort ascending alongside eigenvector columns.
        self.eigenvalues.clear();

        for &val in d.iter().take(n) {
            let scaled = val * max_herm;
            if !scaled.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            self.eigenvalues.push(scaled);
        }

        for i in 0..(n - 1) {
            let mut min_idx = i;
            let mut min_val = self.eigenvalues[i];
            for (j, &val) in self.eigenvalues.iter().enumerate().skip(i + 1) {
                if val < min_val {
                    min_idx = j;
                    min_val = val;
                }
            }
            if min_idx != i {
                self.eigenvalues.swap(i, min_idx);
                for k in 0..n {
                    let tmp = q[(k, i)];
                    q[(k, i)] = q[(k, min_idx)];
                    q[(k, min_idx)] = tmp;
                }
            }
        }

        Ok(())
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.eigenvectors.nrows()
    }

    /// Number of computed eigenpairs (`n` for full decompositions, `k <= n` for partial ranges).
    #[inline]
    pub fn num_eigenvalues(&self) -> usize {
        self.eigenvalues.len()
    }

    /// Real eigenvalues sorted in ascending order.
    #[inline]
    pub fn eigenvalues(&self) -> &[T::Real] {
        &self.eigenvalues
    }

    /// Orthonormal / unitary eigenvector matrix `V` whose column `j` corresponds to `eigenvalues()[j]`.
    #[inline]
    pub fn eigenvectors(&self) -> MatrixView<'_, T> {
        self.eigenvectors.view()
    }

    /// Consume `self` and return `(eigenvalues, eigenvectors)`.
    #[inline]
    pub fn into_parts(self) -> (Vec<T::Real>, Mat<T>) {
        (self.eigenvalues, self.eigenvectors)
    }

    /// Reconstruct the nearest symmetric/Hermitian matrix `V diag(max(λ_k, min_eig)) Vᴴ`
    /// with eigenvalues clamped below at `min_eig`.
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `min_eig` is non-finite, or
    /// [`SolveError::OutOfRange`] if any reconstructed entry overflows.
    pub fn reconstruct_clamped(&self, min_eig: T::Real) -> Result<Mat<T>, SolveError> {
        if !min_eig.is_finite() {
            return Err(SolveError::InvalidOption {
                name: "min_eig",
                requirement: "finite",
            });
        }
        let n = self.eigenvalues.len();
        let mut out = Mat::<T>::zeros(n, n);
        let v = self.eigenvectors.view();
        for i in 0..n {
            for j in 0..=i {
                let mut sum = T::ZERO;
                for (k, &lam) in self.eigenvalues.iter().enumerate() {
                    let clamped = if lam > min_eig { lam } else { min_eig };
                    let term = v[(i, k)].scale(clamped);
                    sum = gemmstone_core::Arithmetic::mul_add(term, v[(j, k)].conj(), sum);
                }
                if !sum.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                if i == j {
                    out[(i, i)] = T::from_real(sum.real());
                } else {
                    out[(i, j)] = sum;
                    out[(j, i)] = sum.conj();
                }
            }
        }
        Ok(out)
    }

    /// Project a symmetric/Hermitian matrix `mat` (reading only `side`) onto the positive
    /// semi-definite cone `{ X = Xᴴ : λ_min(X) >= min_eig }` in Frobenius and spectral norm.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `min_eig` is negative or non-finite, eigendecomposition fails,
    /// or reconstruction overflows.
    pub fn project_psd(
        mat: MatrixView<'_, T>,
        side: Side,
        min_eig: T::Real,
    ) -> Result<Mat<T>, SolveError> {
        Self::project_psd_with_scratch(
            mat,
            side,
            min_eig,
            Executor::Seq,
            &mut crate::owned::scratch(),
        )
    }

    /// Executor- and scratch-aware counterpart of [`Self::project_psd`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `min_eig` is negative or non-finite, [`Self::compute`] fails, or
    /// [`Self::reconstruct_clamped`] overflows.
    pub fn project_psd_with_scratch<'s>(
        mat: MatrixView<'_, T>,
        side: Side,
        min_eig: T::Real,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Mat<T>, SolveError> {
        if !min_eig.is_finite() || min_eig < T::Real::ZERO {
            return Err(SolveError::InvalidOption {
                name: "min_eig",
                requirement: "finite and nonnegative",
            });
        }
        let eig = Self::compute(mat, side, exec, scratch)?;
        eig.reconstruct_clamped(min_eig)
    }
}

/// Real symmetric tridiagonal implicit QL/QR solver (`dsteqr`) used by [`super::hermitian_dc`]
/// base cases.
pub(super) fn tridiag_ql_qr_real<R: KernelReal>(
    d: &mut [R],
    e: &mut [R],
    q: MatrixViewMut<'_, R>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    tridiag_ql_qr_in_place::<R>(d, e, q, exec)
}

/// Implicit Wilkinson-shift QL/QR iteration (`dsteqr` / `zsteqr`) on real symmetric tridiagonal
/// `(d[0..n], e[0..n-1])`, accumulating real orthogonal Givens rotations into columns of `q`.
fn tridiag_ql_qr_in_place<T: KernelScalar>(
    d: &mut [T::Real],
    e: &mut [T::Real],
    mut q: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = d.len();

    if n <= 1 {
        return Ok(());
    }

    let q_rows = q.nrows();
    let eps = T::Real::EPSILON;
    let eps2 = eps * eps;
    let safmin = T::Real::MIN_POSITIVE;
    let safmax = KernelScalar::div_fast(T::Real::ONE, safmin);
    let two = T::Real::from_f64(2.0);
    let three = T::Real::from_f64(3.0);
    let ssfmax = KernelScalar::div_fast(safmax.sqrt(), three);
    let ssfmin = KernelScalar::div_fast(safmin.sqrt(), eps2);
    let max_total_iter = 30usize.saturating_mul(n);
    let mut total_iter = 0usize;

    let mut l1 = 0usize;

    while l1 < n {
        exec.check_cancelled()?;

        if l1 > 0 {
            e[l1 - 1] = T::Real::ZERO;
        }

        let mut m_split = n - 1;

        for m in l1..(n - 1) {
            let em = e[m].abs();

            if em == T::Real::ZERO {
                m_split = m;
                break;
            }

            if em <= eps * d[m].abs().sqrt() * d[m + 1].abs().sqrt() {
                e[m] = T::Real::ZERO;
                m_split = m;
                break;
            }
        }

        let lsv = l1;
        let lendsv = m_split;
        l1 = m_split + 1;

        if lendsv == lsv {
            continue;
        }

        let mut anorm = T::Real::ZERO;

        for i in lsv..=lendsv {
            anorm = anorm.max(d[i].abs());

            if i < lendsv {
                anorm = anorm.max(e[i].abs());
            }
        }

        if anorm == T::Real::ZERO {
            continue;
        }

        let mut block_scale = T::Real::ONE;

        if anorm > ssfmax {
            block_scale = KernelScalar::div_fast(anorm, ssfmax);
            let inv = KernelScalar::div_fast(ssfmax, anorm);

            for i in lsv..=lendsv {
                d[i] *= inv;

                if i < lendsv {
                    e[i] *= inv;
                }
            }
        } else if anorm < ssfmin {
            block_scale = KernelScalar::div_fast(anorm, ssfmin);
            let mul = KernelScalar::div_fast(ssfmin, anorm);

            for i in lsv..=lendsv {
                d[i] *= mul;

                if i < lendsv {
                    e[i] *= mul;
                }
            }
        }

        if d[lendsv].abs() >= d[lsv].abs() {
            let mut l = lsv;
            let lend = lendsv;

            while l <= lend {
                exec.check_cancelled()?;
                let mut m = lend;

                for idx in l..lend {
                    let tst = e[idx] * e[idx];

                    if tst <= (eps2 * d[idx].abs()) * d[idx + 1].abs() + safmin {
                        e[idx] = T::Real::ZERO;
                        m = idx;
                        break;
                    }
                }

                if m == l {
                    l += 1;
                    continue;
                }

                if m == l + 1 {
                    let (rt1, rt2, cs1, sn1) = laev2_real(d[l], e[l], d[l + 1]);
                    Givens::<T>::from_real(cs1, -sn1).apply_cols(q.reborrow(), l, l + 1, 0..q_rows);
                    d[l] = rt1;
                    d[l + 1] = rt2;
                    e[l] = T::Real::ZERO;
                    l += 2;
                    continue;
                }

                if total_iter >= max_total_iter {
                    return Err(SolveError::ConvergenceFailure);
                }

                total_iter += 1;

                let el = e[l];
                let dl_diff = d[l + 1] - d[l];
                let shift_corr = {
                    let p = KernelScalar::div_fast(dl_diff, two * el);

                    if p.is_finite() {
                        let r = p.hypot(T::Real::ONE);
                        let denom = if p >= T::Real::ZERO { p + r } else { p - r };
                        KernelScalar::div_fast(el, denom)
                    } else {
                        KernelScalar::div_fast(el * el, dl_diff)
                    }
                };
                let mut g = d[m] - d[l] + shift_corr;
                let mut s = T::Real::ONE;
                let mut c = T::Real::ONE;
                let mut p = T::Real::ZERO;

                for i in (l..m).rev() {
                    let f = s * e[i];
                    let b = c * e[i];
                    let (rot, r) = Givens::<T::Real>::lartg(g, f);

                    if i + 1 < m {
                        e[i + 1] = r;
                    }

                    c = rot.c;
                    s = rot.s;
                    let g_prev = d[i + 1] - p;
                    let r_tmp = (d[i] - g_prev) * s + two * c * b;
                    p = s * r_tmp;
                    d[i + 1] = g_prev + p;
                    g = c * r_tmp - b;

                    Givens::<T>::from_real(c, s).apply_cols(q.reborrow(), i, i + 1, 0..q_rows);
                }

                d[l] -= p;
                e[l] = g;
            }
        } else {
            let mut l = lendsv;
            let lend = lsv;

            loop {
                exec.check_cancelled()?;
                let mut m = lend;

                for idx in ((lend + 1)..=l).rev() {
                    let tst = e[idx - 1] * e[idx - 1];

                    if tst <= (eps2 * d[idx].abs()) * d[idx - 1].abs() + safmin {
                        e[idx - 1] = T::Real::ZERO;
                        m = idx;
                        break;
                    }
                }

                if m == l {
                    if l == lend {
                        break;
                    }

                    l -= 1;
                    continue;
                }

                if m + 1 == l {
                    let (rt1, rt2, cs1, sn1) = laev2_real(d[l - 1], e[l - 1], d[l]);
                    Givens::<T>::from_real(cs1, -sn1).apply_cols(q.reborrow(), l - 1, l, 0..q_rows);
                    d[l - 1] = rt1;
                    d[l] = rt2;
                    e[l - 1] = T::Real::ZERO;

                    if l <= lend + 1 {
                        break;
                    }

                    l -= 2;
                    continue;
                }

                if total_iter >= max_total_iter {
                    return Err(SolveError::ConvergenceFailure);
                }

                total_iter += 1;

                let el = e[l - 1];
                let dl_diff = d[l - 1] - d[l];
                let shift_corr = {
                    let p = KernelScalar::div_fast(dl_diff, two * el);

                    if p.is_finite() {
                        let r = p.hypot(T::Real::ONE);
                        let denom = if p >= T::Real::ZERO { p + r } else { p - r };
                        KernelScalar::div_fast(el, denom)
                    } else {
                        KernelScalar::div_fast(el * el, dl_diff)
                    }
                };
                let mut g = d[m] - d[l] + shift_corr;
                let mut s = T::Real::ONE;
                let mut c = T::Real::ONE;
                let mut p = T::Real::ZERO;

                for i in m..l {
                    let f = s * e[i];
                    let b = c * e[i];
                    let (rot, r) = Givens::<T::Real>::lartg(g, f);

                    if i > m {
                        e[i - 1] = r;
                    }

                    c = rot.c;
                    s = rot.s;
                    let g_prev = d[i] - p;
                    let r_tmp = (d[i + 1] - g_prev) * s + two * c * b;
                    p = s * r_tmp;
                    d[i] = g_prev + p;
                    g = c * r_tmp - b;

                    Givens::<T>::from_real(c, -s).apply_cols(q.reborrow(), i, i + 1, 0..q_rows);
                }

                d[l] -= p;
                e[l - 1] = g;
            }
        }

        if block_scale != T::Real::ONE {
            for di in d.iter_mut().take(lendsv + 1).skip(lsv) {
                *di *= block_scale;
            }
        }
    }

    Ok(())
}

/// Validate finiteness and Hermiticity on `side`, mirroring into `q`, returning `(max_herm, is_diagonal)`.
fn validate_and_mirror_hermitian<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    side: Side,
    q: &mut Mat<T>,
) -> Result<(T::Real, bool), SolveError> {
    let n = mat.nrows();
    let mut max_herm = T::Real::ZERO;
    let mut diagonal = true;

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

                        if ra > max_herm {
                            max_herm = ra;
                        }

                        q[(i, i)] = T::from_real(v.real());
                    } else {
                        diagonal &= v == T::ZERO;
                        let a = v.abs();

                        if a > max_herm {
                            max_herm = a;
                        }

                        q[(i, j)] = v;
                        q[(j, i)] = v.conj();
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

                        if ra > max_herm {
                            max_herm = ra;
                        }

                        q[(i, i)] = T::from_real(v.real());
                    } else {
                        diagonal &= v == T::ZERO;
                        let a = v.abs();

                        if a > max_herm {
                            max_herm = a;
                        }

                        q[(i, j)] = v;
                        q[(j, i)] = v.conj();
                    }
                }
            }
        }
    }

    let imag_tol_factor = T::Real::from_usize(n.saturating_mul(64)).unwrap_or(T::Real::ONE);
    let diag_imag_tol = T::Real::EPSILON * imag_tol_factor * max_herm;

    for i in 0..n {
        if mat[(i, i)].imag().abs() > diag_imag_tol {
            return Err(SolveError::NotHermitian);
        }
    }

    Ok((max_herm, diagonal))
}

fn filter_diagonal_range<T: KernelScalar>(
    eigs: &mut Vec<T::Real>,
    vecs: &mut Mat<T>,
    range: EigenRange<T::Real>,
) -> Result<HermitianEigen<T>, SolveError> {
    let n = eigs.len();

    match range {
        EigenRange::All => Ok(HermitianEigen {
            eigenvalues: core::mem::take(eigs),
            eigenvectors: core::mem::replace(vecs, Mat::empty()),
        }),
        EigenRange::Index { first, last } => {
            let k = last - first + 1;
            let mut sel_e = Vec::with_capacity(k);
            let mut sel_v = Mat::<T>::try_zeros(n, k)?;

            for (dst_c, src_c) in (first..=last).enumerate() {
                sel_e.push(eigs[src_c]);

                for r in 0..n {
                    sel_v[(r, dst_c)] = vecs[(r, src_c)];
                }
            }

            Ok(HermitianEigen {
                eigenvalues: sel_e,
                eigenvectors: sel_v,
            })
        }
        EigenRange::Value { low, high } => {
            let mut idxs = Vec::new();

            for (i, &val) in eigs.iter().enumerate() {
                if val >= low && val <= high {
                    idxs.push(i);
                }
            }

            let k = idxs.len();
            let mut sel_e = Vec::with_capacity(k);
            let mut sel_v = Mat::<T>::try_zeros(n, k)?;

            for (dst_c, src_c) in idxs.into_iter().enumerate() {
                sel_e.push(eigs[src_c]);

                for r in 0..n {
                    sel_v[(r, dst_c)] = vecs[(r, src_c)];
                }
            }

            Ok(HermitianEigen {
                eigenvalues: sel_e,
                eigenvectors: sel_v,
            })
        }
    }
}

/// Level-3 blocked unitary Householder tridiagonalization (`dsytrd`/`zhetrd` + unblocked cleanup),
/// storing reflectors below the first subdiagonal of `q` and writing real tridiagonal `(d, e)`.
/// Returns the final complex phase `last_phase` on subdiagonal `(n - 1, n - 2)`.
fn tridiagonalize_hermitian<T: KernelScalar>(
    q: &mut Mat<T>,
    d: &mut [T::Real],
    e: &mut [T::Real],
    tau: &mut [T],
    work: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<T, SolveError> {
    let n = q.nrows();
    let half = T::Real::from_f64(0.5);
    let two = T::Real::from_f64(2.0);

    let mut k_start = 0usize;

    if n >= HERM_BLOCK_THRESHOLD {
        let panel_elems = n.saturating_mul(HERM_BLOCK);
        let tridiag_req = StackReq::new_aligned::<T>(panel_elems, LANE_ALIGN)
            .and(StackReq::new_aligned::<T>(panel_elems, LANE_ALIGN))
            .and(her2k_scratch_req::<T>(n, HERM_BLOCK, exec));

        if stack.can_hold(tridiag_req) {
            while n - k_start > HERM_BLOCK + 2 {
                exec.check_cancelled()?;
                let nb = HERM_BLOCK.min(n - k_start - 2);
                let rem = n - k_start;
                let (mut v_buf, sub_stack) =
                    stack.make_aligned_with::<T>(rem * nb, LANE_ALIGN, |_| T::ZERO);
                let (mut w_buf, sub_stack) =
                    sub_stack.make_aligned_with::<T>(rem * nb, LANE_ALIGN, |_| T::ZERO);

                for j in 0..nb {
                    let k = k_start + j;
                    let m_k = n - 1 - k;

                    if j > 0 {
                        for r in j..rem {
                            let mut acc = q[(k_start + r, k)];

                            for p in 0..j {
                                let v_rp = v_buf[r * nb + p];
                                let w_rp = w_buf[r * nb + p];
                                let v_jp = v_buf[j * nb + p];
                                let w_jp = w_buf[j * nb + p];
                                acc = acc
                                    - KernelScalar::mul_fast(v_rp, w_jp.conj())
                                    - KernelScalar::mul_fast(w_rp, v_jp.conj());
                            }

                            if r == j {
                                q[(k, k)] = T::from_real(acc.real());
                            } else {
                                q[(k_start + r, k)] = acc;
                                q[(k, k_start + r)] = acc.conj();
                            }
                        }
                    }

                    let tk = householder_column(q.view_mut(), k + 1, k)?;
                    tau[k] = tk;
                    e[k] = q[(k + 1, k)].real();
                    q[(k, k + 1)] = T::from_real(e[k]);

                    v_buf[(j + 1) * nb + j] = T::ONE;

                    for r in 1..m_k {
                        v_buf[(j + 1 + r) * nb + j] = q[(k + 1 + r, k)];
                    }

                    if tk != T::ZERO {
                        for (r, work_slot) in work.iter_mut().enumerate().take(m_k) {
                            let row = k + 1 + r;
                            let mut sum = q[(row, k + 1)];

                            for c in 1..m_k {
                                let vc = v_buf[(j + 1 + c) * nb + j];
                                let a_rc = if row >= k + 1 + c {
                                    q[(row, k + 1 + c)]
                                } else {
                                    q[(k + 1 + c, row)].conj()
                                };
                                sum = Arithmetic::mul_add(a_rc, vc, sum);
                            }

                            *work_slot = sum;
                        }

                        if j > 0 {
                            for p in 0..j {
                                let mut w_dot = T::ZERO;
                                let mut v_dot = T::ZERO;

                                for r in 0..m_k {
                                    let vr = v_buf[(j + 1 + r) * nb + j];
                                    w_dot = Arithmetic::mul_add(
                                        w_buf[(j + 1 + r) * nb + p].conj(),
                                        vr,
                                        w_dot,
                                    );
                                    v_dot = Arithmetic::mul_add(
                                        v_buf[(j + 1 + r) * nb + p].conj(),
                                        vr,
                                        v_dot,
                                    );
                                }

                                for r in 0..m_k {
                                    let vp = v_buf[(j + 1 + r) * nb + p];
                                    let wp = w_buf[(j + 1 + r) * nb + p];
                                    work[r] = work[r]
                                        - KernelScalar::mul_fast(vp, w_dot)
                                        - KernelScalar::mul_fast(wp, v_dot);
                                }
                            }
                        }

                        let mut vh_u = work[0];

                        for r in 1..m_k {
                            let vr = v_buf[(j + 1 + r) * nb + j];
                            vh_u = Arithmetic::mul_add(vr.conj(), work[r], vh_u);
                        }

                        let alpha = -half * tk.abs_sq() * vh_u.real();
                        let tk_conj = tk.conj();
                        w_buf[(j + 1) * nb + j] =
                            KernelScalar::mul_fast(tk_conj, work[0]) + T::from_real(alpha);

                        for r in 1..m_k {
                            let vr = v_buf[(j + 1 + r) * nb + j];
                            w_buf[(j + 1 + r) * nb + j] =
                                KernelScalar::mul_fast(tk_conj, work[r]) + vr.scale(alpha);
                        }
                    }
                }

                let trail = rem - nb;
                let v_view = MatrixView::from_row_major(&v_buf, rem, nb)?;
                let w_view = MatrixView::from_row_major(&w_buf, rem, nb)?;
                let v_trail = v_view.slice(nb..rem, 0..nb)?;
                let w_trail = w_view.slice(nb..rem, 0..nb)?;
                let c_trail = q
                    .view_mut()
                    .into_slice((k_start + nb)..n, (k_start + nb)..n)?;

                her2k(
                    Side::Lower,
                    HerkTrans::NoTrans,
                    v_trail,
                    w_trail,
                    c_trail,
                    Accum::Add,
                    -T::ONE,
                    exec,
                    sub_stack,
                )?;

                for i in 0..trail {
                    let row = k_start + nb + i;
                    q[(row, row)] = T::from_real(q[(row, row)].real());

                    for j in 0..i {
                        let col = k_start + nb + j;
                        q[(col, row)] = q[(row, col)].conj();
                    }
                }

                k_start += nb;
            }
        }
    }

    for k in k_start..n.saturating_sub(2) {
        exec.check_cancelled()?;
        let tk = householder_column(q.view_mut(), k + 1, k)?;
        tau[k] = tk;
        e[k] = q[(k + 1, k)].real();
        q[(k, k + 1)] = T::from_real(e[k]);

        if tk != T::ZERO {
            let m_k = n - 1 - k;

            for r in 0..m_k {
                let mut sum = q[(k + 1 + r, k + 1)];

                for c in 1..m_k {
                    let vc = q[(k + 1 + c, k)];
                    sum = Arithmetic::mul_add(q[(k + 1 + r, k + 1 + c)], vc, sum);
                }

                work[r] = sum;
            }

            let mut vh_u = work[0];

            for r in 1..m_k {
                let vr = q[(k + 1 + r, k)];
                vh_u = Arithmetic::mul_add(vr.conj(), work[r], vh_u);
            }

            let alpha = -half * tk.abs_sq() * vh_u.real();
            let tk_conj = tk.conj();
            work[0] = KernelScalar::mul_fast(tk_conj, work[0]) + T::from_real(alpha);

            for r in 1..m_k {
                let vr = q[(k + 1 + r, k)];
                work[r] = KernelScalar::mul_fast(tk_conj, work[r]) + vr.scale(alpha);
            }

            for r in 0..m_k {
                let vr = if r == 0 { T::ONE } else { q[(k + 1 + r, k)] };
                let wr = work[r];

                for c in 0..r {
                    let vc = if c == 0 { T::ONE } else { q[(k + 1 + c, k)] };
                    let wc = work[c];
                    let delta = KernelScalar::mul_fast(vr, wc.conj())
                        + KernelScalar::mul_fast(wr, vc.conj());
                    let updated = q[(k + 1 + r, k + 1 + c)] - delta;
                    q[(k + 1 + r, k + 1 + c)] = updated;
                    q[(k + 1 + c, k + 1 + r)] = updated.conj();
                }

                let diag_delta = two * KernelScalar::mul_fast(vr, wr.conj()).real();
                let updated_diag = q[(k + 1 + r, k + 1 + r)].real() - diag_delta;
                q[(k + 1 + r, k + 1 + r)] = T::from_real(updated_diag);
            }
        }
    }

    for i in 0..n {
        d[i] = q[(i, i)].real();
    }

    let last_sub = q[(n - 1, n - 2)];
    let last_phase = if last_sub.imag() == T::Real::ZERO {
        e[n - 2] = last_sub.real();
        T::ONE
    } else {
        let r = last_sub.abs();
        e[n - 2] = r;

        if r > T::Real::ZERO {
            let p = KernelScalar::div_fast(last_sub, T::from_real(r));

            if p.is_finite() { p } else { T::ONE }
        } else {
            T::ONE
        }
    };
    e[n - 1] = T::Real::ZERO;

    Ok(last_phase)
}

/// Analytic `2 × 2` real symmetric eigendecomposition (LAPACK `dlaev2`).
///
/// Returns `(rt1, rt2, cs1, sn1)` satisfying:
/// `[[cs1, sn1], [-sn1, cs1]] * [[a, b], [b, c]] * [[cs1, -sn1], [sn1, cs1]] = [[rt1, 0], [0, rt2]]`.
#[inline]
fn laev2_real<R: KernelReal>(a: R, b: R, c: R) -> (R, R, R, R) {
    let half = R::from_f64(0.5);
    let sm = a + c;
    let df = a - c;
    let adf = df.abs();
    let tb = b + b;
    let ab = tb.abs();
    let (acmx, acmn) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
    let rt = adf.hypot(ab);

    let (rt1, rt2, sgn1) = if sm < R::ZERO {
        let rt1 = half * (sm - rt);
        let rt2 = KernelScalar::div_fast(acmx, rt1) * acmn - KernelScalar::div_fast(b, rt1) * b;
        (rt1, rt2, -1i8)
    } else if sm > R::ZERO {
        let rt1 = half * (sm + rt);
        let rt2 = KernelScalar::div_fast(acmx, rt1) * acmn - KernelScalar::div_fast(b, rt1) * b;
        (rt1, rt2, 1i8)
    } else {
        (half * rt, -(half * rt), 1i8)
    };

    let (cs, sgn2) = if df >= R::ZERO {
        (df + rt, 1i8)
    } else {
        (df - rt, -1i8)
    };
    let acs = cs.abs();
    let (mut cs1, mut sn1) = if acs > ab {
        let ct = KernelScalar::div_fast(-tb, cs);
        let sn1 = KernelScalar::div_fast(R::ONE, R::ONE.hypot(ct));
        (ct * sn1, sn1)
    } else if ab == R::ZERO {
        (R::ONE, R::ZERO)
    } else {
        let tn = KernelScalar::div_fast(-cs, tb);
        let cs1 = KernelScalar::div_fast(R::ONE, R::ONE.hypot(tn));
        (cs1, tn * cs1)
    };

    if sgn1 == sgn2 {
        let tmp = cs1;
        cs1 = -sn1;
        sn1 = tmp;
    }
    (rt1, rt2, cs1, sn1)
}

/// Reusable factor storage for [`HermitianEigen`]. Only a successful update yields a factor.
pub struct HermitianEigenWorkspace<T: KernelScalar> {
    factor: HermitianEigen<T>,
    valid: bool,
}
/// A factor borrowed until the next mutable use of the workspace.
pub type HermitianEigenRef<'a, T> = &'a HermitianEigen<T>;

impl<T: KernelScalar> Default for HermitianEigenWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T: KernelScalar> HermitianEigenWorkspace<T> {
    /// Create storage without allocating.
    pub const fn new() -> Self {
        Self {
            factor: HermitianEigen::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed decomposition, if any.
    #[inline]
    pub fn current(&self) -> Option<HermitianEigenRef<'_, T>> {
        self.valid.then_some(&self.factor)
    }

    /// Reuse storage and check scratch before any buffers are overwritten.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, contains non-finite entries or non-real
    /// diagonal entries, scratch is insufficient, allocation fails, execution is cancelled, or
    /// the eigensolver fails to converge.
    pub fn compute<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        side: Side,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<HermitianEigenRef<'_, T>, SolveError> {
        self.compute_with_algorithm(mat, side, HermitianEigenAlgorithm::Auto, ctx)
    }

    /// Reuse storage and compute the eigendecomposition using an explicit
    /// [`HermitianEigenAlgorithm`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square, contains non-finite entries or non-real
    /// diagonal entries, scratch is insufficient, allocation fails, execution is cancelled, or
    /// the eigensolver fails to converge.
    pub fn compute_with_algorithm<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        side: Side,
        algorithm: HermitianEigenAlgorithm,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<HermitianEigenRef<'_, T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        if matches!(algorithm, HermitianEigenAlgorithm::Mrrr) {
            self.valid = false;
            self.factor = HermitianEigen::compute_range(
                mat,
                side,
                EigenRange::All,
                MrrrOptions::default(),
                exec,
                scratch,
            )?;
            self.valid = true;
            return Ok(&self.factor);
        }

        let stack = scratch.try_as_stack(
            HermitianEigen::<T>::compute_scratch_req_with_algorithm(mat.nrows(), algorithm, exec),
        )?;
        self.valid = false;
        self.factor
            .compute_into_with_algorithm(mat, side, algorithm, exec, stack)?;
        self.valid = true;
        Ok(&self.factor)
    }
}

/// Generalized symmetric/Hermitian-definite eigendecomposition (`DSYGV` / `ZHEGV` type 1):
/// `A V = B V Λ` with `A = Aᴴ`, `B = Bᴴ ≻ 0`, ascending real eigenvalues `Λ`, and
/// `B`-orthonormal eigenvectors satisfying `Vᴴ B V = I`.
#[derive(Clone, Debug)]
pub struct GeneralizedHermitianEigen<T: KernelScalar> {
    eigenvalues: Vec<T::Real>,
    eigenvectors: Mat<T>,
}

impl<T: KernelScalar> GeneralizedHermitianEigen<T> {
    /// Scratch memory required for [`Self::compute`].
    pub fn compute_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }
        let chol_req = crate::Cholesky::<T>::factor_scratch_req(n, exec);
        let trsm_l = gemmstone_kernels::trsm_scratch_req::<T>(crate::OpSide::Left, n, n, exec);
        let trsm_r = gemmstone_kernels::trsm_scratch_req::<T>(crate::OpSide::Right, n, n, exec);
        let eig_req = HermitianEigen::<T>::compute_scratch_req(n, exec);
        chol_req.or(trsm_l).or(trsm_r).or(eig_req)
    }

    /// Solve `A x = λ B x` for Hermitian `A` and positive-definite `B` (reading only `side` of
    /// both matrices) with internally managed scratch on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` or `b` is non-square, dimensions differ, inputs are
    /// non-finite or have non-real diagonals, `b` is not positive definite, or the reduced
    /// eigensolve fails.
    pub fn new(a: MatrixView<'_, T>, b: MatrixView<'_, T>, side: Side) -> Result<Self, SolveError> {
        Self::compute(a, b, side, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Solve `A x = λ B x` for Hermitian `A` and positive-definite `B` (reading only `side` of
    /// both matrices), returning ascending real eigenvalues and `B`-orthonormal eigenvectors `V`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` or `b` is non-square, dimensions differ, inputs are
    /// non-finite or have non-real diagonals, `b` is not positive definite, scratch is
    /// insufficient, execution is cancelled, or the reduced eigensolve or triangular solve fails.
    pub fn compute<'s>(
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
        side: Side,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        if a.nrows() != a.ncols() || b.nrows() != b.ncols() {
            return Err(SolveError::NonSquare);
        }
        if a.nrows() != b.nrows() {
            return Err(SolveError::DimensionMismatch {
                expected: a.shape(),
                actual: b.shape(),
            });
        }
        let n = a.nrows();
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::compute_scratch_req(n, exec))?;
        if n == 0 {
            return Ok(Self {
                eigenvalues: Vec::new(),
                eigenvectors: Mat::zeros(0, 0),
            });
        }

        // 1. Copy full Hermitian `A` and lower triangle of `B` from `side` so Cholesky always
        //    produces lower-triangular `L` with `B = L Lᴴ`.
        let mut c = Mat::<T>::zeros(n, n);
        let mut l_mat = Mat::<T>::zeros(n, n);
        match side {
            Side::Lower => {
                for i in 0..n {
                    for j in 0..=i {
                        let va = a[(i, j)];
                        let vb = b[(i, j)];
                        if !va.is_finite() || !vb.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        if i == j {
                            if va.imag() != T::Real::ZERO || vb.imag() != T::Real::ZERO {
                                return Err(SolveError::NotHermitian);
                            }
                            c[(i, i)] = T::from_real(va.real());
                            l_mat[(i, i)] = T::from_real(vb.real());
                        } else {
                            c[(i, j)] = va;
                            c[(j, i)] = va.conj();
                            l_mat[(i, j)] = vb;
                        }
                    }
                }
            }
            Side::Upper => {
                for i in 0..n {
                    for j in i..n {
                        let va = a[(i, j)];
                        let vb = b[(i, j)];
                        if !va.is_finite() || !vb.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        if i == j {
                            if va.imag() != T::Real::ZERO || vb.imag() != T::Real::ZERO {
                                return Err(SolveError::NotHermitian);
                            }
                            c[(i, i)] = T::from_real(va.real());
                            l_mat[(i, i)] = T::from_real(vb.real());
                        } else {
                            c[(i, j)] = va;
                            c[(j, i)] = va.conj();
                            l_mat[(j, i)] = vb.conj();
                        }
                    }
                }
            }
        }

        // 2. Factor `B = L Lᴴ`.
        crate::Cholesky::factor_in_place(l_mat.view_mut(), Side::Lower, exec, &mut *stack)?;

        // 3. Reduce `C = L^{-1} A L^{-H}` via left and right triangular solves.
        gemmstone_kernels::trsm(
            crate::OpSide::Left,
            Side::Lower,
            crate::Diag::NonUnit,
            crate::ConjTrans::NoTrans,
            l_mat.view(),
            c.view_mut(),
            exec,
            &mut *stack,
        )?;
        gemmstone_kernels::trsm(
            crate::OpSide::Right,
            Side::Lower,
            crate::Diag::NonUnit,
            crate::ConjTrans::ConjTrans,
            l_mat.view(),
            c.view_mut(),
            exec,
            &mut *stack,
        )?;

        // Symmetrize `C` to cancel tiny floating-point asymmetry introduced by the two TRSMs.
        let half = T::Real::from_f64(0.5);
        for i in 0..n {
            c[(i, i)] = T::from_real(c[(i, i)].real());
            for j in 0..i {
                let avg = (c[(i, j)] + c[(j, i)].conj()).scale(half);
                c[(i, j)] = avg;
                c[(j, i)] = avg.conj();
            }
        }

        // 4. Standard Hermitian eigensolve `C Y = Y Λ`, `Yᴴ Y = I`.
        let eig = HermitianEigen::compute(c.view(), Side::Lower, exec, &mut *stack)?;
        let (eigenvalues, mut eigenvectors) = eig.into_parts();

        // 5. Back-transform `V = L^{-H} Y` so `A V = B V Λ` and `Vᴴ B V = I`.
        gemmstone_kernels::trsm(
            crate::OpSide::Left,
            Side::Lower,
            crate::Diag::NonUnit,
            crate::ConjTrans::ConjTrans,
            l_mat.view(),
            eigenvectors.view_mut(),
            exec,
            stack,
        )?;

        Ok(Self {
            eigenvalues,
            eigenvectors,
        })
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.eigenvalues.len()
    }

    /// Generalized eigenvalues `λ` sorted in ascending order.
    #[inline]
    pub fn eigenvalues(&self) -> &[T::Real] {
        &self.eigenvalues
    }

    /// `B`-orthonormal eigenvector matrix `V` (`A V = B V Λ`, `Vᴴ B V = I`).
    #[inline]
    pub fn eigenvectors(&self) -> MatrixView<'_, T> {
        self.eigenvectors.view()
    }

    /// Consume `self` and return `(eigenvalues, eigenvectors)`.
    #[inline]
    pub fn into_parts(self) -> (Vec<T::Real>, Mat<T>) {
        (self.eigenvalues, self.eigenvectors)
    }
}
