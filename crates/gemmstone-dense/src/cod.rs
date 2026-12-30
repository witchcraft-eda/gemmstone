//! Complete Orthogonal Decomposition (`A * P = Q * [T_11, 0; 0, 0] * Z`, LAPACK `dtzrzf` +
//! `dormrz`) for $O(r^2 (n - r))$ minimum-norm rank-deficient and underdetermined least-squares
//! solving without recomputing an SVD.
//!
//! Given a column-pivoted QR factorization `A * P = Q * [R_11, R_12; 0, 0]` of numerical rank
//! `r <= min(m, n)`, [`CompleteOrthogonalDecomp`] applies `r` right Householder reflectors
//! (`dtzrzf` / `ztzrzf`) to annihilate `R_12`:
//!
//! ```text
//! [R_11, R_12] * Z^H = [T_11, 0]
//! ```
//!
//! where `T_11` is `r × r` upper triangular and `Z` is `n × n` unitary/orthogonal. Solving
//! `min_X ||A X - B||_F` for the exact minimum-Euclidean-norm `X` then reduces to:
//! 1. `C = Q^H * B` (via [`ColPivQr::apply_q_conj_trans_in_place`]),
//! 2. `Y_1 = T_11^{-1} * C[0..r, :]` (triangular solve `trsm`), `Y_2 = 0`,
//! 3. `Y <- Z^H * Y` (`dormrz` / [`apply_rz_left_in_place`]),
//! 4. `X = P * Y`.
//!
//! Reuse storage through [`CodWorkspace`] for **zero warm-loop heap allocations**.
#![forbid(unsafe_code)]

use crate::col_piv_qr::ColPivQr;
use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::householder::householder_vector;
use crate::mat::Mat;
use crate::trsm::{trsm, trsm_scratch_req};
use alloc::vec::Vec;
use gemmstone_core::{
    Arithmetic, Executor, Float, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack,
    One, Scratch, StackReq, VectorViewMut,
};

/// Reduce an `r × n` (`r <= n`) upper-trapezoidal matrix `R = [R_11, R_12]` in place to
/// `[T_11, 0]` via `r` right Householder reflectors (`LAPACK dtzrzf` / `ztzrzf`):
///
/// `[R_11, R_12] * Z^H = [T_11, 0]`, where `Z^H = Z_{r-1}^H * ... * Z_0^H`.
///
/// Overwrites `rz[0..r, 0..r]` with upper-triangular `T_11`, stores the tail `v_i` of reflector
/// `Z_i^H = I - conj(tau_z[i]) * u_i * u_i^H` (`u_i = e_i + sum_c v_i[c] * e_{r+c}`) in
/// `rz[i, r..n]`, and writes `tau_z[0..r]`.
///
/// # Errors
/// Returns [`SolveError::DimensionMismatch`] if `rz.nrows() > rz.ncols()` or `tau_z.len() != r`,
/// or [`SolveError`] if any Householder reflector encounters non-finite / out-of-range values.
pub fn rz_factor_in_place<T: KernelScalar>(
    mut rz: MatrixViewMut<'_, T>,
    tau_z: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let (r, n) = rz.shape();

    if r > n {
        return Err(SolveError::DimensionMismatch {
            expected: (r, r),
            actual: (r, n),
        });
    }

    if tau_z.len() != r {
        return Err(SolveError::DimensionMismatch {
            expected: (r, 1),
            actual: (tau_z.len(), 1),
        });
    }

    if r == 0 || r == n {
        tau_z.fill(T::ZERO);
        return Ok(());
    }

    let tail_len = n - r;
    let (mut h_vec, _) = stack.make_aligned_with::<T>(1 + tail_len, LANE_ALIGN, |_| T::ZERO);

    for i in (0..r).rev() {
        exec.check_cancelled()?;

        // Conjugate `[R[i, i], R[i, r..n]]` so `(I - tau * u * u^H) * conj(row^T) = beta * e_0`,
        // i.e. `row * (I - conj(tau) * u * u^H) = [beta, 0, ..., 0]`.
        h_vec[0] = rz[(i, i)].conj();

        for c in 0..tail_len {
            h_vec[1 + c] = rz[(i, r + c)].conj();
        }

        let (beta, tau_i) = householder_vector(VectorViewMut::from_slice(&mut h_vec))?;
        tau_z[i] = tau_i;
        rz[(i, i)] = T::from_real(beta);

        for c in 0..tail_len {
            rz[(i, r + c)] = h_vec[1 + c];
        }

        let coeff = tau_i.conj();

        if coeff == T::ZERO {
            continue;
        }

        // Apply `Z_i^H = I - conj(tau_i) * u_i * u_i^H` on the right to rows `0..i`:
        //   dot = R[p, i] + sum_c R[p, r + c] * v_i[c]
        //   R[p, i]     -= coeff * dot
        //   R[p, r + c] -= coeff * dot * conj(v_i[c])
        for p in 0..i {
            let mut dot = rz[(p, i)];

            for c in 0..tail_len {
                dot = Arithmetic::mul_add(rz[(p, r + c)], h_vec[1 + c], dot);
            }

            let w = KernelScalar::mul_fast(coeff, dot);

            if !w.is_finite() {
                return Err(SolveError::NonFinite);
            }

            rz[(p, i)] -= w;

            for c in 0..tail_len {
                rz[(p, r + c)] -= KernelScalar::mul_fast(w, h_vec[1 + c].conj());
            }
        }
    }

    Ok(())
}

/// Apply the unitary RZ matrix `Z` (`conj_trans == false`) or `Z^H` (`conj_trans == true`)
/// produced by [`rz_factor_in_place`] on the left to `y` (`n × nrhs`) in place
/// (`LAPACK dormrz` / `zunmrz`) with **zero heap allocations**.
///
/// # Errors
/// Returns [`SolveError::DimensionMismatch`] if dimensions of `rz`, `tau_z`, and `y` disagree, or
/// [`SolveError::NonFinite`] if an intermediate value is non-finite.
pub fn apply_rz_left_in_place<T: KernelScalar>(
    rz: MatrixView<'_, T>,
    tau_z: &[T],
    mut y: MatrixViewMut<'_, T>,
    conj_trans: bool,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let (r, n) = rz.shape();

    if r > n {
        return Err(SolveError::DimensionMismatch {
            expected: (r, r),
            actual: (r, n),
        });
    }

    if tau_z.len() != r {
        return Err(SolveError::DimensionMismatch {
            expected: (r, 1),
            actual: (tau_z.len(), 1),
        });
    }

    if y.nrows() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, y.ncols()),
            actual: y.shape(),
        });
    }

    let nrhs = y.ncols();

    if r == 0 || r == n || nrhs == 0 {
        return Ok(());
    }

    let tail_len = n - r;

    // `Z^H = Z_{r-1}^H * ... * Z_0^H` => apply `i = 0..r` with `coeff = conj(tau_z[i])`.
    // `Z   = Z_0 * ... * Z_{r-1}`     => apply `i = (0..r).rev()` with `coeff = tau_z[i]`.
    if conj_trans {
        for (i, &tau_i) in tau_z.iter().enumerate() {
            exec.check_cancelled()?;
            let coeff = tau_i.conj();

            if coeff == T::ZERO {
                continue;
            }

            for j in 0..nrhs {
                let mut dot = y[(i, j)];

                for c in 0..tail_len {
                    dot = Arithmetic::mul_add(rz[(i, r + c)].conj(), y[(r + c, j)], dot);
                }

                let w = KernelScalar::mul_fast(coeff, dot);

                if !w.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                y[(i, j)] -= w;

                for c in 0..tail_len {
                    y[(r + c, j)] -= KernelScalar::mul_fast(w, rz[(i, r + c)]);
                }
            }
        }
    } else {
        for (i, &tau_i) in tau_z.iter().enumerate().rev() {
            exec.check_cancelled()?;

            if tau_i == T::ZERO {
                continue;
            }

            for j in 0..nrhs {
                let mut dot = y[(i, j)];

                for c in 0..tail_len {
                    dot = Arithmetic::mul_add(rz[(i, r + c)].conj(), y[(r + c, j)], dot);
                }

                let w = KernelScalar::mul_fast(tau_i, dot);

                if !w.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                y[(i, j)] -= w;

                for c in 0..tail_len {
                    y[(r + c, j)] -= KernelScalar::mul_fast(w, rz[(i, r + c)]);
                }
            }
        }
    }

    Ok(())
}

/// Complete Orthogonal Decomposition (`A * P = Q * [T_11, 0; 0, 0] * Z`) built directly from
/// [`ColPivQr`] + [`rz_factor_in_place`], solving rank-deficient and underdetermined
/// minimum-norm least-squares problems in $O(r^2 (n - r))$ without an SVD.
///
/// Reuse storage through [`CodWorkspace`].
#[derive(Clone, Debug)]
pub struct CompleteOrthogonalDecomp<T: KernelScalar> {
    qr: ColPivQr<T>,
    rz: Mat<T>,
    tau_z: Vec<T>,
    rank: usize,
}

impl<T: KernelScalar> CompleteOrthogonalDecomp<T> {
    /// Construct an empty [`CompleteOrthogonalDecomp`] with **zero heap allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            qr: ColPivQr::empty(),
            rz: Mat::empty(),
            tau_z: Vec::new(),
            rank: 0,
        }
    }

    /// Scratch memory required for [`Self::factor`] and [`CodWorkspace::factor`].
    pub fn factor_scratch_req(m: usize, n: usize, exec: Executor<'_>) -> StackReq {
        let qr_req = ColPivQr::<T>::factor_scratch_req(m, n, exec);
        let rz_req = StackReq::new_aligned::<T>(n.saturating_add(1), LANE_ALIGN);
        qr_req.or(rz_req)
    }

    /// Scratch memory required for [`Self::solve_min_norm_into`] with `nrhs` right-hand sides.
    pub fn solve_scratch_req(m: usize, n: usize, nrhs: usize, exec: Executor<'_>) -> StackReq {
        if m == 0 || n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let k = m.min(n);
        let qtb_req = StackReq::new_aligned::<T>(m.saturating_mul(nrhs), LANE_ALIGN);
        let y_req = StackReq::new_aligned::<T>(n.saturating_mul(nrhs), LANE_ALIGN);
        let q_req = ColPivQr::<T>::apply_q_scratch_req(m, n, nrhs, exec);
        let trsm_req = trsm_scratch_req::<T>(OpSide::Left, k, nrhs, exec);

        qtb_req.and(y_req).and(q_req.or(trsm_req))
    }

    /// Compute the Complete Orthogonal Decomposition of `mat` (`m × n`) with internally managed
    /// scratch memory on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rcond` is invalid, `mat` contains non-finite entries, or the
    /// factorization fails.
    pub fn new(mat: MatrixView<'_, T>, rcond: Option<T::Real>) -> Result<Self, SolveError> {
        Self::factor(mat, rcond, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Compute the Complete Orthogonal Decomposition of `mat` (`m × n`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rcond` is invalid, `mat` contains non-finite entries, scratch
    /// is insufficient, allocation fails, execution is cancelled, or reflection fails.
    pub fn factor<'s>(
        mat: MatrixView<'_, T>,
        rcond: Option<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        crate::owned::check_rtol(rcond)?;
        let mut scratch = scratch.into();
        let stack =
            scratch.try_as_stack(Self::factor_scratch_req(mat.nrows(), mat.ncols(), exec))?;
        let mut cod = Self::empty();
        cod.factor_into(mat, rcond, exec, stack)?;
        Ok(cod)
    }

    /// Upgrade an existing [`ColPivQr<T>`] factorization directly into a
    /// [`CompleteOrthogonalDecomp<T>`] in $O(r^2 (n - r))$ without re-factoring `A` or computing
    /// an SVD.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rcond` is invalid, scratch is insufficient, allocation fails,
    /// execution is cancelled, or RZ reflection fails.
    pub fn from_col_piv_qr<'s>(
        qr: ColPivQr<T>,
        rcond: Option<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        crate::owned::check_rtol(rcond)?;
        let (_, n) = qr.shape();
        let mut scratch = scratch.into();
        let rz_req = StackReq::new_aligned::<T>(n.saturating_add(1), LANE_ALIGN);
        let stack = scratch.try_as_stack(rz_req)?;

        let mut cod = Self {
            qr,
            rz: Mat::empty(),
            tau_z: Vec::new(),
            rank: 0,
        };
        cod.finish_rz_from_qr(rcond, exec, stack)?;
        Ok(cod)
    }

    fn factor_into(
        &mut self,
        mat: MatrixView<'_, T>,
        rcond: Option<T::Real>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        crate::owned::check_rtol(rcond)?;
        self.qr.factor_into(mat, exec, stack)?;
        self.finish_rz_from_qr(rcond, exec, stack)
    }

    fn finish_rz_from_qr(
        &mut self,
        rcond: Option<T::Real>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let (m, n) = self.qr.shape();
        let tol = rcond.unwrap_or_else(|| {
            let dim = m.max(n).max(1);
            T::Real::from_usize(dim).unwrap_or(T::Real::ONE) * T::Real::EPSILON
        });
        let rank = self.qr.numerical_rank(tol);
        self.rank = rank;

        self.rz.try_resize_zeros(rank, n)?;
        crate::owned::reserve(&mut self.tau_z, rank)?;
        self.tau_z.clear();
        self.tau_z.resize(rank, T::ZERO);

        if rank == 0 {
            return Ok(());
        }

        let factors = self.qr.factors();

        for i in 0..rank {
            for j in i..n {
                self.rz[(i, j)] = factors[(i, j)];
            }
        }

        if rank < n {
            rz_factor_in_place(self.rz.view_mut(), &mut self.tau_z, exec, stack)?;
        }

        Ok(())
    }

    /// Input dimensions `(m, n)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        self.qr.shape()
    }

    /// Numerical rank `r` retained by this decomposition.
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Underlying [`ColPivQr<T>`] factorization (`A * P = Q * R`).
    #[inline]
    pub fn col_piv_qr(&self) -> &ColPivQr<T> {
        &self.qr
    }

    /// Packed `r × n` RZ matrix storing upper-triangular `T_11` in `0..r, 0..r` and right
    /// Householder tails in `0..r, r..n`.
    #[inline]
    pub fn rz_factors(&self) -> MatrixView<'_, T> {
        self.rz.view()
    }

    /// Right Householder reflector scalars `tau_z` of length `r`.
    #[inline]
    pub fn tau_z(&self) -> &[T] {
        &self.tau_z
    }

    /// Column pivot permutation `col_perm` from the underlying [`ColPivQr`].
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        self.qr.col_perm()
    }

    /// Compute the exact minimum-Euclidean-norm least-squares solution `min_X ||A X - B||_F`
    /// into caller-supplied `sol` (`n × nrhs`) with **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs` or `sol` dimensions mismatch, `rhs` contains non-finite
    /// entries, scratch is insufficient, the triangular solve encounters singularity/overflow,
    /// or execution is cancelled.
    pub fn solve_min_norm_into<'s>(
        &self,
        rhs: MatrixView<'_, T>,
        mut sol: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        let (m, n) = self.shape();
        crate::owned::check_least_squares((m, n), rhs.shape(), sol.shape())?;
        crate::owned::check_finite(rhs)?;

        let nrhs = rhs.ncols();
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::solve_scratch_req(m, n, nrhs, exec))?;

        for i in 0..n {
            for j in 0..nrhs {
                sol[(i, j)] = T::ZERO;
            }
        }

        let r = self.rank;

        if r == 0 || m == 0 || n == 0 || nrhs == 0 {
            return Ok(r);
        }

        // 1. `qtb = Q^H * rhs` (`m × nrhs`).
        let (mut qtb_buf, stack) = stack.make_aligned_with::<T>(m * nrhs, LANE_ALIGN, |idx| {
            let row = idx / nrhs;
            let col = idx % nrhs;
            rhs[(row, col)]
        });
        let (mut y_buf, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);

        {
            let qtb_mut = MatrixViewMut::from_row_major(&mut qtb_buf, m, nrhs)?;
            self.qr
                .apply_q_conj_trans_in_place(qtb_mut, exec, &mut *stack)?;
        }

        // 2. Copy top `r` rows of `Q^H * rhs` into `Y[0..r, :]` and solve `T_11 * Y_1 = C_1`.
        y_buf[..r * nrhs].copy_from_slice(&qtb_buf[..r * nrhs]);

        {
            let t11 = self.rz.view().slice(0..r, 0..r)?;
            let y1 = MatrixViewMut::from_row_major(&mut y_buf[..r * nrhs], r, nrhs)?;
            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                ConjTrans::NoTrans,
                t11,
                y1,
                exec,
                &mut *stack,
            )?;
        }

        // 3. Apply `Z^H` on the left to `Y` (`n × nrhs`) via `dormrz`.
        if r < n {
            let y_mut = MatrixViewMut::from_row_major(&mut y_buf, n, nrhs)?;
            apply_rz_left_in_place(self.rz.view(), &self.tau_z, y_mut, true, exec)?;
        }

        // 4. Unpermute `X[col_perm[i], j] = Y[i, j]`.
        let perm = self.qr.col_perm();

        for (i, &orig_col) in perm.iter().enumerate() {
            let off = i * nrhs;

            for j in 0..nrhs {
                let v = y_buf[off + j];

                if !v.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                sol[(orig_col, j)] = v;
            }
        }

        Ok(r)
    }

    /// Compute and return the owned minimum-Euclidean-norm least-squares solution (`n × nrhs`).
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_min_norm_into`].
    pub fn solve_min_norm(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        let (_, n) = self.shape();
        crate::owned::check_rhs(self.shape().0, rhs.shape())?;
        let mut sol = Mat::<T>::try_zeros(n, rhs.ncols())?;
        self.solve_min_norm_into(
            rhs,
            sol.view_mut(),
            Executor::Seq,
            &mut crate::owned::scratch(),
        )?;
        Ok(sol)
    }
}

/// Reusable factor storage for [`CompleteOrthogonalDecomp`]. Only a successful update yields a
/// factor, with **zero heap allocations** on warm calls.
pub struct CodWorkspace<T: KernelScalar> {
    factor: CompleteOrthogonalDecomp<T>,
    valid: bool,
}

/// Borrowed [`CompleteOrthogonalDecomp`] reference tied to a [`CodWorkspace`].
pub type CodRef<'a, T> = &'a CompleteOrthogonalDecomp<T>;

impl<T: KernelScalar> Default for CodWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> CodWorkspace<T> {
    /// Create empty storage without allocating.
    pub const fn new() -> Self {
        Self {
            factor: CompleteOrthogonalDecomp::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed COD factor, if any.
    #[inline]
    pub fn current(&self) -> Option<CodRef<'_, T>> {
        self.valid.then_some(&self.factor)
    }

    /// Factor `mat` reusing all internal buffers with **zero heap allocations** on warm calls.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rcond` is invalid, `mat` contains non-finite entries, scratch
    /// is insufficient, allocation fails, or execution is cancelled.
    pub fn factor<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        rcond: Option<T::Real>,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<CodRef<'_, T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;
        crate::owned::check_rtol(rcond)?;
        let stack = scratch.try_as_stack(CompleteOrthogonalDecomp::<T>::factor_scratch_req(
            mat.nrows(),
            mat.ncols(),
            exec,
        ))?;
        self.valid = false;
        self.factor.factor_into(mat, rcond, exec, stack)?;
        self.valid = true;
        Ok(&self.factor)
    }
}
