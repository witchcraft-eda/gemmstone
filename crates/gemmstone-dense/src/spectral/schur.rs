//! Uniform real and complex Schur decomposition `A = Q * T * Q^H` across `f32`, `f64`,
//! `Complex<f32>`, and `Complex<f64>`:
//! - Unitary Householder upper-Hessenberg reduction (`dgehrd` / `zgehrd`) with Level-3
//!   Compact-WY `Q_0` accumulation (`dorghr` / `zunghr`) via `SME2` + [`Executor`] `GEMM`;
//! - Real scalars (`f32`, `f64`): Francis double-shift implicit QR iteration (`dlahqr`)
//!   with exact `2 × 2` real Schur standardization (`dlanv2`), producing orthogonal `Q`
//!   and quasi-upper-triangular `T`;
//! - Complex scalars (`Complex<f32>`, `Complex<f64>`): single-shift complex Wilkinson QR
//!   iteration (`zhseqr` / `zlahqr`), producing unitary `Q` and strictly upper-triangular
//!   `T` whose diagonal entries are the complex eigenvalues of `A`.
use super::schur_aed::{
    BalanceJob, SCHUR_BLOCK_THRESHOLD, balance_matrix, dlaqr0_scratch_req,
    gehrd_blocked_scratch_req, hessenberg_reduce_blocked, schur_aed_multishift_in_place,
};
use crate::equilibrate::checked_div_field;
use crate::error::SolveError;
use crate::givens::{Givens, lanv2_real_canonical};
use crate::householder::{
    apply_householder_left, apply_householder_right, apply_wy_sequence_left, householder_column,
    householder_small_real, wy_scratch_req,
};
use crate::mat::Mat;
use crate::spectral::sylvester::{schur_blocks, solve_small_complex_2x2_safeguarded};
use alloc::{vec, vec::Vec};
use gemmstone_core::Arithmetic;
use gemmstone_core::Magnitude;
use gemmstone_core::{
    Complex, Elementary, Executor, Float, KernelReal, KernelScalar, LANE_ALIGN, MatrixView,
    MatrixViewMut, MemStack, One, StackReq, Zero,
};

const SCHUR_WY_BLOCK: usize = 32;
const SCHUR_WY_THRESHOLD: usize = 64;

/// Schur Hessenberg + QR iteration strategy for [`Schur::compute_with_algorithm`] and
/// [`SchurWorkspace::compute_with_algorithm`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SchurAlgorithm {
    /// Automatic selection: uses Level-3 blocked Hessenberg reduction (`dgehrd`) +
    /// Braman–Byers–Mathias Aggressive Early Deflation & multishift bulge chasing (`dlaqr0`)
    /// when `n >= 64`, and unblocked `dlahqr` / `zlahqr` for smaller matrices.
    #[default]
    Auto,
    /// Force Level-3 blocked `dgehrd` + `dlaqr0` AED & multishift bulge chasing.
    BlockedAed,
    /// Force unblocked Householder Hessenberg reduction + scalar `dlahqr` / `zlahqr`.
    Unblocked,
}

/// Real or complex Schur decomposition `A = Q T Qᴴ` (`T: KernelScalar`).
///
/// - For real `T` (`f32`, `f64`), `Q` is orthogonal and `T` is real quasi-upper-triangular
///   (`1 × 1` blocks for real eigenvalues and standardized `2 × 2` blocks for complex-conjugate pairs).
/// - For complex `T` (`Complex<f32>`, `Complex<f64>`), `Q` is unitary and `T` is strictly
///   upper-triangular (`T[i, j] == 0` for `i > j`) with complex eigenvalues on the diagonal `T[i, i]`.
///
/// Reuse storage through [`SchurWorkspace`].
#[derive(Clone, Debug)]
pub struct Schur<T: KernelScalar> {
    q: Mat<T>,
    t: Mat<T>,
}

impl<T: KernelScalar> Schur<T> {
    /// Construct an empty [`Schur<T>`] workspace ready for [`SchurWorkspace::compute`]
    /// with **zero heap allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            q: Mat::empty(),
            t: Mat::empty(),
        }
    }

    /// Workspace requirement for [`Self::compute`] and [`SchurWorkspace::compute`].
    pub fn compute_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        Self::compute_scratch_req_with_algorithm(n, SchurAlgorithm::Auto, exec)
    }

    /// Workspace requirement for [`Self::compute_with_algorithm`] and
    /// [`SchurWorkspace::compute_with_algorithm`].
    pub fn compute_scratch_req_with_algorithm(
        n: usize,
        algorithm: SchurAlgorithm,
        exec: Executor<'_>,
    ) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }

        let tau_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let work_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let mut phase_req = work_req;

        if n >= SCHUR_WY_THRESHOLD {
            let kb = SCHUR_WY_BLOCK.min(n - 2);
            phase_req = phase_req.or(wy_scratch_req::<T>(n - 1, kb, n - 1, exec));
        }

        let use_blocked = match algorithm {
            SchurAlgorithm::BlockedAed => n >= SCHUR_BLOCK_THRESHOLD,
            SchurAlgorithm::Auto => n >= SCHUR_BLOCK_THRESHOLD,
            SchurAlgorithm::Unblocked => false,
        };

        if use_blocked {
            phase_req = phase_req
                .or(gehrd_blocked_scratch_req::<T>(n, exec))
                .or(dlaqr0_scratch_req::<T>(n, exec));
        }

        tau_req.and(phase_req)
    }

    /// Compute the Schur decomposition `A = Q T Qᴴ` of square matrix `mat` with internally
    /// managed scratch memory on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, allocation
    /// fails, or QR iteration fails to converge.
    pub fn new(mat: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::compute(mat, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Compute the Schur decomposition `A = Q T Qᴴ` of square matrix `mat`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, scratch is
    /// insufficient, allocation fails, execution is cancelled, or QR iteration fails to converge.
    pub fn compute<'s>(
        mat: MatrixView<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        Self::compute_with_algorithm(mat, SchurAlgorithm::Auto, exec, scratch)
    }

    /// Compute the Schur decomposition `A = Q T Qᴴ` of square matrix `mat` with an explicit
    /// [`SchurAlgorithm`] (`BlockedAed` / `Unblocked` / `Auto`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, scratch is
    /// insufficient, allocation fails, execution is cancelled, or QR iteration fails to converge.
    pub fn compute_with_algorithm<'s>(
        mat: MatrixView<'_, T>,
        algorithm: SchurAlgorithm,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::compute_scratch_req_with_algorithm(
            mat.nrows(),
            algorithm,
            exec,
        ))?;
        let mut out = Self::empty();
        out.compute_into_with_algorithm(mat, algorithm, exec, stack)?;
        Ok(out)
    }

    /// Compute all `n` eigenvalues of `mat` after exact power-of-2 balancing (`dgebal` with
    /// [`BalanceJob::Both`]), improving eigenvalue accuracy on severely badly scaled matrices
    /// without introducing mantissa rounding error.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, allocation
    /// fails, or the Schur iteration fails to converge.
    pub fn eigenvalues_balanced(
        mat: MatrixView<'_, T>,
    ) -> Result<Vec<Complex<T::Real>>, SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let mut balanced = Mat::<T>::from_view(mat);
        let _bal = balance_matrix(balanced.view_mut(), BalanceJob::Both)?;
        let schur = Self::new(balanced.view())?;
        Ok(schur.eigenvalues())
    }

    /// Compute the Schur decomposition `A = Q T Qᴴ` of square matrix `mat` into `self`,
    /// reusing owned `Q` and `T` buffers with **zero heap allocations** whenever
    /// physical capacities are `>= n * n`.
    fn compute_into_with_algorithm(
        &mut self,
        mat: MatrixView<'_, T>,
        algorithm: SchurAlgorithm,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = mat.nrows();
        if n == 0 {
            self.q.try_resize_zeros(0, 0)?;
            self.t.try_resize_zeros(0, 0)?;
            return Ok(());
        }

        self.t.try_resize_zeros(n, n)?;
        let h = &mut self.t;
        let mut max_abs = T::Real::ZERO;
        let mut triangular = true;
        for i in 0..n {
            for j in 0..n {
                let v = mat[(i, j)];
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                let a = v.abs();
                if i > j && v != T::ZERO {
                    triangular = false;
                }
                if a > max_abs {
                    max_abs = a;
                }
                h[(i, j)] = v;
            }
        }

        self.q.try_resize_identity(n)?;
        let q = &mut self.q;

        if triangular {
            return Ok(());
        }

        // A common scale can erase the smallest entries of a graded matrix.
        if !max_abs.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        let max_t = T::from_real(max_abs);
        for i in 0..n {
            for j in 0..n {
                h[(i, j)] = checked_div_field(h[(i, j)], max_t)?;
            }
        }

        let (mut tau_buf, stack_rem) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let use_blocked = match algorithm {
            SchurAlgorithm::BlockedAed => n >= SCHUR_BLOCK_THRESHOLD,
            SchurAlgorithm::Auto => n >= SCHUR_BLOCK_THRESHOLD,
            SchurAlgorithm::Unblocked => false,
        };

        // 1. Reduce `h` to upper Hessenberg form `Q_0^H * A * Q_0` via unitary Householder reflectors
        //    (blocked Level-3 `dgehrd`/`zgehrd` when `use_blocked`, unblocked otherwise),
        //    preserving `v_tail` below the first subdiagonal of `h` until `Q_0` is accumulated.
        if use_blocked && stack_rem.can_hold(gehrd_blocked_scratch_req::<T>(n, exec)) {
            hessenberg_reduce_blocked(h, &mut tau_buf, 0, n - 1, exec, stack_rem)?;
        } else {
            let has_work = stack_rem.can_hold(StackReq::new_aligned::<T>(n, LANE_ALIGN));
            let mut opt_work = if has_work {
                Some(
                    stack_rem
                        .make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO)
                        .0,
                )
            } else {
                None
            };

            for (k, tau_slot) in tau_buf.iter_mut().enumerate().take(n.saturating_sub(2)) {
                exec.check_cancelled()?;
                let tau = householder_column(h.view_mut(), k + 1, k)?;
                *tau_slot = tau;
                if tau == T::ZERO {
                    continue;
                }
                let rem_cols = n - k - 1;
                {
                    let (h_left, h_right) = h.view_mut().split_at_columns(k + 1)?;
                    let v_tail = h_left.as_view().slice((k + 2)..n, k..(k + 1))?.column(0)?;
                    let dst = h_right.into_slice((k + 1)..n, 0..rem_cols)?;
                    let work_slice: &mut [T] = match opt_work.as_deref_mut() {
                        Some(w) => &mut w[..rem_cols],
                        None => &mut [],
                    };
                    apply_householder_left(v_tail, tau, dst, work_slice)?;
                }
                {
                    let (h_left, h_right) = h.view_mut().split_at_columns(k + 1)?;
                    let v_tail = h_left.as_view().slice((k + 2)..n, k..(k + 1))?.column(0)?;
                    let dst_h = h_right.into_slice(0..n, 0..rem_cols)?;
                    apply_householder_right(v_tail, tau.conj(), dst_h)?;
                }
            }
        }

        // Accumulate `Q_0 = H_0^H ... H_{n-3}^H` on `q[1..n, 1..n]` via Compact-WY GEMM (`n >= 64`).
        if n > 2 {
            let h_factors = h.view().slice(1..n, 0..(n - 2))?;
            let q_sub = q.view_mut().into_slice(1..n, 1..n)?;
            apply_wy_sequence_left(
                h_factors,
                &tau_buf[..(n - 2)],
                q_sub,
                false,
                SCHUR_WY_BLOCK,
                n >= SCHUR_WY_THRESHOLD,
                exec,
                stack_rem,
            )?;
            for k in 0..(n - 2) {
                for r in (k + 2)..n {
                    h[(r, k)] = T::ZERO;
                }
            }
        }

        // 2. Implicit QR iteration: Level-3 `dlaqr0` AED + multishift bulge chasing when
        //    `use_blocked`, or unblocked Francis `dlahqr` / complex `zlahqr` otherwise.
        if use_blocked && stack_rem.can_hold(dlaqr0_scratch_req::<T>(n, exec)) {
            schur_aed_multishift_in_place(h, q, 0, n - 1, max_abs, exec, stack_rem)?;
        } else if T::IS_REAL {
            schur_iterate_real(h, q, max_abs, exec)?;
        } else {
            schur_iterate_complex(h, q, max_abs, exec)?;
        }

        Ok(())
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.t.nrows()
    }

    /// Unitary / orthogonal Schur vector matrix `Q` (`A = Q T Qᴴ`).
    #[inline]
    pub fn q(&self) -> MatrixView<'_, T> {
        self.q.view()
    }

    /// Schur matrix `T` (quasi-upper-triangular for real `T`, upper-triangular for complex `T`).
    #[inline]
    pub fn t(&self) -> MatrixView<'_, T> {
        self.t.view()
    }

    /// Consume `self` and return `(Q, T)`.
    #[inline]
    pub fn into_parts(self) -> (Mat<T>, Mat<T>) {
        (self.q, self.t)
    }

    /// Iterate over all `n` eigenvalues extracted from `T` with **zero heap allocations**.
    #[inline]
    pub fn eigenvalues_iter(&self) -> impl ExactSizeIterator<Item = Complex<T::Real>> + '_ {
        SchurEigenvalues {
            t: self.t.view(),
            idx: 0,
            pending: None,
        }
    }

    /// Write up to `out.len()` eigenvalues from `T` into `out` with **zero heap allocations**,
    /// returning the number of eigenvalues written.
    pub fn write_eigenvalues(&self, out: &mut [Complex<T::Real>]) -> usize {
        let mut count = 0usize;
        for (slot, val) in out.iter_mut().zip(self.eigenvalues_iter()) {
            *slot = val;
            count += 1;
        }
        count
    }

    /// Extract all `n` eigenvalues from the Schur form `T`.
    pub fn eigenvalues(&self) -> Vec<Complex<T::Real>> {
        self.eigenvalues_iter().collect()
    }

    /// Compute unit-norm right eigenvectors `V` (`A V = V Λ`) from the Schur decomposition
    /// (`TREVC`), returning an `n × n` complex matrix whose column `j` corresponds to eigenvalue
    /// `j` from [`Self::eigenvalues`].
    ///
    /// # Errors
    /// Returns [`SolveError::OutOfRange`] if back-substitution of a `2 × 2` Schur block overflows.
    pub fn right_eigenvectors(&self) -> Result<Mat<Complex<T::Real>>, SolveError> {
        schur_right_eigenvectors(self.q.view(), self.t.view())
    }

    /// Compute unit-norm left eigenvectors `U` (`Uᴴ A = Λ Uᴴ`, equivalently `Aᴴ U = U Λᴴ`)
    /// from the Schur decomposition (`TREVC`), returning an `n × n` complex matrix whose column
    /// `j` corresponds to eigenvalue `j` from [`Self::eigenvalues`].
    ///
    /// # Errors
    /// Returns [`SolveError::OutOfRange`] if back-substitution of a `2 × 2` Schur block overflows.
    pub fn left_eigenvectors(&self) -> Result<Mat<Complex<T::Real>>, SolveError> {
        schur_left_eigenvectors(self.q.view(), self.t.view())
    }

    /// Reorder the Schur decomposition (`TRSEN`) so that every eigenvalue for which `select`
    /// returns `true` appears in the leading `m × m` diagonal block while preserving
    /// `Q T Qᴴ = A` to machine precision.
    ///
    /// For real `T`, conjugate eigenvalue pairs in `2 × 2` blocks stay together and are selected
    /// if `select` returns `true` for either conjugate member. Returns `(reordered_schur, m)`.
    ///
    /// # Errors
    /// Returns [`SolveError::ConvergenceFailure`] (or [`SolveError::OutOfRange`]) if swapping
    /// adjacent Schur blocks is numerically ill-conditioned and fails the subdiagonal residual
    /// verification.
    pub fn reorder(
        &self,
        mut select: impl FnMut(Complex<T::Real>) -> bool,
    ) -> Result<(Self, usize), SolveError> {
        let mut q = self.q.clone();
        let mut t = self.t.clone();
        let m = reorder_schur_in_place(&mut t, &mut q, &mut select)?;

        Ok((Self { q, t }, m))
    }
}

#[inline]
fn to_complex<T: KernelScalar>(x: T) -> Complex<T::Real> {
    Complex::from_cartesian(x.real(), x.imag())
}

fn normalize_complex_vec<R: KernelReal>(v: &mut [Complex<R>]) {
    let mut max_abs = R::ZERO;
    for &x in v.iter() {
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == R::ZERO || !max_abs.is_finite() {
        return;
    }

    let mut sum_sq = R::ZERO;
    for &x in v.iter() {
        let sr = KernelScalar::div_fast(x.re, max_abs);
        let si = KernelScalar::div_fast(x.im, max_abs);
        sum_sq += sr * sr + si * si;
    }
    let scale = max_abs * sum_sq.sqrt();
    if scale > R::ZERO && scale.is_finite() {
        for x in v.iter_mut() {
            *x = Complex::from_cartesian(
                KernelScalar::div_fast(x.re, scale),
                KernelScalar::div_fast(x.im, scale),
            );
        }
    }
}

fn solve_2x2_nullvector<R: KernelReal>(
    m00: Complex<R>,
    m01: Complex<R>,
    m10: Complex<R>,
    m11: Complex<R>,
) -> [Complex<R>; 2] {
    let r0 = m00.abs() + m01.abs();
    let r1 = m10.abs() + m11.abs();
    let mut v = if r0 >= r1 {
        if r0 == R::ZERO {
            [Complex::ONE, Complex::ZERO]
        } else {
            [m01, -m00]
        }
    } else {
        [m11, -m10]
    };
    normalize_complex_vec(&mut v);
    v
}

fn schur_right_eigenvectors<T: KernelScalar>(
    q: MatrixView<'_, T>,
    t: MatrixView<'_, T>,
) -> Result<Mat<Complex<T::Real>>, SolveError> {
    let n = t.nrows();
    if n == 0 {
        return Ok(Mat::zeros(0, 0));
    }

    let t_max = Mat::from_view(t).norm_max();
    if t_max == T::Real::ZERO {
        return Ok(Mat::from_fn(n, n, |r, c| {
            if r == c { Complex::ONE } else { Complex::ZERO }
        }));
    }

    let t_hat = Mat::from_fn(n, n, |r, c| {
        let v = t[(r, c)];
        Complex::from_cartesian(
            KernelScalar::div_fast(v.real(), t_max),
            KernelScalar::div_fast(v.imag(), t_max),
        )
    });
    let blocks = schur_blocks(t);
    let eigs: Vec<Complex<T::Real>> = SchurEigenvalues {
        t,
        idx: 0,
        pending: None,
    }
    .collect();
    let overflow_cap = T::Real::MAX.sqrt();
    let inv_cap = KernelScalar::div_fast(T::Real::ONE, overflow_cap);
    let mut out = Mat::<Complex<T::Real>>::zeros(n, n);
    let mut y = vec![Complex::<T::Real>::ZERO; n];
    let mut col_vec = vec![Complex::<T::Real>::ZERO; n];

    for (b_idx, &(j, nb)) in blocks.iter().enumerate() {
        let lam_raw = eigs[j];
        let lam = Complex::from_cartesian(
            KernelScalar::div_fast(lam_raw.re, t_max),
            KernelScalar::div_fast(lam_raw.im, t_max),
        );
        let j_end = j + nb;
        y[..j_end].fill(Complex::ZERO);

        if nb == 1 {
            y[j] = Complex::ONE;
        } else {
            let v2 = solve_2x2_nullvector(
                t_hat[(j, j)] - lam,
                t_hat[(j, j + 1)],
                t_hat[(j + 1, j)],
                t_hat[(j + 1, j + 1)] - lam,
            );
            y[j] = v2[0];
            y[j + 1] = v2[1];
        }

        for &(k, nk) in blocks[..b_idx].iter().rev() {
            if nk == 1 {
                let mut rhs = Complex::<T::Real>::ZERO;
                for (m, &ym) in y.iter().enumerate().take(j_end).skip(k + 1) {
                    rhs = Arithmetic::mul_add(-t_hat[(k, m)], ym, rhs);
                }

                let local_k = t_hat[(k, k)].abs() + lam.abs();
                let smin = (T::Real::EPSILON * local_k).max(T::Real::MIN_POSITIVE);
                let mut diag = t_hat[(k, k)] - lam;
                if diag.abs() < smin {
                    diag = Complex::from_cartesian(smin, T::Real::ZERO);
                }

                let rhs_abs = rhs.abs();
                let diag_abs = diag.abs();
                if rhs_abs * inv_cap > diag_abs {
                    let down = KernelScalar::div_fast(diag_abs, rhs_abs);
                    for val in &mut y[k + 1..j_end] {
                        *val = Complex::from_cartesian(val.re * down, val.im * down);
                    }
                    rhs = Complex::from_cartesian(rhs.re * down, rhs.im * down);
                }

                y[k] = KernelScalar::div_fast(rhs, diag);
            } else {
                let mut rhs = [Complex::<T::Real>::ZERO; 2];
                for (m, &ym) in y.iter().enumerate().take(j_end).skip(k + 2) {
                    rhs[0] = Arithmetic::mul_add(-t_hat[(k, m)], ym, rhs[0]);
                    rhs[1] = Arithmetic::mul_add(-t_hat[(k + 1, m)], ym, rhs[1]);
                }

                let local_k = t_hat[(k, k)]
                    .abs()
                    .max(t_hat[(k, k + 1)].abs())
                    .max(t_hat[(k + 1, k)].abs())
                    .max(t_hat[(k + 1, k + 1)].abs())
                    + lam.abs();
                let smin = (T::Real::EPSILON * local_k).max(T::Real::MIN_POSITIVE);
                let rhs_max = rhs[0].abs().max(rhs[1].abs());
                if rhs_max > overflow_cap {
                    let down = KernelScalar::div_fast(T::Real::ONE, rhs_max);
                    for val in &mut y[k + 2..j_end] {
                        *val = Complex::from_cartesian(val.re * down, val.im * down);
                    }
                    rhs[0] = Complex::from_cartesian(rhs[0].re * down, rhs[0].im * down);
                    rhs[1] = Complex::from_cartesian(rhs[1].re * down, rhs[1].im * down);
                }

                let sys = [
                    [t_hat[(k, k)] - lam, t_hat[(k, k + 1)]],
                    [t_hat[(k + 1, k)], t_hat[(k + 1, k + 1)] - lam],
                ];
                let sol = solve_small_complex_2x2_safeguarded(sys, rhs, smin)?;
                y[k] = sol[0];
                y[k + 1] = sol[1];
            }

            let mut max_y = T::Real::ZERO;
            for &val in &y[k..j_end] {
                max_y = max_y.max(val.abs());
            }
            if max_y > overflow_cap {
                for val in &mut y[k..j_end] {
                    *val = Complex::from_cartesian(
                        KernelScalar::div_fast(val.re, max_y),
                        KernelScalar::div_fast(val.im, max_y),
                    );
                }
            }
        }

        // Back-transform v = Q * y and normalize.
        for (r, dst) in col_vec.iter_mut().enumerate().take(n) {
            let mut sum = Complex::<T::Real>::ZERO;
            for (m, &ym) in y.iter().enumerate().take(j_end) {
                sum = Arithmetic::mul_add(to_complex(q[(r, m)]), ym, sum);
            }
            *dst = sum;
        }
        normalize_complex_vec(&mut col_vec);

        for (r, &val) in col_vec.iter().enumerate().take(n) {
            out[(r, j)] = val;
            if nb == 2 {
                out[(r, j + 1)] = val.conj();
            }
        }
    }

    Ok(out)
}

fn schur_left_eigenvectors<T: KernelScalar>(
    q: MatrixView<'_, T>,
    t: MatrixView<'_, T>,
) -> Result<Mat<Complex<T::Real>>, SolveError> {
    let n = t.nrows();
    if n == 0 {
        return Ok(Mat::zeros(0, 0));
    }

    let t_max = Mat::from_view(t).norm_max();
    if t_max == T::Real::ZERO {
        return Ok(Mat::from_fn(n, n, |r, c| {
            if r == c { Complex::ONE } else { Complex::ZERO }
        }));
    }

    let t_hat = Mat::from_fn(n, n, |r, c| {
        let v = t[(r, c)];
        Complex::from_cartesian(
            KernelScalar::div_fast(v.real(), t_max),
            KernelScalar::div_fast(v.imag(), t_max),
        )
    });
    let blocks = schur_blocks(t);
    let eigs: Vec<Complex<T::Real>> = SchurEigenvalues {
        t,
        idx: 0,
        pending: None,
    }
    .collect();
    let overflow_cap = T::Real::MAX.sqrt();
    let inv_cap = KernelScalar::div_fast(T::Real::ONE, overflow_cap);
    let mut out = Mat::<Complex<T::Real>>::zeros(n, n);
    let mut w = vec![Complex::<T::Real>::ZERO; n];
    let mut col_vec = vec![Complex::<T::Real>::ZERO; n];

    for (b_idx, &(j, nb)) in blocks.iter().enumerate() {
        let lam_raw = eigs[j];
        let lam_c = Complex::from_cartesian(
            KernelScalar::div_fast(lam_raw.re, t_max),
            -KernelScalar::div_fast(lam_raw.im, t_max),
        );
        w[j..n].fill(Complex::ZERO);

        if nb == 1 {
            w[j] = Complex::ONE;
        } else {
            // (T_jj^T - conj(lambda) I) w = 0
            let w2 = solve_2x2_nullvector(
                t_hat[(j, j)] - lam_c,
                t_hat[(j + 1, j)],
                t_hat[(j, j + 1)],
                t_hat[(j + 1, j + 1)] - lam_c,
            );
            w[j] = w2[0];
            w[j + 1] = w2[1];
        }

        for &(k, nk) in &blocks[b_idx + 1..] {
            if nk == 1 {
                let mut rhs = Complex::<T::Real>::ZERO;
                for (m, &wm) in w.iter().enumerate().take(k).skip(j) {
                    rhs = Arithmetic::mul_add(-t_hat[(m, k)].conj(), wm, rhs);
                }

                let local_k = t_hat[(k, k)].abs() + lam_c.abs();
                let smin = (T::Real::EPSILON * local_k).max(T::Real::MIN_POSITIVE);
                let mut diag = t_hat[(k, k)].conj() - lam_c;
                if diag.abs() < smin {
                    diag = Complex::from_cartesian(smin, T::Real::ZERO);
                }

                let rhs_abs = rhs.abs();
                let diag_abs = diag.abs();
                if rhs_abs * inv_cap > diag_abs {
                    let down = KernelScalar::div_fast(diag_abs, rhs_abs);
                    for val in &mut w[j..k] {
                        *val = Complex::from_cartesian(val.re * down, val.im * down);
                    }
                    rhs = Complex::from_cartesian(rhs.re * down, rhs.im * down);
                }

                w[k] = KernelScalar::div_fast(rhs, diag);
            } else {
                let mut rhs = [Complex::<T::Real>::ZERO; 2];
                for (m, &wm) in w.iter().enumerate().take(k).skip(j) {
                    rhs[0] = Arithmetic::mul_add(-t_hat[(m, k)].conj(), wm, rhs[0]);
                    rhs[1] = Arithmetic::mul_add(-t_hat[(m, k + 1)].conj(), wm, rhs[1]);
                }

                let local_k = t_hat[(k, k)]
                    .abs()
                    .max(t_hat[(k, k + 1)].abs())
                    .max(t_hat[(k + 1, k)].abs())
                    .max(t_hat[(k + 1, k + 1)].abs())
                    + lam_c.abs();
                let smin = (T::Real::EPSILON * local_k).max(T::Real::MIN_POSITIVE);
                let rhs_max = rhs[0].abs().max(rhs[1].abs());
                if rhs_max > overflow_cap {
                    let down = KernelScalar::div_fast(T::Real::ONE, rhs_max);
                    for val in &mut w[j..k] {
                        *val = Complex::from_cartesian(val.re * down, val.im * down);
                    }
                    rhs[0] = Complex::from_cartesian(rhs[0].re * down, rhs[0].im * down);
                    rhs[1] = Complex::from_cartesian(rhs[1].re * down, rhs[1].im * down);
                }

                let sys = [
                    [t_hat[(k, k)].conj() - lam_c, t_hat[(k + 1, k)].conj()],
                    [
                        t_hat[(k, k + 1)].conj(),
                        t_hat[(k + 1, k + 1)].conj() - lam_c,
                    ],
                ];
                let sol = solve_small_complex_2x2_safeguarded(sys, rhs, smin)?;
                w[k] = sol[0];
                w[k + 1] = sol[1];
            }

            let mut max_w = T::Real::ZERO;
            for &val in &w[j..k + nk] {
                max_w = max_w.max(val.abs());
            }
            if max_w > overflow_cap {
                for val in &mut w[j..k + nk] {
                    *val = Complex::from_cartesian(
                        KernelScalar::div_fast(val.re, max_w),
                        KernelScalar::div_fast(val.im, max_w),
                    );
                }
            }
        }

        // Back-transform u = Q * w and normalize.
        for (r, dst) in col_vec.iter_mut().enumerate().take(n) {
            let mut sum = Complex::<T::Real>::ZERO;
            for (m, &wm) in w.iter().enumerate().take(n).skip(j) {
                sum = Arithmetic::mul_add(to_complex(q[(r, m)]), wm, sum);
            }
            *dst = sum;
        }
        normalize_complex_vec(&mut col_vec);

        for (r, &val) in col_vec.iter().enumerate().take(n) {
            out[(r, j)] = val;
            if nb == 2 {
                out[(r, j + 1)] = val.conj();
            }
        }
    }

    Ok(out)
}

fn swap_adjacent_schur_blocks<T: KernelScalar>(
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    j1: usize,
    n1: usize,
    n2: usize,
) -> Result<(), SolveError> {
    swap_adjacent_schur_view(t.view_mut(), q.view_mut(), j1, n1, n2)
}

/// Swap two adjacent diagonal Schur blocks (`n1` at `j1`, `n2` at `j1 + n1`) on borrowed matrix
/// views `(t, q)` (shared by `Schur::reorder` and `schur_aed`).
pub(super) fn swap_adjacent_schur_view<T: KernelScalar>(
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    j1: usize,
    n1: usize,
    n2: usize,
) -> Result<(), SolveError> {
    let n = t.nrows();

    // (1, 1) swap works uniformly for real and complex via a single unitary Givens similarity.
    if n1 == 1 && n2 == 1 {
        let t00 = t[(j1, j1)];
        let t01 = t[(j1, j1 + 1)];
        let t11 = t[(j1 + 1, j1 + 1)];
        let (rot, _) = Givens::lartg(t01, t11 - t00);

        rot.apply_rows(t.reborrow(), j1, j1 + 1, j1..n);
        let rot_h = rot.adjoint();
        rot_h.apply_cols(t.reborrow(), j1, j1 + 1, 0..(j1 + 2));
        rot_h.apply_cols(q.reborrow(), j1, j1 + 1, 0..n);
        t[(j1 + 1, j1)] = T::ZERO;

        return Ok(());
    }

    // Real (1, 2), (2, 1), or (2, 2) block swap via scaled Sylvester equation + norm-pivoted
    // Householder QR (LAPACK `dlaexc` / Bai–Demmel).
    let m = n1 + n2;
    let mut t_loc = [[T::Real::ZERO; 4]; 4];
    let mut local_max = T::Real::ZERO;
    for r in 0..m {
        for c in 0..m {
            let v = t[(j1 + r, j1 + c)].real();
            t_loc[r][c] = v;
            local_max = local_max.max(v.abs());
        }
    }

    let mut zero_coupling = local_max == T::Real::ZERO;
    if !zero_coupling {
        zero_coupling = true;
        for row in t_loc.iter().take(n1) {
            for &val in row.iter().skip(n1).take(n2) {
                if val != T::Real::ZERO {
                    zero_coupling = false;
                    break;
                }
            }
        }
    }

    let u = if zero_coupling {
        let mut perm = [[T::Real::ZERO; 4]; 4];
        for q_idx in 0..n2 {
            perm[n1 + q_idx][q_idx] = T::Real::ONE;
        }
        for p in 0..n1 {
            perm[p][n2 + p] = T::Real::ONE;
        }
        perm
    } else {
        let solve_local = |loc: [[T::Real; 4]; 4],
                           b1: usize,
                           b2: usize|
         -> Option<[[T::Real; 4]; 4]> {
            let mm = b1 + b2;
            let dd = b1 * b2;
            let mut sc = T::Real::ZERO;
            for row in loc.iter().take(mm) {
                for &val in row.iter().take(mm) {
                    sc = sc.max(val.abs());
                }
            }
            if sc == T::Real::ZERO || !sc.is_finite() {
                return None;
            }

            let mut t_hat = [[T::Real::ZERO; 4]; 4];
            for r in 0..mm {
                for c in 0..mm {
                    t_hat[r][c] = KernelScalar::div_fast(loc[r][c], sc);
                }
            }

            let mut sys = [[T::Real::ZERO; 4]; 4];
            let mut rhs = [T::Real::ZERO; 4];
            for q_idx in 0..b2 {
                for p_idx in 0..b1 {
                    let row = q_idx * b1 + p_idx;
                    rhs[row] = t_hat[p_idx][b1 + q_idx];
                    for rr in 0..b1 {
                        sys[row][q_idx * b1 + rr] += t_hat[p_idx][rr];
                    }
                    for ss in 0..b2 {
                        sys[row][ss * b1 + p_idx] -= t_hat[b1 + ss][b1 + q_idx];
                    }
                }
            }

            let (x_vec, scale, exact_zero) =
                crate::spectral::qz::solve_small_complete_pivot_scaled::<T::Real, 4>(sys, rhs, dd);
            if !scale.is_finite() || scale == T::Real::ZERO {
                return None;
            }

            let mut w = [[T::Real::ZERO; 2]; 4];
            let mut x_max = T::Real::ZERO;
            for q_idx in 0..b2 {
                for p_idx in 0..b1 {
                    let v = x_vec[q_idx * b1 + p_idx];
                    w[p_idx][q_idx] = v;
                    x_max = x_max.max(v.abs());
                }
                w[b1 + q_idx][q_idx] = -scale;
            }
            if b1 == 2 && b2 == 2 && (exact_zero || scale <= T::Real::EPSILON * x_max) {
                return None;
            }

            let u_cand = crate::spectral::qz::householder_qr_small_real(w, mm, b2);

            let mut local = [[T::Real::ZERO; 4]; 4];
            for i in 0..mm {
                for j in 0..mm {
                    let mut acc = T::Real::ZERO;
                    for p in 0..mm {
                        for r in 0..mm {
                            acc += u_cand[p][i] * t_hat[p][r] * u_cand[r][j];
                        }
                    }
                    local[i][j] = acc;
                }
            }

            let mut sub_err = T::Real::ZERO;
            for row in local.iter().take(mm).skip(b2) {
                for &val in row.iter().take(b2) {
                    sub_err = sub_err.max(val.abs());
                }
            }

            let thresh = T::Real::EPSILON * T::Real::from_f64(20.0);
            if sub_err.is_finite() && sub_err <= thresh {
                Some(u_cand)
            } else {
                None
            }
        };

        if let Some(u_fwd) = solve_local(t_loc, n1, n2) {
            u_fwd
        } else {
            // Dual fallback via reverse-transposed block J T_loc^T J.
            let mut t_rev = [[T::Real::ZERO; 4]; 4];
            for r in 0..m {
                for c in 0..m {
                    t_rev[r][c] = t_loc[m - 1 - c][m - 1 - r];
                }
            }
            let Some(u_rev) = solve_local(t_rev, n2, n1) else {
                return Err(SolveError::ConvergenceFailure);
            };
            let mut u_dual = [[T::Real::ZERO; 4]; 4];
            for r in 0..m {
                for c in 0..m {
                    u_dual[r][c] = u_rev[m - 1 - r][m - 1 - c];
                }
            }
            u_dual
        }
    };

    // Apply U^T on the left to rows j1..j1+m of T (cols j1..n).
    for c in j1..n {
        let mut tmp = [T::ZERO; 4];
        for (i, dst) in tmp.iter_mut().enumerate().take(m) {
            let mut acc = T::ZERO;
            for (p, u_row) in u.iter().enumerate().take(m) {
                acc = Arithmetic::mul_add(T::from_real(u_row[i]), t[(j1 + p, c)], acc);
            }
            *dst = acc;
        }
        for (i, &val) in tmp.iter().enumerate().take(m) {
            t[(j1 + i, c)] = val;
        }
    }
    // Apply U on the right to cols j1..j1+m of T (rows 0..j1+m).
    for r in 0..(j1 + m) {
        let mut tmp = [T::ZERO; 4];
        for (j, dst) in tmp.iter_mut().enumerate().take(m) {
            let mut acc = T::ZERO;
            for (p, u_row) in u.iter().enumerate().take(m) {
                acc = Arithmetic::mul_add(t[(r, j1 + p)], T::from_real(u_row[j]), acc);
            }
            *dst = acc;
        }
        for (j, &val) in tmp.iter().enumerate().take(m) {
            t[(r, j1 + j)] = val;
        }
    }
    // Apply U on the right to cols j1..j1+m of Q (rows 0..n).
    for r in 0..n {
        let mut tmp = [T::ZERO; 4];
        for (j, dst) in tmp.iter_mut().enumerate().take(m) {
            let mut acc = T::ZERO;
            for (p, u_row) in u.iter().enumerate().take(m) {
                acc = Arithmetic::mul_add(q[(r, j1 + p)], T::from_real(u_row[j]), acc);
            }
            *dst = acc;
        }
        for (j, &val) in tmp.iter().enumerate().take(m) {
            q[(r, j1 + j)] = val;
        }
    }

    // Explicitly zero the subdiagonal block below the moved leading block.
    for r in n2..m {
        for c in 0..n2 {
            t[(j1 + r, j1 + c)] = T::ZERO;
        }
    }

    if T::IS_REAL {
        if n2 == 2 {
            standardize_real_2x2_view(t.reborrow(), q.reborrow(), j1, n);
        }
        if n1 == 2 {
            standardize_real_2x2_view(t.reborrow(), q.reborrow(), j1 + n2, n);
        }
    }

    Ok(())
}

fn reorder_schur_in_place<T: KernelScalar>(
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    select: &mut impl FnMut(Complex<T::Real>) -> bool,
) -> Result<usize, SolveError> {
    let n = t.nrows();
    if n == 0 {
        return Ok(0);
    }

    let initial_blocks = schur_blocks(t.view());
    let eigs: Vec<Complex<T::Real>> = SchurEigenvalues {
        t: t.view(),
        idx: 0,
        pending: None,
    }
    .collect();

    // Track (start_idx, block_size, is_selected) for each diagonal block.
    let mut blocks: Vec<(usize, usize, bool)> = initial_blocks
        .into_iter()
        .map(|(start, sz)| {
            let sel = if sz == 2 {
                select(eigs[start]) || select(eigs[start + 1])
            } else {
                select(eigs[start])
            };
            (start, sz, sel)
        })
        .collect();

    let mut target_block = 0usize;
    let mut selected_dim = 0usize;

    for b in 0..blocks.len() {
        if !blocks[b].2 {
            continue;
        }

        let mut cur = b;
        while cur > target_block {
            let prev = cur - 1;
            let j1 = blocks[prev].0;
            let n1 = blocks[prev].1;
            let n2 = blocks[cur].1;

            swap_adjacent_schur_blocks(t, q, j1, n1, n2)?;

            let prev_sel = blocks[prev].2;
            let cur_sel = blocks[cur].2;
            blocks[prev] = (j1, n2, cur_sel);
            blocks[cur] = (j1 + n2, n1, prev_sel);
            cur = prev;
        }

        selected_dim += blocks[target_block].1;
        target_block += 1;
    }

    Ok(selected_dim)
}

/// Unblocked Schur QR iteration on active block `ilo..=ihi` of owned `(h, q)` (used by `schur_aed`).
pub(super) fn qr_submatrix_in_place<T: KernelScalar>(
    h: &mut Mat<T>,
    q: &mut Mat<T>,
    ilo: usize,
    ihi: usize,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    qr_view_in_place(h.view_mut(), q.view_mut(), ilo, ihi, exec)
}

/// Unblocked Francis double-shift (`dlahqr`) / complex Wilkinson (`zlahqr`) QR iteration on active
/// block `ilo..=ihi` of borrowed `(h, q)` (without final rescaling), used by `schur_aed` windows.
pub(super) fn qr_view_in_place<T: KernelScalar>(
    h: MatrixViewMut<'_, T>,
    q: MatrixViewMut<'_, T>,
    ilo: usize,
    ihi: usize,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    if T::IS_REAL {
        qr_view_real(h, q, ilo, ihi, exec)
    } else {
        qr_view_complex(h, q, ilo, ihi, exec)
    }
}

fn qr_view_real<T: KernelScalar>(
    mut h: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    ilo: usize,
    ihi: usize,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = h.nrows();
    let q_rows = q.nrows();

    if ihi <= ilo {
        return Ok(());
    }

    let eps = T::Real::EPSILON;
    let small_num = KernelScalar::div_fast(
        T::Real::MIN_POSITIVE * T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE),
        eps,
    );
    let dat1 = T::Real::from_f64(0.75);
    let dat2 = T::Real::from_f64(-0.4375);
    let max_total_iter = 60 * (ihi - ilo + 1).max(10);
    let mut total_iter = 0usize;
    let mut iter_block = 0usize;
    let mut iu = ihi;

    while iu > ilo {
        exec.check_cancelled()?;
        let mut l = ilo;

        for i in ((ilo + 1)..=iu).rev() {
            let sub = h[(i, i - 1)].abs();

            if sub <= small_num {
                h[(i, i - 1)] = T::ZERO;
                l = i;
                break;
            }

            let mut tst = h[(i - 1, i - 1)].abs() + h[(i, i)].abs();

            if tst == T::Real::ZERO {
                if i >= ilo + 2 {
                    tst += h[(i - 1, i - 2)].abs();
                }

                if i < ihi {
                    tst += h[(i + 1, i)].abs();
                }
            }

            if sub <= (eps * tst).max(small_num) {
                h[(i, i - 1)] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            iu -= 1;
            iter_block = 0;
            continue;
        }

        if l == iu - 1 {
            standardize_real_2x2_view(h.reborrow(), q.reborrow(), l, n);

            if l <= ilo {
                break;
            }

            iu = l - 1;
            iter_block = 0;
            continue;
        }

        iter_block += 1;
        total_iter += 1;

        if total_iter > max_total_iter {
            return Err(SolveError::ConvergenceFailure);
        }

        let (h11, h22, h12, h21) = if iter_block.is_multiple_of(10) {
            let s = h[(iu, iu - 1)].abs() + h[(iu - 1, iu - 2)].abs();
            let diag = dat1 * s + h[(iu, iu)].real();
            (diag, diag, dat2 * s, s)
        } else if iter_block % 10 == 5 {
            let s = h[(l + 1, l)].abs() + h[(l + 2, l + 1)].abs();
            let diag = dat1 * s + h[(l, l)].real();
            (diag, diag, dat2 * s, s)
        } else {
            (
                h[(iu - 1, iu - 1)].real(),
                h[(iu, iu)].real(),
                h[(iu - 1, iu)].real(),
                h[(iu, iu - 1)].real(),
            )
        };

        let mut m = l;
        let mut v = [T::Real::ZERO; 3];

        for cand in (l..=(iu - 2)).rev() {
            let h00 = h[(cand, cand)].real();
            let h01 = h[(cand, cand + 1)].real();
            let h10 = h[(cand + 1, cand)].real();
            let s = h11 - h00;
            let t = h22 - h00;
            let q_val = h[(cand + 1, cand + 1)].real() - h00 - s - t;
            let r = h[(cand + 2, cand + 1)].real();
            let m_scale = s
                .abs()
                .max(t.abs())
                .max(h12.abs())
                .max(h21.abs())
                .max(h10.abs())
                .max(h01.abs())
                .max(q_val.abs())
                .max(r.abs());
            let (p_s, q_s, r_s) = if m_scale == T::Real::ZERO {
                (T::Real::ONE, T::Real::ZERO, T::Real::ZERO)
            } else {
                let ss = KernelScalar::div_fast(s, m_scale);
                let ts = KernelScalar::div_fast(t, m_scale);
                let h12s = KernelScalar::div_fast(h12, m_scale);
                let h21s = KernelScalar::div_fast(h21, m_scale);
                let h10s = KernelScalar::div_fast(h10, m_scale);
                let h01s = KernelScalar::div_fast(h01, m_scale);
                let qs = KernelScalar::div_fast(q_val, m_scale);
                let rs = KernelScalar::div_fast(r, m_scale);
                (ss * ts - h12s * h21s + h01s * h10s, qs * h10s, rs * h10s)
            };
            let sum = p_s.abs() + q_s.abs() + r_s.abs();

            if !sum.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if sum == T::Real::ZERO {
                v = [T::Real::ONE, T::Real::ZERO, T::Real::ZERO];
            } else {
                v = [
                    KernelScalar::div_fast(p_s, sum),
                    KernelScalar::div_fast(q_s, sum),
                    KernelScalar::div_fast(r_s, sum),
                ];
            }

            m = cand;

            if cand == l {
                break;
            }

            let lhs = h[(cand, cand - 1)].abs() * (v[1].abs() + v[2].abs());
            let rhs = eps
                * v[0].abs()
                * (h[(cand - 1, cand - 1)].abs() + h00.abs() + h[(cand + 1, cand + 1)].abs());

            if lhs <= rhs {
                break;
            }
        }

        for k in m..iu {
            let nr = (iu - k + 1).min(3);

            if k > m {
                v[0] = h[(k, k - 1)].real();
                v[1] = h[(k + 1, k - 1)].real();
                v[2] = if nr == 3 {
                    h[(k + 2, k - 1)].real()
                } else {
                    T::Real::ZERO
                };
            }

            let (refl, tau, alpha) = householder_small_real(&v, nr);

            if tau == T::Real::ZERO {
                continue;
            }

            if k > m {
                h[(k, k - 1)] = T::from_real(alpha);
                h[(k + 1, k - 1)] = T::ZERO;

                if nr == 3 {
                    h[(k + 2, k - 1)] = T::ZERO;
                }
            } else if m > l {
                let scale = T::Real::ONE - tau * refl[0] * refl[0];
                h[(m, m - 1)] = h[(m, m - 1)].scale(scale);
            }

            if nr == 3 {
                let (v0, v1, v2) = (refl[0], refl[1], refl[2]);
                let (t0, t1, t2) = (tau * v0, tau * v1, tau * v2);

                for c in k..n {
                    let dot =
                        h[(k, c)].scale(v0) + h[(k + 1, c)].scale(v1) + h[(k + 2, c)].scale(v2);
                    h[(k, c)] -= dot.scale(t0);
                    h[(k + 1, c)] -= dot.scale(t1);
                    h[(k + 2, c)] -= dot.scale(t2);
                }

                let r_end = (k + 4).min(iu + 1);

                for r in 0..r_end {
                    let dot =
                        h[(r, k)].scale(v0) + h[(r, k + 1)].scale(v1) + h[(r, k + 2)].scale(v2);
                    h[(r, k)] -= dot.scale(t0);
                    h[(r, k + 1)] -= dot.scale(t1);
                    h[(r, k + 2)] -= dot.scale(t2);
                }

                for r in 0..q_rows {
                    let dot =
                        q[(r, k)].scale(v0) + q[(r, k + 1)].scale(v1) + q[(r, k + 2)].scale(v2);
                    q[(r, k)] -= dot.scale(t0);
                    q[(r, k + 1)] -= dot.scale(t1);
                    q[(r, k + 2)] -= dot.scale(t2);
                }
            } else {
                let (v0, v1) = (refl[0], refl[1]);
                let (t0, t1) = (tau * v0, tau * v1);

                for c in k..n {
                    let dot = h[(k, c)].scale(v0) + h[(k + 1, c)].scale(v1);
                    h[(k, c)] -= dot.scale(t0);
                    h[(k + 1, c)] -= dot.scale(t1);
                }

                let r_end = iu + 1;

                for r in 0..r_end {
                    let dot = h[(r, k)].scale(v0) + h[(r, k + 1)].scale(v1);
                    h[(r, k)] -= dot.scale(t0);
                    h[(r, k + 1)] -= dot.scale(t1);
                }

                for r in 0..q_rows {
                    let dot = q[(r, k)].scale(v0) + q[(r, k + 1)].scale(v1);
                    q[(r, k)] -= dot.scale(t0);
                    q[(r, k + 1)] -= dot.scale(t1);
                }
            }
        }
    }

    for i in ilo..=ihi {
        for j in ilo..i.saturating_sub(1) {
            h[(i, j)] = T::ZERO;
        }
    }

    Ok(())
}

fn qr_view_complex<T: KernelScalar>(
    mut h: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    ilo: usize,
    ihi: usize,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = h.nrows();
    let q_rows = q.nrows();

    if ihi <= ilo {
        return Ok(());
    }

    let eps = T::Real::EPSILON;
    let small_num = KernelScalar::div_fast(
        T::Real::MIN_POSITIVE * T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE),
        eps,
    );
    let unit_phase =
        make_complex_field::<T>(T::Real::from_f64(0.736_512), T::Real::from_f64(0.676_424));
    let half = T::Real::from_f64(0.5);
    let max_total_iter = 60 * (ihi - ilo + 1).max(10);
    let mut total_iter = 0usize;
    let mut iter_block = 0usize;
    let mut iu = ihi;

    while iu > ilo {
        exec.check_cancelled()?;
        let mut l = ilo;

        for i in ((ilo + 1)..=iu).rev() {
            let sub = h[(i, i - 1)].abs();

            if sub <= small_num {
                h[(i, i - 1)] = T::ZERO;
                l = i;
                break;
            }

            let mut tst = h[(i - 1, i - 1)].abs() + h[(i, i)].abs();

            if tst == T::Real::ZERO {
                if i >= ilo + 2 {
                    tst += h[(i - 1, i - 2)].abs();
                }

                if i < ihi {
                    tst += h[(i + 1, i)].abs();
                }
            }

            if sub <= (eps * tst).max(small_num) {
                h[(i, i - 1)] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            iu -= 1;
            iter_block = 0;
            continue;
        }

        iter_block += 1;
        total_iter += 1;

        if total_iter > max_total_iter {
            return Err(SolveError::ConvergenceFailure);
        }

        let shift = if iter_block.is_multiple_of(10) {
            let prev = if iu >= l + 2 {
                h[(iu - 1, iu - 2)].abs()
            } else {
                T::Real::ZERO
            };
            let s = h[(iu, iu - 1)].abs() + prev;
            h[(iu, iu)] + unit_phase.scale(s)
        } else if iter_block % 10 == 5 {
            let next = if l + 2 <= iu {
                h[(l + 2, l + 1)].abs()
            } else {
                T::Real::ZERO
            };
            let s = h[(l + 1, l)].abs() + next;
            h[(l, l)] + unit_phase.scale(s)
        } else {
            let h11 = h[(iu - 1, iu - 1)];
            let h12 = h[(iu - 1, iu)];
            let h21 = h[(iu, iu - 1)];
            let h22 = h[(iu, iu)];
            let diff_raw = h11 - h22;
            let sc = diff_raw.abs().max(h12.abs()).max(h21.abs());

            if sc == T::Real::ZERO {
                h22
            } else {
                let sc_t = T::from_real(sc);
                let diff_s = KernelScalar::div_fast(diff_raw, sc_t).scale(half);
                let h12_s = KernelScalar::div_fast(h12, sc_t);
                let h21_s = KernelScalar::div_fast(h21, sc_t);
                let disc =
                    KernelScalar::mul_fast(diff_s, diff_s) + KernelScalar::mul_fast(h12_s, h21_s);
                let root = complex_sqrt_field(disc);
                let d_plus = diff_s + root;
                let d_minus = diff_s - root;
                let denom = if d_plus.abs() >= d_minus.abs() {
                    d_plus
                } else {
                    d_minus
                };

                if denom == T::ZERO {
                    h22
                } else {
                    h22 - KernelScalar::div_fast(KernelScalar::mul_fast(h12_s, h21_s), denom)
                        .scale(sc)
                }
            }
        };

        let mut x0 = h[(l, l)] - shift;
        let mut x1 = h[(l + 1, l)];

        for k in l..iu {
            if k > l {
                x0 = h[(k, k - 1)];
                x1 = h[(k + 1, k - 1)];
            }

            let (gl, r) = Givens::lartg(x0, x1);

            if k > l {
                h[(k, k - 1)] = r;
                h[(k + 1, k - 1)] = T::ZERO;
            }

            if !gl.is_identity() {
                gl.apply_rows(h.reborrow(), k, k + 1, k..n);
                let gl_adj = gl.adjoint();
                let r_end = (k + 3).min(iu + 1);
                gl_adj.apply_cols(h.reborrow(), k, k + 1, 0..r_end);
                gl_adj.apply_cols(q.reborrow(), k, k + 1, 0..q_rows);
            }
        }
    }

    for i in ilo..=ihi {
        for j in ilo..i {
            h[(i, j)] = T::ZERO;
        }
    }

    Ok(())
}

/// Francis double-shift implicit QR iteration (`dlahqr`) on real upper-Hessenberg `h`.
fn schur_iterate_real<T: KernelScalar>(
    h: &mut Mat<T>,
    q: &mut Mat<T>,
    max_abs: T::Real,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = h.nrows();
    let eps = T::Real::EPSILON;
    let small_num = KernelScalar::div_fast(
        T::Real::MIN_POSITIVE * T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE),
        eps,
    );
    let dat1 = T::Real::from_f64(0.75);
    let dat2 = T::Real::from_f64(-0.4375);
    let max_total_iter = 60 * n.max(10);
    let mut total_iter = 0usize;
    let mut iter_block = 0usize;
    let mut iu = n - 1;

    while iu > 0 {
        exec.check_cancelled()?;
        let mut l = 0usize;
        for i in (1..=iu).rev() {
            let sub = h[(i, i - 1)].abs();
            if sub <= small_num {
                h[(i, i - 1)] = T::ZERO;
                l = i;
                break;
            }
            let mut tst = h[(i - 1, i - 1)].abs() + h[(i, i)].abs();
            if tst == T::Real::ZERO {
                if i >= 2 {
                    tst += h[(i - 1, i - 2)].abs();
                }
                if i + 1 < n {
                    tst += h[(i + 1, i)].abs();
                }
            }
            if sub <= (eps * tst).max(small_num) {
                h[(i, i - 1)] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            iu -= 1;
            iter_block = 0;
            continue;
        }

        if l == iu - 1 {
            standardize_real_2x2(h, q, l, n);
            if l == 0 {
                break;
            }
            iu = l - 1;
            iter_block = 0;
            continue;
        }

        iter_block += 1;
        total_iter += 1;
        if total_iter > max_total_iter {
            return Err(SolveError::ConvergenceFailure);
        }

        let (h11, h22, h12, h21) = if iter_block.is_multiple_of(10) {
            let s = h[(iu, iu - 1)].abs() + h[(iu - 1, iu - 2)].abs();
            let diag = dat1 * s + h[(iu, iu)].real();
            (diag, diag, dat2 * s, s)
        } else if iter_block % 10 == 5 {
            let s = h[(l + 1, l)].abs() + h[(l + 2, l + 1)].abs();
            let diag = dat1 * s + h[(l, l)].real();
            (diag, diag, dat2 * s, s)
        } else {
            (
                h[(iu - 1, iu - 1)].real(),
                h[(iu, iu)].real(),
                h[(iu - 1, iu)].real(),
                h[(iu, iu - 1)].real(),
            )
        };

        let mut m = l;
        let mut v = [T::Real::ZERO; 3];
        for cand in (l..=(iu - 2)).rev() {
            let h00 = h[(cand, cand)].real();
            let h01 = h[(cand, cand + 1)].real();
            let h10 = h[(cand + 1, cand)].real();
            let s = h11 - h00;
            let t = h22 - h00;
            let q_val = h[(cand + 1, cand + 1)].real() - h00 - s - t;
            let r = h[(cand + 2, cand + 1)].real();
            let m_scale = s
                .abs()
                .max(t.abs())
                .max(h12.abs())
                .max(h21.abs())
                .max(h10.abs())
                .max(h01.abs())
                .max(q_val.abs())
                .max(r.abs());
            let (p_s, q_s, r_s) = if m_scale == T::Real::ZERO {
                (T::Real::ONE, T::Real::ZERO, T::Real::ZERO)
            } else {
                let ss = KernelScalar::div_fast(s, m_scale);
                let ts = KernelScalar::div_fast(t, m_scale);
                let h12s = KernelScalar::div_fast(h12, m_scale);
                let h21s = KernelScalar::div_fast(h21, m_scale);
                let h10s = KernelScalar::div_fast(h10, m_scale);
                let h01s = KernelScalar::div_fast(h01, m_scale);
                let qs = KernelScalar::div_fast(q_val, m_scale);
                let rs = KernelScalar::div_fast(r, m_scale);
                (ss * ts - h12s * h21s + h01s * h10s, qs * h10s, rs * h10s)
            };
            let sum = p_s.abs() + q_s.abs() + r_s.abs();
            if !sum.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if sum == T::Real::ZERO {
                v = [T::Real::ONE, T::Real::ZERO, T::Real::ZERO];
            } else {
                v = [
                    KernelScalar::div_fast(p_s, sum),
                    KernelScalar::div_fast(q_s, sum),
                    KernelScalar::div_fast(r_s, sum),
                ];
            }
            m = cand;
            if cand == l {
                break;
            }
            let lhs = h[(cand, cand - 1)].abs() * (v[1].abs() + v[2].abs());
            let rhs = eps
                * v[0].abs()
                * (h[(cand - 1, cand - 1)].abs() + h00.abs() + h[(cand + 1, cand + 1)].abs());
            if lhs <= rhs {
                break;
            }
        }

        for k in m..iu {
            let nr = (iu - k + 1).min(3);
            if k > m {
                v[0] = h[(k, k - 1)].real();
                v[1] = h[(k + 1, k - 1)].real();
                v[2] = if nr == 3 {
                    h[(k + 2, k - 1)].real()
                } else {
                    T::Real::ZERO
                };
            }

            let (refl, tau, alpha) = householder_small_real(&v, nr);
            if tau == T::Real::ZERO {
                continue;
            }

            if k > m {
                h[(k, k - 1)] = T::from_real(alpha);
                h[(k + 1, k - 1)] = T::ZERO;
                if nr == 3 {
                    h[(k + 2, k - 1)] = T::ZERO;
                }
            } else if m > l {
                let scale = T::Real::ONE - tau * refl[0] * refl[0];
                h[(m, m - 1)] = h[(m, m - 1)].scale(scale);
            }

            if nr == 3 {
                let (v0, v1, v2) = (refl[0], refl[1], refl[2]);
                let (t0, t1, t2) = (tau * v0, tau * v1, tau * v2);
                for c in k..n {
                    let dot =
                        h[(k, c)].scale(v0) + h[(k + 1, c)].scale(v1) + h[(k + 2, c)].scale(v2);
                    h[(k, c)] -= dot.scale(t0);
                    h[(k + 1, c)] -= dot.scale(t1);
                    h[(k + 2, c)] -= dot.scale(t2);
                }
                let r_end = (k + 4).min(iu + 1);
                for r in 0..r_end {
                    let dot =
                        h[(r, k)].scale(v0) + h[(r, k + 1)].scale(v1) + h[(r, k + 2)].scale(v2);
                    h[(r, k)] -= dot.scale(t0);
                    h[(r, k + 1)] -= dot.scale(t1);
                    h[(r, k + 2)] -= dot.scale(t2);
                }
                for r in 0..n {
                    let dot =
                        q[(r, k)].scale(v0) + q[(r, k + 1)].scale(v1) + q[(r, k + 2)].scale(v2);
                    q[(r, k)] -= dot.scale(t0);
                    q[(r, k + 1)] -= dot.scale(t1);
                    q[(r, k + 2)] -= dot.scale(t2);
                }
            } else {
                let (v0, v1) = (refl[0], refl[1]);
                let (t0, t1) = (tau * v0, tau * v1);
                for c in k..n {
                    let dot = h[(k, c)].scale(v0) + h[(k + 1, c)].scale(v1);
                    h[(k, c)] -= dot.scale(t0);
                    h[(k + 1, c)] -= dot.scale(t1);
                }
                let r_end = iu + 1;
                for r in 0..r_end {
                    let dot = h[(r, k)].scale(v0) + h[(r, k + 1)].scale(v1);
                    h[(r, k)] -= dot.scale(t0);
                    h[(r, k + 1)] -= dot.scale(t1);
                }
                for r in 0..n {
                    let dot = q[(r, k)].scale(v0) + q[(r, k + 1)].scale(v1);
                    q[(r, k)] -= dot.scale(t0);
                    q[(r, k + 1)] -= dot.scale(t1);
                }
            }
        }
    }

    // Clean strict lower-triangular noise below the subdiagonal and rescale `T`.
    for i in 0..n {
        for j in 0..n {
            if i > j + 1 {
                h[(i, j)] = T::ZERO;
            } else {
                let scaled = h[(i, j)].scale(max_abs);
                if !scaled.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                h[(i, j)] = scaled;
            }
        }
    }

    // Re-check 2x2 real blocks after final rescaling in case tiny off-diagonal `b` underflowed
    // to zero while `c` stayed nonzero.
    let mut i = 0usize;
    while i + 1 < n {
        if h[(i + 1, i)] != T::ZERO {
            if h[(i, i + 1)] == T::ZERO {
                standardize_real_2x2(h, q, i, n);
            }
            i += 2;
        } else {
            i += 1;
        }
    }

    Ok(())
}

/// Single-shift complex Wilkinson implicit QR iteration (`zhseqr` / `zlahqr`) reducing
/// complex upper-Hessenberg `h` to strictly upper-triangular Schur form.
fn schur_iterate_complex<T: KernelScalar>(
    h: &mut Mat<T>,
    q: &mut Mat<T>,
    max_abs: T::Real,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = h.nrows();
    let eps = T::Real::EPSILON;
    let small_num = KernelScalar::div_fast(
        T::Real::MIN_POSITIVE * T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE),
        eps,
    );
    let unit_phase =
        make_complex_field::<T>(T::Real::from_f64(0.736_512), T::Real::from_f64(0.676_424));
    let half = T::Real::from_f64(0.5);
    let max_total_iter = 60 * n.max(10);
    let mut total_iter = 0usize;
    let mut iter_block = 0usize;
    let mut iu = n - 1;

    while iu > 0 {
        exec.check_cancelled()?;
        let mut l = 0usize;
        for i in (1..=iu).rev() {
            let sub = h[(i, i - 1)].abs();
            if sub <= small_num {
                h[(i, i - 1)] = T::ZERO;
                l = i;
                break;
            }
            let mut tst = h[(i - 1, i - 1)].abs() + h[(i, i)].abs();
            if tst == T::Real::ZERO {
                if i >= 2 {
                    tst += h[(i - 1, i - 2)].abs();
                }
                if i + 1 < n {
                    tst += h[(i + 1, i)].abs();
                }
            }
            if sub <= (eps * tst).max(small_num) {
                h[(i, i - 1)] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            iu -= 1;
            iter_block = 0;
            continue;
        }

        iter_block += 1;
        total_iter += 1;
        if total_iter > max_total_iter {
            return Err(SolveError::ConvergenceFailure);
        }

        let shift = if iter_block.is_multiple_of(10) {
            let prev = if iu >= l + 2 {
                h[(iu - 1, iu - 2)].abs()
            } else {
                T::Real::ZERO
            };
            let s = h[(iu, iu - 1)].abs() + prev;
            h[(iu, iu)] + unit_phase.scale(s)
        } else if iter_block % 10 == 5 {
            let next = if l + 2 <= iu {
                h[(l + 2, l + 1)].abs()
            } else {
                T::Real::ZERO
            };
            let s = h[(l + 1, l)].abs() + next;
            h[(l, l)] + unit_phase.scale(s)
        } else {
            let h11 = h[(iu - 1, iu - 1)];
            let h12 = h[(iu - 1, iu)];
            let h21 = h[(iu, iu - 1)];
            let h22 = h[(iu, iu)];
            let diff_raw = h11 - h22;
            let sc = diff_raw.abs().max(h12.abs()).max(h21.abs());
            if sc == T::Real::ZERO {
                h22
            } else {
                let sc_t = T::from_real(sc);
                let diff_s = KernelScalar::div_fast(diff_raw, sc_t).scale(half);
                let h12_s = KernelScalar::div_fast(h12, sc_t);
                let h21_s = KernelScalar::div_fast(h21, sc_t);
                let disc =
                    KernelScalar::mul_fast(diff_s, diff_s) + KernelScalar::mul_fast(h12_s, h21_s);
                let root = complex_sqrt_field(disc);
                let d_plus = diff_s + root;
                let d_minus = diff_s - root;
                let denom = if d_plus.abs() >= d_minus.abs() {
                    d_plus
                } else {
                    d_minus
                };
                if denom == T::ZERO {
                    h22
                } else {
                    h22 - KernelScalar::div_fast(KernelScalar::mul_fast(h12_s, h21_s), denom)
                        .scale(sc)
                }
            }
        };

        let mut x0 = h[(l, l)] - shift;
        let mut x1 = h[(l + 1, l)];
        for k in l..iu {
            if k > l {
                x0 = h[(k, k - 1)];
                x1 = h[(k + 1, k - 1)];
            }
            let (gl, r) = Givens::lartg(x0, x1);
            if k > l {
                h[(k, k - 1)] = r;
                h[(k + 1, k - 1)] = T::ZERO;
            }
            if !gl.is_identity() {
                gl.apply_rows(h.view_mut(), k, k + 1, k..n);
                let gl_adj = gl.adjoint();
                let r_end = (k + 3).min(iu + 1);
                gl_adj.apply_cols(h.view_mut(), k, k + 1, 0..r_end);
                gl_adj.apply_cols(q.view_mut(), k, k + 1, 0..n);
            }
        }
    }

    // Strictly upper-triangularize `T` and rescale by `max_abs`.
    for i in 0..n {
        for j in 0..n {
            if i > j {
                h[(i, j)] = T::ZERO;
            } else {
                let scaled = h[(i, j)].scale(max_abs);
                if !scaled.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                h[(i, j)] = scaled;
            }
        }
    }

    Ok(())
}

struct SchurEigenvalues<'a, T: KernelScalar> {
    t: MatrixView<'a, T>,
    idx: usize,
    pending: Option<Complex<T::Real>>,
}

impl<T: KernelScalar> Iterator for SchurEigenvalues<'_, T> {
    type Item = Complex<T::Real>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(val) = self.pending.take() {
            return Some(val);
        }
        let n = self.t.nrows();
        let i = self.idx;
        if i >= n {
            return None;
        }
        if !T::IS_REAL {
            self.idx = i + 1;
            let diag = self.t[(i, i)];
            return Some(Complex::from_cartesian(diag.real(), diag.imag()));
        }
        if i + 1 < n && self.t[(i + 1, i)] != T::ZERO {
            let a = self.t[(i, i)].real();
            let b = self.t[(i, i + 1)].real();
            let c = self.t[(i + 1, i)].real();
            let d = self.t[(i + 1, i + 1)].real();
            let tr_half = a.midpoint(d);
            let diff_half = a.midpoint(-d);
            let scale = diff_half.abs().max(b.abs()).max(c.abs());
            let (e1, e2) = if scale == T::Real::ZERO {
                let z = Complex::from_cartesian(tr_half, T::Real::ZERO);
                (z, z)
            } else {
                let dh = KernelScalar::div_fast(diff_half, scale);
                let bs = KernelScalar::div_fast(b, scale);
                let cs = KernelScalar::div_fast(c, scale);
                let disc = dh * dh + bs * cs;
                if disc < T::Real::ZERO {
                    let imag = scale * (-disc).sqrt();
                    (
                        Complex::from_cartesian(tr_half, imag),
                        Complex::from_cartesian(tr_half, -imag),
                    )
                } else {
                    let root = scale * disc.sqrt();
                    (
                        Complex::from_cartesian(tr_half + root, T::Real::ZERO),
                        Complex::from_cartesian(tr_half - root, T::Real::ZERO),
                    )
                }
            };
            self.idx = i + 2;
            self.pending = Some(e2);
            Some(e1)
        } else {
            self.idx = i + 1;
            Some(Complex::from_cartesian(
                self.t[(i, i)].real(),
                T::Real::ZERO,
            ))
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = (self.t.nrows() - self.idx) + usize::from(self.pending.is_some());
        (rem, Some(rem))
    }
}

impl<T: KernelScalar> ExactSizeIterator for SchurEigenvalues<'_, T> {}

pub(super) fn standardize_real_2x2_pub<T: KernelScalar>(
    h: &mut Mat<T>,
    q: &mut Mat<T>,
    k: usize,
    n: usize,
) {
    standardize_real_2x2_view(h.view_mut(), q.view_mut(), k, n);
}

/// Standardize a `2x2` real diagonal block at `(k, k+1)` via LAPACK `dlanv2`, writing the
/// exact canonical block directly into `H[k..=k+1, k..=k+1]` and applying the Givens similarity
/// rotation to the remaining rows/columns of `H` and columns of `Q`.
fn standardize_real_2x2<T: KernelScalar>(h: &mut Mat<T>, q: &mut Mat<T>, k: usize, n: usize) {
    standardize_real_2x2_view(h.view_mut(), q.view_mut(), k, n);
}

fn standardize_real_2x2_view<T: KernelScalar>(
    mut h: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    k: usize,
    n: usize,
) {
    let q_rows = q.nrows();
    let (rot, aa, bb, cc, dd) = lanv2_real_canonical(
        h[(k, k)].real(),
        h[(k, k + 1)].real(),
        h[(k + 1, k)].real(),
        h[(k + 1, k + 1)].real(),
    );
    let g = Givens::from_real(rot.c, rot.s);

    if !g.is_identity() {
        g.apply_rows(h.reborrow(), k, k + 1, (k + 2)..n);
        let g_t = g.adjoint();
        g_t.apply_cols(h.reborrow(), k, k + 1, 0..k);
        g_t.apply_cols(q.reborrow(), k, k + 1, 0..q_rows);
    }

    h[(k, k)] = T::from_real(aa);
    h[(k, k + 1)] = T::from_real(bb);
    h[(k + 1, k)] = T::from_real(cc);
    h[(k + 1, k + 1)] = T::from_real(dd);
}

#[inline]
fn make_complex_field<T: KernelScalar>(re: T::Real, im: T::Real) -> T {
    T::from_real_imag(re, im)
}

#[inline]
fn complex_sqrt_field<T: KernelScalar>(z: T) -> T {
    let re = z.real();
    let im = z.imag();
    if re == T::Real::ZERO && im == T::Real::ZERO {
        return T::ZERO;
    }
    let mag = z.abs();
    let half = T::Real::from_f64(0.5);
    if re >= T::Real::ZERO {
        let u = ((mag + re) * half).sqrt();
        let v = if u == T::Real::ZERO {
            T::Real::ZERO
        } else {
            KernelScalar::div_fast(im, T::Real::from_f64(2.0) * u)
        };
        make_complex_field(u, v)
    } else {
        let v_mag = ((mag - re) * half).sqrt();
        let v = if im >= T::Real::ZERO { v_mag } else { -v_mag };
        let u = if v_mag == T::Real::ZERO {
            T::Real::ZERO
        } else {
            KernelScalar::div_fast(im.abs(), T::Real::from_f64(2.0) * v_mag)
        };
        make_complex_field(u, v)
    }
}

/// Reusable factor storage for [`Schur`]. Only a successful update yields a factor.
pub struct SchurWorkspace<T: KernelScalar> {
    factor: Schur<T>,
    valid: bool,
}
/// A factor borrowed until the next mutable use of the workspace.
pub type SchurRef<'a, T> = &'a Schur<T>;

impl<T: KernelScalar> Default for SchurWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T: KernelScalar> SchurWorkspace<T> {
    /// Create storage without allocating.
    pub const fn new() -> Self {
        Self {
            factor: Schur::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed decomposition, if any.
    #[inline]
    pub fn current(&self) -> Option<SchurRef<'_, T>> {
        self.valid.then_some(&self.factor)
    }

    /// Reuse storage and check scratch before any buffers are overwritten.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, scratch is
    /// insufficient, allocation fails, execution is cancelled, or QR iteration fails to converge.
    pub fn compute<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<SchurRef<'_, T>, SolveError> {
        self.compute_with_algorithm(mat, SchurAlgorithm::Auto, ctx)
    }

    /// Reuse storage and compute the Schur decomposition with an explicit [`SchurAlgorithm`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, scratch is
    /// insufficient, allocation fails, execution is cancelled, or QR iteration fails to converge.
    pub fn compute_with_algorithm<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        algorithm: SchurAlgorithm,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<SchurRef<'_, T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let stack = scratch.try_as_stack(Schur::<T>::compute_scratch_req_with_algorithm(
            mat.nrows(),
            algorithm,
            exec,
        ))?;
        self.valid = false;
        self.factor
            .compute_into_with_algorithm(mat, algorithm, exec, stack)?;
        self.valid = true;
        Ok(&self.factor)
    }
}
