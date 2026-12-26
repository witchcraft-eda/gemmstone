//! Stabilized shifted randomized Nyström SPD approximation and Woodbury preconditioner
//! (Tropp–Yurtsever–Udell–Cevher 2017).
#![forbid(unsafe_code)]

use crate::rng::{DEFAULT_SEED, DeterministicRng};
use crate::util::{
    check_matrix_finite, gemm_alloc, gemv_conj_notrans_add, thin_qr_q, validate_tol,
};
use alloc::vec::Vec;
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Diag, Executor, Float, KernelScalar, LANE_ALIGN, LinOp,
    MatrixView, MemBuffer, MemStack, One, OpSide, Preconditioner, Scratch, Side, SolveError,
    StackReq, VectorView, VectorViewMut, Zero,
};
use gemmstone_dense::{Cholesky, Svd, SvdJob};
use gemmstone_kernels::{gemv, trsm, trsm_scratch_req};
use gemmstone_matrix::Mat;

/// Configuration for [`NystromApprox`] and [`NystromPreconditioner`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NystromOptions {
    /// Target number of eigenpairs to retain.
    pub rank: usize,
    /// Additional sketch columns beyond `rank` (default `10`).
    pub oversampling: usize,
    /// Deterministic PRNG seed for the Gaussian test matrix (default [`DEFAULT_SEED`]).
    pub seed: u64,
    /// Optional explicit stabilizing diagonal shift `nu >= 0`.
    ///
    /// When `None`, uses `T::Real::EPSILON * ||Y||_F` automatically.
    pub shift: Option<f64>,
}

impl Default for NystromOptions {
    fn default() -> Self {
        Self {
            rank: 0,
            oversampling: 10,
            seed: DEFAULT_SEED,
            shift: None,
        }
    }
}

impl NystromOptions {
    /// Construct options targeting `rank` eigenpairs with default oversampling (`10`) and
    /// [`DEFAULT_SEED`].
    #[inline]
    pub const fn new(rank: usize) -> Self {
        Self {
            rank,
            oversampling: 10,
            seed: DEFAULT_SEED,
            shift: None,
        }
    }

    /// Set the oversampling parameter.
    #[inline]
    pub const fn with_oversampling(mut self, oversampling: usize) -> Self {
        self.oversampling = oversampling;
        self
    }

    /// Set the deterministic PRNG seed.
    #[inline]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set an explicit stabilizing shift `nu >= 0`.
    #[inline]
    pub const fn with_shift(mut self, shift: Option<f64>) -> Self {
        self.shift = shift;
        self
    }

    fn validate(self) -> Result<(), SolveError> {
        if let Some(shift) = self.shift {
            validate_tol("shift", shift)?;
        }

        Ok(())
    }
}

/// Stabilized randomized Nyström low-rank Hermitian PSD approximation `A ≈ U * diag(Λ) * Uᴴ`.
#[derive(Clone, Debug)]
pub struct NystromApprox<T: KernelScalar> {
    eigenvectors: Mat<T>,
    eigenvalues: Vec<T::Real>,
}

impl<T: KernelScalar> NystromApprox<T> {
    /// Compute the stabilized Nyström approximation of a square Hermitian PSD matrix `mat`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or non-finite, `opts.shift` is invalid,
    /// Cholesky fails even after stabilizing diagonal boosts (indicating a non-PSD input), or
    /// allocation fails.
    pub fn compute(mat: MatrixView<'_, T>, opts: NystromOptions) -> Result<Self, SolveError> {
        opts.validate()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        check_matrix_finite(mat)?;

        let n = mat.nrows();

        if n == 0 || opts.rank == 0 {
            return Ok(Self {
                eigenvectors: Mat::try_zeros(n, 0)?,
                eigenvalues: Vec::new(),
            });
        }

        let sketch_cols = opts.rank.saturating_add(opts.oversampling).min(n);
        let omega = draw_orthonormal_sketch::<T>(n, sketch_cols, opts.seed)?;
        let y = gemm_alloc(
            mat,
            ConjTrans::NoTrans,
            omega.view(),
            ConjTrans::NoTrans,
            T::ONE,
        )?;

        Self::finish_from_sketch(omega, y, opts)
    }

    /// Compute the stabilized Nyström approximation of a square Hermitian PSD matrix-free operator
    /// `op`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `op` is non-square, `opts.shift` is invalid, `op` fails during
    /// block application, Cholesky fails after stabilizing boosts, or allocation fails.
    pub fn compute_op<O: LinOp<T> + ?Sized>(
        op: &O,
        opts: NystromOptions,
    ) -> Result<Self, SolveError> {
        opts.validate()?;

        if op.nrows() != op.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = op.nrows();

        if n == 0 || opts.rank == 0 {
            return Ok(Self {
                eigenvectors: Mat::try_zeros(n, 0)?,
                eigenvalues: Vec::new(),
            });
        }

        let sketch_cols = opts.rank.saturating_add(opts.oversampling).min(n);
        let omega = draw_orthonormal_sketch::<T>(n, sketch_cols, opts.seed)?;

        let req = op.apply_block_scratch_req(ConjTrans::NoTrans, sketch_cols, Executor::Seq);
        let mut buf = MemBuffer::new(req);
        let mut y = Mat::try_zeros(n, sketch_cols)?;
        op.apply_block(
            ConjTrans::NoTrans,
            omega.view(),
            y.view_mut(),
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            MemStack::new(&mut buf),
        )?;

        Self::finish_from_sketch(omega, y, opts)
    }

    fn finish_from_sketch(
        omega: Mat<T>,
        y: Mat<T>,
        opts: NystromOptions,
    ) -> Result<Self, SolveError> {
        let n = y.nrows();
        let l = y.ncols();
        let y_norm = y.norm_frobenius().to_f64();

        if !y_norm.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if y_norm == 0.0 {
            return Ok(Self {
                eigenvectors: Mat::try_zeros(n, 0)?,
                eigenvalues: Vec::new(),
            });
        }

        let eps = T::Real::EPSILON.to_f64();
        let base_nu = opts.shift.unwrap_or(eps * y_norm);
        let mut nu = base_nu;

        let (chol, y_nu) = factor_shifted_gram(&omega, &y, y_norm, &mut nu)?;

        // Solve Z * Cᴴ = Y_ν so that Z * Zᴴ = Y_ν * B⁻¹ * Y_νᴴ.
        let mut z = y_nu;
        let trsm_req = trsm_scratch_req::<T>(OpSide::Right, n, l, Executor::Seq);
        let mut trsm_buf = MemBuffer::new(trsm_req);
        trsm(
            OpSide::Right,
            Side::Lower,
            Diag::NonUnit,
            ConjTrans::ConjTrans,
            chol.factors(),
            z.view_mut(),
            Executor::Seq,
            MemStack::new(&mut trsm_buf),
        )?;

        let svd = Svd::new(z.view(), SvdJob::Thin)?;
        let sv = svd.singular_values();
        let k_max = opts.rank.min(sv.len());
        let mut eigenvalues = Vec::with_capacity(k_max);

        for &s in &sv[..k_max] {
            let s_f64 = s.to_f64();
            let lam = (s_f64 * s_f64 - nu).max(0.0);

            if lam > 0.0 {
                eigenvalues.push(T::Real::from_f64(lam));
            } else {
                break;
            }
        }

        let rank = eigenvalues.len();

        if rank == 0 {
            return Ok(Self {
                eigenvectors: Mat::try_zeros(n, 0)?,
                eigenvalues,
            });
        }

        let u_slice = svd.u().slice(0..n, 0..rank)?;
        let eigenvectors = Mat::try_from_view(u_slice)?;

        Ok(Self {
            eigenvectors,
            eigenvalues,
        })
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.eigenvectors.nrows()
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.eigenvectors.nrows()
    }

    /// Retained numerical rank `r`.
    #[inline]
    pub fn rank(&self) -> usize {
        self.eigenvalues.len()
    }

    /// Approximate orthonormal eigenvectors `U` (`n × r`).
    #[inline]
    pub fn eigenvectors(&self) -> MatrixView<'_, T> {
        self.eigenvectors.view()
    }

    /// Approximate non-negative eigenvalues `Λ` in descending order (`len = r`).
    #[inline]
    pub fn eigenvalues(&self) -> &[T::Real] {
        &self.eigenvalues
    }

    /// Reconstruct the dense Hermitian PSD approximation `U * diag(Λ) * Uᴴ` (`n × n`).
    pub fn reconstruct(&self) -> Mat<T> {
        let n = self.nrows();
        let r = self.rank();

        if n == 0 || r == 0 {
            return Mat::zeros(n, n);
        }

        let u_scaled = Mat::from_fn(n, r, |row, col| {
            self.eigenvectors[(row, col)].scale(self.eigenvalues[col])
        });

        gemm_alloc(
            u_scaled.view(),
            ConjTrans::NoTrans,
            self.eigenvectors.view(),
            ConjTrans::ConjTrans,
            T::ONE,
        )
        .expect("reconstruct dimensions match")
    }
}

fn draw_orthonormal_sketch<T: KernelScalar>(
    n: usize,
    l: usize,
    seed: u64,
) -> Result<Mat<T>, SolveError> {
    let mut rng = DeterministicRng::new(seed);
    let gauss = rng.gaussian_matrix::<T>(n, l)?;

    thin_qr_q(gauss.view())
}

fn factor_shifted_gram<T: KernelScalar>(
    omega: &Mat<T>,
    y: &Mat<T>,
    y_norm: f64,
    nu: &mut f64,
) -> Result<(Cholesky<T>, Mat<T>), SolveError> {
    let n = y.nrows();
    let l = y.ncols();
    let eps = T::Real::EPSILON.to_f64();
    let min_step = (eps * y_norm).max(T::Real::MIN_POSITIVE.to_f64() * 1024.0);

    for attempt in 0..12 {
        let nu_real = T::Real::from_f64(*nu);
        let y_nu = Mat::try_from_fn(n, l, |i, j| y[(i, j)] + omega[(i, j)].scale(nu_real))?;

        let mut b = gemm_alloc(
            omega.view(),
            ConjTrans::ConjTrans,
            y_nu.view(),
            ConjTrans::NoTrans,
            T::ONE,
        )?;

        symmetrize_hermitian_in_place(&mut b);

        match Cholesky::new(b.view(), Side::Lower) {
            Ok(chol) => return Ok((chol, y_nu)),
            Err(SolveError::Numeric(gemmstone_core::NumericError::NotPositiveDefinite {
                pivot,
            })) => {
                if attempt == 11 {
                    return Err(SolveError::not_positive_definite(pivot));
                }

                *nu = if *nu <= 0.0 {
                    min_step
                } else {
                    (*nu * 10.0).max(min_step)
                };
            }
            Err(err) => return Err(err),
        }
    }

    Err(SolveError::not_positive_definite(0))
}

fn symmetrize_hermitian_in_place<T: KernelScalar>(mat: &mut Mat<T>) {
    let n = mat.nrows();
    let half = T::Real::from_f64(0.5);

    for i in 0..n {
        let diag = mat[(i, i)].real();
        mat[(i, i)] = T::from_real(diag);

        for j in (i + 1)..n {
            let avg = (mat[(i, j)] + mat[(j, i)].conj()).scale(half);
            mat[(i, j)] = avg;
            mat[(j, i)] = avg.conj();
        }
    }
}

impl<T: KernelScalar> LinOp<T> for NystromApprox<T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.eigenvectors.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.eigenvectors.nrows()
    }

    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        if self.rank() == 0 {
            StackReq::EMPTY
        } else {
            StackReq::new_aligned::<T>(self.rank(), LANE_ALIGN)
        }
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, x, y, accum, alpha, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = self.nrows();

        if x.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x.len(), 1),
            });
        }

        if y.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (y.len(), 1),
            });
        }

        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }

        let r = self.rank();

        if n == 0 || r == 0 || alpha == T::ZERO {
            return Ok(());
        }

        let mut scratch = Scratch::Fixed(scratch);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;
        let (mut tmp, _) = stack.make_aligned_with::<T>(r, LANE_ALIGN, |_| T::ZERO);

        match trans {
            ConjTrans::NoTrans | ConjTrans::ConjTrans => {
                gemv(
                    self.eigenvectors.view(),
                    ConjTrans::ConjTrans,
                    x,
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                )?;

                for (slot, &lam) in tmp.iter_mut().zip(&self.eigenvalues) {
                    *slot = slot.scale(lam);
                }

                gemv(
                    self.eigenvectors.view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&tmp),
                    y,
                    Accum::Add,
                    alpha,
                )?;
            }
            ConjTrans::Trans => {
                // (U Λ Uᴴ)ᵀ x = conj(U) Λ Uᵀ x
                gemv(
                    self.eigenvectors.view(),
                    ConjTrans::Trans,
                    x,
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                )?;

                for (slot, &lam) in tmp.iter_mut().zip(&self.eigenvalues) {
                    *slot = slot.scale(lam);
                }

                gemv_conj_notrans_add(
                    self.eigenvectors.view(),
                    VectorView::from_slice(&tmp),
                    y,
                    alpha,
                )?;
            }
        }

        Ok(())
    }
}

/// Guaranteed-SPD Woodbury preconditioner approximating `(A + μ I)⁻¹` from a
/// [`NystromApprox<T>`]:
///
/// ```text
/// (U Λ Uᴴ + μ I)⁻¹ = μ⁻¹ (I - U diag(λ_i / (λ_i + μ)) Uᴴ)
/// ```
///
/// Applying this preconditioner costs `O(n r)` arithmetic with zero heap allocations.
#[derive(Clone, Debug)]
pub struct NystromPreconditioner<T: KernelScalar> {
    approx: NystromApprox<T>,
    mu: T::Real,
    inv_mu: T::Real,
    weights: Vec<T::Real>,
}

impl<T: KernelScalar> NystromPreconditioner<T> {
    /// Build a Woodbury preconditioner for `(A + μ I)⁻¹` from an existing [`NystromApprox`].
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `mu` is non-finite or `<= 0`.
    pub fn from_approx(approx: NystromApprox<T>, mu: T::Real) -> Result<Self, SolveError> {
        if !mu.is_finite() || mu <= T::Real::ZERO {
            return Err(SolveError::InvalidOption {
                name: "mu",
                requirement: "finite and strictly positive",
            });
        }

        let inv_mu = T::Real::ONE / mu;

        if !inv_mu.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        let weights: Vec<T::Real> = approx
            .eigenvalues()
            .iter()
            .map(|&lam| {
                let lf = lam.to_f64();
                let mf = mu.to_f64();
                T::Real::from_f64(lf / (lf + mf))
            })
            .collect();

        Ok(Self {
            approx,
            mu,
            inv_mu,
            weights,
        })
    }

    /// Compute a Nyström approximation of `mat` and construct the preconditioner for
    /// `(mat + μ I)⁻¹`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mu <= 0`, `mat` fails Nyström approximation, or allocation fails.
    pub fn compute(
        mat: MatrixView<'_, T>,
        mu: T::Real,
        opts: NystromOptions,
    ) -> Result<Self, SolveError> {
        let approx = NystromApprox::compute(mat, opts)?;

        Self::from_approx(approx, mu)
    }

    /// Compute a Nyström approximation of a matrix-free operator `op` and construct the
    /// preconditioner for `(op + μ I)⁻¹`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mu <= 0`, `op` fails Nyström approximation, or allocation fails.
    pub fn compute_op<O: LinOp<T> + ?Sized>(
        op: &O,
        mu: T::Real,
        opts: NystromOptions,
    ) -> Result<Self, SolveError> {
        let approx = NystromApprox::compute_op(op, opts)?;

        Self::from_approx(approx, mu)
    }

    /// Borrow the underlying Nyström approximation.
    #[inline]
    pub fn approx(&self) -> &NystromApprox<T> {
        &self.approx
    }

    /// Regularization parameter `μ > 0`.
    #[inline]
    pub fn mu(&self) -> T::Real {
        self.mu
    }
}

impl<T: KernelScalar> Preconditioner<T> for NystromPreconditioner<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.approx.nrows()
    }

    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        if self.approx.rank() == 0 {
            StackReq::EMPTY
        } else {
            StackReq::new_aligned::<T>(self.approx.rank(), LANE_ALIGN)
        }
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = self.dim();

        if r.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }

        if z.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }

        for i in 0..n {
            z[i] = r[i].scale(self.inv_mu);
        }

        let rank = self.approx.rank();

        if n == 0 || rank == 0 {
            return Ok(());
        }

        let mut scratch = Scratch::Fixed(scratch);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;
        let (mut tmp, _) = stack.make_aligned_with::<T>(rank, LANE_ALIGN, |_| T::ZERO);
        let neg_inv_mu = T::from_real(-self.inv_mu);

        match trans {
            ConjTrans::NoTrans | ConjTrans::ConjTrans => {
                gemv(
                    self.approx.eigenvectors.view(),
                    ConjTrans::ConjTrans,
                    r,
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                )?;

                for (slot, &w) in tmp.iter_mut().zip(&self.weights) {
                    *slot = slot.scale(w);
                }

                gemv(
                    self.approx.eigenvectors.view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&tmp),
                    z,
                    Accum::Add,
                    neg_inv_mu,
                )?;
            }
            ConjTrans::Trans => {
                gemv(
                    self.approx.eigenvectors.view(),
                    ConjTrans::Trans,
                    r,
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                )?;

                for (slot, &w) in tmp.iter_mut().zip(&self.weights) {
                    *slot = slot.scale(w);
                }

                gemv_conj_notrans_add(
                    self.approx.eigenvectors.view(),
                    VectorView::from_slice(&tmp),
                    z,
                    neg_inv_mu,
                )?;
            }
        }

        Ok(())
    }
}
