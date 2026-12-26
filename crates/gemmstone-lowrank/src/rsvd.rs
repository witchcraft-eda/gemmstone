//! Randomized range finder and randomized SVD (Halko–Martinsson–Tropp Algorithm 4.4).
#![forbid(unsafe_code)]

use crate::rng::{DEFAULT_SEED, DeterministicRng};
use crate::util::{adjoint_mat, check_matrix_finite, gemm_alloc, thin_qr_q, validate_tol};
use alloc::vec::Vec;
use gemmstone_core::{
    Accum, ConjTrans, Executor, Float, KernelScalar, LANE_ALIGN, LinOp, MatrixView, MemBuffer,
    MemStack, Scratch, SolveError, StackReq, VectorView, VectorViewMut, Zero,
};
use gemmstone_dense::{Svd, SvdJob};
use gemmstone_kernels::gemv;
use gemmstone_matrix::Mat;

/// Configuration for [`randomized_range_finder`], [`randomized_range_finder_op`],
/// and [`RandomizedSvd`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RsvdOptions {
    /// Target number of singular triplets to retain.
    pub target_rank: usize,
    /// Additional sketch columns beyond `target_rank` to improve subspace capture (default `10`).
    pub oversampling: usize,
    /// Number of stabilized subspace power iterations `q` (default `2`).
    pub power_iters: usize,
    /// Deterministic PRNG seed for the Gaussian test matrix (default [`DEFAULT_SEED`]).
    pub seed: u64,
    /// Optional relative singular-value truncation threshold.
    ///
    /// When set, singular values satisfying `sigma_i <= tol * sigma_0` are discarded
    /// (keeping at least one component when `sigma_0 > 0`).
    pub tolerance: Option<f64>,
}

impl Default for RsvdOptions {
    fn default() -> Self {
        Self {
            target_rank: 0,
            oversampling: 10,
            power_iters: 2,
            seed: DEFAULT_SEED,
            tolerance: None,
        }
    }
}

impl RsvdOptions {
    /// Construct options targeting `target_rank` singular triplets with default oversampling (`10`),
    /// `power_iters = 2`, and [`DEFAULT_SEED`].
    #[inline]
    pub const fn new(target_rank: usize) -> Self {
        Self {
            target_rank,
            oversampling: 10,
            power_iters: 2,
            seed: DEFAULT_SEED,
            tolerance: None,
        }
    }

    /// Set the oversampling parameter.
    #[inline]
    pub const fn with_oversampling(mut self, oversampling: usize) -> Self {
        self.oversampling = oversampling;
        self
    }

    /// Set the number of stabilized subspace power iterations.
    #[inline]
    pub const fn with_power_iters(mut self, power_iters: usize) -> Self {
        self.power_iters = power_iters;
        self
    }

    /// Set the deterministic PRNG seed.
    #[inline]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set an optional adaptive relative truncation tolerance.
    #[inline]
    pub const fn with_tolerance(mut self, tolerance: Option<f64>) -> Self {
        self.tolerance = tolerance;
        self
    }

    fn validate(self) -> Result<(), SolveError> {
        if let Some(tol) = self.tolerance {
            validate_tol("tolerance", tol)?;
        }

        Ok(())
    }
}

/// Compute an orthonormal basis `Q` (`m × l`) approximating the range of dense matrix `mat`
/// (`m × n`) via Halko–Martinsson–Tropp Algorithm 4.4 with QR orthonormalization between every
/// subspace power iteration.
///
/// # Errors
/// Returns [`SolveError`] if `opts.tolerance` is negative or non-finite, `mat` contains non-finite
/// entries, allocation fails, or QR factorization fails.
pub fn randomized_range_finder<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    opts: RsvdOptions,
) -> Result<Mat<T>, SolveError> {
    opts.validate()?;
    check_matrix_finite(mat)?;

    let (m, n) = mat.shape();
    let min_dim = m.min(n);

    if min_dim == 0 || opts.target_rank == 0 {
        return Ok(Mat::try_zeros(m, 0)?);
    }

    let sketch_cols = opts
        .target_rank
        .saturating_add(opts.oversampling)
        .min(min_dim);
    let mut rng = DeterministicRng::new(opts.seed);
    let omega = rng.gaussian_matrix::<T>(n, sketch_cols)?;

    let y = gemm_alloc(
        mat,
        ConjTrans::NoTrans,
        omega.view(),
        ConjTrans::NoTrans,
        T::ONE,
    )?;
    let mut q = thin_qr_q(y.view())?;

    for _ in 0..opts.power_iters {
        let z_raw = gemm_alloc(
            mat,
            ConjTrans::ConjTrans,
            q.view(),
            ConjTrans::NoTrans,
            T::ONE,
        )?;
        let z = thin_qr_q(z_raw.view())?;

        let y_next = gemm_alloc(
            mat,
            ConjTrans::NoTrans,
            z.view(),
            ConjTrans::NoTrans,
            T::ONE,
        )?;
        q = thin_qr_q(y_next.view())?;
    }

    Ok(q)
}

/// Compute an orthonormal basis `Q` (`m × l`) approximating the range of a matrix-free linear
/// operator `op` (`m × n`) via Halko–Martinsson–Tropp Algorithm 4.4.
///
/// Requires `op` to support [`ConjTrans::NoTrans`] and, when `opts.power_iters > 0`,
/// [`ConjTrans::ConjTrans`].
///
/// # Errors
/// Returns [`SolveError`] if `opts.tolerance` is invalid, `op` fails or rejects adjoint
/// application, allocation fails, or QR factorization fails.
pub fn randomized_range_finder_op<T: KernelScalar, O: LinOp<T> + ?Sized>(
    op: &O,
    opts: RsvdOptions,
) -> Result<Mat<T>, SolveError> {
    opts.validate()?;

    let m = op.nrows();
    let n = op.ncols();
    let min_dim = m.min(n);

    if min_dim == 0 || opts.target_rank == 0 {
        return Ok(Mat::try_zeros(m, 0)?);
    }

    let sketch_cols = opts
        .target_rank
        .saturating_add(opts.oversampling)
        .min(min_dim);
    let mut rng = DeterministicRng::new(opts.seed);
    let omega = rng.gaussian_matrix::<T>(n, sketch_cols)?;

    let req_fwd = op.apply_block_scratch_req(ConjTrans::NoTrans, sketch_cols, Executor::Seq);
    let req_adj = op.apply_block_scratch_req(ConjTrans::ConjTrans, sketch_cols, Executor::Seq);
    let mut buf = MemBuffer::new(req_fwd.or(req_adj));

    let mut y = Mat::try_zeros(m, sketch_cols)?;
    op.apply_block(
        ConjTrans::NoTrans,
        omega.view(),
        y.view_mut(),
        Accum::Replace,
        T::ONE,
        Executor::Seq,
        MemStack::new(&mut buf),
    )?;
    let mut q = thin_qr_q(y.view())?;

    let mut z_raw = Mat::try_zeros(n, sketch_cols)?;

    for _ in 0..opts.power_iters {
        op.apply_block(
            ConjTrans::ConjTrans,
            q.view(),
            z_raw.view_mut(),
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            MemStack::new(&mut buf),
        )?;
        let z = thin_qr_q(z_raw.view())?;

        op.apply_block(
            ConjTrans::NoTrans,
            z.view(),
            y.view_mut(),
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            MemStack::new(&mut buf),
        )?;
        q = thin_qr_q(y.view())?;
    }

    Ok(q)
}

/// Truncated randomized Singular Value Decomposition `A ≈ U * diag(σ) * Vᴴ`.
#[derive(Clone, Debug)]
pub struct RandomizedSvd<T: KernelScalar> {
    u: Mat<T>,
    singular_values: Vec<T::Real>,
    vt: Mat<T>,
}

impl<T: KernelScalar> RandomizedSvd<T> {
    /// Compute the randomized SVD of a dense matrix view `mat` (`m × n`).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `opts` are invalid, `mat` contains non-finite values, allocation
    /// fails, or an internal QR/SVD step fails.
    pub fn compute(mat: MatrixView<'_, T>, opts: RsvdOptions) -> Result<Self, SolveError> {
        opts.validate()?;
        check_matrix_finite(mat)?;

        let (m, n) = mat.shape();

        if m == 0 || n == 0 || opts.target_rank == 0 {
            return Ok(Self {
                u: Mat::try_zeros(m, 0)?,
                singular_values: Vec::new(),
                vt: Mat::try_zeros(0, n)?,
            });
        }

        let q = randomized_range_finder(mat, opts)?;
        let b = gemm_alloc(
            q.view(),
            ConjTrans::ConjTrans,
            mat,
            ConjTrans::NoTrans,
            T::ONE,
        )?;

        Self::finish_from_projected(q, b, opts)
    }

    /// Compute the randomized SVD of a matrix-free linear operator `op` (`m × n`).
    ///
    /// Requires `op` to support [`ConjTrans::NoTrans`] and [`ConjTrans::ConjTrans`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `opts` are invalid, `op` fails or rejects adjoint application,
    /// allocation fails, or an internal QR/SVD step fails.
    pub fn compute_op<O: LinOp<T> + ?Sized>(op: &O, opts: RsvdOptions) -> Result<Self, SolveError> {
        opts.validate()?;

        let m = op.nrows();
        let n = op.ncols();

        if m == 0 || n == 0 || opts.target_rank == 0 {
            return Ok(Self {
                u: Mat::try_zeros(m, 0)?,
                singular_values: Vec::new(),
                vt: Mat::try_zeros(0, n)?,
            });
        }

        let q = randomized_range_finder_op(op, opts)?;
        let sketch_cols = q.ncols();

        let req = op.apply_block_scratch_req(ConjTrans::ConjTrans, sketch_cols, Executor::Seq);
        let mut buf = MemBuffer::new(req);
        let mut bh = Mat::try_zeros(n, sketch_cols)?;
        op.apply_block(
            ConjTrans::ConjTrans,
            q.view(),
            bh.view_mut(),
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            MemStack::new(&mut buf),
        )?;

        let b = adjoint_mat(bh.view())?;

        Self::finish_from_projected(q, b, opts)
    }

    fn finish_from_projected(q: Mat<T>, b: Mat<T>, opts: RsvdOptions) -> Result<Self, SolveError> {
        let m = q.nrows();
        let n = b.ncols();

        let svd = Svd::new(b.view(), SvdJob::Thin)?;
        let sv = svd.singular_values();
        let k_max = opts.target_rank.min(sv.len());

        let rank = if let Some(tol) = opts.tolerance {
            if k_max == 0 || sv[0] <= T::Real::ZERO {
                0
            } else {
                let thresh = T::Real::from_f64(tol) * sv[0];
                let mut kept = 0usize;

                for &s in &sv[..k_max] {
                    if s > thresh {
                        kept += 1;
                    } else {
                        break;
                    }
                }

                kept.max(1)
            }
        } else {
            k_max
        };

        if rank == 0 {
            return Ok(Self {
                u: Mat::try_zeros(m, 0)?,
                singular_values: Vec::new(),
                vt: Mat::try_zeros(0, n)?,
            });
        }

        let ub_slice = svd.u().slice(0..q.ncols(), 0..rank)?;
        let u = gemm_alloc(
            q.view(),
            ConjTrans::NoTrans,
            ub_slice,
            ConjTrans::NoTrans,
            T::ONE,
        )?;

        let vt_slice = svd.vh().slice(0..rank, 0..n)?;
        let vt = Mat::try_from_view(vt_slice)?;
        let singular_values = sv[..rank].to_vec();

        Ok(Self {
            u,
            singular_values,
            vt,
        })
    }

    /// Number of rows of the approximated operator.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.u.nrows()
    }

    /// Number of columns of the approximated operator.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.vt.ncols()
    }

    /// Dimensions `(nrows, ncols)` of the approximated operator.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows(), self.ncols())
    }

    /// Retained rank `k`.
    #[inline]
    pub fn rank(&self) -> usize {
        self.singular_values.len()
    }

    /// Left singular vectors `U` (`m × k`) with orthonormal columns.
    #[inline]
    pub fn u(&self) -> MatrixView<'_, T> {
        self.u.view()
    }

    /// Retained non-negative singular values in descending order (`len = k`).
    #[inline]
    pub fn singular_values(&self) -> &[T::Real] {
        &self.singular_values
    }

    /// Conjugate-transposed right singular vectors `Vᴴ` (`k × n`) with orthonormal rows.
    #[inline]
    pub fn vt(&self) -> MatrixView<'_, T> {
        self.vt.view()
    }

    /// Reconstruct the dense low-rank approximation `U * diag(σ) * Vᴴ` (`m × n`).
    pub fn reconstruct(&self) -> Mat<T> {
        let m = self.nrows();
        let n = self.ncols();
        let k = self.rank();

        if m == 0 || n == 0 || k == 0 {
            return Mat::zeros(m, n);
        }

        let u_scaled = Mat::from_fn(m, k, |r, c| self.u[(r, c)].scale(self.singular_values[c]));

        gemm_alloc(
            u_scaled.view(),
            ConjTrans::NoTrans,
            self.vt.view(),
            ConjTrans::NoTrans,
            T::ONE,
        )
        .expect("reconstruct dimensions match")
    }
}

impl<T: KernelScalar> LinOp<T> for RandomizedSvd<T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.u.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.vt.ncols()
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

        let (out_rows, in_cols) = self.shape_for(trans);

        if x.len() != in_cols {
            return Err(SolveError::DimensionMismatch {
                expected: (in_cols, 1),
                actual: (x.len(), 1),
            });
        }

        if y.len() != out_rows {
            return Err(SolveError::DimensionMismatch {
                expected: (out_rows, 1),
                actual: (y.len(), 1),
            });
        }

        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }

        let k = self.rank();

        if out_rows == 0 || in_cols == 0 || k == 0 || alpha == T::ZERO {
            return Ok(());
        }

        let mut scratch = Scratch::Fixed(scratch);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;
        let (mut tmp, _) = stack.make_aligned_with::<T>(k, LANE_ALIGN, |_| T::ZERO);

        match trans {
            ConjTrans::NoTrans => {
                gemv(
                    self.vt.view(),
                    ConjTrans::NoTrans,
                    x,
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                )?;

                for (slot, &sv) in tmp.iter_mut().zip(&self.singular_values) {
                    *slot = slot.scale(sv);
                }

                gemv(
                    self.u.view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&tmp),
                    y,
                    Accum::Add,
                    alpha,
                )?;
            }
            ConjTrans::ConjTrans => {
                gemv(
                    self.u.view(),
                    ConjTrans::ConjTrans,
                    x,
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                )?;

                for (slot, &sv) in tmp.iter_mut().zip(&self.singular_values) {
                    *slot = slot.scale(sv);
                }

                gemv(
                    self.vt.view(),
                    ConjTrans::ConjTrans,
                    VectorView::from_slice(&tmp),
                    y,
                    Accum::Add,
                    alpha,
                )?;
            }
            ConjTrans::Trans => {
                // (U Σ Vᴴ)ᵀ x = (Vᴴ)ᵀ Σ Uᵀ x
                gemv(
                    self.u.view(),
                    ConjTrans::Trans,
                    x,
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                )?;

                for (slot, &sv) in tmp.iter_mut().zip(&self.singular_values) {
                    *slot = slot.scale(sv);
                }

                gemv(
                    self.vt.view(),
                    ConjTrans::Trans,
                    VectorView::from_slice(&tmp),
                    y,
                    Accum::Add,
                    alpha,
                )?;
            }
        }

        Ok(())
    }
}

/// Convenience function computing a rank-`rank` randomized SVD with default [`RsvdOptions`].
///
/// # Errors
/// Returns [`SolveError`] under the same conditions as [`RandomizedSvd::compute`].
pub fn rsvd<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    rank: usize,
) -> Result<RandomizedSvd<T>, SolveError> {
    RandomizedSvd::compute(mat, RsvdOptions::new(rank))
}

/// Convenience function computing a randomized SVD with explicit [`RsvdOptions`].
///
/// # Errors
/// Returns [`SolveError`] under the same conditions as [`RandomizedSvd::compute`].
pub fn rsvd_with_options<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    opts: RsvdOptions,
) -> Result<RandomizedSvd<T>, SolveError> {
    RandomizedSvd::compute(mat, opts)
}
