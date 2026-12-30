//! Adaptive dense linear least-squares solver (`LeastSquares::solve_auto`) combining fast
//! column-pivoted Householder QR ([`ColPivQr`]) for well-conditioned full-column-rank systems,
//! Complete Orthogonal Decomposition ([`CompleteOrthogonalDecomp`], `dtzrzf` + `dormrz`) for
//! rank-deficient and underdetermined systems in $O(r^2 (n - r))$ without recomputing an SVD,
//! and automatic minimum-norm [`Svd`] fallback for genuinely ill-conditioned systems.
use crate::cod::CompleteOrthogonalDecomp;
use crate::col::Col;
use crate::col_piv_qr::ColPivQr;
use crate::mat::Mat;
use crate::spectral::svd::{Svd, SvdJob};
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelReal, KernelScalar, MatrixView, One, SolveError,
    VectorView, Zero,
};

/// Decomposition selected by [`LeastSquares::solve_auto`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeastSquaresMethod {
    /// Fast column-pivoted Householder QR (`A P = Q R`), used when `A` has full column rank and
    /// acceptable diagonal conditioning.
    ColPivQr,
    /// Complete Orthogonal Decomposition (`A P = Q [T_11, 0; 0, 0] Z`, `dtzrzf` + `dormrz`),
    /// upgrading a rank-deficient or underdetermined [`ColPivQr`] directly into the exact
    /// minimum-norm solution in $O(r^2 (n - r))$ without recomputing an SVD.
    CompleteOrthogonal,
    /// Thin Singular Value Decomposition (`A = U Σ Vᴴ`), used automatically when the leading
    /// triangular block is ill-conditioned (`rcond_est <= svd_fallback_rcond`).
    Svd,
}

/// Configuration for [`LeastSquares::solve_auto`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LeastSquaresOptions<R: KernelReal> {
    /// Relative singular-value / pivot cutoff used to determine numerical rank (`None` uses
    /// `max(m, n) * EPSILON`).
    pub rcond: Option<R>,
    /// Minimum acceptable `|R_{n-1,n-1}| / |R_{0,0}|` ratio for staying on [`ColPivQr`]; below
    /// this threshold the solver falls back to minimum-norm [`Svd`] (`None` uses
    /// `max(m, n) * sqrt(EPSILON)`).
    pub svd_fallback_rcond: Option<R>,
}

impl<R: KernelReal> LeastSquaresOptions<R> {
    /// Return a copy with the numerical rank cutoff `rcond` updated.
    #[inline]
    pub fn with_rcond(mut self, rcond: R) -> Self {
        self.rcond = Some(rcond);
        self
    }

    /// Return a copy with the QR-to-SVD condition fallback threshold updated.
    #[inline]
    pub fn with_svd_fallback_rcond(mut self, svd_fallback_rcond: R) -> Self {
        self.svd_fallback_rcond = Some(svd_fallback_rcond);
        self
    }
}

/// Diagnostics returned by [`LeastSquares::solve_auto`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeastSquaresReport<R: KernelReal> {
    /// Concrete decomposition used to compute the returned least-squares solution.
    pub method: LeastSquaresMethod,
    /// Numerical rank revealed by the selected decomposition.
    pub rank: usize,
    /// Estimated reciprocal condition ratio (`|R_{r-1,r-1}| / |R_{0,0}|` or `σ_{r-1} / σ_0`,
    /// `1.0` when `rank == 0`).
    pub rcond_estimate: R,
}

/// Adaptive least-squares solver (`min_x ||A x - b||_2`, returning the minimum-norm solution when
/// rank-deficient or underdetermined).
#[derive(Clone, Copy, Debug, Default)]
pub struct LeastSquares;

impl LeastSquares {
    /// Solve `min_X ||A X - B||_F` using [`ColPivQr`] when `A` has well-conditioned full column
    /// rank (`m >= n`) and automatically falling back to minimum-norm [`Svd`] otherwise.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `options` are invalid, `a` and `b` row counts differ, inputs
    /// contain non-finite entries, or the selected [`ColPivQr`] / [`Svd`] solve fails.
    pub fn solve_auto<T: KernelScalar>(
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
        options: LeastSquaresOptions<T::Real>,
    ) -> Result<(Mat<T>, LeastSquaresReport<T::Real>), SolveError> {
        Self::solve_auto_with_executor(a, b, options, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Vector right-hand side convenience wrapper around [`Self::solve_auto`].
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_auto`].
    pub fn solve_vec_auto<T: KernelScalar>(
        a: MatrixView<'_, T>,
        b: VectorView<'_, T>,
        options: LeastSquaresOptions<T::Real>,
    ) -> Result<(Col<T>, LeastSquaresReport<T::Real>), SolveError> {
        let mut b_mat = Mat::<T>::zeros(b.len(), 1);
        for (i, &val) in b.iter().enumerate() {
            b_mat[(i, 0)] = val;
        }
        let (x_mat, report) = Self::solve_auto(a, b_mat.view(), options)?;
        let mut x = Col::<T>::zeros(x_mat.nrows());
        for i in 0..x_mat.nrows() {
            x[i] = x_mat[(i, 0)];
        }
        Ok((x, report))
    }

    /// Executor- and scratch-aware counterpart of [`Self::solve_auto`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `options` (`rcond` or `svd_fallback_rcond`) are invalid, `a` and
    /// `b` row counts differ, inputs contain non-finite entries, scratch is insufficient,
    /// execution is cancelled, or the underlying [`ColPivQr`] / [`Svd`] solve fails.
    pub fn solve_auto_with_executor<'s, T: KernelScalar>(
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
        options: LeastSquaresOptions<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(Mat<T>, LeastSquaresReport<T::Real>), SolveError> {
        exec.check_cancelled()?;
        crate::owned::check_rtol(options.rcond)?;
        if let Some(fb) = options.svd_fallback_rcond
            && (!fb.is_finite() || fb < T::Real::ZERO)
        {
            return Err(SolveError::InvalidOption {
                name: "svd_fallback_rcond",
                requirement: "finite and nonnegative",
            });
        }
        let (m, n) = a.shape();
        if b.nrows() != m {
            return Err(SolveError::DimensionMismatch {
                expected: (m, b.ncols()),
                actual: b.shape(),
            });
        }
        let nrhs = b.ncols();
        let mut x = Mat::<T>::zeros(n, nrhs);
        if m == 0 || n == 0 || nrhs == 0 {
            return Ok((
                x,
                LeastSquaresReport {
                    method: LeastSquaresMethod::ColPivQr,
                    rank: 0,
                    rcond_estimate: T::Real::ONE,
                },
            ));
        }

        let mut scratch = scratch.into();
        let dim = m.max(n).max(1);
        let dim_real = T::Real::from_usize(dim).unwrap_or(T::Real::ONE);
        let rank_tol = options.rcond.unwrap_or(dim_real * T::Real::EPSILON);
        let fallback_tol = options
            .svd_fallback_rcond
            .unwrap_or(dim_real * T::Real::EPSILON.sqrt());

        // Factor `A * P = Q * R` once for all aspect ratios (`m >= n` and `m < n`):
        // - Well-conditioned full-column-rank (`m >= n && rank == n`): solve directly with `ColPivQr`.
        // - Well-conditioned rank-deficient (`rank < n`) or underdetermined (`m < n`): upgrade
        //   directly to Complete Orthogonal Decomposition (`dtzrzf` + `dormrz`) in `O(r^2 (n - r))`
        //   with zero SVD recomputation!
        // - Genuinely ill-conditioned leading `R_11` (`rcond_est <= fallback_tol`): fall back to `Svd`.
        let qr = ColPivQr::factor(a, exec, scratch.reborrow())?;
        let rank = qr.numerical_rank(rank_tol);
        let r_lead = qr.factors()[(0, 0)].abs();
        let r_tail = if rank > 0 {
            qr.factors()[(rank - 1, rank - 1)].abs()
        } else {
            T::Real::ZERO
        };
        let rcond_est = if rank == 0 {
            T::Real::ONE
        } else if r_lead > T::Real::ZERO {
            KernelScalar::div_fast(r_tail, r_lead)
        } else {
            T::Real::ZERO
        };

        if rank == 0 {
            return Ok((
                x,
                LeastSquaresReport {
                    method: LeastSquaresMethod::CompleteOrthogonal,
                    rank: 0,
                    rcond_estimate: T::Real::ONE,
                },
            ));
        }

        if m >= n && rank == n && rcond_est > fallback_tol {
            let solved_rank = qr.solve_least_squares_into(
                b,
                x.view_mut(),
                Some(rank_tol),
                exec,
                scratch.reborrow(),
            )?;

            return Ok((
                x,
                LeastSquaresReport {
                    method: LeastSquaresMethod::ColPivQr,
                    rank: solved_rank,
                    rcond_estimate: rcond_est,
                },
            ));
        }

        if rcond_est > fallback_tol {
            let cod = CompleteOrthogonalDecomp::from_col_piv_qr(
                qr,
                Some(rank_tol),
                exec,
                scratch.reborrow(),
            )?;
            let solved_rank = cod.solve_min_norm_into(b, x.view_mut(), exec, scratch.reborrow())?;

            return Ok((
                x,
                LeastSquaresReport {
                    method: LeastSquaresMethod::CompleteOrthogonal,
                    rank: solved_rank,
                    rcond_estimate: rcond_est,
                },
            ));
        }

        let svd = Svd::compute(a, SvdJob::Thin, exec, scratch.reborrow())?;
        let rank = svd.solve_min_norm_into(b, x.view_mut(), Some(rank_tol), exec, scratch)?;
        let svs = svd.singular_values();
        let rcond_est = if rank == 0 {
            T::Real::ONE
        } else if let (Some(&s0), Some(&sr)) = (svs.first(), svs.get(rank - 1)) {
            if s0 > T::Real::ZERO {
                KernelScalar::div_fast(sr, s0)
            } else {
                T::Real::ZERO
            }
        } else {
            T::Real::ZERO
        };

        Ok((
            x,
            LeastSquaresReport {
                method: LeastSquaresMethod::Svd,
                rank,
                rcond_estimate: rcond_est,
            },
        ))
    }
}
