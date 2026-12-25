//! Ergonomic general non-symmetric and generalized matrix-pencil eigendecomposition facades
//! ([`Eigen`] and [`GeneralizedEigen`]) built on [`Schur`] and [`GeneralizedSchur`] (`QZ`).
#![forbid(unsafe_code)]

use crate::error::SolveError;
use crate::mat::Mat;
use crate::spectral::qz::{GeneralizedSchur, QzOptions};
use crate::spectral::schur::Schur;
use alloc::vec::Vec;
use gemmstone_core::{
    Arithmetic, Complex, Executor, Float, KernelScalar, Magnitude, MatrixView, One, Scratch,
    StackReq, Zero,
};

/// General non-symmetric real or complex eigendecomposition `A V = V Λ` (with optional left
/// eigenvectors `Uᴴ A = Λ Uᴴ`).
///
/// Built on top of [`Schur`], returning complex eigenvalues and unit-norm complex eigenvector
/// columns uniformly across `f32`, `f64`, `Complex<f32>`, and `Complex<f64>`.
#[derive(Clone, Debug)]
pub struct Eigen<T: KernelScalar> {
    schur: Schur<T>,
    eigenvalues: Vec<Complex<T::Real>>,
    right_eigenvectors: Mat<Complex<T::Real>>,
    left_eigenvectors: Option<Mat<Complex<T::Real>>>,
}

impl<T: KernelScalar> Eigen<T> {
    /// Scratch memory required for [`Self::compute`] and [`Self::compute_with_left`].
    #[inline]
    pub fn compute_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        Schur::<T>::compute_scratch_req(n, exec)
    }

    /// Compute eigenvalues and unit-norm right eigenvectors of square matrix `mat` using
    /// internally managed scratch memory on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, allocation
    /// fails, QR iteration fails to converge, or eigenvector back-substitution overflows.
    pub fn new(mat: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::compute(mat, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Compute eigenvalues together with unit-norm right and left eigenvectors of square matrix
    /// `mat` using internally managed scratch memory on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, allocation
    /// fails, QR iteration fails to converge, or eigenvector back-substitution overflows.
    pub fn new_with_left(mat: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::compute_with_left(mat, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Compute eigenvalues and unit-norm right eigenvectors of square matrix `mat` using an
    /// explicit [`Executor`] and caller-supplied [`Scratch`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, scratch is
    /// insufficient, allocation fails, execution is cancelled, QR iteration fails to converge, or
    /// eigenvector back-substitution overflows.
    pub fn compute<'s>(
        mat: MatrixView<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        Self::compute_inner(mat, false, exec, scratch)
    }

    /// Compute eigenvalues together with unit-norm right and left eigenvectors of square matrix
    /// `mat` using an explicit [`Executor`] and caller-supplied [`Scratch`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` is non-square or contains non-finite entries, scratch is
    /// insufficient, allocation fails, execution is cancelled, QR iteration fails to converge, or
    /// eigenvector back-substitution overflows.
    pub fn compute_with_left<'s>(
        mat: MatrixView<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        Self::compute_inner(mat, true, exec, scratch)
    }

    fn compute_inner<'s>(
        mat: MatrixView<'_, T>,
        with_left: bool,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        let schur = Schur::compute(mat, exec, scratch)?;
        exec.check_cancelled()?;

        let eigenvalues = schur.eigenvalues();
        let right_eigenvectors = schur.right_eigenvectors()?;

        let left_eigenvectors = if with_left {
            exec.check_cancelled()?;
            Some(schur.left_eigenvectors()?)
        } else {
            None
        };

        Ok(Self {
            schur,
            eigenvalues,
            right_eigenvectors,
            left_eigenvectors,
        })
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.schur.nrows()
    }

    /// Computed complex eigenvalues `λ_j`, ordered to match the columns of [`Self::eigenvectors`].
    #[inline]
    pub fn eigenvalues(&self) -> &[Complex<T::Real>] {
        &self.eigenvalues
    }

    /// Unit-norm right eigenvector matrix `V` (`A V = V Λ`), with column `j` corresponding to
    /// `self.eigenvalues()[j]`.
    #[inline]
    pub fn eigenvectors(&self) -> MatrixView<'_, Complex<T::Real>> {
        self.right_eigenvectors.view()
    }

    /// Unit-norm left eigenvector matrix `U` (`Uᴴ A = Λ Uᴴ`), present when computed via
    /// [`Self::new_with_left`] or [`Self::compute_with_left`].
    #[inline]
    pub fn left_eigenvectors(&self) -> Option<MatrixView<'_, Complex<T::Real>>> {
        self.left_eigenvectors.as_ref().map(Mat::view)
    }

    /// Per-eigenvalue condition numbers `κ(λ_j) = 1 / |u_jᴴ v_j|` measuring eigenvalue
    /// sensitivity to perturbations when left eigenvectors were computed.
    ///
    /// Returns `None` if left eigenvectors were not computed. For each eigenvalue, returns
    /// `T::Real::INFINITY` when `u_jᴴ v_j == 0` (or overflows) and clamps numerical roundoff
    /// slightly below `1` to `1`.
    pub fn eigenvalue_condition_numbers(&self) -> Option<Vec<T::Real>> {
        let left = self.left_eigenvectors.as_ref()?;
        let right = &self.right_eigenvectors;
        let n = self.nrows();

        let mut conds = Vec::with_capacity(n);

        for j in 0..n {
            let mut dot = Complex::<T::Real>::ZERO;
            for i in 0..n {
                dot = Arithmetic::mul_add(left[(i, j)].conj(), right[(i, j)], dot);
            }

            let overlap = dot.abs();
            let cond = if overlap == T::Real::ZERO || !overlap.is_finite() {
                T::Real::INFINITY
            } else {
                let inv = KernelScalar::div_fast(T::Real::ONE, overlap);
                if inv.is_finite() {
                    inv.max(T::Real::ONE)
                } else {
                    T::Real::INFINITY
                }
            };

            conds.push(cond);
        }

        Some(conds)
    }

    /// Borrow the underlying [`Schur`] decomposition.
    #[inline]
    pub fn schur(&self) -> &Schur<T> {
        &self.schur
    }

    /// Consume `self` and return the underlying [`Schur`] decomposition.
    #[inline]
    pub fn into_schur(self) -> Schur<T> {
        self.schur
    }
}

/// General matrix-pencil eigendecomposition `β_j A v_j = α_j B v_j` (with optional left
/// eigenvectors `u_jᴴ (β_j A - α_j B) = 0`).
///
/// Built on top of [`GeneralizedSchur`] (`QZ`), preserving homogeneous `(α, β)` eigenvalue pairs
/// so pencils with singular `B` (infinite eigenvalues) are represented without division by zero.
#[derive(Clone, Debug)]
pub struct GeneralizedEigen<T: KernelScalar> {
    qz: GeneralizedSchur<T>,
    right_eigenvectors: Mat<Complex<T::Real>>,
    left_eigenvectors: Option<Mat<Complex<T::Real>>>,
}

impl<T: KernelScalar> GeneralizedEigen<T> {
    /// Scratch memory required for [`Self::compute`] and [`Self::compute_with_options`].
    #[inline]
    pub fn compute_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        GeneralizedSchur::<T>::compute_scratch_req(n, exec)
    }

    /// Compute generalized eigenvalues and unit-norm right eigenvectors of square pencil `(a, b)`
    /// with default [`QzOptions`] and internally managed scratch memory on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` or `b` is non-square, dimensions differ, inputs contain
    /// non-finite entries, scaling loses a nonzero component, allocation fails, QZ iteration fails
    /// to converge, or eigenvector back-substitution overflows.
    pub fn new(a: MatrixView<'_, T>, b: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::compute_with_options(
            a,
            b,
            QzOptions::default(),
            false,
            Executor::Seq,
            &mut crate::owned::scratch(),
        )
    }

    /// Compute generalized eigenvalues and unit-norm right eigenvectors of square pencil `(a, b)`
    /// with explicit [`QzOptions`] and internally managed scratch memory on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` or `b` is non-square, dimensions differ, inputs contain
    /// non-finite entries, scaling loses a nonzero component, allocation fails, QZ iteration fails
    /// to converge, or eigenvector back-substitution overflows.
    pub fn new_with_options(
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
        options: QzOptions,
    ) -> Result<Self, SolveError> {
        Self::compute_with_options(
            a,
            b,
            options,
            false,
            Executor::Seq,
            &mut crate::owned::scratch(),
        )
    }

    /// Compute generalized eigenvalues together with unit-norm right and left eigenvectors of
    /// square pencil `(a, b)` using default [`QzOptions`] and internally managed scratch memory on
    /// [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` or `b` is non-square, dimensions differ, inputs contain
    /// non-finite entries, scaling loses a nonzero component, allocation fails, QZ iteration fails
    /// to converge, or eigenvector back-substitution overflows.
    pub fn new_with_left(a: MatrixView<'_, T>, b: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::compute_with_options(
            a,
            b,
            QzOptions::default(),
            true,
            Executor::Seq,
            &mut crate::owned::scratch(),
        )
    }

    /// Compute generalized eigenvalues and unit-norm right eigenvectors of square pencil `(a, b)`
    /// using an explicit [`Executor`] and caller-supplied [`Scratch`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` or `b` is non-square, dimensions differ, inputs contain
    /// non-finite entries, scratch is insufficient, scaling loses a nonzero component, allocation
    /// fails, execution is cancelled, QZ iteration fails to converge, or eigenvector
    /// back-substitution overflows.
    pub fn compute<'s>(
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        Self::compute_with_options(a, b, QzOptions::default(), false, exec, scratch)
    }

    /// Compute generalized eigenvalues, unit-norm right eigenvectors, and optional unit-norm left
    /// eigenvectors of square pencil `(a, b)` with explicit [`QzOptions`], [`Executor`], and
    /// [`Scratch`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` or `b` is non-square, dimensions differ, inputs contain
    /// non-finite entries, scratch is insufficient, scaling loses a nonzero component, allocation
    /// fails, execution is cancelled, QZ iteration fails to converge, or eigenvector
    /// back-substitution overflows.
    pub fn compute_with_options<'s>(
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
        options: QzOptions,
        with_left: bool,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        let qz = GeneralizedSchur::compute_with_options(a, b, options, exec, scratch)?;
        exec.check_cancelled()?;

        let right_eigenvectors = qz.right_eigenvectors()?;

        let left_eigenvectors = if with_left {
            exec.check_cancelled()?;
            Some(qz.left_eigenvectors()?)
        } else {
            None
        };

        Ok(Self {
            qz,
            right_eigenvectors,
            left_eigenvectors,
        })
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.qz.nrows()
    }

    /// Homogeneous generalized eigenvalue pairs `(α_j, β_j)` with `β_j >= 0`, ordered to match
    /// the columns of [`Self::eigenvectors`].
    #[inline]
    pub fn eigenvalues(&self) -> &[(Complex<T::Real>, T::Real)] {
        self.qz.eigenvalues()
    }

    /// Return all finite generalized eigenvalues `λ_j = α_j / β_j` satisfying
    /// `β_j > max(beta_rtol, 0) × max_k β_k`.
    #[inline]
    pub fn finite_eigenvalues(&self, beta_rtol: T::Real) -> Vec<Complex<T::Real>> {
        self.qz.finite_eigenvalues(beta_rtol)
    }

    /// Unit-norm generalized right eigenvector matrix `V` (`β_j A v_j = α_j B v_j`), with column
    /// `j` corresponding to `self.eigenvalues()[j]`.
    #[inline]
    pub fn eigenvectors(&self) -> MatrixView<'_, Complex<T::Real>> {
        self.right_eigenvectors.view()
    }

    /// Unit-norm generalized left eigenvector matrix `U` (`u_jᴴ (β_j A - α_j B) = 0`), present
    /// when computed with left eigenvectors enabled.
    #[inline]
    pub fn left_eigenvectors(&self) -> Option<MatrixView<'_, Complex<T::Real>>> {
        self.left_eigenvectors.as_ref().map(Mat::view)
    }

    /// Borrow the underlying [`GeneralizedSchur`] (`QZ`) decomposition.
    #[inline]
    pub fn qz(&self) -> &GeneralizedSchur<T> {
        &self.qz
    }

    /// Consume `self` and return the underlying [`GeneralizedSchur`] (`QZ`) decomposition.
    #[inline]
    pub fn into_qz(self) -> GeneralizedSchur<T> {
        self.qz
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gemmstone_core::{MemBuffer, MemStack};

    fn to_complex<T: KernelScalar>(x: T) -> Complex<T::Real> {
        Complex::new(x.real(), x.imag())
    }

    #[test]
    fn eigen_real_nonsymmetric_right_left_and_condition_numbers() {
        let a = Mat::from_rows([[0.0_f64, -2.0, 0.0], [2.0, 0.0, 1.0], [0.0, 0.0, 3.0]]);

        let eig = Eigen::new_with_left(a.view()).expect("eigen decomposition");
        assert_eq!(eig.nrows(), 3);
        assert_eq!(eig.eigenvalues().len(), 3);

        let v = eig.eigenvectors();
        let u = eig.left_eigenvectors().expect("left eigenvectors present");
        let conds = eig
            .eigenvalue_condition_numbers()
            .expect("condition numbers present");
        assert_eq!(conds.len(), 3);

        for (j, &lam) in eig.eigenvalues().iter().enumerate() {
            let mut right_res_sq = 0.0_f64;
            let mut left_res_sq = 0.0_f64;

            for i in 0..3 {
                let mut av_i = Complex::ZERO;
                let mut ua_i = Complex::ZERO;

                for k in 0..3 {
                    av_i = Arithmetic::mul_add(to_complex(a[(i, k)]), v[(k, j)], av_i);
                    ua_i = Arithmetic::mul_add(u[(k, j)].conj(), to_complex(a[(k, i)]), ua_i);
                }

                right_res_sq += (av_i - lam * v[(i, j)]).abs_sq();
                left_res_sq += (ua_i - lam * u[(i, j)].conj()).abs_sq();
            }

            assert!(
                right_res_sq.sqrt() < 1e-12,
                "right residual too large for eig {j}: {}",
                right_res_sq.sqrt()
            );
            assert!(
                left_res_sq.sqrt() < 1e-12,
                "left residual too large for eig {j}: {}",
                left_res_sq.sqrt()
            );
            assert!(conds[j].is_finite() && conds[j] >= 1.0);
        }

        assert_eq!(eig.schur().nrows(), 3);
        let schur = eig.into_schur();
        assert_eq!(schur.nrows(), 3);
    }

    #[test]
    fn eigen_normal_condition_one_and_no_left_returns_none() {
        let a = Mat::from_rows([[2.0_f64, 1.0], [1.0, 2.0]]);

        let eig_right = Eigen::new(a.view()).expect("right-only eigen");
        assert!(eig_right.left_eigenvectors().is_none());
        assert!(eig_right.eigenvalue_condition_numbers().is_none());

        let eig_both = Eigen::new_with_left(a.view()).expect("both-sided eigen");
        let conds = eig_both
            .eigenvalue_condition_numbers()
            .expect("condition numbers");
        for c in conds {
            assert!((c - 1.0).abs() < 1e-12, "normal matrix cond = {c}");
        }

        let jordan = Mat::from_rows([[1.0_f64, 1.0], [0.0, 1.0]]);
        let eig_j = Eigen::new_with_left(jordan.view()).expect("jordan eigen");
        let j_conds = eig_j
            .eigenvalue_condition_numbers()
            .expect("jordan condition numbers");
        for c in j_conds {
            assert!(
                c.is_infinite() || c > 1e12,
                "defective eigenvalue expected huge/infinite cond, got {c}"
            );
        }
    }

    #[test]
    fn eigen_complex_and_f32_with_explicit_scratch() {
        let a_c64 = Mat::from_rows([
            [Complex::new(1.0_f64, 2.0), Complex::new(0.5, -1.0)],
            [Complex::new(-0.25, 0.75), Complex::new(-2.0, 1.5)],
        ]);
        let req = Eigen::<Complex<f64>>::compute_scratch_req(2, Executor::Seq);
        let mut buf = MemBuffer::new(req);

        let eig_c64 =
            Eigen::compute_with_left(a_c64.view(), Executor::Seq, MemStack::new(&mut buf))
                .expect("complex64 eigen");
        let v = eig_c64.eigenvectors();

        for (j, &lam) in eig_c64.eigenvalues().iter().enumerate() {
            let mut res_sq = 0.0_f64;
            for i in 0..2 {
                let mut av = Complex::ZERO;
                for k in 0..2 {
                    av = Arithmetic::mul_add(a_c64[(i, k)], v[(k, j)], av);
                }
                res_sq += (av - lam * v[(i, j)]).abs_sq();
            }
            assert!(res_sq.sqrt() < 1e-12);
        }

        let a_f32 = Mat::from_rows([[3.0_f32, -1.0], [2.0, 1.0]]);
        let eig_f32 = Eigen::new_with_left(a_f32.view()).expect("f32 eigen");
        assert_eq!(eig_f32.eigenvalues().len(), 2);

        let empty = Mat::<f64>::zeros(0, 0);
        let eig_empty = Eigen::new_with_left(empty.view()).expect("empty eigen");
        assert_eq!(eig_empty.nrows(), 0);
        assert!(eig_empty.eigenvalues().is_empty());
        assert_eq!(eig_empty.eigenvalue_condition_numbers(), Some(Vec::new()));
    }

    #[test]
    fn generalized_eigen_regular_and_singular_pencil() {
        let a = Mat::from_rows([[2.0_f64, 1.0, 0.0], [0.0, 3.0, 4.0], [0.0, -4.0, 3.0]]);
        let b = Mat::from_rows([[1.0_f64, 0.2, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]);

        let geig = GeneralizedEigen::new_with_left(a.view(), b.view())
            .expect("generalized eigen with left");
        assert_eq!(geig.nrows(), 3);
        assert_eq!(geig.finite_eigenvalues(1e-12).len(), 3);

        let v = geig.eigenvectors();
        let u = geig
            .left_eigenvectors()
            .expect("generalized left eigenvectors");

        for (j, &(alpha, beta_r)) in geig.eigenvalues().iter().enumerate() {
            let beta = Complex::new(beta_r, 0.0);
            let mut r_sq = 0.0_f64;
            let mut l_sq = 0.0_f64;

            for i in 0..3 {
                let mut r_i = Complex::ZERO;
                let mut l_i = Complex::ZERO;

                for k in 0..3 {
                    let m_ik = beta * to_complex(a[(i, k)]) - alpha * to_complex(b[(i, k)]);
                    let m_ki = beta * to_complex(a[(k, i)]) - alpha * to_complex(b[(k, i)]);
                    r_i = Arithmetic::mul_add(m_ik, v[(k, j)], r_i);
                    l_i = Arithmetic::mul_add(u[(k, j)].conj(), m_ki, l_i);
                }

                r_sq += r_i.abs_sq();
                l_sq += l_i.abs_sq();
            }

            assert!(
                r_sq.sqrt() < 1e-11,
                "right pencil residual = {}",
                r_sq.sqrt()
            );
            assert!(
                l_sq.sqrt() < 1e-11,
                "left pencil residual = {}",
                l_sq.sqrt()
            );
        }

        // Singular B pencil with one finite and one infinite eigenvalue.
        let a_sing = Mat::from_rows([[2.0_f64, 1.0], [0.0, 3.0]]);
        let b_sing = Mat::from_rows([[1.0_f64, 0.5], [0.0, 0.0]]);
        let geig_sing = GeneralizedEigen::new_with_options(
            a_sing.view(),
            b_sing.view(),
            QzOptions::default().balance(true),
        )
        .expect("singular B generalized eigen");

        let finite = geig_sing.finite_eigenvalues(1e-12);
        assert_eq!(finite.len(), 1);
        assert!((finite[0] - Complex::new(2.0, 0.0)).abs() < 1e-12);
        assert!(geig_sing.left_eigenvectors().is_none());
        assert_eq!(geig_sing.qz().nrows(), 2);
        assert_eq!(geig_sing.into_qz().nrows(), 2);
    }

    #[test]
    fn eigen_and_generalized_eigen_reject_invalid_inputs() {
        let rect = Mat::<f64>::zeros(2, 3);
        assert_eq!(Eigen::new(rect.view()).unwrap_err(), SolveError::NonSquare);

        let sq2 = Mat::<f64>::identity(2);
        let sq3 = Mat::<f64>::identity(3);
        assert!(matches!(
            GeneralizedEigen::new(sq2.view(), sq3.view()),
            Err(SolveError::DimensionMismatch { .. })
        ));

        let bad = Mat::from_rows([[f64::NAN, 0.0], [0.0, 1.0]]);
        assert_eq!(Eigen::new(bad.view()).unwrap_err(), SolveError::NonFinite);
        assert_eq!(
            GeneralizedEigen::new(bad.view(), sq2.view()).unwrap_err(),
            SolveError::NonFinite
        );
    }
}
