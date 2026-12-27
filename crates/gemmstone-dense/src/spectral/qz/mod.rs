//! Generalized Schur (`QZ`) decomposition `A = Q S Zᴴ, B = Q T Zᴴ` for real
//! and complex square matrix pencils.
//!
//! The generalized eigenvalues of `A x = λ B x` are represented by homogeneous
//! pairs `(α, β)`. A positive `β` gives `λ = α / β`, and `β = 0` with nonzero
//! `α` denotes an infinite eigenvalue. The pair `(0, 0)` is indeterminate.
//! This representation also handles modified nodal analysis pencils
//! `G x + s C x = 0` with `A = −G` and singular `B = C`.

mod balance;
mod eigenvectors;
mod hessenberg;
mod iterate;
mod reorder;
mod separation;
mod standardize;

#[cfg(test)]
mod tests;

pub use balance::{PencilBalance, balance_pencil};
pub(crate) use reorder::{householder_qr_small_real, solve_small_complete_pivot_scaled};

use alloc::vec::Vec;
use gemmstone_core::{
    Arithmetic, Complex, Executor, Float, KernelScalar, MatrixView, MemStack, One, Scaled,
    StackReq, Zero,
};

use crate::equilibrate::checked_div_field;
use crate::error::SolveError;
use crate::mat::Mat;

use eigenvectors::{qz_left_eigenvectors, qz_right_eigenvectors};
use hessenberg::{
    canonicalize_zero, hessenberg_scratch_req, normalize_t_diag_phase,
    reduce_to_hessenberg_triangular,
};
use iterate::{iterate_scratch_req, qz_iterate_complex, qz_iterate_real};
use reorder::reorder_qz_in_place;
use separation::qz_deflating_subspace_sep;
use standardize::extract_generalized_eigenvalues_into;

/// Configuration options for [`GeneralizedSchur`] (`QZ`) computation.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QzOptions {
    /// Apply Ward-style exact power-of-two row and column equilibration (`D_r A D_c, D_r B D_c`)
    /// prior to Hessenberg–Triangular reduction (`false` by default).
    ///
    /// Exact powers of two introduce zero mantissa rounding error and leave every generalized
    /// eigenvalue `λ = α / β` invariant while dramatically improving accuracy on badly scaled
    /// multi-decade pencils. When `true`, the returned factors satisfy `Q S Zᴴ = D_r A D_c` and
    /// `Q T Zᴴ = D_r B D_c`, with the exact exponents exposed via [`GeneralizedSchur::balance`].
    pub balance: bool,
}

impl QzOptions {
    /// Return a copy with two-sided power-of-two pencil balancing enabled or disabled.
    #[inline]
    pub fn balance(mut self, enable: bool) -> Self {
        self.balance = enable;
        self
    }
}

/// Convenience alias for [`GeneralizedSchur`].
pub type Qz<T> = GeneralizedSchur<T>;

/// Generalized Schur (`QZ`) decomposition `A = Q S Zᴴ, B = Q T Zᴴ` of a square matrix
/// pencil `(A, B)`.
///
/// Reuse storage through [`GeneralizedSchurWorkspace`].
#[derive(Clone, Debug)]
pub struct GeneralizedSchur<T: KernelScalar> {
    q: Mat<T>,
    s: Mat<T>,
    t: Mat<T>,
    z: Mat<T>,
    eigenvalues: Vec<(Complex<T::Real>, T::Real)>,
    balance: Option<PencilBalance<T::Real>>,
}

impl<T: KernelScalar> GeneralizedSchur<T> {
    /// Construct an empty [`GeneralizedSchur<T>`] workspace ready for [`GeneralizedSchurWorkspace::compute`]
    /// with **zero heap allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            q: Mat::empty(),
            s: Mat::empty(),
            t: Mat::empty(),
            z: Mat::empty(),
            eigenvalues: Vec::new(),
            balance: None,
        }
    }
}

impl<T: KernelScalar> GeneralizedSchur<T> {
    /// Scratch memory required for [`Self::compute`] and [`GeneralizedSchurWorkspace::compute`].
    pub fn compute_scratch_req(n: usize, exec: Executor<'_>) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }

        hessenberg_scratch_req::<T>(n, exec).or(iterate_scratch_req::<T>(n, exec))
    }

    /// Compute the Generalized Schur (`QZ`) decomposition of square pencil `(a, b)` with
    /// internally managed scratch memory on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` or `b` is non-square, dimensions differ, inputs are
    /// non-finite, scaling loses a nonzero component ([`SolveError::OutOfRange`]), allocation
    /// fails, or QZ iteration fails to converge.
    pub fn new(a: MatrixView<'_, T>, b: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::compute_with_options(
            a,
            b,
            QzOptions::default(),
            Executor::Seq,
            &mut crate::owned::scratch(),
        )
    }

    /// Compute the Generalized Schur (`QZ`) decomposition of square pencil `(a, b)` with explicit
    /// [`QzOptions`] (such as two-sided power-of-two balancing) and internally managed scratch.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` or `b` is non-square, dimensions differ, inputs are
    /// non-finite, scaling loses a nonzero component ([`SolveError::OutOfRange`]), allocation
    /// fails, or QZ iteration fails to converge.
    pub fn new_with_options(
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
        options: QzOptions,
    ) -> Result<Self, SolveError> {
        Self::compute_with_options(a, b, options, Executor::Seq, &mut crate::owned::scratch())
    }

    pub(super) fn check_pencil(
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
    ) -> Result<(), SolveError> {
        if a.nrows() != a.ncols() || b.nrows() != b.ncols() {
            return Err(SolveError::NonSquare);
        }

        if a.nrows() != b.nrows() {
            return Err(SolveError::DimensionMismatch {
                expected: a.shape(),
                actual: b.shape(),
            });
        }

        Ok(())
    }

    /// Compute the Generalized Schur (`QZ`) decomposition of square pencil `(a, b)`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` or `b` is non-square, dimensions differ, inputs are
    /// non-finite, scratch is insufficient, scaling loses a nonzero component
    /// ([`SolveError::OutOfRange`]), allocation fails, execution is cancelled, or QZ iteration
    /// fails to converge.
    pub fn compute<'s>(
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        Self::compute_with_options(a, b, QzOptions::default(), exec, scratch)
    }

    /// Compute the Generalized Schur (`QZ`) decomposition of square pencil `(a, b)` with explicit
    /// [`QzOptions`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` or `b` is non-square, dimensions differ, inputs are
    /// non-finite, scratch is insufficient, scaling loses a nonzero component
    /// ([`SolveError::OutOfRange`]), allocation fails, execution is cancelled, or QZ iteration
    /// fails to converge.
    pub fn compute_with_options<'s>(
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
        options: QzOptions,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        GeneralizedSchur::check_pencil(a, b)?;

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::compute_scratch_req(a.nrows(), exec))?;
        let mut out = Self::empty();
        out.compute_into_with_options(a, b, options, exec, stack)?;

        Ok(out)
    }

    /// Compute the Generalized Schur (`QZ`) decomposition of square pencil `(a, b)` into `self`,
    /// reusing owned `Q`, `S`, `T`, `Z`, and `eigenvalues` buffers with **zero heap allocations**
    /// whenever physical capacities are `>= (n * n, n)` and `options.balance == false`.
    /// Upper triangular pencils need only diagonal phase normalization.
    /// For general pencils, returns [`SolveError::OutOfRange`] if scaling either
    /// input would lose a nonzero component.
    pub(crate) fn compute_into_with_options(
        &mut self,
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
        options: QzOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = a.nrows();
        self.balance = None;

        if n == 0 {
            self.q.try_resize_zeros(0, 0)?;
            self.s.try_resize_zeros(0, 0)?;
            self.t.try_resize_zeros(0, 0)?;
            self.z.try_resize_zeros(0, 0)?;
            self.eigenvalues.clear();
            return Ok(());
        }

        crate::owned::reserve(&mut self.eigenvalues, n)?;
        self.s.try_resize_zeros(n, n)?;
        self.t.try_resize_zeros(n, n)?;

        let mut triangular = true;
        for i in 0..n {
            for j in 0..n {
                let va = a[(i, j)];
                let vb = b[(i, j)];
                if !va.is_finite() || !vb.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                if i > j && (va != T::ZERO || vb != T::ZERO) {
                    triangular = false;
                }
                self.s[(i, j)] = va;
                self.t[(i, j)] = vb;
            }
        }

        self.q.try_resize_identity(n)?;
        self.z.try_resize_identity(n)?;

        let is_real_field = T::IS_REAL;

        if triangular {
            // Already in Schur form. A common scale or a deflation threshold
            // could turn a small, isolated finite eigenvalue into (0, 0).
            for i in 0..n {
                let tii = self.t[(i, i)];
                if tii.imag() != T::Real::ZERO {
                    checked_div_field(tii, T::from_real(tii.abs()))?;
                }

                normalize_t_diag_phase(&mut self.s, &mut self.t, &mut self.q, i, n);

                for j in i..n {
                    let sv = self.s[(i, j)];
                    let tv = self.t[(i, j)];
                    if !sv.is_finite() || !tv.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    self.s[(i, j)] = canonicalize_zero(sv);
                    self.t[(i, j)] = canonicalize_zero(tv);
                }
            }

            extract_generalized_eigenvalues_into(
                &self.s,
                &self.t,
                is_real_field,
                &mut self.eigenvalues,
            );

            return Ok(());
        }

        if options.balance {
            let bal = balance_pencil(self.s.view_mut(), self.t.view_mut())?;
            self.balance = Some(bal);
        }

        let mut a_max = T::Real::ZERO;
        let mut b_max = T::Real::ZERO;
        for i in 0..n {
            for j in 0..n {
                let aa = self.s[(i, j)].abs();
                if aa > a_max {
                    a_max = aa;
                }
                let ab = self.t[(i, j)].abs();
                if ab > b_max {
                    b_max = ab;
                }
            }
        }

        if !a_max.is_finite() || !b_max.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        let a_scale = if a_max > T::Real::ZERO {
            let sc = T::from_real(a_max);
            for i in 0..n {
                for j in 0..n {
                    self.s[(i, j)] = checked_div_field(self.s[(i, j)], sc)?;
                }
            }
            a_max
        } else {
            T::Real::ONE
        };

        let b_scale = if b_max > T::Real::ZERO {
            let sc = T::from_real(b_max);
            for i in 0..n {
                for j in 0..n {
                    self.t[(i, j)] = checked_div_field(self.t[(i, j)], sc)?;
                }
            }
            b_max
        } else {
            T::Real::ONE
        };

        // Stage 1: Reduce `(S, T)` to Hessenberg-Triangular form `(H, R)`.
        reduce_to_hessenberg_triangular(
            &mut self.s,
            &mut self.t,
            &mut self.q,
            &mut self.z,
            exec,
            stack,
        )?;

        // Stage 2 & 3: Implicit QZ iteration with zero-T_kk infinite-eigenvalue deflation,
        // Kågström–Kressner Aggressive Early Deflation (`LAQZ3`), and multi-shift chasing (`LAQZ4`).
        if is_real_field {
            qz_iterate_real(
                &mut self.s,
                &mut self.t,
                &mut self.q,
                &mut self.z,
                exec,
                stack,
            )?;
        } else {
            qz_iterate_complex(
                &mut self.s,
                &mut self.t,
                &mut self.q,
                &mut self.z,
                exec,
                stack,
            )?;
        }

        for i in 0..n {
            for j in 0..n {
                if i > j {
                    self.t[(i, j)] = T::ZERO;
                } else {
                    let tv = self.t[(i, j)].scale(b_scale);
                    if !tv.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    self.t[(i, j)] = canonicalize_zero(tv);
                }

                let zero_s = if is_real_field { i > j + 1 } else { i > j };
                if zero_s {
                    self.s[(i, j)] = T::ZERO;
                } else {
                    let sv = self.s[(i, j)].scale(a_scale);
                    if !sv.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    self.s[(i, j)] = canonicalize_zero(sv);
                }
            }
        }

        extract_generalized_eigenvalues_into(
            &self.s,
            &self.t,
            is_real_field,
            &mut self.eigenvalues,
        );

        Ok(())
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.s.nrows()
    }

    /// Left unitary/orthogonal Schur vector matrix `Q` (`A = Q * S * Z^H`, `B = Q * T * Z^H`).
    #[inline]
    pub fn q(&self) -> MatrixView<'_, T> {
        self.q.view()
    }

    /// Right unitary/orthogonal Schur vector matrix `Z` (`A = Q * S * Z^H`, `B = Q * T * Z^H`).
    #[inline]
    pub fn z(&self) -> MatrixView<'_, T> {
        self.z.view()
    }

    /// Generalized Schur matrix `S` (quasi-upper-triangular for real `T`, upper-triangular for complex `T`).
    #[inline]
    pub fn s(&self) -> MatrixView<'_, T> {
        self.s.view()
    }

    /// Generalized upper-triangular Schur matrix `T` with real non-negative diagonal entries.
    #[inline]
    pub fn t(&self) -> MatrixView<'_, T> {
        self.t.view()
    }

    /// Consume `self` and return `(Q, S, T, Z)`.
    #[inline]
    pub fn into_parts(self) -> (Mat<T>, Mat<T>, Mat<T>, Mat<T>) {
        (self.q, self.s, self.t, self.z)
    }

    /// Generalized eigenvalue pairs `(alpha, beta)` with `beta >= 0` (`lambda = alpha / beta`
    /// when `beta > 0`, and infinite eigenvalue when `beta == 0 && alpha != 0`).
    #[inline]
    pub fn eigenvalues(&self) -> &[(Complex<T::Real>, T::Real)] {
        &self.eigenvalues
    }

    /// Exact power-of-two balancing factors `(D_r, D_c)` applied when [`QzOptions::balance`] was
    /// enabled (`None` for unbalanced decompositions or already-triangular pencils).
    #[inline]
    pub fn balance(&self) -> Option<&PencilBalance<T::Real>> {
        self.balance.as_ref()
    }

    /// Iterate over all finite eigenvalues `λ = α / β` satisfying
    /// `β > max(beta_rtol, 0) × max_j β_j` with **zero heap allocations**.
    #[inline]
    pub fn finite_eigenvalues_iter(
        &self,
        beta_rtol: T::Real,
    ) -> impl Iterator<Item = Complex<T::Real>> + '_ {
        let mut max_beta = T::Real::ZERO;
        for &(_, beta) in &self.eigenvalues {
            if beta > max_beta {
                max_beta = beta;
            }
        }

        let threshold = Scaled::new(beta_rtol.max(T::Real::ZERO)).product(Scaled::new(max_beta));

        self.eigenvalues
            .iter()
            .filter(move |&&(_, beta)| {
                max_beta > T::Real::ZERO
                    && beta > T::Real::ZERO
                    && Scaled::new(beta).abs_greater_than(threshold)
            })
            .map(|&(alpha, beta)| {
                Complex::from_cartesian(
                    KernelScalar::div_fast(alpha.re, beta),
                    KernelScalar::div_fast(alpha.im, beta),
                )
            })
    }

    /// Write up to `out.len()` finite eigenvalues satisfying `beta_rtol` into `out`
    /// with **zero heap allocations**, returning the number of eigenvalues written.
    pub fn write_finite_eigenvalues(
        &self,
        beta_rtol: T::Real,
        out: &mut [Complex<T::Real>],
    ) -> usize {
        let mut count = 0usize;
        for (slot, val) in out.iter_mut().zip(self.finite_eigenvalues_iter(beta_rtol)) {
            *slot = val;
            count += 1;
        }

        count
    }

    /// Return all finite eigenvalues `λ = α / β` satisfying
    /// `β > max(beta_rtol, 0) × max_j β_j`.
    pub fn finite_eigenvalues(&self, beta_rtol: T::Real) -> Vec<Complex<T::Real>> {
        self.finite_eigenvalues_iter(beta_rtol).collect()
    }

    /// Compute unit-norm generalized right eigenvectors `V` satisfying `βⱼ A vⱼ = αⱼ B vⱼ`
    /// (`TGEVC`), returning an `n × n` complex matrix whose column `j` corresponds to
    /// `self.eigenvalues()[j]`.
    ///
    /// Automatically undoes [`PencilBalance`] column scaling (`v = D_c Z y`) when balancing was
    /// enabled via [`QzOptions::balance`].
    ///
    /// # Errors
    /// Returns [`SolveError::OutOfRange`] if back-substitution of a `2 × 2` generalized Schur
    /// block overflows.
    pub fn right_eigenvectors(&self) -> Result<Mat<Complex<T::Real>>, SolveError> {
        qz_right_eigenvectors(
            self.z.view(),
            self.s.view(),
            self.t.view(),
            &self.eigenvalues,
            self.balance.as_ref(),
        )
    }

    /// Compute unit-norm generalized left eigenvectors `U` satisfying `uⱼᴴ (βⱼ A - αⱼ B) = 0`
    /// (`TGEVC`), returning an `n × n` complex matrix whose column `j` corresponds to
    /// `self.eigenvalues()[j]`.
    ///
    /// Automatically undoes [`PencilBalance`] row scaling (`u = D_r Q w`) when balancing was
    /// enabled via [`QzOptions::balance`].
    ///
    /// # Errors
    /// Returns [`SolveError::OutOfRange`] if back-substitution of a `2 × 2` generalized Schur
    /// block overflows.
    pub fn left_eigenvectors(&self) -> Result<Mat<Complex<T::Real>>, SolveError> {
        qz_left_eigenvectors(
            self.q.view(),
            self.s.view(),
            self.t.view(),
            &self.eigenvalues,
            self.balance.as_ref(),
        )
    }

    /// Reorder the generalized Schur decomposition (`TGSEN`) so that every generalized
    /// eigenvalue `(α, β)` for which `select(α, β)` returns `true` appears in the leading
    /// `m × m` deflating subspace while preserving `Q S Zᴴ = A` and `Q T Zᴴ = B`
    /// (or `D_r A D_c` and `D_r B D_c` when [`Self::balance`] is `Some`), `Qᴴ Q = I`,
    /// `Zᴴ Z = I`, upper-triangular `T` with real non-negative diagonal entries, and
    /// upper-triangular (complex `T`) or real quasi-upper-triangular (real `T`) `S`.
    ///
    /// For real `T`, complex-conjugate eigenvalue pairs in `2 × 2` blocks stay together and are
    /// selected if `select` returns `true` for either conjugate member. Returns
    /// `(reordered_qz, m)`.
    ///
    /// # Errors
    /// Returns [`SolveError::ConvergenceFailure`] if swapping adjacent generalized Schur blocks
    /// is numerically too ill-conditioned to satisfy the weak backward-stability check.
    pub fn reorder(
        &self,
        mut select: impl FnMut(Complex<T::Real>, T::Real) -> bool,
    ) -> Result<(Self, usize), SolveError> {
        let n = self.s.nrows();
        let mut q = self.q.clone();
        let mut s = self.s.clone();
        let mut t = self.t.clone();
        let mut z = self.z.clone();
        let balance = self.balance.clone();

        let m = reorder_qz_in_place(
            &mut s,
            &mut t,
            &mut q,
            &mut z,
            &self.eigenvalues,
            &mut select,
        )?;

        let mut eigenvalues = Vec::with_capacity(n);
        extract_generalized_eigenvalues_into(&s, &t, T::IS_REAL, &mut eigenvalues);

        Ok((
            Self {
                q,
                s,
                t,
                z,
                eigenvalues,
                balance,
            },
            m,
        ))
    }

    /// Estimate the Frobenius-norm separation `Dif[(S₁₁, T₁₁), (S₂₂, T₂₂)]` between the leading
    /// `m × m` deflating subspace block `(S₁₁, T₁₁)` and the trailing `(n − m) × (n − m)` block
    /// `(S₂₂, T₂₂)` of this generalized Schur decomposition.
    ///
    /// Defined as `inf_{‖(R, L)‖_F = 1} ‖(S₁₁ R − L S₂₂, T₁₁ R − L T₂₂)‖_F = 1 / ‖ℒ⁻¹‖₂`,
    /// this measures the sensitivity of the leading `m`-dimensional deflating subspace to
    /// perturbations in `(A, B)`. Returns `T::Real::MAX` when `m == 0` or `m == self.nrows()`,
    /// and `0` when the two blocks share an exact eigenvalue.
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `m > self.nrows()` or if `T` is real and `m`
    /// splits a `2 × 2` generalized Schur block (`self.s()[(m, m - 1)] != 0`).
    pub fn deflating_subspace_sep(&self, m: usize) -> Result<T::Real, SolveError> {
        let n = self.s.nrows();
        if m > n || (T::IS_REAL && m > 0 && m < n && self.s[(m, m - 1)] != T::ZERO) {
            return Err(SolveError::InvalidOption {
                name: "m",
                requirement: "0 <= m <= nrows() and not splitting a real 2x2 Schur block",
            });
        }

        if m == 0 || m == n {
            return Ok(T::Real::MAX);
        }

        Ok(qz_deflating_subspace_sep(self, m))
    }
}

/// Reusable factor storage for [`GeneralizedSchur`]. Only a successful update yields a factor.
pub struct GeneralizedSchurWorkspace<T: KernelScalar> {
    factor: GeneralizedSchur<T>,
    valid: bool,
}

/// A factor borrowed until the next mutable use of the workspace.
pub type GeneralizedSchurRef<'a, T> = &'a GeneralizedSchur<T>;

impl<T: KernelScalar> Default for GeneralizedSchurWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> GeneralizedSchurWorkspace<T> {
    /// Create storage without allocating.
    pub const fn new() -> Self {
        Self {
            factor: GeneralizedSchur::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed decomposition, if any.
    #[inline]
    pub fn current(&self) -> Option<GeneralizedSchurRef<'_, T>> {
        self.valid.then_some(&self.factor)
    }

    /// Reuse storage and check scratch before any buffers are overwritten.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` or `b` is non-square, dimensions differ, inputs are
    /// non-finite, scratch is insufficient, scaling loses a nonzero component, allocation fails,
    /// execution is cancelled, or QZ iteration fails to converge.
    pub fn compute<'c>(
        &mut self,
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<GeneralizedSchurRef<'_, T>, SolveError> {
        self.compute_with_options(a, b, QzOptions::default(), ctx)
    }

    /// Reuse storage with explicit [`QzOptions`] (such as two-sided power-of-two balancing).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` or `b` is non-square, dimensions differ, inputs are
    /// non-finite, scratch is insufficient, scaling loses a nonzero component, allocation fails,
    /// execution is cancelled, or QZ iteration fails to converge.
    pub fn compute_with_options<'c>(
        &mut self,
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
        options: QzOptions,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<GeneralizedSchurRef<'_, T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;
        GeneralizedSchur::check_pencil(a, b)?;

        let stack =
            scratch.try_as_stack(GeneralizedSchur::<T>::compute_scratch_req(a.nrows(), exec))?;
        self.valid = false;
        self.factor
            .compute_into_with_options(a, b, options, exec, stack)?;
        self.valid = true;

        Ok(&self.factor)
    }
}
