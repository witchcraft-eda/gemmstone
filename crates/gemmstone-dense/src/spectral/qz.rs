//! Generalized Schur (`QZ`) decomposition `A = Q S Zᴴ, B = Q T Zᴴ` for real
//! and complex square matrix pencils.
//!
//! The generalized eigenvalues of `A x = λ B x` are represented by homogeneous
//! pairs `(α, β)`. A positive `β` gives `λ = α / β`, and `β = 0` with nonzero
//! `α` denotes an infinite eigenvalue. The pair `(0, 0)` is indeterminate.
//! This representation also handles modified nodal analysis pencils
//! `G x + s C x = 0` with `A = −G` and singular `B = C`.
use crate::equilibrate::checked_div_field;
use crate::error::SolveError;
use crate::givens::{Givens, sym_jacobi_2x2};
use crate::householder::{
    apply_householder_left, apply_householder_right, householder_column, householder_small_real,
};
use crate::mat::Mat;
use crate::spectral::sylvester::{schur_blocks, solve_small_complex_2x2_safeguarded};
use alloc::{vec, vec::Vec};
use gemmstone_core::Arithmetic;
use gemmstone_core::Magnitude;
use gemmstone_core::{
    Complex, Elementary, Executor, Float, KernelReal, KernelScalar, LANE_ALIGN, MatrixView,
    MatrixViewMut, MemStack, One, Scaled, StackReq, Zero,
};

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

/// Exact power-of-two two-sided equilibration factors `(D_r, D_c)` computed by [`balance_pencil`],
/// where `D_r[i] = 2^{row_scale_exp[i]}` and `D_c[j] = 2^{col_scale_exp[j]}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PencilBalance<R: KernelReal> {
    /// Exact base-2 exponent applied to each row `i` of both `A` and `B`.
    pub row_scale_exp: Vec<i32>,
    /// Exact base-2 exponent applied to each column `j` of both `A` and `B`.
    pub col_scale_exp: Vec<i32>,
    /// Number of alternating row/column balancing sweeps executed.
    pub sweeps: usize,
    _marker: core::marker::PhantomData<R>,
}

impl<R: KernelReal> PencilBalance<R> {
    /// Exact power-of-two multiplier `2^{row_scale_exp[i]}` applied to row `i`.
    #[inline]
    pub fn row_scale(&self, i: usize) -> R {
        pow2_exact_real(self.row_scale_exp[i])
    }

    /// Exact power-of-two multiplier `2^{col_scale_exp[j]}` applied to column `j`.
    #[inline]
    pub fn col_scale(&self, j: usize) -> R {
        pow2_exact_real(self.col_scale_exp[j])
    }

    /// Returns `true` if every row and column scaling exponent is zero.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.row_scale_exp.iter().all(|&e| e == 0) && self.col_scale_exp.iter().all(|&e| e == 0)
    }
}

#[inline]
fn unbiased_exp2_f64(v: f64) -> i32 {
    debug_assert!(v > 0.0 && v.is_finite());
    let bits = v.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        let mant = bits & ((1u64 << 52) - 1);
        -1022 - (mant.leading_zeros() as i32 - 12)
    } else {
        biased - 1023
    }
}

#[inline]
fn pow2_exact_real<R: KernelReal>(exp: i32) -> R {
    let clamped = if R::IS_F32 {
        exp.clamp(-126, 127)
    } else {
        exp.clamp(-1022, 1023)
    };
    R::from_f64(f64::from_bits(((clamped + 1023) as u64) << 52))
}

/// Apply Ward-style exact power-of-two row and column geometric-mean equilibration in place:
/// `(A, B) <- (D_r A D_c, D_r B D_c)`.
///
/// Multiplies strictly by exact powers of two (`0` ULP mantissa rounding error), keeping every
/// generalized eigenvalue `λ = α / β` of `A x = λ B x` mathematically invariant while compressing
/// extreme multi-decade scaling spreads across rows and columns.
///
/// # Errors
/// Returns [`SolveError::NonSquare`] if `a` or `b` is not square,
/// [`SolveError::DimensionMismatch`] if `a` and `b` have different sizes, or
/// [`SolveError::NonFinite`] if either matrix contains a non-finite entry.
pub fn balance_pencil<T: KernelScalar>(
    mut a: MatrixViewMut<'_, T>,
    mut b: MatrixViewMut<'_, T>,
) -> Result<PencilBalance<T::Real>, SolveError> {
    GeneralizedSchur::<T>::check_pencil(a.as_view(), b.as_view())?;
    let n = a.nrows();
    for i in 0..n {
        for j in 0..n {
            if !a[(i, j)].is_finite() || !b[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }
    let mut row_scale_exp = vec![0i32; n];
    let mut col_scale_exp = vec![0i32; n];
    if n <= 1 {
        return Ok(PencilBalance {
            row_scale_exp,
            col_scale_exp,
            sweeps: 0,
            _marker: core::marker::PhantomData,
        });
    }

    let (safe_lim, step_lim) = if T::Real::IS_F32 {
        (100_i32, 60_i32)
    } else {
        (950_i32, 500_i32)
    };
    let mut sweeps = 0usize;

    for _ in 0..6 {
        let mut changed = false;
        sweeps += 1;

        // Row equilibration pass.
        for (i, row_exp) in row_scale_exp.iter_mut().enumerate() {
            let mut sum_exp: i64 = 0;
            let mut cnt: i64 = 0;
            let mut min_e = i32::MAX;
            let mut max_e = i32::MIN;
            for j in 0..n {
                let aa = a[(i, j)].abs().to_f64();
                if aa > 0.0 && aa.is_finite() {
                    let e = unbiased_exp2_f64(aa);
                    sum_exp += i64::from(e);
                    cnt += 1;
                    min_e = min_e.min(e);
                    max_e = max_e.max(e);
                }
                let ab = b[(i, j)].abs().to_f64();
                if ab > 0.0 && ab.is_finite() {
                    let e = unbiased_exp2_f64(ab);
                    sum_exp += i64::from(e);
                    cnt += 1;
                    min_e = min_e.min(e);
                    max_e = max_e.max(e);
                }
            }
            if cnt == 0 {
                continue;
            }
            let mean_e = ((sum_exp as f64) / (cnt as f64)).round() as i32;
            let lo = (-safe_lim - min_e).max(-step_lim);
            let hi = (safe_lim - max_e).min(step_lim);
            if lo > hi {
                continue;
            }
            let shift = (-mean_e).clamp(lo, hi);
            if shift != 0 {
                let sc = pow2_exact_real::<T::Real>(shift);
                for j in 0..n {
                    a[(i, j)] = a[(i, j)].scale(sc);
                    b[(i, j)] = b[(i, j)].scale(sc);
                }
                *row_exp = row_exp.saturating_add(shift);
                changed = true;
            }
        }

        // Column equilibration pass.
        for (j, col_exp) in col_scale_exp.iter_mut().enumerate() {
            let mut sum_exp: i64 = 0;
            let mut cnt: i64 = 0;
            let mut min_e = i32::MAX;
            let mut max_e = i32::MIN;
            for i in 0..n {
                let aa = a[(i, j)].abs().to_f64();
                if aa > 0.0 && aa.is_finite() {
                    let e = unbiased_exp2_f64(aa);
                    sum_exp += i64::from(e);
                    cnt += 1;
                    min_e = min_e.min(e);
                    max_e = max_e.max(e);
                }
                let ab = b[(i, j)].abs().to_f64();
                if ab > 0.0 && ab.is_finite() {
                    let e = unbiased_exp2_f64(ab);
                    sum_exp += i64::from(e);
                    cnt += 1;
                    min_e = min_e.min(e);
                    max_e = max_e.max(e);
                }
            }
            if cnt == 0 {
                continue;
            }
            let mean_e = ((sum_exp as f64) / (cnt as f64)).round() as i32;
            let lo = (-safe_lim - min_e).max(-step_lim);
            let hi = (safe_lim - max_e).min(step_lim);
            if lo > hi {
                continue;
            }
            let shift = (-mean_e).clamp(lo, hi);
            if shift != 0 {
                let sc = pow2_exact_real::<T::Real>(shift);
                for i in 0..n {
                    a[(i, j)] = a[(i, j)].scale(sc);
                    b[(i, j)] = b[(i, j)].scale(sc);
                }
                *col_exp = col_exp.saturating_add(shift);
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    Ok(PencilBalance {
        row_scale_exp,
        col_scale_exp,
        sweeps,
        _marker: core::marker::PhantomData,
    })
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
    pub fn compute_scratch_req(n: usize, _exec: Executor<'_>) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }
        StackReq::new_aligned::<T>(n, LANE_ALIGN)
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

    fn check_pencil(a: MatrixView<'_, T>, b: MatrixView<'_, T>) -> Result<(), SolveError> {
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

        let (mut work, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        // Stage 1: Reduce `(S, T)` to Hessenberg-Triangular form `(H, R)`.
        reduce_to_hessenberg_triangular(
            &mut self.s,
            &mut self.t,
            &mut self.q,
            &mut self.z,
            &mut work,
            exec,
        )?;

        // Stage 2 & 3: Implicit QZ iteration with zero-T_kk infinite-eigenvalue deflation.
        if is_real_field {
            qz_iterate_real(&mut self.s, &mut self.t, &mut self.q, &mut self.z, exec)?;
        } else {
            qz_iterate_complex(&mut self.s, &mut self.t, &mut self.q, &mut self.z, exec)?;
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

#[inline]
fn qz_to_complex<T: KernelScalar>(x: T) -> Complex<T::Real> {
    Complex::from_cartesian(x.real(), x.imag())
}

fn qz_normalize_complex_vec<R: KernelReal>(v: &mut [Complex<R>]) {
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

fn qz_2x2_nullvector<R: KernelReal>(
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
    qz_normalize_complex_vec(&mut v);
    v
}

/// Compute overflow- and underflow-safe normalized pencil coefficients `(c_s, c_t)` such that
/// `c_s * S_hat - c_t * T_hat` is proportional to `beta * S - alpha * T`, where
/// `S_hat = S / scale_s`, `T_hat = T / scale_t`, and `max(|c_s|, |c_t|) <= 1`.
///
/// Dividing `beta * scale_s * S_hat - alpha * scale_t * T_hat` by `scale_s * scale_t` gives
/// `(beta / scale_t) * S_hat - (alpha / scale_s) * T_hat`, where both quotients are `O(1)` even
/// when `scale_s / scale_t` spans the full IEEE-754 exponent range (e.g. `1e+300` vs `1e-300`).
fn qz_normalized_pencil_coeffs<R: KernelReal>(
    alpha: Complex<R>,
    beta_r: R,
    scale_s: R,
    scale_t: R,
) -> (Complex<R>, Complex<R>) {
    let cs_raw = if scale_s > R::ZERO && scale_t > R::ZERO {
        Complex::from_cartesian(KernelScalar::div_fast(beta_r, scale_t), R::ZERO)
    } else if scale_s > R::ZERO && beta_r > R::ZERO {
        Complex::ONE
    } else {
        Complex::ZERO
    };

    let ct_raw = if scale_t > R::ZERO && scale_s > R::ZERO {
        Complex::from_cartesian(
            KernelScalar::div_fast(alpha.re, scale_s),
            KernelScalar::div_fast(alpha.im, scale_s),
        )
    } else if scale_t > R::ZERO && alpha != Complex::ZERO {
        Complex::ONE
    } else {
        Complex::ZERO
    };

    let c_max = cs_raw.abs().max(ct_raw.abs());
    if c_max == R::ZERO || !c_max.is_finite() {
        (Complex::ZERO, Complex::ZERO)
    } else {
        (
            Complex::from_cartesian(KernelScalar::div_fast(cs_raw.re, c_max), R::ZERO),
            Complex::from_cartesian(
                KernelScalar::div_fast(ct_raw.re, c_max),
                KernelScalar::div_fast(ct_raw.im, c_max),
            ),
        )
    }
}

fn qz_right_eigenvectors<T: KernelScalar>(
    z: MatrixView<'_, T>,
    s: MatrixView<'_, T>,
    t: MatrixView<'_, T>,
    eigenvalues: &[(Complex<T::Real>, T::Real)],
    balance: Option<&PencilBalance<T::Real>>,
) -> Result<Mat<Complex<T::Real>>, SolveError> {
    let n = s.nrows();
    if n == 0 {
        return Ok(Mat::zeros(0, 0));
    }

    let blocks = schur_blocks(s);
    let scale_s = Mat::from_view(s).norm_max();
    let scale_t = Mat::from_view(t).norm_max();
    let s_hat = Mat::from_fn(n, n, |r, c| {
        if scale_s > T::Real::ZERO {
            let v = s[(r, c)];
            Complex::from_cartesian(
                KernelScalar::div_fast(v.real(), scale_s),
                KernelScalar::div_fast(v.imag(), scale_s),
            )
        } else {
            Complex::ZERO
        }
    });
    let t_hat = Mat::from_fn(n, n, |r, c| {
        if scale_t > T::Real::ZERO {
            let v = t[(r, c)];
            Complex::from_cartesian(
                KernelScalar::div_fast(v.real(), scale_t),
                KernelScalar::div_fast(v.imag(), scale_t),
            )
        } else {
            Complex::ZERO
        }
    });

    let overflow_cap = T::Real::MAX.sqrt();
    let inv_cap = KernelScalar::div_fast(T::Real::ONE, overflow_cap);
    let mut out = Mat::<Complex<T::Real>>::zeros(n, n);
    let mut y = vec![Complex::<T::Real>::ZERO; n];
    let mut col_vec = vec![Complex::<T::Real>::ZERO; n];

    for (b_idx, &(j, nb)) in blocks.iter().enumerate() {
        let (alpha, beta_r) = eigenvalues[j];
        let (cs, ct) = qz_normalized_pencil_coeffs(alpha, beta_r, scale_s, scale_t);
        let cs_abs = cs.abs();
        let ct_abs = ct.abs();
        let j_end = j + nb;
        y[..j_end].fill(Complex::ZERO);

        if nb == 1 {
            y[j] = Complex::ONE;
        } else {
            // Solve (cs * S_hat_jj - ct * T_hat_jj) [v0, v1] = 0
            let m00 = cs * s_hat[(j, j)] - ct * t_hat[(j, j)];
            let m01 = cs * s_hat[(j, j + 1)] - ct * t_hat[(j, j + 1)];
            let m10 = cs * s_hat[(j + 1, j)] - ct * t_hat[(j + 1, j)];
            let m11 = cs * s_hat[(j + 1, j + 1)] - ct * t_hat[(j + 1, j + 1)];
            let v2 = qz_2x2_nullvector(m00, m01, m10, m11);
            y[j] = v2[0];
            y[j + 1] = v2[1];
        }

        for &(k, nk) in blocks[..b_idx].iter().rev() {
            if nk == 1 {
                let mut rhs = Complex::<T::Real>::ZERO;
                for (m, &ym) in y.iter().enumerate().take(j_end).skip(k + 1) {
                    let c_km = cs * s_hat[(k, m)] - ct * t_hat[(k, m)];
                    rhs = Arithmetic::mul_add(-c_km, ym, rhs);
                }

                let local_k = cs_abs * s_hat[(k, k)].abs() + ct_abs * t_hat[(k, k)].abs();
                let smin = (T::Real::EPSILON * local_k).max(T::Real::MIN_POSITIVE);
                let mut diag = cs * s_hat[(k, k)] - ct * t_hat[(k, k)];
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
                    let c0 = cs * s_hat[(k, m)] - ct * t_hat[(k, m)];
                    let c1 = cs * s_hat[(k + 1, m)] - ct * t_hat[(k + 1, m)];
                    rhs[0] = Arithmetic::mul_add(-c0, ym, rhs[0]);
                    rhs[1] = Arithmetic::mul_add(-c1, ym, rhs[1]);
                }

                let s_blk = s_hat[(k, k)]
                    .abs()
                    .max(s_hat[(k, k + 1)].abs())
                    .max(s_hat[(k + 1, k)].abs())
                    .max(s_hat[(k + 1, k + 1)].abs());
                let t_blk = t_hat[(k, k)]
                    .abs()
                    .max(t_hat[(k, k + 1)].abs())
                    .max(t_hat[(k + 1, k)].abs())
                    .max(t_hat[(k + 1, k + 1)].abs());
                let smin = (T::Real::EPSILON * (cs_abs * s_blk + ct_abs * t_blk))
                    .max(T::Real::MIN_POSITIVE);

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
                    [
                        cs * s_hat[(k, k)] - ct * t_hat[(k, k)],
                        cs * s_hat[(k, k + 1)] - ct * t_hat[(k, k + 1)],
                    ],
                    [
                        cs * s_hat[(k + 1, k)] - ct * t_hat[(k + 1, k)],
                        cs * s_hat[(k + 1, k + 1)] - ct * t_hat[(k + 1, k + 1)],
                    ],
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

        // Back-transform v = D_c * Z * y and normalize.
        for (r, dst) in col_vec.iter_mut().enumerate().take(n) {
            let mut sum = Complex::<T::Real>::ZERO;
            for (m, &ym) in y.iter().enumerate().take(j_end) {
                sum = Arithmetic::mul_add(qz_to_complex(z[(r, m)]), ym, sum);
            }
            if let Some(bal) = balance {
                let dc = bal.col_scale(r);
                sum = Complex::from_cartesian(sum.re * dc, sum.im * dc);
            }
            *dst = sum;
        }
        qz_normalize_complex_vec(&mut col_vec);

        for (r, &val) in col_vec.iter().enumerate().take(n) {
            out[(r, j)] = val;
            if nb == 2 {
                out[(r, j + 1)] = val.conj();
            }
        }
    }

    Ok(out)
}

fn qz_left_eigenvectors<T: KernelScalar>(
    q: MatrixView<'_, T>,
    s: MatrixView<'_, T>,
    t: MatrixView<'_, T>,
    eigenvalues: &[(Complex<T::Real>, T::Real)],
    balance: Option<&PencilBalance<T::Real>>,
) -> Result<Mat<Complex<T::Real>>, SolveError> {
    let n = s.nrows();
    if n == 0 {
        return Ok(Mat::zeros(0, 0));
    }

    let blocks = schur_blocks(s);
    let scale_s = Mat::from_view(s).norm_max();
    let scale_t = Mat::from_view(t).norm_max();
    let s_hat = Mat::from_fn(n, n, |r, c| {
        if scale_s > T::Real::ZERO {
            let v = s[(r, c)];
            Complex::from_cartesian(
                KernelScalar::div_fast(v.real(), scale_s),
                KernelScalar::div_fast(v.imag(), scale_s),
            )
        } else {
            Complex::ZERO
        }
    });
    let t_hat = Mat::from_fn(n, n, |r, c| {
        if scale_t > T::Real::ZERO {
            let v = t[(r, c)];
            Complex::from_cartesian(
                KernelScalar::div_fast(v.real(), scale_t),
                KernelScalar::div_fast(v.imag(), scale_t),
            )
        } else {
            Complex::ZERO
        }
    });

    let overflow_cap = T::Real::MAX.sqrt();
    let inv_cap = KernelScalar::div_fast(T::Real::ONE, overflow_cap);
    let mut out = Mat::<Complex<T::Real>>::zeros(n, n);
    let mut w = vec![Complex::<T::Real>::ZERO; n];
    let mut col_vec = vec![Complex::<T::Real>::ZERO; n];

    for (b_idx, &(j, nb)) in blocks.iter().enumerate() {
        let (alpha, beta_r) = eigenvalues[j];
        let (cs, ct) = qz_normalized_pencil_coeffs(alpha, beta_r, scale_s, scale_t);
        let ct_c = ct.conj();
        let cs_abs = cs.abs();
        let ct_abs = ct.abs();
        w[j..n].fill(Complex::ZERO);

        if nb == 1 {
            w[j] = Complex::ONE;
        } else {
            // Solve (cs * S_hat_jj^H - conj(ct) * T_hat_jj^H) [w0, w1] = 0
            let m00 = cs * s_hat[(j, j)].conj() - ct_c * t_hat[(j, j)].conj();
            let m01 = cs * s_hat[(j + 1, j)].conj() - ct_c * t_hat[(j + 1, j)].conj();
            let m10 = cs * s_hat[(j, j + 1)].conj() - ct_c * t_hat[(j, j + 1)].conj();
            let m11 = cs * s_hat[(j + 1, j + 1)].conj() - ct_c * t_hat[(j + 1, j + 1)].conj();
            let w2 = qz_2x2_nullvector(m00, m01, m10, m11);
            w[j] = w2[0];
            w[j + 1] = w2[1];
        }

        for &(k, nk) in &blocks[b_idx + 1..] {
            if nk == 1 {
                let mut rhs = Complex::<T::Real>::ZERO;
                for (m, &wm) in w.iter().enumerate().take(k).skip(j) {
                    let c_mk = cs * s_hat[(m, k)].conj() - ct_c * t_hat[(m, k)].conj();
                    rhs = Arithmetic::mul_add(-c_mk, wm, rhs);
                }

                let local_k = cs_abs * s_hat[(k, k)].abs() + ct_abs * t_hat[(k, k)].abs();
                let smin = (T::Real::EPSILON * local_k).max(T::Real::MIN_POSITIVE);
                let mut diag = cs * s_hat[(k, k)].conj() - ct_c * t_hat[(k, k)].conj();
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
                    let c0 = cs * s_hat[(m, k)].conj() - ct_c * t_hat[(m, k)].conj();
                    let c1 = cs * s_hat[(m, k + 1)].conj() - ct_c * t_hat[(m, k + 1)].conj();
                    rhs[0] = Arithmetic::mul_add(-c0, wm, rhs[0]);
                    rhs[1] = Arithmetic::mul_add(-c1, wm, rhs[1]);
                }

                let s_blk = s_hat[(k, k)]
                    .abs()
                    .max(s_hat[(k, k + 1)].abs())
                    .max(s_hat[(k + 1, k)].abs())
                    .max(s_hat[(k + 1, k + 1)].abs());
                let t_blk = t_hat[(k, k)]
                    .abs()
                    .max(t_hat[(k, k + 1)].abs())
                    .max(t_hat[(k + 1, k)].abs())
                    .max(t_hat[(k + 1, k + 1)].abs());
                let smin = (T::Real::EPSILON * (cs_abs * s_blk + ct_abs * t_blk))
                    .max(T::Real::MIN_POSITIVE);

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
                    [
                        cs * s_hat[(k, k)].conj() - ct_c * t_hat[(k, k)].conj(),
                        cs * s_hat[(k + 1, k)].conj() - ct_c * t_hat[(k + 1, k)].conj(),
                    ],
                    [
                        cs * s_hat[(k, k + 1)].conj() - ct_c * t_hat[(k, k + 1)].conj(),
                        cs * s_hat[(k + 1, k + 1)].conj() - ct_c * t_hat[(k + 1, k + 1)].conj(),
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

        // Back-transform u = D_r * Q * w and normalize.
        for (r, dst) in col_vec.iter_mut().enumerate().take(n) {
            let mut sum = Complex::<T::Real>::ZERO;
            for (m, &wm) in w.iter().enumerate().take(n).skip(j) {
                sum = Arithmetic::mul_add(qz_to_complex(q[(r, m)]), wm, sum);
            }
            if let Some(bal) = balance {
                let dr = bal.row_scale(r);
                sum = Complex::from_cartesian(sum.re * dr, sum.im * dr);
            }
            *dst = sum;
        }
        qz_normalize_complex_vec(&mut col_vec);

        for (r, &val) in col_vec.iter().enumerate().take(n) {
            out[(r, j)] = val;
            if nb == 2 {
                out[(r, j + 1)] = val.conj();
            }
        }
    }

    Ok(out)
}

#[inline]
fn qz_scale_down<T: KernelScalar>(v: T, scale: T::Real) -> T {
    T::from_real_imag(
        KernelScalar::div_fast(v.real(), scale),
        KernelScalar::div_fast(v.imag(), scale),
    )
}

fn small_frob_2x2<T: KernelScalar>(m: [[T; 2]; 2]) -> T::Real {
    let mut scale = T::Real::ZERO;
    for row in &m {
        for &val in row {
            scale = scale.max(val.abs());
        }
    }

    if scale == T::Real::ZERO {
        return T::Real::ZERO;
    }

    let mut sum = T::Real::ZERO;
    for row in &m {
        for &val in row {
            let v = qz_scale_down(val, scale);
            sum += v.abs_sq();
        }
    }

    scale * sum.sqrt()
}

fn small_frob_rect<R: KernelReal>(
    m: &[[R; 4]; 4],
    rows: core::ops::Range<usize>,
    cols: core::ops::Range<usize>,
) -> R {
    let mut scale = R::ZERO;
    for row in &m[rows.clone()] {
        for &val in &row[cols.clone()] {
            scale = scale.max(val.abs());
        }
    }

    if scale == R::ZERO {
        return R::ZERO;
    }

    let mut sum = R::ZERO;
    for row in &m[rows] {
        for &val in &row[cols.clone()] {
            let v = KernelScalar::div_fast(val, scale);
            sum += v * v;
        }
    }

    scale * sum.sqrt()
}

fn frob_pair<T: KernelScalar>(a: &Mat<T>, b: &Mat<T>) -> T::Real {
    let nrows = a.nrows();
    let ncols = a.ncols();
    let mut scale = T::Real::ZERO;

    for i in 0..nrows {
        for j in 0..ncols {
            scale = scale.max(a[(i, j)].abs()).max(b[(i, j)].abs());
        }
    }

    if scale == T::Real::ZERO {
        return T::Real::ZERO;
    }

    let mut sum = T::Real::ZERO;
    for i in 0..nrows {
        for j in 0..ncols {
            let va = qz_scale_down(a[(i, j)], scale);
            let vb = qz_scale_down(b[(i, j)], scale);
            sum += va.abs_sq() + vb.abs_sq();
        }
    }

    scale * sum.sqrt()
}

/// Complete-pivoting `d × d` (`d <= D`) safeguarded linear solver (`DGETC2` + `DGESC2`)
/// solving `A x = scale * b` with `0 <= scale <= 1`, returning `(x, scale, exact_zero_pivot)`.
pub(crate) fn solve_small_complete_pivot_scaled<T: KernelScalar, const D: usize>(
    mut a: [[T; D]; D],
    mut b: [T; D],
    d: usize,
) -> ([T; D], T::Real, bool) {
    let eps = T::Real::EPSILON;
    let smlnum = KernelScalar::div_fast(T::Real::MIN_POSITIVE, eps);
    let big_cap = if T::Real::IS_F32 {
        T::Real::from_f64(1e6)
    } else {
        T::Real::from_f64(1e30)
    };
    let inv_big = KernelScalar::div_fast(T::Real::ONE, big_cap);
    let smin_safe = (smlnum * big_cap * T::Real::from_f64(1024.0)).max(smlnum);

    let mut col_perm = [0usize; D];
    for (idx, slot) in col_perm.iter_mut().enumerate().take(d) {
        *slot = idx;
    }

    let mut a_max = T::Real::ZERO;
    let mut b_max = T::Real::ZERO;
    for (r, row) in a.iter().enumerate().take(d) {
        b_max = b_max.max(b[r].abs());
        for &val in row.iter().take(d) {
            a_max = a_max.max(val.abs());
        }
    }

    if !a_max.is_finite() || !b_max.is_finite() {
        return ([T::ZERO; D], T::Real::ZERO, true);
    }

    if a_max == T::Real::ZERO {
        return ([T::ZERO; D], T::Real::ONE, true);
    }

    let mut scale = T::Real::ONE;
    if b_max > big_cap {
        let inv = KernelScalar::div_fast(T::Real::ONE, b_max);
        for val in b.iter_mut().take(d) {
            *val = val.scale(inv);
        }
        scale *= inv;
    }

    let mut exact_zero_pivot = false;

    for k in 0..d {
        let mut piv_r = k;
        let mut piv_c = k;
        let mut piv_max = T::Real::ZERO;

        for (r, row) in a.iter().enumerate().take(d).skip(k) {
            for (c, &val) in row.iter().enumerate().take(d).skip(k) {
                let mag = val.abs();
                if mag > piv_max {
                    piv_max = mag;
                    piv_r = r;
                    piv_c = c;
                }
            }
        }

        if !piv_max.is_finite() {
            return ([T::ZERO; D], T::Real::ZERO, true);
        }

        if piv_r != k {
            a.swap(k, piv_r);
            b.swap(k, piv_r);
        }
        if piv_c != k {
            for row in a.iter_mut().take(d) {
                row.swap(k, piv_c);
            }
            col_perm.swap(k, piv_c);
        }

        if piv_max == T::Real::ZERO {
            exact_zero_pivot = true;
            a[k][k] = T::from_real(smin_safe);
        } else if piv_max < smin_safe {
            let up = KernelScalar::div_fast(smin_safe, piv_max);
            let scaled_piv = a[k][k].scale(up);
            a[k][k] = if scaled_piv.is_finite() && scaled_piv.abs() >= smin_safe {
                scaled_piv
            } else {
                T::from_real(smin_safe)
            };
        }

        let diag = a[k][k];
        for r in (k + 1)..d {
            let factor = KernelScalar::div_fast(a[r][k], diag);
            a[r][k] = T::ZERO;
            for c in (k + 1)..d {
                a[r][c] = Arithmetic::mul_add(-factor, a[k][c], a[r][c]);
            }
            b[r] = Arithmetic::mul_add(-factor, b[k], b[r]);
        }

        let mut cur_b_max = T::Real::ZERO;
        for &val in b.iter().take(d) {
            cur_b_max = cur_b_max.max(val.abs());
        }
        if cur_b_max > big_cap {
            let inv = KernelScalar::div_fast(T::Real::ONE, cur_b_max);
            for val in b.iter_mut().take(d) {
                *val = val.scale(inv);
            }
            scale *= inv;
        }
    }

    if b_max == T::Real::ZERO {
        return ([T::ZERO; D], T::Real::ONE, exact_zero_pivot);
    }

    let mut y = [T::ZERO; D];
    for k in (0..d).rev() {
        let mut sum = b[k];
        for c in (k + 1)..d {
            sum = Arithmetic::mul_add(-a[k][c], y[c], sum);
        }

        let diag = a[k][k];
        let diag_abs = diag.abs();
        let sum_abs = sum.abs();
        if !sum_abs.is_finite() || !diag_abs.is_finite() {
            return ([T::ZERO; D], T::Real::ZERO, true);
        }

        if sum_abs * inv_big > diag_abs {
            let temp = KernelScalar::div_fast(diag_abs, sum_abs);
            if temp == T::Real::ZERO {
                return ([T::ZERO; D], T::Real::ZERO, exact_zero_pivot);
            }
            for val in y.iter_mut().take(d).skip(k + 1) {
                *val = val.scale(temp);
            }
            for val in b.iter_mut().take(k) {
                *val = val.scale(temp);
            }
            scale *= temp;
            sum = sum.scale(temp);
        }

        let yk = KernelScalar::div_fast(sum, diag);
        if !yk.is_finite() {
            return ([T::ZERO; D], T::Real::ZERO, true);
        }
        y[k] = yk;
    }

    let mut x = [T::ZERO; D];
    for k in 0..d {
        x[col_perm[k]] = y[k];
    }

    (x, scale, exact_zero_pivot)
}

/// Column-normalized, norm-pivoted Householder QR of an `m × p` (`m <= 4, p <= 2`) real matrix
/// returning an explicit orthogonal `m × m` matrix `U` whose first `p` columns span `col(W)`.
pub(crate) fn householder_qr_small_real<R: KernelReal>(
    mut w: [[R; 2]; 4],
    m: usize,
    p: usize,
) -> [[R; 4]; 4] {
    for c in 0..p {
        let mut col_max = R::ZERO;
        for row in w.iter().take(m) {
            col_max = col_max.max(row[c].abs());
        }
        if col_max > R::ZERO && col_max.is_finite() {
            for row in w.iter_mut().take(m) {
                row[c] = KernelScalar::div_fast(row[c], col_max);
            }
        }
    }

    if p == 2 {
        let mut n0 = R::ZERO;
        let mut n1 = R::ZERO;
        for row in w.iter().take(m) {
            n0 += row[0] * row[0];
            n1 += row[1] * row[1];
        }
        if n1 > n0 {
            for row in w.iter_mut().take(m) {
                row.swap(0, 1);
            }
        }
    }

    let mut u = [[R::ZERO; 4]; 4];
    for (i, row) in u.iter_mut().enumerate().take(m) {
        row[i] = R::ONE;
    }

    let two = R::from_f64(2.0);
    for col in 0..p {
        let mut norm_sq = R::ZERO;
        for row in w.iter().take(m).skip(col) {
            norm_sq += row[col] * row[col];
        }
        let norm = norm_sq.sqrt();
        if norm == R::ZERO || !norm.is_finite() {
            continue;
        }

        let sign = if w[col][col] >= R::ZERO {
            R::ONE
        } else {
            -R::ONE
        };
        let mut v = [R::ZERO; 4];
        v[col] = w[col][col] + sign * norm;
        let mut v_sq = v[col] * v[col];
        for (r, vr) in v.iter_mut().enumerate().take(m).skip(col + 1) {
            *vr = w[r][col];
            v_sq += *vr * *vr;
        }
        if v_sq == R::ZERO || !v_sq.is_finite() {
            continue;
        }

        let beta = KernelScalar::div_fast(two, v_sq);

        for c in col..p {
            let mut dot = R::ZERO;
            for r in col..m {
                dot += v[r] * w[r][c];
            }
            let s = beta * dot;
            for r in col..m {
                w[r][c] -= s * v[r];
            }
        }

        for row in u.iter_mut().take(m) {
            let mut dot = R::ZERO;
            for r in col..m {
                dot += row[r] * v[r];
            }
            let s = beta * dot;
            for r in col..m {
                row[r] -= s * v[r];
            }
        }
    }

    u
}

fn eval_1x1_candidate<T: KernelScalar>(
    s_loc: [[T; 2]; 2],
    t_loc: [[T; 2]; 2],
    gl: Givens<T>,
    gr: Givens<T>,
) -> (T::Real, T::Real) {
    let (sr00, _) = gr.apply_2_right(s_loc[0][0], s_loc[0][1]);
    let (sr10, _) = gr.apply_2_right(s_loc[1][0], s_loc[1][1]);
    let (_, s10_new) = gl.apply_2(sr00, sr10);

    let (tr00, _) = gr.apply_2_right(t_loc[0][0], t_loc[0][1]);
    let (tr10, _) = gr.apply_2_right(t_loc[1][0], t_loc[1][1]);
    let (_, t10_new) = gl.apply_2(tr00, tr10);

    (s10_new.abs(), t10_new.abs())
}

/// Swap two adjacent `1 × 1` generalized Schur blocks at `(j, j + 1)` (`DTGEX2` / `ZTGEX2`)
/// for both real and complex pencils, trying primal and dual Givens formulations and enforcing
/// LAPACK's weak backward-stability check.
fn swap_qz_1x1<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    j: usize,
) -> Result<(), SolveError> {
    let n = s.nrows();
    let s00 = s[(j, j)];
    let s01 = s[(j, j + 1)];
    let s11 = s[(j + 1, j + 1)];
    let t00 = t[(j, j)];
    let t01 = t[(j, j + 1)];
    let t11 = t[(j + 1, j + 1)];

    let s_loc = [[s00, s01], [T::ZERO, s11]];
    let t_loc = [[t00, t01], [T::ZERO, t11]];

    let s_frob = small_frob_2x2(s_loc);
    let t_frob = small_frob_2x2(t_loc);

    let eps = T::Real::EPSILON;
    let smlnum = KernelScalar::div_fast(T::Real::MIN_POSITIVE, eps);
    let twenty = T::Real::from_f64(20.0);
    let thresha = (twenty * eps * s_frob).max(smlnum);
    let threshb = (twenty * eps * t_frob).max(smlnum);

    let s_sc = s00.abs().max(s01.abs()).max(s11.abs());
    let t_sc = t00.abs().max(t01.abs()).max(t11.abs());

    let g_swap_l = Givens::<T>::from_real(T::Real::ZERO, T::Real::ONE);
    let g_swap_r = Givens::<T>::from_real(T::Real::ZERO, -T::Real::ONE);

    let mut chosen: Option<(Givens<T>, Givens<T>)> = None;

    if s_sc == T::Real::ZERO && t_sc == T::Real::ZERO {
        chosen = Some((Givens::IDENTITY, Givens::IDENTITY));
    } else if s_sc == T::Real::ZERO {
        let (gl, gr) = if t00 == T::ZERO && t11 != T::ZERO {
            let (v0, _) = g_swap_r.apply_2_right(t00, t01);
            let (v1, _) = g_swap_r.apply_2_right(T::ZERO, t11);
            let (gl_c, _) = Givens::lartg(v0, v1);
            (gl_c, g_swap_r)
        } else if t00 != T::ZERO && t11 == T::ZERO {
            let (_, r0) = g_swap_l.apply_2(t00, T::ZERO);
            let (_, r1) = g_swap_l.apply_2(t01, t11);
            let (gr_c, _) = Givens::lartg_eliminate_first_col(r0, r1);
            (g_swap_l, gr_c)
        } else {
            (Givens::IDENTITY, Givens::IDENTITY)
        };
        let (da, db) = eval_1x1_candidate(s_loc, t_loc, gl, gr);
        if da.is_finite() && db.is_finite() && da <= thresha && db <= threshb {
            chosen = Some((gl, gr));
        }
    } else if t_sc == T::Real::ZERO {
        let (gl, gr) = if s00 == T::ZERO && s11 != T::ZERO {
            let (v0, _) = g_swap_r.apply_2_right(s00, s01);
            let (v1, _) = g_swap_r.apply_2_right(T::ZERO, s11);
            let (gl_c, _) = Givens::lartg(v0, v1);
            (gl_c, g_swap_r)
        } else if s00 != T::ZERO && s11 == T::ZERO {
            let (_, r0) = g_swap_l.apply_2(s00, T::ZERO);
            let (_, r1) = g_swap_l.apply_2(s01, s11);
            let (gr_c, _) = Givens::lartg_eliminate_first_col(r0, r1);
            (g_swap_l, gr_c)
        } else {
            (Givens::IDENTITY, Givens::IDENTITY)
        };
        let (da, db) = eval_1x1_candidate(s_loc, t_loc, gl, gr);
        if da.is_finite() && db.is_finite() && da <= thresha && db <= threshb {
            chosen = Some((gl, gr));
        }
    } else {
        let sh00 = qz_scale_down(s00, s_sc);
        let sh01 = qz_scale_down(s01, s_sc);
        let sh11 = qz_scale_down(s11, s_sc);
        let th00 = qz_scale_down(t00, t_sc);
        let th01 = qz_scale_down(t01, t_sc);
        let th11 = qz_scale_down(t11, t_sc);

        let zero_0 = s00 == T::ZERO && t00 == T::ZERO;
        let zero_1 = s11 == T::ZERO && t11 == T::ZERO;

        if zero_0 && zero_1 {
            chosen = Some((Givens::IDENTITY, Givens::IDENTITY));
        } else if zero_0 {
            let (sa0, _) = g_swap_r.apply_2_right(sh00, sh01);
            let (sa1, _) = g_swap_r.apply_2_right(T::ZERO, sh11);
            let (ta0, _) = g_swap_r.apply_2_right(th00, th01);
            let (ta1, _) = g_swap_r.apply_2_right(T::ZERO, th11);
            let (gl_c, _) = if sa0.abs() + sa1.abs() >= ta0.abs() + ta1.abs() {
                Givens::lartg(sa0, sa1)
            } else {
                Givens::lartg(ta0, ta1)
            };
            let (da, db) = eval_1x1_candidate(s_loc, t_loc, gl_c, g_swap_r);
            if da.is_finite() && db.is_finite() && da <= thresha && db <= threshb {
                chosen = Some((gl_c, g_swap_r));
            }
        } else if zero_1 {
            let (_, sb0) = g_swap_l.apply_2(sh00, T::ZERO);
            let (_, sb1) = g_swap_l.apply_2(sh01, sh11);
            let (_, tb0) = g_swap_l.apply_2(th00, T::ZERO);
            let (_, tb1) = g_swap_l.apply_2(th01, th11);
            let (gr_c, _) = if sb0.abs() + sb1.abs() >= tb0.abs() + tb1.abs() {
                Givens::lartg_eliminate_first_col(sb0, sb1)
            } else {
                Givens::lartg_eliminate_first_col(tb0, tb1)
            };
            let (da, db) = eval_1x1_candidate(s_loc, t_loc, g_swap_l, gr_c);
            if da.is_finite() && db.is_finite() && da <= thresha && db <= threshb {
                chosen = Some((g_swap_l, gr_c));
            }
        } else {
            let p1 = sh11.abs().max(th11.abs());
            let st11 = qz_scale_down(sh11, p1);
            let tt11 = qz_scale_down(th11, p1);
            let f_p = KernelScalar::mul_fast(tt11, sh01) - KernelScalar::mul_fast(st11, th01);
            let g_p = KernelScalar::mul_fast(tt11, sh00) - KernelScalar::mul_fast(st11, th00);

            if g_p == T::ZERO {
                // Identical generalized eigenvalues: identity preserves the ordered pencil exactly.
                chosen = Some((Givens::IDENTITY, Givens::IDENTITY));
            } else {
                let mut best_score = T::Real::MAX;

                // Primal formulation: form right Givens Z from (s11, t11), then left Givens Q.
                let (gr_p, _) = Givens::lartg_eliminate_first_col(g_p, f_p);
                let (sa0, _) = gr_p.apply_2_right(sh00, sh01);
                let (sa1, _) = gr_p.apply_2_right(T::ZERO, sh11);
                let (ta0, _) = gr_p.apply_2_right(th00, th01);
                let (ta1, _) = gr_p.apply_2_right(T::ZERO, th11);
                let (gl_p, _) = if sa0.abs() + sa1.abs() >= ta0.abs() + ta1.abs() {
                    Givens::lartg(sa0, sa1)
                } else {
                    Givens::lartg(ta0, ta1)
                };
                let (da_p, db_p) = eval_1x1_candidate(s_loc, t_loc, gl_p, gr_p);
                if da_p.is_finite() && db_p.is_finite() && da_p <= thresha && db_p <= threshb {
                    let score = KernelScalar::div_fast(da_p, thresha)
                        .max(KernelScalar::div_fast(db_p, threshb));
                    best_score = score;
                    chosen = Some((gl_p, gr_p));
                }

                // Dual formulation: form left Givens Q from (s00, t00), then right Givens Z.
                let p0 = sh00.abs().max(th00.abs());
                let st00 = qz_scale_down(sh00, p0);
                let tt00 = qz_scale_down(th00, p0);
                let f_d = KernelScalar::mul_fast(tt00, sh01) - KernelScalar::mul_fast(st00, th01);
                let g_d = KernelScalar::mul_fast(tt00, sh11) - KernelScalar::mul_fast(st00, th11);
                if g_d != T::ZERO {
                    let (gl_d, _) = Givens::lartg(f_d, g_d);
                    let (_, sb0) = gl_d.apply_2(sh00, T::ZERO);
                    let (_, sb1) = gl_d.apply_2(sh01, sh11);
                    let (_, tb0) = gl_d.apply_2(th00, T::ZERO);
                    let (_, tb1) = gl_d.apply_2(th01, th11);
                    let (gr_d, _) = if sb0.abs() + sb1.abs() >= tb0.abs() + tb1.abs() {
                        Givens::lartg_eliminate_first_col(sb0, sb1)
                    } else {
                        Givens::lartg_eliminate_first_col(tb0, tb1)
                    };
                    let (da_d, db_d) = eval_1x1_candidate(s_loc, t_loc, gl_d, gr_d);
                    if da_d.is_finite() && db_d.is_finite() && da_d <= thresha && db_d <= threshb {
                        let score = KernelScalar::div_fast(da_d, thresha)
                            .max(KernelScalar::div_fast(db_d, threshb));
                        if score < best_score {
                            chosen = Some((gl_d, gr_d));
                        }
                    }
                }
            }
        }
    }

    let Some((gl, gr)) = chosen else {
        return Err(SolveError::ConvergenceFailure);
    };

    apply_left_qz_givens(s, t, q, j, j + 1, gl, j, j, n);
    apply_right_qz_givens(s, t, z, j, j + 1, gr, j + 2, j + 1, n);

    s[(j + 1, j)] = T::ZERO;
    t[(j + 1, j)] = T::ZERO;

    normalize_t_diag_phase(s, t, q, j, n);
    normalize_t_diag_phase(s, t, q, j + 1, n);

    s[(j, j)] = canonicalize_zero(s[(j, j)]);
    s[(j, j + 1)] = canonicalize_zero(s[(j, j + 1)]);
    s[(j + 1, j + 1)] = canonicalize_zero(s[(j + 1, j + 1)]);
    t[(j, j)] = canonicalize_zero(t[(j, j)]);
    t[(j, j + 1)] = canonicalize_zero(t[(j, j + 1)]);
    t[(j + 1, j + 1)] = canonicalize_zero(t[(j + 1, j + 1)]);

    Ok(())
}

type LocalQzPair4<R> = ([[R; 4]; 4], [[R; 4]; 4]);

/// Solve the local `(n1, n2)` real coupled Sylvester swap (`n1 + n2 in {3, 4}`) and verify
/// weak backward stability on the bottom-left `n1 × n2` subdiagonal block.
fn solve_qz_block_swap_local<R: KernelReal>(
    s_loc: [[R; 4]; 4],
    t_loc: [[R; 4]; 4],
    n1: usize,
    n2: usize,
    thresha: R,
    threshb: R,
) -> Option<LocalQzPair4<R>> {
    let m = n1 + n2;
    let k = n1 * n2;
    let d = 2 * k;
    let eps = R::EPSILON;

    let mut s_sc = R::ZERO;
    let mut t_sc = R::ZERO;
    for r in 0..m {
        for c in 0..m {
            s_sc = s_sc.max(s_loc[r][c].abs());
            t_sc = t_sc.max(t_loc[r][c].abs());
        }
    }

    let mut s_hat = [[R::ZERO; 4]; 4];
    let mut t_hat = [[R::ZERO; 4]; 4];
    for r in 0..m {
        for c in 0..m {
            if s_sc > R::ZERO {
                s_hat[r][c] = KernelScalar::div_fast(s_loc[r][c], s_sc);
            }
            if t_sc > R::ZERO {
                t_hat[r][c] = KernelScalar::div_fast(t_loc[r][c], t_sc);
            }
        }
    }

    let mut sys = [[R::ZERO; 8]; 8];
    let mut rhs = [R::ZERO; 8];

    for q_idx in 0..n2 {
        for p_idx in 0..n1 {
            let eq1 = q_idx * n1 + p_idx;
            let eq2 = k + eq1;

            rhs[eq1] = s_hat[p_idx][n1 + q_idx];
            rhs[eq2] = t_hat[p_idx][n1 + q_idx];

            for r in 0..n1 {
                sys[eq1][q_idx * n1 + r] += s_hat[p_idx][r];
                sys[eq2][q_idx * n1 + r] += t_hat[p_idx][r];
            }

            for s_i in 0..n2 {
                sys[eq1][k + s_i * n1 + p_idx] -= s_hat[n1 + s_i][n1 + q_idx];
                sys[eq2][k + s_i * n1 + p_idx] -= t_hat[n1 + s_i][n1 + q_idx];
            }
        }
    }

    let (sol, scale, exact_zero) = solve_small_complete_pivot_scaled::<R, 8>(sys, rhs, d);
    if !scale.is_finite() || scale == R::ZERO {
        return None;
    }

    let mut r_max = R::ZERO;
    let mut l_max = R::ZERO;
    let mut w_r = [[R::ZERO; 2]; 4];
    let mut w_l = [[R::ZERO; 2]; 4];

    for q_idx in 0..n2 {
        for p_idx in 0..n1 {
            let idx = q_idx * n1 + p_idx;
            let rv = sol[idx];
            let lv = sol[k + idx];
            w_r[p_idx][q_idx] = rv;
            w_l[p_idx][q_idx] = lv;
            r_max = r_max.max(rv.abs());
            l_max = l_max.max(lv.abs());
        }
        w_r[n1 + q_idx][q_idx] = -scale;
        w_l[n1 + q_idx][q_idx] = -scale;
    }

    // Guard against a defective (2, 2) system collapsing W_R / W_L into a non-swap identity basis.
    if n1 == 2 && n2 == 2 && (exact_zero || scale <= eps * r_max.max(l_max)) {
        return None;
    }

    let z_loc = householder_qr_small_real(w_r, m, n2);
    let q_loc = householder_qr_small_real(w_l, m, n2);

    // Evaluate S_hat_new = Q_loc^T S_hat Z_loc and T_hat_new = Q_loc^T T_hat Z_loc
    // in normalized coordinates so intermediate sums never overflow or underflow.
    let mut sz = [[R::ZERO; 4]; 4];
    let mut tz = [[R::ZERO; 4]; 4];
    for i in 0..m {
        for j in 0..m {
            let mut acc_s = R::ZERO;
            let mut acc_t = R::ZERO;
            for p in 0..m {
                acc_s += s_hat[i][p] * z_loc[p][j];
                acc_t += t_hat[i][p] * z_loc[p][j];
            }
            sz[i][j] = acc_s;
            tz[i][j] = acc_t;
        }
    }

    let mut s_new = [[R::ZERO; 4]; 4];
    let mut t_new = [[R::ZERO; 4]; 4];
    for i in 0..m {
        for j in 0..m {
            let mut acc_s = R::ZERO;
            let mut acc_t = R::ZERO;
            for p in 0..m {
                acc_s += q_loc[p][i] * sz[p][j];
                acc_t += q_loc[p][i] * tz[p][j];
            }
            s_new[i][j] = acc_s;
            t_new[i][j] = acc_t;
        }
    }

    let dnorma = small_frob_rect(&s_new, n2..m, 0..n2) * s_sc;
    let dnormb = small_frob_rect(&t_new, n2..m, 0..n2) * t_sc;
    if dnorma.is_finite() && dnormb.is_finite() && dnorma <= thresha && dnormb <= threshb {
        Some((q_loc, z_loc))
    } else {
        None
    }
}

/// Standardize a `1 × 1` or `2 × 2` real diagonal block at index `k` after a block swap,
/// ensuring upper-triangular `T` with non-negative diagonal and canonical real Schur `S`.
fn standardize_swapped_qz_block<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    k: usize,
    blk_size: usize,
) {
    let n = s.nrows();
    if blk_size == 1 {
        normalize_t_diag_phase(s, t, q, k, n);
        s[(k, k)] = canonicalize_zero(s[(k, k)]);
        t[(k, k)] = canonicalize_zero(t[(k, k)]);
        return;
    }

    if t[(k + 1, k)] != T::ZERO {
        let (gl, r) = Givens::lartg(t[(k, k)], t[(k + 1, k)]);
        apply_left_qz_givens(s, t, q, k, k + 1, gl, k, k, n);
        t[(k, k)] = r;
        t[(k + 1, k)] = T::ZERO;
    }

    let eps = T::Real::EPSILON;
    let t_blk_max = t[(k, k)]
        .abs()
        .max(t[(k, k + 1)].abs())
        .max(t[(k + 1, k + 1)].abs());
    let blk_small_num = KernelScalar::div_fast(T::Real::MIN_POSITIVE, eps).min(t_blk_max * eps);

    let _ = standardize_real_qz_2x2(s, t, q, z, k, n, blk_small_num);

    t[(k + 1, k)] = T::ZERO;
    normalize_t_diag_phase(s, t, q, k, n);
    normalize_t_diag_phase(s, t, q, k + 1, n);

    for r in k..=(k + 1) {
        for c in k..=(k + 1) {
            s[(r, c)] = canonicalize_zero(s[(r, c)]);
            t[(r, c)] = canonicalize_zero(t[(r, c)]);
        }
    }
}

/// Swap two adjacent real generalized Schur blocks `(n1, n2)` with `n1 + n2 in {3, 4}`
/// (Kågström–Poromaa / LAPACK `DTGEX2`).
fn swap_qz_block_real<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    j1: usize,
    n1: usize,
    n2: usize,
) -> Result<(), SolveError> {
    let n = s.nrows();
    let m = n1 + n2;

    let mut s_loc = [[T::Real::ZERO; 4]; 4];
    let mut t_loc = [[T::Real::ZERO; 4]; 4];
    for r in 0..m {
        for c in 0..m {
            s_loc[r][c] = s[(j1 + r, j1 + c)].real();
            t_loc[r][c] = t[(j1 + r, j1 + c)].real();
        }
    }

    let mut zero_coupling = true;
    for p in 0..n1 {
        for q_idx in 0..n2 {
            if s_loc[p][n1 + q_idx] != T::Real::ZERO || t_loc[p][n1 + q_idx] != T::Real::ZERO {
                zero_coupling = false;
                break;
            }
        }
    }

    let (q_loc, z_loc) = if zero_coupling {
        let mut perm = [[T::Real::ZERO; 4]; 4];
        for q_idx in 0..n2 {
            perm[n1 + q_idx][q_idx] = T::Real::ONE;
        }
        for p in 0..n1 {
            perm[p][n2 + p] = T::Real::ONE;
        }
        (perm, perm)
    } else {
        let eps = T::Real::EPSILON;
        let smlnum = KernelScalar::div_fast(T::Real::MIN_POSITIVE, eps);
        let twenty = T::Real::from_f64(20.0);
        let s_frob = small_frob_rect(&s_loc, 0..m, 0..m);
        let t_frob = small_frob_rect(&t_loc, 0..m, 0..m);
        let thresha = (twenty * eps * s_frob).max(smlnum);
        let threshb = (twenty * eps * t_frob).max(smlnum);

        if let Some(pair) = solve_qz_block_swap_local(s_loc, t_loc, n1, n2, thresha, threshb) {
            pair
        } else {
            // Dual fallback via reverse-transposed pencil (J S_loc^T J, J T_loc^T J).
            let mut s_rev = [[T::Real::ZERO; 4]; 4];
            let mut t_rev = [[T::Real::ZERO; 4]; 4];
            for r in 0..m {
                for c in 0..m {
                    s_rev[r][c] = s_loc[m - 1 - c][m - 1 - r];
                    t_rev[r][c] = t_loc[m - 1 - c][m - 1 - r];
                }
            }

            let Some((q_rev, z_rev)) =
                solve_qz_block_swap_local(s_rev, t_rev, n2, n1, thresha, threshb)
            else {
                return Err(SolveError::ConvergenceFailure);
            };

            let mut q_dual = [[T::Real::ZERO; 4]; 4];
            let mut z_dual = [[T::Real::ZERO; 4]; 4];
            for r in 0..m {
                for c in 0..m {
                    q_dual[r][c] = z_rev[m - 1 - r][m - 1 - c];
                    z_dual[r][c] = q_rev[m - 1 - r][m - 1 - c];
                }
            }
            (q_dual, z_dual)
        }
    };

    // Apply Q_loc^T from the left to rows j1..j1+m of S and T (cols j1..n).
    for c in j1..n {
        let mut tmp_s = [T::ZERO; 4];
        let mut tmp_t = [T::ZERO; 4];
        for i in 0..m {
            let mut acc_s = T::ZERO;
            let mut acc_t = T::ZERO;
            for (p, q_row) in q_loc.iter().enumerate().take(m) {
                let q_pi = T::from_real(q_row[i]);
                acc_s = Arithmetic::mul_add(q_pi, s[(j1 + p, c)], acc_s);
                acc_t = Arithmetic::mul_add(q_pi, t[(j1 + p, c)], acc_t);
            }
            tmp_s[i] = acc_s;
            tmp_t[i] = acc_t;
        }
        for i in 0..m {
            s[(j1 + i, c)] = tmp_s[i];
            t[(j1 + i, c)] = tmp_t[i];
        }
    }

    // Apply Q_loc from the right to cols j1..j1+m of Q (rows 0..n).
    for r in 0..n {
        let mut tmp_q = [T::ZERO; 4];
        for (j, dst) in tmp_q.iter_mut().enumerate().take(m) {
            let mut acc = T::ZERO;
            for (p, q_row) in q_loc.iter().enumerate().take(m) {
                acc = Arithmetic::mul_add(q[(r, j1 + p)], T::from_real(q_row[j]), acc);
            }
            *dst = acc;
        }
        for (j, &val) in tmp_q.iter().enumerate().take(m) {
            q[(r, j1 + j)] = val;
        }
    }

    // Apply Z_loc from the right to cols j1..j1+m of S and T (rows 0..j1+m).
    for r in 0..(j1 + m) {
        let mut tmp_s = [T::ZERO; 4];
        let mut tmp_t = [T::ZERO; 4];
        for j in 0..m {
            let mut acc_s = T::ZERO;
            let mut acc_t = T::ZERO;
            for (p, z_row) in z_loc.iter().enumerate().take(m) {
                let z_pj = T::from_real(z_row[j]);
                acc_s = Arithmetic::mul_add(s[(r, j1 + p)], z_pj, acc_s);
                acc_t = Arithmetic::mul_add(t[(r, j1 + p)], z_pj, acc_t);
            }
            tmp_s[j] = acc_s;
            tmp_t[j] = acc_t;
        }
        for j in 0..m {
            s[(r, j1 + j)] = tmp_s[j];
            t[(r, j1 + j)] = tmp_t[j];
        }
    }

    // Apply Z_loc from the right to cols j1..j1+m of Z (rows 0..n).
    for r in 0..n {
        let mut tmp_z = [T::ZERO; 4];
        for (j, dst) in tmp_z.iter_mut().enumerate().take(m) {
            let mut acc = T::ZERO;
            for (p, z_row) in z_loc.iter().enumerate().take(m) {
                acc = Arithmetic::mul_add(z[(r, j1 + p)], T::from_real(z_row[j]), acc);
            }
            *dst = acc;
        }
        for (j, &val) in tmp_z.iter().enumerate().take(m) {
            z[(r, j1 + j)] = val;
        }
    }

    // Zero verified subdiagonal block below the moved leading block.
    for r in n2..m {
        for c in 0..n2 {
            s[(j1 + r, j1 + c)] = T::ZERO;
            t[(j1 + r, j1 + c)] = T::ZERO;
        }
    }

    standardize_swapped_qz_block(s, t, q, z, j1, n2);
    standardize_swapped_qz_block(s, t, q, z, j1 + n2, n1);

    Ok(())
}

fn swap_adjacent_qz_blocks<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    j1: usize,
    n1: usize,
    n2: usize,
) -> Result<(), SolveError> {
    if n1 == 1 && n2 == 1 {
        swap_qz_1x1(s, t, q, z, j1)
    } else {
        swap_qz_block_real(s, t, q, z, j1, n1, n2)
    }
}

fn reorder_qz_in_place<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    eigenvalues: &[(Complex<T::Real>, T::Real)],
    select: &mut impl FnMut(Complex<T::Real>, T::Real) -> bool,
) -> Result<usize, SolveError> {
    let n = s.nrows();
    if n == 0 {
        return Ok(0);
    }

    let initial_blocks = schur_blocks(s.view());

    let mut blocks: Vec<(usize, usize, bool)> = initial_blocks
        .into_iter()
        .map(|(start, sz)| {
            let sel = if sz == 2 {
                let (a0, b0) = eigenvalues[start];
                let (a1, b1) = eigenvalues[start + 1];
                let s0 = select(a0, b0);
                let s1 = select(a1, b1);
                s0 || s1
            } else {
                let (a0, b0) = eigenvalues[start];
                select(a0, b0)
            };
            (start, sz, sel)
        })
        .collect();

    let mut target_block = 0usize;
    let mut selected_dim = 0usize;

    while let Some(b) = (target_block..blocks.len()).find(|&idx| blocks[idx].2) {
        let mut cur = b;
        while cur > target_block {
            let prev = cur - 1;
            let j1 = blocks[prev].0;
            let n1 = blocks[prev].1;
            let n2 = blocks[cur].1;

            swap_adjacent_qz_blocks(s, t, q, z, j1, n1, n2)?;

            let prev_sel = blocks[prev].2;
            let cur_sel = blocks[cur].2;
            blocks[prev] = (j1, n2, cur_sel);
            blocks[cur] = (j1 + n2, n1, prev_sel);

            // Reflect any real 2×2 block that split into two 1×1 blocks during standardization.
            // Update `cur` (higher index) before `prev` so indices remain valid.
            if T::IS_REAL && n1 == 2 && s[(j1 + n2 + 1, j1 + n2)] == T::ZERO {
                blocks[cur] = (j1 + n2, 1, prev_sel);
                blocks.insert(cur + 1, (j1 + n2 + 1, 1, prev_sel));
            }
            if T::IS_REAL && n2 == 2 && s[(j1 + 1, j1)] == T::ZERO {
                blocks[prev] = (j1, 1, cur_sel);
                blocks.insert(prev + 1, (j1 + 1, 1, cur_sel));
            }

            cur = prev;
        }

        selected_dim += blocks[target_block].1;
        target_block += 1;
    }

    Ok(selected_dim)
}

/// Forward block-triangular generalized Sylvester solve (`TGSYL`, NoTrans):
/// `S₁₁ R − L S₂₂ = scale · E`, `T₁₁ R − L T₂₂ = scale · F` (scaled by `pencil_scale`),
/// overwriting `(x_e, x_f)` in place with `(R, L)`.
fn tgsyl_notrans<T: KernelScalar>(
    qz: &GeneralizedSchur<T>,
    m: usize,
    blocks1: &[(usize, usize)],
    blocks2: &[(usize, usize)],
    pencil_scale: T::Real,
    x_e: &mut Mat<T>,
    x_f: &mut Mat<T>,
) -> (T::Real, bool) {
    let n1 = x_e.nrows();
    let n2 = x_e.ncols();
    let big_cap = if T::Real::IS_F32 {
        T::Real::from_f64(1e6)
    } else {
        T::Real::from_f64(1e30)
    };
    let mut global_scale = T::Real::ONE;

    for &(l, nb) in blocks2 {
        for &(k, na) in blocks1.iter().rev() {
            let nab = na * nb;
            let d = 2 * nab;
            let mut sys = [[T::ZERO; 8]; 8];
            let mut rhs = [T::ZERO; 8];

            for q in 0..nb {
                for p in 0..na {
                    let eq1 = q * na + p;
                    let eq2 = nab + eq1;

                    let mut ve = x_e[(k + p, l + q)];
                    let mut vf = x_f[(k + p, l + q)];

                    for i in (k + na)..n1 {
                        let s_ki = qz_scale_down(qz.s[(k + p, i)], pencil_scale);
                        let t_ki = qz_scale_down(qz.t[(k + p, i)], pencil_scale);
                        let r_iq = x_e[(i, l + q)];
                        ve = Arithmetic::mul_add(-s_ki, r_iq, ve);
                        vf = Arithmetic::mul_add(-t_ki, r_iq, vf);
                    }

                    for j in 0..l {
                        let s_jl = qz_scale_down(qz.s[(m + j, m + l + q)], pencil_scale);
                        let t_jl = qz_scale_down(qz.t[(m + j, m + l + q)], pencil_scale);
                        let l_pj = x_f[(k + p, j)];
                        ve = Arithmetic::mul_add(l_pj, s_jl, ve);
                        vf = Arithmetic::mul_add(l_pj, t_jl, vf);
                    }

                    rhs[eq1] = ve;
                    rhs[eq2] = vf;

                    for r in 0..na {
                        sys[eq1][q * na + r] += qz_scale_down(qz.s[(k + p, k + r)], pencil_scale);
                        sys[eq2][q * na + r] += qz_scale_down(qz.t[(k + p, k + r)], pencil_scale);
                    }

                    for s_i in 0..nb {
                        sys[eq1][nab + s_i * na + p] -=
                            qz_scale_down(qz.s[(m + l + s_i, m + l + q)], pencil_scale);
                        sys[eq2][nab + s_i * na + p] -=
                            qz_scale_down(qz.t[(m + l + s_i, m + l + q)], pencil_scale);
                    }
                }
            }

            let (sol, local_scale, exact_zero) =
                solve_small_complete_pivot_scaled::<T, 8>(sys, rhs, d);
            if exact_zero {
                return (T::Real::ZERO, true);
            }

            if local_scale != T::Real::ONE {
                global_scale *= local_scale;
                for r in 0..n1 {
                    for c in 0..n2 {
                        x_e[(r, c)] = x_e[(r, c)].scale(local_scale);
                        x_f[(r, c)] = x_f[(r, c)].scale(local_scale);
                    }
                }
            }

            let mut blk_max = T::Real::ZERO;
            for q in 0..nb {
                for p in 0..na {
                    let idx = q * na + p;
                    let r_val = sol[idx];
                    let l_val = sol[nab + idx];
                    x_e[(k + p, l + q)] = r_val;
                    x_f[(k + p, l + q)] = l_val;
                    blk_max = blk_max.max(r_val.abs()).max(l_val.abs());
                }
            }

            if blk_max > big_cap {
                let inv = KernelScalar::div_fast(T::Real::ONE, blk_max);
                global_scale *= inv;
                for r in 0..n1 {
                    for c in 0..n2 {
                        x_e[(r, c)] = x_e[(r, c)].scale(inv);
                        x_f[(r, c)] = x_f[(r, c)].scale(inv);
                    }
                }
            }
        }
    }

    (global_scale, false)
}

/// Adjoint block-triangular generalized Sylvester solve (`TGSYL`, ConjTrans):
/// `S₁₁ᴴ U + T₁₁ᴴ V = scale · G`, `−U S₂₂ᴴ − V T₂₂ᴴ = scale · H` (scaled by `pencil_scale`),
/// overwriting `(x_g, x_h)` in place with `(U, V)`.
fn tgsyl_adjoint<T: KernelScalar>(
    qz: &GeneralizedSchur<T>,
    m: usize,
    blocks1: &[(usize, usize)],
    blocks2: &[(usize, usize)],
    pencil_scale: T::Real,
    x_g: &mut Mat<T>,
    x_h: &mut Mat<T>,
) -> (T::Real, bool) {
    let n1 = x_g.nrows();
    let n2 = x_g.ncols();
    let big_cap = if T::Real::IS_F32 {
        T::Real::from_f64(1e6)
    } else {
        T::Real::from_f64(1e30)
    };
    let mut global_scale = T::Real::ONE;

    for &(l, nb) in blocks2.iter().rev() {
        for &(k, na) in blocks1 {
            let nab = na * nb;
            let d = 2 * nab;
            let mut sys = [[T::ZERO; 8]; 8];
            let mut rhs = [T::ZERO; 8];

            for q in 0..nb {
                for p in 0..na {
                    let eq1 = q * na + p;
                    let eq2 = nab + eq1;

                    let mut vg = x_g[(k + p, l + q)];
                    let mut vh = x_h[(k + p, l + q)];

                    for i in 0..k {
                        let s_ik_h = qz_scale_down(qz.s[(i, k + p)], pencil_scale).conj();
                        let t_ik_h = qz_scale_down(qz.t[(i, k + p)], pencil_scale).conj();
                        vg = Arithmetic::mul_add(-s_ik_h, x_g[(i, l + q)], vg);
                        vg = Arithmetic::mul_add(-t_ik_h, x_h[(i, l + q)], vg);
                    }

                    for j in (l + nb)..n2 {
                        let s_lj_h = qz_scale_down(qz.s[(m + l + q, m + j)], pencil_scale).conj();
                        let t_lj_h = qz_scale_down(qz.t[(m + l + q, m + j)], pencil_scale).conj();
                        vh = Arithmetic::mul_add(x_g[(k + p, j)], s_lj_h, vh);
                        vh = Arithmetic::mul_add(x_h[(k + p, j)], t_lj_h, vh);
                    }

                    rhs[eq1] = vg;
                    rhs[eq2] = vh;

                    for r in 0..na {
                        sys[eq1][q * na + r] +=
                            qz_scale_down(qz.s[(k + r, k + p)], pencil_scale).conj();
                        sys[eq1][nab + q * na + r] +=
                            qz_scale_down(qz.t[(k + r, k + p)], pencil_scale).conj();
                    }

                    for s_i in 0..nb {
                        sys[eq2][s_i * na + p] -=
                            qz_scale_down(qz.s[(m + l + q, m + l + s_i)], pencil_scale).conj();
                        sys[eq2][nab + s_i * na + p] -=
                            qz_scale_down(qz.t[(m + l + q, m + l + s_i)], pencil_scale).conj();
                    }
                }
            }

            let (sol, local_scale, exact_zero) =
                solve_small_complete_pivot_scaled::<T, 8>(sys, rhs, d);
            if exact_zero {
                return (T::Real::ZERO, true);
            }

            if local_scale != T::Real::ONE {
                global_scale *= local_scale;
                for r in 0..n1 {
                    for c in 0..n2 {
                        x_g[(r, c)] = x_g[(r, c)].scale(local_scale);
                        x_h[(r, c)] = x_h[(r, c)].scale(local_scale);
                    }
                }
            }

            let mut blk_max = T::Real::ZERO;
            for q in 0..nb {
                for p in 0..na {
                    let idx = q * na + p;
                    let u_val = sol[idx];
                    let v_val = sol[nab + idx];
                    x_g[(k + p, l + q)] = u_val;
                    x_h[(k + p, l + q)] = v_val;
                    blk_max = blk_max.max(u_val.abs()).max(v_val.abs());
                }
            }

            if blk_max > big_cap {
                let inv = KernelScalar::div_fast(T::Real::ONE, blk_max);
                global_scale *= inv;
                for r in 0..n1 {
                    for c in 0..n2 {
                        x_g[(r, c)] = x_g[(r, c)].scale(inv);
                        x_h[(r, c)] = x_h[(r, c)].scale(inv);
                    }
                }
            }
        }
    }

    (global_scale, false)
}

fn qz_deflating_subspace_sep<T: KernelScalar>(qz: &GeneralizedSchur<T>, m: usize) -> T::Real {
    let n = qz.s.nrows();
    let n1 = m;
    let n2 = n - m;

    // Common scale across (S11, T11) and (S22, T22) so Dif scales linearly without overflow.
    let mut pencil_scale = T::Real::ZERO;
    for i in 0..n1 {
        for j in 0..n1 {
            pencil_scale = pencil_scale.max(qz.s[(i, j)].abs()).max(qz.t[(i, j)].abs());
        }
    }
    for i in m..n {
        for j in m..n {
            pencil_scale = pencil_scale.max(qz.s[(i, j)].abs()).max(qz.t[(i, j)].abs());
        }
    }

    if pencil_scale == T::Real::ZERO || !pencil_scale.is_finite() {
        return T::Real::ZERO;
    }

    // Exact closed-form smallest singular value for the 1 × 1 vs 1 × 1 (2 × 2 Kronecker) case.
    if n1 == 1 && n2 == 1 {
        let s11 = qz_scale_down(qz.s[(0, 0)], pencil_scale);
        let s22 = qz_scale_down(qz.s[(1, 1)], pencil_scale);
        let t11 = qz_scale_down(qz.t[(0, 0)], pencil_scale);
        let t22 = qz_scale_down(qz.t[(1, 1)], pencil_scale);

        let frob2 = s11.abs_sq() + s22.abs_sq() + t11.abs_sq() + t22.abs_sq();
        if frob2 == T::Real::ZERO {
            return T::Real::ZERO;
        }

        let det = KernelScalar::mul_fast(s11, -t22) - KernelScalar::mul_fast(-s22, t11);
        let det_abs = det.abs();
        let four = T::Real::from_f64(4.0);
        let half = T::Real::from_f64(0.5);
        let disc = (frob2 * frob2 - four * det_abs * det_abs)
            .max(T::Real::ZERO)
            .sqrt();
        let smax = ((frob2 + disc) * half).sqrt();
        if smax == T::Real::ZERO {
            return T::Real::ZERO;
        }

        return KernelScalar::div_fast(det_abs, smax) * pencil_scale;
    }

    let all_blocks = schur_blocks(qz.s.view());
    let mut blocks1 = Vec::new();
    let mut blocks2 = Vec::new();
    for (start, sz) in all_blocks {
        if start < m {
            blocks1.push((start, sz));
        } else {
            blocks2.push((start - m, sz));
        }
    }

    let mut best_est = T::Real::MAX;
    let mut x_e = Mat::<T>::zeros(n1, n2);
    let mut x_f = Mat::<T>::zeros(n1, n2);
    let conv_tol = T::Real::from_f64(1e-4);

    for trial in 0..2usize {
        for i in 0..n1 {
            for j in 0..n2 {
                let (re_e, im_e, re_f, im_f) = if trial == 0 {
                    let a = ((3 * i + 7 * j + 1) % 11 + 1) as f64;
                    let b = ((5 * i + 11 * j + 2) % 13 + 1) as f64;
                    let sgn = if (i + j).is_multiple_of(2) { 1.0 } else { -1.0 };
                    (sgn * a, 0.37 * b, -sgn * b, 0.53 * a)
                } else {
                    let a = ((7 * i + 3 * j + 2) % 13 + 1) as f64;
                    let b = ((11 * i + 5 * j + 1) % 11 + 1) as f64;
                    let sgn = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
                    (sgn * a, -0.41 * b, sgn * b, 0.61 * a)
                };
                x_e[(i, j)] = T::from_real_imag(T::Real::from_f64(re_e), T::Real::from_f64(im_e));
                x_f[(i, j)] = T::from_real_imag(T::Real::from_f64(re_f), T::Real::from_f64(im_f));
            }
        }

        let init_norm = frob_pair(&x_e, &x_f);
        if init_norm == T::Real::ZERO {
            continue;
        }
        for i in 0..n1 {
            for j in 0..n2 {
                x_e[(i, j)] = qz_scale_down(x_e[(i, j)], init_norm);
                x_f[(i, j)] = qz_scale_down(x_f[(i, j)], init_norm);
            }
        }

        let mut prev_est = T::Real::MAX;
        let max_iters = if trial == 0 { 10 } else { 6 };

        for iter in 0..max_iters {
            let (scale1, exact_zero1) =
                tgsyl_notrans(qz, m, &blocks1, &blocks2, pencil_scale, &mut x_e, &mut x_f);
            if exact_zero1 || scale1 == T::Real::ZERO {
                return T::Real::ZERO;
            }

            let norm1 = frob_pair(&x_e, &x_f);
            if norm1 == T::Real::ZERO || !norm1.is_finite() {
                break;
            }

            let est1 = KernelScalar::div_fast(scale1, norm1);
            if est1 < best_est {
                best_est = est1;
            }

            for i in 0..n1 {
                for j in 0..n2 {
                    x_e[(i, j)] = qz_scale_down(x_e[(i, j)], norm1);
                    x_f[(i, j)] = qz_scale_down(x_f[(i, j)], norm1);
                }
            }

            let (scale2, exact_zero2) =
                tgsyl_adjoint(qz, m, &blocks1, &blocks2, pencil_scale, &mut x_e, &mut x_f);
            if exact_zero2 || scale2 == T::Real::ZERO {
                return T::Real::ZERO;
            }

            let norm2 = frob_pair(&x_e, &x_f);
            if norm2 == T::Real::ZERO || !norm2.is_finite() {
                break;
            }

            let est2 = KernelScalar::div_fast(scale2, norm2);
            if est2 < best_est {
                best_est = est2;
            }

            for i in 0..n1 {
                for j in 0..n2 {
                    x_e[(i, j)] = qz_scale_down(x_e[(i, j)], norm2);
                    x_f[(i, j)] = qz_scale_down(x_f[(i, j)], norm2);
                }
            }

            let cur_est = est1.min(est2);
            if iter >= 2 && (prev_est - cur_est).abs() <= conv_tol * cur_est {
                break;
            }
            prev_est = cur_est;
        }
    }

    if !best_est.is_finite() {
        T::Real::ZERO
    } else {
        best_est * pencil_scale
    }
}

/// Simultaneous reduction of `(S, T)` to `(H, R)` (`S` upper Hessenberg, `T` upper triangular)
/// maintaining `Q * S * Z^H = A_0` and `Q * T * Z^H = B_0`.
fn reduce_to_hessenberg_triangular<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    work: &mut [T],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = s.nrows();

    // 1. Householder QR on `T` from the left, applying `H_k` to `S` and `H_k^H` on the right of `Q`.
    for k in 0..n {
        exec.check_cancelled()?;
        let tau = householder_column(t.view_mut(), k, k)?;
        if tau != T::ZERO {
            if k + 1 < n {
                let (t_left, t_right) = t.view_mut().split_at_columns(k + 1)?;
                let v_tail = t_left.as_view().slice((k + 1)..n, k..(k + 1))?.column(0)?;
                let dst_t = t_right.into_slice(k..n, 0..(n - k - 1))?;
                apply_householder_left(v_tail, tau, dst_t, &mut work[..(n - k - 1)])?;
            }
            {
                let v_tail = t.view().slice((k + 1)..n, k..(k + 1))?.column(0)?;
                let dst_s = s.view_mut().into_slice(k..n, 0..n)?;
                apply_householder_left(v_tail, tau, dst_s, &mut work[..n])?;
                let dst_q = q.view_mut().into_slice(0..n, k..n)?;
                apply_householder_right(v_tail, tau.conj(), dst_q)?;
            }
        }
        for r in (k + 1)..n {
            t[(r, k)] = T::ZERO;
        }
    }

    for k in 0..n {
        normalize_t_diag_phase(s, t, q, k, n);
    }

    // 2. Givens elimination reducing `S` to upper Hessenberg while preserving upper-triangular `T`.
    for j in 0..n.saturating_sub(2) {
        exec.check_cancelled()?;
        for i in ((j + 2)..n).rev() {
            let x = s[(i - 1, j)];
            let y = s[(i, j)];
            if y == T::ZERO {
                continue;
            }
            let (gl, rl) = Givens::lartg(x, y);
            apply_left_qz_givens(s, t, q, i - 1, i, gl, j, i - 1, n);
            s[(i - 1, j)] = rl;
            s[(i, j)] = T::ZERO;

            let tx = t[(i, i - 1)];
            if tx != T::ZERO {
                let ty = t[(i, i)];
                let (gr, rr) = Givens::lartg_eliminate_first_col(tx, ty);
                apply_right_qz_givens(s, t, z, i - 1, i, gr, n, i, n);
                t[(i, i - 1)] = T::ZERO;
                t[(i, i)] = rr;
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_left_qz_givens<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    r1: usize,
    r2: usize,
    gl: Givens<T>,
    s_col_start: usize,
    t_col_start: usize,
    n: usize,
) {
    if gl.is_identity() {
        return;
    }
    gl.apply_rows(s.view_mut(), r1, r2, s_col_start..n);
    gl.apply_rows(t.view_mut(), r1, r2, t_col_start..n);
    gl.adjoint().apply_cols(q.view_mut(), r1, r2, 0..n);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_right_qz_givens<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    z: &mut Mat<T>,
    c1: usize,
    c2: usize,
    gr: Givens<T>,
    s_row_end: usize,
    t_row_end: usize,
    n: usize,
) {
    if gr.is_identity() {
        return;
    }
    gr.apply_cols(s.view_mut(), c1, c2, 0..s_row_end);
    gr.apply_cols(t.view_mut(), c1, c2, 0..(t_row_end + 1));
    gr.apply_cols(z.view_mut(), c1, c2, 0..n);
}

/// Rotate row `k` via diagonal unitary phase on `Q` so `T[(k, k)]` becomes real and non-negative.
#[inline]
fn normalize_t_diag_phase<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    k: usize,
    n: usize,
) {
    let tkk = t[(k, k)];
    let abs_t = tkk.abs();
    if abs_t == T::Real::ZERO {
        t[(k, k)] = T::ZERO;
        return;
    }
    if tkk.imag() == T::Real::ZERO && tkk.real() >= T::Real::ZERO {
        return;
    }
    let phi = if abs_t.is_subnormal() {
        Givens::lartg(T::ZERO, tkk).0.s.conj()
    } else {
        KernelScalar::div_fast(tkk, T::from_real(abs_t))
    };
    let phi_conj = phi.conj();
    t[(k, k)] = T::from_real(abs_t);
    for col in (k + 1)..n {
        t[(k, col)] = KernelScalar::mul_fast(phi_conj, t[(k, col)]);
    }
    for col in 0..n {
        s[(k, col)] = KernelScalar::mul_fast(phi_conj, s[(k, col)]);
    }
    for row in 0..n {
        q[(row, k)] = KernelScalar::mul_fast(q[(row, k)], phi);
    }
}

/// Chase a zero diagonal entry `T[k, k] == 0` (`l <= k <= iu`) down to `(iu, iu)` and deflate
/// `S[iu, iu - 1] = 0` without dividing by zero (Moler–Stewart infinite-eigenvalue deflation).
fn deflate_zero_t_diagonal<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    l: usize,
    k: usize,
    iu: usize,
) {
    let n = s.nrows();
    t[(k, k)] = T::ZERO;
    for j in k..iu {
        let t_top = t[(j, j + 1)];
        let t_bot = t[(j + 1, j + 1)];
        if t_bot != T::ZERO {
            let (gl, rl) = Givens::lartg(t_top, t_bot);
            let s_start = j.saturating_sub(1);
            apply_left_qz_givens(s, t, q, j, j + 1, gl, s_start, j + 1, n);
            t[(j, j + 1)] = rl;
            t[(j + 1, j + 1)] = T::ZERO;
        }
        if j > l {
            let bulge = s[(j + 1, j - 1)];
            if bulge != T::ZERO {
                let target = s[(j + 1, j)];
                let (gr, rr) = Givens::lartg_eliminate_first_col(bulge, target);
                apply_right_qz_givens(s, t, z, j - 1, j, gr, (j + 2).min(n), j - 1, n);
                s[(j + 1, j - 1)] = T::ZERO;
                s[(j + 1, j)] = rr;
            }
        }
    }

    if iu > l {
        let sub = s[(iu, iu - 1)];
        if sub != T::ZERO {
            let diag = s[(iu, iu)];
            let (gr, rr) = Givens::lartg_eliminate_first_col(sub, diag);
            apply_right_qz_givens(s, t, z, iu - 1, iu, gr, (iu + 1).min(n), iu - 1, n);
            s[(iu, iu - 1)] = T::ZERO;
            s[(iu, iu)] = rr;
        }
    }
    t[(iu, iu)] = T::ZERO;
}

/// Row/column-local off-diagonal 1-norm tolerance for upper-triangular `T[k, k]`
/// within active subblock `l..=iu`.
///
/// When `T` has nonzero off-diagonal couplings touching `k` inside `l..=iu`, rounding fill-in
/// from an exact zero singular value of `B` scales as `O(eps * local_t)`. When `local_t == 0`
/// (an isolated diagonal entry in the active block), `T[k, k]` is only deflated to zero if it
/// is at the underflow floor `small_num`, preserving genuine multi-scale finite poles
/// (such as `10 mF` + `0.1 fF` MNA capacitances with `1e-17` ratio).
#[inline]
fn local_t_deflation_tol<T: KernelScalar>(
    t: &Mat<T>,
    k: usize,
    l: usize,
    iu: usize,
    eps: T::Real,
    small_num: T::Real,
) -> T::Real {
    let mut local_t = T::Real::ZERO;
    for i in l..k {
        local_t += t[(i, k)].abs();
    }
    for j in (k + 1)..=iu {
        local_t += t[(k, j)].abs();
    }
    if local_t > T::Real::ZERO {
        (eps * local_t).max(small_num)
    } else {
        small_num
    }
}

/// Overflow- and cancellation-safe homogeneous `2 × 2` generalized Wilkinson shift `(alpha, beta)`
/// for the trailing pencil `(S[iu-1..=iu, iu-1..=iu], T[iu-1..=iu, iu-1..=iu])`.
///
/// Evaluates the shift closest to the `(iu, iu)` corner via the division-free adjugate product
/// `M = A_2 * adj(B_2)` on locally normalized `2 × 2` blocks, returning `(alpha, beta, real_disc)`
/// normalized to `max(|alpha|, |beta|) <= 1`.
fn homogeneous_wilkinson_shift_2x2<T: KernelScalar>(
    s: &Mat<T>,
    t: &Mat<T>,
    iu: usize,
    is_real_field: bool,
) -> (T, T, bool) {
    let s11 = s[(iu - 1, iu - 1)];
    let s12 = s[(iu - 1, iu)];
    let s21 = s[(iu, iu - 1)];
    let s22 = s[(iu, iu)];

    let t11 = t[(iu - 1, iu - 1)];
    let t12 = t[(iu - 1, iu)];
    let t22 = t[(iu, iu)];

    let s_scale = s11.abs().max(s12.abs()).max(s21.abs()).max(s22.abs());
    if s_scale == T::Real::ZERO {
        return (T::ZERO, T::ONE, true);
    }
    let t_scale = t11.abs().max(t12.abs()).max(t22.abs());
    if t_scale == T::Real::ZERO {
        return (T::ONE, T::ZERO, true);
    }

    let sc_s = T::from_real(s_scale);
    let sc_t = T::from_real(t_scale);
    let a11 = KernelScalar::div_fast(s11, sc_s);
    let a12 = KernelScalar::div_fast(s12, sc_s);
    let a21 = KernelScalar::div_fast(s21, sc_s);
    let a22 = KernelScalar::div_fast(s22, sc_s);
    let b11 = KernelScalar::div_fast(t11, sc_t);
    let b12 = KernelScalar::div_fast(t12, sc_t);
    let b22 = KernelScalar::div_fast(t22, sc_t);

    // M = A_2 * adj(B_2) = (b11 * b22) * A_2 * B_2^{-1} with zero divisions.
    let m11 = KernelScalar::mul_fast(a11, b22);
    let m12 = KernelScalar::mul_fast(a12, b11) - KernelScalar::mul_fast(a11, b12);
    let m21 = KernelScalar::mul_fast(a21, b22);
    let m22 = KernelScalar::mul_fast(a22, b11) - KernelScalar::mul_fast(a21, b12);

    let m_max = m11.abs().max(m12.abs()).max(m21.abs()).max(m22.abs());
    let (mu_tilde, real_disc) = if m_max == T::Real::ZERO {
        (T::ZERO, true)
    } else {
        let ms = T::from_real(m_max);
        let n11 = KernelScalar::div_fast(m11, ms);
        let n12 = KernelScalar::div_fast(m12, ms);
        let n21 = KernelScalar::div_fast(m21, ms);
        let n22 = KernelScalar::div_fast(m22, ms);

        let half = T::Real::from_f64(0.5);
        let diff = (n11 - n22).scale(half);
        let disc = KernelScalar::mul_fast(diff, diff) + KernelScalar::mul_fast(n12, n21);
        let is_nonneg_disc = !is_real_field || disc.real() >= T::Real::ZERO;
        let root = if is_real_field {
            T::from_real(disc.real().max(T::Real::ZERO).sqrt())
        } else {
            complex_sqrt_field(disc)
        };
        let d_plus = diff + root;
        let d_minus = diff - root;
        let denom = if d_plus.abs() >= d_minus.abs() {
            d_plus
        } else {
            d_minus
        };
        let mu_norm = if denom == T::ZERO {
            n22
        } else {
            n22 - KernelScalar::div_fast(KernelScalar::mul_fast(n12, n21), denom)
        };
        (mu_norm.scale(m_max), is_nonneg_disc)
    };

    let b_prod = KernelScalar::mul_fast(b11, b22);
    let mb_max = mu_tilde.abs().max(b_prod.abs());
    if mb_max == T::Real::ZERO {
        return (T::ZERO, T::ONE, real_disc);
    }
    let mu_u = KernelScalar::div_fast(mu_tilde, T::from_real(mb_max));
    let bp_u = KernelScalar::div_fast(b_prod, T::from_real(mb_max));
    let st_max = s_scale.max(t_scale);
    let alpha = mu_u.scale(KernelScalar::div_fast(s_scale, st_max));
    let beta = bp_u.scale(KernelScalar::div_fast(t_scale, st_max));
    let ab_max = alpha.abs().max(beta.abs());
    if ab_max == T::Real::ZERO {
        (T::ZERO, T::ONE, real_disc)
    } else {
        (
            KernelScalar::div_fast(alpha, T::from_real(ab_max)),
            KernelScalar::div_fast(beta, T::from_real(ab_max)),
            real_disc,
        )
    }
}

/// Execute one single-shift implicit Givens QZ bulge-chasing sweep from `l` to `iu`
/// using homogeneous shift `(alpha, beta)` without dividing `alpha / beta`.
fn single_shift_qz_sweep<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    l: usize,
    iu: usize,
    (alpha, beta): (T, T),
) {
    let n = s.nrows();
    let mut x0 = KernelScalar::mul_fast(beta, s[(l, l)]) - KernelScalar::mul_fast(alpha, t[(l, l)]);
    let mut x1 = KernelScalar::mul_fast(beta, s[(l + 1, l)]);
    for k in l..iu {
        if k > l {
            x0 = s[(k, k - 1)];
            x1 = s[(k + 1, k - 1)];
        }
        let (gl, rl) = Givens::lartg(x0, x1);
        let s_start = if k > l { k - 1 } else { l };
        apply_left_qz_givens(s, t, q, k, k + 1, gl, s_start, k, n);
        if k > l {
            s[(k, k - 1)] = rl;
            s[(k + 1, k - 1)] = T::ZERO;
        }

        let tx = t[(k + 1, k)];
        if tx != T::ZERO {
            let ty = t[(k + 1, k + 1)];
            let (gr, rr) = Givens::lartg_eliminate_first_col(tx, ty);
            let s_end = (k + 3).min(iu + 1);
            apply_right_qz_givens(s, t, z, k, k + 1, gr, s_end, k + 1, n);
            t[(k + 1, k)] = T::ZERO;
            t[(k + 1, k + 1)] = rr;
        }
    }
}

/// Complex single-shift implicit QZ iteration (`zhgeqz`).
fn qz_iterate_complex<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = s.nrows();
    let eps = T::Real::EPSILON;
    let small_num = KernelScalar::div_fast(
        T::Real::MIN_POSITIVE * T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE),
        eps,
    );
    let s_frob = frob_est(s).max(T::Real::ONE);

    let max_total_iter = 80 * n.max(10);
    let mut total_iter = 0usize;
    let mut block_iter = 0usize;
    let mut iu = n - 1;

    loop {
        exec.check_cancelled()?;
        let mut l = 0usize;
        for i in (1..=iu).rev() {
            let sub = s[(i, i - 1)].abs();
            let mut tst = s[(i - 1, i - 1)].abs() + s[(i, i)].abs();
            if tst == T::Real::ZERO {
                tst = s_frob;
            }
            if sub <= (eps * tst).max(small_num) {
                s[(i, i - 1)] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            if t[(iu, iu)].abs() <= small_num {
                t[(iu, iu)] = T::ZERO;
            } else {
                normalize_t_diag_phase(s, t, q, iu, n);
            }
            if iu == 0 {
                break;
            }
            iu -= 1;
            block_iter = 0;
            continue;
        }

        let mut zero_k = None;
        for k in (l..=iu).rev() {
            let tol_k = local_t_deflation_tol(t, k, l, iu, eps, small_num);
            if t[(k, k)].abs() <= tol_k {
                zero_k = Some(k);
                break;
            }
        }
        if let Some(k) = zero_k {
            deflate_zero_t_diagonal(s, t, q, z, l, k, iu);
            continue;
        }

        total_iter += 1;
        block_iter += 1;
        if total_iter > max_total_iter {
            return Err(SolveError::ConvergenceFailure);
        }

        let (alpha, beta) = if block_iter.is_multiple_of(10) {
            let t1 = t[(iu - 1, iu - 1)];
            let t2 = t[(iu, iu)];
            let tm = t1.abs().max(t2.abs());
            if tm == T::Real::ZERO {
                (T::ONE, T::ZERO)
            } else {
                let b1_abs = KernelScalar::div_fast(t1.abs(), tm);
                let b2 = KernelScalar::div_fast(t2, T::from_real(tm));
                let unit = make_complex_field::<T>(
                    T::Real::from_f64(0.736_512),
                    T::Real::from_f64(0.676_424),
                );
                let raw_a = s[(iu, iu)].scale(b1_abs)
                    + KernelScalar::mul_fast(unit.scale(s[(iu, iu - 1)].abs()), b2);
                let raw_b = b2.scale(b1_abs * tm);
                let ab = raw_a.abs().max(raw_b.abs());
                if ab == T::Real::ZERO {
                    (T::ZERO, T::ONE)
                } else {
                    (
                        KernelScalar::div_fast(raw_a, T::from_real(ab)),
                        KernelScalar::div_fast(raw_b, T::from_real(ab)),
                    )
                }
            }
        } else {
            let (al, be, _) = homogeneous_wilkinson_shift_2x2(s, t, iu, false);
            (al, be)
        };

        single_shift_qz_sweep(s, t, q, z, l, iu, (alpha, beta));
    }

    Ok(())
}

/// Float Moler–Stewart implicit double-shift QZ iteration (`dhgeqz`) with exact `2x2` pencil
/// standardization (`dlagv2`) and homogeneous single-shift deflation on stiff multi-scale blocks.
fn qz_iterate_real<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = s.nrows();
    let eps = T::Real::EPSILON;
    let small_num = KernelScalar::div_fast(
        T::Real::MIN_POSITIVE * T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE),
        eps,
    );
    let s_frob = frob_est(s).max(T::Real::ONE);

    let max_total_iter = 80 * n.max(10);
    let mut total_iter = 0usize;
    let mut block_iter = 0usize;
    let mut iu = n - 1;

    loop {
        exec.check_cancelled()?;
        let mut l = 0usize;
        for i in (1..=iu).rev() {
            let sub = s[(i, i - 1)].abs();
            let mut tst = s[(i - 1, i - 1)].abs() + s[(i, i)].abs();
            if tst == T::Real::ZERO {
                tst = s_frob;
            }
            if sub <= (eps * tst).max(small_num) {
                s[(i, i - 1)] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            if t[(iu, iu)].abs() <= small_num {
                t[(iu, iu)] = T::ZERO;
            } else {
                normalize_t_diag_phase(s, t, q, iu, n);
            }
            if iu == 0 {
                break;
            }
            iu -= 1;
            block_iter = 0;
            continue;
        }

        let mut zero_k = None;
        for k in (l..=iu).rev() {
            let tol_k = local_t_deflation_tol(t, k, l, iu, eps, small_num);
            if t[(k, k)].abs() <= tol_k {
                zero_k = Some(k);
                break;
            }
        }
        if let Some(k) = zero_k {
            deflate_zero_t_diagonal(s, t, q, z, l, k, iu);
            continue;
        }

        if l == iu - 1 {
            let split = standardize_real_qz_2x2(s, t, q, z, l, n, small_num);
            if split {
                continue;
            }
            if l == 0 {
                break;
            }
            iu = l - 1;
            block_iter = 0;
            continue;
        }

        total_iter += 1;
        block_iter += 1;
        if total_iter > max_total_iter {
            return Err(SolveError::ConvergenceFailure);
        }

        // When the trailing 2x2 has disparate T diagonal scales and real eigenvalues, a real
        // homogeneous single-shift Givens sweep deflates the extreme pole without mixing scales
        // across a 3x3 double-shift reflector.
        if !block_iter.is_multiple_of(10) {
            let t1_abs = t[(iu - 1, iu - 1)].abs();
            let t2_abs = t[(iu, iu)].abs();
            if t1_abs.min(t2_abs) <= eps.sqrt() * t1_abs.max(t2_abs) {
                let (alpha, beta, real_disc) = homogeneous_wilkinson_shift_2x2(s, t, iu, true);
                if real_disc {
                    single_shift_qz_sweep(s, t, q, z, l, iu, (alpha, beta));
                    continue;
                }
            }
        }

        let mut v = compute_real_double_shift_bulge(s, t, l, iu, block_iter);

        for k in l..iu {
            let nr = (iu - k + 1).min(3);
            if k > l {
                v[0] = s[(k, k - 1)].real();
                v[1] = s[(k + 1, k - 1)].real();
                v[2] = if nr == 3 {
                    s[(k + 2, k - 1)].real()
                } else {
                    T::Real::ZERO
                };
            }

            let (refl, tau_r, alpha_r) = householder_small_real(&v, nr);
            if tau_r != T::Real::ZERO {
                if k > l {
                    s[(k, k - 1)] = T::from_real(alpha_r);
                    s[(k + 1, k - 1)] = T::ZERO;
                    if nr == 3 {
                        s[(k + 2, k - 1)] = T::ZERO;
                    }
                }
                apply_left_small_householder_real(s, t, q, k, nr, &refl, tau_r, k, k, n);
            }

            if nr == 3 {
                let t20 = t[(k + 2, k)];
                if t20 != T::ZERO {
                    let t21 = t[(k + 2, k + 1)];
                    let (gr, rr) = Givens::lartg_eliminate_first_col(t20, t21);
                    apply_right_qz_givens(s, t, z, k, k + 1, gr, (k + 4).min(iu + 1), k + 2, n);
                    t[(k + 2, k)] = T::ZERO;
                    t[(k + 2, k + 1)] = rr;
                }
                let t21 = t[(k + 2, k + 1)];
                if t21 != T::ZERO {
                    let t22 = t[(k + 2, k + 2)];
                    let (gr, rr) = Givens::lartg_eliminate_first_col(t21, t22);
                    apply_right_qz_givens(s, t, z, k + 1, k + 2, gr, (k + 4).min(iu + 1), k + 2, n);
                    t[(k + 2, k + 1)] = T::ZERO;
                    t[(k + 2, k + 2)] = rr;
                }
            }
            let t10 = t[(k + 1, k)];
            if t10 != T::ZERO {
                let t11 = t[(k + 1, k + 1)];
                let (gr, rr) = Givens::lartg_eliminate_first_col(t10, t11);
                let s_end = (k + nr + 1).min(iu + 1);
                apply_right_qz_givens(s, t, z, k, k + 1, gr, s_end, k + 1, n);
                t[(k + 1, k)] = T::ZERO;
                t[(k + 1, k + 1)] = rr;
            }
        }
    }

    Ok(())
}

/// Compute the normalized `3`-element initial bulge vector for Moler–Stewart real double-shift QZ
/// with scale-invariant normalization so stiff pencils with tiny comparable `T` diagonals neither
/// overflow `det` nor collapse to a no-op `[1, 0, 0]` sweep.
fn compute_real_double_shift_bulge<T: KernelScalar>(
    s: &Mat<T>,
    t: &Mat<T>,
    l: usize,
    iu: usize,
    block_iter: usize,
) -> [T::Real; 3] {
    let fallback_bulge = |iter: usize| -> [T::Real; 3] {
        let raw = match iter % 3 {
            0 => [0.5_f64, 0.75, 0.25],
            1 => [0.3_f64, -0.8, 0.5],
            _ => [-0.6_f64, 0.5, 0.625],
        };
        let norm = raw[0].abs() + raw[1].abs() + raw[2].abs();
        [
            T::Real::from_f64(raw[0] / norm),
            T::Real::from_f64(raw[1] / norm),
            T::Real::from_f64(raw[2] / norm),
        ]
    };

    let sl00 = s[(l, l)].real();
    let sl10 = s[(l + 1, l)].real();
    let sl01 = s[(l, l + 1)].real();
    let sl11 = s[(l + 1, l + 1)].real();
    let sl21 = s[(l + 2, l + 1)].real();

    let st11 = s[(iu - 1, iu - 1)].real();
    let st21 = s[(iu, iu - 1)].real();
    let st12 = s[(iu - 1, iu)].real();
    let st22 = s[(iu, iu)].real();
    let st_sub2 = s[(iu - 1, iu - 2)].real();

    let s_sc = sl00
        .abs()
        .max(sl10.abs())
        .max(sl01.abs())
        .max(sl11.abs())
        .max(sl21.abs())
        .max(st11.abs())
        .max(st21.abs())
        .max(st12.abs())
        .max(st22.abs())
        .max(st_sub2.abs());
    if !s_sc.is_finite() || s_sc == T::Real::ZERO {
        return fallback_bulge(block_iter);
    }

    let tl0 = t[(l, l)].real();
    let tl01 = t[(l, l + 1)].real();
    let tl1 = t[(l + 1, l + 1)].real();
    let t11 = t[(iu - 1, iu - 1)].real();
    let t12 = t[(iu - 1, iu)].real();
    let t22 = t[(iu, iu)].real();
    let t_iu2 = t[(iu - 2, iu - 2)].real();

    let t_sc = tl0
        .abs()
        .max(tl01.abs())
        .max(tl1.abs())
        .max(t11.abs())
        .max(t12.abs())
        .max(t22.abs())
        .max(t_iu2.abs());
    if !t_sc.is_finite() || t_sc == T::Real::ZERO {
        return fallback_bulge(block_iter);
    }

    let as_l00 = KernelScalar::div_fast(sl00, s_sc);
    let as_l10 = KernelScalar::div_fast(sl10, s_sc);
    let as_l01 = KernelScalar::div_fast(sl01, s_sc);
    let as_l11 = KernelScalar::div_fast(sl11, s_sc);
    let as_l21 = KernelScalar::div_fast(sl21, s_sc);
    let as_11 = KernelScalar::div_fast(st11, s_sc);
    let as_21 = KernelScalar::div_fast(st21, s_sc);
    let as_12 = KernelScalar::div_fast(st12, s_sc);
    let as_22 = KernelScalar::div_fast(st22, s_sc);
    let as_sub2 = KernelScalar::div_fast(st_sub2, s_sc);

    let bt_l0 = KernelScalar::div_fast(tl0, t_sc);
    let bt_l01 = KernelScalar::div_fast(tl01, t_sc);
    let bt_l1 = KernelScalar::div_fast(tl1, t_sc);
    let bt_11 = KernelScalar::div_fast(t11, t_sc);
    let bt_12 = KernelScalar::div_fast(t12, t_sc);
    let bt_22 = KernelScalar::div_fast(t22, t_sc);
    let bt_iu2 = KernelScalar::div_fast(t_iu2, t_sc);

    let exceptional = block_iter.is_multiple_of(10);
    let mut m_scale = bt_l0
        .abs()
        .min(bt_l1.abs())
        .min(bt_11.abs())
        .min(bt_22.abs());
    if exceptional {
        m_scale = m_scale.min(bt_iu2.abs());
    }
    if m_scale == T::Real::ZERO {
        return fallback_bulge(block_iter);
    }

    let r_l0 = KernelScalar::div_fast(m_scale, bt_l0);
    let r_l1 = KernelScalar::div_fast(m_scale, bt_l1);
    let r_11 = KernelScalar::div_fast(m_scale, bt_11);
    let r_22 = KernelScalar::div_fast(m_scale, bt_22);

    let mut u00 = as_l00 * r_l0;
    let mut u10 = as_l10 * r_l0;
    let mut u01 = as_l01 * r_l1 - u00 * KernelScalar::div_fast(bt_l01, bt_l1);
    let mut u11 = as_l11 * r_l1 - u10 * KernelScalar::div_fast(bt_l01, bt_l1);
    let mut u21 = as_l21 * r_l1;

    let (tr, det) = if exceptional {
        let r_iu2 = KernelScalar::div_fast(m_scale, bt_iu2);
        let a1 = as_21.abs() * r_11.abs();
        let a2 = as_sub2.abs() * r_iu2.abs();
        let mut mag = a1 + a2;
        let base = as_22 * r_22;
        let mut s1 = base + T::Real::from_f64(0.75) * mag;

        let g = u00
            .abs()
            .max(u10.abs())
            .max(u01.abs())
            .max(u11.abs())
            .max(u21.abs())
            .max(s1.abs())
            .max(mag.abs());
        if !g.is_finite() || g == T::Real::ZERO {
            return fallback_bulge(block_iter);
        }
        u00 = KernelScalar::div_fast(u00, g);
        u10 = KernelScalar::div_fast(u10, g);
        u01 = KernelScalar::div_fast(u01, g);
        u11 = KernelScalar::div_fast(u11, g);
        u21 = KernelScalar::div_fast(u21, g);
        s1 = KernelScalar::div_fast(s1, g);
        mag = KernelScalar::div_fast(mag, g);

        let tr_e = T::Real::from_f64(2.0) * s1;
        let det_e = s1 * s1 + T::Real::from_f64(0.4375) * mag * mag;
        (tr_e, det_e)
    } else {
        let mut w11 = as_11 * r_11;
        let mut w21 = as_21 * r_11;
        let mut w12 = as_12 * r_22 - w11 * KernelScalar::div_fast(bt_12, bt_22);
        let mut w22 = as_22 * r_22 - w21 * KernelScalar::div_fast(bt_12, bt_22);

        let g = u00
            .abs()
            .max(u10.abs())
            .max(u01.abs())
            .max(u11.abs())
            .max(u21.abs())
            .max(w11.abs())
            .max(w21.abs())
            .max(w12.abs())
            .max(w22.abs());
        if !g.is_finite() || g == T::Real::ZERO {
            return fallback_bulge(block_iter);
        }
        u00 = KernelScalar::div_fast(u00, g);
        u10 = KernelScalar::div_fast(u10, g);
        u01 = KernelScalar::div_fast(u01, g);
        u11 = KernelScalar::div_fast(u11, g);
        u21 = KernelScalar::div_fast(u21, g);
        w11 = KernelScalar::div_fast(w11, g);
        w21 = KernelScalar::div_fast(w21, g);
        w12 = KernelScalar::div_fast(w12, g);
        w22 = KernelScalar::div_fast(w22, g);

        (w11 + w22, w11 * w22 - w12 * w21)
    };

    let raw_v0 = u00 * u00 + u01 * u10 - tr * u00 + det;
    let raw_v1 = u10 * (u00 + u11 - tr);
    let raw_v2 = u10 * u21;
    let v_sum = raw_v0.abs() + raw_v1.abs() + raw_v2.abs();
    if !v_sum.is_finite() || v_sum == T::Real::ZERO {
        return fallback_bulge(block_iter);
    }
    let v = [
        KernelScalar::div_fast(raw_v0, v_sum),
        KernelScalar::div_fast(raw_v1, v_sum),
        KernelScalar::div_fast(raw_v2, v_sum),
    ];
    // Preserve genuinely tiny O(t_small / t_large) bulge angles so multiscale T diagonals
    // are not swamped by O(1) mixing; only substitute a non-trivial bulge when `householder_small_real`
    // would produce a zero-angle no-op (`v1^2 + v2^2 == 0`).
    let v_scale = v[0].abs().max(v[1].abs()).max(v[2].abs());
    let x1 = KernelScalar::div_fast(v[1], v_scale);
    let x2 = KernelScalar::div_fast(v[2], v_scale);
    if x1 * x1 + x2 * x2 == T::Real::ZERO {
        return fallback_bulge(block_iter);
    }
    v
}

/// Standardize a `2x2` real pencil block `(S[k..=k+1, k..=k+1], T[k..=k+1, k..=k+1])`
/// following LAPACK `DLAG2` / `DLAGV2` without inverting `T_2`.
fn standardize_real_qz_2x2<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    k: usize,
    n: usize,
    small_num: T::Real,
) -> bool {
    let eps = T::Real::EPSILON;
    let half = T::Real::from_f64(0.5);
    let four = T::Real::from_f64(4.0);
    let split_tol_factor = T::Real::from_f64(64.0);

    for _pass in 0..3 {
        t[(k + 1, k)] = T::ZERO;
        normalize_t_diag_phase(s, t, q, k, n);
        normalize_t_diag_phase(s, t, q, k + 1, n);

        if s[(k + 1, k)] == T::ZERO {
            return true;
        }

        let s11 = s[(k, k)].real();
        let s12 = s[(k, k + 1)].real();
        let s21 = s[(k + 1, k)].real();
        let s22 = s[(k + 1, k + 1)].real();
        let t11 = t[(k, k)].real();
        let t12 = t[(k, k + 1)].real();
        let t22 = t[(k + 1, k + 1)].real();

        let s_max = s11.abs().max(s12.abs()).max(s21.abs()).max(s22.abs());
        if s_max == T::Real::ZERO {
            s[(k + 1, k)] = T::ZERO;
            return true;
        }
        if s21.abs() <= eps * (s11.abs() + s22.abs()).max(s_max) {
            s[(k + 1, k)] = T::ZERO;
            return true;
        }

        let t_max = t11.abs().max(t12.abs()).max(t22.abs());
        if t_max == T::Real::ZERO {
            deflate_zero_t_diagonal(s, t, q, z, k, k, k + 1);
            return true;
        }

        let as11 = KernelScalar::div_fast(s11, s_max);
        let as12 = KernelScalar::div_fast(s12, s_max);
        let as21 = KernelScalar::div_fast(s21, s_max);
        let as22 = KernelScalar::div_fast(s22, s_max);
        let bt11 = KernelScalar::div_fast(t11, t_max);
        let bt12 = KernelScalar::div_fast(t12, t_max);
        let bt22 = KernelScalar::div_fast(t22, t_max);

        let aq = bt11 * bt22;
        let bq = as11 * bt22 + as22 * bt11 - as21 * bt12;
        let cq = as11 * as22 - as12 * as21;

        let term1 = as11 * bt22 - as22 * bt11 + as21 * bt12;
        let term2 = four * as21 * bt22 * (as12 * bt11 - as11 * bt12);
        let disc = term1 * term1 + term2;

        if disc < T::Real::ZERO {
            diagonalize_real_upper_2x2(s, t, q, z, k, n);
            normalize_t_diag_phase(s, t, q, k, n);
            normalize_t_diag_phase(s, t, q, k + 1, n);
            if t[(k, k)].abs() <= small_num {
                deflate_zero_t_diagonal(s, t, q, z, k, k, k + 1);
                return true;
            }
            if t[(k + 1, k + 1)].abs() <= small_num {
                deflate_zero_t_diagonal(s, t, q, z, k, k + 1, k + 1);
                return true;
            }
            if s[(k + 1, k)] == T::ZERO {
                return true;
            }
            // Verify the diagonalized 2x2 block still has a strictly negative discriminant
            // using the same normalized formula as `extract_generalized_eigenvalues_into`;
            // if rounding after diagonalizing `T` makes `disc >= 0`, loop to split the real pair.
            let ds11 = s[(k, k)].real();
            let ds12 = s[(k, k + 1)].real();
            let ds21 = s[(k + 1, k)].real();
            let ds22 = s[(k + 1, k + 1)].real();
            let dt1 = t[(k, k)].real();
            let dt2 = t[(k + 1, k + 1)].real();
            let ds_max = ds11.abs().max(ds12.abs()).max(ds21.abs()).max(ds22.abs());
            if ds_max == T::Real::ZERO {
                s[(k + 1, k)] = T::ZERO;
                return true;
            }
            let (da, dd, dr) = if dt1 >= dt2 {
                let r = KernelScalar::div_fast(dt2, dt1);
                (
                    KernelScalar::div_fast(ds11, ds_max) * r,
                    KernelScalar::div_fast(ds22, ds_max),
                    r,
                )
            } else {
                let r = KernelScalar::div_fast(dt1, dt2);
                (
                    KernelScalar::div_fast(ds11, ds_max),
                    KernelScalar::div_fast(ds22, ds_max) * r,
                    r,
                )
            };
            let ddiff = da.midpoint(-dd);
            let ddisc = ddiff * ddiff
                + (KernelScalar::div_fast(ds12, ds_max) * KernelScalar::div_fast(ds21, ds_max))
                    * dr;
            if ddisc < T::Real::ZERO {
                return false;
            }
            continue;
        }

        let r_disc = disc.sqrt();
        let qq = half
            * if bq >= T::Real::ZERO {
                bq + r_disc
            } else {
                bq - r_disc
            };

        let root1 = if qq == T::Real::ZERO && aq == T::Real::ZERO {
            (T::Real::ONE, T::Real::ZERO)
        } else {
            (qq, aq)
        };
        let root2 = if qq != T::Real::ZERO {
            (cq, qq)
        } else {
            (T::Real::ZERO, T::Real::ONE)
        };

        let mut best_err = T::Real::MAX;
        let mut best_pair = (Givens::<T>::IDENTITY, Givens::<T>::IDENTITY);

        for (raw_al, raw_be) in [root1, root2] {
            let ab_max = raw_al.abs().max(raw_be.abs());
            if ab_max == T::Real::ZERO {
                continue;
            }
            let al = KernelScalar::div_fast(raw_al, ab_max);
            let be = KernelScalar::div_fast(raw_be, ab_max);

            let m00 = be * as11 - al * bt11;
            let m01 = be * as12 - al * bt12;
            let m10 = be * as21;
            let m11 = be * as22 - al * bt22;

            let norm_r0 = m00.hypot(m01);
            let norm_r1 = m10.hypot(m11);
            let (mx_row, my_row) = if norm_r0 >= norm_r1 {
                (m00, m01)
            } else {
                (m10, m11)
            };
            let (gr_row, _) =
                Givens::<T>::lartg_eliminate_first_col(T::from_real(mx_row), T::from_real(my_row));

            let g00 = m00 * m00 + m10 * m10;
            let g11 = m01 * m01 + m11 * m11;
            let g01 = m00 * m01 + m10 * m11;
            let gr_svd = if g01 == T::Real::ZERO {
                if g00 <= g11 {
                    Givens::<T>::IDENTITY
                } else {
                    Givens::<T>::from_real(T::Real::ZERO, T::Real::ONE)
                }
            } else {
                let jac = sym_jacobi_2x2(g00, g01, g11);
                Givens::<T>::from_real(jac.c, jac.s)
            };

            for gr in [gr_row, gr_svd] {
                let (cr, sr_r) = (gr.c, gr.s.real());
                let su0 = cr * as11 - sr_r * as12;
                let su1 = cr * as21 - sr_r * as22;
                let tv0 = cr * bt11 - sr_r * bt12;
                let tv1 = -sr_r * bt22;

                let (gl_s, _) = Givens::<T>::lartg(T::from_real(su0), T::from_real(su1));
                let (gl_t, _) = Givens::<T>::lartg(T::from_real(tv0), T::from_real(tv1));

                // Following LAPACK DLAGV2: when |be| >= |al|, `(B * G_R)[:, 0]` is free of
                // catastrophic cancellation so `gl_t` zeroes `T[(k+1, k)]` cleanly while preserving
                // tiny `T[(k+1, k+1)]` determinants; when |al| > |be|, `gl_s` is better conditioned.
                let preferred_gl = if be.abs() >= al.abs() { gl_t } else { gl_s };
                let (cl, sl_r) = (preferred_gl.c, preferred_gl.s.real());
                let res_s = (-sl_r * su0 + cl * su1).abs();
                let res_t = (-sl_r * tv0 + cl * tv1).abs();
                let err = res_s.max(res_t);
                if err < best_err {
                    best_err = err;
                    best_pair = (gr, preferred_gl);
                }
            }
        }

        let (gr, gl) = best_pair;
        apply_right_qz_givens(s, t, z, k, k + 1, gr, k + 2, k + 1, n);
        apply_left_qz_givens(s, t, q, k, k + 1, gl, k, k, n);

        if t[(k + 1, k)] != T::ZERO {
            if t[(k, k)].abs() >= t[(k + 1, k + 1)].abs() {
                let (gl_fix, rl) = Givens::lartg(t[(k, k)], t[(k + 1, k)]);
                apply_left_qz_givens(s, t, q, k, k + 1, gl_fix, k, k, n);
                t[(k, k)] = rl;
                t[(k + 1, k)] = T::ZERO;
            } else {
                let (gr_fix, rr) =
                    Givens::lartg_eliminate_first_col(t[(k + 1, k)], t[(k + 1, k + 1)]);
                apply_right_qz_givens(s, t, z, k, k + 1, gr_fix, k + 2, k + 1, n);
                t[(k + 1, k)] = T::ZERO;
                t[(k + 1, k + 1)] = rr;
            }
        }

        if s[(k + 1, k)].abs() <= split_tol_factor * eps * s_max {
            s[(k + 1, k)] = T::ZERO;
            normalize_t_diag_phase(s, t, q, k, n);
            normalize_t_diag_phase(s, t, q, k + 1, n);
            return true;
        }
    }

    diagonalize_real_upper_2x2(s, t, q, z, k, n);
    normalize_t_diag_phase(s, t, q, k, n);
    normalize_t_diag_phase(s, t, q, k + 1, n);
    if t[(k, k)].abs() <= small_num {
        deflate_zero_t_diagonal(s, t, q, z, k, k, k + 1);
        return true;
    }
    if t[(k + 1, k + 1)].abs() <= small_num {
        deflate_zero_t_diagonal(s, t, q, z, k, k + 1, k + 1);
        return true;
    }
    if s[(k + 1, k)].abs()
        <= split_tol_factor
            * eps
            * s[(k, k)]
                .abs()
                .max(s[(k, k + 1)].abs())
                .max(s[(k + 1, k + 1)].abs())
    {
        s[(k + 1, k)] = T::ZERO;
        return true;
    }
    false
}

/// Diagonalize real `2x2` upper-triangular `T[k..=k+1, k..=k+1] = [[a, b], [0, d]]` via exact
/// `2x2` SVD, applying orthogonal left/right Givens rotations across full `(S, T, Q, Z)`.
fn diagonalize_real_upper_2x2<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    k: usize,
    n: usize,
) {
    t[(k + 1, k)] = T::ZERO;
    let a = t[(k, k)].real();
    let b = t[(k, k + 1)].real();
    let d = t[(k + 1, k + 1)].real();
    if b == T::Real::ZERO {
        return;
    }
    let scale = a.abs().max(b.abs()).max(d.abs());
    if scale == T::Real::ZERO {
        t[(k, k + 1)] = T::ZERO;
        return;
    }
    let as_v = KernelScalar::div_fast(a, scale);
    let bs_v = KernelScalar::div_fast(b, scale);
    let ds_v = KernelScalar::div_fast(d, scale);

    let m11 = as_v * as_v + bs_v * bs_v;
    let m22 = ds_v * ds_v;
    let m12 = bs_v * ds_v;
    if m12 != T::Real::ZERO {
        let jac = sym_jacobi_2x2(m11, m12, m22);
        let gl = Givens::<T>::from_real(jac.c, -jac.s);
        apply_left_qz_givens(s, t, q, k, k + 1, gl, k, k, n);
    }

    let r0_norm = t[(k, k)].abs().hypot(t[(k, k + 1)].abs());
    let r1_norm = t[(k + 1, k)].abs().hypot(t[(k + 1, k + 1)].abs());
    let gr = if r0_norm >= r1_norm {
        Givens::lartg_eliminate_second_col(t[(k, k)], t[(k, k + 1)]).0
    } else {
        Givens::lartg_eliminate_first_col(t[(k + 1, k)], t[(k + 1, k + 1)]).0
    };
    apply_right_qz_givens(s, t, z, k, k + 1, gr, k + 2, k + 1, n);
    t[(k + 1, k)] = T::ZERO;
    t[(k, k + 1)] = T::ZERO;
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_left_small_householder_real<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    k: usize,
    nr: usize,
    v: &[T::Real; 3],
    tau: T::Real,
    s_col_start: usize,
    t_col_start: usize,
    n: usize,
) {
    if nr == 3 {
        let (v0, v1, v2) = (v[0], v[1], v[2]);
        let (t0, t1, t2) = (tau * v0, tau * v1, tau * v2);
        for c in s_col_start..n {
            let dot = s[(k, c)].scale(v0) + s[(k + 1, c)].scale(v1) + s[(k + 2, c)].scale(v2);
            s[(k, c)] -= dot.scale(t0);
            s[(k + 1, c)] -= dot.scale(t1);
            s[(k + 2, c)] -= dot.scale(t2);
        }
        for c in t_col_start..n {
            let dot = t[(k, c)].scale(v0) + t[(k + 1, c)].scale(v1) + t[(k + 2, c)].scale(v2);
            t[(k, c)] -= dot.scale(t0);
            t[(k + 1, c)] -= dot.scale(t1);
            t[(k + 2, c)] -= dot.scale(t2);
        }
        for r in 0..n {
            let dot = q[(r, k)].scale(v0) + q[(r, k + 1)].scale(v1) + q[(r, k + 2)].scale(v2);
            q[(r, k)] -= dot.scale(t0);
            q[(r, k + 1)] -= dot.scale(t1);
            q[(r, k + 2)] -= dot.scale(t2);
        }
    } else {
        let (v0, v1) = (v[0], v[1]);
        let (t0, t1) = (tau * v0, tau * v1);
        for c in s_col_start..n {
            let dot = s[(k, c)].scale(v0) + s[(k + 1, c)].scale(v1);
            s[(k, c)] -= dot.scale(t0);
            s[(k + 1, c)] -= dot.scale(t1);
        }
        for c in t_col_start..n {
            let dot = t[(k, c)].scale(v0) + t[(k + 1, c)].scale(v1);
            t[(k, c)] -= dot.scale(t0);
            t[(k + 1, c)] -= dot.scale(t1);
        }
        for r in 0..n {
            let dot = q[(r, k)].scale(v0) + q[(r, k + 1)].scale(v1);
            q[(r, k)] -= dot.scale(t0);
            q[(r, k + 1)] -= dot.scale(t1);
        }
    }
}

fn frob_est<T: KernelScalar>(m: &Mat<T>) -> T::Real {
    let n = m.nrows();
    let mut scale = T::Real::ZERO;
    for i in 0..n {
        for j in 0..n {
            let a = m[(i, j)].abs();
            if a > scale {
                scale = a;
            }
        }
    }
    if scale == T::Real::ZERO {
        return T::Real::ZERO;
    }
    let st = T::from_real(scale);
    let mut sum = T::Real::ZERO;
    for i in 0..n {
        for j in 0..n {
            let v = KernelScalar::div_fast(m[(i, j)], st);
            sum += v.abs_sq();
        }
    }
    scale * sum.sqrt()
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

fn extract_generalized_eigenvalues_into<T: KernelScalar>(
    s: &Mat<T>,
    t: &Mat<T>,
    is_real_field: bool,
    out: &mut Vec<(Complex<T::Real>, T::Real)>,
) {
    let n = s.nrows();
    out.clear();
    debug_assert!(out.capacity() >= n);
    if !is_real_field {
        for i in 0..n {
            let sii = s[(i, i)];
            let beta = t[(i, i)].real().max(T::Real::ZERO);
            out.push((Complex::from_cartesian(sii.real(), sii.imag()), beta));
        }
        return;
    }

    let mut i = 0usize;
    while i < n {
        if i + 1 < n && s[(i + 1, i)] != T::ZERO {
            let t1 = t[(i, i)].real().max(T::Real::ZERO);
            let t2 = t[(i + 1, i + 1)].real().max(T::Real::ZERO);
            if t1 > T::Real::ZERO && t2 > T::Real::ZERO {
                let s11 = s[(i, i)].real();
                let s12 = s[(i, i + 1)].real();
                let s21 = s[(i + 1, i)].real();
                let s22 = s[(i + 1, i + 1)].real();
                let s_scale = s11.abs().max(s12.abs()).max(s21.abs()).max(s22.abs());
                if s_scale == T::Real::ZERO {
                    out.push((Complex::from_cartesian(T::Real::ZERO, T::Real::ZERO), t1));
                    out.push((Complex::from_cartesian(T::Real::ZERO, T::Real::ZERO), t2));
                } else {
                    // Normalize S by `s_scale` and use ratio `r = min(t1, t2) / max(t1, t2) <= 1`
                    // so neither `a_term` nor `d_term` can overflow `T::Real::MAX` on extreme
                    // `(large, small)` pencils.
                    let as11 = KernelScalar::div_fast(s11, s_scale);
                    let as12 = KernelScalar::div_fast(s12, s_scale);
                    let as21 = KernelScalar::div_fast(s21, s_scale);
                    let as22 = KernelScalar::div_fast(s22, s_scale);
                    let (a_term, d_term, r, beta_raw) = if t1 >= t2 {
                        let r = KernelScalar::div_fast(t2, t1);
                        (as11 * r, as22, r, t2)
                    } else {
                        let r = KernelScalar::div_fast(t1, t2);
                        (as11, as22 * r, r, t1)
                    };
                    let tr_half = a_term.midpoint(d_term);
                    let diff_half = a_term.midpoint(-d_term);
                    let bc_r = (as12 * as21) * r;
                    let disc = diff_half * diff_half + bc_r;
                    if disc < T::Real::ZERO {
                        let imag_norm = (-disc).sqrt();
                        // Keep `alpha` strictly finite even when `s_scale` is near `T::Real::MAX`.
                        let mag = tr_half.abs().max(imag_norm);
                        let (alpha_re, alpha_im, beta) = if mag > T::Real::ONE {
                            let inv = KernelScalar::div_fast(T::Real::ONE, mag);
                            (
                                (tr_half * inv) * s_scale,
                                (imag_norm * inv) * s_scale,
                                beta_raw * inv,
                            )
                        } else {
                            (tr_half * s_scale, imag_norm * s_scale, beta_raw)
                        };
                        let alpha_re = if alpha_re == T::Real::ZERO {
                            T::Real::ZERO
                        } else {
                            alpha_re
                        };
                        out.push((Complex::from_cartesian(alpha_re, alpha_im), beta));
                        out.push((Complex::from_cartesian(alpha_re, -alpha_im), beta));
                    } else {
                        let root = disc.sqrt();
                        let e1 = tr_half + root;
                        let e2 = tr_half - root;
                        let mag = e1.abs().max(e2.abs());
                        let (a1, a2, beta) = if mag > T::Real::ONE {
                            let inv = KernelScalar::div_fast(T::Real::ONE, mag);
                            ((e1 * inv) * s_scale, (e2 * inv) * s_scale, beta_raw * inv)
                        } else {
                            (e1 * s_scale, e2 * s_scale, beta_raw)
                        };
                        out.push((Complex::from_cartesian(a1, T::Real::ZERO), beta));
                        out.push((Complex::from_cartesian(a2, T::Real::ZERO), beta));
                    }
                }
            } else {
                out.push((Complex::from_cartesian(s[(i, i)].real(), T::Real::ZERO), t1));
                out.push((
                    Complex::from_cartesian(s[(i + 1, i + 1)].real(), T::Real::ZERO),
                    t2,
                ));
            }
            i += 2;
        } else {
            out.push((
                Complex::from_cartesian(s[(i, i)].real(), T::Real::ZERO),
                t[(i, i)].real().max(T::Real::ZERO),
            ));
            i += 1;
        }
    }
}

/// Normalize IEEE-754 signed negative zero (`-0.0`) to `+0.0` so downstream sign checks
/// (such as LAPACK `dlctes` / `slctes` using `SIGN(1.0, alpha)`) treat zero consistently.
#[inline]
fn canonicalize_zero<T: KernelScalar>(v: T) -> T {
    if v == T::ZERO {
        T::ZERO
    } else if v.real() == T::Real::ZERO || v.imag() == T::Real::ZERO {
        let re = if v.real() == T::Real::ZERO {
            T::Real::ZERO
        } else {
            v.real()
        };
        let im = if v.imag() == T::Real::ZERO {
            T::Real::ZERO
        } else {
            v.imag()
        };
        make_complex_field(re, im)
    } else {
        v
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemBuffer;

    #[test]
    fn qz_iterate_real_converges_on_stiff_pencils_with_comparable_small_t_diagonals() {
        // Two stiff real pencils whose active blocks have comparable small `T` diagonals
        // near `sqrt(1 / f64::MAX) ~ 1e-154`, where naive double-shift `det` overflows.
        let tiny = 1e-160_f64;
        let a_all_tiny = Mat::from_row_major_vec(
            4,
            4,
            vec![
                1.0, 2.0, 3.0, 4.0, //
                1.5, -0.5, 2.0, 1.0, //
                0.0, 1.25, 0.75, -1.5, //
                0.0, 0.0, 1.1, -0.25, //
            ],
        )
        .unwrap();
        let b_all_tiny = Mat::from_row_major_vec(
            4,
            4,
            vec![
                1.0,
                0.2,
                0.1,
                0.05, //
                0.0,
                tiny,
                0.3 * tiny,
                -0.1 * tiny, //
                0.0,
                0.0,
                1.1 * tiny,
                0.2 * tiny, //
                0.0,
                0.0,
                0.0,
                0.9 * tiny, //
            ],
        )
        .unwrap();

        let mut buf = MemBuffer::new(GeneralizedSchur::<f64>::compute_scratch_req(
            4,
            Executor::Seq,
        ));
        let qz = GeneralizedSchur::compute(
            a_all_tiny.view(),
            b_all_tiny.view(),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("stiff real pencil with comparable tiny T diagonals must converge");

        // Verify exact equivalence `Q * S * Z^T ≈ A` and `Q * T * Z^T ≈ B` and orthogonality.
        let n = 4;
        let (q, z, s, t) = (qz.q(), qz.z(), qz.s(), qz.t());
        let mut a_rec_err = 0.0_f64;
        let mut b_rec_err = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let mut a_ij = 0.0;
                let mut b_ij = 0.0;
                for p in 0..n {
                    for r in 0..n {
                        a_ij += q[(i, p)] * s[(p, r)] * z[(j, r)];
                        b_ij += q[(i, p)] * t[(p, r)] * z[(j, r)];
                    }
                }
                a_rec_err = a_rec_err.max((a_ij - a_all_tiny[(i, j)]).abs());
                b_rec_err = b_rec_err.max((b_ij - b_all_tiny[(i, j)]).abs());
            }
        }
        assert!(a_rec_err < 1e-12, "A reconstruction err = {a_rec_err:e}");
        assert!(b_rec_err < 1e-12, "B reconstruction err = {b_rec_err:e}");
        assert_eq!(qz.eigenvalues().len(), n);
    }

    #[test]
    fn balance_pencil_and_qz_options_recover_multi_decade_eigenvalues() {
        // Construct a badly scaled 3x3 pencil spanning 20 orders of magnitude by similarity
        // scaling `D_r * A0 * D_c`, `D_r * B0 * D_c` of a known pencil with exact eigenvalues
        // `-1.0`, `-2.0 + 3.0i`, `-2.0 - 3.0i`.
        let a0 = Mat::from_row_major_vec(
            3,
            3,
            vec![
                -1.0_f64, 0.5, -0.25, //
                0.0, -2.0, 3.0, //
                0.0, -3.0, -2.0, //
            ],
        )
        .unwrap();
        let b0 = Mat::from_row_major_vec(
            3,
            3,
            vec![
                1.0_f64, 0.1, -0.2, //
                0.0, 1.0, 0.0, //
                0.0, 0.0, 1.0, //
            ],
        )
        .unwrap();

        let dr = [1e-10_f64, 1.0, 1e10];
        let dc = [1e9_f64, 1e-6, 1e-11];
        let mut a = Mat::<f64>::zeros(3, 3);
        let mut b = Mat::<f64>::zeros(3, 3);
        for i in 0..3 {
            for j in 0..3 {
                a[(i, j)] = dr[i] * a0[(i, j)] * dc[j];
                b[(i, j)] = dr[i] * b0[(i, j)] * dc[j];
            }
        }

        let qz = GeneralizedSchur::new_with_options(
            a.view(),
            b.view(),
            QzOptions::default().balance(true),
        )
        .expect("balanced QZ");
        let bal = qz.balance().expect("balance metadata present");
        assert!(!bal.is_identity());

        // Check `Q S Z^T == D_r A D_c` and `Q T Z^T == D_r B D_c`.
        let (q, z, s, t) = (qz.q(), qz.z(), qz.s(), qz.t());
        for i in 0..3 {
            for j in 0..3 {
                let mut a_rec = 0.0;
                let mut b_rec = 0.0;
                for p in 0..3 {
                    for r in 0..3 {
                        a_rec += q[(i, p)] * s[(p, r)] * z[(j, r)];
                        b_rec += q[(i, p)] * t[(p, r)] * z[(j, r)];
                    }
                }
                let a_bal = a[(i, j)] * bal.row_scale(i) * bal.col_scale(j);
                let b_bal = b[(i, j)] * bal.row_scale(i) * bal.col_scale(j);
                assert!((a_rec - a_bal).abs() <= 1e-11 * a_bal.abs().max(1.0));
                assert!((b_rec - b_bal).abs() <= 1e-11 * b_bal.abs().max(1.0));
            }
        }

        let mut eigs = qz.finite_eigenvalues(1e-12);
        assert_eq!(eigs.len(), 3);
        eigs.sort_by(|u, v| u.re.total_cmp(&v.re).then_with(|| u.im.total_cmp(&v.im)));
        let expected = [
            Complex::from_cartesian(-2.0, -3.0),
            Complex::from_cartesian(-2.0, 3.0),
            Complex::from_cartesian(-1.0, 0.0),
        ];
        for (got, want) in eigs.iter().zip(&expected) {
            assert!(
                (*got - *want).abs() < 1e-11,
                "balanced eigenvalue mismatch: got {got:?}, want {want:?}"
            );
        }

        // Complex64 + f32 smoke check on `balance_pencil`.
        let mut a32 = Mat::from_row_major_vec(2, 2, vec![1e-12_f32, 1e6, 0.0, 1e-8]).unwrap();
        let mut b32 = Mat::from_row_major_vec(2, 2, vec![1e-12_f32, 0.0, 0.0, 1e-8]).unwrap();
        let bal32 = balance_pencil(a32.view_mut(), b32.view_mut()).unwrap();
        assert!(!bal32.is_identity());
    }

    fn assert_qz_invariants<T: KernelScalar>(
        a: &Mat<T>,
        b: &Mat<T>,
        qz: &GeneralizedSchur<T>,
        tol: T::Real,
    ) {
        let n = a.nrows();
        let (q, z, s, t) = (qz.q(), qz.z(), qz.s(), qz.t());

        assert_eq!(qz.eigenvalues().len(), n);

        // Verify Q^H Q = I and Z^H Z = I.
        for i in 0..n {
            for j in 0..n {
                let mut q_dot = T::ZERO;
                let mut z_dot = T::ZERO;
                for k in 0..n {
                    q_dot = Arithmetic::mul_add(q[(k, i)].conj(), q[(k, j)], q_dot);
                    z_dot = Arithmetic::mul_add(z[(k, i)].conj(), z[(k, j)], z_dot);
                }
                let expected = if i == j { T::ONE } else { T::ZERO };
                assert!(
                    (q_dot - expected).abs() <= tol,
                    "Q orthogonality err at ({i}, {j}): {:?}",
                    (q_dot - expected).abs()
                );
                assert!(
                    (z_dot - expected).abs() <= tol,
                    "Z orthogonality err at ({i}, {j}): {:?}",
                    (z_dot - expected).abs()
                );
            }
        }

        // Verify T strictly upper-triangular with real non-negative diagonal, and S shape.
        for i in 0..n {
            assert!(
                t[(i, i)].real() >= T::Real::ZERO && t[(i, i)].imag() == T::Real::ZERO,
                "T diagonal ({i}, {i}) must be real non-negative, got {:?}",
                t[(i, i)]
            );
            for j in 0..i {
                assert_eq!(
                    t[(i, j)],
                    T::ZERO,
                    "T must be upper triangular at ({i}, {j})"
                );
                if !T::IS_REAL || i > j + 1 {
                    assert_eq!(
                        s[(i, j)],
                        T::ZERO,
                        "S must be quasi-upper-triangular at ({i}, {j})"
                    );
                }
            }
        }

        // Verify Q S Z^H = A_eff and Q T Z^H = B_eff.
        let bal = qz.balance();
        let mut scale_a = T::Real::ONE;
        let mut scale_b = T::Real::ONE;
        for i in 0..n {
            for j in 0..n {
                let mut a_ref = a[(i, j)];
                let mut b_ref = b[(i, j)];
                if let Some(bal) = bal {
                    let fac = bal.row_scale(i) * bal.col_scale(j);
                    a_ref = a_ref.scale(fac);
                    b_ref = b_ref.scale(fac);
                }
                scale_a = scale_a.max(a_ref.abs());
                scale_b = scale_b.max(b_ref.abs());
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut a_rec = T::ZERO;
                let mut b_rec = T::ZERO;
                for p in 0..n {
                    for r in 0..n {
                        let q_ip = q[(i, p)];
                        let z_jr_h = z[(j, r)].conj();
                        a_rec = Arithmetic::mul_add(
                            KernelScalar::mul_fast(q_ip, s[(p, r)]),
                            z_jr_h,
                            a_rec,
                        );
                        b_rec = Arithmetic::mul_add(
                            KernelScalar::mul_fast(q_ip, t[(p, r)]),
                            z_jr_h,
                            b_rec,
                        );
                    }
                }
                let mut a_ref = a[(i, j)];
                let mut b_ref = b[(i, j)];
                if let Some(bal) = bal {
                    let fac = bal.row_scale(i) * bal.col_scale(j);
                    a_ref = a_ref.scale(fac);
                    b_ref = b_ref.scale(fac);
                }
                assert!(
                    (a_rec - a_ref).abs() <= tol * scale_a,
                    "A reconstruction err at ({i}, {j})"
                );
                assert!(
                    (b_rec - b_ref).abs() <= tol * scale_b,
                    "B reconstruction err at ({i}, {j})"
                );
            }
        }
    }

    #[test]
    fn reorder_real_f64_f32_mixed_blocks_and_edge_cases() {
        // 6x6 real pencil with 2 real eigenvalues (1, -3) and 2 complex-conjugate pairs
        // (-1 ± 2i, 4 ± 5i), exercising (1,1), (1,2), (2,1), and (2,2) swaps.
        let a = Mat::from_row_major_vec(
            6,
            6,
            vec![
                1.0_f64, 0.4, -0.3, 0.2, 0.1, -0.5, //
                0.0, -1.0, 2.0, 0.6, -0.2, 0.3, //
                0.0, -2.0, -1.0, -0.4, 0.5, -0.1, //
                0.0, 0.0, 0.0, -3.0, 0.7, -0.2, //
                0.0, 0.0, 0.0, 0.0, 4.0, 5.0, //
                0.0, 0.0, 0.0, 0.0, -5.0, 4.0, //
            ],
        )
        .unwrap();
        let b = Mat::from_row_major_vec(
            6,
            6,
            vec![
                1.0_f64, 0.1, -0.2, 0.05, 0.1, 0.0, //
                0.0, 1.0, 0.0, 0.2, -0.1, 0.05, //
                0.0, 0.0, 1.0, -0.1, 0.15, 0.0, //
                0.0, 0.0, 0.0, 1.0, 0.1, -0.1, //
                0.0, 0.0, 0.0, 0.0, 1.0, 0.0, //
                0.0, 0.0, 0.0, 0.0, 0.0, 1.0, //
            ],
        )
        .unwrap();

        let qz = GeneralizedSchur::new(a.view(), b.view()).unwrap();
        assert_qz_invariants(&a, &b, &qz, 1e-11);

        // Select open left half-plane eigenvalues (Re(alpha/beta) < 0): -3 and -1 ± 2i -> m = 3.
        let (reord_lhp, m_lhp) = qz
            .reorder(|alpha, beta| beta > 0.0 && alpha.re < 0.0)
            .unwrap();
        assert_eq!(m_lhp, 3);
        assert_qz_invariants(&a, &b, &reord_lhp, 1e-11);
        for &(alpha, beta) in &reord_lhp.eigenvalues()[..m_lhp] {
            assert!(alpha.re / beta < 0.0);
        }
        for &(alpha, beta) in &reord_lhp.eigenvalues()[m_lhp..] {
            assert!(alpha.re / beta > 0.0);
        }

        // Reorder from `reord_lhp` selecting only the positive-imaginary member of (4 + 5i):
        // guaranteed to execute (2, 2) and (1, 2) swaps, keeping the conjugate pair together -> m = 2.
        let (reord_pair, m_pair) = reord_lhp
            .reorder(|alpha, beta| beta > 0.0 && alpha.re > 2.0 * beta && alpha.im > 0.0)
            .unwrap();
        assert_eq!(m_pair, 2);
        assert_qz_invariants(&a, &b, &reord_pair, 1e-11);
        assert!(reord_pair.eigenvalues()[0].0.re / reord_pair.eigenvalues()[0].1 > 2.0);
        assert!(reord_pair.eigenvalues()[1].0.re / reord_pair.eigenvalues()[1].1 > 2.0);

        // Reorder from `reord_pair` moving real eigenvalue (-3) past leading 2x2 block -> (2, 1) swap.
        let (reord_real_first, m_rf) = reord_pair
            .reorder(|alpha, beta| beta > 0.0 && alpha.re < -2.0 * beta)
            .unwrap();
        assert_eq!(m_rf, 1);
        assert_qz_invariants(&a, &b, &reord_real_first, 1e-11);
        assert!(
            reord_real_first.eigenvalues()[0].0.re / reord_real_first.eigenvalues()[0].1 < -2.0
        );

        // All selected / none selected.
        let (reord_all, m_all) = qz.reorder(|_, _| true).unwrap();
        assert_eq!(m_all, 6);
        assert_qz_invariants(&a, &b, &reord_all, 1e-11);

        let (reord_none, m_none) = qz.reorder(|_, _| false).unwrap();
        assert_eq!(m_none, 0);
        assert_qz_invariants(&a, &b, &reord_none, 1e-11);

        // 0x0 and 1x1 edge cases.
        let empty = Mat::<f64>::zeros(0, 0);
        let qz0 = GeneralizedSchur::new(empty.view(), empty.view()).unwrap();
        let (_, m0) = qz0.reorder(|_, _| true).unwrap();
        assert_eq!(m0, 0);

        let a1 = Mat::from_row_major_vec(1, 1, vec![3.0_f64]).unwrap();
        let b1 = Mat::from_row_major_vec(1, 1, vec![2.0_f64]).unwrap();
        let qz1 = GeneralizedSchur::new(a1.view(), b1.view()).unwrap();
        assert_eq!(qz1.reorder(|_, _| true).unwrap().1, 1);
        assert_eq!(qz1.reorder(|_, _| false).unwrap().1, 0);

        // f32 (1,2)/(2,1)/(2,2) verification.
        let mut a32 = Mat::<f32>::zeros(6, 6);
        let mut b32 = Mat::<f32>::zeros(6, 6);
        for i in 0..6 {
            for j in 0..6 {
                a32[(i, j)] = a[(i, j)] as f32;
                b32[(i, j)] = b[(i, j)] as f32;
            }
        }
        let qz32 = GeneralizedSchur::new(a32.view(), b32.view()).unwrap();
        let (reord32, m32) = qz32
            .reorder(|alpha, beta| beta > 0.0 && alpha.re < 0.0)
            .unwrap();
        assert_eq!(m32, 3);
        assert_qz_invariants(&a32, &b32, &reord32, 1e-4);
    }

    #[test]
    fn reorder_complex_infinite_zero_repeated_and_balanced() {
        // Complex64 with finite, infinite (beta == 0), zero (alpha == 0), and repeated eigenvalues.
        let c = Complex::from_cartesian;
        let a_c = Mat::from_row_major_vec(
            5,
            5,
            vec![
                c(2.0_f64, 1.0),
                c(0.5, -0.3),
                c(0.2, 0.4),
                c(-0.1, 0.2),
                c(0.3, -0.1), //
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(0.7, 0.1),
                c(-0.2, 0.3),
                c(0.1, 0.2), //
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(3.0, -1.0),
                c(0.4, -0.2),
                c(-0.5, 0.1), //
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(2.0, 1.0),
                c(0.6, 0.3), //
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(-4.0, 2.0), //
            ],
        )
        .unwrap();
        let b_c = Mat::from_row_major_vec(
            5,
            5,
            vec![
                c(1.0_f64, 0.0),
                c(0.2, 0.1),
                c(-0.1, 0.2),
                c(0.3, -0.1),
                c(0.0, 0.2), //
                c(0.0, 0.0),
                c(2.0, 0.0),
                c(0.1, -0.2),
                c(0.2, 0.1),
                c(-0.1, 0.0), //
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(0.5, 0.2),
                c(0.2, -0.3), //
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(1.0, 0.0),
                c(0.1, 0.1), //
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(1.0, 0.0), //
            ],
        )
        .unwrap();

        let qz_c = GeneralizedSchur::new(a_c.view(), b_c.view()).unwrap();
        assert_qz_invariants(&a_c, &b_c, &qz_c, 1e-11);

        // Move infinite (beta == 0) and zero (|alpha| < 1e-12) eigenvalues to the front.
        let (reord_inf_zero, m_iz) = qz_c
            .reorder(|alpha, beta| beta <= 1e-12 || alpha.abs() <= 1e-12)
            .unwrap();
        assert_eq!(m_iz, 2);
        assert_qz_invariants(&a_c, &b_c, &reord_inf_zero, 1e-11);
        for &(alpha, beta) in &reord_inf_zero.eigenvalues()[..m_iz] {
            assert!(beta <= 1e-11 || alpha.abs() <= 1e-11);
        }

        // Complex32 smoke check.
        let mut a_c32 = Mat::<Complex<f32>>::zeros(5, 5);
        let mut b_c32 = Mat::<Complex<f32>>::zeros(5, 5);
        for i in 0..5 {
            for j in 0..5 {
                a_c32[(i, j)] =
                    Complex::from_cartesian(a_c[(i, j)].re as f32, a_c[(i, j)].im as f32);
                b_c32[(i, j)] =
                    Complex::from_cartesian(b_c[(i, j)].re as f32, b_c[(i, j)].im as f32);
            }
        }
        let qz_c32 = GeneralizedSchur::new(a_c32.view(), b_c32.view()).unwrap();
        let (reord_c32, m_c32) = qz_c32
            .reorder(|alpha, beta| beta > 1e-5 && alpha.re < 0.0)
            .unwrap();
        assert_eq!(m_c32, 1);
        assert_qz_invariants(&a_c32, &b_c32, &reord_c32, 1e-4);

        // Balanced real pencil reordering preserves balance metadata and D_r A D_c = Q S Z^T.
        let a_bal = Mat::from_row_major_vec(
            3,
            3,
            vec![
                1e-6_f64, 0.5, -0.2, //
                0.0, -2.0, 3.0, //
                0.0, -3.0, -2.0, //
            ],
        )
        .unwrap();
        let b_bal = Mat::from_row_major_vec(
            3,
            3,
            vec![
                1e-6_f64, 0.1, -0.1, //
                0.0, 1.0, 0.0, //
                0.0, 0.0, 1.0, //
            ],
        )
        .unwrap();
        let qz_bal = GeneralizedSchur::new_with_options(
            a_bal.view(),
            b_bal.view(),
            QzOptions::default().balance(true),
        )
        .unwrap();
        let (reord_bal, m_bal) = qz_bal
            .reorder(|alpha, beta| beta > 0.0 && alpha.re < 0.0)
            .unwrap();
        assert_eq!(m_bal, 2);
        assert_eq!(reord_bal.balance(), qz_bal.balance());
        assert_qz_invariants(&a_bal, &b_bal, &reord_bal, 1e-11);
    }

    #[test]
    fn deflating_subspace_sep_exact_bounds_and_validation() {
        // Exact 2x2 diagonal pencil: S = diag(1, 3), T = I_2 -> Dif_F = 2 - sqrt(2).
        let a2 = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 0.0, 0.0, 3.0]).unwrap();
        let b2 = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap();
        let qz2 = GeneralizedSchur::new(a2.view(), b2.view()).unwrap();
        assert_eq!(qz2.deflating_subspace_sep(0).unwrap(), f64::MAX);
        assert_eq!(qz2.deflating_subspace_sep(2).unwrap(), f64::MAX);
        assert!(matches!(
            qz2.deflating_subspace_sep(3),
            Err(SolveError::InvalidOption { .. })
        ));
        let sep2 = qz2.deflating_subspace_sep(1).unwrap();
        let exact2 = 2.0_f64 - 2.0_f64.sqrt();
        assert!((sep2 - exact2).abs() < 1e-12, "got {sep2}, want {exact2}");

        // Shared eigenvalue -> separation is 0.
        let a_rep = Mat::from_row_major_vec(2, 2, vec![2.0_f64, 0.0, 0.0, 2.0]).unwrap();
        let qz_rep = GeneralizedSchur::new(a_rep.view(), b2.view()).unwrap();
        assert!(qz_rep.deflating_subspace_sep(1).unwrap() <= 1e-14);

        // Splitting a real 2x2 block returns InvalidOption.
        let a_blk = Mat::from_row_major_vec(
            3,
            3,
            vec![
                0.0_f64, 2.0, 0.3, //
                -2.0, 0.0, -0.1, //
                0.0, 0.0, 5.0, //
            ],
        )
        .unwrap();
        let b_blk = Mat::identity(3);
        let qz_blk = GeneralizedSchur::new(a_blk.view(), b_blk.view()).unwrap();
        let (qz_blk, m_blk) = qz_blk
            .reorder(|alpha, beta| beta > 0.0 && alpha.im.abs() > 0.5 * beta)
            .unwrap();
        assert_eq!(m_blk, 2);
        assert!(matches!(
            qz_blk.deflating_subspace_sep(1),
            Err(SolveError::InvalidOption { .. })
        ));
        let sep_well = qz_blk.deflating_subspace_sep(2).unwrap();
        assert!(
            sep_well > 0.5 && sep_well.is_finite(),
            "sep_well = {sep_well}"
        );

        // Close eigenvalues yield proportionally smaller separation than well-separated ones.
        let a_close = Mat::from_row_major_vec(
            4,
            4,
            vec![
                1.0_f64, 0.2, 0.1, 0.0, //
                0.0, 2.0, 0.3, -0.1, //
                0.0, 0.0, 2.001, 0.2, //
                0.0, 0.0, 0.0, 10.0, //
            ],
        )
        .unwrap();
        let b_close = Mat::identity(4);
        let qz_close = GeneralizedSchur::new(a_close.view(), b_close.view()).unwrap();
        let sep_close = qz_close.deflating_subspace_sep(2).unwrap();
        assert!(
            sep_close > 0.0 && sep_close < 2e-3,
            "expected small separation ~1e-3, got {sep_close}"
        );

        // Complex64 multi-block deflating subspace separation check.
        let c = Complex::from_cartesian;
        let a_cmplx = Mat::from_row_major_vec(
            3,
            3,
            vec![
                c(1.0_f64, 1.0),
                c(0.2, -0.1),
                c(0.1, 0.3), //
                c(0.0, 0.0),
                c(1.0, -1.0),
                c(-0.2, 0.2), //
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(5.0, 0.5), //
            ],
        )
        .unwrap();
        let b_cmplx = Mat::<Complex<f64>>::identity(3);
        let qz_cmplx = GeneralizedSchur::new(a_cmplx.view(), b_cmplx.view()).unwrap();
        let sep_cmplx = qz_cmplx.deflating_subspace_sep(2).unwrap();
        assert!(
            sep_cmplx > 0.5 && sep_cmplx.is_finite(),
            "sep_cmplx = {sep_cmplx}"
        );
    }
}
