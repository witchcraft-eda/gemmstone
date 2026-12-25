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
    _marker: std::marker::PhantomData<R>,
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
            _marker: std::marker::PhantomData,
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
        _marker: std::marker::PhantomData,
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
    let base_scale = scale_s.max(scale_t).max(T::Real::ONE);
    let overflow_cap = T::Real::from_f64(1e100);
    let mut out = Mat::<Complex<T::Real>>::zeros(n, n);
    let mut y = vec![Complex::<T::Real>::ZERO; n];
    let mut col_vec = vec![Complex::<T::Real>::ZERO; n];

    for (b_idx, &(j, nb)) in blocks.iter().enumerate() {
        let (alpha, beta_r) = eigenvalues[j];
        let beta = Complex::from_cartesian(beta_r, T::Real::ZERO);
        let pair_scale = (beta_r * scale_s + alpha.abs() * scale_t).max(base_scale);
        let smin = (T::Real::EPSILON * pair_scale).max(T::Real::MIN_POSITIVE);
        let j_end = j + nb;
        y[..j_end].fill(Complex::ZERO);

        if nb == 1 {
            y[j] = Complex::ONE;
        } else {
            // Solve (beta * S_jj - alpha * T_jj) [v0, v1] = 0
            let m00 = beta * qz_to_complex(s[(j, j)]) - alpha * qz_to_complex(t[(j, j)]);
            let m01 = beta * qz_to_complex(s[(j, j + 1)]) - alpha * qz_to_complex(t[(j, j + 1)]);
            let m10 = beta * qz_to_complex(s[(j + 1, j)]) - alpha * qz_to_complex(t[(j + 1, j)]);
            let m11 =
                beta * qz_to_complex(s[(j + 1, j + 1)]) - alpha * qz_to_complex(t[(j + 1, j + 1)]);
            let v2 = qz_2x2_nullvector(m00, m01, m10, m11);
            y[j] = v2[0];
            y[j + 1] = v2[1];
        }

        for &(k, nk) in blocks[..b_idx].iter().rev() {
            if nk == 1 {
                let mut rhs = Complex::<T::Real>::ZERO;
                for (m, &ym) in y.iter().enumerate().take(j_end).skip(k + 1) {
                    let c_km = beta * qz_to_complex(s[(k, m)]) - alpha * qz_to_complex(t[(k, m)]);
                    rhs = Arithmetic::mul_add(-c_km, ym, rhs);
                }
                let mut diag = beta * qz_to_complex(s[(k, k)]) - alpha * qz_to_complex(t[(k, k)]);
                if diag.abs() < smin {
                    diag = Complex::from_cartesian(smin, T::Real::ZERO);
                }
                y[k] = KernelScalar::div_fast(rhs, diag);
            } else {
                let mut rhs = [Complex::<T::Real>::ZERO; 2];
                for (m, &ym) in y.iter().enumerate().take(j_end).skip(k + 2) {
                    let c0 = beta * qz_to_complex(s[(k, m)]) - alpha * qz_to_complex(t[(k, m)]);
                    let c1 =
                        beta * qz_to_complex(s[(k + 1, m)]) - alpha * qz_to_complex(t[(k + 1, m)]);
                    rhs[0] = Arithmetic::mul_add(-c0, ym, rhs[0]);
                    rhs[1] = Arithmetic::mul_add(-c1, ym, rhs[1]);
                }
                let sys = [
                    [
                        beta * qz_to_complex(s[(k, k)]) - alpha * qz_to_complex(t[(k, k)]),
                        beta * qz_to_complex(s[(k, k + 1)]) - alpha * qz_to_complex(t[(k, k + 1)]),
                    ],
                    [
                        beta * qz_to_complex(s[(k + 1, k)]) - alpha * qz_to_complex(t[(k + 1, k)]),
                        beta * qz_to_complex(s[(k + 1, k + 1)])
                            - alpha * qz_to_complex(t[(k + 1, k + 1)]),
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
    let base_scale = scale_s.max(scale_t).max(T::Real::ONE);
    let overflow_cap = T::Real::from_f64(1e100);
    let mut out = Mat::<Complex<T::Real>>::zeros(n, n);
    let mut w = vec![Complex::<T::Real>::ZERO; n];
    let mut col_vec = vec![Complex::<T::Real>::ZERO; n];

    for (b_idx, &(j, nb)) in blocks.iter().enumerate() {
        let (alpha, beta_r) = eigenvalues[j];
        let alpha_c = alpha.conj();
        let beta = Complex::from_cartesian(beta_r, T::Real::ZERO);
        let pair_scale = (beta_r * scale_s + alpha.abs() * scale_t).max(base_scale);
        let smin = (T::Real::EPSILON * pair_scale).max(T::Real::MIN_POSITIVE);
        w[j..n].fill(Complex::ZERO);

        if nb == 1 {
            w[j] = Complex::ONE;
        } else {
            // Solve (beta * S_jj^H - conj(alpha) * T_jj^H) [w0, w1] = 0
            let m00 =
                beta * qz_to_complex(s[(j, j)]).conj() - alpha_c * qz_to_complex(t[(j, j)]).conj();
            let m01 = beta * qz_to_complex(s[(j + 1, j)]).conj()
                - alpha_c * qz_to_complex(t[(j + 1, j)]).conj();
            let m10 = beta * qz_to_complex(s[(j, j + 1)]).conj()
                - alpha_c * qz_to_complex(t[(j, j + 1)]).conj();
            let m11 = beta * qz_to_complex(s[(j + 1, j + 1)]).conj()
                - alpha_c * qz_to_complex(t[(j + 1, j + 1)]).conj();
            let w2 = qz_2x2_nullvector(m00, m01, m10, m11);
            w[j] = w2[0];
            w[j + 1] = w2[1];
        }

        for &(k, nk) in &blocks[b_idx + 1..] {
            if nk == 1 {
                let mut rhs = Complex::<T::Real>::ZERO;
                for (m, &wm) in w.iter().enumerate().take(k).skip(j) {
                    let c_mk = beta * qz_to_complex(s[(m, k)]).conj()
                        - alpha_c * qz_to_complex(t[(m, k)]).conj();
                    rhs = Arithmetic::mul_add(-c_mk, wm, rhs);
                }
                let mut diag = beta * qz_to_complex(s[(k, k)]).conj()
                    - alpha_c * qz_to_complex(t[(k, k)]).conj();
                if diag.abs() < smin {
                    diag = Complex::from_cartesian(smin, T::Real::ZERO);
                }
                w[k] = KernelScalar::div_fast(rhs, diag);
            } else {
                let mut rhs = [Complex::<T::Real>::ZERO; 2];
                for (m, &wm) in w.iter().enumerate().take(k).skip(j) {
                    let c0 = beta * qz_to_complex(s[(m, k)]).conj()
                        - alpha_c * qz_to_complex(t[(m, k)]).conj();
                    let c1 = beta * qz_to_complex(s[(m, k + 1)]).conj()
                        - alpha_c * qz_to_complex(t[(m, k + 1)]).conj();
                    rhs[0] = Arithmetic::mul_add(-c0, wm, rhs[0]);
                    rhs[1] = Arithmetic::mul_add(-c1, wm, rhs[1]);
                }
                let sys = [
                    [
                        beta * qz_to_complex(s[(k, k)]).conj()
                            - alpha_c * qz_to_complex(t[(k, k)]).conj(),
                        beta * qz_to_complex(s[(k + 1, k)]).conj()
                            - alpha_c * qz_to_complex(t[(k + 1, k)]).conj(),
                    ],
                    [
                        beta * qz_to_complex(s[(k, k + 1)]).conj()
                            - alpha_c * qz_to_complex(t[(k, k + 1)]).conj(),
                        beta * qz_to_complex(s[(k + 1, k + 1)]).conj()
                            - alpha_c * qz_to_complex(t[(k + 1, k + 1)]).conj(),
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
}
