//! Polynomial (`PEP`) and nonlinear (`NEP`) dense eigensolvers.
//!
//! - [`solve_pep`] / [`solve_pep_with_options`] solves polynomial eigenvalue problems
//!   `P(λ) x = (∑_{k=0}^d λ^k A_k) x = 0` via scalar-balanced first companion linearization
//!   and dense generalized Schur (`QZ`) decomposition, reporting Tisseur (2000) polynomial
//!   backward errors and full homogeneous `(α, β)` pairs.
//! - [`solve_nep_newton`] refines an eigenpair of an analytic nonlinear matrix function
//!   `T(λ) x = 0` using safeguarded Ruhe residual inverse iteration (Newton's method).
//! - [`solve_nep_contour`] extracts all eigenvalues and eigenvectors of `T(λ) x = 0` inside an
//!   elliptical contour simultaneously using Beyn's (2012) contour-integral method.
#![forbid(unsafe_code)]

use crate::error::SolveError;
use crate::lu::{Lu, LuOptions};
use crate::mat::Mat;
use crate::spectral::eigen::{Eigen, GeneralizedEigen};
use crate::spectral::qz::QzOptions;
use crate::spectral::svd::{Svd, SvdJob};
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;
use gemmstone_core::{
    Arithmetic, Complex, Elementary, Float, KernelReal, KernelScalar, Magnitude, MatrixView,
    Scaled, VectorView, Zero,
};

const DEFAULT_PEP_INFINITE_TOL: f64 = 1e-12;
const DEFAULT_NEP_NEWTON_MAX_ITERS: usize = 50;
const DEFAULT_NEP_NEWTON_TOL: f64 = 1e-12;
const DEFAULT_NEP_NEWTON_MIN_STEP: f64 = 1e-15;
const DEFAULT_NEP_CONTOUR_NODES: usize = 32;
const DEFAULT_NEP_CONTOUR_PROBE_COLS: usize = 8;
const DEFAULT_NEP_CONTOUR_RANK_TOL: f64 = 1e-10;
const DEFAULT_NEP_CONTOUR_SEED: u64 = 0x5EED_BE70_0000_0001;
const MAX_HANKEL_ORDER: usize = 4;
const NUM_CONTOUR_MOMENTS: usize = 2 * MAX_HANKEL_ORDER;

/// Configuration options for [`solve_pep_with_options`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PepOptions {
    /// Apply Betcke / Fan–Lin–Van Dooren scalar eigenvalue scaling `λ = α μ` with
    /// `α = (‖A_0‖_F / ‖A_d‖_F)^{1/d}` and coefficient normalization before companion
    /// linearization (`true` by default).
    pub balance: bool,
    /// Relative threshold on `β_j / max_k β_k` used to separate finite eigenvalues from infinite
    /// eigenvalues when `A_d` is singular (`1e-12` by default).
    pub infinite_tol: f64,
}

impl Default for PepOptions {
    #[inline]
    fn default() -> Self {
        Self {
            balance: true,
            infinite_tol: DEFAULT_PEP_INFINITE_TOL,
        }
    }
}

impl PepOptions {
    /// Return a copy with scalar eigenvalue and pencil balancing enabled or disabled.
    #[inline]
    pub fn with_balance(mut self, balance: bool) -> Self {
        self.balance = balance;
        self
    }

    /// Return a copy with the finite/infinite denominator tolerance set to `infinite_tol`.
    #[inline]
    pub fn with_infinite_tol(mut self, infinite_tol: f64) -> Self {
        self.infinite_tol = infinite_tol;
        self
    }

    /// Validate all option fields.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `infinite_tol` is negative or non-finite.
    pub fn validate(&self) -> Result<(), SolveError> {
        if !self.infinite_tol.is_finite() || self.infinite_tol < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "infinite_tol",
                requirement: "finite and nonnegative",
            });
        }

        Ok(())
    }
}

/// Solution of a dense polynomial eigenvalue problem `P(λ) x = (∑_{k=0}^d λ^k A_k) x = 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct PepResult<R: KernelReal> {
    /// Finite eigenvalues `λ_j = α_j / β_j` satisfying `β_j > infinite_tol * max_k β_k`.
    pub eigenvalues: Vec<Complex<R>>,
    /// All `d * n` homogeneous generalized eigenvalue numerators `α_j` from the companion pencil.
    pub alpha: Vec<Complex<R>>,
    /// All `d * n` homogeneous generalized eigenvalue denominators `β_j >= 0` from the companion
    /// pencil (entries near zero indicate infinite eigenvalues).
    pub beta: Vec<R>,
    /// Unit-2-norm right eigenvector matrix (`n × k`), where column `j` corresponds to
    /// `eigenvalues[j]`.
    pub eigenvectors: Mat<Complex<R>>,
    /// Tisseur (2000) polynomial backward error
    /// `‖P(λ_j) x_j‖₂ / ((∑_{k=0}^d |λ_j|^k ‖A_k‖_F) ‖x_j‖₂)` for each finite eigenpair.
    pub backward_errors: Vec<f64>,
}

/// Solve the dense polynomial eigenvalue problem `P(λ) x = (∑_{k=0}^d λ^k A_k) x = 0` with
/// default [`PepOptions`].
///
/// `coeffs` supplies `[A_0, A_1, ..., A_d]` in ascending degree order (`coeffs.len() >= 2`).
///
/// # Errors
///
/// Returns [`SolveError`] if `coeffs.len() < 2`, any coefficient matrix is non-square, dimensions
/// differ across coefficients, any entry is non-finite, or the underlying generalized
/// eigensolver fails to converge or overflows.
pub fn solve_pep<T: KernelScalar>(
    coeffs: &[MatrixView<'_, T>],
) -> Result<PepResult<T::Real>, SolveError> {
    solve_pep_with_options(coeffs, PepOptions::default())
}

/// Solve the dense polynomial eigenvalue problem `P(λ) x = (∑_{k=0}^d λ^k A_k) x = 0` with
/// explicit [`PepOptions`].
///
/// `coeffs` supplies `[A_0, A_1, ..., A_d]` in ascending degree order (`coeffs.len() >= 2`).
///
/// # Errors
///
/// Returns [`SolveError`] if `options` fails validation, `coeffs.len() < 2`, any coefficient
/// matrix is non-square, dimensions differ across coefficients, any entry is non-finite, or the
/// underlying generalized eigensolver fails to converge or overflows.
pub fn solve_pep_with_options<T: KernelScalar>(
    coeffs: &[MatrixView<'_, T>],
    options: PepOptions,
) -> Result<PepResult<T::Real>, SolveError> {
    options.validate()?;

    if coeffs.len() < 2 {
        return Err(SolveError::InvalidOption {
            name: "coeffs",
            requirement: "at least 2 coefficient matrices (degree >= 1)",
        });
    }

    let degree = coeffs.len() - 1;
    let first = coeffs[0];

    if first.nrows() != first.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = first.nrows();

    for mat in coeffs {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        if mat.shape() != (n, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: mat.shape(),
            });
        }
    }

    if n == 0 {
        return Ok(PepResult {
            eigenvalues: Vec::new(),
            alpha: Vec::new(),
            beta: Vec::new(),
            eigenvectors: Mat::zeros(0, 0),
            backward_errors: Vec::new(),
        });
    }

    let mut frob_norms = Vec::with_capacity(coeffs.len());

    for mat in coeffs {
        frob_norms.push(frobenius_norm_f64(*mat)?);
    }

    let (alpha_scale, coeff_scales) = compute_pep_scaling::<T::Real>(&frob_norms, options.balance);
    let qz_opts = QzOptions::default().balance(options.balance);

    let (l0, l1) = build_companion_pencil(coeffs, &coeff_scales)?;
    let geig = GeneralizedEigen::new_with_options(l0.view(), l1.view(), qz_opts)?;
    let raw_pairs = geig.eigenvalues();
    let comp_vecs = geig.eigenvectors();
    let total = degree * n;

    let mut max_raw_beta = T::Real::ZERO;

    for &(_, b) in raw_pairs {
        if b > max_raw_beta {
            max_raw_beta = b;
        }
    }

    let (alpha_all, beta_all) = unscale_homogeneous_pairs::<T::Real>(raw_pairs, alpha_scale);
    let beta_threshold =
        Scaled::new(T::Real::from_f64(options.infinite_tol)).product(Scaled::new(max_raw_beta));
    let alpha_scale_r = T::Real::from_f64(alpha_scale);

    let mut finite_indices = Vec::with_capacity(total);
    let mut eigenvalues = Vec::with_capacity(total);

    for (j, &(raw_a, raw_b)) in raw_pairs.iter().enumerate() {
        let is_finite_eig = max_raw_beta > T::Real::ZERO
            && raw_b > T::Real::ZERO
            && Scaled::new(raw_b).abs_greater_than(beta_threshold);

        if !is_finite_eig {
            continue;
        }

        let mu = Complex::from_cartesian(
            KernelScalar::div_fast(raw_a.re, raw_b),
            KernelScalar::div_fast(raw_a.im, raw_b),
        );
        let lam_re = Scaled::new(mu.re)
            .product(Scaled::new(alpha_scale_r))
            .rounded();
        let lam_im = Scaled::new(mu.im)
            .product(Scaled::new(alpha_scale_r))
            .rounded();
        let lam = Complex::from_cartesian(lam_re, lam_im);

        if !lam.is_finite() {
            continue;
        }

        finite_indices.push((j, mu));
        eigenvalues.push(lam);
    }

    let num_finite = finite_indices.len();
    let mut eigenvectors = Mat::<Complex<T::Real>>::zeros(n, num_finite);
    let mut backward_errors = Vec::with_capacity(num_finite);

    for (col_idx, &(comp_col, mu)) in finite_indices.iter().enumerate() {
        let block = select_companion_block(comp_vecs, comp_col, n, degree, mu);
        let row_offset = block * n;
        let mut col_norm_sq = 0.0_f64;

        for i in 0..n {
            let v = comp_vecs[(row_offset + i, comp_col)];
            let vr = v.re.to_f64();
            let vi = v.im.to_f64();
            col_norm_sq += vr * vr + vi * vi;
        }

        let col_norm = Elementary::sqrt(col_norm_sq);
        let mut vec_f64 = vec![Complex::<f64>::ZERO; n];

        if col_norm > 0.0 && col_norm.is_finite() {
            let inv_norm = 1.0 / col_norm;

            for i in 0..n {
                let v = comp_vecs[(row_offset + i, comp_col)];
                let scaled = Complex::new(v.re.to_f64() * inv_norm, v.im.to_f64() * inv_norm);
                vec_f64[i] = scaled;
                eigenvectors[(i, col_idx)] = Complex::from_cartesian(
                    T::Real::from_f64(scaled.re),
                    T::Real::from_f64(scaled.im),
                );
            }
        } else {
            vec_f64[0] = Complex::ONE;
            eigenvectors[(0, col_idx)] = Complex::ONE;
        }

        let lam = eigenvalues[col_idx];
        let lam_f64 = Complex::new(lam.re.to_f64(), lam.im.to_f64());
        let berr = polynomial_backward_error(coeffs, &frob_norms, lam_f64, &vec_f64);
        backward_errors.push(berr);
    }

    Ok(PepResult {
        eigenvalues,
        alpha: alpha_all,
        beta: beta_all,
        eigenvectors,
        backward_errors,
    })
}

fn frobenius_norm_f64<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<f64, SolveError> {
    let (m, n) = mat.shape();
    let mut scale = 0.0_f64;
    let mut ssq = 1.0_f64;

    for i in 0..m {
        for j in 0..n {
            let v = mat[(i, j)];

            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let mag = v.abs().to_f64();

            if mag == 0.0 {
                continue;
            }

            if scale < mag {
                let ratio = scale / mag;
                ssq = 1.0 + ssq * ratio * ratio;
                scale = mag;
            } else {
                let ratio = mag / scale;
                ssq += ratio * ratio;
            }
        }
    }

    Ok(if scale == 0.0 {
        0.0
    } else {
        scale * Elementary::sqrt(ssq)
    })
}

fn compute_pep_scaling<R: KernelReal>(frob_norms: &[f64], balance: bool) -> (f64, Vec<f64>) {
    let count = frob_norms.len();

    if !balance {
        return (1.0, vec![1.0; count]);
    }

    let first_nz = frob_norms.iter().position(|&v| v > 0.0);
    let last_nz = frob_norms.iter().rposition(|&v| v > 0.0);

    let alpha = match (first_nz, last_nz) {
        (Some(lo), Some(hi)) if hi > lo => {
            let ratio = frob_norms[lo] / frob_norms[hi];
            let exp = 1.0 / ((hi - lo) as f64);
            let candidate = Elementary::powf(ratio, exp);

            if candidate.is_finite() && candidate > 0.0 {
                candidate
            } else {
                1.0
            }
        }
        _ => 1.0,
    };

    let mut scaled_norms = Vec::with_capacity(count);
    let mut max_scaled = 0.0_f64;

    for (k, &norm_k) in frob_norms.iter().enumerate() {
        let ak = Elementary::powf(alpha, k as f64);
        let sn = norm_k * ak;

        if !sn.is_finite() {
            return (1.0, vec![1.0; count]);
        }

        if sn > max_scaled {
            max_scaled = sn;
        }

        scaled_norms.push(ak);
    }

    let gamma = if max_scaled > 0.0 && max_scaled.is_finite() {
        1.0 / max_scaled
    } else {
        1.0
    };

    let mut coeff_scales = Vec::with_capacity(count);

    for (k, &ak) in scaled_norms.iter().enumerate() {
        let s = gamma * ak;
        let sr = R::from_f64(s);

        if !s.is_finite() || !sr.is_finite() || (sr == R::ZERO && frob_norms[k] > 0.0) {
            return (1.0, vec![1.0; count]);
        }

        coeff_scales.push(s);
    }

    (alpha, coeff_scales)
}

fn build_companion_pencil<T: KernelScalar>(
    coeffs: &[MatrixView<'_, T>],
    coeff_scales: &[f64],
) -> Result<(Mat<T>, Mat<T>), SolveError> {
    let degree = coeffs.len() - 1;
    let n = coeffs[0].nrows();
    let total = degree * n;

    let mut l0 = Mat::<T>::zeros(total, total);
    let mut l1 = Mat::<T>::zeros(total, total);

    // Upper block-superdiagonal identities in L0 and leading diagonal identities in L1.
    for blk in 0..(degree - 1) {
        let row_off = blk * n;
        let col_off = (blk + 1) * n;

        for i in 0..n {
            l0[(row_off + i, col_off + i)] = T::ONE;
            l1[(row_off + i, row_off + i)] = T::ONE;
        }
    }

    let bottom_row = (degree - 1) * n;

    for blk in 0..degree {
        let col_off = blk * n;
        let scale = T::Real::from_f64(coeff_scales[blk]);
        let mat = coeffs[blk];

        for i in 0..n {
            for j in 0..n {
                let val = -(mat[(i, j)].scale(scale));

                if !val.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                l0[(bottom_row + i, col_off + j)] = val;
            }
        }
    }

    let lead_scale = T::Real::from_f64(coeff_scales[degree]);
    let lead = coeffs[degree];

    for i in 0..n {
        for j in 0..n {
            let val = lead[(i, j)].scale(lead_scale);

            if !val.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            l1[(bottom_row + i, bottom_row + j)] = val;
        }
    }

    Ok((l0, l1))
}

fn unscale_homogeneous_pairs<R: KernelReal>(
    raw_pairs: &[(Complex<R>, R)],
    alpha_scale: f64,
) -> (Vec<Complex<R>>, Vec<R>) {
    let len = raw_pairs.len();
    let mut alpha_out = Vec::with_capacity(len);
    let mut beta_out = Vec::with_capacity(len);

    if len == 0 {
        return (alpha_out, beta_out);
    }

    // Choose a single uniform factor `c` so `alpha_j = (c * alpha_scale) * raw_a` and
    // `beta_j = c * raw_b` stay well-scaled while preserving every ratio `alpha_j / beta_j` and
    // every relative weight `beta_j / max_k beta_k`.
    let mut max_a = 0.0_f64;
    let mut max_b = 0.0_f64;

    for &(a, b) in raw_pairs {
        let ma = a.abs().to_f64();
        let mb = b.to_f64();

        if ma > max_a {
            max_a = ma;
        }

        if mb > max_b {
            max_b = mb;
        }
    }

    let safe_limit = R::MAX.to_f64() * 0.25;
    let needs_rescaling =
        (max_a * alpha_scale > safe_limit) || (alpha_scale < 1.0 && max_a * alpha_scale == 0.0);

    let c = if needs_rescaling {
        let denom = Float::max(max_a * alpha_scale, max_b);

        if denom > 0.0 && denom.is_finite() {
            1.0 / denom
        } else {
            1.0
        }
    } else {
        1.0
    };

    let ca = c * alpha_scale;

    for &(a, b) in raw_pairs {
        let are = Scaled::new(a.re.to_f64())
            .product(Scaled::new(ca))
            .rounded();
        let aim = Scaled::new(a.im.to_f64())
            .product(Scaled::new(ca))
            .rounded();
        let bv = Scaled::new(b.to_f64()).product(Scaled::new(c)).rounded();

        alpha_out.push(Complex::from_cartesian(R::from_f64(are), R::from_f64(aim)));
        beta_out.push(R::from_f64(Float::max(bv, 0.0)));
    }

    (alpha_out, beta_out)
}

fn select_companion_block<R: KernelReal>(
    comp_vecs: MatrixView<'_, Complex<R>>,
    comp_col: usize,
    n: usize,
    degree: usize,
    mu: Complex<R>,
) -> usize {
    if degree == 1 {
        return 0;
    }

    let preferred = if mu.abs().to_f64() <= 1.0 {
        0
    } else {
        degree - 1
    };

    let block_norm_sq = |blk: usize| -> f64 {
        let offset = blk * n;
        let mut sum = 0.0_f64;

        for i in 0..n {
            let v = comp_vecs[(offset + i, comp_col)];
            let vr = v.re.to_f64();
            let vi = v.im.to_f64();
            sum += vr * vr + vi * vi;
        }

        sum
    };

    let pref_norm = block_norm_sq(preferred);

    if pref_norm > 0.0 && pref_norm.is_finite() {
        return preferred;
    }

    let mut best_blk = preferred;
    let mut best_norm = pref_norm;

    for blk in 0..degree {
        let bn = block_norm_sq(blk);

        if bn > best_norm {
            best_norm = bn;
            best_blk = blk;
        }
    }

    best_blk
}

fn polynomial_backward_error<T: KernelScalar>(
    coeffs: &[MatrixView<'_, T>],
    frob_norms: &[f64],
    lambda: Complex<f64>,
    x: &[Complex<f64>],
) -> f64 {
    let degree = coeffs.len() - 1;
    let n = x.len();
    let lam_abs = Float::hypot(lambda.re, lambda.im);
    let x_norm = vec_norm_2(x);

    if x_norm == 0.0 {
        return 0.0;
    }

    let mut acc = vec![Complex::<f64>::ZERO; n];
    let mut denom = 0.0_f64;

    if lam_abs <= 1.0 {
        for k in (0..=degree).rev() {
            denom = denom * lam_abs + frob_norms[k];
            let mat = coeffs[k];

            for (i, slot) in acc.iter_mut().enumerate() {
                let mut row_dot = Complex::<f64>::ZERO;

                for (j, &xj) in x.iter().enumerate() {
                    let aij = to_c64(mat[(i, j)]);
                    row_dot = Arithmetic::mul_add(aij, xj, row_dot);
                }

                *slot = Arithmetic::mul_add(lambda, *slot, row_dot);
            }
        }
    } else {
        let inv_lam = KernelScalar::div_fast(Complex::ONE, lambda);
        let inv_abs = Float::hypot(inv_lam.re, inv_lam.im);

        for k in 0..=degree {
            denom = denom * inv_abs + frob_norms[k];
            let mat = coeffs[k];

            for (i, slot) in acc.iter_mut().enumerate() {
                let mut row_dot = Complex::<f64>::ZERO;

                for (j, &xj) in x.iter().enumerate() {
                    let aij = to_c64(mat[(i, j)]);
                    row_dot = Arithmetic::mul_add(aij, xj, row_dot);
                }

                *slot = Arithmetic::mul_add(inv_lam, *slot, row_dot);
            }
        }
    }

    let res_norm = vec_norm_2(&acc);
    let total_denom = denom * x_norm;

    if total_denom == 0.0 {
        0.0
    } else {
        res_norm / total_denom
    }
}

/// Configuration options for [`solve_nep_newton`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NepNewtonOptions {
    /// Maximum number of nonlinear inverse iterations (`50` by default, must be `>= 1`).
    pub max_iterations: usize,
    /// Relative residual stopping tolerance `‖T(λ) v‖₂ / (‖T(λ)‖_F ‖v‖₂) <= tol` (`1e-12` by default).
    pub tol: f64,
    /// Minimum relative eigenvalue step size before declaring stagnation (`1e-15` by default).
    pub min_step: f64,
}

impl Default for NepNewtonOptions {
    #[inline]
    fn default() -> Self {
        Self {
            max_iterations: DEFAULT_NEP_NEWTON_MAX_ITERS,
            tol: DEFAULT_NEP_NEWTON_TOL,
            min_step: DEFAULT_NEP_NEWTON_MIN_STEP,
        }
    }
}

impl NepNewtonOptions {
    /// Return a copy with `max_iterations` updated.
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Return a copy with relative residual tolerance `tol` updated.
    #[inline]
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Return a copy with stagnation step tolerance `min_step` updated.
    #[inline]
    pub fn with_min_step(mut self, min_step: f64) -> Self {
        self.min_step = min_step;
        self
    }

    /// Validate all option fields.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `max_iterations == 0`, `tol` is not finite and
    /// strictly positive, or `min_step` is negative or non-finite.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.max_iterations == 0 {
            return Err(SolveError::InvalidOption {
                name: "max_iterations",
                requirement: "at least 1",
            });
        }

        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(SolveError::InvalidOption {
                name: "tol",
                requirement: "finite and strictly positive",
            });
        }

        if !self.min_step.is_finite() || self.min_step < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "min_step",
                requirement: "finite and nonnegative",
            });
        }

        Ok(())
    }
}

/// Converged or final iterate returned by [`solve_nep_newton`].
#[derive(Clone, Debug, PartialEq)]
pub struct NepEigenpair {
    /// Computed nonlinear eigenvalue `λ`.
    pub eigenvalue: Complex<f64>,
    /// Unit-2-norm right eigenvector `v` satisfying `T(λ) v ≈ 0`.
    pub eigenvector: Vec<Complex<f64>>,
    /// Relative nonlinear residual `‖T(λ) v‖₂ / (‖T(λ)‖_F ‖v‖₂)`.
    pub residual: f64,
    /// Number of Newton / inverse iterations performed.
    pub iterations: usize,
    /// `true` if `residual <= options.tol`.
    pub converged: bool,
}

/// Solve an analytic nonlinear eigenvalue problem `T(λ) v = 0` near initial guess `lambda0`
/// using safeguarded Ruhe residual inverse iteration (nonlinear Rayleigh–Newton).
///
/// If `v0` is `None`, the initial eigenvector is extracted from the smallest right singular
/// vector of `T(lambda0)`.
///
/// # Errors
///
/// Returns [`SolveError`] if `n == 0`, `lambda0` or `v0` is non-finite, `v0` has mismatched
/// length or zero norm, `options` fails validation, `eval_t` or `eval_dt` returns a matrix of
/// shape other than `(n, n)` or containing non-finite entries, or internal linear solves fail.
pub fn solve_nep_newton<F, DF>(
    n: usize,
    mut eval_t: F,
    mut eval_dt: DF,
    lambda0: Complex<f64>,
    v0: Option<&[Complex<f64>]>,
    options: NepNewtonOptions,
) -> Result<NepEigenpair, SolveError>
where
    F: FnMut(Complex<f64>) -> Mat<Complex<f64>>,
    DF: FnMut(Complex<f64>) -> Mat<Complex<f64>>,
{
    options.validate()?;

    if n == 0 {
        return Err(SolveError::InvalidOption {
            name: "n",
            requirement: "at least 1",
        });
    }

    if !lambda0.is_finite() {
        return Err(SolveError::NonFinite);
    }

    let mut lambda = lambda0;
    let mut t_mat = eval_t(lambda);
    validate_nep_matrix(t_mat.view(), n)?;

    let mut v = match v0 {
        Some(slice) => {
            if slice.len() != n {
                return Err(SolveError::DimensionMismatch {
                    expected: (n, 1),
                    actual: (slice.len(), 1),
                });
            }

            for &entry in slice {
                if !entry.is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }

            let norm = vec_norm_2(slice);

            if norm == 0.0 || !norm.is_finite() {
                return Err(SolveError::InvalidOption {
                    name: "v0",
                    requirement: "nonzero norm",
                });
            }

            let inv = 1.0 / norm;
            slice.iter().map(|&z| z.scale(inv)).collect::<Vec<_>>()
        }
        None => smallest_right_singular_vector(t_mat.view())?,
    };

    // For 1×1 scalar problems `T(λ) = [t(λ)]`, `‖T(λ) v‖₂ / (‖T(λ)‖_F ‖v‖₂)` is identically 1
    // for every nonzero `t(λ)` regardless of how close `t(λ)` is to zero; anchor the denominator
    // with the initial/derivative scale so residual descent and convergence are architecture-independent.
    let mut scalar_scale_floor = if n == 1 {
        frobenius_norm_f64(t_mat.view())?
    } else {
        0.0
    };
    let mut res = nep_relative_residual_scaled(t_mat.view(), &v, scalar_scale_floor)?;

    if res <= options.tol {
        return Ok(NepEigenpair {
            eigenvalue: lambda,
            eigenvector: v,
            residual: res,
            iterations: 0,
            converged: true,
        });
    }

    let mut best_lambda = lambda;
    let mut best_v = v.clone();
    let mut best_res = res;
    let lu_opts = LuOptions::<f64>::default().pivot_tolerance(0.0);

    for iter in 1..=options.max_iterations {
        let dt_mat = eval_dt(lambda);
        validate_nep_matrix(dt_mat.view(), n)?;

        if n == 1 {
            let dt_norm = frobenius_norm_f64(dt_mat.view())?;
            let lam_scale = 1.0 + Float::hypot(lambda.re, lambda.im);
            scalar_scale_floor = Float::max(scalar_scale_floor, dt_norm * lam_scale);
        }

        let rhs = mat_vec_mul(dt_mat.view(), &v);

        let u_vec = match Lu::factor_with(t_mat.view(), lu_opts) {
            Ok(lu) => match lu.solve_vec(VectorView::from_slice(&rhs)) {
                Ok(sol) => (0..n).map(|i| sol[i]).collect::<Vec<_>>(),
                Err(_) => {
                    let null_v = smallest_right_singular_vector(t_mat.view())?;
                    let null_res =
                        nep_relative_residual_scaled(t_mat.view(), &null_v, scalar_scale_floor)?;

                    if null_res < best_res {
                        best_lambda = lambda;
                        best_v = null_v.clone();
                        best_res = null_res;
                    }

                    return Ok(NepEigenpair {
                        eigenvalue: best_lambda,
                        eigenvector: best_v,
                        residual: best_res,
                        iterations: iter,
                        converged: best_res <= options.tol,
                    });
                }
            },
            Err(SolveError::Numeric(gemmstone_core::NumericError::Singular { .. })) => {
                // `T(λ)` is already numerically singular: extract its right null vector via SVD.
                let null_v = smallest_right_singular_vector(t_mat.view())?;
                let null_res =
                    nep_relative_residual_scaled(t_mat.view(), &null_v, scalar_scale_floor)?;

                if null_res < best_res {
                    best_lambda = lambda;
                    best_v = null_v.clone();
                    best_res = null_res;
                }

                return Ok(NepEigenpair {
                    eigenvalue: best_lambda,
                    eigenvector: best_v,
                    residual: best_res,
                    iterations: iter,
                    converged: best_res <= options.tol,
                });
            }
            Err(err) => return Err(err),
        };

        let denom = dot_conj(&v, &u_vec);
        let u_norm = vec_norm_2(&u_vec);

        if denom == Complex::ZERO || !denom.is_finite() || u_norm == 0.0 || !u_norm.is_finite() {
            break;
        }

        // Exact bordered Newton / Ruhe step: `δλ = -(vᴴ v) / (vᴴ u)` with `‖v‖₂ = 1`.
        let delta_lambda = -KernelScalar::div_fast(Complex::ONE, denom);

        if !delta_lambda.is_finite() {
            break;
        }

        let mut step_scale = 1.0_f64;
        let mut next_lambda = lambda + delta_lambda;
        let mut next_v = normalize_vec(&u_vec);
        let mut next_t = eval_t(next_lambda);
        validate_nep_matrix(next_t.view(), n)?;
        let mut next_res =
            nep_relative_residual_scaled(next_t.view(), &next_v, scalar_scale_floor)?;

        if next_res >= res && next_res > options.tol {
            // Backtrack along the exact bordered Newton descent ray
            // `v(τ) = normalize((1 - τ) v - τ δλ u)`.
            let mut best_cand = (1.0_f64, next_lambda, next_v, next_t, next_res);
            let mut tau = 0.5_f64;

            for _ in 0..6 {
                let cand_lambda = lambda + delta_lambda.scale(tau);
                let mut cand_v_raw = Vec::with_capacity(n);

                for i in 0..n {
                    let term = v[i].scale(1.0 - tau) - (delta_lambda * u_vec[i]).scale(tau);
                    cand_v_raw.push(term);
                }

                let cand_v = normalize_vec(&cand_v_raw);
                let cand_t = eval_t(cand_lambda);
                validate_nep_matrix(cand_t.view(), n)?;
                let cand_res =
                    nep_relative_residual_scaled(cand_t.view(), &cand_v, scalar_scale_floor)?;

                if cand_res < best_cand.4 {
                    best_cand = (tau, cand_lambda, cand_v, cand_t, cand_res);
                }

                if cand_res < res {
                    break;
                }

                tau *= 0.5;
            }

            step_scale = best_cand.0;
            next_lambda = best_cand.1;
            next_v = best_cand.2;
            next_t = best_cand.3;
            next_res = best_cand.4;
        }

        lambda = next_lambda;
        v = next_v;
        t_mat = next_t;
        res = next_res;

        if res < best_res {
            best_lambda = lambda;
            best_v = v.clone();
            best_res = res;
        }

        if res <= options.tol {
            return Ok(NepEigenpair {
                eigenvalue: lambda,
                eigenvector: v,
                residual: res,
                iterations: iter,
                converged: true,
            });
        }

        let step_abs = Float::hypot(delta_lambda.re, delta_lambda.im) * step_scale;
        let lam_scale = 1.0 + Float::hypot(lambda.re, lambda.im);

        if iter >= 2 && step_abs <= options.min_step * lam_scale {
            return Ok(NepEigenpair {
                eigenvalue: best_lambda,
                eigenvector: best_v,
                residual: best_res,
                iterations: iter,
                converged: best_res <= options.tol,
            });
        }
    }

    Ok(NepEigenpair {
        eigenvalue: best_lambda,
        eigenvector: best_v,
        residual: best_res,
        iterations: options.max_iterations,
        converged: best_res <= options.tol,
    })
}

/// Configuration options for Beyn's contour-integral nonlinear eigensolver ([`solve_nep_contour`]).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NepContourOptions {
    /// Center `c` of the elliptical contour `z(θ) = c + r_re cos θ + i r_im sin θ`.
    pub center: Complex<f64>,
    /// Strictly positive real semi-axis `r_re` (`1.0` by default).
    pub radius_re: f64,
    /// Strictly positive imaginary semi-axis `r_im` (`1.0` by default).
    pub radius_im: f64,
    /// Number of trapezoidal quadrature nodes around the closed ellipse (`32` by default, `>= 2`).
    pub quadrature_nodes: usize,
    /// Number of probing columns `ℓ` in `V̂ ∈ ℂ^{n × ℓ}` (`8` by default, clamped to `n`; must be `>= 1`).
    pub probe_cols: usize,
    /// Relative singular-value rank truncation tolerance (`1e-10` by default).
    pub rank_tol: f64,
    /// Deterministic PRNG seed for generating the probe matrix `V̂`.
    pub seed: u64,
}

impl Default for NepContourOptions {
    #[inline]
    fn default() -> Self {
        Self {
            center: Complex::ZERO,
            radius_re: 1.0,
            radius_im: 1.0,
            quadrature_nodes: DEFAULT_NEP_CONTOUR_NODES,
            probe_cols: DEFAULT_NEP_CONTOUR_PROBE_COLS,
            rank_tol: DEFAULT_NEP_CONTOUR_RANK_TOL,
            seed: DEFAULT_NEP_CONTOUR_SEED,
        }
    }
}

impl NepContourOptions {
    /// Construct defaults tailored to matrix dimension `n` (`probe_cols = min(n, 8).max(1)`).
    #[inline]
    pub fn for_dim(n: usize) -> Self {
        Self {
            probe_cols: n.clamp(1, DEFAULT_NEP_CONTOUR_PROBE_COLS),
            ..Self::default()
        }
    }

    /// Return a copy with contour center set to `center`.
    #[inline]
    pub fn with_center(mut self, center: Complex<f64>) -> Self {
        self.center = center;
        self
    }

    /// Return a copy with circular contour centered at `center` with radius `radius`.
    #[inline]
    pub fn with_circle(mut self, center: Complex<f64>, radius: f64) -> Self {
        self.center = center;
        self.radius_re = radius;
        self.radius_im = radius;
        self
    }

    /// Return a copy with elliptical semi-axes `(radius_re, radius_im)`.
    #[inline]
    pub fn with_radii(mut self, radius_re: f64, radius_im: f64) -> Self {
        self.radius_re = radius_re;
        self.radius_im = radius_im;
        self
    }

    /// Return a copy with `quadrature_nodes` updated.
    #[inline]
    pub fn with_quadrature_nodes(mut self, quadrature_nodes: usize) -> Self {
        self.quadrature_nodes = quadrature_nodes;
        self
    }

    /// Return a copy with `probe_cols` updated.
    #[inline]
    pub fn with_probe_cols(mut self, probe_cols: usize) -> Self {
        self.probe_cols = probe_cols;
        self
    }

    /// Return a copy with `rank_tol` updated.
    #[inline]
    pub fn with_rank_tol(mut self, rank_tol: f64) -> Self {
        self.rank_tol = rank_tol;
        self
    }

    /// Return a copy with deterministic probe seed `seed`.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validate all option fields.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `center` is non-finite, either semi-axis is not
    /// finite and strictly positive, `quadrature_nodes < 2`, `probe_cols == 0`, or `rank_tol` is
    /// not in `(0, 1)`.
    pub fn validate(&self) -> Result<(), SolveError> {
        if !self.center.is_finite() {
            return Err(SolveError::InvalidOption {
                name: "center",
                requirement: "finite complex number",
            });
        }

        if !self.radius_re.is_finite() || self.radius_re <= 0.0 {
            return Err(SolveError::InvalidOption {
                name: "radius_re",
                requirement: "finite and strictly positive",
            });
        }

        if !self.radius_im.is_finite() || self.radius_im <= 0.0 {
            return Err(SolveError::InvalidOption {
                name: "radius_im",
                requirement: "finite and strictly positive",
            });
        }

        if self.quadrature_nodes < 2 {
            return Err(SolveError::InvalidOption {
                name: "quadrature_nodes",
                requirement: "at least 2",
            });
        }

        if self.probe_cols == 0 {
            return Err(SolveError::InvalidOption {
                name: "probe_cols",
                requirement: "at least 1",
            });
        }

        if !self.rank_tol.is_finite() || self.rank_tol <= 0.0 || self.rank_tol >= 1.0 {
            return Err(SolveError::InvalidOption {
                name: "rank_tol",
                requirement: "finite and in (0, 1)",
            });
        }

        Ok(())
    }
}

/// Output of Beyn's contour-integral nonlinear eigensolver ([`solve_nep_contour`]).
#[derive(Clone, Debug, PartialEq)]
pub struct NepContourResult {
    /// All computed nonlinear eigenvalues inside the contour, sorted by `(re, im)`.
    pub eigenvalues: Vec<Complex<f64>>,
    /// Unit-2-norm right eigenvector matrix (`n × k`), column `j` corresponding to
    /// `eigenvalues[j]`.
    pub eigenvectors: Mat<Complex<f64>>,
    /// Relative nonlinear residual `‖T(λ_j) v_j‖₂ / ‖T(λ_j)‖_F` for each eigenpair.
    pub residuals: Vec<f64>,
    /// All singular values of the zeroth contour moment `M_0` in descending order.
    pub singular_values: Vec<f64>,
}

/// Solve an analytic nonlinear eigenvalue problem `T(λ) v = 0` inside an elliptical contour
/// using Beyn's (2012) contour-integral method.
///
/// Evaluates the shifted zeroth and first contour moments `M_0` and `M_1` via the exponentially
/// convergent periodic trapezoidal rule, determines the interior subspace dimension `k` via the
/// thin SVD of `M_0`, and solves the reduced `k × k` eigenproblem
/// `B = U_0ᴴ M_1 W_0 Σ_0⁻¹`.
///
/// # Errors
///
/// Returns [`SolveError`] if `options` fails validation, `eval_t` returns a matrix of shape other
/// than `(n, n)` or containing non-finite entries, a quadrature node lands on a singular point of
/// `T(z)`, or the SVD or reduced eigensolve fails.
pub fn solve_nep_contour<F>(
    n: usize,
    mut eval_t: F,
    options: NepContourOptions,
) -> Result<NepContourResult, SolveError>
where
    F: FnMut(Complex<f64>) -> Mat<Complex<f64>>,
{
    options.validate()?;

    if n == 0 {
        return Ok(NepContourResult {
            eigenvalues: Vec::new(),
            eigenvectors: Mat::zeros(0, 0),
            residuals: Vec::new(),
            singular_values: Vec::new(),
        });
    }

    let ell = options.probe_cols.min(n);
    let v_hat = build_probe_matrix(n, ell, options.seed);

    let mut moments: Vec<Mat<Complex<f64>>> = (0..NUM_CONTOUR_MOMENTS)
        .map(|_| Mat::<Complex<f64>>::zeros(n, ell))
        .collect();
    let mut quad_scale = 0.0_f64;

    let n_nodes = options.quadrature_nodes;
    let inv_nodes = 1.0 / (n_nodes as f64);
    let r_scale = Float::max(options.radius_re, options.radius_im);
    let inv_r_scale = 1.0 / r_scale;

    for q in 0..n_nodes {
        let theta = TAU * ((q as f64) + 0.5) * inv_nodes;
        let (sin_t, cos_t) = Elementary::sin_cos(theta);
        let dz = Complex::new(options.radius_re * cos_t, options.radius_im * sin_t);
        let zeta = dz.scale(inv_r_scale);
        let z = options.center + dz;
        let weight = Complex::new(
            options.radius_im * cos_t * inv_nodes,
            options.radius_re * sin_t * inv_nodes,
        );

        let t_z = eval_t(z);
        validate_nep_matrix(t_z.view(), n)?;

        let lu = Lu::new(t_z.view())?;
        let sol = lu.solve(v_hat.view())?;
        let sol_norm = frobenius_norm_f64(sol.view())?;
        let w_abs = Float::hypot(weight.re, weight.im);
        quad_scale += w_abs * sol_norm;

        let mut w_pow = weight;

        for moment in &mut moments {
            for i in 0..n {
                for j in 0..ell {
                    moment[(i, j)] = Arithmetic::mul_add(w_pow, sol[(i, j)], moment[(i, j)]);
                }
            }

            w_pow *= zeta;
        }
    }

    let empty_floor = Float::min(options.rank_tol * 1e-2, 1e-12) * quad_scale;

    // Select minimal Hankel order `k_order` (`1` for Beyn Algorithm 1 when `rank(M_0) < ell`,
    // automatically upgrading to multi-moment block Hankel Algorithm 2 up to `MAX_HANKEL_ORDER`
    // when the contour contains `>= ell` eigenvalues, e.g. more roots than matrix dimension `n`).
    let mut chosen_order = 1usize;
    let mut chosen_svd = Svd::new(moments[0].view(), SvdJob::Thin)?;
    let mut chosen_rank = hankel_rank(chosen_svd.singular_values(), options.rank_tol, empty_floor);

    if chosen_rank == ell {
        for k_order in 2..=MAX_HANKEL_ORDER {
            let h0 = build_block_hankel(&moments, 0, k_order, n, ell);
            let svd_k = Svd::new(h0.view(), SvdJob::Thin)?;
            let rank_k = hankel_rank(svd_k.singular_values(), options.rank_tol, empty_floor);

            chosen_order = k_order;
            chosen_svd = svd_k;
            chosen_rank = rank_k;

            if rank_k < k_order * ell {
                break;
            }
        }
    }

    let singular_values = chosen_svd.singular_values().to_vec();

    if chosen_rank == 0 {
        return Ok(NepContourResult {
            eigenvalues: Vec::new(),
            eigenvectors: Mat::zeros(n, 0),
            residuals: Vec::new(),
            singular_values,
        });
    }

    let h1 = build_block_hankel(&moments, 1, chosen_order, n, ell);
    let rows_h = chosen_order * n;
    let cols_h = chosen_order * ell;
    let rank = chosen_rank;

    // Form `tmp = H_1 W_0 Σ_0⁻¹` (`rows_h × rank`) and `B = U_0ᴴ tmp` (`rank × rank`).
    let u_mat = chosen_svd.u();
    let w_mat = chosen_svd.v();
    let mut tmp = Mat::<Complex<f64>>::zeros(rows_h, rank);

    for i in 0..rows_h {
        for c in 0..rank {
            let mut sum = Complex::<f64>::ZERO;

            for j in 0..cols_h {
                sum = Arithmetic::mul_add(h1[(i, j)], w_mat[(j, c)], sum);
            }

            let inv_s = 1.0 / singular_values[c];
            tmp[(i, c)] = sum.scale(inv_s);
        }
    }

    let mut b_mat = Mat::<Complex<f64>>::zeros(rank, rank);

    for r in 0..rank {
        for c in 0..rank {
            let mut sum = Complex::<f64>::ZERO;

            for i in 0..rows_h {
                sum = Arithmetic::mul_add(u_mat[(i, r)].conj(), tmp[(i, c)], sum);
            }

            b_mat[(r, c)] = sum;
        }
    }

    let eig = Eigen::new(b_mat.view())?;
    let eig_vals = eig.eigenvalues();
    let eig_vecs = eig.eigenvectors();

    let mut pairs: Vec<(Complex<f64>, Vec<Complex<f64>>, f64)> = Vec::with_capacity(rank);

    for (j, &zeta_lam) in eig_vals.iter().enumerate() {
        let lam = options.center + zeta_lam.scale(r_scale);

        if !lam.is_finite() {
            continue;
        }

        let norm_x = (lam.re - options.center.re) / options.radius_re;
        let norm_y = (lam.im - options.center.im) / options.radius_im;

        if Float::hypot(norm_x, norm_y) > 1.01 {
            continue;
        }

        // Lift eigenvector from the top `n` rows of `U_0 y_j` (falling back to the largest-norm
        // Hankel block if needed).
        let mut best_vec = vec![Complex::<f64>::ZERO; n];
        let mut best_norm = 0.0_f64;

        for blk in 0..chosen_order {
            let row_off = blk * n;
            let mut cand = vec![Complex::<f64>::ZERO; n];

            for i in 0..n {
                let mut sum = Complex::<f64>::ZERO;

                for r in 0..rank {
                    sum = Arithmetic::mul_add(u_mat[(row_off + i, r)], eig_vecs[(r, j)], sum);
                }

                cand[i] = sum;
            }

            let c_norm = vec_norm_2(&cand);

            if blk == 0 && c_norm > 0.0 {
                best_vec = cand;
                break;
            }

            if c_norm > best_norm {
                best_vec = cand;
                best_norm = c_norm;
            }
        }

        let vec_unit = normalize_vec(&best_vec);
        let t_lam = eval_t(lam);
        validate_nep_matrix(t_lam.view(), n)?;
        let residual = nep_relative_residual(t_lam.view(), &vec_unit)?;

        pairs.push((lam, vec_unit, residual));
    }

    pairs.sort_by(|a, b| {
        a.0.re
            .total_cmp(&b.0.re)
            .then_with(|| a.0.im.total_cmp(&b.0.im))
    });

    let count = pairs.len();
    let mut eigenvalues = Vec::with_capacity(count);
    let mut eigenvectors = Mat::<Complex<f64>>::zeros(n, count);
    let mut residuals = Vec::with_capacity(count);

    for (col_idx, (lam, vec_unit, residual)) in pairs.into_iter().enumerate() {
        eigenvalues.push(lam);
        residuals.push(residual);

        for (row_idx, &entry) in vec_unit.iter().enumerate() {
            eigenvectors[(row_idx, col_idx)] = entry;
        }
    }

    Ok(NepContourResult {
        eigenvalues,
        eigenvectors,
        residuals,
        singular_values,
    })
}

fn hankel_rank(sigmas: &[f64], rank_tol: f64, empty_floor: f64) -> usize {
    let Some(&sigma_max) = sigmas.first() else {
        return 0;
    };

    if sigma_max == 0.0 || !sigma_max.is_finite() || sigma_max <= empty_floor {
        return 0;
    }

    let cutoff = Float::max(rank_tol * sigma_max, empty_floor);
    let mut rank = 0usize;

    for &sigma in sigmas {
        if sigma > cutoff {
            rank += 1;
        } else {
            break;
        }
    }

    rank
}

fn build_block_hankel(
    moments: &[Mat<Complex<f64>>],
    shift: usize,
    order: usize,
    n: usize,
    ell: usize,
) -> Mat<Complex<f64>> {
    let mut out = Mat::<Complex<f64>>::zeros(order * n, order * ell);

    for br in 0..order {
        for bc in 0..order {
            let src = &moments[shift + br + bc];
            let r_off = br * n;
            let c_off = bc * ell;

            for i in 0..n {
                for j in 0..ell {
                    out[(r_off + i, c_off + j)] = src[(i, j)];
                }
            }
        }
    }

    out
}

fn validate_nep_matrix(mat: MatrixView<'_, Complex<f64>>, n: usize) -> Result<(), SolveError> {
    if mat.shape() != (n, n) {
        return Err(SolveError::DimensionMismatch {
            expected: (n, n),
            actual: mat.shape(),
        });
    }

    for i in 0..n {
        for j in 0..n {
            if !mat[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    Ok(())
}

fn smallest_right_singular_vector(
    mat: MatrixView<'_, Complex<f64>>,
) -> Result<Vec<Complex<f64>>, SolveError> {
    let svd = Svd::new(mat, SvdJob::Thin)?;
    let v_mat = svd.v();
    let n = v_mat.nrows();
    let last_col = v_mat.ncols() - 1;
    let raw: Vec<Complex<f64>> = (0..n).map(|i| v_mat[(i, last_col)]).collect();
    Ok(normalize_vec(&raw))
}

fn nep_relative_residual(
    t_mat: MatrixView<'_, Complex<f64>>,
    v: &[Complex<f64>],
) -> Result<f64, SolveError> {
    nep_relative_residual_scaled(t_mat, v, 0.0)
}

fn nep_relative_residual_scaled(
    t_mat: MatrixView<'_, Complex<f64>>,
    v: &[Complex<f64>],
    scale_floor: f64,
) -> Result<f64, SolveError> {
    let tv = mat_vec_mul(t_mat, v);
    let num = vec_norm_2(&tv);
    let t_norm = Float::max(frobenius_norm_f64(t_mat)?, scale_floor);
    let v_norm = vec_norm_2(v);
    let denom = t_norm * v_norm;

    if denom == 0.0 {
        Ok(0.0)
    } else {
        Ok(num / denom)
    }
}

fn mat_vec_mul(mat: MatrixView<'_, Complex<f64>>, v: &[Complex<f64>]) -> Vec<Complex<f64>> {
    let n = mat.nrows();
    let mut out = vec![Complex::<f64>::ZERO; n];

    for (i, slot) in out.iter_mut().enumerate() {
        let mut sum = Complex::<f64>::ZERO;

        for (j, &vj) in v.iter().enumerate() {
            sum = Arithmetic::mul_add(mat[(i, j)], vj, sum);
        }

        *slot = sum;
    }

    out
}

fn dot_conj(a: &[Complex<f64>], b: &[Complex<f64>]) -> Complex<f64> {
    let mut sum = Complex::<f64>::ZERO;

    for (&ai, &bi) in a.iter().zip(b) {
        sum = Arithmetic::mul_add(ai.conj(), bi, sum);
    }

    sum
}

fn vec_norm_2(v: &[Complex<f64>]) -> f64 {
    let mut scale = 0.0_f64;
    let mut ssq = 1.0_f64;

    for &z in v {
        let mag = Float::hypot(z.re, z.im);

        if mag == 0.0 {
            continue;
        }

        if scale < mag {
            let ratio = scale / mag;
            ssq = 1.0 + ssq * ratio * ratio;
            scale = mag;
        } else {
            let ratio = mag / scale;
            ssq += ratio * ratio;
        }
    }

    if scale == 0.0 {
        0.0
    } else {
        scale * Elementary::sqrt(ssq)
    }
}

fn normalize_vec(v: &[Complex<f64>]) -> Vec<Complex<f64>> {
    let norm = vec_norm_2(v);

    if norm == 0.0 || !norm.is_finite() {
        let mut out = vec![Complex::<f64>::ZERO; v.len()];

        if !out.is_empty() {
            out[0] = Complex::ONE;
        }

        return out;
    }

    let inv = 1.0 / norm;
    v.iter().map(|&z| z.scale(inv)).collect()
}

fn build_probe_matrix(n: usize, ell: usize, seed: u64) -> Mat<Complex<f64>> {
    if ell == n {
        return Mat::<Complex<f64>>::identity(n);
    }

    let mut state = seed;
    let mut mat = Mat::<Complex<f64>>::zeros(n, ell);

    for j in 0..ell {
        let mut col = Vec::with_capacity(n);

        for _ in 0..n {
            let re = splitmix_signed(&mut state);
            let im = splitmix_signed(&mut state);
            col.push(Complex::new(re, im));
        }

        let unit = normalize_vec(&col);

        for (i, &val) in unit.iter().enumerate() {
            mat[(i, j)] = val;
        }
    }

    mat
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn splitmix_signed(state: &mut u64) -> f64 {
    let bits = splitmix64_next(state) >> 11;
    let unit = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * unit - 1.0
}

#[inline]
fn to_c64<T: KernelScalar>(v: T) -> Complex<f64> {
    Complex::new(v.real().to_f64(), v.imag().to_f64())
}
