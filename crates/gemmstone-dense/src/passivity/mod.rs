//! Hamiltonian passivity verification and Grivet-Talocia (2004) first-order residue / `C`-matrix
//! perturbation passivity enforcement for real LTI state-space macromodels `(A, B, C, D)`.
//!
//! Supports both **Immittance** (`Y(s)` / `Z(s)`, requiring `H(jω) + H(jω)ᴴ ⪰ 0` for all `ω ∈ ℝ`)
//! and **Scattering** (`S(s)`, requiring `I - H(jω)ᴴ H(jω) ⪰ 0` for all `ω ∈ ℝ`) representations:
//! - [`build_hamiltonian_matrix`]: assembles the `2n × 2n` Hamiltonian matrix `M_Y` or `M_S`.
//! - [`check_hamiltonian_passivity`]: detects purely imaginary Hamiltonian eigenvalues and locates
//!   exact passivity violation bands `[ω_low, ω_high]`.
//! - [`enforce_passivity_perturbation`]: computes an iterative minimum-Frobenius-norm first-order
//!   perturbation `ΔC` that pushes imaginary Hamiltonian eigenvalues off the imaginary axis and
//!   restores strict passivity across the entire frequency axis.
#![forbid(unsafe_code)]

mod enforce;

pub use enforce::{enforce_passivity_perturbation, enforce_passivity_perturbation_with_options};

use crate::error::{Side, SolveError};
use crate::lu::Lu;
use crate::mat::Mat;
use crate::spectral::eigen::Eigen;
use crate::spectral::hermitian_eigen::HermitianEigen;
use alloc::vec::Vec;
use gemmstone_core::{Arithmetic, Complex, Magnitude, MatrixView};

/// Macromodel passivity representation.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PassivityForm {
    /// Admittance or impedance (`Y`/`Z`) form: passive iff `H(jω) + H(jω)ᴴ ⪰ 0` for all `ω ∈ ℝ`.
    #[default]
    Immittance,
    /// Scattering (`S`-parameter) form: passive iff `I - H(jω)ᴴ H(jω) ⪰ 0` (`||H(jω)||_2 ≤ 1`)
    /// for all `ω ∈ ℝ`.
    Scattering,
}

/// Configuration options for [`check_hamiltonian_passivity_with_options`] and
/// [`enforce_passivity_perturbation_with_options`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassivityOptions {
    /// Immittance (`Y`/`Z`) or Scattering (`S`) passivity criterion.
    pub form: PassivityForm,
    /// Relative tolerance for classifying a Hamiltonian eigenvalue as purely imaginary:
    /// `|Re(λ)| <= imag_tol * max(1, |λ|)` (default `1e-7`).
    pub imag_tol: f64,
    /// Negative-eigenvalue tolerance below which a passivity violation is flagged (default `1e-9`).
    pub passivity_tol: f64,
    /// Positive target passivity margin added to first-order violation elimination steps
    /// (default `5e-4`).
    pub safety_margin: f64,
    /// Maximum outer first-order perturbation iterations in [`enforce_passivity_perturbation`]
    /// (default `40`).
    pub max_iterations: usize,
}

impl Default for PassivityOptions {
    #[inline]
    fn default() -> Self {
        Self::new(PassivityForm::Immittance)
    }
}

impl PassivityOptions {
    /// Create default options for `form`.
    #[inline]
    pub const fn new(form: PassivityForm) -> Self {
        Self {
            form,
            imag_tol: 1e-7,
            passivity_tol: 1e-9,
            safety_margin: 5e-4,
            max_iterations: 40,
        }
    }

    /// Return a copy with [`Self::imag_tol`] updated.
    #[inline]
    pub const fn with_imag_tol(mut self, imag_tol: f64) -> Self {
        self.imag_tol = imag_tol;
        self
    }

    /// Return a copy with [`Self::passivity_tol`] updated.
    #[inline]
    pub const fn with_passivity_tol(mut self, passivity_tol: f64) -> Self {
        self.passivity_tol = passivity_tol;
        self
    }

    /// Return a copy with [`Self::safety_margin`] updated.
    #[inline]
    pub const fn with_safety_margin(mut self, safety_margin: f64) -> Self {
        self.safety_margin = safety_margin;
        self
    }

    /// Return a copy with [`Self::max_iterations`] updated.
    #[inline]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Validate all option fields.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if any tolerance or margin is negative or non-finite.
    pub fn validate(&self) -> Result<(), SolveError> {
        for (name, val) in [
            ("imag_tol", self.imag_tol),
            ("passivity_tol", self.passivity_tol),
            ("safety_margin", self.safety_margin),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(SolveError::InvalidOption {
                    name,
                    requirement: "finite and nonnegative",
                });
            }
        }

        Ok(())
    }
}

/// A contiguous angular-frequency interval `[omega_low, omega_high]` where the macromodel violates
/// passivity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassivityViolationBand {
    /// Lower angular-frequency boundary `ω_low >= 0` of the violation band.
    pub omega_low: f64,
    /// Upper angular-frequency boundary `ω_high` (`f64::INFINITY` if unbounded).
    pub omega_high: f64,
    /// Interior angular frequency `ω_peak` exhibiting the deepest detected violation.
    pub peak_omega: f64,
    /// Minimum eigenvalue of `H(jω) + H(jω)ᴴ` (Immittance) or `I - H(jω)ᴴ H(jω)` (Scattering) at
    /// `peak_omega` (strictly negative on violation).
    pub min_eigenvalue: f64,
}

/// Result of Hamiltonian passivity verification ([`check_hamiltonian_passivity`]).
#[derive(Clone, Debug)]
pub struct PassivityReport {
    /// Passivity representation checked.
    pub form: PassivityForm,
    /// `true` iff the macromodel is asymptotically passive AND exhibits no violation bands.
    pub is_passive: bool,
    /// Whether the direct-feedthrough matrix `D` is strictly asymptotically passive
    /// (`D + Dᵀ ≻ 0` for Immittance, or `I - Dᵀ D ≻ 0` for Scattering).
    pub asymptotically_passive: bool,
    /// Minimum eigenvalue of the asymptotic passivity matrix (`D + Dᵀ` or `I - Dᵀ D`).
    pub asymptotic_min_eigenvalue: f64,
    /// Sorted nonnegative imaginary parts `ω >= 0` of purely imaginary Hamiltonian eigenvalues.
    pub imaginary_eigenvalues: Vec<f64>,
    /// Detected passivity violation bands along `[0, ∞)`.
    pub violation_bands: Vec<PassivityViolationBand>,
}

/// Result of Grivet-Talocia Hamiltonian passivity enforcement
/// ([`enforce_passivity_perturbation`]).
#[derive(Clone, Debug)]
pub struct PassivityEnforcementResult {
    /// Perturbed output / residue matrix `C_new = C + ΔC` restoring strict passivity.
    pub c_perturbed: Mat<f64>,
    /// Total minimum-norm perturbation `ΔC = C_new - C`.
    pub delta_c: Mat<f64>,
    /// Frobenius norm `||ΔC||_F`.
    pub delta_c_frobenius_norm: f64,
    /// Number of first-order perturbation iterations executed (`0` if already passive).
    pub iterations: usize,
    /// Passivity report of the original unperturbed macromodel.
    pub initial_report: PassivityReport,
    /// Passivity report of the final perturbed macromodel.
    pub final_report: PassivityReport,
}

pub(super) fn validate_state_space(
    a: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
    c: MatrixView<'_, f64>,
    d: MatrixView<'_, f64>,
) -> Result<(usize, usize), SolveError> {
    if a.nrows() != a.ncols() || d.nrows() != d.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();
    let p = d.nrows();

    if b.shape() != (n, p) {
        return Err(SolveError::DimensionMismatch {
            expected: (n, p),
            actual: b.shape(),
        });
    }

    if c.shape() != (p, n) {
        return Err(SolveError::DimensionMismatch {
            expected: (p, n),
            actual: c.shape(),
        });
    }

    for v in a.iter().chain(b.iter()).chain(c.iter()).chain(d.iter()) {
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    Ok((n, p))
}

pub(super) fn mat_mul_real(
    lhs: MatrixView<'_, f64>,
    rhs: MatrixView<'_, f64>,
) -> Result<Mat<f64>, SolveError> {
    let m = lhs.nrows();
    let k = lhs.ncols();
    let n = rhs.ncols();
    let mut out = Mat::<f64>::try_zeros(m, n)?;

    for j in 0..n {
        for l in 0..k {
            let r_lj = rhs[(l, j)];
            if r_lj == 0.0 {
                continue;
            }
            for i in 0..m {
                out[(i, j)] = Arithmetic::mul_add(lhs[(i, l)], r_lj, out[(i, j)]);
            }
        }
    }

    Ok(out)
}

pub(super) fn mat_transpose_real(mat: MatrixView<'_, f64>) -> Result<Mat<f64>, SolveError> {
    Ok(Mat::try_from_fn(mat.ncols(), mat.nrows(), |i, j| {
        mat[(j, i)]
    })?)
}

/// Compute the minimum eigenvalue of the asymptotic passivity matrix (`D + Dᵀ` for Immittance,
/// `I - Dᵀ D` for Scattering).
fn check_asymptotic_d(d: MatrixView<'_, f64>, form: PassivityForm) -> Result<f64, SolveError> {
    let p = d.nrows();

    if p == 0 {
        return Ok(f64::INFINITY);
    }

    match form {
        PassivityForm::Immittance => {
            let r_d = Mat::try_from_fn(p, p, |i, j| d[(i, j)] + d[(j, i)])?;
            let eig = HermitianEigen::new(r_d.view(), Side::Lower)?;
            Ok(eig.eigenvalues()[0])
        }
        PassivityForm::Scattering => {
            let d_t = mat_transpose_real(d)?;
            let dtd = mat_mul_real(d_t.view(), d)?;
            let r1 = Mat::try_from_fn(p, p, |i, j| if i == j { 1.0 } else { 0.0 } - dtd[(i, j)])?;
            let eig = HermitianEigen::new(r1.view(), Side::Lower)?;
            Ok(eig.eigenvalues()[0])
        }
    }
}

/// Assemble the `2n × 2n` Hamiltonian matrix for real state-space macromodel `(A, B, C, D)` in
/// Immittance (`M_Y`) or Scattering (`M_S`) form.
///
/// - **Immittance (`R_D = D + Dᵀ`):**
///   `M_Y = [[A - B R_D⁻¹ C, -B R_D⁻¹ Bᵀ], [Cᵀ R_D⁻¹ C, -(A - B R_D⁻¹ C)ᵀ]]`.
/// - **Scattering (`R₁ = I - Dᵀ D`, `R₂ = I - D Dᵀ`):**
///   `M_S = [[A + B R₁⁻¹ Dᵀ C, B R₁⁻¹ Bᵀ], [-Cᵀ R₂⁻¹ C, -(A + B R₁⁻¹ Dᵀ C)ᵀ]]`.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `a` or `d` is not square,
/// [`SolveError::DimensionMismatch`] if `b` or `c` has incompatible dimensions,
/// [`SolveError::NonFinite`] if any entry is non-finite, or [`SolveError::Numeric`] (`Singular`)
/// if `D + Dᵀ` (Immittance) or `I - Dᵀ D` / `I - D Dᵀ` (Scattering) is singular.
pub fn build_hamiltonian_matrix(
    a: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
    c: MatrixView<'_, f64>,
    d: MatrixView<'_, f64>,
    form: PassivityForm,
) -> Result<Mat<f64>, SolveError> {
    let (n, p) = validate_state_space(a, b, c, d)?;
    let mut m = Mat::<f64>::try_zeros(2 * n, 2 * n)?;

    if n == 0 {
        return Ok(m);
    }

    if p == 0 {
        for j in 0..n {
            for i in 0..n {
                m[(i, j)] = a[(i, j)];
                m[(n + i, n + j)] = -a[(j, i)];
            }
        }
        return Ok(m);
    }

    let b_t = mat_transpose_real(b)?;
    let c_t = mat_transpose_real(c)?;

    match form {
        PassivityForm::Immittance => {
            let r_d = Mat::try_from_fn(p, p, |i, j| d[(i, j)] + d[(j, i)])?;
            let lu_rd = Lu::new(r_d.view())?;
            let rd_inv_c = lu_rd.solve(c)?;
            let rd_inv_bt = lu_rd.solve(b_t.view())?;

            let b_rd_c = mat_mul_real(b, rd_inv_c.view())?;
            let b_rd_bt = mat_mul_real(b, rd_inv_bt.view())?;
            let ct_rd_c = mat_mul_real(c_t.view(), rd_inv_c.view())?;

            for j in 0..n {
                for i in 0..n {
                    let m11 = a[(i, j)] - b_rd_c[(i, j)];
                    m[(i, j)] = m11;
                    m[(i, n + j)] = -b_rd_bt[(i, j)];
                    m[(n + i, j)] = ct_rd_c[(i, j)];
                    m[(n + j, n + i)] = -m11;
                }
            }
        }
        PassivityForm::Scattering => {
            let d_t = mat_transpose_real(d)?;
            let dtd = mat_mul_real(d_t.view(), d)?;
            let ddt = mat_mul_real(d, d_t.view())?;
            let r1 = Mat::try_from_fn(p, p, |i, j| if i == j { 1.0 } else { 0.0 } - dtd[(i, j)])?;
            let r2 = Mat::try_from_fn(p, p, |i, j| if i == j { 1.0 } else { 0.0 } - ddt[(i, j)])?;

            let lu_r1 = Lu::new(r1.view())?;
            let lu_r2 = Lu::new(r2.view())?;

            let dt_c = mat_mul_real(d_t.view(), c)?;
            let r1_inv_dtc = lu_r1.solve(dt_c.view())?;
            let r1_inv_bt = lu_r1.solve(b_t.view())?;
            let r2_inv_c = lu_r2.solve(c)?;

            let b_r1_dtc = mat_mul_real(b, r1_inv_dtc.view())?;
            let b_r1_bt = mat_mul_real(b, r1_inv_bt.view())?;
            let ct_r2_c = mat_mul_real(c_t.view(), r2_inv_c.view())?;

            for j in 0..n {
                for i in 0..n {
                    let m11 = a[(i, j)] + b_r1_dtc[(i, j)];
                    m[(i, j)] = m11;
                    m[(i, n + j)] = b_r1_bt[(i, j)];
                    m[(n + i, j)] = -ct_r2_c[(i, j)];
                    m[(n + j, n + i)] = -m11;
                }
            }
        }
    }

    Ok(m)
}

pub(super) type PassivityEval = (f64, Vec<Complex<f64>>, Mat<Complex<f64>>, Mat<Complex<f64>>);

/// Evaluate `H(jω) = C (jω I - A)⁻¹ B + D`, `G_s = (jω I - A)⁻¹ B`, and the minimum eigenpair
/// `(λ_min, q)` of the passivity Hermitian matrix `Ψ(ω)` (`H + Hᴴ` or `I - Hᴴ H`).
pub(super) fn eval_passivity_at_omega(
    a: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
    c: MatrixView<'_, f64>,
    d: MatrixView<'_, f64>,
    form: PassivityForm,
    omega: f64,
) -> Result<PassivityEval, SolveError> {
    let n = a.nrows();
    let p = d.nrows();

    let mut g_s = Mat::<Complex<f64>>::try_zeros(n, p)?;

    if n > 0 && p > 0 {
        let jw_minus_a = Mat::try_from_fn(n, n, |i, j| {
            if i == j {
                Complex::from_cartesian(-a[(i, i)], omega)
            } else {
                Complex::from_cartesian(-a[(i, j)], 0.0)
            }
        })?;
        let b_c = Mat::try_from_fn(n, p, |i, j| Complex::from_cartesian(b[(i, j)], 0.0))?;
        let lu = Lu::new(jw_minus_a.view())?;
        g_s = lu.solve(b_c.view())?;
    }

    let mut h_jw = Mat::try_from_fn(p, p, |i, j| Complex::from_cartesian(d[(i, j)], 0.0))?;

    for j in 0..p {
        for l in 0..n {
            let g_lj = g_s[(l, j)];
            for i in 0..p {
                let c_il = Complex::from_cartesian(c[(i, l)], 0.0);
                h_jw[(i, j)] = Arithmetic::mul_add(c_il, g_lj, h_jw[(i, j)]);
            }
        }
    }

    if p == 0 {
        return Ok((f64::INFINITY, Vec::new(), h_jw, g_s));
    }

    let psi = match form {
        PassivityForm::Immittance => {
            Mat::try_from_fn(p, p, |i, j| h_jw[(i, j)] + h_jw[(j, i)].conj())?
        }
        PassivityForm::Scattering => Mat::try_from_fn(p, p, |i, j| {
            let mut sum = if i == j { Complex::ONE } else { Complex::ZERO };
            for l in 0..p {
                sum = Arithmetic::mul_add(-h_jw[(l, i)].conj(), h_jw[(l, j)], sum);
            }
            sum
        })?,
    };

    let heig = HermitianEigen::new(psi.view(), Side::Lower)?;
    let min_eig = heig.eigenvalues()[0];
    let vecs = heig.eigenvectors();
    let q: Vec<Complex<f64>> = (0..p).map(|i| vecs[(i, 0)]).collect();

    Ok((min_eig, q, h_jw, g_s))
}

pub(super) struct ImagHamMode {
    pub(super) omega: f64,
    pub(super) eigvec: Vec<Complex<f64>>,
}

pub(super) fn check_hamiltonian_internal(
    a: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
    c: MatrixView<'_, f64>,
    d: MatrixView<'_, f64>,
    options: PassivityOptions,
) -> Result<(PassivityReport, Vec<ImagHamMode>), SolveError> {
    options.validate()?;
    let (n, p) = validate_state_space(a, b, c, d)?;

    let asym_min_eig = check_asymptotic_d(d, options.form)?;
    let asymptotically_passive = asym_min_eig > options.passivity_tol;

    if n == 0 || p == 0 || !asymptotically_passive {
        let mut bands = Vec::new();

        if !asymptotically_passive {
            bands.push(PassivityViolationBand {
                omega_low: 0.0,
                omega_high: f64::INFINITY,
                peak_omega: f64::INFINITY,
                min_eigenvalue: asym_min_eig,
            });
        }

        let report = PassivityReport {
            form: options.form,
            is_passive: asymptotically_passive,
            asymptotically_passive,
            asymptotic_min_eigenvalue: asym_min_eig,
            imaginary_eigenvalues: Vec::new(),
            violation_bands: bands,
        };

        return Ok((report, Vec::new()));
    }

    let ham = build_hamiltonian_matrix(a, b, c, d, options.form)?;
    let eig = Eigen::new(ham.view())?;
    let eigs = eig.eigenvalues();
    let evecs = eig.eigenvectors();

    let mut raw_modes: Vec<ImagHamMode> = Vec::new();

    for (col, &lam) in eigs.iter().enumerate() {
        let scale = Magnitude::abs(lam).max(1.0);

        if Magnitude::abs(lam.re) <= options.imag_tol * scale && lam.im >= -options.imag_tol * scale
        {
            let omega = lam.im.max(0.0);
            let eigvec: Vec<Complex<f64>> = (0..(2 * n)).map(|r| evecs[(r, col)]).collect();
            raw_modes.push(ImagHamMode { omega, eigvec });
        }
    }

    raw_modes.sort_by(|x, y| {
        x.omega
            .partial_cmp(&y.omega)
            .unwrap_or(core::cmp::Ordering::Equal)
    });

    // Build deduplicated sorted boundary frequencies `omegas` for interval probing.
    let mut omegas: Vec<f64> = Vec::new();

    for mode in &raw_modes {
        if let Some(&last) = omegas.last() {
            let dup_tol = 1e-6 * last.max(1.0);
            if Magnitude::abs(mode.omega - last) <= dup_tol {
                continue;
            }
        }
        omegas.push(mode.omega);
    }

    // Build frequency intervals partitioning `[0, ∞)` at the imaginary eigenvalues.
    let mut intervals: Vec<(f64, f64)> = Vec::new();

    if omegas.is_empty() {
        intervals.push((0.0, f64::INFINITY));
    } else {
        if omegas[0] > 1e-12 {
            intervals.push((0.0, omegas[0]));
        }

        for pair in omegas.windows(2) {
            intervals.push((pair[0], pair[1]));
        }

        let last = omegas[omegas.len() - 1];
        intervals.push((last, f64::INFINITY));
    }

    let mut violation_bands = Vec::new();

    for &(lo, hi) in &intervals {
        let probes: [f64; 3] = if hi.is_infinite() {
            if lo == 0.0 {
                [0.0, 1.0, 10.0]
            } else {
                [lo * 1.5 + 0.5, lo * 3.0 + 1.0, lo * 10.0 + 1.0]
            }
        } else if lo == 0.0 {
            [0.0, 0.25 * hi, 0.5 * hi]
        } else {
            let span = hi - lo;
            [lo + 0.25 * span, lo + 0.5 * span, lo + 0.75 * span]
        };

        let mut worst_val = f64::INFINITY;
        let mut worst_omega = probes[0];

        for &w in &probes {
            let (min_e, _, _, _) = eval_passivity_at_omega(a, b, c, d, options.form, w)?;

            if min_e < worst_val {
                worst_val = min_e;
                worst_omega = w;
            }
        }

        if worst_val < -options.passivity_tol {
            violation_bands.push(PassivityViolationBand {
                omega_low: lo,
                omega_high: hi,
                peak_omega: worst_omega,
                min_eigenvalue: worst_val,
            });
        }
    }

    let is_passive = asymptotically_passive && violation_bands.is_empty();
    let report = PassivityReport {
        form: options.form,
        is_passive,
        asymptotically_passive,
        asymptotic_min_eigenvalue: asym_min_eig,
        imaginary_eigenvalues: omegas,
        violation_bands,
    };

    Ok((report, raw_modes))
}

/// Check passivity of a real state-space macromodel `(A, B, C, D)` by forming its `2n × 2n`
/// Hamiltonian matrix (`Immittance` or `Scattering`), detecting purely imaginary eigenvalues, and
/// locating all passivity violation bands.
///
/// # Errors
///
/// Propagates [`SolveError`] from [`check_hamiltonian_passivity_with_options`].
pub fn check_hamiltonian_passivity(
    a: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
    c: MatrixView<'_, f64>,
    d: MatrixView<'_, f64>,
    form: PassivityForm,
) -> Result<PassivityReport, SolveError> {
    check_hamiltonian_passivity_with_options(a, b, c, d, PassivityOptions::new(form))
}

/// Check passivity of a real state-space macromodel `(A, B, C, D)` with explicit
/// [`PassivityOptions`].
///
/// # Errors
///
/// Returns [`SolveError::InvalidOption`] if `options` is invalid, [`SolveError::NonSquare`] or
/// [`SolveError::DimensionMismatch`] on incompatible shapes, [`SolveError::NonFinite`] if any
/// input is non-finite, or propagates [`SolveError`] from internal eigensolves or LU solves.
pub fn check_hamiltonian_passivity_with_options(
    a: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
    c: MatrixView<'_, f64>,
    d: MatrixView<'_, f64>,
    options: PassivityOptions,
) -> Result<PassivityReport, SolveError> {
    let (report, _) = check_hamiltonian_internal(a, b, c, d, options)?;
    Ok(report)
}
