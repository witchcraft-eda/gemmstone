//! Polizzi's `FEAST` contour-integral and shift-invert sparse eigensolvers.
//!
//! - [`feast_hermitian_generalized`] solves Hermitian / real-symmetric generalized sparse
//!   eigenproblems `A x = λ B x` (`A = Aᴴ`, `B = Bᴴ ≻ 0` or `B = I`) inside a [`FeastContour`],
//!   exploiting conjugate symmetry over the upper half-contour with Gauss–Legendre quadrature so
//!   each shifted factor `(z_q B − A)` serves both `z_q` (`NoTrans`) and `z̄_q` (`ConjTrans`).
//!   For real-symmetric pencils (`f32`/`f64`), each complex-symmetric shift `z_q B − A` is
//!   factored via [`SparseComplexSymmetricLdlt`] (with transparent `SparseLu` fallback), halving
//!   factor memory and FLOPs, and Polizzi's `1.5×` adaptive subspace expansion automatically grows
//!   a saturated search subspace while reusing all already-factored shifts.
//! - [`feast_general`] solves general non-Hermitian real or complex sparse pencils `A x = λ B x`
//!   (including singular-mass DAE / MNA circuit pencils) inside circular or elliptical contours via
//!   two-sided Petrov–Galerkin `FEAST`, reusing each shifted `SparseLu` factor across both right
//!   (`NoTrans`) and left (`ConjTrans`) spectral projectors and automatically expanding saturated
//!   subspaces by `1.5×` without re-factoring.
//! - [`shift_invert_eigenvalues`] targets the `k` eigenvalues nearest a complex shift `σ` via
//!   thick-restarted block shift-invert Arnoldi reusing both a single `SparseLu` factorization of
//!   `A − σ B` and retained `S · Q_keep` vectors across restarts.
#![forbid(unsafe_code)]

use crate::complex_symmetric::{
    ComplexSymmetricOptions, SparseComplexSymmetricLdlt, SymbolicComplexSymmetric,
};
use crate::compressed::{CompressedMat, CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::{LuOptions, SparseLu, SymbolicLu};
use crate::spmv::{spmm, spmv};
use gemmstone_core::{
    Accum, Arithmetic, Complex, Conj, ConjTrans, Executor, Float, KernelReal, KernelScalar,
    Magnitude, MatrixView, MatrixViewMut, MemBuffer, MemStack, NumericError, Side, SolveError,
    StackReq, VectorView, VectorViewMut,
};
use gemmstone_dense::{
    Eigen, GeneralizedEigen, GeneralizedHermitianEigen, HermitianEigen, QzOptions, Svd, SvdJob,
};
use gemmstone_kernels::{gemm, gemm_conj, gemm_scratch_req};
use gemmstone_matrix::Mat;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

const DEFAULT_FEAST_SUBSPACE_DIM: usize = 16;
const DEFAULT_FEAST_HERM_NODES: usize = 8;
const DEFAULT_FEAST_GENERAL_NODES: usize = 16;
const DEFAULT_FEAST_MAX_REFINEMENTS: usize = 15;
const DEFAULT_FEAST_RTOL: f64 = 1e-11;
const DEFAULT_FEAST_SEED: u64 = 0x5EED_FE45_7000_0001;

const DEFAULT_SI_NUM_EIGS: usize = 4;
const DEFAULT_SI_MAX_RESTARTS: usize = 50;
const DEFAULT_SI_RTOL: f64 = 1e-11;
const DEFAULT_SI_SEED: u64 = 0x5EED_51F7_0000_0001;

/// Closed complex integration contour specifying the target spectral region for `FEAST`.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FeastContour {
    /// Real interval `[lower, upper]` (`lower < upper`) for Hermitian / symmetric spectra.
    ///
    /// Parameterized as a circle centered at `(lower + upper) / 2` with radius
    /// `(upper - lower) / 2`. [`feast_hermitian_generalized`] exploits conjugate symmetry over
    /// the upper semicircle to halve the number of sparse LU factorizations.
    RealInterval {
        /// Lower real endpoint `a`.
        lower: f64,
        /// Upper real endpoint `b` (`b > a`).
        upper: f64,
    },
    /// Circular contour `{ z ∈ ℂ : |z − center| <= radius }` (`radius > 0`).
    Circle {
        /// Complex circle center `c`.
        center: Complex<f64>,
        /// Strictly positive circle radius `r`.
        radius: f64,
    },
    /// Rotated elliptical contour centered at `center` with semi-axes `(radius_re, radius_im)`
    /// rotated counter-clockwise by `rotation_rad` radians.
    Ellipse {
        /// Complex ellipse center `c`.
        center: Complex<f64>,
        /// Strictly positive primary semi-axis length.
        radius_re: f64,
        /// Strictly positive secondary semi-axis length.
        radius_im: f64,
        /// Counter-clockwise rotation angle in radians.
        rotation_rad: f64,
    },
}

impl FeastContour {
    /// Validate contour geometry parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if any parameter is non-finite, `lower >= upper` for
    /// [`Self::RealInterval`], or any radius is non-positive.
    pub fn validate(&self) -> Result<(), SolveError> {
        match *self {
            Self::RealInterval { lower, upper } => {
                if !lower.is_finite() || !upper.is_finite() || lower >= upper {
                    return Err(SolveError::InvalidOption {
                        name: "contour",
                        requirement: "finite real interval with lower < upper",
                    });
                }
            }
            Self::Circle { center, radius } => {
                if !center.is_finite() {
                    return Err(SolveError::InvalidOption {
                        name: "center",
                        requirement: "finite complex number",
                    });
                }

                if !radius.is_finite() || radius <= 0.0 {
                    return Err(SolveError::InvalidOption {
                        name: "radius",
                        requirement: "finite and strictly positive",
                    });
                }
            }
            Self::Ellipse {
                center,
                radius_re,
                radius_im,
                rotation_rad,
            } => {
                if !center.is_finite() {
                    return Err(SolveError::InvalidOption {
                        name: "center",
                        requirement: "finite complex number",
                    });
                }

                if !radius_re.is_finite() || radius_re <= 0.0 {
                    return Err(SolveError::InvalidOption {
                        name: "radius_re",
                        requirement: "finite and strictly positive",
                    });
                }

                if !radius_im.is_finite() || radius_im <= 0.0 {
                    return Err(SolveError::InvalidOption {
                        name: "radius_im",
                        requirement: "finite and strictly positive",
                    });
                }

                if !rotation_rad.is_finite() {
                    return Err(SolveError::InvalidOption {
                        name: "rotation_rad",
                        requirement: "finite angle in radians",
                    });
                }
            }
        }

        Ok(())
    }

    /// Return `true` if `z` lies on or inside this contour.
    #[inline]
    pub fn contains(&self, z: Complex<f64>) -> bool {
        self.contains_with_margin(z, 0.0)
    }

    /// Return `true` if `z` lies inside this contour inflated radially by relative margin
    /// `rel_margin >= 0.0`.
    #[inline]
    pub fn contains_with_margin(&self, z: Complex<f64>, rel_margin: f64) -> bool {
        if !z.is_finite() || !rel_margin.is_finite() || rel_margin < 0.0 {
            return false;
        }

        let scale = 1.0 + rel_margin;

        match *self {
            Self::RealInterval { lower, upper } => {
                let center = 0.5 * (lower + upper);
                let radius = 0.5 * (upper - lower);
                let dx = z.re - center;
                let dy = z.im;
                dx.hypot(dy) <= radius * scale
            }
            Self::Circle { center, radius } => {
                let dx = z.re - center.re;
                let dy = z.im - center.im;
                dx.hypot(dy) <= radius * scale
            }
            Self::Ellipse {
                center,
                radius_re,
                radius_im,
                rotation_rad,
            } => {
                let dx = z.re - center.re;
                let dy = z.im - center.im;
                let (sin_r, cos_r) = rotation_rad.sin_cos();
                let u = cos_r * dx + sin_r * dy;
                let v = -sin_r * dx + cos_r * dy;
                (u / (radius_re * scale)).hypot(v / (radius_im * scale)) <= 1.0
            }
        }
    }
}

/// Configuration options for [`feast_hermitian_generalized`] and [`feast_general`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeastOptions {
    /// Initial search subspace dimension `m_0` (must be `>= 1` and strictly larger than the
    /// expected number of interior eigenvalues; default `16`).
    pub subspace_dim: usize,
    /// Number of quadrature nodes: Gauss–Legendre nodes on the upper half-contour for Hermitian
    /// `RealInterval` solves (default `8`), or nodes around the full closed contour for general
    /// solves (see [`Self::default_general`] for `16`); must be `>= 2`.
    pub quadrature_nodes: usize,
    /// Maximum number of FEAST subspace refinement iterations (`15` by default, must be `>= 1`).
    pub max_refinements: usize,
    /// Relative residual stopping tolerance
    /// `‖A x − λ B x‖₂ / ((‖A‖₁ + |λ| ‖B‖₁) ‖x‖₂) <= rtol` (`1e-11` by default).
    pub rtol: f64,
    /// Sparse LU options applied to each shifted matrix `z_q B − A`.
    pub lu_options: LuOptions,
    /// Deterministic PRNG seed for initial search subspace generation.
    pub seed: u64,
}

impl Default for FeastOptions {
    #[inline]
    fn default() -> Self {
        Self {
            subspace_dim: DEFAULT_FEAST_SUBSPACE_DIM,
            quadrature_nodes: DEFAULT_FEAST_HERM_NODES,
            max_refinements: DEFAULT_FEAST_MAX_REFINEMENTS,
            rtol: DEFAULT_FEAST_RTOL,
            lu_options: LuOptions::default(),
            seed: DEFAULT_FEAST_SEED,
        }
    }
}

impl FeastOptions {
    /// Default options tailored for full-contour non-Hermitian [`feast_general`] (`16` nodes).
    #[inline]
    pub fn default_general() -> Self {
        Self {
            quadrature_nodes: DEFAULT_FEAST_GENERAL_NODES,
            ..Self::default()
        }
    }

    /// Return a copy with search subspace dimension `subspace_dim` updated.
    #[inline]
    pub fn with_subspace_dim(mut self, subspace_dim: usize) -> Self {
        self.subspace_dim = subspace_dim;
        self
    }

    /// Return a copy with `quadrature_nodes` updated.
    #[inline]
    pub fn with_quadrature_nodes(mut self, quadrature_nodes: usize) -> Self {
        self.quadrature_nodes = quadrature_nodes;
        self
    }

    /// Return a copy with `max_refinements` updated.
    #[inline]
    pub fn with_max_refinements(mut self, max_refinements: usize) -> Self {
        self.max_refinements = max_refinements;
        self
    }

    /// Return a copy with relative residual tolerance `rtol` updated.
    #[inline]
    pub fn with_rtol(mut self, rtol: f64) -> Self {
        self.rtol = rtol;
        self
    }

    /// Return a copy with `lu_options` updated.
    #[inline]
    pub fn with_lu_options(mut self, lu_options: LuOptions) -> Self {
        self.lu_options = lu_options;
        self
    }

    /// Return a copy with initial subspace PRNG seed `seed` updated.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validate all option fields.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `subspace_dim == 0`, `quadrature_nodes < 2`,
    /// `max_refinements == 0`, `rtol` is not finite and strictly positive, or `lu_options.numeric`
    /// fails validation.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.subspace_dim == 0 {
            return Err(SolveError::InvalidOption {
                name: "subspace_dim",
                requirement: "at least 1",
            });
        }

        if self.quadrature_nodes < 2 {
            return Err(SolveError::InvalidOption {
                name: "quadrature_nodes",
                requirement: "at least 2",
            });
        }

        if self.max_refinements == 0 {
            return Err(SolveError::InvalidOption {
                name: "max_refinements",
                requirement: "at least 1",
            });
        }

        if !self.rtol.is_finite() || self.rtol <= 0.0 {
            return Err(SolveError::InvalidOption {
                name: "rtol",
                requirement: "finite and strictly positive",
            });
        }

        self.lu_options.numeric.validate()?;
        Ok(())
    }
}

/// Output returned by [`feast_hermitian_generalized`], [`feast_general`], and
/// [`shift_invert_eigenvalues`].
#[derive(Clone, Debug, PartialEq)]
pub struct FeastResult {
    /// Computed eigenvalues (strictly real with `im == 0.0` sorted ascending for Hermitian
    /// `FEAST`; sorted by `(re, im)` for general `FEAST`; sorted by distance to shift for
    /// shift-invert).
    pub eigenvalues: Vec<Complex<f64>>,
    /// Unit-2-norm right eigenvector matrix (`n × k`), where column `j` corresponds to
    /// `eigenvalues[j]`.
    pub eigenvectors: Mat<Complex<f64>>,
    /// Scaled relative residuals `‖A x_j − λ_j B x_j‖₂ / ((‖A‖₁ + |λ_j| ‖B‖₁) ‖x_j‖₂)`.
    pub residuals: Vec<f64>,
    /// Number of refinement / restart iterations executed.
    pub iterations: usize,
    /// `true` if all reported eigenpairs satisfied `rtol` (or the target contour was confirmed
    /// empty).
    pub converged: bool,
    /// Total right-hand-side vector solves performed across all shifted sparse LU solves.
    pub total_linear_solves: usize,
}

/// Configuration options for [`shift_invert_eigenvalues`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShiftInvertOptions {
    /// Number of eigenvalues `k` nearest the target shift to compute (`4` by default, `>= 1`).
    pub num_eigenvalues: usize,
    /// Krylov subspace dimension (`0` selects an automatic dimension `max(2*k + 8, 20).min(n)`).
    pub subspace_dim: usize,
    /// Maximum number of Arnoldi restart cycles (`50` by default, `>= 1`).
    pub max_restarts: usize,
    /// Relative residual convergence tolerance (`1e-11` by default).
    pub rtol: f64,
    /// Sparse LU options applied to the shifted matrix `A − σ B`.
    pub lu_options: LuOptions,
    /// Deterministic PRNG seed for initial starting vectors.
    pub seed: u64,
}

impl Default for ShiftInvertOptions {
    #[inline]
    fn default() -> Self {
        Self {
            num_eigenvalues: DEFAULT_SI_NUM_EIGS,
            subspace_dim: 0,
            max_restarts: DEFAULT_SI_MAX_RESTARTS,
            rtol: DEFAULT_SI_RTOL,
            lu_options: LuOptions::default(),
            seed: DEFAULT_SI_SEED,
        }
    }
}

impl ShiftInvertOptions {
    /// Return a copy with `num_eigenvalues` updated.
    #[inline]
    pub fn with_num_eigenvalues(mut self, num_eigenvalues: usize) -> Self {
        self.num_eigenvalues = num_eigenvalues;
        self
    }

    /// Return a copy with `subspace_dim` updated (`0` enables automatic sizing).
    #[inline]
    pub fn with_subspace_dim(mut self, subspace_dim: usize) -> Self {
        self.subspace_dim = subspace_dim;
        self
    }

    /// Return a copy with `max_restarts` updated.
    #[inline]
    pub fn with_max_restarts(mut self, max_restarts: usize) -> Self {
        self.max_restarts = max_restarts;
        self
    }

    /// Return a copy with relative residual tolerance `rtol` updated.
    #[inline]
    pub fn with_rtol(mut self, rtol: f64) -> Self {
        self.rtol = rtol;
        self
    }

    /// Return a copy with `lu_options` updated.
    #[inline]
    pub fn with_lu_options(mut self, lu_options: LuOptions) -> Self {
        self.lu_options = lu_options;
        self
    }

    /// Return a copy with initial starting-vector PRNG seed `seed` updated.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validate all option fields.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `num_eigenvalues == 0`, `max_restarts == 0`,
    /// `rtol` is not finite and strictly positive, or `lu_options.numeric` fails validation.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.num_eigenvalues == 0 {
            return Err(SolveError::InvalidOption {
                name: "num_eigenvalues",
                requirement: "at least 1",
            });
        }

        if self.max_restarts == 0 {
            return Err(SolveError::InvalidOption {
                name: "max_restarts",
                requirement: "at least 1",
            });
        }

        if !self.rtol.is_finite() || self.rtol <= 0.0 {
            return Err(SolveError::InvalidOption {
                name: "rtol",
                requirement: "finite and strictly positive",
            });
        }

        self.lu_options.numeric.validate()?;
        Ok(())
    }
}

/// Compute all eigenvalues and unit-norm eigenvectors of a Hermitian / real-symmetric generalized
/// sparse pencil `A x = λ B x` (`A = Aᴴ`, `B = Bᴴ ≻ 0`, or `B = I` when `b` is `None`) inside
/// `contour` using Polizzi's `FEAST` contour-integral eigensolver.
///
/// Both `a` and `b` must store the full Hermitian matrix (both triangles) in CSC or CSR format.
/// Shifted matrices `z_q B − A` share one symbolic analysis, are factored once in parallel across
/// `exec`, and are reused across all refinement iterations (including automatic `1.5×` subspace
/// expansion when `interior.len() >= m_0 - 1`). For real-symmetric pencils (`f32`/`f64`), each
/// complex-symmetric shift `z_q B − A` is factored via [`SparseComplexSymmetricLdlt`] (with
/// transparent [`SparseLu`] fallback), and for real-axis symmetric contours each upper-half
/// Gauss–Legendre node `z_q` serves both `z_q` (`NoTrans`) and `z̄_q` (`ConjTrans`).
///
/// # Errors
///
/// Returns [`SolveError`] if execution is cancelled, `contour` or `options` fails validation,
/// `a` or `b` is non-square or mismatched in dimension, any entry is non-finite, `a` or `b` is
/// not Hermitian, `b` is not positive definite on the projected subspace, a shifted matrix
/// `z_q B − A` is singular, or dense projection / SVD fails.
pub fn feast_hermitian_generalized<T, I>(
    a: CompressedView<'_, T, I>,
    b: Option<CompressedView<'_, T, I>>,
    contour: FeastContour,
    options: FeastOptions,
    exec: Executor<'_>,
) -> Result<FeastResult, SolveError>
where
    T: KernelScalar,
    I: SparseIndex,
{
    exec.check_cancelled()?;
    contour.validate()?;
    options.validate()?;

    let pencil = SparseComplexPencil::from_views(a, b, true, T::Real::IS_F32)?;
    let n = pencil.n;

    if n == 0 {
        return Ok(empty_feast_result(0, 0, true, 0));
    }

    let (nodes, use_half_symmetry) = build_hermitian_quadrature(contour, options.quadrature_nodes);
    let factors =
        factor_shifted_nodes_hermitian(&pencil, &nodes, options.lu_options, T::IS_REAL, exec)?;

    let mut m_cur = options.subspace_dim.min(n);
    let mut expand_seed = options.seed ^ 0xA5A5_5A5A_1234_5678;
    let mut y = build_initial_subspace(n, m_cur, options.seed)?;

    let mut total_linear_solves = 0usize;
    let mut prev_count = usize::MAX;
    let mut prev_empty = false;
    let mut last_saturated = false;
    let mut last_pairs: Vec<(Complex<f64>, Vec<Complex<f64>>, f64)> = Vec::new();

    for iter in 1..=options.max_refinements {
        exec.check_cancelled()?;

        let rhs = pencil.mul_b_dense(y.view())?;
        let nrhs = rhs.ncols();

        let (q_mat, quad_scale, solves_this_iter) = if use_half_symmetry {
            apply_half_symmetric_filter(&factors, &nodes, rhs.view(), exec)?
        } else {
            apply_one_sided_filter(&factors, &nodes, rhs.view(), false, exec)?
        };
        total_linear_solves += solves_this_iter;

        let svd = Svd::new(q_mat.view(), SvdJob::Thin)?;
        let sigmas = svd.singular_values();
        let rank = truncated_rank(sigmas, quad_scale, 1e-13, 1e-14);

        if rank == 0 {
            return Ok(empty_feast_result(n, iter, true, total_linear_solves));
        }

        let u_r = extract_leading_cols(svd.u(), rank);
        let au = pencil.mul_a_dense(u_r.view())?;
        let bu = pencil.mul_b_dense(u_r.view())?;

        let a_q = hermitian_gram(u_r.view(), au.view(), exec);
        let b_q = hermitian_gram(u_r.view(), bu.view(), exec);

        let (ritz_vals, ritz_w) = solve_reduced_hermitian_pencil(a_q.view(), b_q.view(), exec)?;

        let mut interior_meta: Vec<(usize, Complex<f64>)> = Vec::with_capacity(ritz_vals.len());

        for (j, &lam_re) in ritz_vals.iter().enumerate() {
            let lam = Complex::new(lam_re, 0.0);

            if contour.contains_with_margin(lam, 1e-6) {
                interior_meta.push((j, lam));
            }
        }

        let mut interior = Vec::with_capacity(interior_meta.len());

        if !interior_meta.is_empty() {
            let w_selected = gather_cols(ritz_w.view(), &interior_meta);
            let x_lifted = dense_mul(u_r.view(), w_selected.view(), exec);

            for (col_idx, &(_, lam)) in interior_meta.iter().enumerate() {
                let x_unit = extract_normalized_col(x_lifted.view(), col_idx);
                let res = pencil.scaled_residual(lam, &x_unit)?;
                interior.push((lam, x_unit, res));
            }
        }

        interior.sort_by(|lhs, rhs_item| lhs.0.re.total_cmp(&rhs_item.0.re));

        let saturated =
            !interior.is_empty() && interior.len().saturating_add(1) >= m_cur && m_cur < n;
        last_saturated = saturated;

        if interior.is_empty() {
            last_pairs.clear();

            if options.max_refinements == 1 || (iter >= 2 && prev_empty) {
                return Ok(empty_feast_result(n, iter, true, total_linear_solves));
            }

            prev_empty = true;
            prev_count = 0;
        } else if saturated && iter < options.max_refinements {
            // Polizzi 1.5x adaptive subspace expansion reusing all already-factored shifts.
            prev_empty = false;
            prev_count = usize::MAX;
            last_pairs = interior;

            let next_m = (m_cur + m_cur.div_ceil(2)).max(m_cur + 2).min(n);
            y = expand_subspace_orthogonal(u_r.view(), next_m, &mut expand_seed, exec)?;
            m_cur = y.ncols();
            continue;
        } else {
            prev_empty = false;
            let max_res = interior.iter().map(|p| p.2).fold(0.0_f64, f64::max);
            let stabilized = options.max_refinements == 1
                || (iter >= 2 && prev_count == interior.len())
                || (nrhs == n && max_res <= options.rtol);

            if !saturated && max_res <= options.rtol && stabilized {
                return Ok(assemble_feast_result(
                    n,
                    interior,
                    iter,
                    true,
                    total_linear_solves,
                ));
            }

            prev_count = interior.len();
            last_pairs = interior;
        }

        y = u_r;
    }

    let converged =
        !last_pairs.is_empty() && !last_saturated && last_pairs.iter().all(|p| p.2 <= options.rtol);
    Ok(assemble_feast_result(
        n,
        last_pairs,
        options.max_refinements,
        converged,
        total_linear_solves,
    ))
}

/// Compute all eigenvalues and unit-norm right eigenvectors of a general (possibly non-Hermitian,
/// complex, or singular-`B`) sparse pencil `A x = λ B x` inside `contour` using two-sided
/// Petrov–Galerkin `FEAST`.
///
/// Shifted matrices `z_q B − A` share one symbolic sparse LU analysis, are factored once in
/// parallel across `exec`, and are reused for both right (`NoTrans`) and left (`ConjTrans`)
/// spectral contour projectors at every refinement iteration (including automatic `1.5×` subspace
/// expansion when `interior.len() >= m_0 - 1`). Singular mass matrices `B` (e.g. algebraic DAE /
/// MNA circuit nodes) are handled natively because infinite modes are holomorphic inside the
/// contour integral and annihilated by Cauchy's theorem.
///
/// # Errors
///
/// Returns [`SolveError`] if execution is cancelled, `contour` or `options` fails validation,
/// `a` or `b` is non-square or mismatched in dimension, any entry is non-finite, a shifted matrix
/// `z_q B − A` is singular, or dense SVD / QZ fails.
pub fn feast_general<T, I>(
    a: CompressedView<'_, T, I>,
    b: Option<CompressedView<'_, T, I>>,
    contour: FeastContour,
    options: FeastOptions,
    exec: Executor<'_>,
) -> Result<FeastResult, SolveError>
where
    T: KernelScalar,
    I: SparseIndex,
{
    exec.check_cancelled()?;
    contour.validate()?;
    options.validate()?;

    let pencil = SparseComplexPencil::from_views(a, b, false, T::Real::IS_F32)?;
    let n = pencil.n;

    if n == 0 {
        return Ok(empty_feast_result(0, 0, true, 0));
    }

    let nodes = build_full_contour_quadrature(contour, options.quadrature_nodes);

    let mut sym_buf = MemBuffer::new(StackReq::EMPTY);
    let symbolic = SymbolicLu::analyze(
        &pencil.union_pattern,
        options.lu_options.symbolic,
        exec,
        &mut sym_buf,
    )?;

    let factors = factor_shifted_nodes_lu(&pencil, &symbolic, &nodes, options.lu_options, exec)?;
    let mut m_cur = options.subspace_dim.min(n);
    let mut expand_seed_r = options.seed ^ 0xA5A5_5A5A_1234_5678;
    let mut expand_seed_l = options.seed ^ 0x5A5A_A5A5_8765_4321;
    let mut y_r = build_initial_subspace(n, m_cur, options.seed)?;
    let mut y_l = y_r.clone();

    let mut total_linear_solves = 0usize;
    let mut prev_count = usize::MAX;
    let mut prev_empty = false;
    let mut last_saturated = false;
    let mut last_pairs: Vec<(Complex<f64>, Vec<Complex<f64>>, f64)> = Vec::new();

    for iter in 1..=options.max_refinements {
        exec.check_cancelled()?;

        let rhs_r = pencil.mul_b_dense(y_r.view())?;
        let rhs_l = pencil.mul_bh_dense(y_l.view())?;
        let nrhs = rhs_r.ncols();

        let (q_r, scale_r, q_l, scale_l, solves_this_iter) =
            apply_two_sided_filter(&factors, &nodes, rhs_r.view(), rhs_l.view(), exec)?;
        total_linear_solves += solves_this_iter;

        let svd_r = Svd::new(q_r.view(), SvdJob::Thin)?;
        let svd_l = Svd::new(q_l.view(), SvdJob::Thin)?;
        let rank_r = truncated_rank(svd_r.singular_values(), scale_r, 1e-13, 1e-14);
        let rank_l = truncated_rank(svd_l.singular_values(), scale_l, 1e-13, 1e-14);
        let rank = rank_r.min(rank_l);

        if rank == 0 {
            return Ok(empty_feast_result(n, iter, true, total_linear_solves));
        }

        let u_r = extract_leading_cols(svd_r.u(), rank);
        let u_l = extract_leading_cols(svd_l.u(), rank);

        let a_ur = pencil.mul_a_dense(u_r.view())?;
        let b_ur = pencil.mul_b_dense(u_r.view())?;

        let a_q = dense_conj_trans_mul(u_l.view(), a_ur.view(), exec);
        let b_q = dense_conj_trans_mul(u_l.view(), b_ur.view(), exec);

        let geig = GeneralizedEigen::new_with_options(
            a_q.view(),
            b_q.view(),
            QzOptions::default().balance(true),
        )?;
        let pairs = geig.eigenvalues();
        let w_vecs = geig.eigenvectors();

        let max_beta = pairs.iter().map(|&(_, beta)| beta).fold(0.0_f64, f64::max);
        let beta_floor = 1e-12 * max_beta;

        let mut interior_meta: Vec<(usize, Complex<f64>)> = Vec::with_capacity(rank);

        for (j, &(alpha, beta)) in pairs.iter().enumerate() {
            if max_beta == 0.0 || beta <= beta_floor {
                continue;
            }

            let lam = Complex::new(alpha.re / beta, alpha.im / beta);

            if !lam.is_finite() || !contour.contains_with_margin(lam, 1e-6) {
                continue;
            }

            interior_meta.push((j, lam));
        }

        let mut interior = Vec::with_capacity(interior_meta.len());

        if !interior_meta.is_empty() {
            let w_selected = gather_cols(w_vecs, &interior_meta);
            let x_lifted = dense_mul(u_r.view(), w_selected.view(), exec);

            for (col_idx, &(_, lam)) in interior_meta.iter().enumerate() {
                let x_unit = extract_normalized_col(x_lifted.view(), col_idx);
                let res = pencil.scaled_residual(lam, &x_unit)?;
                interior.push((lam, x_unit, res));
            }
        }

        interior.sort_by(|lhs, rhs_item| {
            lhs.0
                .re
                .total_cmp(&rhs_item.0.re)
                .then_with(|| lhs.0.im.total_cmp(&rhs_item.0.im))
        });

        let saturated =
            !interior.is_empty() && interior.len().saturating_add(1) >= m_cur && m_cur < n;
        last_saturated = saturated;

        if interior.is_empty() {
            last_pairs.clear();

            if options.max_refinements == 1 || (iter >= 2 && prev_empty) {
                return Ok(empty_feast_result(n, iter, true, total_linear_solves));
            }

            prev_empty = true;
            prev_count = 0;
        } else if saturated && iter < options.max_refinements {
            // Polizzi 1.5x adaptive subspace expansion reusing all already-factored LU shifts.
            prev_empty = false;
            prev_count = usize::MAX;
            last_pairs = interior;

            let next_m = (m_cur + m_cur.div_ceil(2)).max(m_cur + 2).min(n);
            let exp_r = expand_subspace_orthogonal(u_r.view(), next_m, &mut expand_seed_r, exec)?;
            let exp_l = expand_subspace_orthogonal(u_l.view(), next_m, &mut expand_seed_l, exec)?;
            let common = exp_r.ncols().min(exp_l.ncols());
            y_r = extract_leading_cols(exp_r.view(), common);
            y_l = extract_leading_cols(exp_l.view(), common);
            m_cur = common;
            continue;
        } else {
            prev_empty = false;
            let max_res = interior.iter().map(|p| p.2).fold(0.0_f64, f64::max);
            let stabilized = options.max_refinements == 1
                || (iter >= 2 && prev_count == interior.len())
                || (nrhs == n && max_res <= options.rtol);

            if !saturated && max_res <= options.rtol && stabilized {
                return Ok(assemble_feast_result(
                    n,
                    interior,
                    iter,
                    true,
                    total_linear_solves,
                ));
            }

            prev_count = interior.len();
            last_pairs = interior;
        }

        y_r = u_r;
        y_l = u_l;
    }

    let converged =
        !last_pairs.is_empty() && !last_saturated && last_pairs.iter().all(|p| p.2 <= options.rtol);
    Ok(assemble_feast_result(
        n,
        last_pairs,
        options.max_refinements,
        converged,
        total_linear_solves,
    ))
}

/// Compute the `k` eigenvalues and unit-norm right eigenvectors of `A x = λ B x` nearest a
/// complex target `shift` (`σ`) using thick-restarted block shift-invert Arnoldi.
///
/// Factors `A − σ B` once via [`SparseLu`] and reuses both that factorization and the retained
/// `S · Q_keep = (S · Q_r) U_Y` vectors across restarts, avoiding redundant triangular solves
/// for kept Ritz directions. Returned eigenpairs are ordered by ascending distance `|λ − σ|`.
///
/// # Errors
///
/// Returns [`SolveError`] if execution is cancelled, `shift` is non-finite, `options` fails
/// validation, `a` or `b` is non-square or mismatched in dimension, any entry is non-finite,
/// `A − σ B` is singular, or internal solves / dense eigensolves fail.
pub fn shift_invert_eigenvalues<T, I>(
    a: CompressedView<'_, T, I>,
    b: Option<CompressedView<'_, T, I>>,
    shift: Complex<f64>,
    options: ShiftInvertOptions,
    exec: Executor<'_>,
) -> Result<FeastResult, SolveError>
where
    T: KernelScalar,
    I: SparseIndex,
{
    exec.check_cancelled()?;
    options.validate()?;

    if !shift.is_finite() {
        return Err(SolveError::NonFinite);
    }

    let pencil = SparseComplexPencil::from_views(a, b, false, T::Real::IS_F32)?;
    let n = pencil.n;

    if n == 0 {
        return Ok(empty_feast_result(0, 0, true, 0));
    }

    let k = options.num_eigenvalues.min(n);
    let max_subspace = if options.subspace_dim == 0 {
        (2 * k + 8).max(20).min(n)
    } else {
        options.subspace_dim.max(k).min(n)
    };
    let block_size = (k + 4).min(max_subspace);

    // Factor `M = A − σ B` once (`-(σ B − A)` so `M⁻¹ B x = (λ − σ)⁻¹ x`).
    let mut sym_buf = MemBuffer::new(StackReq::EMPTY);
    let symbolic = SymbolicLu::analyze(
        &pencil.union_pattern,
        options.lu_options.symbolic,
        exec,
        &mut sym_buf,
    )?;

    let shifted_mat = pencil.build_a_minus_z_b(shift)?;
    let mut factor_buf = MemBuffer::new(StackReq::EMPTY);
    let lu = SparseLu::factor(
        shifted_mat.as_view(),
        &symbolic,
        options.lu_options.numeric,
        exec,
        &mut factor_buf,
    )?;

    let mut solve_buf = MemBuffer::new(StackReq::EMPTY);
    let mut start_block = Some(build_initial_subspace(n, block_size, options.seed)?);
    let mut retained: Option<RetainedBasis> = None;
    let mut total_linear_solves = 0usize;
    let mut last_pairs: Vec<(Complex<f64>, Vec<Complex<f64>>, f64)> = Vec::new();

    for restart in 1..=options.max_restarts {
        exec.check_cancelled()?;

        let mut q_cols: Vec<Vec<Complex<f64>>> = Vec::with_capacity(max_subspace);
        let mut sq_cols: Vec<Vec<Complex<f64>>> = Vec::with_capacity(max_subspace);
        let mut invariant_closed = false;

        // Reuse retained `(Q_keep, S · Q_keep)` directly without re-solving `(A − σ B)⁻¹ B Q_keep`.
        let mut current_opt = if let Some((q_keep, sq_keep)) = retained.take() {
            let kept_cols = q_keep.ncols();

            for c in 0..kept_cols {
                q_cols.push((0..n).map(|r| q_keep[(r, c)]).collect());
                sq_cols.push((0..n).map(|r| sq_keep[(r, c)]).collect());
            }

            if q_cols.len() < max_subspace {
                let remaining = max_subspace - q_cols.len();
                let next_cols = orthogonalize_block_against(&sq_keep, &q_cols, remaining);

                if next_cols.is_empty() {
                    invariant_closed = true;
                    None
                } else {
                    Some(cols_to_mat(n, &next_cols))
                }
            } else {
                None
            }
        } else {
            start_block.take()
        };

        while let Some(current) = current_opt {
            exec.check_cancelled()?;

            let mut w_mat = pencil.mul_b_dense(current.view())?;
            let cols_now = w_mat.ncols();
            lu.solve_in_place(w_mat.view_mut(), ConjTrans::NoTrans, exec, &mut solve_buf)?;
            total_linear_solves += cols_now;

            for c in 0..cols_now {
                q_cols.push((0..n).map(|r| current[(r, c)]).collect());
                sq_cols.push((0..n).map(|r| w_mat[(r, c)]).collect());
            }

            if q_cols.len() >= max_subspace {
                break;
            }

            let remaining = max_subspace - q_cols.len();
            let next_cols = orthogonalize_block_against(&w_mat, &q_cols, remaining);

            if next_cols.is_empty() {
                invariant_closed = true;
                break;
            }

            current_opt = Some(cols_to_mat(n, &next_cols));
        }

        let r = q_cols.len();

        if r == 0 {
            return Ok(empty_feast_result(n, restart, true, total_linear_solves));
        }

        let q_mat = cols_to_mat(n, &q_cols);
        let sq_mat = cols_to_mat(n, &sq_cols);

        // Form Rayleigh–Ritz matrix `H = Qᴴ (S Q)` (`r × r`) via BLAS-3 `gemm_conj`.
        let h_mat = dense_conj_trans_mul(q_mat.view(), sq_mat.view(), exec);

        let eig = Eigen::new(h_mat.view())?;
        let thetas = eig.eigenvalues();
        let y_vecs = eig.eigenvectors();

        let mut order: Vec<usize> = (0..r).collect();
        order.sort_by(|&a_idx, &b_idx| {
            let ma = thetas[a_idx].abs();
            let mb = thetas[b_idx].abs();
            mb.total_cmp(&ma)
        });

        let max_theta = order.first().map_or(0.0, |&idx| thetas[idx].abs());
        let theta_floor = 1e-14 * max_theta;

        let mut cand_meta: Vec<(usize, Complex<f64>)> = Vec::with_capacity(k);

        for &idx in &order {
            if cand_meta.len() >= k {
                break;
            }

            let theta = thetas[idx];

            if max_theta == 0.0 || theta.abs() <= theta_floor {
                continue;
            }

            let lam = shift + KernelScalar::div_fast(Complex::ONE, theta);

            if !lam.is_finite() {
                continue;
            }

            cand_meta.push((idx, lam));
        }

        let mut candidates: Vec<(Complex<f64>, Vec<Complex<f64>>, f64)> =
            Vec::with_capacity(cand_meta.len());

        if !cand_meta.is_empty() {
            let y_cand = gather_cols(y_vecs, &cand_meta);
            let x_lifted = dense_mul(q_mat.view(), y_cand.view(), exec);

            for (col_idx, &(_, lam)) in cand_meta.iter().enumerate() {
                let x_unit = extract_normalized_col(x_lifted.view(), col_idx);
                let res = pencil.scaled_residual(lam, &x_unit)?;
                candidates.push((lam, x_unit, res));
            }
        }

        candidates.sort_by(|lhs, rhs_item| {
            let dl = (lhs.0 - shift).abs();
            let dr = (rhs_item.0 - shift).abs();
            dl.total_cmp(&dr)
                .then_with(|| lhs.0.re.total_cmp(&rhs_item.0.re))
                .then_with(|| lhs.0.im.total_cmp(&rhs_item.0.im))
        });

        let target_count = if invariant_closed {
            candidates.len()
        } else {
            k
        };
        let all_converged =
            candidates.len() >= target_count && candidates.iter().all(|p| p.2 <= options.rtol);

        if all_converged {
            return Ok(assemble_feast_result(
                n,
                candidates,
                restart,
                true,
                total_linear_solves,
            ));
        }

        last_pairs = candidates;

        // Thick-restart in small `r × keep` Ritz coordinates: since `Q_r` is orthonormal, an
        // orthonormal basis `U_Y` for `Y_keep` yields both orthonormal `Q_keep = Q_r U_Y` and
        // exact `S · Q_keep = (S · Q_r) U_Y` via two BLAS-3 GEMMs with zero sparse solves!
        let keep = block_size.min(r);
        let mut y_keep_raw = Mat::<Complex<f64>>::zeros(r, keep);

        for (col_out, &idx) in order.iter().take(keep).enumerate() {
            let col_norm = col_norm_2(y_vecs, idx);
            let inv_norm = if col_norm > 0.0 && col_norm.is_finite() {
                1.0 / col_norm
            } else {
                1.0
            };

            for row in 0..r {
                y_keep_raw[(row, col_out)] = y_vecs[(row, idx)].scale(inv_norm);
            }
        }

        let svd_y = Svd::new(y_keep_raw.view(), SvdJob::Thin)?;
        let r_keep = truncated_rank(svd_y.singular_values(), 1.0, 1e-13, 1e-15).max(1);
        let u_y = extract_leading_cols(svd_y.u(), r_keep);

        let q_keep = dense_mul(q_mat.view(), u_y.view(), exec);
        let sq_keep = dense_mul(sq_mat.view(), u_y.view(), exec);

        if r_keep < max_subspace {
            retained = Some((q_keep, sq_keep));
        } else {
            // Degenerate user configuration (`subspace_dim == block_size < n`): advance one
            // subspace-iteration step using `sq_keep` so the next restart still makes progress.
            let svd_sq = Svd::new(sq_keep.view(), SvdJob::Thin)?;
            let r_sq = truncated_rank(svd_sq.singular_values(), 1.0, 1e-13, 1e-15).max(1);
            start_block = Some(extract_leading_cols(svd_sq.u(), r_sq));
        }
    }

    let converged = last_pairs.len() == k && last_pairs.iter().all(|p| p.2 <= options.rtol);
    Ok(assemble_feast_result(
        n,
        last_pairs,
        options.max_restarts,
        converged,
        total_linear_solves,
    ))
}

#[derive(Clone, Copy, Debug)]
struct QuadratureNode {
    z: Complex<f64>,
    weight: Complex<f64>,
}

struct SparseComplexPencil {
    n: usize,
    a_csc: CompressedMat<Complex<f64>, usize>,
    b_csc: Option<CompressedMat<Complex<f64>, usize>>,
    a_norm_1: f64,
    b_norm_1: f64,
    union_pattern: CompressedPattern<usize>,
    a_to_union: Vec<usize>,
    b_to_union: Vec<usize>,
}

impl SparseComplexPencil {
    fn from_views<T: KernelScalar, I: SparseIndex>(
        a: CompressedView<'_, T, I>,
        b: Option<CompressedView<'_, T, I>>,
        require_hermitian: bool,
        is_f32: bool,
    ) -> Result<Self, SolveError> {
        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        if let Some(b_view) = b {
            if b_view.nrows() != b_view.ncols() {
                return Err(SolveError::NonSquare);
            }

            if b_view.shape() != a.shape() {
                return Err(SolveError::DimensionMismatch {
                    expected: a.shape(),
                    actual: b_view.shape(),
                });
            }
        }

        let n = a.nrows();
        let a_csc = convert_to_csc_c64(a)?;
        let b_csc = match b {
            Some(b_view) => Some(convert_to_csc_c64(b_view)?),
            None => None,
        };

        if require_hermitian {
            validate_hermitian(&a_csc, is_f32)?;

            if let Some(ref bm) = b_csc {
                validate_hermitian(bm, is_f32)?;
            }
        }

        let a_norm_1 = csc_norm_1(&a_csc);
        let b_norm_1 = match &b_csc {
            Some(bm) => csc_norm_1(bm),
            None => {
                if n == 0 {
                    0.0
                } else {
                    1.0
                }
            }
        };

        let (union_pattern, a_to_union, b_to_union) =
            build_union_pattern_and_maps(&a_csc, b_csc.as_ref())?;

        Ok(Self {
            n,
            a_csc,
            b_csc,
            a_norm_1,
            b_norm_1,
            union_pattern,
            a_to_union,
            b_to_union,
        })
    }

    /// Assemble `z B − A` on the shared union CSC pattern.
    fn build_z_b_minus_a(
        &self,
        z: Complex<f64>,
    ) -> Result<CompressedMat<Complex<f64>, usize>, SolveError> {
        let mut values = vec![Complex::<f64>::ZERO; self.union_pattern.nnz()];

        for (&slot, &a_val) in self.a_to_union.iter().zip(self.a_csc.values()) {
            values[slot] -= a_val;
        }

        match &self.b_csc {
            Some(bm) => {
                for (&slot, &b_val) in self.b_to_union.iter().zip(bm.values()) {
                    values[slot] = Arithmetic::mul_add(z, b_val, values[slot]);
                }
            }
            None => {
                for &slot in &self.b_to_union {
                    values[slot] += z;
                }
            }
        }

        CompressedMat::from_pattern_and_values(self.union_pattern.clone(), values)
            .map_err(SolveError::from)
    }

    /// Assemble `A − z B` on the shared union CSC pattern.
    fn build_a_minus_z_b(
        &self,
        z: Complex<f64>,
    ) -> Result<CompressedMat<Complex<f64>, usize>, SolveError> {
        let mut values = vec![Complex::<f64>::ZERO; self.union_pattern.nnz()];

        for (&slot, &a_val) in self.a_to_union.iter().zip(self.a_csc.values()) {
            values[slot] += a_val;
        }

        let neg_z = -z;

        match &self.b_csc {
            Some(bm) => {
                for (&slot, &b_val) in self.b_to_union.iter().zip(bm.values()) {
                    values[slot] = Arithmetic::mul_add(neg_z, b_val, values[slot]);
                }
            }
            None => {
                for &slot in &self.b_to_union {
                    values[slot] += neg_z;
                }
            }
        }

        CompressedMat::from_pattern_and_values(self.union_pattern.clone(), values)
            .map_err(SolveError::from)
    }

    fn mul_a_dense(
        &self,
        x: MatrixView<'_, Complex<f64>>,
    ) -> Result<Mat<Complex<f64>>, SolveError> {
        let mut out = Mat::<Complex<f64>>::zeros(self.n, x.ncols());
        spmm(
            self.a_csc.as_view(),
            ConjTrans::NoTrans,
            x,
            out.view_mut(),
            Accum::Replace,
            Complex::ONE,
        )?;
        Ok(out)
    }

    fn mul_b_dense(
        &self,
        x: MatrixView<'_, Complex<f64>>,
    ) -> Result<Mat<Complex<f64>>, SolveError> {
        match &self.b_csc {
            Some(bm) => {
                let mut out = Mat::<Complex<f64>>::zeros(self.n, x.ncols());
                spmm(
                    bm.as_view(),
                    ConjTrans::NoTrans,
                    x,
                    out.view_mut(),
                    Accum::Replace,
                    Complex::ONE,
                )?;
                Ok(out)
            }
            None => {
                let mut out = Mat::<Complex<f64>>::zeros(x.nrows(), x.ncols());

                for i in 0..x.nrows() {
                    for j in 0..x.ncols() {
                        out[(i, j)] = x[(i, j)];
                    }
                }

                Ok(out)
            }
        }
    }

    fn mul_bh_dense(
        &self,
        x: MatrixView<'_, Complex<f64>>,
    ) -> Result<Mat<Complex<f64>>, SolveError> {
        match &self.b_csc {
            Some(bm) => {
                let mut out = Mat::<Complex<f64>>::zeros(self.n, x.ncols());
                spmm(
                    bm.as_view(),
                    ConjTrans::ConjTrans,
                    x,
                    out.view_mut(),
                    Accum::Replace,
                    Complex::ONE,
                )?;
                Ok(out)
            }
            None => self.mul_b_dense(x),
        }
    }

    fn scaled_residual(&self, lambda: Complex<f64>, x: &[Complex<f64>]) -> Result<f64, SolveError> {
        let mut r = vec![Complex::<f64>::ZERO; self.n];
        spmv(
            self.a_csc.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(x),
            VectorViewMut::from_slice(&mut r),
            Accum::Replace,
            Complex::ONE,
        )?;

        match &self.b_csc {
            Some(bm) => {
                spmv(
                    bm.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(x),
                    VectorViewMut::from_slice(&mut r),
                    Accum::Add,
                    -lambda,
                )?;
            }
            None => {
                for (ri, &xi) in r.iter_mut().zip(x) {
                    *ri = Arithmetic::mul_add(-lambda, xi, *ri);
                }
            }
        }

        let res_norm = vec_norm_2(&r);
        let x_norm = vec_norm_2(x);
        let denom = (self.a_norm_1 + lambda.abs() * self.b_norm_1) * x_norm;

        if denom == 0.0 {
            Ok(0.0)
        } else {
            Ok(res_norm / denom)
        }
    }
}

fn convert_to_csc_c64<T: KernelScalar, I: SparseIndex>(
    view: CompressedView<'_, T, I>,
) -> Result<CompressedMat<Complex<f64>, usize>, SolveError> {
    let n = view.nrows();
    let mut cols: Vec<Vec<(usize, Complex<f64>)>> = vec![Vec::new(); n];

    match view.major() {
        Major::Col => {
            for (c, col_vec) in cols.iter_mut().enumerate() {
                let (rows, vals) = view.lane(c);
                col_vec.reserve(rows.len());

                for (&r_idx, &v) in rows.iter().zip(vals) {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    col_vec.push((r_idx.to_usize(), to_c64(v)));
                }
            }
        }
        Major::Row => {
            for r in 0..n {
                let (c_indices, vals) = view.lane(r);

                for (&c_idx, &v) in c_indices.iter().zip(vals) {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    cols[c_idx.to_usize()].push((r, to_c64(v)));
                }
            }
        }
    }

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(view.nnz());
    let mut values = Vec::with_capacity(view.nnz());
    ptrs.push(0usize);

    for col in &mut cols {
        col.sort_unstable_by_key(|&(r, _)| r);

        for &(r, v) in col.iter() {
            if let Some(&last_r) = indices.last()
                && indices.len() > *ptrs.last().unwrap()
                && last_r == r
            {
                *values.last_mut().unwrap() += v;
            } else {
                indices.push(r);
                values.push(v);
            }
        }

        ptrs.push(indices.len());
    }

    CompressedMat::new(Major::Col, n, n, ptrs, indices, values).map_err(SolveError::from)
}

fn validate_hermitian(
    mat: &CompressedMat<Complex<f64>, usize>,
    is_f32: bool,
) -> Result<(), SolveError> {
    let n = mat.nrows();
    let mut max_abs = 0.0_f64;

    for &v in mat.values() {
        let m = v.abs();

        if m > max_abs {
            max_abs = m;
        }
    }

    if max_abs == 0.0 {
        return Ok(());
    }

    let tol = (if is_f32 { 1e-4 } else { 1e-10 }) * max_abs;
    let view = mat.as_view();

    for c in 0..n {
        let (rows, vals) = view.lane(c);

        for (&r, &v) in rows.iter().zip(vals) {
            if r == c {
                if v.im.abs() > tol {
                    return Err(SolveError::NotHermitian);
                }
            } else {
                let partner = view.get(c, r).copied().unwrap_or(Complex::ZERO);

                if (v - partner.conj()).abs() > tol {
                    return Err(SolveError::NotHermitian);
                }
            }
        }
    }

    Ok(())
}

fn csc_norm_1(mat: &CompressedMat<Complex<f64>, usize>) -> f64 {
    let view = mat.as_view();
    let mut max_col = 0.0_f64;

    for c in 0..mat.ncols() {
        let (_, vals) = view.lane(c);
        let mut col_sum = 0.0_f64;

        for &v in vals {
            col_sum += v.abs();
        }

        if col_sum > max_col {
            max_col = col_sum;
        }
    }

    max_col
}

type UnionPatternMaps = (CompressedPattern<usize>, Vec<usize>, Vec<usize>);

fn build_union_pattern_and_maps(
    a_csc: &CompressedMat<Complex<f64>, usize>,
    b_csc: Option<&CompressedMat<Complex<f64>, usize>>,
) -> Result<UnionPatternMaps, SolveError> {
    let n = a_csc.nrows();

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(a_csc.nnz() + b_csc.map_or(n, CompressedMat::nnz));
    let mut a_to_union = vec![0usize; a_csc.nnz()];
    let mut b_to_union = vec![0usize; b_csc.map_or(n, CompressedMat::nnz)];

    ptrs.push(0usize);

    for c in 0..n {
        let a_range = a_csc.pattern().lane_range(c);
        let a_rows = &a_csc.pattern().indices()[a_range.clone()];

        match b_csc {
            Some(bm) => {
                let b_range = bm.pattern().lane_range(c);
                let b_rows = &bm.pattern().indices()[b_range.clone()];
                let mut ia = 0usize;
                let mut ib = 0usize;

                while ia < a_rows.len() && ib < b_rows.len() {
                    let ra = a_rows[ia];
                    let rb = b_rows[ib];
                    let pos = indices.len();

                    if ra < rb {
                        indices.push(ra);
                        a_to_union[a_range.start + ia] = pos;
                        ia += 1;
                    } else if rb < ra {
                        indices.push(rb);
                        b_to_union[b_range.start + ib] = pos;
                        ib += 1;
                    } else {
                        indices.push(ra);
                        a_to_union[a_range.start + ia] = pos;
                        b_to_union[b_range.start + ib] = pos;
                        ia += 1;
                        ib += 1;
                    }
                }

                while ia < a_rows.len() {
                    let pos = indices.len();
                    indices.push(a_rows[ia]);
                    a_to_union[a_range.start + ia] = pos;
                    ia += 1;
                }

                while ib < b_rows.len() {
                    let pos = indices.len();
                    indices.push(b_rows[ib]);
                    b_to_union[b_range.start + ib] = pos;
                    ib += 1;
                }
            }
            None => {
                let mut ia = 0usize;
                let mut diag_done = false;

                while ia < a_rows.len() {
                    let ra = a_rows[ia];

                    if !diag_done && c < ra {
                        b_to_union[c] = indices.len();
                        indices.push(c);
                        diag_done = true;
                    }

                    let pos = indices.len();
                    indices.push(ra);
                    a_to_union[a_range.start + ia] = pos;

                    if ra == c {
                        b_to_union[c] = pos;
                        diag_done = true;
                    }

                    ia += 1;
                }

                if !diag_done {
                    b_to_union[c] = indices.len();
                    indices.push(c);
                }
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Col, n, n, ptrs, indices)?;
    Ok((pattern, a_to_union, b_to_union))
}

/// Compute `n`-point Gauss–Legendre quadrature nodes `t_q ∈ (-1, 1)` and weights `ω_q > 0`
/// via Newton's method on Legendre polynomials `P_n(x)`.
fn gauss_legendre_nodes_weights(n: usize) -> Vec<(f64, f64)> {
    debug_assert!(n >= 1);
    let mut nodes_weights = vec![(0.0_f64, 0.0_f64); n];
    let half = n.div_ceil(2);
    let nf = n as f64;

    for k in 0..half {
        // Tricomi asymptotic initial root estimate in `(0, 1]`.
        let mut x = (PI * ((k as f64) + 0.75) / (nf + 0.5)).cos();

        for _ in 0..16 {
            let mut p0 = 1.0_f64;
            let mut p1 = x;

            for j in 2..=n {
                let jf = j as f64;
                let pj = ((2.0 * jf - 1.0) * x * p1 - (jf - 1.0) * p0) / jf;
                p0 = p1;
                p1 = pj;
            }

            let dp = nf * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;

            if dx.abs() <= 1e-15 * (1.0 + x.abs()) {
                break;
            }
        }

        // Final derivative evaluation for exact weight `2 / ((1 - x²) [P_n'(x)]²)`.
        let mut p0 = 1.0_f64;
        let mut p1 = x;

        for j in 2..=n {
            let jf = j as f64;
            let pj = ((2.0 * jf - 1.0) * x * p1 - (jf - 1.0) * p0) / jf;
            p0 = p1;
            p1 = pj;
        }

        let dp = nf * (x * p1 - p0) / (x * x - 1.0);
        let weight = 2.0 / ((1.0 - x * x) * dp * dp);

        nodes_weights[n - 1 - k] = (x, weight);
        nodes_weights[k] = (-x, weight);
    }

    nodes_weights
}

fn build_hermitian_quadrature(
    contour: FeastContour,
    num_nodes: usize,
) -> (Vec<QuadratureNode>, bool) {
    match contour {
        FeastContour::RealInterval { lower, upper } => {
            let center = 0.5 * (lower + upper);
            let radius = 0.5 * (upper - lower);
            (build_upper_semicircle_gl(center, radius, num_nodes), true)
        }
        FeastContour::Circle { center, radius } if center.im == 0.0 => (
            build_upper_semicircle_gl(center.re, radius, num_nodes),
            true,
        ),
        other => (build_full_contour_quadrature(other, num_nodes), false),
    }
}

fn build_upper_semicircle_gl(center_re: f64, radius: f64, num_nodes: usize) -> Vec<QuadratureNode> {
    let gl = gauss_legendre_nodes_weights(num_nodes);
    let mut nodes = Vec::with_capacity(num_nodes);

    for (t_q, omega_q) in gl {
        let theta = FRAC_PI_2 * (1.0 + t_q);
        let (sin_t, cos_t) = theta.sin_cos();
        let exp_i = Complex::new(cos_t, sin_t);
        let z = Complex::new(center_re + radius * cos_t, radius * sin_t);
        let weight = exp_i.scale(0.25 * omega_q * radius);
        nodes.push(QuadratureNode { z, weight });
    }

    nodes
}

fn build_full_contour_quadrature(contour: FeastContour, num_nodes: usize) -> Vec<QuadratureNode> {
    let (center, radius_re, radius_im, rotation_rad) = match contour {
        FeastContour::RealInterval { lower, upper } => (
            Complex::new(0.5 * (lower + upper), 0.0),
            0.5 * (upper - lower),
            0.5 * (upper - lower),
            0.0,
        ),
        FeastContour::Circle { center, radius } => (center, radius, radius, 0.0),
        FeastContour::Ellipse {
            center,
            radius_re,
            radius_im,
            rotation_rad,
        } => (center, radius_re, radius_im, rotation_rad),
    };

    let (sin_rot, cos_rot) = rotation_rad.sin_cos();
    let rot = Complex::new(cos_rot, sin_rot);
    let inv_n = 1.0 / (num_nodes as f64);
    let mut nodes = Vec::with_capacity(num_nodes);

    for q in 0..num_nodes {
        // Half-step offset avoids placing nodes directly on the real or imaginary axes.
        let theta = TAU * ((q as f64) + 0.5) * inv_n;
        let (sin_t, cos_t) = theta.sin_cos();
        let local_pos = Complex::new(radius_re * cos_t, radius_im * sin_t);
        let z = center + rot * local_pos;
        let local_w = Complex::new(radius_im * cos_t * inv_n, radius_re * sin_t * inv_n);
        let weight = rot * local_w;
        nodes.push(QuadratureNode { z, weight });
    }

    nodes
}

type RetainedBasis = (Mat<Complex<f64>>, Mat<Complex<f64>>);

enum ShiftedFactor {
    ComplexSym(Box<SparseComplexSymmetricLdlt<f64, usize>>),
    Lu(SparseLu<Complex<f64>, usize>),
}

impl ShiftedFactor {
    fn solve_in_place(
        &self,
        rhs: MatrixViewMut<'_, Complex<f64>>,
        mode: ConjTrans,
        exec: Executor<'_>,
        solve_buf: &mut MemBuffer,
    ) -> Result<(), SolveError> {
        match self {
            Self::ComplexSym(fac) => fac.solve_in_place(rhs, mode, exec, solve_buf),
            Self::Lu(lu) => lu.solve_in_place(rhs, mode, exec, solve_buf),
        }
    }
}

fn factor_shifted_nodes_lu(
    pencil: &SparseComplexPencil,
    symbolic: &SymbolicLu<usize>,
    nodes: &[QuadratureNode],
    lu_options: LuOptions,
    exec: Executor<'_>,
) -> Result<Vec<SparseLu<Complex<f64>, usize>>, SolveError> {
    let num_nodes = nodes.len();
    let mut slots: Vec<Option<SparseLu<Complex<f64>, usize>>> = vec![None; num_nodes];

    let mut par_buf = MemBuffer::new(exec.fission_scratch_req(StackReq::EMPTY));
    par_for_slice(
        0,
        &mut slots,
        exec,
        MemStack::new(&mut par_buf),
        &|q, slot, lane_exec| {
            let shifted = pencil.build_z_b_minus_a(nodes[q].z)?;
            let mut local_buf = MemBuffer::new(StackReq::EMPTY);
            let lu = SparseLu::factor(
                shifted.as_view(),
                symbolic,
                lu_options.numeric,
                lane_exec,
                &mut local_buf,
            )?;
            *slot = Some(lu);
            Ok(())
        },
    )?;

    Ok(slots.into_iter().map(Option::unwrap).collect())
}

fn factor_shifted_nodes_hermitian(
    pencil: &SparseComplexPencil,
    nodes: &[QuadratureNode],
    lu_options: LuOptions,
    is_real_symmetric: bool,
    exec: Executor<'_>,
) -> Result<Vec<ShiftedFactor>, SolveError> {
    let num_nodes = nodes.len();

    if is_real_symmetric {
        let csym_opts =
            ComplexSymmetricOptions::default().with_ordering(lu_options.symbolic.ordering);
        let mut sym_buf = MemBuffer::new(StackReq::EMPTY);

        match SymbolicComplexSymmetric::analyze(
            &pencil.union_pattern,
            csym_opts,
            exec,
            &mut sym_buf,
        ) {
            Ok(sym_csym) => {
                let mut slots: Vec<Option<ShiftedFactor>> = (0..num_nodes).map(|_| None).collect();
                let mut par_buf = MemBuffer::new(exec.fission_scratch_req(StackReq::EMPTY));

                par_for_slice(
                    0,
                    &mut slots,
                    exec,
                    MemStack::new(&mut par_buf),
                    &|q, slot, lane_exec| {
                        let shifted = pencil.build_z_b_minus_a(nodes[q].z)?;
                        let mut local_buf = MemBuffer::new(StackReq::EMPTY);

                        match SparseComplexSymmetricLdlt::factor(
                            shifted.as_view(),
                            &sym_csym,
                            csym_opts,
                            lane_exec,
                            &mut local_buf,
                        ) {
                            Ok(fac) => {
                                *slot = Some(ShiftedFactor::ComplexSym(Box::new(fac)));
                                Ok(())
                            }
                            Err(SolveError::Cancelled) => Err(SolveError::Cancelled),
                            Err(_) => Ok(()),
                        }
                    },
                )?;

                if slots.iter().any(Option::is_none) {
                    let mut lu_sym_buf = MemBuffer::new(StackReq::EMPTY);
                    let symbolic_lu = SymbolicLu::analyze(
                        &pencil.union_pattern,
                        lu_options.symbolic,
                        exec,
                        &mut lu_sym_buf,
                    )?;
                    let mut par_lu_buf = MemBuffer::new(exec.fission_scratch_req(StackReq::EMPTY));

                    par_for_slice(
                        0,
                        &mut slots,
                        exec,
                        MemStack::new(&mut par_lu_buf),
                        &|q, slot, lane_exec| {
                            if slot.is_some() {
                                return Ok(());
                            }

                            let shifted = pencil.build_z_b_minus_a(nodes[q].z)?;
                            let mut local_buf = MemBuffer::new(StackReq::EMPTY);
                            let lu = SparseLu::factor(
                                shifted.as_view(),
                                &symbolic_lu,
                                lu_options.numeric,
                                lane_exec,
                                &mut local_buf,
                            )?;
                            *slot = Some(ShiftedFactor::Lu(lu));
                            Ok(())
                        },
                    )?;
                }

                return Ok(slots.into_iter().map(Option::unwrap).collect());
            }
            Err(SolveError::Cancelled) => return Err(SolveError::Cancelled),
            Err(_) => {}
        }
    }

    let mut sym_buf = MemBuffer::new(StackReq::EMPTY);
    let symbolic = SymbolicLu::analyze(
        &pencil.union_pattern,
        lu_options.symbolic,
        exec,
        &mut sym_buf,
    )?;
    let lu_factors = factor_shifted_nodes_lu(pencil, &symbolic, nodes, lu_options, exec)?;
    Ok(lu_factors.into_iter().map(ShiftedFactor::Lu).collect())
}

fn apply_half_symmetric_filter(
    factors: &[ShiftedFactor],
    nodes: &[QuadratureNode],
    rhs: MatrixView<'_, Complex<f64>>,
    exec: Executor<'_>,
) -> Result<(Mat<Complex<f64>>, f64, usize), SolveError> {
    let n = rhs.nrows();
    let nrhs = rhs.ncols();
    let num_nodes = factors.len();
    let mut node_results: Vec<Option<(Mat<Complex<f64>>, f64)>> = vec![None; num_nodes];

    let mut par_buf = MemBuffer::new(exec.fission_scratch_req(StackReq::EMPTY));
    par_for_slice(
        0,
        &mut node_results,
        exec,
        MemStack::new(&mut par_buf),
        &|q, slot, lane_exec| {
            let mut w_upper = copy_mat(rhs);
            let mut w_lower = copy_mat(rhs);
            let mut solve_buf = MemBuffer::new(StackReq::EMPTY);

            factors[q].solve_in_place(
                w_upper.view_mut(),
                ConjTrans::NoTrans,
                lane_exec,
                &mut solve_buf,
            )?;
            factors[q].solve_in_place(
                w_lower.view_mut(),
                ConjTrans::ConjTrans,
                lane_exec,
                &mut solve_buf,
            )?;

            let wq = nodes[q].weight;
            let wq_conj = wq.conj();
            let scale = wq.abs()
                * (mat_frobenius_norm(w_upper.view()) + mat_frobenius_norm(w_lower.view()));

            for i in 0..n {
                for j in 0..nrhs {
                    let upper_val = w_upper[(i, j)];
                    let lower_val = w_lower[(i, j)];
                    w_upper[(i, j)] = Arithmetic::mul_add(wq_conj, lower_val, wq * upper_val);
                }
            }

            *slot = Some((w_upper, scale));
            Ok(())
        },
    )?;

    let mut q_mat = Mat::<Complex<f64>>::zeros(n, nrhs);
    let mut quad_scale = 0.0_f64;

    for (partial, scale) in node_results.into_iter().map(Option::unwrap) {
        quad_scale += scale;

        for i in 0..n {
            for j in 0..nrhs {
                q_mat[(i, j)] += partial[(i, j)];
            }
        }
    }

    Ok((q_mat, quad_scale, 2 * num_nodes * nrhs))
}

fn apply_one_sided_filter(
    factors: &[ShiftedFactor],
    nodes: &[QuadratureNode],
    rhs: MatrixView<'_, Complex<f64>>,
    adjoint: bool,
    exec: Executor<'_>,
) -> Result<(Mat<Complex<f64>>, f64, usize), SolveError> {
    let n = rhs.nrows();
    let nrhs = rhs.ncols();
    let num_nodes = factors.len();
    let mode = if adjoint {
        ConjTrans::ConjTrans
    } else {
        ConjTrans::NoTrans
    };
    let mut node_results: Vec<Option<(Mat<Complex<f64>>, f64)>> = vec![None; num_nodes];

    let mut par_buf = MemBuffer::new(exec.fission_scratch_req(StackReq::EMPTY));
    par_for_slice(
        0,
        &mut node_results,
        exec,
        MemStack::new(&mut par_buf),
        &|q, slot, lane_exec| {
            let mut sol = copy_mat(rhs);
            let mut solve_buf = MemBuffer::new(StackReq::EMPTY);

            factors[q].solve_in_place(sol.view_mut(), mode, lane_exec, &mut solve_buf)?;

            let wq = if adjoint {
                nodes[q].weight.conj()
            } else {
                nodes[q].weight
            };
            let scale = wq.abs() * mat_frobenius_norm(sol.view());

            for i in 0..n {
                for j in 0..nrhs {
                    sol[(i, j)] *= wq;
                }
            }

            *slot = Some((sol, scale));
            Ok(())
        },
    )?;

    let mut q_mat = Mat::<Complex<f64>>::zeros(n, nrhs);
    let mut quad_scale = 0.0_f64;

    for (partial, scale) in node_results.into_iter().map(Option::unwrap) {
        quad_scale += scale;

        for i in 0..n {
            for j in 0..nrhs {
                q_mat[(i, j)] += partial[(i, j)];
            }
        }
    }

    Ok((q_mat, quad_scale, num_nodes * nrhs))
}

type TwoSidedFilterOutput = (Mat<Complex<f64>>, f64, Mat<Complex<f64>>, f64, usize);
type TwoSidedNodePartial = (Mat<Complex<f64>>, f64, Mat<Complex<f64>>, f64);

fn apply_two_sided_filter(
    factors: &[SparseLu<Complex<f64>, usize>],
    nodes: &[QuadratureNode],
    rhs_r: MatrixView<'_, Complex<f64>>,
    rhs_l: MatrixView<'_, Complex<f64>>,
    exec: Executor<'_>,
) -> Result<TwoSidedFilterOutput, SolveError> {
    let n = rhs_r.nrows();
    let nrhs = rhs_r.ncols();
    let num_nodes = factors.len();
    let mut node_results: Vec<Option<TwoSidedNodePartial>> = vec![None; num_nodes];

    let mut par_buf = MemBuffer::new(exec.fission_scratch_req(StackReq::EMPTY));
    par_for_slice(
        0,
        &mut node_results,
        exec,
        MemStack::new(&mut par_buf),
        &|q, slot, lane_exec| {
            let mut sol_r = copy_mat(rhs_r);
            let mut sol_l = copy_mat(rhs_l);
            let mut solve_buf = MemBuffer::new(StackReq::EMPTY);

            factors[q].solve_in_place(
                sol_r.view_mut(),
                ConjTrans::NoTrans,
                lane_exec,
                &mut solve_buf,
            )?;
            factors[q].solve_in_place(
                sol_l.view_mut(),
                ConjTrans::ConjTrans,
                lane_exec,
                &mut solve_buf,
            )?;

            let wq = nodes[q].weight;
            let wq_conj = wq.conj();
            let scale_r = wq.abs() * mat_frobenius_norm(sol_r.view());
            let scale_l = wq.abs() * mat_frobenius_norm(sol_l.view());

            for i in 0..n {
                for j in 0..nrhs {
                    sol_r[(i, j)] *= wq;
                    sol_l[(i, j)] *= wq_conj;
                }
            }

            *slot = Some((sol_r, scale_r, sol_l, scale_l));
            Ok(())
        },
    )?;

    let mut q_r = Mat::<Complex<f64>>::zeros(n, nrhs);
    let mut q_l = Mat::<Complex<f64>>::zeros(n, nrhs);
    let mut total_scale_r = 0.0_f64;
    let mut total_scale_l = 0.0_f64;

    for (pr, sr, pl, sl) in node_results.into_iter().map(Option::unwrap) {
        total_scale_r += sr;
        total_scale_l += sl;

        for i in 0..n {
            for j in 0..nrhs {
                q_r[(i, j)] += pr[(i, j)];
                q_l[(i, j)] += pl[(i, j)];
            }
        }
    }

    Ok((q_r, total_scale_r, q_l, total_scale_l, 2 * num_nodes * nrhs))
}

/// Deterministic binary-fission parallel execution across independent slice slots.
fn par_for_slice<T: Send, F>(
    base: usize,
    out: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
    f: &F,
) -> Result<(), SolveError>
where
    F: Fn(usize, &mut T, Executor<'_>) -> Result<(), SolveError> + Sync,
{
    let count = out.len();

    if exec.lanes() <= 1 || count <= 1 {
        for (offset, slot) in out.iter_mut().enumerate() {
            exec.check_cancelled()?;
            f(base + offset, slot, exec)?;
        }

        return Ok(());
    }

    let mid = count / 2;
    let (lo, hi) = out.split_at_mut(mid);
    let (rl, rr) = exec.join(
        stack,
        |le, ls| par_for_slice(base, lo, le, ls, f),
        |re, rs| par_for_slice(base + mid, hi, re, rs, f),
    );
    rl?;
    rr
}

fn solve_reduced_hermitian_pencil(
    a_q: MatrixView<'_, Complex<f64>>,
    b_q: MatrixView<'_, Complex<f64>>,
    exec: Executor<'_>,
) -> Result<(Vec<f64>, Mat<Complex<f64>>), SolveError> {
    match GeneralizedHermitianEigen::new(a_q, b_q, Side::Lower) {
        Ok(geig) => Ok(geig.into_parts()),
        Err(SolveError::Numeric(NumericError::NotPositiveDefinite { .. })) => {
            // Fall back to eigendecomposition of `B_Q` to distinguish genuine indefiniteness from
            // numerical semidefiniteness caused by overestimated subspace dimension `m_0`.
            let b_eig = HermitianEigen::new(b_q, Side::Lower)?;
            let b_vals = b_eig.eigenvalues();
            let b_vecs = b_eig.eigenvectors();
            let r = b_vals.len();

            if r == 0 {
                return Ok((Vec::new(), Mat::zeros(0, 0)));
            }

            let max_eig = b_vals[r - 1];
            let min_eig = b_vals[0];

            if max_eig <= 0.0 || min_eig < -1e-9 * max_eig {
                return Err(SolveError::not_positive_definite(0));
            }

            let cutoff = 1e-13 * max_eig;
            let keep: Vec<usize> = (0..r).filter(|&idx| b_vals[idx] > cutoff).collect();

            if keep.is_empty() {
                return Err(SolveError::not_positive_definite(0));
            }

            let k = keep.len();
            let mut s_mat = Mat::<Complex<f64>>::zeros(r, k);

            for (col_idx, &eig_idx) in keep.iter().enumerate() {
                let inv_sqrt = 1.0 / b_vals[eig_idx].sqrt();

                for row in 0..r {
                    s_mat[(row, col_idx)] = b_vecs[(row, eig_idx)].scale(inv_sqrt);
                }
            }

            let a_s = dense_mul(a_q, s_mat.view(), exec);
            let mut reduced = dense_conj_trans_mul(s_mat.view(), a_s.view(), exec);
            symmetrize_hermitian_in_place(&mut reduced);

            let eig = HermitianEigen::new(reduced.view(), Side::Lower)?;
            let (vals, z_vecs) = eig.into_parts();
            let w_vecs = dense_mul(s_mat.view(), z_vecs.view(), exec);
            Ok((vals, w_vecs))
        }
        Err(err) => Err(err),
    }
}

fn hermitian_gram(
    left: MatrixView<'_, Complex<f64>>,
    right: MatrixView<'_, Complex<f64>>,
    exec: Executor<'_>,
) -> Mat<Complex<f64>> {
    let mut out = dense_conj_trans_mul(left, right, exec);
    symmetrize_hermitian_in_place(&mut out);
    out
}

fn symmetrize_hermitian_in_place(mat: &mut Mat<Complex<f64>>) {
    let n = mat.nrows();

    for i in 0..n {
        mat[(i, i)] = Complex::new(mat[(i, i)].re, 0.0);

        for j in 0..i {
            let avg = (mat[(i, j)] + mat[(j, i)].conj()).scale(0.5);
            mat[(i, j)] = avg;
            mat[(j, i)] = avg.conj();
        }
    }
}

/// Compute `leftᴴ * right` via BLAS-3 [`gemm_conj`].
fn dense_conj_trans_mul(
    left: MatrixView<'_, Complex<f64>>,
    right: MatrixView<'_, Complex<f64>>,
    exec: Executor<'_>,
) -> Mat<Complex<f64>> {
    let m = left.ncols();
    let k = left.nrows();
    let n = right.ncols();
    let mut out = Mat::<Complex<f64>>::zeros(m, n);

    if m == 0 || n == 0 || k == 0 {
        return out;
    }

    let left_t = left.transpose();
    let mut buf = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(m, k, n, exec));
    gemm_conj(
        left_t,
        Conj::Yes,
        right,
        Conj::No,
        out.view_mut(),
        Accum::Replace,
        Complex::ONE,
        exec,
        MemStack::new(&mut buf),
    )
    .expect("gemm_conj dimensions verified");

    out
}

/// Compute `left * right` via BLAS-3 [`gemm`].
fn dense_mul(
    left: MatrixView<'_, Complex<f64>>,
    right: MatrixView<'_, Complex<f64>>,
    exec: Executor<'_>,
) -> Mat<Complex<f64>> {
    let m = left.nrows();
    let k = left.ncols();
    let n = right.ncols();
    let mut out = Mat::<Complex<f64>>::zeros(m, n);

    if m == 0 || n == 0 || k == 0 {
        return out;
    }

    let mut buf = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(m, k, n, exec));
    gemm(
        left,
        right,
        out.view_mut(),
        Accum::Replace,
        Complex::ONE,
        exec,
        MemStack::new(&mut buf),
    )
    .expect("gemm dimensions verified");

    out
}

/// Expand orthonormal basis `u_r` (`n × cur`) up to `target_dim <= n` by appending random
/// probe columns orthogonalized via twice-is-enough BLAS-3 DGKS projection and thin SVD.
fn expand_subspace_orthogonal(
    u_r: MatrixView<'_, Complex<f64>>,
    target_dim: usize,
    prng_state: &mut u64,
    exec: Executor<'_>,
) -> Result<Mat<Complex<f64>>, SolveError> {
    let n = u_r.nrows();
    let cur = u_r.ncols();
    let target = target_dim.min(n);

    if target <= cur {
        return Ok(copy_mat(u_r));
    }

    if target >= n {
        return Ok(Mat::<Complex<f64>>::identity(n));
    }

    let extra = target - cur;
    let mut raw = Mat::<Complex<f64>>::zeros(n, extra);

    for j in 0..extra {
        for i in 0..n {
            let re = splitmix_signed(prng_state);
            let im = splitmix_signed(prng_state);
            raw[(i, j)] = Complex::new(re, im);
        }
    }

    if cur > 0 {
        let mut gemm_buf = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(n, cur, extra, exec));

        for _ in 0..2 {
            let proj = dense_conj_trans_mul(u_r, raw.view(), exec);
            gemm(
                u_r,
                proj.view(),
                raw.view_mut(),
                Accum::Add,
                -Complex::<f64>::ONE,
                exec,
                MemStack::new(&mut gemm_buf),
            )
            .expect("gemm projection dimensions verified");
        }
    }

    let svd = Svd::new(raw.view(), SvdJob::Thin)?;
    let add_rank = truncated_rank(svd.singular_values(), 1.0, 1e-13, 1e-15).min(extra);
    let mut out = Mat::<Complex<f64>>::zeros(n, cur + add_rank);

    for i in 0..n {
        for j in 0..cur {
            out[(i, j)] = u_r[(i, j)];
        }

        for j in 0..add_rank {
            out[(i, cur + j)] = svd.u()[(i, j)];
        }
    }

    Ok(out)
}

fn gather_cols(
    src: MatrixView<'_, Complex<f64>>,
    selected: &[(usize, Complex<f64>)],
) -> Mat<Complex<f64>> {
    let nrows = src.nrows();
    let mut out = Mat::<Complex<f64>>::zeros(nrows, selected.len());

    for (dst_col, &(src_col, _)) in selected.iter().enumerate() {
        for row in 0..nrows {
            out[(row, dst_col)] = src[(row, src_col)];
        }
    }

    out
}

fn col_norm_2(mat: MatrixView<'_, Complex<f64>>, col: usize) -> f64 {
    let mut scale = 0.0_f64;
    let mut ssq = 1.0_f64;

    for row in 0..mat.nrows() {
        let mag = mat[(row, col)].abs();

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
        scale * ssq.sqrt()
    }
}

fn extract_normalized_col(mat: MatrixView<'_, Complex<f64>>, col: usize) -> Vec<Complex<f64>> {
    let n = mat.nrows();
    let norm = col_norm_2(mat, col);

    if norm == 0.0 || !norm.is_finite() {
        let mut out = vec![Complex::<f64>::ZERO; n];

        if !out.is_empty() {
            out[0] = Complex::ONE;
        }

        return out;
    }

    let inv = 1.0 / norm;
    (0..n).map(|row| mat[(row, col)].scale(inv)).collect()
}

fn truncated_rank(sigmas: &[f64], quad_scale: f64, rel_tol: f64, scale_floor: f64) -> usize {
    let Some(&sigma_max) = sigmas.first() else {
        return 0;
    };

    let abs_floor = scale_floor * quad_scale;

    if sigma_max == 0.0 || !sigma_max.is_finite() || sigma_max <= abs_floor {
        return 0;
    }

    let cutoff = (rel_tol * sigma_max).max(abs_floor);
    let mut rank = 0usize;

    for &s in sigmas {
        if s > cutoff {
            rank += 1;
        } else {
            break;
        }
    }

    rank
}

fn extract_leading_cols(mat: MatrixView<'_, Complex<f64>>, cols: usize) -> Mat<Complex<f64>> {
    let nrows = mat.nrows();
    let mut out = Mat::<Complex<f64>>::zeros(nrows, cols);

    for i in 0..nrows {
        for j in 0..cols {
            out[(i, j)] = mat[(i, j)];
        }
    }

    out
}

fn orthogonalize_block_against(
    w: &Mat<Complex<f64>>,
    basis: &[Vec<Complex<f64>>],
    max_new: usize,
) -> Vec<Vec<Complex<f64>>> {
    let n = w.nrows();
    let mut accepted: Vec<Vec<Complex<f64>>> = Vec::new();

    for c in 0..w.ncols() {
        if accepted.len() >= max_new {
            break;
        }

        let mut v: Vec<Complex<f64>> = (0..n).map(|r| w[(r, c)]).collect();
        let orig_norm = vec_norm_2(&v);

        if orig_norm == 0.0 || !orig_norm.is_finite() {
            continue;
        }

        // Twice-is-enough DGKS Modified Gram–Schmidt against `basis` and `accepted`.
        for _ in 0..2 {
            for q in basis.iter().chain(accepted.iter()) {
                let h = dot_conj(q, &v);

                for i in 0..n {
                    v[i] = Arithmetic::mul_add(-h, q[i], v[i]);
                }
            }
        }

        let new_norm = vec_norm_2(&v);

        if new_norm > 1e-13 * orig_norm && new_norm.is_finite() {
            let inv = 1.0 / new_norm;

            for entry in &mut v {
                *entry = entry.scale(inv);
            }

            accepted.push(v);
        }
    }

    accepted
}

fn cols_to_mat(n: usize, cols: &[Vec<Complex<f64>>]) -> Mat<Complex<f64>> {
    let mut out = Mat::<Complex<f64>>::zeros(n, cols.len());

    for (j, col) in cols.iter().enumerate() {
        for (i, &val) in col.iter().enumerate() {
            out[(i, j)] = val;
        }
    }

    out
}

fn build_initial_subspace(n: usize, m: usize, seed: u64) -> Result<Mat<Complex<f64>>, SolveError> {
    if m == n {
        return Ok(Mat::<Complex<f64>>::identity(n));
    }

    let mut state = seed;
    let mut raw = Mat::<Complex<f64>>::zeros(n, m);

    for j in 0..m {
        for i in 0..n {
            let re = splitmix_signed(&mut state);
            let im = splitmix_signed(&mut state);
            raw[(i, j)] = Complex::new(re, im);
        }
    }

    let svd = Svd::new(raw.view(), SvdJob::Thin)?;
    Ok(extract_leading_cols(svd.u(), m))
}

fn empty_feast_result(
    n: usize,
    iterations: usize,
    converged: bool,
    total_linear_solves: usize,
) -> FeastResult {
    FeastResult {
        eigenvalues: Vec::new(),
        eigenvectors: Mat::zeros(n, 0),
        residuals: Vec::new(),
        iterations,
        converged,
        total_linear_solves,
    }
}

fn assemble_feast_result(
    n: usize,
    pairs: Vec<(Complex<f64>, Vec<Complex<f64>>, f64)>,
    iterations: usize,
    converged: bool,
    total_linear_solves: usize,
) -> FeastResult {
    let k = pairs.len();
    let mut eigenvalues = Vec::with_capacity(k);
    let mut eigenvectors = Mat::<Complex<f64>>::zeros(n, k);
    let mut residuals = Vec::with_capacity(k);

    for (col_idx, (lam, vec_unit, res)) in pairs.into_iter().enumerate() {
        eigenvalues.push(lam);
        residuals.push(res);

        for (row_idx, &entry) in vec_unit.iter().enumerate() {
            eigenvectors[(row_idx, col_idx)] = entry;
        }
    }

    FeastResult {
        eigenvalues,
        eigenvectors,
        residuals,
        iterations,
        converged,
        total_linear_solves,
    }
}

fn copy_mat(src: MatrixView<'_, Complex<f64>>) -> Mat<Complex<f64>> {
    let (m, n) = src.shape();
    let mut out = Mat::<Complex<f64>>::zeros(m, n);

    for i in 0..m {
        for j in 0..n {
            out[(i, j)] = src[(i, j)];
        }
    }

    out
}

fn mat_frobenius_norm(mat: MatrixView<'_, Complex<f64>>) -> f64 {
    let mut scale = 0.0_f64;
    let mut ssq = 1.0_f64;

    for i in 0..mat.nrows() {
        for j in 0..mat.ncols() {
            let mag = mat[(i, j)].abs();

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

    if scale == 0.0 {
        0.0
    } else {
        scale * ssq.sqrt()
    }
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
        let mag = z.abs();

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
        scale * ssq.sqrt()
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_legendre_quadrature_exact_on_polynomials() {
        for n in [2usize, 3, 4, 8, 16, 32] {
            let gl = gauss_legendre_nodes_weights(n);
            assert_eq!(gl.len(), n);

            let weight_sum: f64 = gl.iter().map(|&(_, w)| w).sum();
            assert!(
                (weight_sum - 2.0).abs() < 1e-14,
                "n={n}: weight sum {weight_sum}"
            );

            for deg in (0..=(2 * n - 1)).step_by(2) {
                let approx: f64 = gl.iter().map(|&(x, w)| w * x.powi(deg as i32)).sum();
                let exact = 2.0 / ((deg + 1) as f64);
                assert!(
                    (approx - exact).abs() < 1e-13,
                    "n={n}, deg={deg}: approx={approx}, exact={exact}"
                );
            }
        }
    }
}
