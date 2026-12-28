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

mod dense_ops;
mod pencil;

use dense_ops::*;
use pencil::*;
