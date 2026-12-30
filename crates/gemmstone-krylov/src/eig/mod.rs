//! Multi-eigenpair matrix-free Krylov eigensolvers:
//!
//! - [`thick_restart_lanczos`]: Wu–Simon Thick-Restart Lanczos with full two-pass DGKS
//!   reorthogonalization for real symmetric and complex Hermitian [`LinOp<T>`] operators.
//! - [`thick_restart_lanczos_generalized`]: $M$-orthogonal Thick-Restart Lanczos for generalized
//!   symmetric/Hermitian pencils $A x = \lambda M x$ ($M$ SPD/HPD), supporting both standard
//!   ($M^{-1} A$) and shift-invert ($(A - \sigma M)^{-1} M$) modes.
//! - [`implicitly_restarted_arnoldi`]: Krylov–Schur implicitly restarted Arnoldi for general
//!   non-symmetric / non-Hermitian real and complex [`LinOp<T>`] operators.
//! - [`implicitly_restarted_arnoldi_generalized`]: Krylov–Schur implicitly restarted Arnoldi for
//!   general real and complex matrix pencils $A x = \lambda B x$ in standard ($B^{-1} A$) and
//!   shift-invert ($(A - \sigma B)^{-1} B$) modes.
//!
//! All solvers operate purely through [`LinOp::apply`] (no matrix entries required) and compose
//! directly with operator combinators such as [`gemmstone_core::ShiftedOp`] and
//! [`gemmstone_core::FnLinOp`].

pub(crate) mod basis;
mod generalized;
mod ira;
mod krylov_schur;
pub(crate) mod lanczos;
pub(crate) mod schur;
#[cfg(test)]
mod tests;

use alloc::vec::Vec;
#[cfg(doc)]
use gemmstone_core::LinOp;
use gemmstone_core::{Complex, KernelReal, KernelScalar, SolveError};
use gemmstone_matrix::Mat;

pub use generalized::{
    implicitly_restarted_arnoldi_generalized, thick_restart_lanczos_generalized,
};
pub use ira::implicitly_restarted_arnoldi;
pub use krylov_schur::{KrylovSchur, KrylovSchurOptions, KrylovSchurResult};
pub use lanczos::thick_restart_lanczos;

/// Spectral selection target for [`thick_restart_lanczos`] and [`implicitly_restarted_arnoldi`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EigenWhich {
    /// Eigenvalues with largest magnitude `|λ|` (ARPACK `LM`).
    #[default]
    LargestMagnitude,
    /// Eigenvalues with smallest magnitude `|λ|` (ARPACK `SM`).
    SmallestMagnitude,
    /// Eigenvalues with largest real part `Re(λ)` (ARPACK `LR`).
    LargestReal,
    /// Eigenvalues with smallest real part `Re(λ)` (ARPACK `SR`).
    SmallestReal,
    /// Largest algebraic real eigenvalues (ARPACK `LA`; equivalent to `LargestReal`).
    LargestAlgebraic,
    /// Smallest algebraic real eigenvalues (ARPACK `SA`; equivalent to `SmallestReal`).
    SmallestAlgebraic,
}

/// Configuration for [`thick_restart_lanczos`] and [`implicitly_restarted_arnoldi`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseEigenOptions<R: KernelReal> {
    /// Number of wanted eigenpairs (`1 <= nev <= n`).
    pub nev: usize,
    /// Krylov subspace dimension `m` (`0` selects an automatic dimension `min(n, max(2*nev + 2, 20))`).
    pub ncv: usize,
    /// Maximum number of restart cycles.
    pub max_restarts: usize,
    /// Relative residual tolerance: converge when `||A u - λ u||_2 <= tol * max(|λ|, ||H||_F, 1)`.
    pub tol: R,
    /// Which part of the spectrum to compute.
    pub which: EigenWhich,
}

impl<R: KernelReal> Default for SparseEigenOptions<R> {
    fn default() -> Self {
        Self::new(6)
    }
}

impl<R: KernelReal> SparseEigenOptions<R> {
    /// Create default options requesting `nev` eigenpairs.
    #[inline]
    pub fn new(nev: usize) -> Self {
        Self {
            nev,
            ncv: 0,
            max_restarts: 300,
            tol: R::EPSILON.sqrt(),
            which: EigenWhich::LargestMagnitude,
        }
    }

    /// Return a copy with `nev` updated.
    #[inline]
    pub fn with_nev(mut self, nev: usize) -> Self {
        self.nev = nev;
        self
    }

    /// Return a copy with Krylov subspace dimension `ncv` updated (`0` for auto).
    #[inline]
    pub fn with_ncv(mut self, ncv: usize) -> Self {
        self.ncv = ncv;
        self
    }

    /// Return a copy with `max_restarts` updated.
    #[inline]
    pub fn with_max_restarts(mut self, max_restarts: usize) -> Self {
        self.max_restarts = max_restarts;
        self
    }

    /// Return a copy with convergence tolerance `tol` updated.
    #[inline]
    pub fn with_tol(mut self, tol: R) -> Self {
        self.tol = tol;
        self
    }

    /// Return a copy with spectral target `which` updated.
    #[inline]
    pub fn with_which(mut self, which: EigenWhich) -> Self {
        self.which = which;
        self
    }

    pub(crate) fn validate_and_choose_ncv(&self, n: usize) -> Result<usize, SolveError> {
        if n == 0 {
            return Err(SolveError::InvalidOption {
                name: "dim",
                requirement: "at least one",
            });
        }
        if self.nev == 0 || self.nev > n {
            return Err(SolveError::InvalidOption {
                name: "nev",
                requirement: "between 1 and operator dimension",
            });
        }
        if !self.tol.is_finite() || self.tol < R::ZERO {
            return Err(SolveError::InvalidOption {
                name: "tol",
                requirement: "finite and nonnegative",
            });
        }

        let m = if self.ncv == 0 {
            n.min((2 * self.nev + 2).max(20))
        } else {
            if self.ncv < self.nev || (self.nev < n && self.ncv <= self.nev) {
                return Err(SolveError::InvalidOption {
                    name: "ncv",
                    requirement: "greater than nev (or equal to operator dimension)",
                });
            }
            self.ncv.min(n)
        };

        Ok(m)
    }
}

/// Converged (or best-available) eigenpairs from [`thick_restart_lanczos`].
#[derive(Clone, Debug)]
pub struct SymmetricEigenResult<T: KernelScalar> {
    /// Real eigenvalues ordered according to [`SparseEigenOptions::which`].
    pub eigenvalues: Vec<T::Real>,
    /// `n × nev` matrix whose columns are orthonormal eigenvectors corresponding to `eigenvalues`.
    pub eigenvectors: Mat<T>,
    /// True Euclidean residual norms `||A v_j - λ_j v_j||_2` for each returned eigenpair.
    pub residuals: Vec<T::Real>,
    /// Number of returned eigenpairs meeting the requested residual tolerance.
    pub converged: usize,
    /// Number of restart cycles executed.
    pub restarts: usize,
}

impl<T: KernelScalar> SymmetricEigenResult<T> {
    /// Returns `true` if all requested eigenpairs met the tolerance.
    #[inline]
    pub fn all_converged(&self) -> bool {
        self.converged >= self.eigenvalues.len()
    }
}

/// Converged (or best-available) eigenpairs from [`implicitly_restarted_arnoldi`].
#[derive(Clone, Debug)]
pub struct UnsymmetricEigenResult<T: KernelScalar> {
    /// Complex eigenvalues ordered according to [`SparseEigenOptions::which`].
    pub eigenvalues: Vec<Complex<T::Real>>,
    /// `n × nev` matrix whose columns are unit-norm right eigenvectors corresponding to `eigenvalues`.
    pub eigenvectors: Mat<Complex<T::Real>>,
    /// True Euclidean residual norms `||A u_j - λ_j u_j||_2` for each returned eigenpair.
    pub residuals: Vec<T::Real>,
    /// Number of returned eigenpairs meeting the requested residual tolerance.
    pub converged: usize,
    /// Number of restart cycles executed.
    pub restarts: usize,
}

impl<T: KernelScalar> UnsymmetricEigenResult<T> {
    /// Returns `true` if all requested eigenpairs met the tolerance.
    #[inline]
    pub fn all_converged(&self) -> bool {
        self.converged >= self.eigenvalues.len()
    }
}
