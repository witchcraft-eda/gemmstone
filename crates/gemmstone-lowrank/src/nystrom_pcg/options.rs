#[cfg(doc)]
use super::{NystromPcg, nystrom_pcg_solve, nystrom_pcg_solve_op};
use crate::rng::DEFAULT_SEED;
use crate::util::validate_tol;
use gemmstone_core::SolveError;

/// Configuration for [`NystromPcg`], [`nystrom_pcg_solve`], and [`nystrom_pcg_solve_op`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NystromPcgOptions {
    /// Initial randomized Nyström sketch rank `ℓ` (default `64`).
    pub sketch_rank: usize,
    /// Oversampling columns added to the Gaussian sketch matrix (default `10`).
    pub oversampling: usize,
    /// Relative residual tolerance `||y - (K + μ I) x||_2 / ||y||_2` for CG (default `1e-10`).
    pub rtol: f64,
    /// Absolute residual tolerance floor for CG (default `0.0`).
    pub atol: f64,
    /// Maximum preconditioned CG iterations per solve stage (default `200`).
    pub max_iterations: usize,
    /// Deterministic PRNG seed for the randomized Nyström sketch (default [`DEFAULT_SEED`]).
    pub seed: u64,
    /// Optional explicit stabilizing Nyström shift `ν >= 0`.
    ///
    /// When `None`, `T::Real::EPSILON * ||Y||_F` is selected automatically.
    pub shift: Option<f64>,
    /// Enable Frangella–Tropp–Udell Algorithm 3 adaptive sketch-rank doubling (default `true`).
    ///
    /// Doubles `sketch_rank` up to [`Self::max_sketch_rank`] whenever `λ̂_ℓ / μ > max_tail_ratio`.
    pub adaptive_rank_doubling: bool,
    /// Upper bound on sketch rank reached by adaptive rank doubling (default `512`).
    pub max_sketch_rank: usize,
    /// Tail-to-ridge threshold `λ̂_ℓ / μ` triggering adaptive rank doubling (default `10.0`).
    pub max_tail_ratio: f64,
}

impl Default for NystromPcgOptions {
    fn default() -> Self {
        Self {
            sketch_rank: 64,
            oversampling: 10,
            rtol: 1e-10,
            atol: 0.0,
            max_iterations: 200,
            seed: DEFAULT_SEED,
            shift: None,
            adaptive_rank_doubling: true,
            max_sketch_rank: 512,
            max_tail_ratio: 10.0,
        }
    }
}

impl NystromPcgOptions {
    /// Construct options targeting initial sketch rank `sketch_rank` with standard defaults.
    ///
    /// If `sketch_rank > 512`, `max_sketch_rank` is raised to `sketch_rank` automatically.
    #[inline]
    pub const fn new(sketch_rank: usize) -> Self {
        let max_sketch_rank = if sketch_rank > 512 { sketch_rank } else { 512 };

        Self {
            sketch_rank,
            oversampling: 10,
            rtol: 1e-10,
            atol: 0.0,
            max_iterations: 200,
            seed: DEFAULT_SEED,
            shift: None,
            adaptive_rank_doubling: true,
            max_sketch_rank,
            max_tail_ratio: 10.0,
        }
    }

    /// Set the initial Nyström sketch rank `ℓ`.
    #[inline]
    pub const fn with_sketch_rank(mut self, sketch_rank: usize) -> Self {
        self.sketch_rank = sketch_rank;
        self
    }

    /// Set the oversampling column count added to the Gaussian sketch.
    #[inline]
    pub const fn with_oversampling(mut self, oversampling: usize) -> Self {
        self.oversampling = oversampling;
        self
    }

    /// Set the relative residual stopping tolerance for CG.
    #[inline]
    pub const fn with_rtol(mut self, rtol: f64) -> Self {
        self.rtol = rtol;
        self
    }

    /// Set the absolute residual stopping tolerance floor for CG.
    #[inline]
    pub const fn with_atol(mut self, atol: f64) -> Self {
        self.atol = atol;
        self
    }

    /// Set the maximum number of CG iterations.
    #[inline]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Set the deterministic PRNG seed for the randomized sketch.
    #[inline]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set an explicit stabilizing shift `ν >= 0` for the Nyström approximation.
    #[inline]
    pub const fn with_shift(mut self, shift: Option<f64>) -> Self {
        self.shift = shift;
        self
    }

    /// Enable or disable adaptive sketch-rank doubling (Algorithm 3).
    #[inline]
    pub const fn with_adaptive_rank_doubling(mut self, adaptive_rank_doubling: bool) -> Self {
        self.adaptive_rank_doubling = adaptive_rank_doubling;
        self
    }

    /// Set the maximum sketch rank permitted during adaptive rank doubling.
    #[inline]
    pub const fn with_max_sketch_rank(mut self, max_sketch_rank: usize) -> Self {
        self.max_sketch_rank = max_sketch_rank;
        self
    }

    /// Set the tail-to-ridge ratio threshold `λ̂_ℓ / μ` triggering adaptive rank doubling.
    #[inline]
    pub const fn with_max_tail_ratio(mut self, max_tail_ratio: f64) -> Self {
        self.max_tail_ratio = max_tail_ratio;
        self
    }

    /// Validate all option fields.
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `rtol`, `atol`, `shift`, or `max_tail_ratio` is
    /// negative or non-finite, or if `adaptive_rank_doubling` is enabled with
    /// `max_sketch_rank < sketch_rank`.
    pub fn validate(self) -> Result<(), SolveError> {
        validate_tol("rtol", self.rtol)?;
        validate_tol("atol", self.atol)?;
        validate_tol("max_tail_ratio", self.max_tail_ratio)?;

        if let Some(shift) = self.shift {
            validate_tol("shift", shift)?;
        }

        if self.adaptive_rank_doubling && self.max_sketch_rank < self.sketch_rank {
            return Err(SolveError::InvalidOption {
                name: "max_sketch_rank",
                requirement: "at least sketch_rank when adaptive_rank_doubling is enabled",
            });
        }

        Ok(())
    }
}

/// Convergence and spectral diagnostics returned by [`NystromPcg`] solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NystromPcgReport {
    /// Total preconditioned CG iterations executed.
    pub iterations: usize,
    /// Final true relative residual `||y - (K + μ I) x||_2 / ||y||_2` (or absolute residual when
    /// `||y||_2 == 0`).
    pub relative_residual: f64,
    /// Sketch rank `ℓ` used to construct the Nyström preconditioner.
    pub sketch_rank: usize,
    /// Retained strictly positive Nyström eigenpair count `r <= ℓ`.
    pub retained_rank: usize,
    /// Spectral condition-number proxy `1 + λ̂_tail / μ` for the preconditioned system.
    pub estimated_condition_bound: f64,
    /// Whether CG met the requested residual tolerance.
    pub converged: bool,
}
