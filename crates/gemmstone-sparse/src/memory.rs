//! Front-buffer peak memory telemetry and optional byte budgets for sparse direct solvers.
#![forbid(unsafe_code)]

use gemmstone_core::SolveError;

/// Optional byte ceilings enforced against symbolic direct-solver memory estimates.
///
/// Any `None` field leaves that resource unconstrained. Construct via [`MemoryBudget::unlimited`]
/// or [`MemoryBudget::default`] and refine with builder methods before passing to
/// `SymbolicCholesky::check_memory_budget`, `SymbolicLu::check_memory_budget`, or
/// `SymbolicSparseQr::check_memory_budget`.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryBudget {
    /// Maximum permitted persistent factor storage in bytes.
    pub max_factor_bytes: Option<usize>,
    /// Maximum permitted peak frontal/supernode buffer size in bytes.
    pub max_front_bytes: Option<usize>,
    /// Maximum permitted combined factor + transient scratch footprint in bytes.
    pub max_total_bytes: Option<usize>,
}

impl MemoryBudget {
    /// Create an unconstrained budget with all byte limits unset.
    #[inline]
    pub const fn unlimited() -> Self {
        Self {
            max_factor_bytes: None,
            max_front_bytes: None,
            max_total_bytes: None,
        }
    }

    /// Set a ceiling on [`FrontMemoryTelemetry::estimated_total_bytes`].
    #[inline]
    pub const fn with_max_total_bytes(mut self, bytes: usize) -> Self {
        self.max_total_bytes = Some(bytes);
        self
    }

    /// Set a ceiling on [`FrontMemoryTelemetry::estimated_factor_bytes`].
    #[inline]
    pub const fn with_max_factor_bytes(mut self, bytes: usize) -> Self {
        self.max_factor_bytes = Some(bytes);
        self
    }

    /// Set a ceiling on [`FrontMemoryTelemetry::peak_front_bytes`].
    #[inline]
    pub const fn with_max_front_bytes(mut self, bytes: usize) -> Self {
        self.max_front_bytes = Some(bytes);
        self
    }
}

/// Symbolic front-buffer and factor memory estimate reported before numeric factorization.
///
/// Produced by `SymbolicCholesky::memory_telemetry`, `SymbolicLu::memory_telemetry`, and
/// `SymbolicSparseQr::memory_telemetry` for a specific scalar type `T`.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrontMemoryTelemetry {
    /// Estimated persistent factor storage in bytes (values, diagonals, and index arrays).
    pub estimated_factor_bytes: usize,
    /// Estimated peak dense frontal/supernode working-set size in bytes.
    pub peak_front_bytes: usize,
    /// Estimated single-lane transient scratch requirement in bytes.
    pub peak_scratch_bytes: usize,
    /// Estimated total memory footprint (`estimated_factor_bytes + peak_scratch_bytes`).
    pub estimated_total_bytes: usize,
    /// Number of supernodes or frontal panels planned during symbolic analysis.
    pub num_supernodes: usize,
    /// Largest dense front dimension (maximum front row/column extent) across all fronts.
    pub max_front_dim: usize,
}

impl FrontMemoryTelemetry {
    /// Returns `true` if any active ceiling in `budget` is exceeded by this telemetry estimate.
    #[inline]
    pub const fn exceeds_budget(&self, budget: MemoryBudget) -> bool {
        if let Some(limit) = budget.max_factor_bytes
            && self.estimated_factor_bytes > limit
        {
            return true;
        }

        if let Some(limit) = budget.max_front_bytes
            && self.peak_front_bytes > limit
        {
            return true;
        }

        if let Some(limit) = budget.max_total_bytes
            && self.estimated_total_bytes > limit
        {
            return true;
        }

        false
    }

    /// Validate that this telemetry estimate satisfies every configured limit in `budget`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] with `required_bytes` set to the offending
    /// estimated footprint and `available_bytes` set to the configured budget limit when
    /// `max_factor_bytes`, `max_front_bytes`, or `max_total_bytes` is exceeded.
    #[inline]
    pub fn check_budget(&self, budget: MemoryBudget) -> Result<(), SolveError> {
        if let Some(limit) = budget.max_factor_bytes
            && self.estimated_factor_bytes > limit
        {
            return Err(SolveError::InsufficientScratch {
                required_bytes: self.estimated_factor_bytes,
                available_bytes: limit,
            });
        }

        if let Some(limit) = budget.max_front_bytes
            && self.peak_front_bytes > limit
        {
            return Err(SolveError::InsufficientScratch {
                required_bytes: self.peak_front_bytes,
                available_bytes: limit,
            });
        }

        if let Some(limit) = budget.max_total_bytes
            && self.estimated_total_bytes > limit
        {
            return Err(SolveError::InsufficientScratch {
                required_bytes: self.estimated_total_bytes,
                available_bytes: limit,
            });
        }

        Ok(())
    }
}
