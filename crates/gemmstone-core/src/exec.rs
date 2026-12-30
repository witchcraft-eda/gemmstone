//! Execution context and linear-algebra kernel threshold adapters over `cauldrun-core`.
#![forbid(unsafe_code)]

use crate::SolveError;
#[cfg(feature = "alloc")]
use crate::SolveWorkspace;
#[cfg(feature = "alloc")]
use dyn_stack::MemBuffer;
use dyn_stack::{MemStack, StackReq};
#[cfg(feature = "std")]
use std::sync::OnceLock;

#[cfg(feature = "alloc")]
pub use cauldrun_core::DeterministicBackend;
pub use cauldrun_core::{
    Cancelled, CoprocessorThresholds, DeterministicFold, Executor, Fission, KernelPreference,
    LANE_ALIGN, MatrixUnitGovernor, MatrixUnitLease, ParallelBackend, Scratch, ScratchError,
    ScratchMode, fission_scratch_req_for_lanes,
};
#[cfg(feature = "std")]
pub use cauldrun_core::{default_matrix_governor, register_default_matrix_governor};

/// Linear-algebra kernel crossover thresholds combining hardware coprocessor thresholds from
/// [`Executor`] with matrix/solver cutoffs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelThresholds {
    /// Maximum worker lanes allowed to parallelize a single GEMM / SYRK / HERK call.
    pub max_intra_gemm_lanes: usize,
    /// Minimum `m * n * k` multiply-adds before splitting a single GEMM across lanes.
    pub intra_gemm_min_flops: usize,
    /// Maximum `m * n * k` multiply-adds eligible to spill onto per-core SIMD (e.g. NEON) when
    /// shared matrix units (e.g. Apple `SME2`) are saturated.
    pub neon_spillover_max_flops: usize,
    /// Number of right-hand sides at which sparse triangular solves batch columns.
    pub multi_rhs_batch_min: usize,
    /// Preferred block width for batched sparse triangular solves.
    pub multi_rhs_block_cols: usize,
    /// Minimum panel width for sparse symbolic amalgamation.
    pub supernode_min_cols: usize,
    /// Real mixed-precision LU crossover dimension.
    pub mixed_prec_real_min_dim: usize,
    /// Complex mixed-precision LU crossover dimension.
    pub mixed_prec_complex_min_dim: usize,
}

impl KernelThresholds {
    /// Conservative portable defaults used when no host governor is registered.
    pub const DEFAULT: Self = Self {
        max_intra_gemm_lanes: CoprocessorThresholds::DEFAULT.max_intra_lanes,
        intra_gemm_min_flops: CoprocessorThresholds::DEFAULT.intra_min_flops,
        neon_spillover_max_flops: CoprocessorThresholds::DEFAULT.vector_spillover_max_flops,
        multi_rhs_batch_min: 8,
        multi_rhs_block_cols: 16,
        supernode_min_cols: 12,
        mixed_prec_real_min_dim: 512,
        mixed_prec_complex_min_dim: 256,
    };

    /// Derive calibrated linear-algebra thresholds from `exec`'s [`CoprocessorThresholds`] and
    /// cached optional `GEMMSTONE_*` overrides.
    #[inline]
    pub fn for_executor(exec: Executor<'_>) -> Self {
        let coproc = exec.coprocessor_thresholds();
        let has_sme2 = coproc.vector_spillover_max_flops > 0;
        let (mut mixed_prec_real_min_dim, mut mixed_prec_complex_min_dim) =
            if has_sme2 { (1024, 512) } else { (512, 256) };
        let mut supernode_min_cols = if has_sme2 { 16 } else { 12 };

        let &(mixed_override, supernode_override) = env_threshold_overrides();
        if let Some(n) = mixed_override {
            mixed_prec_real_min_dim = n.max(1);
            mixed_prec_complex_min_dim = n.max(1);
        }

        if let Some(n) = supernode_override {
            supernode_min_cols = n.max(2);
        }

        Self {
            max_intra_gemm_lanes: coproc.max_intra_lanes.max(1),
            intra_gemm_min_flops: coproc.intra_min_flops,
            neon_spillover_max_flops: coproc.vector_spillover_max_flops,
            multi_rhs_batch_min: Self::DEFAULT.multi_rhs_batch_min,
            multi_rhs_block_cols: Self::DEFAULT.multi_rhs_block_cols,
            supernode_min_cols,
            mixed_prec_real_min_dim,
            mixed_prec_complex_min_dim,
        }
    }
}

impl Default for KernelThresholds {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Cache `GEMMSTONE_*` environment overrides once per process so hot paths on Windows (where
/// `std::env::var` heap-allocates a UTF-16 `Vec<u16>`) perform zero heap allocations.
#[cfg(feature = "std")]
#[inline]
fn env_threshold_overrides() -> &'static (Option<usize>, Option<usize>) {
    static OVERRIDES: OnceLock<(Option<usize>, Option<usize>)> = OnceLock::new();
    OVERRIDES.get_or_init(|| {
        (
            env_usize("GEMMSTONE_MIXED_PREC_MIN_DIM"),
            env_usize("GEMMSTONE_SUPERNODE_MIN_COLS"),
        )
    })
}

#[cfg(not(feature = "std"))]
#[inline]
fn env_threshold_overrides() -> &'static (Option<usize>, Option<usize>) {
    &(None, None)
}

#[cfg(feature = "std")]
#[inline]
fn env_usize(key: &str) -> Option<usize> {
    std::env::var(key).ok()?.trim().parse().ok()
}

/// Borrowed execution policy paired with temporary scratch storage.
///
/// Top-level workspace and solver methods accept `impl Into<ExecContext<'_>>`, allowing
/// callers to pass:
/// - `&mut SolveWorkspace<'_>` (carrying both executor and growable/fixed policy),
/// - `&mut MemBuffer` (sequential execution with growable scratch),
/// - `&mut MemStack` (sequential execution with strict fixed scratch),
/// - `Scratch<'_>` (sequential execution with an explicit scratch policy), or
/// - `(Executor<'_>, S)` where `S: Into<Scratch<'_>>`.
#[derive(Debug)]
pub struct ExecContext<'a> {
    /// Execution policy, lane budget, and cancellation source.
    pub exec: Executor<'a>,
    /// Temporary scratch storage policy.
    pub scratch: Scratch<'a>,
}

impl<'a> ExecContext<'a> {
    /// Pair an execution policy with a scratch storage policy.
    #[inline]
    pub fn new(exec: Executor<'a>, scratch: impl Into<Scratch<'a>>) -> Self {
        Self {
            exec,
            scratch: scratch.into(),
        }
    }

    /// Reborrow this context with a shorter lifetime for sequential sub-calls.
    #[inline]
    pub fn reborrow(&mut self) -> ExecContext<'_> {
        ExecContext {
            exec: self.exec,
            scratch: self.scratch.reborrow(),
        }
    }

    /// Borrow a stack holding `req`, returning the paired executor alongside it.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if `req` overflows or the scratch buffer cannot
    /// satisfy `req`.
    #[inline]
    pub fn try_as_stack(
        &mut self,
        req: StackReq,
    ) -> Result<(Executor<'a>, &mut MemStack), SolveError> {
        let exec = self.exec;
        let stack = self.scratch.try_as_stack(req)?;
        Ok((exec, stack))
    }
}

#[cfg(feature = "alloc")]
impl<'a> From<&'a mut MemBuffer> for ExecContext<'a> {
    #[inline]
    fn from(buf: &'a mut MemBuffer) -> Self {
        Self::new(Executor::Seq, Scratch::Growable(buf))
    }
}

impl<'a> From<&'a mut MemStack> for ExecContext<'a> {
    #[inline]
    fn from(stack: &'a mut MemStack) -> Self {
        Self::new(Executor::Seq, Scratch::Fixed(stack))
    }
}

impl<'a> From<Scratch<'a>> for ExecContext<'a> {
    #[inline]
    fn from(scratch: Scratch<'a>) -> Self {
        Self::new(Executor::Seq, scratch)
    }
}

#[cfg(feature = "alloc")]
impl<'a> From<&'a mut SolveWorkspace<'_>> for ExecContext<'a> {
    #[inline]
    fn from(ws: &'a mut SolveWorkspace<'_>) -> Self {
        ws.context()
    }
}

impl<'a, S: Into<Scratch<'a>>> From<(Executor<'a>, S)> for ExecContext<'a> {
    #[inline]
    fn from((exec, scratch): (Executor<'a>, S)) -> Self {
        Self::new(exec, scratch)
    }
}
