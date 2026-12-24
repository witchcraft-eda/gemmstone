use std::marker::PhantomData;
use std::sync::OnceLock;

/// Hardware-calibrated kernel crossover thresholds supplied by a [`crate::ParallelBackend`] or
/// [`MatrixUnitGovernor`], decoupling `gemmstone-kernels` and `gemmstone-sparse` from concrete scheduler crates.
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
    /// Real mixed precision LU crossover.
    pub mixed_prec_real_min_dim: usize,
    /// Complex mixed precision LU crossover.
    pub mixed_prec_complex_min_dim: usize,
}

impl KernelThresholds {
    /// Conservative portable defaults used when no host scheduler policy is registered.
    pub const DEFAULT: Self = Self {
        max_intra_gemm_lanes: 4,
        intra_gemm_min_flops: 262_144,
        neon_spillover_max_flops: 2_097_152,
        multi_rhs_batch_min: 8,
        multi_rhs_block_cols: 16,
        supernode_min_cols: 12,
        mixed_prec_real_min_dim: 512,
        mixed_prec_complex_min_dim: 256,
    };
}

impl Default for KernelThresholds {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Zero-allocation RAII lease representing active ownership of a shared hardware matrix coprocessor
/// permit (such as an Apple `SME2` streaming matrix unit).
#[derive(Debug)]
pub struct MatrixUnitLease<'a> {
    governor: Option<&'a dyn MatrixUnitGovernor>,
    reentrant: bool,
    // The permit participates in thread-local nesting.
    _local: PhantomData<std::rc::Rc<()>>,
}

impl<'a> MatrixUnitLease<'a> {
    /// Borrow the governor until this thread releases the permit.
    pub fn new(governor: &'a dyn MatrixUnitGovernor, reentrant: bool) -> Self {
        Self {
            governor: Some(governor),
            reentrant,
            _local: PhantomData,
        }
    }

    /// No throttling is necessary without a registered governor.
    pub const fn unthrottled() -> Self {
        Self {
            governor: None,
            reentrant: false,
            _local: PhantomData,
        }
    }
}

impl Drop for MatrixUnitLease<'_> {
    fn drop(&mut self) {
        if let Some(governor) = self.governor {
            governor.release(self.reentrant);
        }
    }
}

/// Object-safe hardware matrix-unit governor interface registered by host scheduler crates
/// (such as `gemmstone-scheduler`) so leaf microkernels arbitrate shared coprocessors without depending
/// on `gemmstone-scheduler`.
pub trait MatrixUnitGovernor: Sync + std::fmt::Debug {
    /// Record one batched triangular operation, if statistics are enabled.
    fn record_batch(&self) {}
    /// Return a permit on the thread that acquired it.
    fn release(&self, reentrant: bool);

    /// Calibrated kernel crossover thresholds for the host machine.
    fn thresholds(&self) -> KernelThresholds {
        KernelThresholds::DEFAULT
    }

    /// Non-blocking attempt to acquire a matrix-unit permit.
    fn try_acquire(&self) -> Option<MatrixUnitLease<'_>>;

    /// Acquire a matrix-unit permit, or return `None` when the unit is busy and `work_flops`
    /// should spill onto per-core vector SIMD pipelines instead.
    fn acquire_or_spill(&self, work_flops: usize) -> Option<MatrixUnitLease<'_>>;
}

static DEFAULT_MATRIX_GOVERNOR: OnceLock<&'static dyn MatrixUnitGovernor> = OnceLock::new();

/// Register a process-wide default [`MatrixUnitGovernor`]. First registration wins.
pub fn register_default_matrix_governor(governor: &'static dyn MatrixUnitGovernor) {
    let _ = DEFAULT_MATRIX_GOVERNOR.set(governor);
}

/// Return the registered process-wide [`MatrixUnitGovernor`], if any.
#[inline]
pub fn default_matrix_governor() -> Option<&'static dyn MatrixUnitGovernor> {
    DEFAULT_MATRIX_GOVERNOR.get().copied()
}

/// Optional per-executor dispatch override for reproducibility and benchmarking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KernelPreference {
    /// Choose according to shape and available permits.
    #[default]
    Auto,
    /// Portable scalar path.
    Scalar,
    /// Per-core SIMD.
    Vector,
    /// Native matrix unit when supported.
    MatrixUnit,
}
