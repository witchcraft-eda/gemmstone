//! Dense, sparse and matrix-free linear algebra.
//!
//! The [`prelude`] brings common types and solver traits into scope. Borrowed
//! [`views`], [`scalar`] arithmetic and [`execution`] policies are always available.
//!
//! The default features enable dense and sparse solvers and CPU scheduling.
//! Select `matrix` for owned matrices, `fixed` for small systems stored in arrays,
//! `kernels` for accelerated products or `iterative` for matrix-free solvers.
//! Enable `metal` for Apple GPU support.
#![forbid(unsafe_code)]

// Exercise the published quickstart as part of the ordinary doctest suite.
#[cfg(all(doctest, feature = "dense"))]
#[doc = include_str!("../README.md")]
struct Readme;

/// Common types, macros and extension traits.
pub mod prelude {
    #[cfg(feature = "dense")]
    pub use crate::DenseSolve;
    #[cfg(feature = "matrix")]
    pub use crate::{Col, Mat, col, mat};
    pub use crate::{
        DirectWorkspace, ExecContext, Executor, Factorization, LinOp, LinearSolver, Preconditioner,
        Scratch, SolveWorkspace,
    };
}

/// Borrowed views, owned storage and checked layouts.
pub mod views {
    pub use gemmstone_core::{
        Layout, LayoutError, MatrixLayout, MatrixStorage, MatrixView, MatrixViewMut, Shape,
        ShapeError, Strides, VectorView, VectorViewMut, ViewIter, ViewIterMut, check_shape,
        checked_count,
    };
}

/// Execution policy, checked scratch and optional scheduler capabilities.
pub mod execution {
    pub use gemmstone_core::accelerator::{
        DeviceScheduler, device_scheduler, metal_disabled_by_env, register_device_scheduler,
        register_metal_uma_probe, unified_memory_available,
    };
    pub use gemmstone_core::{
        DirectWorkspace, ExecContext, Executor, Fission, KernelPreference, KernelThresholds,
        LANE_ALIGN, LinearSolver, MatrixUnitGovernor, MatrixUnitLease, MemBuffer, MemStack,
        ParallelBackend, Scratch, SolveWorkspace, StackReq, default_matrix_governor,
        fission_scratch_req_for_lanes, register_default_matrix_governor,
    };

    #[cfg(feature = "scheduler")]
    pub use gemmstone_scheduler::{
        AccelPolicy, ArbiterMode, ArbiterStatsSnapshot, CachePadded, CancelPolicy, CancelToken,
        Cancelled, DEFAULT_INTERACTIVE_LEASE_TTL_MS, DEFAULT_METAL_SLICE_BUDGET_US,
        DEFAULT_METAL_SLICE_PACE_US, Dispatch, DispatchOptions, GenerationEpoch, HardwareArbiter,
        HardwareTopology, InteractiveLease, InteractiveLeaseGuard, JobPriority, LaneDispatch,
        MapCancel, NoCancel, PerfLevel, PerfTierKind, PoolPartition, SchedulerPartition,
        SchedulerPolicy, SchedulerStatsSnapshot, Sme2Governor, Sme2Permit, Sme2StatsSnapshot,
        TaskContext, ThreadPool, ThreadQos, WorkScheduler, current_ambient_cancel,
        current_ambient_priority, current_lane_cap, global_lane_cap, is_ambient_cancelled,
        is_in_parallel_scope, recommended_performance_lanes, set_current_thread_qos,
        set_global_lane_cap, try_yield_one_pending_task, with_ambient_context, with_lane_cap,
        with_serial_scope,
    };
}

/// Scalar arithmetic and extended-range accumulators.
pub mod scalar {
    pub use gemmstone_core::{
        Arithmetic, Complex, Complex32, Complex64, ComplexFactor, Conjugate, Coordinate,
        Elementary, Field, Float, KernelReal, KernelScalar, Magnitude, One, ProductAccumulator,
        ProductBounds, Real, Scalar, Scaled, ScaledSum, Zero,
    };
}

pub use gemmstone_core::{
    Accum, Accuracy, AdditivePreconditioner, Arithmetic, Block2x2Op, Complex, Complex32, Complex64,
    ComposedOp, CompositePreconditioner, Conj, ConjTrans, Conjugate, Diag, DirectWorkspace,
    Elementary, Equilibration, ExecContext, Executor, Factorization, Field, Float, FnAdjointLinOp,
    FnLinOp, FnPreconditioner, Givens, IdentityPreconditioner, Inverse, KernelReal, KernelScalar,
    Layout, LayoutError, LinOp, LinearSolver, Magnitude, Major, MatrixLayout, MatrixStorage,
    MatrixView, MatrixViewMut, MemBuffer, MemStack, NumericError, One, OpSide, Preconditioner,
    Real, RefinementReport, RefinementStatus, Scalar, ScaledOp, ScaledPreconditioner, Scratch,
    Shape, ShapeError, ShiftedOp, Side, SolveError, SolveWorkspace, StackReq, Strides,
    StructureError, SumOp, TransposeOp, VectorView, VectorViewMut, Zero,
    componentwise_backward_error, estimate_rcond_1_with, matrix_hermitian_norm_1, matrix_norm_1,
    reduction, validate_backward_error,
};

#[cfg(feature = "dense")]
#[doc = include_str!("../docs/dense.md")]
pub mod dense {
    #[doc(inline)]
    pub use gemmstone_dense::*;
}

#[cfg(feature = "dense")]
pub use dense::{
    BatchedLu, Cholesky, CholeskyWorkspace, ColPivQr, DenseSolve, HermitianEigen, Lu, LuOptions,
    LuWorkspace, PivotedLdlt, PivotedLdltWorkspace, Qr, SaddleWorkspace, Schur, SingularValues,
    Svd, SvdJob, solve_lyapunov, solve_sylvester,
};

#[cfg(feature = "fixed")]
#[doc(inline)]
pub use gemmstone_fixed as fixed;

#[cfg(feature = "kernels")]
#[doc(inline)]
pub use gemmstone_kernels as kernels;

#[cfg(feature = "iterative")]
#[doc(inline)]
pub use gemmstone_krylov as iterative;

#[cfg(feature = "matrix")]
#[doc(inline)]
pub use gemmstone_matrix as matrix;

#[cfg(feature = "matrix")]
pub use gemmstone_matrix::{Col, Mat, OpView, SelfAdjointView, TriangularView, col, mat};

#[cfg(feature = "metal")]
#[doc(inline)]
pub use gemmstone_metal as metal;

#[cfg(feature = "sparse")]
#[doc = include_str!("../docs/sparse.md")]
pub mod sparse {
    #[doc(inline)]
    pub use gemmstone_sparse::*;
}

#[cfg(feature = "sparse")]
pub use sparse::{
    BandLu, BandLuWorkspace, BlockCsr, BlockFactor, BlockLuWorkspace, CompressedMat,
    CompressedPattern, CompressedView, Coo, PatternBuilder, PatternValues, SparseCholesky,
    SparseLdlt, SparseLu, SparseLuWorkspace, SparseQr, SparseQrWorkspace, SymbolicSparseQr, sptrsv,
};
